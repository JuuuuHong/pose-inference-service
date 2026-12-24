"""합성 SimCC 분포와 모의 CUDA로 관절 그래프의 입력 및 좌표 복원 경계를 검사한다."""
import sys
import unittest
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch


AVAILABLE = find_spec("torch") is not None
if AVAILABLE:
    import torch
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here), str(here.parent / "inference")]
    from pose_graph import PoseGraph
    from test_detector_graph import FakeInput, fake_cuda


def fake_pose():
    def restore(predictions, fields, samples):
        return list(zip(predictions, samples, strict=True))

    head = Mock(side_effect=lambda features: (features,))
    head.decode.side_effect = lambda axes: axes[0].value
    return SimpleNamespace(training=False, test_cfg={}, head=head,
                           extract_feat=Mock(side_effect=lambda pixels: pixels),
                           add_pred_to_datasample=Mock(side_effect=restore))


@unittest.skipUnless(AVAILABLE, "로컬 PyTorch 가상 환경에서 실행하세요.")
class PoseGraphTests(unittest.TestCase):
    def test_same_simcc_coordinates_on_cpu(self):
        import numpy as np
        from simcc import install
        from simcc_checks import RTMW3DHead, reference, synthetic

        def features(pixels):
            self.assertFalse(torch.is_grad_enabled())
            return pixels

        pose = fake_pose()
        pose.extract_feat.side_effect = features
        pose.head = RTMW3DHead().eval()
        install(pose.head)
        axes = synthetic(3, torch.float32)
        pose.head.forward = Mock(return_value=axes)
        pixels = torch.zeros(3, 3, 384, 288, requires_grad=True)
        samples = [object() for _ in range(3)]
        graph = PoseGraph(pose, [3], False)
        structures = SimpleNamespace(InstanceData=SimpleNamespace)
        with patch.dict(sys.modules, {"mmengine.structures": structures}):
            results = graph(pixels, samples)
        self.assertEqual(graph.replays, {3: 0})
        self.assertIs(pose.head.forward.call_args.args[0], pixels)
        for (pred, sample), target, row in zip(results, samples, zip(*axes), strict=True):
            self.assertIs(sample, target)
            expected = reference(row)
            np.testing.assert_array_equal(pred.keypoints, expected[0][None])
            np.testing.assert_array_equal(pred.keypoints_simcc, expected[1][None])
            np.testing.assert_array_equal(pred.keypoint_scores, expected[2][None])

    def test_outer_autocast_and_fresh_samples_on_each_replay(self):
        pose, cuda = fake_pose(), fake_cuda()
        graph = PoseGraph(pose, [3], True)
        self.assertFalse(graph.compact_simcc)
        with (patch.object(torch, "cuda", cuda),
              patch.object(torch, "is_autocast_enabled", return_value=True),
              patch.object(torch, "autocast", return_value=nullcontext()) as cast):
            for values, samples in [([1, 2, 3], ["a", "b", "c"]), ([5, 4, 6], ["d", "e", "f"])]:
                inputs = FakeInput(values, shape=(3, 384, 288))
                self.assertEqual(graph(inputs, samples), list(zip(values, samples)))
                pose.add_pred_to_datasample.assert_called_with(values, None, samples)
        expected = call("cuda", enabled=True, dtype=torch.float16, cache_enabled=False)
        self.assertEqual(cast.call_args_list, [expected] * 2)
        self.assertEqual(graph.replays, {3: 2})
        self.assertEqual(graph.captured_batches, (3,))
        self.assertEqual(pose.extract_feat.call_count, 4)
        self.assertEqual(pose.head.call_count, 4)
        self.assertEqual(pose.head.decode.call_count, 2)
        self.assertEqual(pose.add_pred_to_datasample.call_count, 2)

    def test_compact_inside_graph_and_host_transfer_once_per_request_batch(self):
        import simcc
        from simcc_checks import RTMW3DHead, synthetic

        pose, cuda = fake_pose(), fake_cuda()
        pose.head = RTMW3DHead().eval()
        pose.head.forward = Mock(return_value=synthetic(3, torch.float16))
        simcc.install(pose.head)
        graph = PoseGraph(pose, [3], True)
        self.assertTrue(graph.compact_simcc)
        structures = SimpleNamespace(InstanceData=SimpleNamespace)
        with (patch.dict(sys.modules, {"mmengine.structures": structures}),
              patch.object(torch, "cuda", cuda),
              patch.object(torch, "autocast", return_value=nullcontext()),
              patch.object(simcc, "compact", wraps=simcc.compact) as compact,
              patch.object(simcc, "decode_compact", wraps=simcc.decode_compact) as restore):
            for samples in (list("abc"), list("def")):
                results = graph(FakeInput(0, shape=(3, 384, 288)), samples)
                self.assertEqual([sample for _, sample in results], samples)
        # 워밍업 3회와 캡처 1회만 Python 축약 함수를 호출하고 복원은 실제 호출당 한 번 한다.
        self.assertEqual(compact.call_count, 4)
        self.assertEqual(restore.call_count, 2)
        self.assertEqual(restore.call_args.args[1].shape, (3, 133, 4))
        self.assertEqual(graph.replays, {3: 2})

    def test_reject_training_flip_heatmaps_and_missing_samples(self):
        for cfg in ({"flip_test": True}, {"output_heatmaps": True}):
            pose = fake_pose()
            pose.test_cfg = cfg
            with self.assertRaises(ValueError):
                PoseGraph(pose, [3], False)
        pose = fake_pose()
        pose.training = True
        with self.assertRaises(ValueError):
            PoseGraph(pose, [3], False)
        pose.training = False
        with self.assertRaises(ValueError):
            PoseGraph(pose, [3], False)(FakeInput([1, 2, 3]), [object()])
        pose.extract_feat.assert_not_called()

    def test_detector_size_stays_eager_and_failed_replay_skips_decode(self):
        pose, cuda = fake_pose(), fake_cuda()
        graph = PoseGraph(pose, [3], False)
        with patch.object(torch, "cuda", cuda), patch.object(torch, "autocast", return_value=nullcontext()):
            graph(FakeInput([1, 2, 3]), list("abc"))
            cuda.CUDAGraph.assert_not_called()
            cuda.CUDAGraph.return_value.replay.side_effect = RuntimeError("실행 실패")
            with self.assertRaisesRegex(RuntimeError, "실행 실패"):
                graph(FakeInput([4, 5, 6], shape=(3, 384, 288)), list("def"))
        self.assertEqual(graph.failed_batches, (3,))
        pose.head.decode.assert_called_once()
        pose.add_pred_to_datasample.assert_called_once_with([1, 2, 3], None, list("abc"))


if __name__ == "__main__":
    unittest.main()
