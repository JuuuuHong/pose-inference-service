"""CPU에서 원본 NumPy 판정과 비교하고 모의 CUDA로 캡처 경계와 재생을 검사한다."""
import sys
import unittest
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


AVAILABLE = find_spec("torch") is not None
if AVAILABLE:
    import numpy as np
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import peak_graph
    import simcc
    from pose_graph import PoseGraph
    from precision_risk import pose_signals
    from simcc_checks import RTMW3DHead, reference, synthetic
    from test_detector_graph import FakeInput, fake_cuda


def model_for(axes):
    head = RTMW3DHead().eval()
    simcc.install(head)
    head.forward = Mock(return_value=axes)
    pose = SimpleNamespace(training=False, test_cfg={}, head=head, extract_feat=lambda x: x,
                           add_pred_to_datasample=lambda preds, fields, samples: list(zip(preds, samples)))
    return SimpleNamespace(pose=pose, direct=True, half=True, batch_pixels=True,
                           half_stats={"saved_bytes": 1}, pose_graph=PoseGraph(pose, (1, 3), True))


def samples(n, multiplier=1.):
    return [SimpleNamespace(input_scale=np.array([191.324, 276.286], np.float32) * (i + 1) * multiplier)
            for i in range(n)]


def fake_input():
    pixels = FakeInput(0, shape=(3, 384, 288))
    # 모의 CUDA의 환산 계수와 합성 분포는 모두 CPU 텐서다.
    pixels.device = "cpu"
    return pixels


@unittest.skipUnless(AVAILABLE, "로컬 PyTorch 가상 환경에서 실행하세요.")
class PeakGraphTests(unittest.TestCase):
    def setUp(self):
        structs = SimpleNamespace(InstanceData=SimpleNamespace)
        for context in (patch.dict(sys.modules, {"mmengine.structures": structs}),
                        patch.object(torch, "autocast", return_value=nullcontext())):
            context.start()
            self.addCleanup(context.stop)

    def check_result(self, axes, batch, decoded, values):
        keys = ("near_xy", "near_z", "mid_xy", "mid_z", "wide_xy", "wide_z")
        self.assertEqual(set(values), set(keys))
        for array in values.values():
            self.assertEqual(array.shape, (len(batch),))
            self.assertEqual(array.dtype.kind, "f")
        for i, (rows, (prediction, sample)) in enumerate(zip(zip(*axes), decoded, strict=True)):
            self.assertIs(sample, batch[i])
            expected = pose_signals([row.numpy() for row in rows], sample.input_scale)
            np.testing.assert_allclose([values[k][i] for k in keys], [expected[k] for k in keys],
                                       atol=1e-10, rtol=1e-12)
            fields = (prediction.keypoints, prediction.keypoints_simcc, prediction.keypoint_scores)
            for actual, target in zip(fields, reference(rows), strict=True):
                self.assertEqual(actual.dtype, target.dtype)
                np.testing.assert_array_equal(actual, target[None])

    def test_reference_noncontiguous_random_axes_and_eager_batches(self):
        for dtype in (torch.float16, torch.float32):
            for n in (1, 3, 4):
                with self.subTest(dtype=dtype, batch=n):
                    axes, batch = synthetic(n, dtype), samples(n)
                    model = model_for(axes)
                    graph = peak_graph.install(model)
                    self.assertIs(graph, model.pose_graph)
                    pixels = torch.zeros(n, 3, 384, 288, requires_grad=True)
                    with graph.collect() as values:
                        decoded = graph(pixels, batch)
                    self.check_result(axes, batch, decoded, values)
                    self.assertEqual(graph.replays, {1: 0, 3: 0})

    def test_distance_twelve_ties_zero_width_and_nonpositive_scores(self):
        for dtype in (torch.float16, torch.float32):
            axes = tuple(torch.full((1, 133, bins), -1., dtype=dtype) for bins in (576, 768, 576))
            for axis in axes:
                # 거리 11칸까지는 제외하고 12칸부터 포함한다. 동점은 앞쪽 칸을 쓴다.
                axis[0, 0, [25, 36]], axis[0, 0, [37, 75]] = 0., -.0025
                axis[0, 1, [0, 12]], axis[0, 1, -1] = -.01, 0.
                axis[0, 2, -1], axis[0, 2, 7] = 0., -.04
                axis[0, 3, [0, -1]] = 1.
            graph = peak_graph.install(model_for(axes))
            batch = samples(1)
            with graph.collect() as values:
                decoded = graph(torch.zeros(1, 3, 384, 288), batch)
            self.check_result(axes, batch, decoded, values)
            self.assertLess(values["near_z"][0], values["mid_z"][0])
            self.assertLess(values["mid_z"][0], values["wide_z"][0])

    def test_warmup_replay_uses_live_scale_and_keeps_previous_results_independent(self):
        axes, cuda = synthetic(3, torch.float16), fake_cuda()
        model = model_for(axes)
        graph = peak_graph.install(model)
        compute_stats = peak_graph.signals
        with (patch.object(torch, "cuda", cuda),
              patch.object(peak_graph, "signals", wraps=compute_stats) as compute):
            graph(fake_input(), samples(3))
            self.assertIsNone(graph._values)
            self.assertEqual(graph.captured_batches, (3,))
            self.assertEqual(compute.call_count, 4)
            impact = compute.call_args.args[1]
            combined = graph._graphs[3].outputs[1]

            def replay():
                # 모의 CUDA는 캡처된 텐서 연산을 직접 실행하지 않으므로 같은 주소에서 재계산한다.
                stats = compute_stats(axes, impact).flatten().view(torch.uint8)
                combined[-stats.numel():].copy_(stats)

            cuda.CUDAGraph.return_value.replay.side_effect = replay
            graph.forward = Mock(side_effect=AssertionError("재생이 일반 경로로 바뀌었습니다."))
            first, second = samples(3, 2.), samples(3, 3.)
            with graph.collect() as previous:
                initial = graph(fake_input(), first)
            with graph.collect() as current:
                latest = graph(fake_input(), second)
            self.check_result(axes, first, initial, previous)
            self.check_result(axes, second, latest, current)
            self.assertIsNone(graph._values)
            self.assertEqual(model.pose.head.forward.call_count, 4)
            self.assertEqual(graph.replays, {1: 0, 3: 3})
            with self.assertRaises(RuntimeError):
                peak_graph.install(model)

    def test_failed_capture_falls_back_and_replay_error_publishes_nothing(self):
        axes, cuda = synthetic(3, torch.float16), fake_cuda()
        graph = peak_graph.install(model_for(axes))
        batch = samples(3)
        with patch.object(torch, "cuda", cuda):
            cuda.CUDAGraph.side_effect = RuntimeError("캡처 실패")
            with self.assertLogs(level="WARNING"), graph.collect() as values:
                decoded = graph(fake_input(), batch)
            self.check_result(axes, batch, decoded, values)
            self.assertEqual(graph.failed_batches, (3,))
            self.assertEqual(graph.replays[3], 0)
            with graph.collect() as current:
                decoded = graph(fake_input(), batch)
            self.check_result(axes, batch, decoded, current)
            cuda.CUDAGraph.assert_called_once()
            graph = peak_graph.install(model_for(axes))
            cuda.CUDAGraph.side_effect = None
            cuda.CUDAGraph.return_value.replay.side_effect = RuntimeError("재생 실패")
            with self.assertRaisesRegex(RuntimeError, "재생 실패"), graph.collect() as failed:
                graph(fake_input(), batch)
            self.assertFalse(failed)
            self.assertEqual(graph.failed_batches, (3,))
            self.assertEqual(graph.replays[3], 0)

    def test_reject_invalid_model_scale_distribution_and_nested_collection(self):
        axes = synthetic(1, torch.float16)
        model = model_for(axes)
        model.half_stats = None
        with self.assertRaises(ValueError):
            peak_graph.install(model)
        graph, batch = peak_graph.install(model_for(axes)), samples(1)
        pixels = torch.zeros(1, 3, 384, 288)
        with graph.collect() as values:
            with self.assertRaises(RuntimeError), graph.collect():
                pass
            with self.assertRaises(ValueError):
                graph(pixels, samples(3))
            self.assertFalse(values)
        axes[0][0, 1, 2] = -torch.inf
        with self.assertRaises(ValueError), graph.collect() as failed:
            graph(pixels, batch)
        self.assertFalse(failed)
        self.assertIsNone(graph._values)


@unittest.skipUnless(AVAILABLE and find_spec("rtmpose3d"), "서비스 이미지에서 실행하세요.")
class PeakGraphRestoreTests(unittest.TestCase):
    def test_estimate_poses_uses_adjusted_scales_and_original_3d_restore(self):
        from functools import partial
        from batch_pixels import pose_batch
        from model import Model
        from rtmpose3d.pose_estimator import TopdownPoseEstimator3D

        axes = synthetic(3, torch.float16)
        model = model_for(axes)
        pose = model.pose
        pose.head.decoder.root_z = [4.]
        pose.data_preprocessor = SimpleNamespace(mean=torch.zeros((3, 1, 1)), std=torch.ones((3, 1, 1)),
                                                 _channel_conversion=True)
        pose.add_pred_to_datasample = partial(TopdownPoseEstimator3D.add_pred_to_datasample, pose)
        images = [np.zeros((480, 640, 3), np.uint8)] * 3
        boxes = np.array([[0, 0, 128, 300], [10, 20, 310, 180], [180, 17, 190, 39]], np.float32)
        _, batch = pose_batch(images, boxes, pose)
        with patch.object(torch, "autocast", return_value=nullcontext()):
            base, scores = Model.estimate_poses(model, images, boxes, return_scores=True)
            peak_graph.install(model)
            with model.pose_graph.collect() as values:
                result, current = Model.estimate_poses(model, images, boxes, return_scores=True)
        self.assertEqual(result, base)
        np.testing.assert_array_equal(current, scores)
        for i, sample in enumerate(batch):
            expected = pose_signals([axis[i].numpy() for axis in axes], sample.input_scale)
            for key in peak_graph.KEYS:
                self.assertAlmostEqual(values[key][i], expected[key], places=10)


if __name__ == "__main__":
    unittest.main()
