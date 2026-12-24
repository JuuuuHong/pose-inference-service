"""합성 분포로 SimCC 축약 경로를 검증한다. 모델 가중치와 GPU가 필요 없다."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

source = Path(__file__).resolve().parent.parent / "inference"
sys.path.insert(0, str(source) if source.is_dir() else "/app")
from simcc import compact, decode_compact, install, is_installed


class SimCC3DLabel:
    input_size = (288, 384, 288)
    simcc_split_ratio = 2.
    z_range = 2.1744869
    use_dark = False


class RTMW3DHead(torch.nn.Module):
    input_size = (288, 384, 288)
    simcc_split_ratio = 2.
    out_channels = 133

    def __init__(self):
        super().__init__()
        self.decoder = SimCC3DLabel()


def reference(axes):
    # 기준 코드처럼 각 축을 NumPy에서 따로 읽어 한 사진씩 복원한다.
    x, y, z = (axis.numpy() for axis in axes)
    indices = np.stack([np.argmax(a, axis=1) for a in (x, y, z)], axis=-1).astype(np.float32)
    scores = np.minimum(x.max(axis=1), y.max(axis=1))
    indices[scores <= 0] = -1
    indices /= 2.
    points = indices.copy()
    points[:, 2] = (points[:, 2] / 144. - 1) * 2.1744869
    return points, indices, scores


def synthetic(batch, dtype):
    generator = torch.Generator().manual_seed(7919)
    # 배치 끝에서도 올바른 사진과 축을 참조하는지 보도록 비연속 뷰를 쓴다.
    return tuple(torch.randn((batch, n, 133), generator=generator).to(dtype).transpose(1, 2)
                 for n in (576, 768, 576))


class SimCCChecks(unittest.TestCase):
    def setUp(self):
        self.head = RTMW3DHead().eval()
        install(self.head)
        # 네이티브 맥에는 MMEngine이 없으므로 필드 저장 객체만 대체한다.
        try:
            import mmengine.structures
        except ModuleNotFoundError:
            structures = SimpleNamespace(InstanceData=SimpleNamespace)
            modules = patch.dict(sys.modules, {"mmengine.structures": structures})
            modules.start()
            self.addCleanup(modules.stop)

    def test_batch_matches_original_numpy_decoder(self):
        for dtype in (torch.float16, torch.float32):
            for n in (1, 3):
                with self.subTest(dtype=dtype, batch=n):
                    axes = synthetic(n, dtype)
                    preds = self.head.decode(axes)
                    self.assertEqual(len(preds), n)
                    for pred, sample in zip(preds, zip(*axes), strict=True):
                        fields = (pred.keypoints, pred.keypoints_simcc, pred.keypoint_scores)
                        for actual, expected in zip(fields, reference(sample), strict=True):
                            self.assertEqual(actual.dtype, expected.dtype)
                            np.testing.assert_array_equal(actual, expected[None])
                        self.assertFalse(np.shares_memory(pred.keypoints, pred.keypoints_simcc))

    def test_zero_negative_ties_and_last_bin(self):
        x, y, z = (torch.full((1, 133, n), -2., dtype=torch.float16) for n in (576, 768, 576))
        x[0, 0, 3], y[0, 0, 7] = 0., 1.
        x[0, 1, 3], y[0, 1, 7] = 1., -1.
        x[0, 2, [3, 19]], y[0, 2, [7, 8]], z[0, 2, [12, 20]] = .25, .5, -1.
        x[0, -1, -1], y[0, -1, -1], z[0, -1, -1] = 1., .125, 2.
        output = compact((x, y, z))
        self.assertEqual(output[0, 0].tolist(), [-1., -1., -1., 0.])
        self.assertEqual(output[0, 1].tolist(), [-1., -1., -1., -1.])
        self.assertEqual(output[0, 2].tolist(), [3., 7., 12., .25])
        self.assertEqual(output[0, -1].tolist(), [575., 767., 575., .125])
        pred, = self.head.decode((x, y, z))
        np.testing.assert_array_equal(pred.keypoints_simcc[0, 0], [-.5, -.5, -.5])
        np.testing.assert_array_equal(pred.keypoints_simcc[0, -1], [287.5, 383.5, 287.5])
        self.assertAlmostEqual(pred.keypoints[0, -1, 2], (287.5 / 144 - 1) * 2.1744869, places=6)

    def test_packed_size_and_dtype(self):
        for dtype in (torch.float16, torch.float32):
            axes = synthetic(2, dtype)
            result = compact(axes)
            self.assertEqual(result.dtype, dtype)
            self.assertEqual(result.device, axes[0].device)
            self.assertEqual(result.shape, (2, 133, 4))
            self.assertTrue(result.is_contiguous())
            self.assertEqual(sum(t.numel() for t in axes), 480 * result.numel())

    def test_invalid_batch_or_axes(self):
        x, y, z = synthetic(2, torch.float32)
        for bad in ((x[:0], y[:0], z[:0]), (x, y[:1], z), (x[:, :132], y, z),
                    (x, y[:, :, :-1], z), (x, y, z.half()), (x[0], y[0], z[0])):
            with self.assertRaises(ValueError):
                compact(bad)

    def test_install_is_local_and_requires_supported_codec(self):
        other = RTMW3DHead()
        self.assertTrue(is_installed(self.head))
        self.assertFalse(is_installed(other))
        self.assertFalse(hasattr(other, "decode"))
        other.decode = self.head.decode
        self.assertFalse(is_installed(other))
        other.decoder.use_dark = True
        with self.assertRaises(ValueError):
            install(other)
        other.decoder = None
        with self.assertRaises(ValueError):
            install(other)
        with self.assertRaises(ValueError):
            install(SimpleNamespace())

    def test_reuse_of_compact_buffer_preserves_previous_results(self):
        for dtype in (torch.float16, torch.float32):
            axes = synthetic(2, dtype)
            expected = self.head.decode(axes)
            packed = compact(axes)
            actual = decode_compact(self.head, packed)
            packed.fill_(-1)
            for a, b in zip(actual, expected, strict=True):
                for key in ("keypoints", "keypoints_simcc", "keypoint_scores"):
                    np.testing.assert_array_equal(getattr(a, key), getattr(b, key))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
