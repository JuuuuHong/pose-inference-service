"""GPU나 원본 모델 없이 혼합 입력 수명, 관절 대조, 실행 인수를 CPU에서 검사한다."""

import io
import sys
import unittest
import weakref
from contextlib import redirect_stderr
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch


AVAILABLE = all(find_spec(n) is not None for n in ("cv2", "numpy", "torch", "onnx"))
if AVAILABLE:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cv2
    import numpy as np
    import torch
    import metal_warp as metal


def write_cpu(detector, table, output):
    """셰이더와 동일한 표와 쓰기 위치를 사용하되 보간은 CPU에서 검증한 텐서 연산이다."""
    rows = metal.warp.warp_rgb(detector.view(-1, 3), table)
    for meta, rgb in zip(table, rows, strict=True):
        output[int(meta[0]) // (640 * 640)].copy_(rgb)


class Sample:
    """사진 중심 픽셀을 관절 값으로 내보내는 소형 대조 모델이다."""
    def __init__(self):
        self.calls = []
        self.buffers = []

    def det(self, pixels):
        self.buffers.append(weakref.ref(pixels))
        self.calls.append("det")
        return pixels[:, 0, 0].clone()

    def boxes(self, outputs, images, inverse):
        self.calls.append("boxes")
        assert tuple(outputs.shape) == (len(images), 3)
        assert inverse.shape == (len(images), 4)
        return [np.float32([.25, .625, im.shape[1]-.5, im.shape[0]-.875]) for im in images]

    def pose(self, pixels):
        self.buffers.append(weakref.ref(pixels))
        self.calls.append("pose")
        result = np.ones((len(pixels), 133, 4), np.float32)
        result[:, :, :3] = pixels[:, 192, 144].numpy()[:, None, :]
        return result

    def coordinates(self, axes, centers, scales, images):
        self.calls.append("coordinates")
        return [(row[:, :2].tolist(), row[:, :3].tolist()) for row in axes]


@unittest.skipUnless(AVAILABLE, "로컬 ONNX 검증 환경 필요")
class MetalWarpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(cv2.setNumThreads, cv2.getNumThreads())
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        cls.rule = metal.warp.calibrate()

    def images(self):
        shapes = [(295, 532), (640, 312), (398, 640), (395, 587)]
        return [np.full((h, w, 3), [21+i, 34+i, 56+i], np.uint8)
                for i, (h, w) in enumerate(shapes)]

    def test_preflight_both_grid_types(self):
        metal.verify_kernel("cpu", self.rule, None)
        metal.verify_kernel("cpu", self.rule, write_cpu)
        with self.assertRaisesRegex(RuntimeError, "다른 사진"):
            metal.verify_kernel("cpu", self.rule, lambda a, b, out: out.fill_(4))

    def test_audit_runs_two_pose_calls_and_releases_original(self):
        for writer in (None, write_cpu):
            base = Sample()
            model = metal.WarpModel(base, self.rule, device="cpu", writer=writer, audit=True)
            marks = []
            images = self.images()
            answers = model(images, marks.append)
            self.assertEqual([row[0][0][0] for row in answers], [56, 57, 58, 59])
            self.assertEqual(base.calls, ["det", "boxes", "pose", "coordinates", "pose", "coordinates"])
            self.assertEqual(marks, ["det_prepare", "det_forward", "pick_boxes", "pose_prepare",
                                     "pose_forward", "coordinates", "audit"])
            self.assertTrue(all(item() is None for item in base.buffers))
            totals = model.release_stats()
            self.assertTrue(metal.audit_passed(totals, 4))
            self.assertEqual(totals["reused"], 2)
            self.assertLess(totals["upload_bytes"], totals["reference_upload_bytes"])
            self.assertFalse(model.release_stats())

    def test_earlier_call_cannot_supply_later_results(self):
        for writer in (None, write_cpu):
            model = metal.WarpModel(Sample(), self.rule, device="cpu", writer=writer)
            images = self.images()
            with patch.object(torch.mps, "synchronize", side_effect=AssertionError("CPU만 허용")):
                first = model(images)
                images[2].fill(163)
                later = model(images[::-1])
                scaled = model([images[0], images[3]])
                reused = model([images[1], images[2]])
            self.assertEqual(first[2][0][0], [58, 36])
            self.assertEqual(later[1][0][0], [163, 163])
            self.assertEqual(scaled[0][0][0], [56, 34])
            self.assertEqual(reused[1][0][0], [163, 163])
            self.assertEqual(model.base.calls.count("pose"), 4)
            self.assertTrue(all(item() is None for item in model.base.buffers))

    def test_audit_detects_pixel_and_pose_changes(self):
        def faulty(detector, table, output):
            write_cpu(detector, table, output)
            output[1, 192, 144, 0] += 1
        model = metal.WarpModel(Sample(), self.rule, device="cpu", writer=faulty, audit=True)
        model(self.images())
        stats = model.release_stats()
        self.assertFalse(metal.audit_passed(stats, 4))
        self.assertEqual(stats["rgb_exact"], 3)
        self.assertEqual(stats["max_rgb_delta"], 1)
        self.assertEqual(stats["bins_exact"], 3)
        self.assertEqual(stats["pose_exact"], 3)
        self.assertEqual(stats["center_exact"], 4)
        self.assertEqual(stats["scale_exact"], 4)

    def test_error_does_not_reuse_partial_input(self):
        def unsupported(*args):
            raise NotImplementedError("unsupported")
        model = metal.WarpModel(Sample(), self.rule, device="cpu", writer=unsupported)
        with self.assertRaisesRegex(RuntimeError, "정수 RGB"):
            model(self.images())
        self.assertTrue(all(item() is None for item in model.base.buffers))
        model.writer = write_cpu
        self.assertEqual(len(model(self.images())), 4)
        self.assertEqual(model.release_stats()["images"], 4)

    def test_argument_modes(self):
        audit = metal.parse_args(["--audit", "--limit", "1000", "--seed", "541", "--batch", "4"])
        self.assertEqual((audit.kernel, audit.seed, audit.batch, audit.audit), ("shader", 541, [4], True))
        trial = metal.parse_args(["--compact", "--http-only", "--rps", "10", "--seconds", "100",
                                  "--kernel", "tensor", "--det-fp16", "features", "--half", "pose"])
        self.assertEqual(trial.rps, [10.])
        self.assertEqual(trial.seconds, 100)
        self.assertEqual(trial.scopes, {"det": "features"})
        for argv in (["--http-only"], ["--audit", "--rps", "10"], ["--batch", "0"],
                     ["--rps", "nan"], ["--limit", "1001"], ["--preconvert"],
                     ["--half", "pose", "--pose-fp16", "head"]):
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                metal.parse_args(argv)


if __name__ == "__main__":
    unittest.main()
