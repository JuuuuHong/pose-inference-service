"""OpenCV의 1/32 격자, 바깥 테두리, 패딩, 배치 순서와 반올림을 검사한다."""

import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch


AVAILABLE = all(find_spec(n) is not None for n in ("numpy", "cv2", "torch"))
if AVAILABLE:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cv2
    import numpy as np
    import torch
    import warp_review as warp
    from native_cpu import pose_input


@unittest.skipUnless(AVAILABLE, "OpenCV·PyTorch 환경 필요")
class WarpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(cv2.setNumThreads, cv2.getNumThreads())
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        cls.rule = warp.calibrate()

    def check(self, images, boxes, reuse=False):
        boxes = np.asarray(boxes, np.float32)
        shapes = [im.shape[:2] for im in images]
        canvas = (640, 640) if reuse else None
        p = warp.plan(shapes, boxes, self.rule, canvas=canvas)
        if reuse:
            src = np.full((len(images), *canvas, 3), 114, np.uint8)
            for row, im in zip(src, images, strict=True):
                h, w = im.shape[:2]
                row[:h, :w] = im
        else:
            src = np.concatenate([im.reshape(-1, 3) for im in images])
        out = p.run(torch.from_numpy(src))
        self.assertTrue(out.is_contiguous())
        self.assertEqual(tuple(out.shape), (len(images), 384, 288, 3))
        self.assertEqual(out.dtype, torch.uint8)
        for i, (im, box) in enumerate(zip(images, boxes, strict=True)):
            rgb, center, scale = pose_input(im, box)
            np.testing.assert_array_equal(out[i].numpy(), rgb)
            np.testing.assert_array_equal(p.center[i], center)
            np.testing.assert_array_equal(p.scale[i], scale)
        return p

    def test_all_bilinear_weights_zero_border_and_channel_order(self):
        image = np.uint8([[[0, 1, 255], [237, 19, 84]], [[7, 254, 11], [255, 0, 132]]])
        # 모든 분수 격자 조합을 내부와 네 방향 바깥에서 반복한다.
        x = np.arange(warp.W, dtype=np.int32) % 128 - 32
        y = np.arange(warp.H, dtype=np.int32) % 128 - 32
        table = np.concatenate((np.int32([0, 2, 2, 2]), x, y))[None]
        result = warp.warp_rgb(torch.from_numpy(image.reshape(-1, 3)), torch.from_numpy(table))
        gx, gy = np.meshgrid(x.astype(np.float32)/32, y.astype(np.float32)/32)
        expected = cv2.remap(image, gx, gy, cv2.INTER_LINEAR)
        np.testing.assert_array_equal(result[0].numpy(), expected[:, :, ::-1])

    def test_fractional_and_mixed_origins(self):
        rng = np.random.default_rng(771)
        images = [rng.integers(256, size=(h, w, 3), dtype=np.uint8)
                  for h, w in [(421, 618), (1, 1), (215, 119), (17, 223), (300, 321)]]
        boxes = [[33.491863, 95.41028, 234.35176, 188.32976], [0, 0, 1, 1],
                 [-70.8, -17.3, 187.63, 98.3], [3.9, 3, 201, 17], [31.125, 5.5, 31.375, 5.625]]
        self.check(images, boxes)
        self.check(images[::-1], boxes[::-1])

    def test_detector_padding_cannot_leak(self):
        images = [np.full((640, 295, 3), [9, 170, 21], np.uint8),
                  np.full((481, 640, 3), [188, 2, 61], np.uint8)]
        boxes = [[107.3, 507.9, 295, 640], [0, 0, 640, 481]]
        self.check(images, boxes, True)

    def test_hybrid_preserves_order_and_uses_cpu_for_resized_photos(self):
        rng = np.random.default_rng(718)
        images = [rng.integers(256, size=(h, w, 3), dtype=np.uint8)
                  for h, w in [(405, 511), (640, 330), (519, 640), (317, 489)]]
        for order in ((0, 1, 3, 2), (1, 2), (0, 3)):
            batch = [images[i] for i in order]
            src = np.full((len(batch), 640, 640, 3), 114, np.uint8)
            boxes = []
            for dest, im in zip(src, batch, strict=True):
                h, w = im.shape[:2]
                boxes.append([.3, 1.87, w, h-.5])
                if max(h, w) == 640:
                    dest[:h, :w] = im
                else:
                    dest[:] = 0
            boxes = np.asarray(boxes, np.float32)
            result, centers, scales, sent = warp.hybrid(batch, boxes, torch.from_numpy(src), self.rule)
            self.assertLessEqual(sent, result.nbytes)
            for i, (im, box) in enumerate(zip(batch, boxes, strict=True)):
                expected, c, s = pose_input(im, box)
                np.testing.assert_array_equal(result[i].numpy(), expected)
                np.testing.assert_array_equal(centers[i], c)
                np.testing.assert_array_equal(scales[i], s)

    def test_close_to_rounding_transition(self):
        rng = np.random.default_rng(109)
        source = rng.integers(256, size=(640, 640, 3), dtype=np.uint8)
        boxes = [[88.7311, 100.70808, 708.40393, 622.9921],
                 [331.709, 430.2139, 516.885, 559.6024],
                 [590.61505, 155.76985, 813.0424, 207.03606]]
        self.check([source] * len(boxes), boxes, True)

    def test_shear_requires_full_coordinates(self):
        image = np.random.default_rng(305).integers(256, size=(240, 320, 3), dtype=np.uint8)
        forward = np.float64([[.89, .125, 31.84], [-.04, .918, 11.77]])
        cols, rows = warp.deltas(forward, self.rule)
        self.assertIsNone(warp.compact(cols, rows))
        meta = np.int32([0, 320, 240, 320])
        table = torch.from_numpy(np.concatenate((meta, cols.ravel(), rows.ravel()))[None])
        self.assertEqual(table.shape[1], warp.GENERAL)
        out = warp.warp_rgb(torch.from_numpy(image.reshape(-1, 3)), table)
        expected = cv2.warpAffine(image, forward, (288, 384))
        np.testing.assert_array_equal(out[0].numpy(), expected[:, :, ::-1])

    def test_same_plan_new_source_and_no_overwrite(self):
        p = warp.plan([(32, 56)], [[0, 0, 56, 32]], self.rule)
        self.assertEqual(p.table.shape[1], warp.COMPACT)
        src = torch.full((32, 56, 3), 21, dtype=torch.uint8)
        a = p.run(src)
        src.fill_(144)
        b = p.run(src)
        self.assertEqual(a[0, 192, 144, 0].item(), 21)
        self.assertEqual(b[0, 192, 144, 0].item(), 144)

    def test_invalid_inputs_and_calibration(self):
        for boxes in ([], [[3, 4, 1, 2]], [[np.nan, 0, 1, 1]], [[1, 2, 3, 4]] * 2):
            with self.assertRaises(ValueError):
                warp.plan([(64, 48)], boxes, self.rule)
        for shape in ((641, 630), (0, 17), (621.25, 473), (512, 512)):
            with self.assertRaises(ValueError):
                warp.plan([shape], [[1, 2, 30, 45]], self.rule, canvas=(640, 640))
        p = warp.plan([(64, 48)], [[1, 2, 30, 45]], self.rule)
        for tensor in (torch.zeros(64, 48, 3), torch.zeros(12, 10, 3, dtype=torch.uint8),
                       torch.zeros(48, 64, 3, dtype=torch.uint8).transpose(0, 1)):
            with self.assertRaises(ValueError):
                p.run(tensor)
        with patch.object(warp.cv2, "remap", return_value=np.zeros(1, np.uint8)):
            with self.assertRaises(RuntimeError):
                warp.calibrate()


if __name__ == "__main__":
    unittest.main()
