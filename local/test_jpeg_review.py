"""연습 사진을 쓰지 않고 합성 JPEG로 색상·회전·패딩 경계를 확인한다."""

import io
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch


AVAILABLE = all(find_spec(name) is not None for name in ("cv2", "numpy", "PIL"))
if AVAILABLE:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from PIL import Image
    import cv2
    import numpy as np
    import jpeg_review as review


def jpeg(width=35, height=19, mode="RGB", orientation=None, **options):
    pixels = np.random.default_rng(604).integers(256, size=(height, width, 3), dtype=np.uint8)
    image = Image.fromarray(pixels).convert(mode)
    if orientation is not None:
        exif = Image.Exif()
        exif[274] = orientation
        options["exif"] = exif
    out = io.BytesIO()
    image.save(out, "JPEG", **options)
    return out.getvalue()


@unittest.skipUnless(AVAILABLE, "OpenCV·NumPy·Pillow 환경 필요")
class JpegReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = cv2.getNumThreads()
        cv2.setNumThreads(1)
        cls.addClassCleanup(cv2.setNumThreads, threads)
        cls.lib = review.load_turbojpeg()

    def decoder(self):
        if self.lib is None:
            self.skipTest("시스템 TurboJPEG API 없음")
        return self.enterContext(review.Turbo(self.lib))

    def test_com_with_embedded_markers_and_nulls(self):
        data = jpeg()
        with patch.object(review.os, "urandom", return_value=b"\xff\xd9\x00\xff" * 4):
            request = review.with_comment(data)
        self.assertEqual(request[:6], b"\xff\xd8\xff\xfe\x00\x12")
        self.assertEqual(request[22:], data[2:])
        np.testing.assert_array_equal(review.opencv(data), review.opencv(request))
        with self.assertRaises(ValueError):
            review.with_comment(b"empty")

    def test_progressive_sampling_grayscale_and_cmyk(self):
        for code, expected in enumerate(("4:4:4", "4:2:2", "4:2:0")):
            meta = review.metadata(jpeg(progressive=True, subsampling=code))
            self.assertEqual(meta["sampling"], expected)
            self.assertEqual(meta["coding"], "progressive")
        self.assertEqual(review.metadata(jpeg(mode="L"))["sampling"], "GRAY")
        self.assertEqual(review.metadata(jpeg(mode="CMYK"))["mode"], "CMYK")
        self.assertEqual(review.metadata(jpeg(width=641))["resize"], "down")

    def test_rotation_must_not_be_claimed_equivalent(self):
        raw = review.with_comment(jpeg(orientation=6))
        self.assertEqual(review.metadata(raw)["orientation"], 6)
        self.assertEqual(review.opencv(raw).shape, (35, 19, 3))
        self.assertEqual(self.decoder()(raw).shape, (19, 35, 3))

    def test_malformed_cmyk_and_closed_handle(self):
        decoder = self.decoder()
        for raw in (b"invalid", jpeg(mode="CMYK")):
            with self.assertRaises(ValueError):
                decoder(raw)
        raw = jpeg()
        np.testing.assert_array_equal(decoder(raw), review.opencv(raw))
        with review.Turbo(self.lib) as closed:
            closed(raw)
        with self.assertRaises(RuntimeError):
            closed(raw)

    def test_pitched_rows_are_safe_for_pose_and_independent(self):
        decoder = self.decoder()
        for w, h in ((53, 640), (640, 57), (640, 640), (471, 326), (641, 489)):
            raw = review.with_comment(jpeg(w, h, subsampling=0))
            ref, expected = review.opencv(raw, True)
            source, detector = decoder(raw, True)
            self.assertEqual(np.shares_memory(source, detector), max(w, h) == 640)
            self.assertFalse(np.shares_memory(source, decoder(raw, True)[0]))
            np.testing.assert_array_equal(source, ref)
            np.testing.assert_array_equal(detector, expected)
            transform = np.float32([[.8, -.1, -5], [.1, .8, -9]])
            np.testing.assert_array_equal(cv2.warpAffine(source, transform, (288, 384)),
                                          cv2.warpAffine(ref, transform, (288, 384)))

    def test_two_independent_workers(self):
        first, second = self.decoder(), self.decoder()
        self.assertNotEqual(first.handle, second.handle)
        inputs = [review.with_comment(jpeg(37, 11 + n, mode="L" if n % 2 else "RGB",
                                           progressive=bool(n % 3), subsampling=n % 3))
                  for n in range(12)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(lambda: [first(raw) for raw in inputs])
            b = pool.submit(lambda: [second(raw) for raw in reversed(inputs)])
            for raw, x, y in zip(inputs, a.result(), reversed(b.result()), strict=True):
                np.testing.assert_array_equal(x, review.opencv(raw))
                np.testing.assert_array_equal(y, x)


if __name__ == "__main__":
    unittest.main()
