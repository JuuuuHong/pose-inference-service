"""가중치 없이 검출 입력 선처리와 일괄 정규화의 조합을 검사한다."""
import asyncio
import sys
import time
import unittest
from contextlib import asynccontextmanager
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

AVAILABLE = all(find_spec(name) is not None for name in ("torch", "cv2", "numpy"))
if AVAILABLE:
    import numpy as np
    import torch

    if __package__:
        from inference import batch_pixels
        from inference.pipeline import DetectionPipeline
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
        import batch_pixels
        from pipeline import DetectionPipeline


class Detector:
    batch_pixels = True

    def __init__(self):
        self.pre = SimpleNamespace(mean=torch.tensor([7., 9., 11.]).view(3, 1, 1),
                                   std=torch.tensor([2., 3., 5.]).view(3, 1, 1), _channel_conversion=True)

    def __call__(self, images, *, prepared=None):
        return batch_pixels.detector_batch(images, self.pre, prepared=prepared)


@unittest.skipUnless(AVAILABLE, "네이티브 CPU 가상 환경에서 실행하세요.")
class PrefetchPixelsTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.model = Detector()
        self.pipeline = DetectionPipeline(self.model)
        rng = np.random.default_rng(233)
        self.images = [rng.integers(256, size=(h, w, 3), dtype=np.uint8)
                       for h, w in ((37, 51), (23, 29), (63, 41), (71, 71))]

    def prepare(self, image):
        return self.pipeline._prepare(image, time.monotonic() + 5)

    async def test_reordered_partial_batch_normalizes_once_without_second_resize(self):
        # 배치가 확정되기 전에 두 번째 요청이 빠지고 나머지 요청 순서가 바뀐다.
        order = (3, 0, 2)
        expected, expected_meta = self.model([self.images[i] for i in order])
        async with asynccontextmanager(self.pipeline.lifespan)(None):
            loop = asyncio.get_running_loop()
            with patch.object(batch_pixels, "normalize", wraps=batch_pixels.normalize) as normalize:
                inputs = await asyncio.gather(*(self.pipeline.prepare(im, time.monotonic() + 5, loop.create_future())
                                                for im in self.images))
                normalize.assert_not_called()
                with patch.object(batch_pixels, "resize_batch", side_effect=AssertionError):
                    actual, meta = self.pipeline([inputs[i] for i in order])
                normalize.assert_called_once()
        self.assertEqual(meta, expected_meta)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(actual.stride(), expected.stride())
        self.assertIsNotNone(inputs[1].detection.pixels)
        for i in order:
            self.assertIsNone(inputs[i].detection.pixels)

    def test_single_image_and_separate_requests_never_share_buffers(self):
        image = self.images[0]
        first, second = self.prepare(image), self.prepare(image)
        self.assertFalse(np.shares_memory(first.detection.pixels, second.detection.pixels))
        expected, meta = self.model([image])
        for item in (first, second):
            pixels, actual_meta = self.pipeline([item])
            self.assertTrue(torch.equal(pixels, expected))
            self.assertEqual(actual_meta, meta)
            with self.assertRaises(ValueError):
                self.pipeline([item])

    def test_wrong_source_length_and_duplicate_are_rejected(self):
        image = self.images[0]
        item = self.prepare(image)
        with self.assertRaises(ValueError):
            self.model([image.copy()], prepared=[item.detection])
        with self.assertRaises(ValueError):
            self.model([image], prepared=[])
        with self.assertRaises(ValueError):
            self.pipeline([item, item])

    def test_invalid_or_expired_input_stops_before_batching(self):
        with self.assertRaises(ValueError):
            self.prepare(np.zeros((4, 3), dtype=np.uint8))
        with patch.object(self.pipeline, "transform") as resize:
            with self.assertRaises(asyncio.TimeoutError):
                self.pipeline._prepare(self.images[0], time.monotonic() - 1)
            resize.assert_not_called()


if __name__ == "__main__":
    unittest.main()
