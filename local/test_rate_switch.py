"""실제 사용자 요청 내용은 보지 않고 부하 전환과 수용량만 검증한다."""
import asyncio
import unittest
from unittest.mock import Mock

from inference.server import Batcher, RateSwitch, create_app


class RateSwitchTest(unittest.IsolatedAsyncioTestCase):
    def test_rate_hysteresis_both_directions_and_expiration(self):
        control = RateSwitch()
        for n, size in ((1, 2), (5, 2), (6, 4), (4, 4), (3, 2), (5, 2), (40, 8),
                        (32, 8), (31, 4), (4, 4), (3, 2)):
            control.accepted.clear()
            control.accepted.extend([99.5] * n)
            self.assertEqual(control.select(100, 1), size)
        self.assertEqual(control.select(100, 3), 4)
        control.last_rejection = 100
        self.assertEqual(control.select(100.999, 1), 8)
        self.assertEqual(control.select(101, 1), 2)
        self.assertFalse(control.accepted)

    async def test_capped_admission_and_no_switch_for_static_model(self):
        control = RateSwitch()
        control.accepted.extend([100] * 10000)
        self.assertEqual(len(control.accepted), 64)
        self.assertEqual(control.select(100, 1), 8)
        self.assertIsNone(Batcher(Mock()).switch)
        settings = dict(batch_size=8, pending_batches=0, overload_wait_ms=35, low_predict=Mock())
        self.assertEqual(Batcher(Mock(), **settings).capacity, 8)
        for change in (dict(batch_size=4), dict(pending_batches=1), dict(overload_wait_ms=0),
                       dict(adaptive_wait=False), dict(wait_ms=5), dict(detect=Mock())):
            with self.assertRaises(ValueError):
                Batcher(Mock(), **{**settings, **change})
        with self.assertRaises(ValueError):
            create_app(Mock(), Mock(), pipeline=Mock(), **settings)

    async def test_low_load_cannot_exceed_two_images(self):
        from inference.server import Job
        loop = asyncio.get_running_loop()
        now = loop.time()
        batcher = Batcher(Mock(), batch_size=8, pending_batches=0, low_predict=Mock(), overload_wait_ms=35)
        for i in range(2):
            batcher.enqueue(Job(i, now, now + 5, loop.create_future()))
        jobs = await batcher.collect()
        self.assertEqual((batcher.switch.mode, len(jobs)), ("low", 2))
        for i in range(6):
            batcher.enqueue(Job(i, now, now + 5, loop.create_future()))
        jobs = await batcher.collect()
        self.assertEqual((batcher.switch.mode, len(jobs)), ("middle", 4))
        self.assertEqual(batcher.queue.qsize(), 2)
