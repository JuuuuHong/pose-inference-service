"""포화 시 접수 전 보류한 요청의 수명과 응답 신원을 검증한다."""
import asyncio
from collections import Counter
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer

from inference.server import PendingAdmission, create_app


class PendingAdmissionTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.busy = object()
        self.stopped = False
        self.b = SimpleNamespace(capacity=1, active={self.busy}, running=set(), stats=Counter(),
                                 worker=SimpleNamespace(done=lambda: self.stopped))
        self.pipe = SimpleNamespace(running=set())
        self.slot = PendingAdmission(self.b, self.pipe, 1000)

    def test_bad_wait(self):
        for value in (-1, 2001, .5, True, "1", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                PendingAdmission(self.b, None, value)

    async def put(self, timeout=2):
        item = asyncio.get_running_loop().create_future()
        waiter = asyncio.create_task(self.slot.hold(item, time.monotonic() + timeout))
        await asyncio.sleep(0)
        return item, waiter

    async def test_replacement_and_reservation(self):
        old, first = await self.put()
        new, second = await self.put()
        self.assertFalse(await first)
        self.assertEqual(self.b.stats["admission_replaced"], 1)
        self.b.active.clear()
        self.slot.promote()
        self.assertEqual(self.b.active, {new})
        self.assertTrue(self.slot.full())
        self.assertTrue(await second)
        self.assertIsNone(self.slot.pending)
        self.assertNotIn(old, self.b.active)

    async def test_pending_cancel_and_deadline(self):
        _, ignored = await self.put()
        ignored.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await ignored
        self.assertIsNone(self.slot.pending)
        _, late = await self.put(.01)
        self.assertFalse(await asyncio.wait_for(late, .5))
        self.assertIsNone(self.slot.pending)
        self.b.active.clear()
        self.slot.promote()
        self.assertFalse(self.b.active)

    async def test_worker_and_pipeline_occupy_only_one_place(self):
        value, waiting = await self.put()
        self.b.running.add(self.busy)
        self.pipe.running.add(self.busy)
        self.b.active.clear()
        self.slot.promote()
        self.b.running.clear()
        self.slot.promote()
        self.assertFalse(waiting.done())
        self.assertTrue(self.slot.full())
        self.pipe.running.clear()
        self.slot.promote()
        self.assertTrue(await waiting)
        self.assertEqual(self.b.active, {value})
        self.stopped = True
        self.b.active.clear()
        self.assertTrue(self.slot.full())
        self.assertFalse(await self.slot.hold(object(), time.monotonic() + .1))

    async def test_late_timer_does_not_promote_expired_request(self):
        _, result = await self.put()
        self.b.active.clear()
        with patch("inference.server.time.monotonic", return_value=time.monotonic() + 3):
            self.slot.promote()
        self.assertFalse(await result)
        self.assertFalse(self.b.active)

    async def test_http_rejects_superseded_request_before_decode(self):
        ready, release = threading.Event(), threading.Event()
        decoded, timings = [], []
        held = asyncio.Event()
        original = PendingAdmission.hold

        def predict(items):
            if items == [1]:
                ready.set()
                release.wait(3)
            return [([[i, 1]] * 133, [[0, 2, i]] * 133) for i in items]

        def decode(blob):
            decoded.append(blob[-1])
            return blob[-1]

        async def notice(slot, future, deadline):
            held.set()
            return await original(slot, future, deadline)

        app = create_app(predict, decode, batch_size=1, pending_batches=0,
                         admission_ms=1500, on_timing=lambda status, row: timings.append(row))
        async with TestClient(TestServer(app)) as client:
            async def send(i):
                return await client.post("/infer", data=b"\xff\xd8" + bytes([i]),
                                         headers={"X-Request-Id": str(i)})

            first = asyncio.create_task(send(1))
            try:
                self.assertTrue(await asyncio.to_thread(ready.wait, 1))
                with patch.object(PendingAdmission, "hold", notice):
                    old = asyncio.create_task(send(2))
                    await asyncio.wait_for(held.wait(), 1)
                    last = asyncio.create_task(send(3))
                    self.assertEqual((await asyncio.wait_for(old, 1)).status, 503)
                    self.assertEqual(decoded, [1])
                    self.assertEqual((await client.get("/health")).status, 200)
            finally:
                release.set()
            for request, i in [(first, 1), (last, 3)]:
                response = await asyncio.wait_for(request, 2)
                self.assertEqual(response.status, 200)
                obj = await response.json()
                self.assertEqual(obj["request_id"], str(i))
                self.assertEqual(obj["keypoints_2d"][0], [i, 1])
            self.assertEqual(decoded, [1, 3])
            self.assertGreater(timings[-1]["admission"], 0)


if __name__ == "__main__":
    unittest.main()
