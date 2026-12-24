"""모형과 루프백 HTTP로 도착별 접수 한도, 보류 및 포화 대기를 확인한다."""
import asyncio
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer


# 공용 서버가 이미 로드된 환경에서도 이 시험과 같은 묶음에 있는 사본을 검사한다.
spec = spec_from_file_location("admission_server", Path(__file__).resolve().parents[1] / "inference/server.py")
server = module_from_spec(spec)
spec.loader.exec_module(server)


def predict(items):
    return [([[i, 1]], [[i, 1, 2]]) for i in items]


def admission(*, pipeline=None, wait=0, **settings):
    args = dict(batch_size=4, pending_batches=2, detect=list)
    args.update(settings)
    return server.PendingAdmission(server.Batcher(predict, **args), pipeline, wait)


class LimitTests(unittest.TestCase):
    def test_limit_is_separate_from_capacity(self):
        slot = admission()
        b = slot.batcher
        b.worker = SimpleNamespace(done=lambda: False)
        b.active.update(range(7))
        b.running.update((6, 7))
        slot.adjust((1, 0))
        self.assertEqual((slot.limit, b.capacity, b.queue.maxsize), (8, 12, 12))
        self.assertTrue(slot.full())
        b.running.remove(7)
        self.assertFalse(slot.full())
        b.active.update(range(10))
        self.assertTrue(slot.full())
        slot.adjust(None)
        self.assertFalse(slot.full())
        self.assertEqual((slot.limit, len(b.active), len(b.running)), (12, 10, 1))

    def test_only_supported_policies_and_servers(self):
        slot = admission()
        b = slot.batcher
        for delay in range(51):
            slot.adjust((1, delay))
            self.assertEqual((slot.limit, b.overload_wait), (8, delay / 1000))
        for value in ((), (1,), (1, 0, 0), (2, 1), (0, 0), (3, 0), (1, -1), (1, 51),
                      (True, 0), (1, False), (1., 0), (2, 0.), ("1", 0), [1, 0], 1, {}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                slot.adjust(value)
            self.assertEqual((slot.limit, b.overload_wait), (8, .05))
        slot.adjust((2, 0))
        self.assertEqual((slot.limit, b.overload_wait), (12, 0.))
        for settings in (dict(detect=None), dict(pending_batches=1), dict(wait=1),
                         dict(adaptive_wait=False), dict(adaptive_wait=1), dict(overload_wait_ms=5),
                         dict(pipeline=object())):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                admission(**settings).adjust((1, 5))

    def test_observer_preserves_static_overload(self):
        slot = admission(pending_batches=1, overload_wait_ms=35)
        b = slot.batcher
        b.last_overload = 5.
        b.rejected_inflight = True
        slot.adjust(None)
        self.assertEqual((slot.limit, b.overload_wait, b.last_overload, b.rejected_inflight),
                         (8, .035, 5., True))


class AdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def until(self, condition):
        async def poll():
            while not condition():
                await asyncio.sleep(.001)
        await asyncio.wait_for(poll(), 1)

    async def serve(self, *, callback, **settings):
        options = dict(batch_size=2, pending_batches=2, detect=list, wait_ms=0)
        options.update(settings)
        app = server.create_app(options.pop("predict", predict), options.pop("decode", lambda data: data[-1]),
                                on_arrival=callback, **options)
        self.b = app.cleanup_ctx[-1].__self__
        self.handler = next(route.handler for route in app.router.routes() if route.method == "POST")
        self.client = TestClient(TestServer(app, host="127.0.0.1"))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def send(self, i):
        async with self.client.post("/infer", data=b"\xff\xd8" + bytes([i]),
                                    headers={"X-Request-Id": str(i)}) as response:
            if response.status == 200:
                self.assertEqual(await response.json(), dict(request_id=str(i), keypoints_2d=[[i, 1]],
                                                            keypoints_3d=[[i, 1, 2]]))
            if response.status == 503:
                self.assertEqual(await response.read(), b"")
            return response.status

    async def test_legacy_observer_on_single_worker(self):
        started, release = threading.Event(), threading.Event()
        arrivals = []

        def block(items):
            started.set()
            release.wait(3)
            return predict(items)

        await self.serve(callback=arrivals.append, predict=block, detect=None, pending_batches=0,
                         batch_size=1, overload_wait_ms=35)
        first = asyncio.create_task(self.send(1))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            self.assertEqual(await self.send(2), 503)
            self.assertTrue(self.b.rejected_inflight)
        finally:
            release.set()
        self.assertEqual(await first, 200)
        self.assertEqual(len(arrivals), 2)
        self.assertLessEqual(arrivals[0], arrivals[1])
        self.assertIsNotNone(self.b.last_overload)

    async def test_shrink_and_reopen_without_reordering_accepted_jobs(self):
        release = threading.Event()
        detected, decoded, queued, arrivals = [], [], [], []
        policy = (2, 0)

        def observe(now):
            arrivals.append(now)
            return policy

        def detect(items):
            detected.extend(items)
            if 1 in items:
                release.wait(3)
            return items

        def decode(data):
            decoded.append(data[-1])
            return data[-1]

        await self.serve(callback=observe, detect=detect, decode=decode)
        original = self.b.enqueue

        def track(job):
            original(job)
            queued.append(job.image)

        async def accept(i):
            requests.append(asyncio.create_task(self.send(i)))
            await self.until(lambda: i in queued)

        requests = []
        try:
            with patch.object(self.b, "enqueue", track):
                for i in range(1, 6):
                    await accept(i)
                await self.until(lambda: detected == [1])
                policy = (1, 50)
                self.assertEqual(await self.send(6), 503)
                self.assertTrue(self.b.rejected_inflight)
                self.assertEqual((len(self.b.active), self.b.capacity, self.b.queue.maxsize), (5, 6, 6))
                policy = (2, 0)
                await accept(7)
                self.assertFalse(self.b.rejected_inflight)
                self.assertEqual(await self.send(8), 503)
        finally:
            release.set()
        self.assertEqual(await asyncio.gather(*requests), [200] * 6)
        self.assertEqual([1, 2, 3, 4, 5, 7], detected)
        self.assertEqual(decoded, detected)
        self.assertEqual(len(arrivals), 8)
        self.assertEqual(self.b.stats["overload_batches"], 0)
        self.assertIsNone(self.b.last_overload)
        self.assertFalse(self.b.active or self.b.running or self.b.responding)
        self.assertEqual((await self.client.get("/health")).status, 200)

    async def test_timeout_and_cancelled_decode_count_until_finished(self):
        release = threading.Event()
        seen = []

        def decode(data):
            seen.append(data[-1])
            if data[-1] <= 2:
                release.wait(3)
            return data[-1]

        async def read():
            return b"\xff\xd8\x01"

        await self.serve(callback=lambda now: (1, 0), decode=decode, batch_size=1, timeout=.15)
        try:
            first = asyncio.create_task(self.handler(SimpleNamespace(read=read, headers={"X-Request-Id": "1"})))
            await self.until(lambda: seen == [1])
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            self.assertEqual(await self.send(2), 504)
            self.assertEqual(len(self.b.detached_decodes), 2)
            self.assertEqual(await self.send(3), 503)
            self.assertEqual(seen, [1, 2])
        finally:
            release.set()
        await self.until(lambda: not self.b.active)
        self.assertEqual(await self.send(4), 200)
        self.assertFalse(self.b.detached_decodes or self.b.active or self.b.running or self.b.responding)

    async def test_busy_limit_waits_for_refill_only_after_rejection(self):
        groups, release = [], threading.Event()
        policy = (1, 50)

        def detect(items):
            groups.append(items)
            if items == [1]:
                release.wait(3)
            return items

        await self.serve(callback=lambda now: policy, detect=detect, overload_window_ms=1000)
        requests = []
        try:
            for i in range(1, 5):
                requests.append(asyncio.create_task(self.send(i)))
                if i <= 2:
                    await self.until(lambda: len(self.b.running) == i)
                else:
                    await self.until(lambda: self.b.queue.qsize() == i - 2)
            self.assertEqual(self.b.stats["overload_batches"], 0)
            self.assertFalse(self.b.rejected_inflight)
            self.assertEqual(await self.send(5), 503)
            self.assertTrue(self.b.rejected_inflight)
            self.assertIsNone(self.b.last_overload)
        finally:
            release.set()
        self.assertEqual(await asyncio.gather(*requests), [200] * 4)
        self.assertIsNotNone(self.b.last_overload)
        self.assertEqual(groups, [[1], [2], [3, 4]])

        # 이전 거절 뒤에만 비어 있는 자리를 다음 요청으로 채울 수 있다.
        wake, waiting = self.b.overload_wake, asyncio.Event()
        original = wake.wait

        async def watch():
            waiting.set()
            await original()

        with patch.object(wake, "wait", side_effect=watch):
            sixth = asyncio.create_task(self.send(6))
            await asyncio.wait_for(waiting.wait(), 1)
            self.assertEqual(await self.send(7), 200)
            self.assertEqual(await sixth, 200)
        self.assertEqual(groups[-1], [6, 7])
        policy = None
        self.assertEqual(await self.send(8), 200)
        self.assertIsNone(self.b.last_overload)
        self.assertEqual(groups[-1], [8])

    async def test_recovery_interrupts_only_overload_wait(self):
        slot = admission()
        b = slot.batcher
        slot.adjust((1, 50))

        def make(i):
            now = time.monotonic()
            return server.Job(i, now, now + 1, asyncio.get_running_loop().create_future())

        first = make(1)
        b.enqueue(first)
        self.assertEqual(await b.collect(), [first])
        self.assertEqual(b.stats["overload_batches"], 0)
        b.last_overload = time.monotonic()
        wake = b.overload_wake
        second = make(2)
        b.enqueue(second)

        async def recover():
            self.assertFalse(wake.is_set())
            slot.adjust((2, 0))
            self.assertTrue(wake.is_set())

        with patch.object(wake, "wait", side_effect=recover) as wait:
            self.assertEqual(await b.collect(), [second])
            wait.assert_awaited_once()
        self.assertIsNone(b.last_overload)
        self.assertEqual(b.stats["overload_batches"], 1)
        self.assertEqual((slot.limit, b.overload_wait), (12, 0.))

    async def test_invalid_callback_result_is_rejected_before_decode(self):
        await self.serve(callback=lambda now: (1, True))
        with self.assertRaisesRegex(ValueError, "정수 쌍"):
            await self.handler(SimpleNamespace(headers={"X-Request-Id": "x"}))
        self.assertFalse(self.b.active or self.b.running or self.b.responding)


if __name__ == "__main__":
    unittest.main()
