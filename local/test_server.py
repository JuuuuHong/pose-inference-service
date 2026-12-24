"""작은 모형으로 접수 자리의 소유권과 실제 실행 직전의 시한 검사를 확인한다."""
import asyncio
from concurrent.futures import Executor, Future
from contextlib import AsyncExitStack, asynccontextmanager
import json
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aiohttp import web

from inference import server
from inference.pipeline import DetectionPipeline


class Tracking(set):
    """HTTP와 추론 경로가 같은 자리를 두 번 반환하는지 기록한다."""
    def __init__(self):
        super().__init__()
        self.released = []

    def remove(self, reply):
        self.released.append(reply)
        super().remove(reply)


class Held(Executor):
    """실행기 앞에서 기다리는 작업을 모의 시계가 바뀐 뒤 한 번만 실행한다."""
    def __init__(self):
        self.submitted = asyncio.Event()

    def submit(self, fn, *args):
        self.call, self.args, self.future = fn, args, Future()
        self.submitted.set()
        return self.future

    def start(self):
        try:
            value = self.call(*self.args)
        except Exception as error:
            self.future.set_exception(error)
        else:
            self.future.set_result(value)


def predict(images):
    return [([[i, 0]] * 133, [[0, i, 1]] * 133) for i in images]


class ServerReleaseTest(unittest.IsolatedAsyncioTestCase):
    async def start(self, decode=lambda raw: raw[-1], **options):
        app = server.create_app(options.get("pipeline") or predict, decode, batch_size=1,
                                pending_batches=0, **options)
        self.b = app.cleanup_ctx[-1].__self__
        self.b.active = Tracking()
        stack = AsyncExitStack()
        self.addAsyncCleanup(stack.aclose)
        for ctx in app.cleanup_ctx:
            await stack.enter_async_context(asynccontextmanager(ctx)(app))
        self.handler = next(r.handler for r in app.router.routes() if r.method == "POST")

    async def request(self, i):
        async def read():
            return b"\xff\xd8" + bytes([i])
        return await self.handler(SimpleNamespace(read=read, headers={"X-Request-Id": str(i)}))

    def job(self, value, now=None):
        start = time.monotonic() if now is None else now
        return server.Job(value, start, start + 1, asyncio.get_running_loop().create_future())

    async def test_model_completion_reserves_pending_slot_before_serialization(self):
        await self.start()
        b = self.b
        admission = server.PendingAdmission(b, None, 1000)
        item, next_item = self.job(7), self.job(8)
        b.active.add(item.reply)
        waiting = asyncio.create_task(admission.hold(next_item.reply, next_item.deadline))
        await asyncio.sleep(0)
        await b.process([item])
        self.assertEqual(b.active, {next_item.reply})
        self.assertEqual(b.responding, {item.reply})
        self.assertIsNone(item.image)
        self.assertTrue(await waiting)
        self.assertEqual(item.reply.result(), predict([7])[0])
        b.release(item.reply)
        self.assertEqual(b.active, {next_item.reply})
        self.assertTrue(admission.full())
        b.release(next_item.reply)
        self.assertEqual(b.active.released, [item.reply, next_item.reply])
        self.assertFalse(b.active or b.responding)

    async def test_slow_responses_cannot_accumulate_unbounded_results(self):
        await self.start()
        b = self.b
        admission = server.PendingAdmission(b, None, 0)
        for i in (1, 2):
            job = self.job(i)
            self.assertFalse(admission.full())
            b.active.add(job.reply)
            await b.process([job])
            if i == 1:
                previous = job
        self.assertEqual(b.responding, {previous.reply})
        self.assertEqual(b.active, {job.reply})
        self.assertTrue(admission.full())
        self.assertIsNone(job.image)
        self.assertIsNone(previous.image)
        b.release(previous.reply)
        b.release(job.reply)
        self.assertEqual(b.active.released, [previous.reply, job.reply])
        self.assertFalse(b.responding or b.running or b.active)

    async def test_handler_cleanup_on_serialization_exception_and_new_request(self):
        await self.start()
        with patch.object(server.json, "dumps", side_effect=ValueError("직렬화 실패")):
            with self.assertRaisesRegex(ValueError, "직렬화 실패"):
                await self.request(3)
        self.assertFalse(self.b.responding or self.b.active)
        response = await self.request(4)
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(response.text)["request_id"], "4")
        self.assertEqual(len(set(self.b.active.released)), 2)
        self.assertEqual(len(self.b.active.released), 2)

    async def test_timeout_keeps_running_decode_until_done_and_promotes_next(self):
        entered, unblock, seen = threading.Event(), threading.Event(), []

        def decode(raw):
            seen.append(raw[-1])
            if raw[-1] == 1:
                entered.set()
                unblock.wait(2)
            return raw[-1]

        await self.start(decode, timeout=.15, admission_ms=100)
        first = asyncio.create_task(self.request(1))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            with self.assertRaises(web.HTTPGatewayTimeout):
                await first
            self.assertEqual(len(self.b.active), 1)
            self.assertEqual(self.b.detached_decodes, self.b.active)
            later = asyncio.create_task(self.request(2))
            await asyncio.sleep(0)
            self.assertEqual(self.b.stats["admission_held"], 1)
            self.assertEqual(seen, [1])
        finally:
            unblock.set()
        reply = await asyncio.wait_for(later, 1)
        self.assertEqual(json.loads(reply.text)["request_id"], "2")
        self.assertEqual(self.b.stats["admission_promoted"], 1)
        self.assertEqual(seen, [1, 2])
        self.assertEqual(len(self.b.active.released), 2)
        self.assertFalse(self.b.detached_decodes or self.b.active or self.b.responding)

    async def test_cancelled_decode_before_executor_start_skips_cpu_and_holds_slot(self):
        seen = []
        await self.start(lambda raw: seen.append(raw))
        held = Held()
        with patch.object(self.b, "decode_pool", held):
            task = asyncio.create_task(self.request(1))
            await asyncio.wait_for(held.submitted.wait(), 1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual((await self.request(2)).status, 503)
            self.assertEqual(len(self.b.active), 1)
            self.assertIsNone(held.call.raw)
            released = asyncio.Event()
            self.b.on_release = released.set
            held.start()
            await asyncio.wait_for(released.wait(), 1)
        self.assertFalse(self.b.detached_decodes or self.b.active or seen)
        self.assertEqual(len(self.b.active.released), 1)

    async def test_decode_completion_and_http_cancellation_release_only_once(self):
        await self.start()
        held = Held()
        with patch.object(self.b, "decode_pool", held):
            pending = asyncio.create_task(self.request(1))
            await asyncio.wait_for(held.submitted.wait(), 1)
            pending.cancel()
            held.start()
            with self.assertRaises(asyncio.CancelledError):
                await pending
            await asyncio.sleep(0)
        self.assertFalse(self.b.detached_decodes or self.b.active or self.b.responding)
        self.assertEqual(len(self.b.active.released), 1)

    async def test_cancelled_prefetch_promotes_held_request_without_another_arrival(self):
        entered, release = threading.Event(), threading.Event()
        calls = []

        class Model:
            @staticmethod
            def det_input(data):
                if data["img"] == 1:
                    entered.set()
                    release.wait(2)
                return dict(inputs=data["img"], data_samples=SimpleNamespace(set_metainfo=lambda _: None))

            def __call__(self, images, *, prepared):
                calls.append((images, [v["inputs"] for v in prepared]))
                return predict(images)

        pipeline = DetectionPipeline(Model())
        await self.start(pipeline=pipeline, admission_ms=400)
        first = asyncio.create_task(self.request(1))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            self.assertEqual(len(pipeline.running), 1)
            second = asyncio.create_task(self.request(2))
            await asyncio.sleep(0)
            self.assertEqual(self.b.stats["admission_held"], 1)
            self.assertFalse(second.done())
        finally:
            release.set()
        result = await asyncio.wait_for(second, 1)
        self.assertEqual(result.status, 200)
        self.assertEqual(json.loads(result.text)["request_id"], "2")
        self.assertEqual(calls, [([2], [2])])
        self.assertEqual(self.b.stats["admission_promoted"], 1)
        self.assertFalse(pipeline.running or self.b.active or self.b.responding)

    async def test_replaced_pending_reuses_timer_without_moving_its_deadline(self):
        await self.start()
        b = self.b
        b.active.add(self.job(0).reply)
        slot = server.PendingAdmission(b, None, 1000)
        clock = [10.]

        async def hold(deadline=13.):
            pending = asyncio.create_task(slot.hold(self.job(1).reply, deadline))
            await asyncio.sleep(0)
            return pending

        with patch.object(server, "time", SimpleNamespace(monotonic=lambda: clock[0])):
            first = await hold()
            initial = slot.timer
            clock[0] = 10.2
            latest = await hold()
            self.assertFalse(await first)
            self.assertIs(slot.timer, initial)
            # 모의 시계에서 첫 요청의 만료 시각에 콜백을 직접 실행한다.
            initial.cancel()
            clock[0] = 11.
            slot._expire()
            self.assertFalse(latest.done())
            self.assertAlmostEqual(slot.timer_at, 11.2)
            replacement = slot.timer
            clock[0] = 11.05
            short = await hold(11.1)
            self.assertFalse(await latest)
            self.assertTrue(replacement.cancelled())
            self.assertAlmostEqual(slot.timer_at, 11.1)
            slot.timer.cancel()
            clock[0] = 11.1
            slot._expire()
            self.assertFalse(await short)
            self.assertIsNone(slot.pending)
            self.assertIsNone(slot.timer)
            clock[0] = 12.
            last = await hold()
            timer = slot.timer
            b.active.clear()
            slot.promote()
            self.assertTrue(await last)
            self.assertTrue(timer.cancelled())
            self.assertIsNone(slot.timer)

    async def test_expired_at_worker_start_skips_only_that_stage(self):
        for stage in ("detection", "pose"):
            with self.subTest(stage=stage):
                calls = []
                b = server.Batcher(lambda xs: calls.append("pose") or predict(xs),
                                   detect=lambda xs: calls.append("detection") or xs)
                b.thread, b.pose_thread = Held(), Held()
                clock = [10.]
                job = self.job(1, 10.)
                with patch.object(server, "time", SimpleNamespace(monotonic=lambda: clock[0])):
                    task = asyncio.create_task(b.process([job]))
                    await asyncio.wait_for(b.thread.submitted.wait(), 1)
                    if stage == "detection":
                        clock[0] = job.deadline
                    b.thread.start()
                    if stage == "pose":
                        await asyncio.wait_for(b.pose_thread.submitted.wait(), 1)
                        clock[0] = job.deadline
                        b.pose_thread.start()
                    await asyncio.wait_for(task, 1)
                self.assertEqual(calls, [] if stage == "detection" else ["detection"])
                self.assertEqual(b.stats[f"expired_before_{stage}"], 1)
                self.assertFalse(b.errors or b.running or b.inflight or job.reply.done())
                job.reply.cancel()

    async def test_partial_timeout_keeps_batch_size_and_request_identity(self):
        calls = []
        b = server.Batcher(lambda xs: calls.append(xs) or predict(xs),
                           detect=lambda xs: calls.append(xs) or [x + 5 for x in xs])
        b.thread, b.pose_thread = Held(), Held()
        first, second = self.job(1, 10.), self.job(2, 10.)
        second.deadline = 12.
        clock = [10.]
        with patch.object(server, "time", SimpleNamespace(monotonic=lambda: clock[0])):
            task = asyncio.create_task(b.process([first, second]))
            await asyncio.wait_for(b.thread.submitted.wait(), 1)
            clock[0] = first.deadline
            first.reply.cancel()
            b.thread.start()
            await asyncio.wait_for(b.pose_thread.submitted.wait(), 1)
            b.pose_thread.start()
            await asyncio.wait_for(task, 1)
        self.assertEqual(calls, [[1, 2], [6, 7]])
        self.assertEqual(second.reply.result(), predict([7])[0])
        self.assertTrue(first.reply.cancelled())
        self.assertFalse(b.running or b.inflight)

    def test_expired_decode_never_reads_jpeg(self):
        seen = []
        work = server._Decode(seen.append, b"\xff\xd8", time.monotonic() - 1)
        with self.assertRaises(asyncio.TimeoutError):
            work()
        self.assertEqual(seen, [])


if __name__ == "__main__":
    unittest.main()
