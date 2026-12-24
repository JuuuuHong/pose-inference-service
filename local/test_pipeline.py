"""실제 네트워크와 모델 없이 검출 입력 선실행, 요청 매핑, 취소 처리를 검증한다."""
import asyncio
import json
import threading
import time
import unittest
from contextlib import AsyncExitStack, asynccontextmanager
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp import web

from inference.pipeline import DetectionPipeline
from inference.server import create_app
from local import bench_pipeline


class Sample:
    def set_metainfo(self, meta):
        self.index = meta["img_id"]


class Transform:
    def __init__(self):
        self.seen = []

    def __call__(self, data):
        self.seen.append(data["img"])
        sample = Sample()
        sample.set_metainfo(data)
        return dict(data_samples=sample, inputs=data["img"])


class MockModel:
    def __init__(self):
        self.det_input = Transform()
        self.calls = []

    def __call__(self, images, *, prepared=None):
        if prepared is None:
            prepared = [self.det_input(dict(img=im, img_id=i)) for i, im in enumerate(images)]
        self.calls.append([(im, d["inputs"], d["data_samples"].index)
                           for im, d in zip(images, prepared, strict=True)])
        return [([[d["inputs"], 1]] * 133, [[2, 3, 4]] * 133) for d in prepared]


class PipelineTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.model = MockModel()
        self.pipeline = DetectionPipeline(self.model)
        self.stack = AsyncExitStack()
        self.addAsyncCleanup(self.stack.aclose)

    async def start(self, **settings):
        app = create_app(self.pipeline, lambda raw: raw[-1], pipeline=self.pipeline, **settings)
        for context in app.cleanup_ctx:
            await self.stack.enter_async_context(asynccontextmanager(context)(app))
        self.handler = next(r.handler for r in app.router.routes() if r.method == "POST")

    async def response(self, value):
        async def read():
            return b"\xff\xd8" + bytes([value])

        request = SimpleNamespace(headers={"X-Request-Id": f"r-{value}"}, read=read)
        return await self.handler(request)

    async def submit(self, value):
        return json.loads((await self.response(value)).text)

    async def test_no_result_reuse_and_final_batch_order(self):
        await self.start(batch_size=3, wait_ms=50, adaptive_wait=False)
        values = [6, 4, 6]
        results = await asyncio.gather(*(self.submit(v) for v in values))
        self.assertEqual(self.model.det_input.seen, [])
        self.assertCountEqual(self.pipeline.transform.seen, values)
        self.assertEqual(len(self.model.calls), 1)
        for i, (image, prepared, index) in enumerate(self.model.calls[0]):
            self.assertEqual((image, index), (prepared, i))
        for value, result in zip(values, results, strict=True):
            self.assertEqual(result["request_id"], f"r-{value}")
            self.assertEqual(result["keypoints_2d"][0], [value, 1])

    async def test_next_prepare_overlaps_first_inference(self):
        running, ready, release = threading.Event(), threading.Event(), threading.Event()
        original = self.pipeline.transform

        def predict(images, *, prepared):
            if images == [1]:
                running.set()
                release.wait(2)
            return self.model(images, prepared=prepared)

        def prepare(data):
            if data["img"] == 2:
                ready.set()
            return original(data)

        self.pipeline.model, self.pipeline.transform = predict, prepare
        await self.start(batch_size=1)
        first = asyncio.create_task(self.submit(1))
        try:
            self.assertTrue(await asyncio.to_thread(running.wait, 1))
            second = asyncio.create_task(self.submit(2))
            self.assertTrue(await asyncio.to_thread(ready.wait, 1))
            self.assertFalse(first.done())
        finally:
            release.set()
        await asyncio.gather(first, second)
        self.assertEqual(self.model.calls, [[(1, 1, 0)], [(2, 2, 0)]])

    async def test_timeout_cancels_queued_work_and_holds_running_capacity(self):
        started, release = threading.Event(), threading.Event()
        original = self.pipeline.transform

        def busy(data):
            started.set()
            release.wait(2)
            return original(data)

        self.pipeline.transform = busy
        await self.start(batch_size=1, timeout=.15)
        first = asyncio.create_task(self.submit(1))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            replies = await asyncio.gather(first, self.submit(2), return_exceptions=True)
            self.assertTrue(all(isinstance(e, web.HTTPGatewayTimeout) for e in replies))
            self.assertEqual(len(self.pipeline.running), 1)
        finally:
            release.set()
        self.assertEqual((await self.submit(3))["request_id"], "r-3")
        self.assertEqual(original.seen, [1, 3])
        self.assertEqual(self.model.calls, [[(3, 3, 0)]])

    async def test_expired_and_failed_prepare_do_not_start_inference(self):
        await self.start(batch_size=1)
        with self.assertRaises(asyncio.TimeoutError):
            await self.pipeline.prepare(1, time.monotonic() - 1, asyncio.get_running_loop().create_future())
        with patch.object(self.pipeline, "transform", side_effect=ValueError):
            with self.assertRaises(web.HTTPServiceUnavailable):
                await self.submit(2)
        self.assertEqual((await self.submit(3))["request_id"], "r-3")
        self.assertEqual(self.model.calls, [[(3, 3, 0)]])

    async def test_invalid_input_does_not_poison_other_requests(self):
        original = self.pipeline.transform
        self.pipeline.transform = lambda data: None if data["img"] == 2 else original(data)
        records = []
        await self.start(batch_size=2, wait_ms=50, adaptive_wait=False,
                         on_timing=lambda status, values: records.append((status, values)))
        a, b, c = await asyncio.gather(*(self.submit(v) for v in (1, 2, 3)), return_exceptions=True)
        self.assertIsInstance(b, web.HTTPServiceUnavailable)
        self.assertEqual([a["request_id"], c["request_id"]], ["r-1", "r-3"])
        self.assertCountEqual([code for code, _ in records], [200, 503, 200])
        self.assertTrue(all("det_prepare" in timing for _, timing in records))

    async def test_running_preparation_retains_slot_after_timeout(self):
        started, release = threading.Event(), threading.Event()
        original = self.pipeline.transform

        def busy(data):
            started.set()
            release.wait(2)
            return original(data)

        self.pipeline.transform = busy
        await self.start(batch_size=1, pending_batches=0, timeout=.1)
        first = asyncio.create_task(self.submit(1))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            with self.assertRaises(web.HTTPGatewayTimeout):
                await first
            self.assertEqual((await self.response(2)).status, 503)
        finally:
            release.set()
        self.assertEqual(self.model.calls, [])

    async def test_profile_comparison_uses_identical_inputs(self):
        args = bench_pipeline.bench.parse_args(["--batch", "2"])
        items = list(range(20))
        with patch.object(bench_pipeline.bench, "benchmark", return_value=[]) as measure:
            trials = await bench_pipeline.compare(self.model, None, items, {}, args)
        self.assertEqual([r["prefetch"] for r in trials], [False, True, True, False])
        order = [call.args[2] for call in measure.await_args_list]
        self.assertEqual(order[0], order[1])
        self.assertEqual(order[2], order[3])
        self.assertNotEqual(order[0], order[2])
