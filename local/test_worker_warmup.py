"""예열을 실제 서빙 스레드에서 끝내고 실패 시 해당 워커를 남기지 않는지 확인한다."""
import asyncio
import threading
import unittest

from aiohttp.test_utils import TestClient, TestServer

from inference.server import Batcher, create_app


class WarmupTest(unittest.IsolatedAsyncioTestCase):
    async def test_one_stage(self):
        ids = []
        def warm():
            ids.append(threading.get_ident())
        def predict(images):
            ids.append(threading.get_ident())
            return [([], []) for _ in images]
        app = create_app(predict, lambda blob: 1, warmup=warm)
        async with TestClient(TestServer(app)) as client:
            self.assertEqual(len(ids), 1)
            self.assertNotEqual(ids[0], threading.get_ident())
            self.assertEqual((await client.get("/health")).status, 200)
            self.assertEqual((await client.post("/infer", data=b"\xff\xd8",
                                               headers={"X-Request-Id": "abc"})).status, 200)
        self.assertEqual(ids[0], ids[1])

    async def test_split_and_order(self):
        calls = []
        def log(name, data):
            calls.append((name, threading.get_ident(), data))
            return data
        app = create_app(lambda items: log("관절", [([], []) for _ in items]),
                         lambda _: 2, detect=lambda items: log("검출", items),
                         warmup=lambda: log("검출 예열", [1]),
                         pose_warmup=lambda boxes: log("관절 예열", boxes))
        async with TestClient(TestServer(app)) as client:
            self.assertEqual(len(calls), 2)
            self.assertEqual((await client.post("/infer", data=b"\xff\xd8",
                                               headers={"X-Request-Id": "abc"})).status, 200)
        self.assertEqual([v[0] for v in calls], ["검출 예열", "관절 예열", "검출", "관절"])
        self.assertEqual(calls[0][1], calls[2][1])
        self.assertEqual(calls[1][1], calls[3][1])
        self.assertNotEqual(calls[0][1], calls[1][1])
        self.assertEqual(calls[1][2], [1])
        self.assertEqual(calls[2][2], [2])

    async def test_failure_does_not_start_handler(self):
        def fail(*_):
            raise ValueError("예열 실패")
        for opts in (dict(warmup=fail), dict(warmup=lambda: 1, pose_warmup=fail, detect=lambda x: x)):
            b = Batcher(None, **opts)
            with self.assertRaisesRegex(ValueError, "예열 실패"):
                await anext(b.lifespan(None))
            self.assertFalse(hasattr(b, "worker"))
            for executor in (b.thread, getattr(b, "pose_thread", b.thread)):
                with self.assertRaises(RuntimeError):
                    executor.submit(lambda: None)

    def test_invalid_options(self):
        for opts in (dict(warmup=2), dict(pose_warmup=lambda: None),
                     dict(warmup=lambda: None, pose_warmup=3, detect=lambda _: ()),
                     dict(warmup=lambda: None, pose_warmup=lambda _: None)):
            with self.assertRaises(ValueError):
                Batcher(None, **opts)
