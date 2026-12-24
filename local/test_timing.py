"""루프백 서버에 모의 모델을 주입해 단계별 계측의 범위와 단위를 검증한다."""
import asyncio
import io
import sys
import threading
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer

if __package__:
    from . import bench_model as bench
else:
    import bench_model as bench


def predict(values):
    return [([[v, 1]] * 133, [[0, 2, 3]] * 133) for v in values]


class TimingTest(unittest.IsolatedAsyncioTestCase):
    async def serve(self, model=predict, **settings):
        app = bench.create_app(model, lambda raw: raw[-1], batch_size=1, **settings)
        self.client = TestClient(TestServer(app, host="127.0.0.1"))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def send(self, rid="private"):
        return await self.client.post("/infer", headers={"X-Request-Id": rid}, data=b"\xff\xd8\x07")

    async def test_disabled_server_skips_request_samples(self):
        batcher = sys.modules[bench.create_app.__module__].Batcher
        enqueue = batcher.enqueue
        observed = []

        def inspect(instance, job):
            observed.append(job.timings)
            enqueue(instance, job)

        await self.serve()
        with patch.object(batcher, "enqueue", inspect):
            self.assertEqual((await self.send()).status, 200)
        self.assertEqual(observed, [None])

    async def test_callback_receives_only_status_and_numeric_durations(self):
        observations = []

        def observe(status, durations):
            observations.append((status, durations))
            raise RuntimeError("계측 오류로 응답이 실패해서는 안 됩니다.")

        await self.serve(on_timing=observe)
        self.assertEqual((await self.send()).status, 200)
        (status, values), = observations
        self.assertEqual(status, 200)
        self.assertEqual(set(values), {"read", "decode", "queue", "inference_wait", "response"})
        self.assertTrue(all(isinstance(v, float) and v >= 0 for v in values.values()))

    async def test_queued_timeout_is_not_inference_time(self):
        started, release = threading.Event(), threading.Event()
        observations = []

        def busy(images):
            started.set()
            release.wait(2)
            return predict(images)

        await self.serve(busy, timeout=.2, on_timing=lambda s, d: observations.append((s, d)))
        first = asyncio.create_task(self.send("first"))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            responses = await asyncio.gather(first, self.send("second"))
        finally:
            release.set()
        self.assertEqual([r.status for r in responses], [504, 504])
        self.assertEqual([code for code, _ in observations], [504, 504])
        self.assertEqual(sum("inference_wait" in d for _, d in observations), 1)
        self.assertTrue(all("queue" in d and "response" not in d for _, d in observations))

    async def test_batch_executes_once_for_two_server_responses(self):
        xy, xyz = predict([1])[0]
        # 두 사진 중 두 번째는 허용 오차를 넘겨 200 응답과 정답 수가 다르다.
        items = [(b"\xff\xd8" + bytes([v]), dict(k2=xy, k3=xyz)) for v in (1, 10)]
        tol = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25)
        stage, = await bench.benchmark(predict, lambda b: b[-1], items, tol, [1000], .002,
                                       batch_size=2, wait_ms=50, adaptive_wait=False)
        self.assertEqual(stage["counts"]["ok"], 1)
        self.assertEqual(stage["counts"]["wrong"], 1)
        times = stage["timings_ms"]
        self.assertEqual(times["batch_2"]["model_returned"]["n"], 1)
        self.assertEqual(times["request_http_200"]["inference_wait"]["n"], 2)

    async def test_model_error_is_separate_from_http_200(self):
        items = [(b"\xff\xd8\x01", dict(k2=[], k3=[]))]
        with self.assertLogs(level="ERROR"):
            stage, = await bench.benchmark(lambda images: [], len, items, {}, [1], 1, batch_size=1)
        times = stage["timings_ms"]
        self.assertEqual(stage["http_503"], 1)
        self.assertNotIn("request_http_200", times)
        self.assertNotIn("response", times["request_http_503"])
        self.assertEqual(times["batch_1"]["model_error"]["n"], 1)

    def test_compact_profile_requires_the_container(self):
        self.assertEqual(bench.parse_args(["--profile", "compact"]).profile, "compact")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            bench.parse_args(["--native", "packed", "--profile", "compact"])
