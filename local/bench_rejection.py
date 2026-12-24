"""용량을 채운 루프백 서버에서 503 응답을 만드는 두 경로의 비용만 비교한다."""
import asyncio
import json
import platform
import sys
import threading
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import server


def previous():
    raise web.HTTPServiceUnavailable()


def build_us(factory, count):
    start = perf_counter_ns()
    for _ in range(count):
        try:
            factory()
        except web.HTTPServiceUnavailable:
            pass
    return (perf_counter_ns() - start) / (count * 1000)


async def loopback_us(factory, body, count, concurrency):
    started, release = threading.Event(), threading.Event()
    decoded = []

    def predict(values):
        started.set()
        if not release.wait(8):
            raise TimeoutError("부하 시험 중 대기 시간이 초과됐습니다.")
        return [([[0, 0]] * 133, [[0, 0, 0]] * 133) for _ in values]

    def decode(raw):
        decoded.append(len(raw))
        return len(raw)

    app = server.create_app(predict, decode, batch_size=1, pending_batches=0)
    async with TestClient(TestServer(app, host="127.0.0.1")) as client:
        async def post(rid):
            async with client.post("/infer", data=body, headers={"X-Request-Id": rid}) as response:
                return response.status, await response.read()

        async def burst(offset):
            replies = await asyncio.gather(*(post(str(i + offset)) for i in range(concurrency)))
            if any(status != 503 for status, _ in replies):
                raise RuntimeError("용량 초과 중 예상하지 못한 상태 코드")

        first = asyncio.create_task(post("first"))
        try:
            if not await asyncio.to_thread(started.wait, 2):
                raise RuntimeError("대기 중인 추론을 확인할 수 없습니다.")
            with patch.object(server, "overloaded_response", factory):
                await burst(-concurrency)
                start = perf_counter_ns()
                for offset in range(0, count, concurrency):
                    await burst(offset)
                elapsed = perf_counter_ns() - start
            async with client.get("/health") as health:
                if health.status != 200 or decoded != [len(body)]:
                    raise RuntimeError("대기 중 상태 확인 또는 디코딩 건수 오류")
        finally:
            release.set()
            status, payload = await first
        if status != 200 or json.loads(payload)["request_id"] != "first":
            raise RuntimeError("먼저 접수된 추론의 응답 오류")
        return elapsed / (count * 1000)


async def main():
    count, requests, concurrency = 3000, 512, 16
    folder = Path(__file__).parent / "data/coco_practice_v1/images"
    body = sorted(folder.glob("*.jpg"))[0].read_bytes()
    modes = {"exception": previous, "response": server.overloaded_response}
    samples = {k: dict(build_us=[], loopback_us=[]) for k in modes}
    for i in range(8):
        for key in list(modes)[::1 if i % 2 == 0 else -1]:
            samples[key]["build_us"].append(round(build_us(modes[key], count), 3))
            value = await loopback_us(modes[key], body, requests, concurrency)
            samples[key]["loopback_us"].append(round(value, 3))
    medians = {k: {metric: round(median(values), 3) for metric, values in s.items()} for k, s in samples.items()}
    print(json.dumps(dict(architecture=platform.machine(), python=platform.python_version(), aiohttp=aiohttp.__version__,
                          body_bytes=len(body), construction_count=count, requests=requests, concurrency=concurrency,
                          samples=samples, median=medians), indent=2))


if __name__ == "__main__":
    asyncio.run(main())
