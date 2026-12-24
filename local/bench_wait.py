"""실제 HTTP 서버에서 대기 정책만 교차 비교한다. 모델과 디코더는 모의 구현이다."""
import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path

from aiohttp.test_utils import TestServer

from practice_loadtool_v1.loadtool import run_load, summarize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from inference.server import create_app
from simulate_batches import curves, interpolate


async def trial(items, adaptive, rps, duration, times=None, *, size=4, queue=1, overload_ms=0):
    batches = Counter()

    def predict(values):
        batches[len(values)] += 1
        # L4 지연표에는 장당 디코딩 시간이 포함되어 있다. 좌표는 형식 확인용이다.
        ms = times[len(values)] if times else 7 + len(values)
        time.sleep(ms / 1000)
        return [([[0, 0]] * 133, [[0, 0, 0]] * 133) for _ in values]

    app = create_app(predict, len, batch_size=size, wait_ms=2, adaptive_wait=adaptive,
                     pending_batches=queue, overload_wait_ms=overload_ms)
    async with TestServer(app, host="127.0.0.1") as server:
        url = str(server.make_url("/")).rstrip("/")
        rows, elapsed = await run_load(url, rps, duration, items, 0, False)
    planned = int(rps * duration)
    if len(rows) != planned or any(r[2] not in ("ok", "http_error") for r in rows):
        raise RuntimeError("요청 누락, 응답 형식 또는 ID를 확인하세요.")
    if any(r[3] not in (200, 503) for r in rows):
        raise RuntimeError("예상하지 않은 응답 상태")
    lag = max(1000 * (row[0] - int(row[4].split("-")[-1]) / rps) for row in rows)
    if lag > 1000:
        raise RuntimeError("요청 발송이 1초 이상 밀렸습니다.")
    return dict(assumed_model=True, accuracy=None, adaptive=adaptive, batches=batches,
                batch_size=size, pending_batches=queue, overload_wait_ms=overload_ms, max_send_lag_ms=round(lag, 3),
                **summarize(rows, planned, rps, elapsed))


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l4-report", type=Path, help="저장된 direct FP16의 배치별 평균 지연으로 서버 대기 정책 비교")
    parser.add_argument("--duration", type=int, default=5)
    args = parser.parse_args()
    if args.duration < 1:
        parser.error("측정 시간은 1초 이상이어야 합니다.")
    paths = sorted((HERE / "data/coco_practice_v1/images").glob("*.jpg"))
    items = [(p.read_bytes(), None) for p in paths[:32]]
    if args.l4_report:
        report = json.loads(args.l4_report.read_text())
        measured = next((t for p, k, t in curves(report) if p == "direct" and k == "fp16"), {})
        if not {1, 2, 4, 8} <= measured.keys():
            parser.error("배치 8까지의 실측 자료가 필요합니다.")
        times = interpolate(measured)
        baseline = dict(size=4, queue=1)
        packed = dict(size=8, queue=0, overload_ms=35)
        # 3단계는 장애 중 7대, 4단계와 5단계는 8대로 나눴을 때 한 서버에 도착할 부하다.
        for rps in (10000 / 60 / 7, 100000 / 60 / 8, 360000 / 60 / 8):
            for policy in (baseline, packed, packed, baseline):
                print(json.dumps(await trial(items, True, rps, args.duration, times, **policy)), flush=True)
        return
    for rps in (25, 200, 500):
        for adaptive in (False, True, True, False):
            print(json.dumps(await trial(items, adaptive, rps, 2)), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
