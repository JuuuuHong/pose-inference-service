"""공식 클라이언트와 루프백 전용 모의 서버로 부하, 대기열, 장애를 비교한다."""
import argparse
import asyncio
import json
import math
import time
from collections import Counter
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestServer

from capacity import Outage, Pool, add_options
from practice_loadtool_v1 import loadtool

HERE = Path(__file__).resolve().parent
IMAGES = HERE / "data/coco_practice_v1/images"


class MockService:
    def __init__(self, pool):
        self.pool = pool
        self.started = None

    async def health(self, request):
        return web.Response(status=200)

    async def infer(self, request):
        rid = request.headers.get("X-Request-Id")
        body = await request.read()
        if not rid or not body.startswith(b"\xff\xd8"):
            return web.Response(status=400)
        status, delay = self.pool.reserve(time.monotonic() - self.started)
        if delay:
            await asyncio.sleep(delay)
        if status != 200:
            return web.Response(status=status)
        # 형식 검사 전용 좌표다. 연습 정답은 서버에서 읽지 않는다.
        return web.json_response({
            "request_id": rid, "mock": True,
            "keypoints_2d": [[0, 0]] * 133, "keypoints_3d": [[0, 0, 0]] * 133,
        })


def summarize(rows, planned, rps, elapsed, outage):
    result = loadtool.summarize(rows, planned, rps, elapsed)
    result["status"] = dict(Counter(row[3] for row in rows))
    result["accuracy"] = None
    lag = max((t - int(rid.split("-")[1]) / rps for t, _, _, _, rid, _ in rows), default=0)
    result["max_send_lag_ms"] = round(lag * 1000, 2)
    result["schedule_ok"] = len(rows) == planned and lag <= 1
    if outage:
        phases = {}
        for name, begin, end in [
            ("before", 0, outage.start),
            ("detecting", outage.start, outage.start + outage.exclude_after),
            ("excluded", outage.start + outage.exclude_after, outage.start + outage.replace_after),
            ("replaced", outage.start + outage.replace_after, math.inf),
        ]:
            group = [row for row in rows if begin <= row[0] < end]
            if group:
                phases[name] = {"sent": len(group), "ok": sum(row[2] == "ok" for row in group)}
        result["phases"] = phases
    return result


async def run(args):
    files = sorted(args.images.glob("*.jpg"))
    if not files:
        raise ValueError("연습 사진이 없습니다. --images 로 JPEG 폴더를 지정하세요.")
    fault = None
    if args.fault_at is not None:
        if not 0 <= args.fault_at < args.duration:
            raise ValueError("장애 시작 시각은 부하 구간 내에 있어야 합니다.")
        fault = Outage(args.fault_at, args.exclude_after, args.replace_after)
    mock = MockService(Pool(args.workers, args.gpu_rps, args.queue, fault))
    app = web.Application(client_max_size=10 * 1024 * 1024)
    app.router.add_get("/health", mock.health)
    app.router.add_post("/infer", mock.infer)
    async with TestServer(app, host="127.0.0.1") as server:
        url = str(server.make_url("/")).rstrip("/")
        if await loadtool.wait_health(url, 5) < 0:
            raise RuntimeError("모의 서버 기동 실패")
        variants = [(path, None) for path in files]
        mock.started = time.monotonic()
        rows, elapsed = await loadtool.run_load(
            url, args.rps, args.duration, variants, proc_no=0, live=False)
    summary = summarize(rows, int(args.rps * args.duration), args.rps, elapsed, fault)
    summary["mode"] = "mock_shape_only"
    summary["settings"] = vars(args)
    print(json.dumps(summary, indent=2, default=str, ensure_ascii=False))
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open("w", encoding="utf-8") as f:
            print(json.dumps({"summary": summary}, default=str), file=f)
            for t, ms, outcome, status, rid, detail in sorted(rows):
                print(json.dumps(dict(t=t, ms=ms, outcome=outcome, status=status,
                                      request_id=rid, detail=detail)), file=f)
    return 0 if summary["schedule_ok"] else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--images", type=Path, default=IMAGES)
    parser.add_argument("--rps", type=float, default=1000 / 60)
    parser.add_argument("--duration", type=int, default=30)
    parser.add_argument("--fault-at", type=float, help="0번 워커가 중단되는 시각(초)")
    parser.add_argument("--out", type=Path, help="요약과 요청별 결과를 담을 JSONL")
    args = parser.parse_args()
    if not math.isfinite(args.rps) or args.rps <= 0 or args.duration * args.rps < 1:
        parser.error("양수 RPS와 한 건 이상의 부하를 지정하세요.")
    try:
        raise SystemExit(asyncio.run(run(args)))
    except ValueError as exc:
        parser.error(str(exc))
