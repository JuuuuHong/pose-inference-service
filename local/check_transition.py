"""저장한 L4 지연으로 루프백 부하 전환과 최고 부하의 발송 일정을 검증한다."""
import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "inference"))
from l4_http import run_stage
from l4_plan import TRANSITION
from simulate_batches import curves, interpolate


async def main():
    report = json.loads((HERE / "measurements/l4-gcp-20261222.json").read_text())
    times = interpolate(next(t for p, k, t in curves(report) if p == "direct" and k == "fp16"))
    blobs = [p.read_bytes() for p in sorted((HERE / "data/coco_practice_v1/images").glob("*.jpg"))]

    def predict(images):
        time.sleep(times[len(images)] / 1000)
        return [([[0, 0]] * 133, [[0, 0, 0]] * 133)] * len(images)

    results = []
    for schedule in (TRANSITION, ((750, 2),)):
        data = await run_stage(predict, len, blobs, batch=4, queue=1, overload_wait_ms=0, prefetch=False,
                               rps=0, seconds=0, rate_schedule=schedule, deadline=time.monotonic() + 55)
        records = data.pop("records")
        if not data["schedule_ok"] or any(i % len(blobs) != idx or code not in (200, 503)
                                          or code == 200 and (xy is None or xyz is None)
                                          for i, (idx, code, _, xy, xyz) in enumerate(records)):
            raise RuntimeError("일정·발송 번호·응답 ID 또는 형식을 확인하세요.")
        start, segments = 0, []
        for rate, seconds in schedule:
            end = start + rate * seconds
            segments.append(dict(rps=rate, seconds=seconds, status=Counter(r[1] for r in records[start:end])))
            start = end
        results.append(dict(**data, segments=segments))
    print(json.dumps(dict(simulated=True, accuracy=None, runs=results)))


if __name__ == "__main__":
    asyncio.run(main())
