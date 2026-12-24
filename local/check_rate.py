"""실제 HTTP 배처의 저부하·포화·복귀를 한 연결 풀에서 검사한다."""
import argparse
import asyncio
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "inference"))
if __package__:
    from . import l4_http, l4_score
    from .practice_loadtool_v1.loadtool import load_answers, pct
else:
    import l4_http
    import l4_score
    from practice_loadtool_v1.loadtool import load_answers, pct


# 전환 직후에 남은 요청도 다음 구간과 경쟁한다. 각 구간에 서버를 다시 시작하지 않는다.
PROFILE = ((2, 5), (21, 10), (24, 10), (21, 10), (209, 5), (750, 5), (2, 5))
METAL = ((2, 10), (6, 20), (8, 20), (21, 5), (2, 10))


def simulated_models():
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from simulate_batches import curves, interpolate
    report = json.loads((HERE / "measurements/l4-gcp-20261222.json").read_text())
    measured = {k: interpolate(t) for p, k, t in curves(report) if p == "direct"}

    def model(key):
        def predict(images):
            time.sleep(measured[key][len(images)] / 1000)
            return [([[0, 0]] * 133, [[0, 0, 0]] * 133)] * len(images)
        return predict

    return model("fp16"), model("fp32"), len


def metal_models(blobs):
    import torch
    if __package__:
        from .metal_bench import MetalModel, decode_jpeg
    else:
        from metal_bench import MetalModel, decode_jpeg
    torch.set_num_threads(1)
    low = MetalModel()
    high = MetalModel(["pose"], True, {"det": "features"})
    warm = [decode_jpeg(blob) for blob in blobs[:8]]
    for model, sizes in ((low, (1, 2)), (high, range(1, 9))):
        for n in sizes:
            model(warm[:n])
    return high, low, decode_jpeg


def summarize(data, schedule, n, answers=None, tolerance=None):
    """속도만 흉내 낸 경우에는 성공·정확도로 해석될 수 있는 필드를 생성하지 않는다."""
    expected = sum(int(rate * duration) for rate, duration in schedule)
    rows = data["records"]
    if (len(rows) != data["sent"] or data["sent"] != data["planned"] or data["sent"] != expected
            or not data["schedule_ok"] or data["expired"] or data["max_send_lag_ms"] > 1000):
        raise ValueError("요청 수 또는 발송 시각을 지키지 못했습니다.")
    if any(i % n != idx for i, (idx, *_) in enumerate(rows)):
        raise ValueError("응답이 원래 입력 순서와 다릅니다.")
    if answers is not None and (len(answers) != n or any(a is None for a in answers) or tolerance is None):
        raise ValueError("입력 수와 연습 정답 수를 확인하세요.")
    result = {k: v for k, v in data.items() if k != "records"}
    segments, offset = [], 0
    for rps, seconds in schedule:
        planned = int(rps * seconds)
        block = rows[offset:offset+planned]
        if answers is None:
            if any(code not in (200, 503) or code == 200 and (xy is None or xyz is None)
                   for _, code, _, xy, xyz in block):
                raise ValueError("모의 HTTP 검사에서 ID·형식 또는 응답 상태가 올바르지 않습니다.")
            times = sorted(row[2] for row in block if row[1] == 200)
            stage = dict(rps=rps, seconds=seconds, planned=planned,
                         status_codes=dict(Counter(row[1] for row in block)),
                         **{f"shape_200_p{p}_ms": pct(times, p) if times else None for p in (50, 95, 99)})
        else:
            task = dict(kind="http", name="metal", stage=len(segments), policy={}, batch=8,
                        rps=rps, seconds=seconds, offset=offset)
            # 해당 구간의 응답을 대조하되 발송 시각 검증은 전체 연속 부하에 적용한다.
            section = dict(records=block, planned=planned, sent=len(block),
                           schedule_ok=data["schedule_ok"], max_send_lag_ms=data["max_send_lag_ms"])
            stage = l4_score.score(task, section, answers, tolerance)
            for key in ("ok_ms", "name", "stage", "policy", "batch", "kind", "max_send_lag_ms"):
                stage.pop(key)
        segments.append(stage)
        offset += planned
    return dict(**result, segments=segments)


async def compare(metal, seed, reverse):
    root = HERE / "data"
    items, tol = load_answers(root / "practice_answers_v1.jsonl", root / "coco_practice_v1/images")
    random.Random(seed).shuffle(items)
    blobs = [path.read_bytes() for path, _ in items]
    answers = [answer for _, answer in items] if metal else None
    fast, accurate, decode = metal_models(blobs) if metal else simulated_models()
    runs = []
    schedules = (METAL,) if metal else (PROFILE, ((750, 2),))
    policies = ("static4", "adaptive8")
    for schedule in schedules:
        for policy in (policies[::-1] if reverse else policies):
            switch = policy == "adaptive8"
            settings = dict(batch=8, queue=0, overload_wait_ms=35, low_model=accurate) if switch else (
                dict(batch=4, queue=1, overload_wait_ms=0))
            duration = sum(seconds for _, seconds in schedule)
            data = await l4_http.run_stage(fast, decode, blobs, prefetch=False, rps=0, seconds=0,
                                           rate_schedule=schedule, deadline=time.monotonic() + duration + 15,
                                           **settings)
            result = summarize(data, schedule, len(blobs), answers, tol)
            if switch and len(schedule) > 1 and set(result["lanes"]) != {"fp32", "fp16"}:
                raise RuntimeError("두 정밀도 전환을 검증하지 못했습니다.")
            runs.append(dict(policy=policy, **result))
    return dict(simulated=not metal, input_count=len(items), seed=seed, reverse=reverse, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metal", action="store_true", help="로컬 맥 GPU에서 두 모델과 연습 정답 검사")
    parser.add_argument("--reverse", action="store_true", help="검사 순서 뒤집기")
    parser.add_argument("--seed", type=int, default=541)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(compare(args.metal, args.seed, args.reverse)), allow_nan=False))
