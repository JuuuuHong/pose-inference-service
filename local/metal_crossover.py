"""두 추론 경로를 같은 사진·부하로 한 번씩, 다음에는 역순으로 실행한다."""
import argparse
import asyncio
from collections import Counter
import json
import math
from pathlib import Path
import random
from statistics import geometric_mean
import sys
from time import perf_counter


def schedule(count, rates, seed):
    """한 구간에서 각 사진을 한 번만 보내고 두 후보의 순서를 번갈아 바꾼다."""
    if type(count) is not int or not 1 <= count <= 1000 or math.gcd(count, 7919) != 1 or not rates:
        raise ValueError("서로 다른 연습 사진 1~1,000장이 필요합니다.")
    periods = []
    for rate in rates:
        if not math.isfinite(rate) or not .1 <= rate <= count:
            raise ValueError("부하는 유한한 수이며 0.1 이상, 사진 수 이하여야 합니다.")
        seconds = round(count / rate)
        if int(rate * seconds) != count or not math.isclose(rate * seconds, count):
            raise ValueError("초 단위 구간에 모든 사진을 한 번씩 보낼 수 있는 부하를 사용하세요.")
        periods.append((rate, seconds))
    if len(set(rates)) != len(periods):
        raise ValueError("같은 부하를 중복 지정할 수 없습니다.")
    return [dict(pair=pair, path=path, seed=seed + pair, rps=rate, seconds=seconds)
            for pair, order in enumerate(("AB", "BA"))
            for rate, seconds in (periods if pair == 0 else periods[::-1]) for path in order]


def summarize(trials):
    """각 반복의 p95 비율과 실제 오답·실패를 보존하고 불완전한 부하에는 순위를 매기지 않는다."""
    grouped = {}
    for trial in trials:
        key = (trial["rps"], trial["pair"])
        by_path = grouped.setdefault(key, {})
        if trial["pair"] not in (0, 1) or trial["path"] not in ("A", "B") or trial["path"] in by_path:
            raise ValueError("중복 측정 또는 잘못된 비교 순서입니다.")
        by_path[trial["path"]] = trial
    result = []
    for rate in sorted({r for r, _ in grouped}):
        pairs = [grouped.get((rate, i), {}) for i in (0, 1)]
        if any(set(p) != {"A", "B"} for p in pairs):
            raise ValueError("각 부하에는 두 번의 정방향·역방향 비교가 필요합니다.")
        ratios = []
        valid = True
        perfect = True
        totals = {path: Counter() for path in "AB"}
        for pair in pairs:
            a, b = pair["A"], pair["B"]
            if (a["seconds"], a["seed"]) != (b["seconds"], b["seed"]):
                raise ValueError("같은 순서의 사진과 같은 시간을 사용해야 합니다.")
            for x in (a, b):
                stage = x["stage"]
                count = int(rate * x["seconds"])
                valid &= (stage["schedule_ok"] and stage["planned"] == stage["sent"] == count
                          and sum(stage["counts"].values()) == count)
                perfect &= stage["counts"]["ok"] == count
                totals[x["path"]].update(stage["counts"])
            if all(x["stage"]["p95_ms"] and x["stage"]["p95_ms"] > 0 for x in (a, b)):
                ratios.append(b["stage"]["p95_ms"] / a["stage"]["p95_ms"])
        result.append(dict(rps=rate, schedule_ok=valid, all_correct=valid and perfect, counts=totals,
                           p95_ratios_b_over_a=ratios if valid else [],
                           p95_ratio_geomean=geometric_mean(ratios) if valid and len(ratios) == 2 else None,
                           faster_both_runs=("A" if min(ratios) > 1 else "B" if max(ratios) < 1 else None)
                           if valid and perfect and len(ratios) == 2 else None))
    return result


def execute(args, plan):
    from bench_model import benchmark
    from metal_bench import MetalModel, CompactMetal, decode_jpeg, torch
    from practice_loadtool_v1.loadtool import load_answers

    data = Path(__file__).resolve().parent / "data"
    items, tol = load_answers(data / "practice_answers_v1.jsonl", data / "coco_practice_v1/images")
    if len(items) != 1000:
        raise ValueError("공식 연습 사진 수가 다릅니다.")
    torch.set_num_threads(1)
    scopes = {key: value for key, value in (("pose", args.pose_fp16), ("det", args.det_fp16)) if value}
    started = perf_counter()
    a = (MetalModel if args.compare == "compact" else CompactMetal)()
    b = CompactMetal(scopes=scopes, share=a)
    models = {"A": a, "B": b}
    batch = {"A": args.batch, "B": args.batch_b or args.batch}
    sample = [decode_jpeg(path.read_bytes()) for path, _ in items[:max(batch.values())]]
    for path, model in models.items():
        for _ in range(3):
            model(sample[:1])
        for n in range(2, batch[path] + 1):
            model(sample[:n])
        if isinstance(model, CompactMetal):
            model.release_stats()
    metadata = dict(device="mps", torch=torch.__version__, compare=args.compare, scopes_b=scopes,
                    batch=batch, n=args.limit, startup_s=round(perf_counter() - started, 3))
    history = []
    for trial in plan:
        path = trial["path"]
        model = models[path]
        source = list(items)
        random.Random(trial["seed"]).shuffle(source)
        source = source[:args.limit]
        split = args.compare == "split" and path == "B"
        settings = dict(batch_size=batch[path])
        if split:
            settings["detect"] = model.detect_people
        if args.compare == "queue" and path == "B":
            settings.update(pending_batches=0, overload_wait_ms=35)
        print(f"{trial['pair'] + 1}/2, 초당 {trial['rps']}건, {path} 실행", file=sys.stderr, flush=True)
        stage, = asyncio.run(benchmark(model.estimate_poses if split else model, decode_jpeg, source, tol,
                                       [trial["rps"]], trial["seconds"], **settings))
        report = dict(**trial, stage=stage, compact=model.release_stats() if isinstance(model, CompactMetal) else None)
        print(json.dumps(dict(metadata=metadata, **report), allow_nan=False), flush=True)
        history.append(report)
    summary = summarize(history)
    print(json.dumps(dict(summary=summary), allow_nan=False), flush=True)
    if not all(row["schedule_ok"] for row in summary):
        return 2
    return 0 if all(row["all_correct"] for row in summary) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", choices=("compact", "precision", "split", "batch", "queue"), required=True)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--batch-b", type=int)
    parser.add_argument("--rps", type=float, nargs="+", default=[10])
    parser.add_argument("--seed", type=int, default=541)
    parser.add_argument("--det-fp16")
    parser.add_argument("--pose-fp16")
    parser.add_argument("--plan", action="store_true", help="모델을 실행하지 않고 순서만 표시")
    args = parser.parse_args()
    if any(not 1 <= n <= min(args.limit, 16) for n in [args.batch] + ([args.batch_b] if args.batch_b is not None else [])):
        parser.error("사용할 배치 크기를 확인하세요.")
    if (args.compare == "precision") != bool(args.pose_fp16 or args.det_fp16):
        parser.error("정밀도 비교에만 B의 변환 구간을 명시하세요.")
    if (args.compare == "batch") != (args.batch_b is not None) or args.batch_b == args.batch:
        parser.error("배치 크기 비교에만 다른 --batch-b를 지정하세요.")
    try:
        plan = schedule(args.limit, args.rps, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    if args.plan:
        print(json.dumps(plan))
        return 0
    return execute(args, plan)


if __name__ == "__main__":
    raise SystemExit(main())
