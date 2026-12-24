"""같은 맥에서 모델을 바꾸지 않고 배치 정책만 바꿔 포화 처리량과 저부하 복귀를 잰다."""
import argparse
import asyncio
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean
import sys

if __package__:
    from . import sustained_http as bench
    from .sustained_review import reconcile, validate
else:
    import sustained_http as bench
    from sustained_review import reconcile, validate


# 정상과 과부하의 초당 요청 수를 8대 분배 기준으로 올림하고 저부하는 초당 2건으로 둔다.
# 복귀 구간에는 처음 2초 안에 처리하지 못한 요청 수와 지연을 별도로 보고한다.
LOAD = (("start", 2, 6), ("normal", 21, 12), ("loss", 24, 12),
        ("high", 209, 12), ("peak", 750, 12), ("return", 2, 10))
STAGES = tuple((k, seconds, bench.WORKERS*r*seconds, True) for k, r, seconds in LOAD)
CONFIG = {"single": ("static", 1, 1), "pair": ("static", 2, 1),
          "four": ("static", 4, 1), "eight": ("static", 8, 1), "wide": ("static", 16, 1),
          "short": ("static", 4, 0), "split": ("split", 4, 1), "split8": ("split", 8, 1),
          "wait": ("overload", 4, 0), "wait8": ("overload", 8, 0), "adaptive": ("adaptive8", 8, 0)}
HOLD = {"hold4": ("four", 500), "hold8": ("eight", 1000), "hold2": ("pair", 300),
        "holdshort": ("short", 500), "holdwait": ("wait", 500), "holdadaptive": ("adaptive", 1000)}
CONFIG.update({name: CONFIG[base] for name, (base, _) in HOLD.items()})


def order(names, seed):
    if len(names) < 2 or len(names) != len(set(names)) or not set(names) <= CONFIG.keys():
        raise ValueError("서로 다른 배치 정책 두 종류 이상을 지정하세요.")
    return [(i, n, seed+i) for i in range(2) for n in (names if not i else names[::-1])]


def analyze(row):
    """장시간 결과와 합치지 않는다. 구간 평균과 안정된 중간 8초를 함께 제시한다."""
    plan = bench.describe(0, STAGES)
    if (row["state"] != "finished" or row["plan"] != plan or not row["schedule_ok"]
            or row["elapsed_s"] < plan["seconds"] or row["interval_s"] != 2):
        raise ValueError("64초 실험의 발송 일정과 구간을 확인하세요.")
    windows = iter(row["windows"])
    grouped = {}
    for stage, cfg in zip(row["stages"], plan["stages"], strict=True):
        if any(stage[k] != v for k, v in cfg.items()):
            raise ValueError("정해진 구간이 아닙니다.")
        seconds, n = cfg["seconds"], cfg["planned"]
        validate(stage, n)
        parts = []
        for offset in range(0, seconds, 2):
            part = next(windows, None)
            if (not part or part["stage"] != cfg["stage"] or part["seconds"] != 2
                    or part["start_s"] != cfg["start_s"]+offset):
                raise ValueError("2초 창이 누락되었거나 순서가 다릅니다.")
            validate(part, n*2//seconds)
            parts.append(part)
        reconcile(stage, parts)
        fields = ("correct", "failed", "wrong", "http_503", "http_504", "planned",
                  "max_send_lag_ms", "p50_ms", "p95_ms", "p99_ms")
        grouped[cfg["stage"]] = dict(
            **{k: stage[k] for k in fields}, correct_rps=stage["correct"]/seconds,
            middle_rps=sum(p["correct"] for p in parts[1:-1])/(seconds-4),
            first_2s_missed=parts[0]["planned"]-parts[0]["correct"],
            first_2s_p95_ms=parts[0]["p95_ms"],
            later_missed=sum(p["planned"]-p["correct"] for p in parts[1:]))
    if next(windows, None) is not None:
        raise ValueError("실험 범위를 넘은 결과가 있습니다.")
    measured = row["measured"]
    validate(measured, plan["measured_planned"])
    reconcile(measured, row["stages"])
    processed = sum(int(b)*n for b, n in row["batches"].items())
    if (not measured["judged"] <= processed <= measured["planned"]
            or processed != sum(row["lanes"].values())
            or row["all_correct"] != (measured["correct"] == measured["planned"])):
        raise ValueError("응답 판정과 실제 처리한 이미지 수가 다릅니다.")
    return dict(stages=grouped, batches=row["batches"], lanes=row["lanes"], measured=measured,
                all_correct=row["all_correct"], elapsed_s=row["elapsed_s"])


def compare(results, names, seed):
    records = defaultdict(list)
    for (i, name, sample_seed), observation in zip(order(names, seed), results, strict=True):
        if (observation["pair"], observation["name"], observation["seed"]) != (i, name, sample_seed):
            raise ValueError("교차 순서가 잘못됐습니다.")
        records[name].append(observation)
    out = {}
    for name, pair in records.items():
        def values(stage, field):
            return [p["stages"][stage][field] for p in pair]
        out[name] = dict(exact=all(p["all_correct"] for p in pair),
                         wrong=sum(p["measured"]["wrong"] for p in pair),
                         missed=sum(p["measured"]["failed"] for p in pair),
                         returned_without_loss=not sum(values("return", "failed")+values("return", "wrong")),
                         mean_rps={k: mean(values(k, "correct_rps")) for k, _, _ in LOAD},
                         steady_rps={k: mean(values(k, "middle_rps")) for k, _, _ in LOAD},
                         peak_ranges=values("peak", "middle_rps"),
                         recovery_p95_ms=values("return", "p95_ms"))
    return dict(comparison=out, perfect=[k for k, v in out.items() if v["exact"]])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=tuple(CONFIG))
    parser.add_argument("--seed", type=int, default=541)
    parser.add_argument("--metal", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    sequence = order(args.names, args.seed)
    plan = bench.describe(0, STAGES)
    summary = dict(plan=plan, sequence=sequence, configurations={n: CONFIG[n] for n in args.names},
                   admission_ms={n: HOLD[n][1] if n in HOLD else 0 for n in args.names},
                   note="맥 GPU 하나의 단축 비교. 인스턴스 강제 종료와 AWS 채점은 포함하지 않는다.")
    if not args.metal:
        print(json.dumps(summary, ensure_ascii=False))
        return 0
    if not args.out or args.out.exists():
        parser.error("저장할 새 경로를 지정하세요.")
    args.out.mkdir(parents=True)
    largest = max(CONFIG[n][1] for n in args.names)
    model, decode, items, tol, info, _ = bench.metal(largest, True, "static", None, False)
    summary["device"] = info
    summary["runs"] = runs = []
    for i, name, seed in sequence:
        policy, batch, queue = CONFIG[name]
        # 같은 회차의 모든 경로에 같은 순서로 원본 사진을 전달한다. JPEG 주석은 매번 새로 붙인다.
        source = sorted(items, key=lambda x: x[0].name)
        random.Random(seed).shuffle(source)
        path = args.out / f"{i}-{name}.json"
        print(f"{i+1}회 {name} 시작", file=sys.stderr, flush=True)
        settings = dict(info, seed=seed)
        result = asyncio.run(bench.run(model, decode, source, tol, stages=STAGES, interval=2,
                                      batch=batch, queue=queue, policy=policy, metadata=settings,
                                      admission_ms=summary["admission_ms"][name],
                                      low_model=model if policy == "adaptive8" else None, out=path))
        if result["admission_ms"] != summary["admission_ms"][name]:
            raise ValueError("측정한 접수 대기 시간과 실험 설정이 다릅니다.")
        run = dict(pair=i, name=name, seed=seed, **analyze(result))
        runs.append(run)
        bench.save(args.out / "summary.json", summary)
        print(json.dumps(dict(name=name, **run["measured"]), allow_nan=False), flush=True)
    summary.update(compare(runs, args.names, args.seed))
    bench.save(args.out / "summary.json", summary)
    print(json.dumps(summary["comparison"], allow_nan=False))
    return 0 if len(summary["perfect"]) == len(args.names) else 1


if __name__ == "__main__":
    sys.exit(main())
