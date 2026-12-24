"""L4 실측 파일로 대기 정책을 비교한다. 시험과 외부 서비스는 호출하지 않는다."""
import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

from simulate import ALB_HOURLY, GPU_HOURLY, percentiles, points
from simulate_batches import LOAD, TICKS, curves, interpolate, worker


def stage_stats(times, stage, workers, burst, size, queue, wait_ms, adaptive, **recent):
    """단계별 백분위를 평균내지 않도록 개별 응답 시간 분포를 유지한다."""
    rpm, seconds = LOAD[stage]
    total = rpm * seconds // 60
    base, extra = divmod(total, workers)
    stats = Counter()
    for count, copies in ((base, workers - extra), (base + 1, extra)):
        if copies:
            args = count, 60000 * TICKS * workers // rpm, times, size, round(wait_ms * TICKS)
            part = worker(*args, size * (1 + queue), adaptive, 9500 * TICKS, burst, **recent)
            for key, value in part.items():
                stats[key] += value * copies
    hist = {k[1]: v for k, v in stats.items() if isinstance(k, tuple) and k[0] == "us"}
    completed = sum(hist.values())
    return dict(sent=total, within_limit=completed, fraction=completed / total,
                batch3_images=3 * stats["batch", 3], latency_ms=percentiles(hist),
                batches={n: stats["batch", n] for n in range(1, size + 1) if stats["batch", n]}), hist


def score(normal, outage, histograms, fault, accuracy):
    """한 단계 전체가 7대인 가정이다. 성능 40점, 장애 성공률 12점, 비용 20점만 비교한다."""
    normal_stages = [s for s in LOAD if s != fault]
    # 오답은 지연과 무관하게 일정한 비율로 생긴다고 가정한다.
    pooled = Counter()
    for s in normal_stages:
        pooled.update(histograms[s])
    latency = percentiles(pooled)
    success = accuracy * mean(normal[s]["fraction"] for s in normal_stages)
    completed = sum(pooled.values()) + outage[fault]["within_limit"]
    # 교체 중인 워커 하나까지 8대로 고정 과금하는 비교용 가정이다.
    seconds = sum(duration for _, duration in LOAD.values())
    usd = (8 * GPU_HOURLY + ALB_HOURLY) * seconds / 3600
    per_k = usd * 1000 / (completed * accuracy) if completed else None
    parts = [20 * success, 5 * accuracy if completed else 0,
             *(points(ms / 10000, 5, 4) for ms in latency.values()),
             12 * outage[fault]["fraction"] * accuracy, points(per_k, 20, 3)]
    return round(sum(round(p, 2) for p in parts), 2)


def scenario(measured, policy, accuracy, burst, slow3=False):
    ms = interpolate(measured)
    if slow3 and 3 not in measured and 4 in measured:
        ms[3] = measured[4]
    ticks = {k: max(1, round(v * TICKS)) for k, v in ms.items()}
    normal, outage, histograms = {}, {}, {}
    for stage in LOAD:
        normal[stage], histograms[stage] = stage_stats(ticks, stage, 8, burst, **policy)
        outage[stage], _ = stage_stats(ticks, stage, 7, burst, **policy)
    scores = {s: score(normal, outage, histograms, s, accuracy) for s in LOAD}
    return dict(mean_72=round(mean(scores.values()), 3), fault_stage_72=scores,
                normal=normal, outage=outage)


def sweep(report, profile="direct", precision="fp16", waits=(2, 15, 35, 40, 50),
          bursts=(1, 2), accuracy=None, slow3=False, overload_wait_ms=0, overload_window_ms=100):
    rows = [r for r in report["results"] if (r["profile"], r["precision"]) == (profile, precision)]
    if not rows:
        raise ValueError("선택한 프로필과 정밀도 측정값이 없습니다.")
    if accuracy is None:
        accuracy = min(r["accuracy"] for r in rows)
    if (not .95 <= accuracy <= 1 or not waits or not bursts or any(not 0 <= w <= 50 for w in waits)
            or any(type(b) is not int or b < 1 for b in bursts)):
        raise ValueError("정확도는 0.95~1, 대기는 0~50ms, 동시 도착 수는 1 이상의 정수입니다.")
    if not 0 <= overload_wait_ms <= 50 or not 0 < overload_window_ms <= 1000:
        raise ValueError("과부하 대기 시간과 적용 구간을 확인하세요.")
    results = {}
    for latency in ("mean", "p95"):
        measured = next(m for p, k, m in curves(report, latency) if (p, k) == (profile, precision))
        for size, queue, wait_ms, adaptive in product(sorted(measured), (1, 0), waits, (True, False)):
            # 단일 입력은 배치 수집 대기가 없다.
            if size == 1 and (wait_ms != waits[0] or not adaptive):
                continue
            cfg = dict(size=size, queue=queue, wait_ms=wait_ms, adaptive=adaptive)
            if overload_wait_ms:
                if queue or not adaptive:
                    continue
                cfg.update(recent_ms=overload_window_ms, recent_wait_ms=overload_wait_ms,
                           wait_from="rejected")
            key = (size, queue, wait_ms, adaptive)
            cases = results.setdefault(key, dict(policy=cfg, cases={}))["cases"]
            for burst in bursts:
                cases[f"{latency}_burst{burst}"] = scenario(measured, cfg, accuracy, burst, slow3)
    for row in results.values():
        scores = [case["mean_72"] for case in row["cases"].values()]
        row.update(mean_72=round(mean(scores), 4), min_case_72=min(scores))
    ranked = sorted(results.values(), key=lambda r: (r["mean_72"], r["min_case_72"]), reverse=True)
    return dict(profile=profile, precision=precision, assumed_accuracy=accuracy, slow3=slow3, ranked=ranked,
                notes=[
                    "비교용 부분점수다. 복구 시간, 보안, 운영, 지속가능성은 제외하고 8대와 ALB 비용을 고정한다.",
                    "정상 단계는 8대, 장애 단계는 처음부터 7대다. 단계마다 빈 상태에서 시작한다. 실제 전환과 HTTP는 제외한다.",
                    "균등 순환 도착에 실측 평균 또는 p95 모델 지연과 평균 디코딩 시간을 적용한다. 시나리오와 장애 단계는 동일 가중치다.",
                    "미측정 크기는 선형 보간한다. slow3는 미측정 배치 3에 배치 4 시간을 적용한다.",
                    "정확도 기본값은 선택 프로필의 배치별 실측 중 최솟값이다. 모든 배치와 지연에 같은 비율을 가정한다.",
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--profile", default="direct")
    parser.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    parser.add_argument("--waits", nargs="+", type=float, default=[2, 15, 35, 40, 50])
    parser.add_argument("--bursts", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--overload-wait-ms", type=float, default=0,
                        help="직전 추론 중 거절된 요청이 있을 때만 별도 대기하는 설정을 탐색한다.")
    parser.add_argument("--overload-window-ms", type=float, default=100)
    parser.add_argument("--accuracy", type=float)
    parser.add_argument("--slow3", action="store_true")
    args = vars(parser.parse_args())
    try:
        report = json.loads(args.pop("report").read_text(encoding="utf-8"))
        print(json.dumps(sweep(report, **args), indent=2, ensure_ascii=False, allow_nan=False))
    except (OSError, KeyError, ValueError, TypeError, StopIteration) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
