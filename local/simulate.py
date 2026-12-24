"""명세 2.1 전체 요청을 가상 시계로 계산한다. 실제 HTTP 요청이나 AWS 호출은 없다."""
import argparse
import json
import math
from collections import Counter

from elastic import CapacityPlan
from capacity import Outage, Pool, STAGES, add_options

GPU_HOURLY = 0.989
ALB_HOURLY = 0.0225
TIMEOUT = 10


def percentiles(histogram):
    total = sum(histogram.values())
    result = {}
    count = 0
    for micros, n in sorted(histogram.items()):
        count += n
        for p in (50, 95, 99):
            if count * 100 >= total * p:
                result.setdefault(f"p{p}_ms", micros / 1000)
    return result


def recovery(windows, accuracy):
    # 장애 발생 시각에서 시작하는 10초 구간 단위. 마지막 구간도 실패하면 관측이 잘린다.
    last_bad = 0
    for i, (sent, ok) in enumerate(windows, 1):
        if sent and ok * accuracy < sent * 0.99:
            last_bad = i * 10
    return last_bad, last_bad == len(windows) * 10


def points(value, weight, scale):
    if value is None:
        return 0
    return min(weight, max(0, weight * -math.log10(value) / scale))


def score_limits(scored_usd, idle_usd, sent):
    # 지연 항목을 각각 5점으로 제한한 경우와, 표의 로그식을 그대로 외삽한 경우를 구분한다.
    best_cost = points(scored_usd * 1000 / sent, 20, 3)
    sustainability = points(idle_usd, 5, 4)
    # 무상한 외삽에서는 비용과 지속가능성의 로그식도 배점에 맞춰 자르지 않는다.
    raw_cost = -20 * math.log10(scored_usd * 1000 / sent) / 3
    raw_idle = -5 * math.log10(idle_usd) / 4
    threshold = 10 ** ((raw_cost + raw_idle - 25) / 3.75)
    return {
        "all_correct_cost_points": round(best_cost, 2),
        "total_if_latency_full_marks": round(75 + round(best_cost, 2) + round(sustainability, 2), 2),
        "uncapped_latency_geomean_ms_for_100": round(threshold, 5),
    }


def simulate(workers, gpu_rps, queue, fault_stage, fault_at, exclude_after, replace_after, accuracy,
             min_workers=None, boot_seconds=300, *, fast=True, reserve=False):
    if not 0 <= accuracy <= 1:
        raise ValueError("가정 정확도는 0~1 사이여야 합니다.")
    offset = 0
    for name, _, seconds in STAGES:
        if name == fault_stage:
            break
        offset += seconds
    if fault_stage not in ("1", "2", "3", "4", "5") or not 0 <= fault_at < seconds or fault_at % 10:
        raise ValueError("장애 시각은 선택한 채점 단계 안에서 10초 단위로 지정하세요.")
    fault = Outage(offset + fault_at, exclude_after, replace_after)
    plan = CapacityPlan(workers if min_workers is None else min_workers, workers, boot_seconds, reserve)
    pool = Pool(plan.ready, gpu_rps, queue, fault)
    scored_worker_seconds = idle_worker_seconds = 0
    events = []
    next_minute, arrivals = 60, 0
    idle_begin = sum(stage[2] for stage in STAGES) - 180

    histogram = Counter()
    windows = [[0, 0] for _ in range((seconds - fault_at) // 10)]
    stages = {}
    start = 0
    for name, rpm, seconds in STAGES:
        sent = rpm * seconds // 60
        counts = Counter()
        k = 0
        while k < sent:
            now = start + k * 60 / rpm
            if now >= next_minute:
                plan.minute(next_minute, arrivals)
                arrivals = 0
                next_minute += 60
            ready = plan.available(now)
            if not events or events[-1][1:] != (plan.billed, ready):
                events.append((now, plan.billed, plan.ready))
                pool.resize(plan.ready)
            status, latency = pool.reserve(now)
            if latency > TIMEOUT + 1e-9:
                status = "timeout"
            step = 1
            if fast and status == 503:
                # 모든 큐가 찼으면 다음 완료나 라우팅 상태 변화 전까지 모두 같은 거절이다.
                # 분 경계와 10초 복구 구간을 가로지르지 않는다.
                boundary = min(next_minute, start + seconds)
                for change in (plan.ready_at, fault.start, fault.start + exclude_after,
                               fault.start + replace_after):
                    if change is not None and now < change < boundary:
                        boundary = change
                if name == fault_stage and now >= fault.start:
                    boundary = min(boundary, fault.start + 10 * (1 + int((now - fault.start) // 10)))
                for pending in pool.slots:
                    if pending:
                        boundary = min(boundary, pending[0] - 1e-9)
                # 정수 내림으로 경계 직전의 한 건은 보수적으로 다시 계산한다.
                step = min(sent - k, max(1, int((boundary - start) * rpm / 60) - k))
            arrivals += step
            k += step
            counts[status] += step
            if name == fault_stage and now >= fault.start:
                bucket = windows[int((now - fault.start) // 10)]
                bucket[0] += step
                bucket[1] += status == 200
            elif status == 200 and name not in ("warmup", fault_stage, "idle"):
                histogram[max(1, round(latency * 1_000_000))] += 1
        stages[name] = {
            "sent": sent, "http_200": counts[200], "http_502": counts[502],
            "http_503": counts[503], "timeout": counts["timeout"],
            "expected_success": counts[200] * accuracy / sent,
        }
        start += seconds

    normal = [stages[n]["expected_success"] for n, _, _ in STAGES[1:-1] if n != fault_stage]
    mean_success = sum(normal) / len(normal)
    fault_success = stages[fault_stage]["expected_success"]
    rec, censored = recovery(windows, accuracy)
    lat = percentiles(histogram) if accuracy else {}
    hourly = GPU_HOURLY * workers + ALB_HOURLY
    scored_s = sum(s for _, _, s in STAGES[1:-1])
    correct = sum(stages[n]["http_200"] for n, _, _ in STAGES[1:-1]) * accuracy
    # 채점 구간에 걸친 대수와 한가 구간 마지막 180초를 각각 적분한다.
    for (begin, billed, _), (end, _, _) in zip(events, events[1:] + [(start, 0, 0)]):
        scored_worker_seconds += billed * max(0, min(end, start - STAGES[-1][2]) - max(begin, STAGES[0][2]))
        idle_worker_seconds += billed * max(0, end - max(begin, idle_begin))
    scored_usd = (scored_worker_seconds * GPU_HOURLY + ALB_HOURLY * scored_s) / 3600
    idle_usd = (idle_worker_seconds * GPU_HOURLY / 180 + ALB_HOURLY) / 60
    per_k = scored_usd * 1000 / correct if correct else None
    # 정적 항목은 기준 템플릿 검사 결과를 유지한다는 가정. 명세 10장 표를 적용한다.
    def subtotal(*items):
        return round(sum(round(item, 2) for item in items), 2)

    # 명세는 장애 단계 종료 직후의 관측 범위를 명시하지 않는다. 마지막 창도
    # 실패하면 단계 말의 점수는 상한이며 실제 복구를 확인할 때까지 하한은 0점이다.
    recovery_upper = round(8 * max(0, 1 - rec / 300), 2)
    recovery_lower = 0.0 if censored else recovery_upper
    scores = {
        "performance": subtotal(20 * mean_success, 5 * accuracy,
                                *(points(ms / 10000, 5, 4) for ms in lat.values())),
        "resilience": subtotal(12 * fault_success, recovery_upper),
        "cost": subtotal(points(per_k, 20, 3)),
        "sustainability": subtotal(points(idle_usd, 5, 4)),
        "security_assumed": 10, "operations_assumed": 5,
    }
    total = round(sum(scores.values()), 2) if accuracy >= .95 and correct else None
    conservative = round(total - recovery_upper + recovery_lower, 2) if total is not None else None
    targets = score_limits(scored_usd, idle_usd, sum(stages[n]["sent"] for n, _, _ in STAGES[1:-1]))
    return {
        "mode": "simulation_only",
        "assumptions": dict(workers=workers, gpu_rps=gpu_rps, queue=queue, accuracy=accuracy,
                            min_workers=plan.minimum, boot_seconds=boot_seconds, reserve=reserve,
                            fault_stage=fault_stage, fault_at=fault_at, exclude_after=exclude_after,
                            replace_after=replace_after),
        "stages": stages, "normal_mean_success": mean_success, **lat,
        "last_bad_window_end_s": rec, "recovery_censored": censored,
        "recovery_points_range": [recovery_lower, recovery_upper],
        "conservative_resilience": subtotal(12 * fault_success, recovery_lower),
        "conservative_total": conservative,
        "capacity_events_s_billed_ready": events,
        "scored_usd": round(scored_usd, 5), "idle_usd_per_min": round(idle_usd, 5),
        "hourly_usd": round(hourly, 5), "precheck_62min_usd": round(hourly * 62 / 60, 4),
        "scored_usd_per_1000_correct": round(per_k, 6) if per_k else None,
        "score_components": scores, "optimistic_limits": targets,
        "estimated_total": total,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--reserve", action="store_true", help="최대 대수로 시작하고 급감 또는 지속 저부하 때 축소")
    parser.add_argument("--min-workers", type=int, help="지정하면 요청 수에 따라 ASG 확장·축소")
    parser.add_argument("--boot-seconds", type=int, default=300, help="추가 워커의 요청 처리 준비 시간")
    parser.add_argument("--fault-stage", choices=list("12345"), default="3")
    parser.add_argument("--fault-at", type=int, default=0, help="해당 단계 시작 후 경과 초")
    parser.add_argument("--accuracy", type=float, default=1.0, help="시간 내 200 응답 중 정답 비율 가정")
    try:
        print(json.dumps(simulate(**vars(parser.parse_args())), indent=2))
    except ValueError as exc:
        parser.error(str(exc))
