"""무오답·무실패와 100점에 필요한 처리량, 지연, 비용을 서로 다른 가정으로 계산한다."""
import argparse
import json
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import geometric_mean

from score_frontier import ALB_HOURLY, GPU_HOURLY, LOAD, REQUESTS, SCORED_SECONDS, ideal


def transmission(sizes, gbps=10):
    """요청 본문을 전부 받은 뒤 처리하는 서버에서 선로 속도를 일정하게 본 산술 비교다."""
    if not math.isfinite(gbps) or gbps <= 0 or not sizes or any(type(n) is not int or n <= 0 for n in sizes):
        raise ValueError("유효한 사진 크기와 대역폭을 지정하세요.")
    ordered = sorted(sizes)
    # 공식 연습 도구 pct 함수와 같은 순위 산정법을 적용한다.
    values = [ordered[min(len(sizes), max(1, round(p * len(sizes) / 100 + .5))) - 1] for p in (50, 95, 99)]
    ms = [size * 8 / (gbps * 1e6) for size in values]
    return dict(samples=len(sizes), assumed_gbps=gbps, percentiles=[50, 95, 99], jpeg_bytes=values,
                payload_ms=ms, geometric_mean_ms=geometric_mean(ms))


def points_at(latencies, baseline):
    # 1ms일 때의 정확한 지연 배점 15점만 바꾼다. 로그 항은 항목마다 따로 반올림한다.
    if len(latencies) != 3 or any(not math.isfinite(t) or t <= 0 for t in latencies):
        raise ValueError("세 지연 백분위가 모두 양수여야 합니다.")
    points = [(5 - Decimal("1.25") * Decimal(str(t)).log10()).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
              for t in latencies]
    return float(Decimal(str(baseline)) - 15 + sum(points))


def scenario(fleet, idle, payload):
    if (not 1 <= idle <= 8 or type(idle) is not int or set(fleet) != set(LOAD)
            or any(type(v) is not int or not 1 <= v <= 8 for v in fleet.values())):
        raise ValueError("각 단계와 유휴 대수는 1~8대 정수여야 합니다.")
    seconds = sum(fleet[stage] * duration for stage, (_, duration) in LOAD.items())
    expense = (seconds * GPU_HOURLY + SCORED_SECONDS * ALB_HOURLY) / 3600
    minute = (idle * GPU_HOURLY + ALB_HOURLY) / 60
    comparison = ideal(expense, minute)
    rates = [rpm / 60 / fleet[stage] for stage, (rpm, _) in LOAD.items()]
    after_loss = [rpm / 60 / (fleet[stage] - 1) for stage, (rpm, _) in LOAD.items() if fleet[stage] > 1]
    budget = comparison["latency_geomean_ms_for_100_before_rounding"]
    baseline = comparison["all_correct_1ms_total"]
    # 1대가 전부인 구간은 복구 전까지 지속 처리가 불가능하다.
    return dict(fleet=fleet, idle=idle, scored_usd=expense, idle_usd_per_min=minute,
                steady_needed_per_gpu=max(rates),
                steady_needed_per_gpu_after_loss=max(after_loss) if len(after_loss) == len(LOAD) else None,
                all_correct_1ms=baseline, required_geometric_mean_ms=budget,
                payload_only_points=points_at(payload["payload_ms"], baseline),
                required_gbps_payload_only=payload["assumed_gbps"] * payload["geometric_mean_ms"] / budget,
                perfect_at_common_latency_ms={str(ms): points_at([ms]*3, baseline) for ms in (2, 5, 10, 50, 100)})


def report(sizes):
    wire = transmission(sizes)
    plans = {
        "current": ([8, 8, 8, 8, 8], 2),
        "immediate_scaling": ([2, 2, 2, 3, 8], 2),
        "two_spares_at_moderate_load": ([2, 2, 2, 4, 8], 2),
        "single_idle": ([1, 1, 1, 3, 8], 1),
        "two_always": ([2, 2, 2, 2, 2], 2),
    }
    return dict(assumptions=[
        "명세 2.1의 10장 가격·채점식으로 5개 단계의 모든 요청이 정답이고 즉시 복구한다고 가정한다.",
        "각 구간의 대수로 곧바로 전환한다고 가정한다. 기동·축소 시간과 대기열, 전송 외 지연은 제외한다.",
        "연습 사진을 같은 빈도로 보내고 서버 연결당 10Gbps를 독점한다고 가정한다. 실제 AWS 지연이나 비공개 사진 분포는 알 수 없다.",
        "장애 뒤 대당 필요량은 교체 전에도 대기열이 늘지 않는 속도다. 1대 구간이 있으면 산출하지 않는다.",
        "100점에 필요한 기하평균 지연과 대역폭은 반올림 전 식으로 역산한다. 실제 점수, 보편적 한계와 구분한다.",
    ], requests=REQUESTS, scored_seconds=SCORED_SECONDS, wire=wire,
        scenarios={k: scenario(dict(zip(LOAD, counts, strict=True)), idle, wire)
                   for k, (counts, idle) in plans.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path(__file__).parent / "data/coco_practice_v1/images")
    args = parser.parse_args()
    sizes = [p.stat().st_size for p in args.images.glob("*.jpg")]
    if len(sizes) != 1000:
        parser.error("연습 사진 1,000장이 필요합니다.")
    print(json.dumps(report(sizes), indent=2, ensure_ascii=False, allow_nan=False))
