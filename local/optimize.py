"""점수식을 고정하고 대기열과 ASG 하한을 전수 비교하는 오프라인 최적화."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from capacity import STAGES
from simulate import ALB_HOURLY, GPU_HOURLY, simulate

TARGET = 100
BOOTS = (300, 600)
STAGES_SCORED = tuple(n for n, _, _ in STAGES[1:-1])


def upper_bound(rate):
    """처리량은 고정하고 비용은 최저, 성공률과 정확도는 100%로 보아도 가능한 점수."""
    hours = sum(seconds for _, _, seconds in STAGES[1:-1]) / 3600
    sent = sum(seconds * rpm // 60 for _, rpm, seconds in STAGES[1:-1])
    low = 2 * GPU_HOURLY + ALB_HOURLY
    cost = -20 * math.log10(low * hours * 1000 / sent) / 3
    idle = -5 * math.log10(low / 60) / 4
    latency = 5 * (1 - math.log10(1000 / rate) / 4)
    # 10장 로그식을 배점으로 자르지 않은 쪽도 함께 계산한다.
    return {"capped": round(60 + min(20, round(cost, 2)) + min(5, round(idle, 2))
                            + 3 * min(5, round(latency, 2)), 2),
            "raw_formula": round(60 + round(cost, 2) + round(idle, 2) + 3 * round(latency, 2), 2)}


def evaluate(minimum, queue, rate, accuracy, *, fast=True, onset=0, reserve=False):
    rows = []
    for boot in BOOTS:
        for stage in STAGES_SCORED:
            if minimum == 8 and boot == BOOTS[-1]:
                # 고정 대수에서는 기동 지연이 두 시나리오에서 같다.
                rows.append(dict(rows[int(stage)-1], boot=boot))
                continue
            start = onset if onset >= 0 else next(s for n, _, s in STAGES if n == stage) + onset
            r = simulate(8, rate, queue, stage, start, 10, 60, accuracy, minimum, boot, fast=fast,
                         reserve=reserve)
            if r["estimated_total"] is None:
                raise ValueError("정답이 없거나 정확도 기준 미달")
            # 관측이 잘린 경우 후보 비교에는 미확인 복구 점수를 제외한다.
            rows.append(dict(boot=boot, stage=stage, total=r["conservative_total"],
                             stage_end_total=r["estimated_total"],
                             resilience=r["conservative_resilience"],
                             fault_success=r["stages"][stage]["expected_success"],
                             recovery=r["last_bad_window_end_s"], censored=r["recovery_censored"], p95=r.get("p95_ms"),
                             cost=r["scored_usd"], idle=r["idle_usd_per_min"]))
    totals = [r["total"] for r in rows]
    return dict(minimum=minimum, queue=queue, reserve=reserve, onset=onset, worst=min(totals), average=round(mean(totals), 3),
                best=max(totals), scenarios=rows)


def safe(trial, baseline):
    # 같은 시나리오에서 고정 8대에 비해 안정성 점수를 잃거나 복구가 늦어지면 채택하지 않는다.
    if trial["onset"] != baseline["onset"]:
        raise ValueError("장애 시각이 다른 실험입니다.")
    return all((a["boot"], a["stage"]) == (b["boot"], b["stage"]) and
               a["resilience"] >= b["resilience"] and a["recovery"] <= b["recovery"]
               and (not a["censored"] or b["censored"])
               for a, b in zip(trial["scenarios"], baseline["scenarios"], strict=True))


def rank(trial):
    return trial["worst"], trial["average"]


def search(rate, accuracy, custom=False):
    if not .95 <= accuracy <= 1 or not math.isfinite(rate) or rate <= 0:
        raise ValueError("검증하려는 처리량과 정확도를 확인하세요.")
    trials = []
    best = None
    for queue in ((1, 0) if custom else (1,)):
        # 같은 부하 이력에서 초기 여유 용량을 둔 후보는 한가 구간까지 모두 8대다.
        # 따라서 이 후보군은 축소 후 비용이 가장 낮은 하한 2대만 비교한다.
        configs = [(n, False) for n in range(8, 1, -1)] + [(2, True)]
        for minimum, reserve in configs:
            trial = evaluate(minimum, queue, rate, accuracy, reserve=reserve)
            trial["safe"] = safe(trial, trials[0]) if trials else True
            trials.append(trial)
            if trial["safe"] and (best is None or rank(trial) > rank(best)):
                best = trial
            print(minimum, queue, reserve, trial["worst"], trial["average"], trial["safe"], flush=True)
    # 120초 경과 시점과 구간 종료 30초 전은 탐색에서 사용하지 않은 검증 조건이다.
    validation = []
    for onset in (120, -30):
        original = evaluate(8, 1, rate, accuracy, onset=onset)
        result = evaluate(best["minimum"], best["queue"], rate, accuracy,
                          onset=onset, reserve=best["reserve"])
        validation.append(dict(original=original, result=result,
                               passed=safe(result, original) and rank(result) >= rank(original)))
    passed = all(test["passed"] for test in validation)
    accepted = best if passed else trials[0]
    # 후보가 탈락했으면 기존 구성의 검증 결과로 목표 달성 여부를 판정한다.
    checked = "result" if passed else "original"
    verified_worst = min([accepted["worst"]] + [test[checked]["worst"] for test in validation])
    return dict(mode="offline_simulation", gpu_rps_assumption=rate, accuracy_assumption=accuracy,
                target=TARGET, upper_bound=upper_bound(rate), trials=trials, winner=accepted,
                custom=custom, validation=validation,
                verified_worst=verified_worst, recovery_policy="conservative",
                stop="target_met" if verified_worst >= TARGET else "search_exhausted")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-rps", type=float, default=30)
    parser.add_argument("--accuracy", type=float, default=1)
    parser.add_argument("--custom", action="store_true", help="직접 만든 배치 1 이미지의 대기 슬롯 0도 탐색")
    args = parser.parse_args()
    result = search(args.gpu_rps, args.accuracy, args.custom)
    out = Path(__file__).parent / "results" / f"loop-{args.gpu_rps:g}-{args.accuracy:g}-{int(args.custom)}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(out, result["stop"], result["upper_bound"])
