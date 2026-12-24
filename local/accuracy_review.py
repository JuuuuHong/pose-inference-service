"""같은 사진을 반복한 횟수와 고유 표본 수를 분리해 오답률 추정, 복구, 검증량을 검토한다."""
import json
import math
from bisect import bisect_right
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import l4_plan
import score_frontier as sf
from adaptive_frontier import LOW, STRATEGIES, AdaptivePool, Timing, bad_window_probability, measurements

ROOT = Path(__file__).resolve().parent.parent
METRICS = ROOT / "local/measurements"
DEST = ROOT / "local/results/accuracy-review"
POPULATION = 29_617
STAGES = ("1", "2", "3")
STARTS = tuple(sum(duration for _, _, duration in sf.STAGES[:i]) * sf.SECOND
               for i in range(len(sf.STAGES)))


def binomial_cdf(n, errors, p):
    """이 검토에 필요한 0건 또는 1건 이하 오답의 이항 누적확률만 계산한다."""
    if (type(n) is not int or n < 1 or type(errors) is not int or errors not in (0, 1)
            or not 0 <= p <= 1):
        raise ValueError("양의 표본 수, 오답 0·1건, 0~1의 비율을 지정하세요.")
    if n <= errors:
        return 1.0
    if p == 1:
        return 0.0
    log_zero = n * math.log1p(-p)
    return math.exp(log_zero + (math.log1p(n * p / (1 - p)) if errors else 0))


def cp_upper(n, errors=0, alpha=.05):
    """단측 Clopper–Pearson 상한이다. 오답률이 상한이면 관측 오답 이하일 확률이 alpha다."""
    if not 0 < alpha < 1:
        raise ValueError("유의수준을 확인하세요.")
    binomial_cdf(n, errors, .5)
    if errors == 0:
        return -math.expm1(math.log(alpha) / n)
    if errors == n:
        return 1.0
    lo, hi = 0., 1.
    for _ in range(64):
        mid = (lo + hi) / 2
        if binomial_cdf(n, errors, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def minimum_n(target, errors=0, alpha=.05):
    """미리 고정한 최종 표본에서 상한이 목표 이하가 되는 최소 n이다. 순차 중단 규칙은 아니다."""
    if not 0 < target < 1 or not 0 < alpha < 1:
        raise ValueError("목표 오답률과 유의수준은 0과 1 사이여야 합니다.")
    lo, hi = 0, 1
    while binomial_cdf(hi, errors, target) > alpha:
        lo, hi = hi, hi * 2
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if binomial_cdf(mid, errors, target) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def finite_upper(n, errors=0, population=POPULATION, alpha=.05):
    """고정된 모집단에서 복원 없이 균등 추출했다고 가정한 정확 초기하분포 상한이다."""
    if (type(population) is not int or type(n) is not int or not 1 <= n <= population
            or type(errors) is not int or errors not in (0, 1) or not 0 < alpha < 1):
        raise ValueError("모집단·고유 표본 수·오답 수를 확인하세요.")
    denominator = math.comb(population, n)
    numerator_alpha, denominator_alpha = Fraction(str(alpha)).as_integer_ratio()
    lo, hi = errors, population + 1
    while lo + 1 < hi:
        bad = (lo + hi) // 2
        numerator = math.comb(population - bad, n)
        if errors:
            numerator += bad * math.comb(population - bad, n - 1)
        if numerator * denominator_alpha >= numerator_alpha * denominator:
            lo = bad
        else:
            hi = bad
    return lo


def finite_clean_n(target, population=POPULATION, alpha=.05):
    """최초 허용 초과 오답 개수를 가정할 때 무오답을 볼 확률이 alpha 미만인 최소 추출량이다."""
    if type(population) is not int or population <= 0 or not 0 < target < 1 or not 0 < alpha < 1:
        raise ValueError("목표·모집단·유의수준을 확인하세요.")
    bad = math.floor(population * target) + 1
    ratio = Fraction(str(alpha))
    limit = math.comb(population, bad) * ratio.numerator
    lo, hi = 0, population
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if math.comb(population - mid, bad) * ratio.denominator < limit:
            hi = mid
        else:
            lo = mid
    return hi


def interval(n, errors):
    total_bad = finite_upper(n, errors)
    return dict(distinct=n, errors=errors, estimate=errors / n,
                cp_upper_95=cp_upper(n, errors), cp_upper_99=cp_upper(n, errors, .01),
                finite_max_bad_95=total_bad, finite_upper_95=total_bad / POPULATION,
                additional_clean_if_fixed_n_reused={
                    name: max(0, minimum_n(goal, errors) - n) for name, goal in (("rank", .05), ("mean_99", .01))})


@lru_cache(maxsize=3)
def window_counts(stage):
    if stage not in STAGES:
        raise ValueError("정답률에 민감한 1~3단계만 계산합니다.")
    rpm, seconds = sf.LOAD[stage]
    return tuple(((t + sf.WINDOW) * rpm + 59) // 60 - (t * rpm + 59) // 60
                 for t in range(0, seconds, sf.WINDOW))


def last_bad_stats(weights):
    """가중치는 첫 10초부터 각 창이 마지막 미달 창이 될 확률이다."""
    if (not weights or min(weights) < 0 or not math.isclose(sum(weights), 1, abs_tol=1e-10)):
        raise ValueError("마지막 미달 창의 확률 합이 1이 아닙니다.")
    closes = [sf.WINDOW * i for i in range(1, len(weights) + 1)]
    return dict(any_later_bad=1 - weights[0], final_window_bad=weights[-1],
                mean_last_bad_s=sum(t * w for t, w in zip(closes, weights)),
                mean_recovery_points=sum(w * round(8 * max(0, 300 - t) / 300, 2)
                                         for t, w in zip(closes, weights)))


def independent(stage, p):
    """처음 10초만 장애로 미달한 뒤 모든 발송에 응답한다고 고정해 오답 영향만 본다."""
    counts = window_counts(stage)
    failures = {n: bad_window_probability(n, p) for n in set(counts)}
    return from_later_failures([failures[n] for n in counts[1:]])


def from_later_failures(probabilities):
    remaining, weights = 1., [0.] * (1 + len(probabilities))
    for i in range(len(probabilities), 0, -1):
        q = probabilities[i - 1]
        weights[i] = remaining * q
        remaining *= 1 - q
    weights[0] = remaining
    return last_bad_stats(weights)


def repeated(stage, period, errors=1):
    """고유 사진 한 묶음을 고정 순서로 반복하며 한 오류 위치의 모든 시작 위상을 열거한다."""
    if type(period) is not int or not 1 <= period <= POPULATION or errors not in (0, 1):
        raise ValueError("한 주기의 사진 수와 오답 0·1건을 확인하세요.")
    counts = window_counts(stage)
    weights = [0] * len(counts)
    for offset in range(period):
        pos = offset + counts[0]
        last = 0
        for i, n in enumerate(counts[1:], 1):
            wrong = ((pos + n) // period - pos // period) * errors
            if 100 * wrong > n:
                last = i
            pos += n
        weights[last] += 1
    return last_bad_stats([n / period for n in weights])


def target_for_recovery(stage, probability=.95):
    """추가 미달 창이 없는 확률의 분석 목표다. 시험의 별도 합격 기준이 아니다."""
    if not 0 < probability < 1:
        raise ValueError("목표 확률은 0과 1 사이여야 합니다.")
    lo, hi = 0., 1.
    for _ in range(55):
        mid = (lo + hi) / 2
        if independent(stage, mid)["any_later_bad"] <= 1 - probability:
            lo = mid
        else:
            hi = mid
    return lo


def planning(target):
    return dict(error_ceiling=target, one_lane_95={e: minimum_n(target, e) for e in (0, 1)},
                finite_clean_n_95=finite_clean_n(target),
                ten_lanes_95={e: minimum_n(target, e, .05 / 10) for e in (0, 1)})


def lane(precision, batch):
    return f"{precision}-b{batch}"


def validation_plan(pilot):
    """계획된 동일 사진의 직접 검증만 센다. HTTP 반복·예비 검사·이전 표본은 합산하지 않는다."""
    coverage, actual = {}, {}
    for _, task in l4_plan.isolated_tasks(l4_plan.ADAPTIVE):
        if task["kind"] not in ("screen", "validation"):
            continue
        size, n = task["batch"], task["n"]
        precision = "fp32" if task.get("low_load") else "fp16"
        key = lane(precision, size)
        row = coverage.setdefault(key, dict(precision=precision, batch=size, distinct_full_batch_images=0,
                                            pilot_errors=pilot["measured_wrong"][precision].get(size)))
        # 24장 중 배치 5는 마지막 4장, 배치 7은 마지막 3장이 다른 형태로 실행된다.
        row["distinct_full_batch_images"] = max(row["distinct_full_batch_images"], n - n % size)
        for start in range(0, n, size):
            stop = min(n, start + size)
            actual.setdefault(lane(precision, stop - start), set()).update(range(start, stop))
    if set(coverage) != ({lane("fp32", k) for k in (1, 2)} | {lane("fp16", k) for k in range(1, 9)}):
        raise ValueError("현재 L4 계획의 정밀도와 배치 범위를 확인하세요.")
    alpha = .05 / len(coverage)
    for key, row in coverage.items():
        size = row["batch"]
        n = row["distinct_full_batch_images"]
        row["including_matching_tail_positions"] = len(actual[key])
        # 첫 64장이 포함된 부분 배치도 제외해 완전히 분리된 묶음만 센다.
        fresh = max(0, n - math.ceil(pilot["n"] / size) * size)
        row["planned_outside_first_64"] = fresh
        # 신뢰구간 계산과 제출 후보에 적용하는 무오답 검사는 서로 다른 조건이다.
        row["if_clean"] = dict(cp_upper_95=cp_upper(n), cp_upper_joint95=cp_upper(n, 0, alpha),
                               batch_any_error_upper_95=cp_upper(n // size),
                               full_images_joint95_if_independent_batches=minimum_n(.01, 0, alpha) * size)
        for name, ceiling, errors in (("rank", .05, 0), ("mean99", .01, 0), ("mean99_one_error", .01, 1)):
            target = minimum_n(ceiling, errors, alpha)
            whole = ((target + size - 1) // size) * size
            row[name] = dict(min_full_target=whole, extra_after_planned=max(0, whole - n))
        known = row["pilot_errors"]
        observed_n = 0 if known is None else pilot["n"]
        goal = row["mean99_one_error" if known else "mean99"]["min_full_target"]
        row["extra_if_unchanged_and_no_more_wrong"] = max(0, goal - max(n, observed_n))
        row["extra_if_clean_excluding_first_64"] = max(0, row["mean99"]["min_full_target"] - fresh)
    return dict(lanes=coverage, additional_evaluations_if_clean={
        name: sum(r[name]["extra_after_planned"] for r in coverage.values()) for name in ("rank", "mean99")},
        additional_evaluations_excluding_first_64=sum(r["extra_if_clean_excluding_first_64"] for r in coverage.values()),
        additional_evaluations_if_unchanged=sum(r["extra_if_unchanged_and_no_more_wrong"] for r in coverage.values()))


class Exposure(AdaptivePool):
    """기존 모의 대기열을 변경하지 않고 응답한 사진의 실제 배치 크기를 발송 단계별로 센다."""

    def __init__(self, pilot, strategy):
        super().__init__(pilot, STRATEGIES[strategy], Timing())
        self.counts = {stage: Counter() for stage in sf.LOAD}
        self.windows = {stage: Counter() for stage in sf.LOAD}
        self.third = [Counter() for _ in window_counts("3")]

    def _complete(self, node):
        key = lane("fp32" if node.active == LOW else "fp16", len(node.running))
        for at, _ in node.running:
            i = bisect_right(STARTS, at) - 1
            stage = sf.STAGES[i][0]
            if stage in self.counts and node.busy_until - at <= 9500 * sf.TICKS:
                self.counts[stage][key] += 1
                slot = (at - STARTS[i]) // (sf.SECOND * sf.WINDOW)
                self.windows[stage][slot] += 1
                if stage == "3":
                    self.third[slot][key] += 1
        super()._complete(node)


def mixed_bad(sent, counts, error):
    """크기마다 오답률이 다른 창의 분포를 합성한다. 비응답은 이미 1% 허용량을 소모한다."""
    judged = sum(counts.values())
    allowed = sent // 100 - (sent - judged)
    if (type(sent) is not int or not 1 <= sent <= 1667 or not 0 <= judged <= sent
            or any(type(n) is not int or n < 0 or not 0 <= error[k] <= 1 for k, n in counts.items())):
        raise ValueError("비응답 수와 오답률을 확인하세요.")
    if allowed < 0:
        return 1.
    if judged == sent and len({error[k] for k in counts}) == 1:
        p = error[next(iter(counts))]
        return 1. if p == 1 else bad_window_probability(sent, p)
    # 확률생성함수의 차수를 허용 오답 수에서 자른다. 잘린 확률은 이미 미달이다.
    totals = [1.]
    for key, n in counts.items():
        p = error[key]
        if not p:
            continue
        terms = [math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(min(n, allowed) + 1)]
        updated = [0.] * (allowed + 1)
        for j, a in enumerate(totals):
            for k, b in enumerate(terms[:allowed + 1 - j]):
                updated[j + k] += a * b
        totals = updated
    return min(1., max(0., 1 - sum(totals)))


def mixed_recovery(third, rates):
    risks = [mixed_bad(n, row, rates) for n, row in zip(window_counts("3"), third, strict=True)]
    if risks[0] != 1:
        raise ValueError("첫 창의 장애 조건이 달라졌습니다.")
    return from_later_failures(risks[1:])


def b3_sensitivity(third, point, planned):
    """FP16 3장만 검증으로 개선될 때 다른 배치의 오답이 남기는 영향을 본다."""
    risks = {}
    for name, p in (("point_with_unmeasured_at_one_per_64", 1 / 64), ("b3_clean", 0.),
                    ("b3_planned_clean_upper95", cp_upper(planned))):
        risks[name] = mixed_recovery(third, {**point, "fp16-b3": p})
    # 다른 배치의 오답률을 고정한 조건부 역산이다. 나머지 배치의 불확실성을 포함한 보장은 아니다.
    for name, other in (("others_clean", dict.fromkeys(point, 0.)), ("others_at_point", point)):
        lo, hi = 0., 1.
        for _ in range(48):
            mid = (lo + hi) / 2
            risk = mixed_recovery(third, {**other, "fp16-b3": mid})["any_later_bad"]
            if risk <= .05:
                lo = mid
            else:
                hi = mid
        risks[name] = dict(ceiling=lo, minimum_clean_n95=minimum_n(lo)) if lo else None
    return risks


def projected(rows, cost, error):
    """오답 때문에 접수·시간·비용이 바뀌지 않는 조건에서 정답 수 기댓값으로 단가를 계산한다."""
    if not math.isfinite(cost) or cost <= 0 or set(rows) != set(sf.LOAD):
        raise ValueError("5단계의 응답 수와 채점 구간 비용을 확인하세요.")
    successes = {}
    judged, expected = 0, 0.
    for stage, counts in rows.items():
        rpm, seconds = sf.LOAD[stage]
        sent = rpm * seconds // 60
        if sum(counts.values()) > sent or any(type(n) is not int or n < 0 or not 0 <= error[k] <= 1
                                              for k, n in counts.items()):
            raise ValueError("응답 수 또는 오답률을 확인하세요.")
        correct = sum(n * (1 - error[k]) for k, n in counts.items())
        successes[stage] = correct / sent
        judged += sum(counts.values())
        expected += correct
    if judged == 0:
        raise ValueError("정확도 분모가 비어 있습니다.")
    usd = 1000 * cost / expected if expected else None
    return dict(expected_correct=expected, expected_accuracy=expected / judged, stage_success=successes,
                usd_per_1000_at_expected_count=usd, cost_points_at_expected_count=-20 * math.log10(usd) / 3 if usd else None,
                accuracy_points_at_expected_count=5 * expected / judged,
                success_points_at_expected_count=5 * sum(s for k, s in successes.items() if k != "3"),
                fault_points_at_expected_count=12 * successes["3"])


def policy_risk(pilot, strategy, plan):
    model = Exposure(pilot, strategy)
    baseline = sf.replay(model, "3")
    keys = {k for row in model.counts.values() for k in row}
    if not keys <= set(plan["lanes"]):
        raise ValueError("정밀도나 배치 크기가 측정 계획과 다릅니다.")
    pilot_errors = {k: plan["lanes"][k]["pilot_errors"] for k in keys}
    unknown = {k for k in keys if pilot_errors[k] is None}
    missing, bad, projected_cost = {}, {}, baseline["scored_usd"]
    for stage, row in model.counts.items():
        stats = baseline["stages"][stage]
        if sum(row.values()) != stats["correct"] + stats["wrong"]:
            raise ValueError("기존 시뮬레이터와 배치별 응답 합계가 다릅니다.")
        missing[stage] = sum(row[k] for k in unknown)
        rpm, seconds = sf.LOAD[stage]
        bad[stage] = sum(100 * model.windows[stage][i] < 99 * (((t + 10) * rpm + 59) // 60 - (t * rpm + 59) // 60)
                         for i, t in enumerate(range(0, seconds, 10)))
    projected_scenarios = {}
    for name, rate in (("all_clean", 0.), ("one_per_64", 1 / 64), ("upper_clean_64", cp_upper(64)),
                       ("upper_one_64", cp_upper(64, 1)), ("upper_clean_1000", cp_upper(1000)),
                       ("joint_upper_clean_1000", cp_upper(1000, 0, .005))):
        projected_scenarios[name] = projected(model.counts, projected_cost, dict.fromkeys(keys, rate))
    # 관측하지 않은 크기에 대한 검증 전 최악의 상한은 1이다. 보간한 오답률은 보장이 아니다.
    rates = {k: 1. if e is None else cp_upper(pilot["n"], e, .005) for k, e in pilot_errors.items()}
    projected_scenarios["unmeasured_unconstrained"] = projected(model.counts, projected_cost, rates)
    point = {k: 1 / 64 if e is None else e / pilot["n"] for k, e in pilot_errors.items()}
    return dict(fault="3", scored_usd=projected_cost, judged_by_stage_and_batch=model.counts,
                unmeasured_batches=sorted(unknown), unmeasured_judged_by_stage=missing,
                stage3_b3_only_change=b3_sensitivity(model.third, point, plan["lanes"]["fp16-b3"]["distinct_full_batch_images"]),
                bad_windows_even_if_all_responses_correct=bad,
                legacy=dict(correct=baseline["correct"], wrong=baseline["wrong"], failed=baseline["failed"],
                            stage_success={k: v["success"] for k, v in baseline["stages"].items()},
                            usd_per_1000=baseline["usd_per_1000_correct"], points=baseline["points"]),
                sensitivity=projected_scenarios)


def review():
    def load(name):
        return json.loads((METRICS / name).read_text(encoding="utf-8"))

    raw = load("l4-gcp-20261222.json")
    pilot = measurements(raw)
    mps, = [r for r in load("precision-20261223.json")["mps"] if r["run"] == "full"]
    if (pilot["n"] != 64 or pilot["seed"] != 233 or raw["distinct_images_over_tolerance"] != 1
            or (mps["n"], mps["wrong"], mps["batch"]) != (1000, 0, 1)):
        raise ValueError("저장된 L4 또는 연습 측정의 조건을 확인하세요.")
    plan = validation_plan(pilot)
    intervals = [interval(n, e) for n, e in ((24, 0), (64, 0), (64, 1), (1000, 0), (1000, 1))]
    rates = dict(clean_point=0., error_1_of_64=1 / 64, error_1_of_1000=.001, threshold_1pct=.01,
                 clean64_upper95=cp_upper(64), one64_upper95=cp_upper(64, 1),
                 clean1000_upper95=cp_upper(1000), clean1000_joint10_upper95=cp_upper(1000, 0, .005))
    recovery = {}
    for stage in STAGES:
        sizes = window_counts(stage)
        recovery[stage] = dict(counts=dict(Counter(sizes)), allowed={s: s // 100 for s in set(sizes)},
                               independent={name: independent(stage, p) for name, p in rates.items()},
                               repeated=dict(one_in_64=repeated(stage, 64), one_in_1000=repeated(stage, 1000),
                                             clean1000=repeated(stage, 1000, 0)),
                               no_further_miss_probability_95=planning(target_for_recovery(stage)))
    return dict(mode="local_simulation_only", population=POPULATION, pilot_seed=pilot["seed"],
                measured_wrong_per_64=pilot["measured_wrong"], unique_pilot_failures=raw["distinct_images_over_tolerance"],
                practice_other_device={key: mps[key] for key in ("device", "seed", "batch", "n", "wrong")},
                intervals=intervals, rates=rates, recovery=recovery, thresholds=dict(rank=planning(.05), mean99=planning(.01)),
                validation_plan=plan, strategies={name: policy_risk(pilot, name, plan) for name in ("fixed4", "dual8")},
                notes=[
                    "명세 5장은 정확도를 자격으로만 설명하지만 10장 표는 5점을 준다. 두 조건을 유지하고 실제 채점 코드는 바꾸지 않았다.",
                    "오답률은 응답 중 오답 비율이다. 비응답·거절·시간 초과는 단계 성공률과 복구 판정에 포함한다.",
                    "단측 정확 이항 신뢰상한은 미리 정한 모델·표본 수와 대표성 있는 독립 추출을 가정한다. 상한 자체가 미래 오답률의 예측값은 아니다.",
                    "초기하분포 수치는 29,617장 중 균등 비복원 추출·사진별 결과 고정 가정이다. 연습 사진이 실제로 그러한 표본인지는 모른다.",
                    "연습 1,000장 무오답은 저장된 맥 GPU 배치 1 기록이다. L4 결과에 더하거나 같은 오답률로 인정하지 않는다.",
                    "기존 64장과 후속 1,000장은 같은 시드로 겹친다. JPEG 주석 변경·재전송·다른 배치로 같은 사진을 반복해도 새로운 사진이 늘지 않는다.",
                    "서로 다른 10개 정밀도·크기의 동시 상한에는 Bonferroni 보정을 적용했다. 추가 모델 선택이나 중간 확인을 거치면 별도 검증이 필요하다.",
                    "검증량은 최종 오답 0건 또는 1건을 가정한 고정 표본 설계다. 부족한 수를 채웠다고 기존 오답이 사라지지 않는다.",
                    "검증 계획은 실행 전 가정이다. 전용 검사에서 완전한 묶음으로 처리할 고유 사진만 세며, 다른 크기의 마지막 부분 묶음은 별도 표시한다.",
                    "첫 64장을 제외하는 안은 L4 예비 실험 사진과 그 사진을 포함한 묶음을 뺀 추정이다. 다른 장치나 튜닝에서의 사진 노출까지 배제하지 못한다.",
                    "추가 검증량 합은 서로 다른 크기별 추론 수다. 같은 사진을 여러 크기로 검증하면 필요한 고유 원본 수보다 커질 수 있다.",
                    "묶음 내 사진의 오답이 서로 의존하는 경우에는 묶음 단위로 독립이며 하나라도 틀리면 실패하는 보수적 상한도 표시한다.",
                    "복구 비교는 단계 시작 직후 첫 10초 창만 장애로 미달하며 이후 모두 응답한다고 두고, 마지막 99% 미달 창까지의 시간과 점수를 본다.",
                    "독립 모형은 실제 오답률을 고정한 조건부 계산이다. 반복 모형은 같은 사진 순서를 유지하고 첫 위치만 균등하게 바꾼 특수 사례다.",
                    "추가 미달이 없을 확률 95%는 통계 분석 목표다. 공식 합격선이 아니며 신뢰수준 95%와도 별개다.",
                    "배치 노출은 기존 L4 지연 기반 8대 모의 실험의 3단계 시작 장애 한 경우다. 1~3단계의 오답 민감도와 4~5단계의 용량 한계를 분리한다.",
                    "미측정 크기에 1/64를 넣는 기존 가정과 최대 1을 허용한 한계를 구분했다. 단계별·크기별 사진 난이도가 같다는 근거는 없다.",
                    "3장 배치만 바꾼 경우의 검증량은 다른 크기의 오답률을 점추정치 또는 0으로 고정한다. 배치 하나만 검증하면 된다는 뜻은 아니다.",
                    "비용은 채점 구간 비용을 정답 수 기댓값으로 나눈 환산치다. 비용 점수의 기댓값이나 공식 총점은 아니다.",
                ])


def main():
    report = review()
    DEST.mkdir(exist_ok=True, parents=True)
    path = DEST / "report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
