"""37분 원본에서 장애 뒤 복구 판정을 언제까지 보는지에 따른 민감도를 계산한다."""
import argparse
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
import json
from pathlib import Path

import endurance_projection as ep
import score_frontier as score
import scaling_review as scaling


SCOPES = ("stage", "through_scoring")
WEIGHTS = ("stage_uniform", "time_uniform")
INTERVAL = ep.INTERVAL


def credit(seconds):
    if type(seconds) is not int or seconds < 0 or seconds % INTERVAL:
        raise ValueError("장애 이후 10초 단위 경과 시간이 필요합니다.")
    return (Decimal(8) * max(0, 300 - seconds) / 300).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)


def last_bad(rows, stage, at, correct):
    """초기 장애 단계의 종료 시점과 채점 종료 시점에서 마지막 미복구 창을 각각 찾는다."""
    if (stage not in score.LOAD or set(rows) != set(score.LOAD) or type(at) is not int
            or at % INTERVAL or not 0 <= at < score.LOAD[stage][1]):
        raise ValueError("단계와 장애 시각을 확인하세요.")
    start = scaling.BEGIN[stage] + at
    local_end = global_end = bad = 0
    for name, (_, seconds) in score.LOAD.items():
        if len(rows[name]) * INTERVAL != seconds:
            raise ValueError("구간별 10초 창의 수가 다릅니다.")
        for i, row in enumerate(rows[name]):
            elapsed = scaling.BEGIN[name] + i * INTERVAL - start
            if elapsed < 0:
                continue
            if row.sent * 99 > correct[id(row)] * 100:
                bad += 1
                global_end = elapsed + INTERVAL
                if name == stage:
                    local_end = global_end
    return local_end, global_end, bad


def _quantiles(values):
    """각 경우의 확률을 분수로 유지해 동점의 질량까지 포함한다."""
    total = sum(values.values())
    if not total:
        return None
    if any(w <= 0 for w in values.values()):
        raise ValueError("확률 질량은 양수여야 합니다.")
    before = Fraction(0)
    one_mean = median_mean = 0
    one, middle = {}, {}
    for sample, weight in sorted(values.items()):
        p = before + Fraction(weight, total)
        # 서로 독립인 세 번 중 적어도 두 번이 이 점수 이하일 누적 확률이다.
        previous = 3 * before**2 - 2 * before**3
        cdf = 3 * p**2 - 2 * p**3
        one_mean += sample * float(p - before)
        median_mean += sample * float(cdf - previous)
        for target in (10, 50, 90):
            if p * 100 >= target:
                one.setdefault("p" + str(target), sample)
            if cdf * 100 >= target:
                middle.setdefault("p" + str(target), sample)
        before = p
    return dict(one=dict(mean=round(one_mean, 5), **one),
                median_of_three=dict(mean=round(median_mean, 5), **middle))


def distribution(rows, mode):
    if mode not in WEIGHTS:
        raise ValueError("장애 시각에 적용할 확률이 정의되지 않았습니다.")
    counts = Counter(r["stage"] for r in rows)
    if counts != {k: s // INTERVAL for k, (_, s) in score.LOAD.items()}:
        raise ValueError("단계별 장애 시나리오가 누락되었습니다.")
    mass = {key: Counter() for key in SCOPES}
    valid = change = zero = Fraction(0)
    for row in rows:
        weight = (Fraction(1, len(rows)) if mode == "time_uniform" else
                  Fraction(1, len(counts) * counts[row["stage"]]))
        if row["stage"] not in score.LOAD:
            raise ValueError("알 수 없는 장애 단계입니다.")
        if row["through_scoring_s"] >= 300:
            zero += weight
        if credit(row["stage_s"]) != credit(row["through_scoring_s"]):
            change += weight
        totals = [row[scope + "_total"] for scope in SCOPES]
        if all(x is None for x in totals):
            continue
        if any(x is None for x in totals):
            raise ValueError("한 범위에만 유효 점수가 있습니다.")
        for key, total in zip(SCOPES, totals, strict=True):
            mass[key][total] += weight
        valid += weight
    return dict(gradable=float(valid), all_three_gradable=float(valid**3),
                recovery_points_changed=float(change), zero_recovery_through_scoring=float(zero),
                conditional={k: _quantiles(table) for k, table in mass.items()})


def review(windows, baseline):
    if (baseline.get("mode") != "single_worker_projection_only" or baseline.get("official_score") is not None
            or baseline.get("workers") != 8 or baseline.get("scored_requests") != score.REQUESTS):
        raise ValueError("오프라인 8대 환산 결과가 필요합니다.")
    fleet = ep._fleet(windows)
    correct = {id(w): w.checked_count() for group in fleet for part in group.values() for w in part}
    expected = {(profile, stage, t) for profile in ep.PROFILES for stage, (_, s) in score.LOAD.items()
                for t in range(0, s, INTERVAL)}
    output = {key: [] for key in ep.PROFILES}
    for grade in baseline["scenarios"]:
        key = grade["profile"], grade["fault_stage"], grade["fault_at_s"]
        if key not in expected:
            raise ValueError("장애 조건이 중복됐거나 범위를 벗어났습니다.")
        expected.remove(key)
        profile, stage, at = key
        cases, _ = ep._case(fleet, stage, at, profile)
        local, end, bad = last_bad(cases, stage, at, correct)
        if (local != grade["last_bad_window_end_s"] or credit(local) != Decimal(str(grade["points"]["recovery"]))
                or sum(correct[id(w)] for items in cases.values() for w in items) != grade["correct"]
                or sum(w.wrong for items in cases.values() for w in items) != grade["wrong"]):
            raise ValueError("기존 계산과 원본 창의 판정이 다릅니다.")
        total = grade["stage_end_total"]
        alt = None
        if total is not None:
            if sum(Decimal(str(v)) for v in grade["points"].values()) != Decimal(str(total)):
                raise ValueError("기존 항목 점수 합계가 다릅니다.")
            alt = float(Decimal(str(total)) - credit(local) + credit(end))
        output[profile].append(dict(stage=stage, at_s=at, stage_s=local, through_scoring_s=end,
                                    under_99_windows=bad, stage_total=total, through_scoring_total=alt))
    if expected:
        raise ValueError("일부 장애 시각이 누락됐습니다.")
    return dict(mode="recovery_horizon_sensitivity", official_score=None, workers=8, interval_s=INTERVAL,
                assumptions=baseline["assumptions"], profiles={key: dict(assumptions=ep.PROFILES[key],
                    summaries={mode: distribution(rows, mode) for mode in WEIGHTS}, scenarios=rows)
                    for key, rows in output.items()},
                notes=[
                    "장애 발생 단계까지만 볼 때와 이후 채점 단계까지 볼 때의 마지막 99% 미만 창을 비교했다.",
                    "장애 전·워밍업·한가 구간은 제외했다. 복구 이외의 항목은 동일한 값으로 고정했다.",
                    "장애가 다섯 단계 중 하나에 균등하게 발생하거나 채점 10초 창에 균등하게 발생한다고 각각 가정했다.",
                    "시각을 매번 독립 추출하고 세 번 모두 채점 가능할 때만 중앙값을 계산했다.",
                    "동일한 단일 기기 관측을 반복 사용한다. 실제 장애 시점의 분포·비공개 사진·장치별 편차는 알 수 없다.",
                ])


def collect(package, folder):
    checked = ep.judge.collect(package, folder)
    windows = ep._extract(folder, checked)
    result = review(windows, ep.project(windows))
    result["source"] = {k: checked["state"][k] for k in ("source", "candidate")}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(collect(args.package, args.folder), allow_nan=False, ensure_ascii=False))
