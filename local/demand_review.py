"""현재 ALB 급감 경보의 결측·지연 민감도를 검토한다. 템플릿과 기록을 변경하지 않는다."""
import argparse
from dataclasses import dataclass
from itertools import combinations
import json

import drop_review as dr
import elastic
import scaling_review as sr
from policy_kit import template_check as kit


PERIOD = dr.PERIOD
MINIMUM = 2
CURRENT, EXTRA, CONFIRM = "current", "gap_confirm", "confirm_only"
POLICIES = (CURRENT, EXTRA, CONFIRM)


def validate_template():
    """다른 정책으로 갈아 끼우기 전에 현재 제출 파일의 실제 기준과 수식을 확인한다."""
    text = (dr.ROOT / "exam/template.yaml").read_text(encoding="utf-8")
    resources = kit.load_template(text)["Resources"]
    props = {k: r["Properties"] for k, r in resources.items() if "Properties" in r}
    alarm = props["DemandDropAlarm"]
    sr._check_drop(alarm)
    if (alarm["Metrics"] != elastic.demand_drop_metrics(MINIMUM)
            or int(props["HostGroup"]["DesiredCapacity"]) != elastic.START
            or props["ScaleIn"]["ScalingAdjustment"] != MINIMUM
            or props["ScaleInAlarm"]["EvaluationPeriods"] != elastic.RESERVE_LOW_PERIODS
            or props["ScaleOutAlarm"]["Threshold"] != elastic.SCALE_OUT
            or props["ScaleInAlarm"]["Threshold"] != elastic.SCALE_IN
            or any(props[k].get("DatapointsToAlarm", props[k]["EvaluationPeriods"]) != props[k]["EvaluationPeriods"]
                   for k in ("DemandDropAlarm", "ScaleInAlarm"))
            or any(k not in ("DemandDropAlarm", "ScaleInAlarm", "QuietAlarm")
                   and {"Ref": "ScaleIn"} in p.get("AlarmActions", []) for k, p in props.items())):
        raise ValueError("실제 경보·스케일 인 조건이 실험 가정과 다릅니다.")
    # 호스트 신호로 먼저 늘리고 줄이는 경보는 이 검토의 대상(ALB 지표의 결측·지연)이 아니다. 형식만 확인한다.
    sr._check_out(props["ScaleOutAlarm"])
    sr._check_surge(props["SurgeAlarm"], elastic.SCALE_OUT)
    sr._check_quiet(props["QuietAlarm"])
    # 기존 검증기의 ASG·지표·시간·정적 규칙 검사도 통과해야 한다.
    _, report = sr.verify_template(sr.GUARD_RULE)
    return dict(high=elastic.DROP_MINIMUM, low_exclusive=elastic.SCALE_IN, healthy_minimum=MINIMUM,
                long_periods=elastic.RESERVE_LOW_PERIODS, expand=elastic.SCALE_OUT,
                gpu_max=report["gpu_max"], security=report["security"], operations=report["operations"])


@dataclass(frozen=True)
class Reading:
    """분 마감 후 지표별 게시 시차를 초로 지정한다. None은 끝내 게시되지 않은 값이다."""
    requests: int | None
    errors: int | None = None
    healthy: int | None = 8
    request_delay: int = 0
    error_delay: int = 0
    health_delay: int = 0

    def __post_init__(self):
        for v in (self.requests, self.errors, self.healthy):
            if v is not None and (type(v) is not int or v < 0):
                raise ValueError("요청·오류·정상 대수는 음수가 아닌 정수 또는 미게시 값이어야 합니다.")
        if any(type(v) is not int or v < 0 for v in (self.request_delay, self.error_delay, self.health_delay)):
            raise ValueError("게시 지연은 음수가 아닌 초 단위 정수여야 합니다.")

    def visible(self, age):
        return (self.requests if self.request_delay <= age else None,
                self.errors if self.error_delay <= age else None,
                self.healthy if self.health_delay <= age else None)


MISSING = (None, None, None)


def signals(recent):
    """현재 분부터 과거 순으로 받은 시계열에서 단기 경보 세 가지를 비교한다."""
    # requests가 없는 시각을 0으로 대체하면 DIFF_TIME의 연속성 확인이 사라진다.
    now = recent[0]
    history = []
    for count, _, _ in recent[1:3]:
        if count is None:
            break
        history.append(count)
    current = elastic.demand_dropped(history, *now, MINIMUM)

    def low(row):
        n, errors, healthy = row
        return (n is not None and n > 0 and n + (errors or 0) < elastic.SCALE_IN
                and healthy is not None and healthy >= MINIMUM)

    # 비교 후보는 정상 대상과 오류 조건을 통과한 실제 저부하 두 분을 연속으로 요구한다.
    # 그 직전 네 분 안에 고부하가 있고, 사이에 최대 두 건의 요청 수 결측만 허용한다.
    confirmed = gap = False
    if len(recent) >= 3 and low(now) and low(recent[1]):
        missing = 0
        for count, _, _ in recent[2:6]:
            if count is None:
                missing += 1
            elif count >= elastic.DROP_MINIMUM:
                confirmed = missing <= 2
                gap = confirmed and missing > 0
                break
    return current, current or gap, confirmed


def first_actions(rows, changes=None, *, lag=60, slots=6):
    """처음 8대에서 2대로 줄이는 명령만 찾는다. 발령 후 재증설은 계산하지 않는다."""
    if type(lag) is not int or lag < 0 or type(slots) is not int or not 2 <= slots <= 6:
        raise ValueError("경보 지연은 음수가 아닌 정수, 단기 조회 범위는 2~6분이어야 합니다.")
    if any(b[0] != a[0] + PERIOD for a, b in zip(rows, rows[1:])):
        raise ValueError("결측도 자리를 유지한 60초 간격 시계열이 필요합니다.")
    changes = changes or {}
    if changes.keys() - {t for t, _ in rows}:
        raise ValueError("수정할 표본이 시간표에 없습니다.")
    fired = dict.fromkeys(POLICIES)
    for i, (stop, count) in enumerate(rows):
        when = stop + lag
        if when >= sr.END:
            break
        if stop in changes:
            count = changes[stop].visible(lag)[0]
        if count is None or count >= elastic.SCALE_IN:
            continue

        def read(j):
            t, n = rows[j]
            return changes[t].visible(when - t) if t in changes else (n, None, 8)

        recent = [read(j) for j in range(i, max(-1, i - slots), -1)]
        short = signals(recent)
        # 별도 장기 경보는 정상 대수와 5xx를 검사하지 않는다. 연속 20개 실측값을 가정한다.
        span = elastic.RESERVE_LOW_PERIODS
        long_low = i >= span - 1 and all(
            (n := read(j)[0]) is not None and n < elastic.SCALE_IN for j in range(i, i - span, -1))
        for name, triggered in zip(POLICIES, short, strict=True):
            if fired[name] is None and (long_low or triggered):
                fired[name] = when
        if all(t is not None for t in fired.values()):
            break
    return fired


def idle(offsets=(), *, lag=60, drain=30, slots=6, **change):
    """한가 구간의 첫 200건 미만 집계가 0분이다. 전체 60개 시작 위상과 15개 계량 시차를 사용한다."""
    if type(drain) is not int or drain < 0:
        raise ValueError("종료 지연은 음수가 아닌 초 단위 정수여야 합니다.")
    outcomes = {name: [] for name in POLICIES}
    for phase in range(PERIOD):
        rows = sr.minutes(phase, 0)
        base = dr.first_low(rows)
        requests = dict(rows)
        changes = {}
        for offset in offsets:
            t = base + PERIOD * offset
            fields = {"requests": requests[t], **change} if change else {"requests": None}
            changes[t] = Reading(**fields)
        for name, when in first_actions(rows, changes, lag=lag, slots=slots).items():
            if when is not None and when <= sr.IDLE:
                raise ValueError("한가 구간 진입 전의 축소 명령은 유휴 비용으로 평가할 수 없습니다.")
            outcomes[name].append(when)
    return {name: dr.summarize(times, drain) for name, times in outcomes.items()}


def fault_cases():
    """실제 고부하 상태에서 지표만 저부하처럼 보일 때의 축소 오판 시각을 반환한다."""
    high = 360_000
    rows = [(t, high) for t in range(-120, 301, PERIOD)]
    low = Reading(100)
    cases = {
        "single_underreport": {60: low},
        "double_underreport": {60: low, 120: low},
        "missing_then_two_underreports": {60: Reading(None), 120: low, 180: low},
        "unrouted_errors": {60: Reading(100, high - 100)},
        "delayed_errors": {60: Reading(100, high - 100, error_delay=90)},
        "one_healthy": {60: Reading(100, healthy=1)},
        "missing_health": {60: Reading(100, healthy=None)},
        "seven_healthy_underreport": {60: Reading(100, healthy=7)},
        "zero": {60: Reading(0)},
    }
    return {name: first_actions(rows, changes) for name, changes in cases.items()}


def early():
    """실제 시간표와 12초 계량 장애에 인접한 한두 분의 RequestCount 누락을 결합한다."""
    totals = {k: dict(trials=0, **dict.fromkeys(POLICIES, 0)) for k in ("planned", "loss_12s")}

    def record(case, rows, changes):
        alarms = first_actions(rows, changes, lag=0)
        totals[case]["trials"] += 1
        for key, t in alarms.items():
            if t is not None and t <= sr.IDLE:
                totals[case][key] += 1

    for phase in range(PERIOD):
        for probes in (0, 180, 600):
            rows = sr.minutes(phase, probes)
            record("planned", rows, {})
        rows = sr.minutes(phase, 0)
        for start in range(sr.SCORED, sr.IDLE, 10):
            lost = dr.blackout(rows, start)
            stop = next(t for t, _ in rows if t > start)
            for gap in ((), (0,), (-1, 0), (0, 1)):
                changes = {stop + PERIOD * n: Reading(None) for n in gap}
                record("loss_12s", lost, changes)
    return totals


def report():
    check = validate_template()
    gaps = [g for n in range(3) for g in combinations((-2, -1, 0, 1, 2), n)]
    scenarios = {"normal" if not g else ",".join(map(str, g)): idle(g) for g in gaps}
    visibility = {
        "late_requests_90s": idle((0,), request_delay=90),
        "late_requests_130s": idle((0,), request_delay=130),
        "missing_health": idle((0,), healthy=None),
        "two_missing_health": idle((0, 1), healthy=None),
        "one_healthy": idle((0,), healthy=1),
        "two_high_errors": idle((0, 1), errors=100),
        "two_late_errors": idle((0, 1), errors=100, error_delay=90),
    }
    timing = {f"{lag}_{drain}": idle(lag=lag, drain=drain)
              for lag, drain in ((0, 15), (60, 30), (120, 60))}
    return dict(mode="offline", checked=check, missing_requests=scenarios, visibility=visibility,
                timing_lag_drain_s=timing, lookback={str(slots): idle((-1,), slots=slots) for slots in (3, 4, 6)},
                false_alarms=early(), underreport_at_high_load=fault_cases(),
                notes=[
                    "current는 현재 급감 경보와 20분 저부하 경보다. gap_confirm은 결측 뒤 연속 두 저부하 확인을 추가한다.",
                    "confirm_only는 모든 급감에 두 번의 확인을 요구한다. 후보 둘 다 실제 배포용 수식이 아닌 비교 모형이다.",
                    "첫 저부하 집계를 0, 그 전을 -1로 센다. 빈 지표는 미게시, 0은 실측 0이다. ALB 오류 미게시만 0으로 더한다.",
                    "기본 판정은 마감 후 60초다. 늦은 과거 값은 이후 판정에만 반영한다. 과거 명령을 소급 발령하지 않는다.",
                    "기본 유휴 비용은 명령 30초 뒤 6대 과금 종료를 가정한다. 60개 위상·15개 시차 평균은 발생 확률이 아니다.",
                    "장애는 12초간 모든 요청이 계량에서 빠진다고 가정한다. 오판을 보수적으로 보려고 최소 정상 대수는 8로 둔다.",
                    "장애 반례의 시각은 고부하 정상 집계 종료를 0초로 한 명령 시각이다. null은 발령하지 않았다는 뜻이다.",
                    "실제 CloudWatch의 조회 범위·누락 재평가·ASG 쿨다운·이미 실행한 명령의 취소와 재증설은 검증하지 않았다.",
                    "결측 뒤 두 분 연속 과소 집계로 보조 경보가 오발할 수 있다. 실제 지표 근거 없이 보조 경보를 추가하지 않는다.",
                ])


def brief(result):
    """표본별 전체 JSON이 필요 없을 때 터미널에서 볼 핵심 수치다."""
    print("60개 부하 시작 위상과 15개 계량 시차를 조합한 로컬 모의")
    print("조건 / 현재 정책의 미축소 횟수·평균 달러/분 / 지속가능성 평균점수(현행·결측 보완·항상 두 번 확인)")
    for key, labels in (
            ("missing_requests", (("normal", "정상"), ("-1", "첫 저부하 직전 누락"), ("0", "첫 저부하 누락"),
                                  ("-1,0", "직전·첫 저부하 누락"), ("0,1", "첫 두 저부하 누락"))),
            ("visibility", (("late_requests_90s", "요청 지표 90초 지연"), ("late_requests_130s", "요청 지표 130초 지연"),
                            ("two_missing_health", "정상 대수 2분 누락"), ("two_high_errors", "ALB 오류 2분 게시"),
                            ("two_late_errors", "ALB 오류 2분 지연 게시")))):
        for case, label in labels:
            measures = result[key][case]
            current = measures[CURRENT]
            points = " · ".join(f"{measures[name]['mean_sustainability']:.4f}" for name in POLICIES)
            print(f"{label} / {current['no_shrink']}/60 · ${current['mean_usd_per_min']:.6f} / {points}")
    trials = result["false_alarms"]["loss_12s"]
    print(f"12초 계량 장애 {trials['trials']:,}건 중 현행 정책 조기 축소 {trials[CURRENT]:,}건")
    cases = result["underreport_at_high_load"]
    for key, label in (("delayed_errors", "오류 지표 지연"), ("missing_then_two_underreports", "누락 뒤 두 분 과소 집계")):
        outcomes = " · ".join("미발령" if cases[key][p] is None else f"{cases[key][p]}초" for p in POLICIES)
        print(f"고부하 중 {label} 오판 시각 / {outcomes}")
    print(result["notes"][-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brief", action="store_true", help="전체 JSON 대신 요약만 출력")
    if parser.parse_args().brief:
        brief(report())
    else:
        print(json.dumps(report(), ensure_ascii=False, allow_nan=False, indent=2))
