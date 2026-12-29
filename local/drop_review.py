"""ALB 1분 지표 하나가 비었을 때 급감 보조 경보의 오발과 마지막 180초 비용을 비교한다."""
import json
import math
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import yaml

import elastic
import scaling_review as sr
from policy_kit import template_check as kit

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "local/results/drop-review"
PERIOD = 60
HIGH = 10_000
LOW = 200
ORIGINAL, IMMEDIATE, CONFIRM = "guard8", "gap120", "gap120_confirm"
POLICIES = (ORIGINAL, IMMEDIATE, CONFIRM)


def formula(name):
    """보조 경보는 현재 실측 수요가 0인 경우에도 축소하지 않는다."""
    current = f"(requests > 0) AND (requests < {LOW})"
    if name == IMMEDIATE:
        return f"IF((elapsed == 120) AND (previous >= {HIGH}) AND {current}, 1, 0)"
    if name == CONFIRM:
        return ("IF((elapsed == 60) AND ((elapsed - DIFF(elapsed)) == 120) AND "
                f"((previous - DIFF(previous)) >= {HIGH}) AND (previous > 0) AND "
                f"(previous < {LOW}) AND {current}, 1, 0)")
    raise ValueError("보조 경보 이름을 확인하세요.")


def template(name):
    """기존 단기·장기 경보를 유지하고 같은 ScaleIn 정책을 호출하는 경보 하나만 추가한다."""
    doc = kit.load_template((ROOT / "exam/template.yaml").read_text(encoding="utf-8"))
    resources = doc["Resources"]
    # 이 후보가 나중에 적용되더라도 원본에서 보조 경보 하나만 분리해 비교할 수 있게 한다.
    installed = resources.pop("DemandGapAlarm", None)
    if (installed is not None and (installed["Type"] != "AWS::CloudWatch::Alarm"
                                  or installed["Properties"]["AlarmActions"] != [{"Ref": "ScaleIn"}])):
        raise ValueError("동일한 이름의 다른 자원이 있습니다.")
    if (int(resources["HostGroup"]["Properties"]["DesiredCapacity"]) != elastic.START
            or resources["ScaleOutAlarm"]["Properties"]["Threshold"] != elastic.SCALE_OUT
            or resources["ScaleInAlarm"]["Properties"]["Threshold"] != LOW
            or resources["ScaleInAlarm"]["Properties"]["EvaluationPeriods"] != 20
            or resources["ScaleIn"]["Properties"]["ScalingAdjustment"] != 2):
        raise ValueError("기준 템플릿의 대수와 경보 조건이 달라졌습니다.")
    alarm = deepcopy(resources["DemandDropAlarm"])
    props = alarm["Properties"]
    sr._check_drop(props)
    props["AlarmName"] = {"Fn::Sub": "exam-r${RunId}-demand-gap"}
    request, = [m for m in props["Metrics"] if m["Id"] == "requests"]
    props["Metrics"] = [
        request,
        dict(Id="elapsed", ReturnData=False, Expression="DIFF_TIME(requests)"),
        dict(Id="previous", ReturnData=False, Expression="requests - DIFF(requests)"),
        dict(Id="gap", ReturnData=True, Expression=formula(name)),
    ]
    resources["DemandGapAlarm"] = alarm
    text = yaml.safe_dump(doc, allow_unicode=True, sort_keys=False)
    check = kit.check(text, sr.declared_images())
    if (not check.ok or check.gpu_max != 8 or check.security_points != 10 or check.ops_points != 5
            or not sr.review(kit.load_template(text))["healthy_floor_alarm"]):
        raise ValueError(f"공식 정적 검사 또는 토폴로지 확인 실패 {check.violations}")
    return text, dict(security=check.security_points, operations=check.ops_points,
                      gpu_max=check.gpu_max, max_hourly_usd=check.max_hourly_usd, expression=formula(name))


def signals(history, high=HIGH):
    """끝 시각과 합계를 가진 실제 표본만 받는다. 현재와 직전 두 표본까지로 판단한다."""
    if len(history) < 2:
        return False, False, False
    (last, prev), (now, current) = history[-2:]
    if current >= LOW:
        return False, False, False
    elapsed = now - last
    # 기존 경보의 직전·전전 비교는 60초 간격이 연속될 때만 유효하다.
    adjacent = len(history) >= 3 and last - history[-3][0] == PERIOD
    original = (elapsed == PERIOD and current > 0
                and (prev >= sr.DROP_MINIMUM or (adjacent and history[-3][1] >= sr.DROP_MINIMUM)))
    # t-120과 t 두 값만 사용한다. t-60은 실측 0이 아니라 아예 게시되지 않은 상태다.
    immediate = elapsed == 120 and prev >= high and current > 0
    # t-180 고부하, t-120 누락, t-60 저부하, t 저부하. 나머지 간격은 모두 배제한다.
    confirm = (len(history) >= 3 and elapsed == 60 and last - history[-3][0] == 120
               and history[-3][1] >= high and 0 < prev < LOW and current > 0)
    return original, immediate, confirm


def alarms(rows, missing=(), *, lag=60, publish_after=None, slots=4, high=HIGH):
    """분 마감 뒤 lag초에 판정한다. 늦게 도착한 지표는 이후 판정부터 과거 값으로 다시 쓴다."""
    if (slots < 1 or lag < 0 or high <= LOW or (publish_after is not None and publish_after < 0)):
        raise ValueError("조회 범위, 경보 지연, 게시 지연과 수요 기준을 확인하세요.")
    # 각 값은 최초 실행 명령 시각이다. 누락된 현재 분을 직전 값으로 채워 넣지 않는다.
    first = [None, None, None]
    low = 0
    for i, (stop, count) in enumerate(rows):
        now = stop + lag
        if stop in missing and (publish_after is None or lag < publish_after):
            low = 0
            continue
        if i and stop - rows[i - 1][0] != PERIOD:
            low = 0
        low = low + 1 if count < LOW else 0
        if count >= LOW:
            continue
        history = [r for r in rows[max(0, i + 1 - slots):i + 1]
                   if r[0] > stop - slots * PERIOD
                   and (r[0] not in missing or (publish_after is not None and r[0] + publish_after <= now))]
        original, immediate, confirm = signals(history, high)
        common = original or low >= 20
        for j, match in enumerate((common, common or immediate, common or confirm)):
            if match and first[j] is None:
                first[j] = now
    return dict(zip(POLICIES, first, strict=True))


def first_low(rows):
    return next(t for t, n in rows if t > sr.IDLE and 0 < n < LOW)


@lru_cache(maxsize=1024)
def idle_cost(release):
    """마지막 180초에 해당하는 계량 시차 15종을 그대로 적산한다."""
    release = min(release, sr.END)
    charges = ((0, sr.END),) * 2 + ((0, release),) * 6
    plan = sr.Schedule((), (), charges)
    return tuple(plan.prices(i)[1] for i in range(sr.METER))


def summarize(times, drain):
    releases = [t + drain if t is not None else sr.END for t in times]
    active = [t - sr.IDLE for t in releases if t < sr.END]
    costs = [v for t in releases for v in idle_cost(t)]
    points = [round(-1.25 * math.log10(v), 2) for v in costs]
    return dict(no_shrink=sum(t >= sr.END for t in releases),
                release_after_idle_s=[min(active), max(active)] if active else None,
                last_180s_usd_per_min=[round(min(costs), 7), round(max(costs), 7)],
                mean_usd_per_min=round(sum(costs) / len(costs), 7),
                sustainability_range=[min(points), max(points)],
                mean_sustainability=round(sum(points) / len(points), 4))


def sweep(missing_offsets=(), *, lag=60, drain=30, publish_after=None, slots=4, high=HIGH):
    """상대 분 0은 한가 구간에서 첫 200건 미만인 분이다."""
    times = {name: [] for name in POLICIES}
    for phase in range(PERIOD):
        rows = sr.minutes(phase, 0)
        missing = tuple(first_low(rows) + offset * PERIOD for offset in missing_offsets)
        result = alarms(rows, missing, lag=lag, publish_after=publish_after, slots=slots, high=high)
        for name, fire in result.items():
            times[name].append(fire)
    return dict(missing_offsets=missing_offsets, lag=lag, drain=drain, publish_after=publish_after,
                slots=slots, high=high, policies={name: summarize(v, drain) for name, v in times.items()})


def blackout(rows, start, duration=12):
    """첫 경로 제외 전 12초분 지표가 통째로 줄어드는 가혹한 가정이다."""
    altered = []
    for stop, count in rows:
        a, b = max(start, stop - PERIOD), min(stop, start + duration)
        if b > a:
            for stage, rpm, seconds in sr.STAGES:
                left, right = max(a, sr.BEGIN[stage]), min(b, sr.BEGIN[stage] + seconds)
                if right > left:
                    count -= sr.count_at(right - sr.BEGIN[stage], rpm) - sr.count_at(left - sr.BEGIN[stage], rpm)
        altered.append((stop, count))
    return tuple(altered)


def false_alarms():
    """지표 한 건이 아예 없는 경우와 정상 계량보다 적은 값이 실제 게시되는 경우를 구별한다."""
    totals = {kind: dict(trials=0, **dict.fromkeys(POLICIES, 0)) for kind in ("planned", "loss_12s")}

    def check(kind, rows, missing):
        totals[kind]["trials"] += 1
        for name, stop in alarms(rows, missing, lag=0).items():
            if stop is not None and stop <= sr.IDLE:
                totals[kind][name] += 1

    for phase in range(PERIOD):
        for probes in (0, 120, 180, 300, 600):
            rows = sr.minutes(phase, probes)
            check("planned", rows, ())
            for stop, _ in rows:
                check("planned", rows, (stop,))
        rows = sr.minutes(phase, 0)
        for start in range(sr.SCORED, sr.IDLE, 10):
            lost = blackout(rows, start)
            stop = next(t for t, _ in rows if t > start)
            for gap in ((), (stop - PERIOD,), (stop,), (stop + PERIOD,)):
                check("loss_12s", lost, gap)
    return totals


def glitch_examples():
    """이전 표본 하나가 누락된 직후 100건으로 잘못 계량되면 어떤 신호가 뜨는지 검사한다."""
    result = {}
    for stage, (rpm, _) in sr.LOAD.items():
        sample = [(0, rpm), (120, 100), (180, 100)]
        result[stage] = {
            "previous_rpm": rpm,
            "one_underreported_minute": alarms(sample[:2], lag=0),
            "two_underreported_minutes": alarms(sample, lag=0),
            "reported_zero_without_gap": alarms([(0, rpm), (60, 0)], lag=0),
        }
    return result


def experiment():
    checked = {}
    for name in (IMMEDIATE, CONFIRM):
        text, checked[name] = template(name)
        (DEST / f"{name}.yaml").write_text(text, encoding="utf-8")
    return dict(mode="local_simulation_only", static=checked,
                main=[sweep(gaps) for gaps in ((), (-2,), (-1,), (0,), (1,), (-1, 0))],
                timing=[sweep((gap,), lag=lag, drain=drain)
                        for gap in (-1, 0) for lag in (0, 60, 120) for drain in (15, 30, 60)],
                lookback=[sweep((gap,), slots=slots) for gap in (-1, 0) for slots in (2, 3, 4, 5)],
                threshold=[sweep((gap,), high=high) for gap in (-1, 0) for high in (5000, HIGH, 100_000)],
                late=[sweep((gap,), publish_after=delay) for gap in (-1, 0) for delay in (60, 90, 130, 190, 250)],
                early=false_alarms(), glitch=glitch_examples(), notes=[
                    "명세 9장의 부하 수치로 ALB 분당 요청 합계를 계산했다. AWS 실측이나 배포 검증이 아니다.",
                    "guard8의 기존 급감 및 20분 저부하 경보는 유지한다. 두 보조 경보 후보는 각각 독립적으로 평가한다.",
                    "t는 60초 집계를 마친 시각이다. 기존 경보는 t-60, t-120의 연속 표본과 비교한다.",
                    "gap120은 t-120에 1만 건 이상, t-60 누락, t에 1~199건이다. 3개 시각이 필요하다.",
                    "gap120_confirm은 t-180에 1만 건 이상, t-120 누락, t-60과 t가 각각 1~199건이다. 4개 시각이 필요하다.",
                    "missing_offsets=0은 첫 한가 구간 저부하 분, -1은 직전 분이다. 누락을 0으로 채우지 않는다.",
                    "slots는 현재 포함 조회한 60초 시각 수다. 경보가 실제로 얼마만큼 과거를 조회하는지는 확인하지 않았다.",
                    "lag는 마감~명령, drain은 명령~과금 종료 시간이다. publish_after는 선택한 표본이 실제 도착하기까지 지연이다.",
                    "현재 표본 미도착 시 판정을 보류한다. 뒤늦은 표본은 이후 판정부터 참조하며 과거 경보의 소급 실행은 가정하지 않는다.",
                    "계량 시각 0의 첫 저부하 분이 130초 늦으면 두 번째 저부하 분 이후 과거 표본이 채워져 연속확인 신호를 놓칠 수 있다.",
                    "분 시작위상 60종과 15초 계량 시차 15종을 같은 가중치로 비교한다. 평균은 실측 확률에 기반한 기대비용이 아니다.",
                    "loss_12s는 1~5단계 10초 경계마다 12초분 계량 누락과 인접 지표 한 개 누락 여부를 조합했다.",
                    "glitch는 급감이 아닌 과소 계량을 저부하로 오인하는 반례다. 시각은 고부하 분 마감 기준 초다.",
                    "누락 없이 0건이 실제 게시되면 기존 급감 경보가 작동할 수 있다. 보조 경보는 0건을 저부하 실측으로 인정하지 않는다.",
                ])


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    report = experiment()
    path = DEST / "report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
