"""분 경계, 경보 지연, 첫 준비 시차, 15초 과금을 분리해 GPU 확장 정책을 비교한다."""
import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from statistics import mean

import yaml

from adaptive_frontier import AdaptivePool, STRATEGIES, Timing, measurements
from fleet_review import review
from policy_kit import template_check as kit
from score_frontier import ALB_HOURLY, GPU_HOURLY, LOAD, REQUESTS, SECOND, STAGES, WINDOW, Policy, Pool, Window, grade

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "local/results/scaling-review"
BEGIN = {name: sum(s for _, _, s in STAGES[:i]) for i, (name, _, _) in enumerate(STAGES)}
END = sum(s for _, _, s in STAGES)
IDLE = BEGIN["idle"]
SCORED = BEGIN["1"]
METER = 15
# 현재 배포 기본값이 바뀌어도 과거 실험을 재현할 수 있게 비교 기준은 고정한다.
SCALE_IN = 200
# 확대 경보가 쉬는 신호 수(1분에 60개, _check_out)는 다섯 대분이다.
GROWN = 5
DROP_MINIMUM = 5_000
PROFILES = ("fixed4", "dual8", "reference")
ALB_METRIC = dict(Namespace="AWS/ApplicationELB", MetricName="RequestCount",
                  Dimensions=[dict(Name="LoadBalancer", Value={"Fn::GetAtt": ["Alb", "LoadBalancerFullName"]})])


@dataclass(frozen=True)
class Rule:
    initial: int = 8
    expand: int = 500
    low_periods: int = 10
    drop: bool = True

    def __post_init__(self):
        if (any(type(x) is not int for x in (self.initial, self.expand, self.low_periods))
                or not 2 <= self.initial <= 8 or not SCALE_IN < self.expand <= 10_000
                or not 1 <= self.low_periods <= 60 or type(self.drop) is not bool):
            raise ValueError("초기 대수, 확장 임계값, 저부하 기간을 확인하세요.")


OLD_RULE = Rule(initial=8, expand=500, low_periods=10)
GUARD_RULE = Rule(initial=8, expand=250, low_periods=20)
RULES = {"old8": OLD_RULE, "guard8": GUARD_RULE,
         "demand2": Rule(2, 500, 2, False),
         **{f"early{n}": Rule(n, 250, 20) for n in range(2, 8)}}


@dataclass(frozen=True)
class Clock:
    phase: int = 0
    delay: int = 60
    boot: int = 300
    drain: int = 30
    skew: int = 0
    probes: int = 0
    meter: int = 0

    def __post_init__(self):
        if (any(type(v) is not int or v < 0 for v in vars(self).values())
                or self.phase >= 60 or self.meter >= METER or self.probes > 600):
            raise ValueError("부하 시작의 분 경계, 초 단위 지연, 준비 확인과 과금 시차를 확인하세요.")


def _check_drop(alarm):
    """같은 ALB의 수요·오류와 같은 대상 그룹의 최소 정상 대수로 축소하는지 검사한다."""
    previous = "IF(DIFF_TIME(requests) == 60, requests - DIFF(requests), 0)"
    expression = (f"IF((requests > 0) AND ((requests + elb5xx) < {SCALE_IN}) AND (healthy >= 2) AND "
                  f"(DIFF_TIME(requests) == 60) AND "
                  f"((previous >= {DROP_MINIMUM}) OR ((previous - DIFF(previous)) >= {DROP_MINIMUM})), 1, 0)")
    errors = dict(ALB_METRIC, MetricName="HTTPCode_ELB_5XX_Count")
    target = dict(Name="TargetGroup", Value={"Fn::GetAtt": ["Targets", "TargetGroupFullName"]})
    healthy = dict(ALB_METRIC, MetricName="HealthyHostCount", Dimensions=[*ALB_METRIC["Dimensions"], target])
    metrics = {m["Id"]: m for m in alarm["Metrics"]}
    if (alarm["AlarmActions"] != [{"Ref": "ScaleIn"}] or not alarm.get("ActionsEnabled", True)
            or alarm["ComparisonOperator"] != "GreaterThanOrEqualToThreshold" or alarm["Threshold"] != 1
            or alarm["EvaluationPeriods"] != 1 or alarm["TreatMissingData"] != "notBreaching"
            or len(metrics) != len(alarm["Metrics"])
            or set(metrics) != {"requests", "elb5xx", "healthy", "previous", "drop"}
            or metrics["requests"].get("MetricStat") != dict(Metric=ALB_METRIC, Stat="Sum", Period=60)
            or metrics["elb5xx"].get("MetricStat") != dict(Metric=errors, Stat="Sum", Period=60)
            or metrics["healthy"].get("MetricStat") != dict(Metric=healthy, Stat="Minimum", Period=60)
            or {k for k, m in metrics.items() if m.get("ReturnData", True)} != {"drop"}
            or metrics["previous"].get("Expression") != previous or metrics["drop"].get("Expression") != expression):
        raise ValueError("수요 급감 경보의 지표·수식·실행 대상과 실험 가정이 다릅니다.")


SIGNAL = dict(Namespace={"Fn::Sub": "exam-r${RunId}-inference"}, MetricName="Quiet",
              Dimensions=[dict(Name="Service", Value="inference")])


def _check_out(alarm):
    """확대 경보는 ALB의 분당 요청 수로 울리고, 호스트 신호가 다섯 대분 이상 온 분(이미 늘린 뒤)에는 쉰다.

    호스트는 5초마다 신호를 보내므로 1분에 호스트당 12개다. 60개는 다섯 대분이라 3~4대로 시작한 동안에는 쉬지 않는다.
    """
    rested = "IF(((requests * 0) + beats) >= 60, 1, 0)"
    expression = "IF(requests, requests - (requests * rested), 0)"
    metrics = {m["Id"]: m for m in alarm["Metrics"]}
    if (alarm["AlarmActions"] != [{"Ref": "ScaleOut"}] or not alarm.get("ActionsEnabled", True)
            or alarm["ComparisonOperator"] != "GreaterThanOrEqualToThreshold"
            # 가장 최근 값 하나로 판정한다. 여러 분을 보면 혼잡이 끝난 뒤에도 울려 있어 줄인 대수를 되돌린다.
            or (alarm["EvaluationPeriods"], alarm.get("DatapointsToAlarm", 1)) != (1, 1)
            or alarm["TreatMissingData"] != "notBreaching"
            or any(key in alarm for key in ("Namespace", "MetricName", "Statistic", "Period", "Dimensions"))
            or len(metrics) != len(alarm["Metrics"]) or set(metrics) != {"requests", "beats", "rested", "surge"}
            or metrics["requests"].get("MetricStat") != dict(Metric=ALB_METRIC, Stat="Sum", Period=60)
            or metrics["beats"].get("MetricStat") != dict(Metric=SIGNAL, Stat="SampleCount", Period=60)
            or {k for k, m in metrics.items() if m.get("ReturnData", True)} != {"surge"}
            or metrics["rested"].get("Expression") != rested or metrics["surge"].get("Expression") != expression):
        raise ValueError("확대 경보의 지표·수식·실행 대상과 실험 가정이 다릅니다.")


def _check_surge(alarm, threshold):
    """호스트가 센 도착 수의 합이 확대 기준과 같은 속도인 10초가 최근 세 구간에 하나라도 있으면 늘린다.

    Quiet은 30초를 한가하게 보낸 뒤에야 1이 된다. 세 구간보다 길게 보면 줄인 뒤에도 울려 있어 대수를 되돌린다.
    threshold는 확대 경보의 분당 기준이다.
    """
    expected = dict(SIGNAL, MetricName="Arrivals", AlarmName={"Fn::Sub": "exam-r${RunId}-surge"}, Statistic="Sum",
                    Period=10, EvaluationPeriods=3, DatapointsToAlarm=1,
                    ComparisonOperator="GreaterThanOrEqualToThreshold", Threshold=threshold / 6,
                    TreatMissingData="notBreaching", AlarmActions=[{"Ref": "ScaleOut"}])
    if alarm != expected:
        raise ValueError("호스트 신호로 늘리는 경보의 지표·기준·실행 대상과 실험 가정이 다릅니다.")


def _check_quiet(alarm):
    """호스트 여섯 대 이상이 Quiet이라고 알린 10초가 최근 여섯 구간에 하나라도 있으면 줄인다. 두 대의 합은 4다.

    확대 경보가 쉬는 기준은 다섯 대분의 신호다. 줄이는 기준이 그보다 낮으면, 신호가 서너 대에서만 올 때 줄이자마자
    확대 경보가 되돌린다.
    """
    expected = dict(SIGNAL, AlarmName={"Fn::Sub": "exam-r${RunId}-quiet"}, Statistic="Sum", Period=10,
                    EvaluationPeriods=6, DatapointsToAlarm=1, ComparisonOperator="GreaterThanOrEqualToThreshold",
                    Threshold=12, TreatMissingData="notBreaching", AlarmActions=[{"Ref": "ScaleIn"}])
    if alarm != expected:
        raise ValueError("Quiet 경보의 지표·기준·실행 대상과 실험 가정이 다릅니다.")


def declared_images():
    """제출 파일에 연결한 이미지 이름 목록이다. 맞춤 이미지를 연결하면 템플릿이 Image<이름> 파라미터를 선언한다."""
    return list(json.loads((ROOT / "exam/images.json").read_text(encoding="utf-8")))


def verify_template(rule):
    """현행 배포 파일의 사본만 검사한다. 신규 자원이나 실행 역할은 필요 없다."""
    doc = kit.load_template((ROOT / "exam/template.yaml").read_text(encoding="utf-8"))
    resources = doc["Resources"]
    host = resources["HostGroup"]["Properties"]
    out = resources["ScaleOutAlarm"]["Properties"]
    low = resources["ScaleInAlarm"]["Properties"]
    _check_out(out)
    _check_surge(resources["SurgeAlarm"]["Properties"], out["Threshold"])
    if (int(host["MaxSize"]) != 8 or int(host["MinSize"]) != 2
            or low["ComparisonOperator"] != "LessThanThreshold"
            or low["Threshold"] != SCALE_IN or low["Period"] != 60 or low["Statistic"] != "Sum"
            or not low.get("ActionsEnabled", True) or any(low[key] != value for key, value in ALB_METRIC.items())
            or low["TreatMissingData"] != "notBreaching"):
        raise ValueError("현재 ASG나 ALB 경보 설정과 실험 가정이 다릅니다.")
    group = dict(AutoScalingGroupName={"Ref": "HostGroup"}, AdjustmentType="ExactCapacity")
    # 확대는 장애 교체 중에도 미뤄지지 않는 단계 조정이고, 축소는 단순 조정이다.
    policies = dict(ScaleOut=dict(group, PolicyType="StepScaling",
                                  StepAdjustments=[dict(MetricIntervalUpperBound=0, ScalingAdjustment=8),
                                                   dict(MetricIntervalLowerBound=0, ScalingAdjustment=8)]),
                    ScaleIn=dict(group, PolicyType="SimpleScaling", ScalingAdjustment=2, Cooldown="60"))
    for name, expected in policies.items():
        if (resources[name]["Properties"] != expected
                or resources[name + "Alarm"]["Properties"]["AlarmActions"] != [{"Ref": name}]):
            raise ValueError("경보와 ASG의 확장 정책을 확인하세요.")
    host["DesiredCapacity"] = str(rule.initial)
    out["Threshold"] = rule.expand
    low["EvaluationPeriods"] = rule.low_periods
    # 호스트 신호로 먼저 늘리고 줄이는 경보 둘은 수요 급감 경보와 한 묶음이다.
    _check_quiet(resources["QuietAlarm"]["Properties"])
    if rule.drop:
        _check_drop(resources["DemandDropAlarm"]["Properties"])
    else:
        for name in ("DemandDropAlarm", "QuietAlarm", "SurgeAlarm"):
            resources.pop(name)
    if GROWN <= rule.initial < int(host["MaxSize"]):
        # 다섯~일곱 대로 시작하면 처음부터 다섯 대분의 신호가 와서 확대 경보가 쉬고, 8대로 늘리지 못한다.
        # 이런 후보는 schedule()이 재생하는 대로 요청 수만 보는 확대 경보로 만들고 호스트 신호의 경보 둘을 뺀다.
        for name in ("QuietAlarm", "SurgeAlarm"):
            resources.pop(name, None)
        resources["ScaleOutAlarm"]["Properties"] = dict(
            AlarmName=out["AlarmName"], **ALB_METRIC, Statistic="Sum", Period=60, EvaluationPeriods=1,
            ComparisonOperator="GreaterThanOrEqualToThreshold", Threshold=rule.expand,
            TreatMissingData="notBreaching", AlarmActions=[{"Ref": "ScaleOut"}])
    text = yaml.safe_dump(doc, allow_unicode=True, sort_keys=False)
    result = kit.check(text, declared_images())
    if not result.ok or result.gpu_max != 8 or result.security_points != 10 or result.ops_points != 5:
        raise ValueError(f"정적 검사 실패 {result.violations}")
    fleet = review(kit.load_template(text))
    return text, dict(policy=asdict(rule), security=result.security_points, operations=result.ops_points,
                      gpu_max=result.gpu_max, max_hourly_usd=result.max_hourly_usd,
                      precheck_62min_usd=round(result.max_hourly_usd * 62 / 60, 5), fleet=fleet)


def count_at(t, rpm):
    # 첫 요청은 구간 시작 시각에 도착한다. 끝 경계의 요청은 다음 구간에 속한다.
    return (t * rpm + 59) // 60


@lru_cache(maxsize=256)
def minutes(phase, probes):
    """부하 시작은 t=0이다. 직전 준비 확인이 ALB RequestCount에 잡히는 경우도 따로 본다."""
    rows = []
    first = (-probes + phase) // 60 * 60 - phase
    for start in range(first, END - 59, 60):
        stop = start + 60
        requests = sum(start <= s < stop for s in range(-probes, 0, 10))
        for name, rpm, duration in STAGES:
            lo, hi = max(0, start - BEGIN[name]), min(duration, stop - BEGIN[name])
            if hi > lo:
                requests += count_at(hi, rpm) - count_at(lo, rpm)
        rows.append((stop, requests))
    return tuple(rows)


@dataclass(frozen=True)
class Schedule:
    # (명령 시각, 목표 대수, 신호), (투입·제외 시각, 서비스 대수), (과금 시작, 과금 종료)
    actions: tuple
    ready: tuple
    charges: tuple

    def cost(self, start, stop, meter):
        """해당 구간에 속하는 15초 계량 표본마다 대수와 ALB를 과금한다."""
        if start % METER or stop % METER or stop <= start or not 0 <= meter < METER:
            raise ValueError("계량 구간과 표본 시차를 확인하세요.")
        samples = 0
        for launch, release in self.charges:
            lo = max(start // METER, (launch - meter + METER - 1) // METER)
            hi = min(stop // METER, (release - meter + METER - 1) // METER)
            samples += max(0, hi - lo)
        return (samples * METER * GPU_HOURLY + (stop - start) * ALB_HOURLY) / 3600

    def prices(self, meter=0):
        return self.cost(SCORED, IDLE, meter), self.cost(END - 180, END, meter) / 3

    def available(self, when):
        return next(n for t, n in reversed(self.ready) if t <= when)


def schedule(rule, clock, *, missing_ends=(), alb_reports=None):
    """분 종료 시각별로 (대상 선택 건수, ALB 자체 5xx, 최소 정상 대수)를 덮어쓸 수 있다."""
    history, actions, spans = [], [], []
    # 첫 호스트 한 대가 준비된 뒤 나머지 초기 인스턴스가 늦게 등록될 수도 있다.
    active = [(0, 0)] + [(0, clock.skew)] * (rule.initial - 1)
    low = 0
    cooldown = -10_000
    for stop, count in minutes(clock.phase, clock.probes):
        now = stop + clock.delay
        if now >= END:
            break
        # 기본 일정은 오류 없이 모두 대상에 도달하고 준비된 호스트가 정상인 상황이다.
        if alb_reports and stop in alb_reports:
            count, elb5xx, healthy = alb_reports[stop]
        else:
            elb5xx = None
            healthy = sum(ready <= stop - 60 for _, ready in active)
        # 미게시된 분은 연속성도 끊는다. 실제로 게시된 0건은 다음 분 비교에 사용할 수 있다.
        if stop in missing_ends or count is None:
            history.clear()
            low = 0
            continue
        low = low + 1 if count < SCALE_IN else 0
        drop = (rule.drop and 0 < count and count + (elb5xx or 0) < SCALE_IN
                and healthy is not None and healthy >= 2
                and any(n >= DROP_MINIMUM for n in history))
        history = (history + [count])[-2:]
        if now < cooldown:
            continue
        if count >= rule.expand and len(active) < 8:
            active.extend([(now, now + clock.boot)] * (8 - len(active)))
            actions.append((now, 8, "expand"))
            cooldown = now + clock.boot + 60
        elif (drop or low >= rule.low_periods) and len(active) > 2:
            # 제거 대상으로 정해진 호스트는 새 요청을 받지 않고 종료까지 비용만 발생한다.
            when = max(0, now)
            spans.extend((launch, ready, when, when + clock.drain) for launch, ready in active[2:])
            active = active[:2]
            actions.append((now, 2, "drop" if drop else "low"))
            cooldown = now + clock.drain + 60
    spans.extend((launch, ready, END, END) for launch, ready in active)
    delta = Counter()
    for _, ready, close, _ in spans:
        if ready < close:
            delta[ready] += 1
            delta[close] -= 1
    n = 0
    capacity = []
    for when in sorted(delta):
        n += delta[when]
        if when < END and delta[when]:
            capacity.append((when, n))
    return Schedule(tuple(actions), tuple(capacity), tuple((a, d) for a, _, _, d in spans))


def idle_gaps():
    """첫 온전한 저부하 분 직전·직후의 지표 한 건이 누락되는 경우를 비교한다."""
    gaps = []
    for offset in (-2, -1, 0, 1):
        plans = []
        for phase in range(60):
            first = next(stop for stop, count in minutes(phase, 0) if stop > IDLE and 0 < count < SCALE_IN)
            plans.append(schedule(GUARD_RULE, Clock(phase=phase), missing_ends=(first + offset * 60,)))
        costs = [s.prices(meter)[1] for s in plans for meter in range(METER)]
        gaps.append(dict(missing_minutes_from_first_low=offset,
                         no_shrink_out_of_60=sum(not s.actions for s in plans),
                         last_180s_usd_per_min=[min(costs), max(costs)]))
    return gaps


def envelope():
    """모든 시작 초를 열거해 3단계 전 준비 시간과 마지막 180초의 유휴 비용을 구한다."""
    expansion, idle, startup = [], [], []
    for lag in (0, 60, 120):
        for trigger in (250, 500):
            rows = [schedule(Rule(3, trigger, 20), Clock(phase=phase, delay=lag)) for phase in range(60)]
            action = [s.actions[0][0] for s in rows]
            margins = [BEGIN["3"] - t for t in action]
            expansion.append(dict(delay=lag, threshold=trigger,
                                  action_after_stage2_s=[min(action) - BEGIN["2"], max(action) - BEGIN["2"]],
                                  boot_allowance_s=[min(margins), max(margins)],
                                  phase_with_shortest_allowance=margins.index(min(margins)),
                                  ready_by_stage3_out_of_60={boot: sum(x >= boot for x in margins)
                                                            for boot in (300, 390, 420, 450, 480, 600)}))
        for drain in (15, 30, 60, 120):
            rows = [schedule(OLD_RULE, Clock(phase=phase, delay=lag, drain=drain)) for phase in range(60)]
            released = [s.actions[-1][0] + drain - IDLE for s in rows]
            costs = [s.prices(offset)[1] for s in rows for offset in range(METER)]
            idle.append(dict(delay=lag, drain=drain, release_after_idle_s=[min(released), max(released)],
                             full_savings_out_of_900=sum(abs(c - (2 * GPU_HOURLY + ALB_HOURLY) / 60) < 1e-9
                                                         for c in costs),
                             last_180s_usd_per_min=[min(costs), max(costs)]))
    for probe in (0, 120, 180, 240, 300, 600):
        for name in ("old8", "guard8"):
            rows = [schedule(RULES[name], Clock(phase=phase, probes=probe)) for phase in range(60)]
            early = [s for s in rows if any(t < IDLE and n == 2 for t, n, _ in s.actions)]
            late = {}
            for boot in (300, 420, 600):
                plans = (schedule(RULES[name], Clock(phase=p, probes=probe, boot=boot)) for p in range(60))
                late[boot] = sum(plan.available(BEGIN["3"]) < 8 for plan in plans)
            startup.append(dict(probes=probe, name=name, early_scale_in_out_of_60=len(early),
                                late_at_stage3_out_of_60_by_boot=late,
                                first_example_actions=early[0].actions if early else None))
    return dict(expansion=expansion, idle=idle, startup=startup, idle_gaps=idle_gaps())


@lru_cache(maxsize=2)
def _pilot(latency):
    path = ROOT / "local/measurements/l4-gcp-20261222.json"
    return measurements(json.loads(path.read_text(encoding="utf-8")), latency)


def _pool(profile, latency):
    if profile == "reference":
        # 공식 예제의 주석에 나온 대당 120건/분을 단건 500ms로 가정한다. 직접 측정한 지연은 아니다.
        return Pool(Policy(batch=1), {1: 500}, {1: 0}, 1)
    data = _pilot(latency)
    if profile == "dual8":
        return AdaptivePool(data, STRATEGIES[profile], Timing())
    if profile == "fixed4":
        return Pool(Policy(), data["ms"]["fp16"], data["wrong"]["fp16"], data["denominator"])
    raise ValueError("지원하는 추론 정책을 선택하세요.")


def _merge(pieces):
    # 용량 전환이 복구 창을 자를 수 있어, 응답 완료 뒤 발송 당시 10초 창으로 다시 합친다.
    w = Window(0)
    for part in pieces:
        w.sent += part.sent
        w.correct.update(part.correct)
        w.wrong += part.wrong
        w.rejected += part.rejected
        w.timeout += part.timeout
        w.lost += part.lost
    return w


@lru_cache(maxsize=512)
def replay(plan, profile, fault, onset=0, exclusion=10, replacement=300, latency="mean", meter=0):
    """모든 전환과 장애를 초 단위로 처리하되 요청의 도착과 완료는 정수 틱으로 계산한다."""
    if (fault not in LOAD or type(onset) is not int or onset % WINDOW
            or any(type(t) is not int for t in (exclusion, replacement)) or not 0 <= exclusion <= replacement):
        raise ValueError("장애 단계, 10초 단위 시작 시각, 경로 제외와 교체 지연을 확인하세요.")
    offset = onset if onset >= 0 else LOAD[fault][1] + onset
    if not 0 <= offset < LOAD[fault][1]:
        raise ValueError("장애 시점이 단계를 벗어났습니다.")
    start = BEGIN[fault] + offset
    pool = _pool(profile, latency)
    spans = {s: [] for s in LOAD}
    for name, rpm, duration in STAGES:
        interval = 60 * SECOND // rpm
        for t in range(duration):
            now = BEGIN[name] + t
            pool.advance(now * SECOND)
            if now == start:
                pool.nodes[0].drop()
            ready = plan.available(now)
            down = start <= now < start + replacement
            excluded = down and now >= start + exclusion
            index = count_at(t, rpm)
            piece = Window(count_at(t + 1, rpm) - index)
            if name in spans:
                if not t % WINDOW:
                    spans[name].append([])
                spans[name][-1].append(piece)
            if ready <= int(excluded):
                piece.lost = piece.sent
            else:
                pool.block(piece, BEGIN[name] * SECOND + index * interval, interval, ready, down, excluded)
    pool.advance((END + 10) * SECOND)
    stages = {name: [_merge(parts) for parts in windows] for name, windows in spans.items()}
    result = grade(stages, fault, offset, *plan.prices(meter))
    recovery = result["points"]["recovery"] if not result["recovery_censored"] else 0
    return dict(fault=fault, fault_at_s=offset, score=result["conservative_total"],
                stability=round(result["points"]["fault_success"] + recovery, 2),
                last_bad_s=result["last_bad_window_end_s"], censored=result["recovery_censored"],
                stage_success={s: v["success"] for s, v in result["stages"].items()},
                correct=result["correct"], wrong=result["wrong"], failed=result["failed"], p95_ms=result.get("p95_ms"),
                cost_points=result["points"]["cost"], idle_points=result["points"]["sustainability"])


def scenario(rule, clock, profile="fixed4", *, latency="mean", onset=0, exclusion=10, replacement=300):
    plan = schedule(rule, clock)
    trials = [replay(plan, profile, fault, onset, exclusion, replacement, latency, clock.meter)
              for fault in LOAD]
    scores = [t["score"] for t in trials]
    if None in scores:
        raise ValueError("정확도 95% 미만 또는 유효 지연 표본이 없는 구간입니다.")
    cost, idle = plan.prices(clock.meter)
    return dict(actions=plan.actions, ready=plan.ready, scored_usd=cost, idle_usd_per_min=idle,
                worst=min(scores), mean=round(mean(scores), 3), by_fault=trials)


def comparison(old, proposal):
    """같은 조건의 5개 장애에서 평균만으로 안정성 악화를 숨기지 않는다."""
    deltas, stability, recovery, success, censored = [], [], [], [], []
    for base, trial in zip(old["by_fault"], proposal["by_fault"], strict=True):
        fault = base["fault"]
        if fault != trial["fault"] or base["fault_at_s"] != trial["fault_at_s"]:
            raise ValueError("서로 다른 장애 실험을 비교할 수 없습니다.")
        deltas.append(round(trial["score"] - base["score"], 2))
        stability.append(round(trial["stability"] - base["stability"], 2))
        recovery.append(trial["last_bad_s"] - base["last_bad_s"])
        success.append(round(100 * (trial["stage_success"][fault] - base["stage_success"][fault]), 6))
        censored.append(trial["censored"] and not base["censored"])
    return dict(total_delta=deltas, stability_delta=stability, fault_success_delta_pp=success,
                recovery_delta_s=recovery, saved_scored_usd=old["scored_usd"] - proposal["scored_usd"],
                no_regression=(min(deltas) >= 0 and min(stability) >= 0 and min(success) >= 0
                               and max(recovery) <= 0 and not any(censored)))


SUITES = {
    "nominal": (Clock(), {}),
    "slow": (Clock(phase=51, boot=600, drain=60), dict(latency="p95", exclusion=12, replacement=600)),
    "delayed": (Clock(phase=34, delay=120, boot=420, drain=60), dict(onset=120)),
    "late": (Clock(phase=1, boot=480, drain=60), dict(onset=-30)),
    "probes": (Clock(phase=0, probes=180, boot=420), {}),
    "staggered": (Clock(phase=0, skew=180), {}),
}


def run_suite(suite, profile, names):
    clock, options = SUITES[suite]
    old = scenario(OLD_RULE, clock, profile, **options)
    rows = {}
    for name in names:
        result = scenario(RULES[name], clock, profile, **options)
        result["vs_old8"] = comparison(old, result)
        rows[name] = result
    return dict(mode="local_simulation_only", suite=suite, clock=asdict(clock), profile=profile,
                options=dict(dict(latency="mean", onset=0, exclusion=10, replacement=300), **options),
                baseline_rule=asdict(OLD_RULE), baseline=old, cases=rows)


def audit_report(report, profile, suite):
    """서로 다른 기준이나 일부 후보만 포함된 오래된 파일이 비교표에 섞이지 않게 한다."""
    clock, options = SUITES[suite]
    expected = dict(dict(latency="mean", onset=0, exclusion=10, replacement=300), **options)
    rows = report["cases"]
    if (report["mode"] != "local_simulation_only" or report["profile"] != profile or report["suite"] != suite
            or report["clock"] != asdict(clock) or report["options"] != expected or set(rows) != set(RULES)
            or report["baseline_rule"] != asdict(OLD_RULE)
            or {k: v for k, v in rows["old8"].items() if k != "vs_old8"} != report["baseline"]):
        raise ValueError(f"{profile} {suite}의 비교 기준을 확인하세요.")
    for name, row in rows.items():
        plan = schedule(RULES[name], clock)
        trials = row["by_fault"]
        if ([t["fault"] for t in trials] != list(LOAD)
                or any(t["correct"] + t["wrong"] + t["failed"] != REQUESTS for t in trials)
                or (row["scored_usd"], row["idle_usd_per_min"]) != plan.prices(clock.meter)
                or tuple(map(tuple, row["actions"])) != plan.actions or tuple(map(tuple, row["ready"])) != plan.ready
                or comparison(report["baseline"], row) != row["vs_old8"]):
            raise ValueError(f"{profile} {suite} {name}의 발송 수·시각·비용·감점을 확인하세요.")


def summary():
    """프로필과 가정이 다른 실험끼리 점수를 합산하지 않고, 같은 장애 시점끼리만 비교한다."""
    rows = {}
    for profile in PROFILES:
        rows[profile] = {}
        for suite in SUITES:
            report = json.loads((DEST / f"{profile}-{suite}.json").read_text(encoding="utf-8"))
            audit_report(report, profile, suite)
            table = {}
            for name, row in report["cases"].items():
                diff = row["vs_old8"]
                table[name] = dict(scored_usd=round(row["scored_usd"], 6),
                                   idle_usd_per_min=round(row["idle_usd_per_min"], 6),
                                   worst=row["worst"], mean=row["mean"],
                                   score_delta_range=[min(diff["total_delta"]), max(diff["total_delta"])],
                                   worst_stability_delta=min(diff["stability_delta"]),
                                   fault_success_pct=[round(t["stage_success"][t["fault"]] * 100, 4)
                                                      for t in row["by_fault"]],
                                   no_regression=diff["no_regression"])
            rows[profile][suite] = table
    return dict(mode="local_simulation_only", baseline="old8", trials=len(PROFILES) * len(SUITES) * len(RULES) * len(LOAD),
                requests_per_trial=REQUESTS, fault_order=list(LOAD), rules={k: asdict(v) for k, v in RULES.items()},
                clocks={k: asdict(v[0]) for k, v in SUITES.items()}, results=rows)


def prepare():
    checked = {}
    for name, rule in RULES.items():
        template, checked[name] = verify_template(rule)
        (DEST / f"{name}.yaml").write_text(template, encoding="utf-8")
    observed = json.loads((ROOT / "local/measurements/ort-service-20261222.json").read_text(encoding="utf-8"))
    cpu_only = {probe["image"]: probe["health_seconds"]
                for probe in (observed["cleanup_probe"], observed["local_docker"]["probe"]) if probe["ok"]}
    return dict(mode="local_simulation_only", checked=checked, local_cpu_ready_seconds=cpu_only, **envelope(), notes=[
        "명세 2.1의 잠정 수치다. 모든 후보는 GPU 최소 2대·최대 8대와 ALB 한 대를 유지한다.",
        "old8은 변경 전 8대·분당 500건·저부하 10분 조건이다. guard8은 8대·분당 250건·저부하 20분 조건이다.",
        "0초는 워밍업 시작이다. phase는 분 경계에서 지난 초이며, delay는 60초 집계 마감부터 명령까지의 추가 지연이다.",
        "시작과 종료가 걸친 분은 실제 예정 요청 수를 더한다. 미수신, 과부하 및 장애로 ALB 지표 자체가 누락되면 신호가 달라진다.",
        "idle_gaps는 첫 200건 미만 분을 0으로 잡고, 전후에 지표가 한 건 완전히 빠져 연속 비교가 끊기는 조건이다. 실측 누락률이 아니다.",
        "probes는 워밍업 전 10초마다 한 번씩 외부 준비 확인이 ALB 요청 수에 잡힌다고 가정한 기간이다. 실제 여부는 미확인이다.",
        "skew는 첫 호스트의 준비부터 나머지 초기 호스트의 투입까지 시간이다. 0이면 부하 시작 때 전부 준비됐다고 본다.",
        "boot는 추가 인스턴스 시작부터 이미지 수신·컨테이너 실행·모델 예열·대상 등록까지 합산한 가정이다. AWS 기동 시간 실측은 없다.",
        "local_cpu_ready_seconds는 저장된 맥 Docker CPU 기동 표본이다. GPU 호스트의 전체 기동 시간으로 사용하지 않았다.",
        "목표 대수 변경 시 확장은 명령부터 과금하고 축소는 신규 요청만 중단한다. 축소 대상의 진행 중 요청은 끝내며 drain초 뒤 과금을 중단한다.",
        "단순 확장 정책이 완료된 뒤 60초간 재변경을 차단하며 활성 경보가 매분 다시 명령한다고 가정했다.",
        "공식 예제의 분당 120건 주석에서 reference 단건 500ms를 가정했다. fixed4와 dual8은 대만 L4 실측에서 추정한 별도 서버다.",
        "발송 수와 지연은 가상 시계로 계산하며, 정확도는 10장 표의 5점과 자격을 모두 반영한다. 장애 단계가 끝날 때 회복 미확인은 0점이다.",
        "한 구간이라도 장애 성공률·안정성·총점이 떨어지거나 마지막 미달 창이 늦어지면 no_regression은 거짓이다.",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=["fixed4"])
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=["nominal", "slow"])
    parser.add_argument("--rules", nargs="+", choices=RULES, default=tuple(RULES))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--calendar-only", action="store_true")
    modes.add_argument("--summary-only", action="store_true", help="기존 전체 실험 결과를 검사해 비교표만 다시 만든다.")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    try:
        def save(name, data):
            path = DEST / f"{name}.json"
            path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
            print(path.relative_to(ROOT), flush=True)
        if args.summary_only:
            save("summary", summary())
            return
        save("calendar", prepare())
        if not args.calendar_only:
            for profile in args.profiles:
                for suite in args.suites:
                    save(f"{profile}-{suite}", run_suite(suite, profile, args.rules))
            if set(args.profiles) == set(PROFILES) and set(args.suites) == set(SUITES) and set(args.rules) == set(RULES):
                save("summary", summary())
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
