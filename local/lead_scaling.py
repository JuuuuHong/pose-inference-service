"""실수요가 지속될 때 정상 대상 수를 보고 미리 8대로 확대하는 오프라인 비교."""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, asdict, replace
from functools import lru_cache
import json
import math
from statistics import mean

import yaml

import elastic
import idle_safety as idle
import scaling_review as sr
import score_frontier as sf
from simulate import TIMEOUT


LOW = 80
MAXIMUM = 8
THIRD = sr.BEGIN["3"]
GUARD = sr.schedule(sr.GUARD_RULE, sr.Clock()).prices()[0]


@dataclass(frozen=True)
class Lead:
    initial: int
    confirm: int = 0

    def __post_init__(self):
        if (type(self.initial) is not int or type(self.confirm) is not int
                or not 2 <= self.initial <= MAXIMUM or self.confirm not in (0, 3, 4, 5)
                or self.confirm and not 3 <= self.initial < MAXIMUM):
            raise ValueError("시작은 2~8대, 3~7대 선증설은 3~5분 수요 확인만 지원합니다.")

    @property
    def name(self):
        if self.confirm:
            return f"lead{self.initial}-{self.confirm}of{self.confirm+1}"
        return f"early{self.initial}" if self.initial < MAXIMUM else "guard8"

    @property
    def expression(self):
        return (f"IF((requests >= {LOW}) AND (requests < {elastic.SCALE_IN}) AND "
                f"(healthy >= 3) AND (healthy <= {self.initial}), 1, 0)")

    def signal(self, requests, healthy):
        if any(x is not None and (type(x) is not int or x < 0) for x in (requests, healthy)):
            raise ValueError("요청과 정상 대수는 음수가 아닌 정수이거나 미게시 값이어야 합니다.")
        return (self.confirm > 0 and requests is not None and LOW <= requests < elastic.SCALE_IN
                and healthy is not None and 3 <= healthy <= self.initial)


PROPOSALS = (Lead(8), Lead(2), Lead(4), Lead(6),
             Lead(3, 4), Lead(4, 3), Lead(4, 4), Lead(4, 5), Lead(5, 4), Lead(6, 4))


def template(policy):
    """별도 시나리오를 메모리에서만 만든다. 현재 배포 파일에는 쓰지 않는다."""
    text, current = sr.verify_template(replace(sr.GUARD_RULE, initial=policy.initial))
    doc = sr.kit.load_template(text)
    resources = doc["Resources"]
    if "AdvanceAlarm" in resources:
        raise ValueError("추가 경보 이름이 이미 사용 중입니다.")
    if policy.confirm:
        metrics = [v for v in elastic.demand_drop_metrics(2) if v["Id"] in ("requests", "healthy")]
        metrics.append(dict(Id="advance", ReturnData=True, Expression=policy.expression))
        properties = dict(AlarmName={"Fn::Sub": "exam-r${RunId}-advance"},
                          ComparisonOperator="GreaterThanOrEqualToThreshold", Threshold=1,
                          DatapointsToAlarm=policy.confirm, EvaluationPeriods=policy.confirm + 1,
                          TreatMissingData="notBreaching", AlarmActions=[{"Ref": "ScaleOut"}],
                          Metrics=metrics)
        resources["AdvanceAlarm"] = dict(Type="AWS::CloudWatch::Alarm", Properties=properties)
    text = yaml.safe_dump(doc, allow_unicode=True, sort_keys=False)
    check = sr.kit.check(text, sr.declared_images())
    if (not check.ok or (check.security_points, check.ops_points, check.gpu_max) != (10, 5, 8)
            or check.max_hourly_usd != current["max_hourly_usd"]
            or sr.review(sr.kit.load_template(text)) != current["fleet"]):
        raise ValueError(f"메모리상 경보 후보의 정적 검사 실패 {check.violations}")
    return doc, dict(initial=policy.initial, security=check.security_points, operations=check.ops_points,
                     precheck_62min_usd=current["precheck_62min_usd"],
                     expression=policy.expression if policy.confirm else None)


def trigger(policy, rows):
    """마감된 표본만 읽는다. 250건 이상일 때는 원래 증설 경보가 우선이다."""
    if policy.initial == MAXIMUM:
        return 0, "initial"
    recent = []
    previous = None
    for stop, count, healthy in rows:
        if type(stop) is not int or previous is not None and stop - previous != 60:
            raise ValueError("결측도 포함해 분 단위의 연속 시계열이 필요합니다.")
        previous = stop
        valid = policy.signal(count, healthy)
        if count is not None and count >= elastic.PAST_SCALE_OUT:
            return stop, "expand"
        recent = recent[-policy.confirm:] + [valid] if policy.confirm else []
        if policy.confirm and sum(recent) >= policy.confirm:
            return stop, "advance"
    raise ValueError("미리 잡은 수요 검사 구간에 확대 신호가 없습니다.")


def _minutes(policy, clock, damaged):
    """첫 정상 호스트 뒤 나머지가 등록될 때까지 최소 정상 대수를 1대로 본다."""
    if type(damaged) is not bool:
        raise ValueError("기동 중 정상 대수 감소 여부를 확인하세요.")
    for stop, count in sr.minutes(clock.phase, clock.probes):
        healthy = policy.initial if stop - 60 >= clock.skew else 1
        yield stop, count, healthy - int(damaged)


def first(policy, clock, missing=(), damaged=False):
    """첫 호스트 외의 준비가 늦거나 장애로 한 대 부족할 때 선증설 지표의 반응도 따로 본다."""
    if (not isinstance(missing, (tuple, list)) or any(type(v) is not int for v in missing)
            or len(set(missing)) != len(missing)
            or not set(missing) <= {t for t, _ in sr.minutes(clock.phase, clock.probes) if t < THIRD}):
        raise ValueError("결측 시점과 정상 대상 수 조건을 확인하세요.")
    if type(damaged) is not bool:
        raise ValueError("기동 중 정상 대수 감소 여부를 확인하세요.")
    rows = ((stop, None if stop in missing else count, healthy)
            for stop, count, healthy in _minutes(policy, clock, damaged))
    stop, cause = trigger(policy, rows)
    return (0 if cause == "initial" else stop + clock.delay), cause


@lru_cache(maxsize=512)
def _baseline(clock):
    baseline = sr.schedule(sr.GUARD_RULE, clock)
    if len(baseline.actions) != 1 or baseline.actions[0][0] <= sr.IDLE:
        raise ValueError("기본안의 초기 대수 또는 수요 감소 조건을 확인하세요.")
    return baseline


def plan(policy, clock, missing=(), damaged=False):
    """고부하 전 첫 확대 이후에는 현행과 같은 한가 정책을 사용한다."""
    issued, cause = first(policy, clock, missing, damaged)
    ready = issued + clock.boot if issued else 0
    baseline = _baseline(replace(clock, skew=0))
    shrink = baseline.actions[0][0]
    if issued and ready + 60 > shrink:
        raise ValueError("증설 쿨다운과 한가 축소가 겹치는 시나리오입니다.")
    entries = [0] + [clock.skew] * (policy.initial - 1) + [ready] * (MAXIMUM - policy.initial)
    counts = Counter(entries)
    actions = (((issued, MAXIMUM, cause),) if issued else ()) + baseline.actions
    releases = [sr.END] * 2 + [shrink + clock.drain] * 6
    launches = [0] * policy.initial + [issued] * (MAXIMUM - policy.initial)
    slots = []
    live = 0
    for second, delta in sorted(counts.items()):
        if second >= shrink:
            raise ValueError("초기 호스트의 준비와 한가 축소가 겹치는 시나리오입니다.")
        live += delta
        slots.append((second, live))
    slots.append((shrink, 2))
    return sr.Schedule(actions, tuple(slots), tuple(zip(launches, releases, strict=True)))


def _bounds(values, digits=6):
    values = list(values)
    return [round(min(values), digits), round(max(values), digits)]


def timing(policy, *, lag=60, skew=0, missing=None, damaged=False, probes=600):
    """60개 분 경계와 15개 계량 시차를 모두 검사하며 기동 지연은 임계값으로 역산한다."""
    starts, sources, charges = [], Counter(), []
    if missing not in (None, "advance", "expand", "both"):
        raise ValueError("선증설, 원래 증설 신호의 누락 중 선택하세요.")
    if type(skew) is not int or not 0 <= skew < THIRD:
        raise ValueError("초기 전체 등록은 3단계 진입 전이어야 합니다.")
    for phase in range(60):
        clock = sr.Clock(delay=lag, phase=phase, skew=skew, probes=probes)
        rows = sr.minutes(phase, probes)
        absent = []
        if missing in ("advance", "both"):
            # 첫 80건 분은 부분 집계일 수 있다. 실제 선증설 조건을 만족한 첫 분을 비운다.
            mark = next((t for t, n, h in _minutes(policy, clock, damaged)
                         if t < THIRD and policy.signal(n, h)), None)
            if mark is not None:
                absent.append(mark)
        if missing in ("expand", "both"):
            absent.append(next(t for t, n in rows if n >= elastic.PAST_SCALE_OUT))
        schedule = plan(policy, clock, tuple(absent), damaged)
        at, cause = (0, "initial") if policy.initial == MAXIMUM else (
            schedule.actions[0][0], schedule.actions[0][2])
        starts.append(at)
        sources[cause] += 1
        charges.extend(schedule.prices(i)[0] for i in range(sr.METER))
    points = [(20/3) * math.log10(GUARD / charge) for charge in charges]
    latest = max(starts)
    full = policy.initial == MAXIMUM
    return dict(phases=len(starts), meters=len(charges), by_signal=dict(sources),
                action_from_warmup_s=_bounds(starts),
                strict_max_boot_s=None if full else THIRD - latest - 1,
                missing_full_fleet_at_3={str(b): sum(max(skew, t+b if t else 0) >= THIRD for t in starts)
                                         for b in (300, 360, 420, 480, 540, 600)},
                scored_usd=_bounds(charges), mean_scored_usd=round(mean(charges), 6),
                saved_usd=_bounds(GUARD - c for c in charges), mean_cost_gain_equal_correct=round(mean(points), 4),
                cost_gain_equal_correct=_bounds(points), added_recovery_break_even_s=_bounds(s*300/8 for s in points),
                ideal_1ms_total=_bounds(sf.ideal(value, (2*sf.GPU_HOURLY + sf.ALB_HOURLY)/60)["all_correct_1ms_total"]
                                        for value in (min(charges), max(charges))))


def idle_floor():
    """한가 최소 대수만 하나 줄였을 때의 점수 차와 단일 장애가 남기는 반례."""
    by_minimum = {}
    for minimum in (1, 2):
        scores, costs = [], []
        for phase in range(60):
            active = sr.schedule(sr.GUARD_RULE, sr.Clock(phase=phase))
            if len(active.actions) != 1 or active.actions[0][1] != 2:
                raise ValueError("한가 축소 신호가 예상과 다릅니다.")
            when = active.actions[0][0]
            for meter in range(sr.METER):
                fixed = ([(0, sr.END)] * minimum + [(0, when+30)] * (8-minimum))
                price = sr.Schedule((), (), tuple(fixed)).prices(meter)[1]
                costs.append(price)
                scores.append(idle.score(price))
        by_minimum[str(minimum)] = dict(mean_points=round(mean(scores), 4),
                                        mean_usd_min=round(mean(costs), 7),
                                        points=_bounds(scores), min_healthy_one_out=minimum-1)
    # 축소 후 아직 장애가 없었던 상태에서 한 대 이탈.
    cut = sr.schedule(sr.GUARD_RULE, sr.Clock()).actions[0][0]
    failure = cut + 60
    gap = min(300, sr.END - failure)
    return dict(by_minimum=by_minimum, mean_gain=round(by_minimum["1"]["mean_points"]
                                                       - by_minimum["2"]["mean_points"], 4),
                example=dict(shrink_s_from_idle=cut - sr.IDLE, fault_s_from_idle=failure - sr.IDLE,
                             replace_s=300, possible_no_gpu_s=gap, exposed_requests=sr.count_at(gap, 100)))


def fault_impact(stage, initial, exposed, *, phase=None):
    """단계 시작 시 한 대가 사라지면 제외 전 1·2번째 10초 창만 실패할 수 있다고 놓는다."""
    if (stage not in ("1", "2") or type(initial) is not int or not 2 <= initial <= MAXIMUM
            or phase is not None and (type(phase) is not int or not 0 <= phase < initial)):
        raise ValueError("저부하 단계, 초기 대수와 순환 분배 위상을 확인하세요.")
    rpm, duration = sr.LOAD[stage]
    if type(exposed) is not int or not 0 <= exposed <= sr.count_at(20, rpm):
        raise ValueError("제외 전 발송 수는 최초 20초 이하여야 합니다.")
    losses = 0
    bad = []
    for start in (0, 10):
        lo, hi = sr.count_at(start, rpm), sr.count_at(start + 10, rpm)
        count = max(0, min(hi, exposed) - lo)
        # 성공률이 정확히 99%인 창은 정상이다.
        allowed = (hi - lo) // 100
        if phase is None:
            probability = 1 / initial
            losses += count * probability
            ok = sum(math.comb(count, k) * probability**k * (1 - probability)**(count - k)
                     for k in range(min(count, allowed) + 1))
            bad.append(max(0., 1 - ok))
        else:
            # 각 창에서 순환 분배를 새로 시작하지 않는다.
            lost = sum(i % initial == phase for i in range(lo, lo + count))
            losses += lost
            bad.append(int(lost > allowed))
    last = 20 * bad[1] + 10 * bad[0] * (1 - bad[1])
    penalty = 12 * losses / sr.count_at(duration, rpm) + 8 * last / 300
    return dict(lost=losses, bad=bad, last_bad_s=last, penalty=penalty)


@lru_cache(maxsize=256)
def _impact_bounds(stage, initial):
    """경로 제외까지 5~12초인 모든 정수 발송 수에서 같은 시점끼리만 차이를 낸다."""
    rpm = sr.LOAD[stage][0]
    uniform, cyclic, examples = [], [], []
    low, high = sr.count_at(5, rpm), sr.count_at(12, rpm)
    period = math.lcm(initial, MAXIMUM)
    for count in range(low, high+1):
        base = fault_impact(stage, MAXIMUM, count)
        candidate = fault_impact(stage, initial, count)
        uniform.append(candidate["penalty"] - base["penalty"])
        for k in range(period):
            base = fault_impact(stage, MAXIMUM, count, phase=k % MAXIMUM)
            candidate = fault_impact(stage, initial, count, phase=k % initial)
            loss = candidate["penalty"] - base["penalty"]
            cyclic.append(loss)
            examples.append(dict(exposed=count, phase=k, guard8=base, proposal=candidate,
                                 extra_penalty=round(loss, 6)))
    return dict(exclusions=[low, high], round_robin_phases=period,
                uniform_extra_penalty=_bounds(uniform), round_robin_extra_penalty=_bounds(cyclic),
                worst_round_robin=examples[cyclic.index(max(cyclic))])


def fault_comparison(policy, costs):
    """정상 처리의 지연과 비용 분모가 같다고 가정해 증설 전의 안정성 손익만 분리한다."""
    early = costs["action_from_warmup_s"][0]
    if policy.initial < MAXIMUM and early + 300 <= sr.BEGIN["2"] + 12:
        raise ValueError("교체 대상이 경로에서 제외되기 전에 추가 GPU가 합류합니다.")
    low, high = costs["cost_gain_equal_correct"]
    out = {}
    for stage in ("1", "2"):
        row = deepcopy(_impact_bounds(stage, policy.initial))
        rr = row["round_robin_extra_penalty"]
        iid = row["uniform_extra_penalty"]
        out[stage] = dict(row, worst_case_delta=[round(g-rr[1], 6) for g in (low, high)],
                          uniform_delta_range=[round(low-iid[1], 6), round(high-iid[0], 6)])
    return out


def one_late():
    """한 대의 등록이 늦고 첫 채점 시각에 다른 한 대가 종료될 때의 2대 시작 반례."""
    rpm, duration = sr.LOAD["1"]
    total = sr.count_at(duration, rpm)
    # 워밍업을 먼저 시작할 수 있다고 가정하고 180초 뒤에 마지막 초기 호스트가 합류한다.
    late = 180
    gap = late - sr.SCORED
    if TIMEOUT != 10 or (gap - TIMEOUT) % sr.WINDOW:
        raise ValueError("복구 창과 응답 기한이 변경됐습니다.")
    # 모두 대기시키고 등록 즉시 처리가 가능해도 대기만으로 10초를 넘길 요청이 있다.
    bound = gap - TIMEOUT
    overdue = sr.count_at(bound, rpm)
    # 8대는 정상 6대가 남는다. 종료 대상이 빠지기 전 최초 10초 요청을 전부 잃는다고 본다.
    exclusion = 10
    lost = sr.count_at(exclusion, rpm)
    loss_delta = 12*(overdue-lost)/total + 8*(bound-exclusion)/300
    nominal = timing(Lead(2))
    return dict(late_ready_s=late, fault_s=sr.SCORED, replacement_s=300, timeout_s=TIMEOUT,
                early2=dict(no_ready_s=gap, min_overdue=overdue, last_bad_at_least_s=bound),
                guard8=dict(still_ready=6, exclusion_s=exclusion, max_lost=lost),
                extra_penalty_at_least=round(loss_delta, 6),
                max_equal_correct_gain=nominal["cost_gain_equal_correct"][1])


def overview():
    checked = idle.validate()
    if (THIRD != 960 or sr.IDLE != 1860 or sr.END != 2220 or sr.METER != 15
            or sr.WINDOW != 10 or sr.LOAD["1"] != (100, 300) or sr.LOAD["2"] != (1000, 540)
            or checked["expand"] != elastic.SCALE_OUT or checked["healthy_minimum"] != 2):
        raise ValueError("일정과 정책이 비교 기준에서 변경됐습니다.")
    conditions = {
        "nominal": {}, "late": dict(lag=120), "damaged": dict(damaged=True),
        "missed_advance": dict(missing="advance"), "missed_both": dict(missing="both"),
        "skew180": dict(skew=180),
        "stress": dict(skew=180, lag=120, damaged=True, missing="both"),
    }
    rules = {}
    for p in PROPOSALS:
        rows = {k: timing(p, **opts) for k, opts in conditions.items()}
        rules[p.name] = dict(**asdict(p), checked=template(p)[1], scenarios=rows,
                             early_fault=fault_comparison(p, rows["nominal"]))
    return dict(mode="offline_advance", baseline=checked, conditions=conditions,
                rules=rules, idle=idle_floor(), one_late=one_late(),
                notes=[
                    "기존 분당 250건 증설 경보와 급감 시 2대 축소를 유지한다. 선증설은 최근 N분 중 M분에 실제 수요와 정상 대수 조건이 맞을 때 추가 호출한다.",
                    "분당 80~199건은 짧은 준비 확인과 구분하려고 정한 후보값이다. 정상 대상이 3대 이상이면서 초기 대수 이하여야 하므로 정상 축소 후 2대에는 작동하지 않는다.",
                    "분 경계 시작 위상 60개와 계량 시차 15개의 단순 평균이며 발생 확률이 아니다. 0초는 워밍업 시작, 960초는 3단계 시작이다.",
                    "요청은 등간격이며 첫 호스트가 워밍업 시점에 준비됐다고 본다. 나머지 시작 호스트는 skew초 뒤 등록된다. damaged는 첫 확대까지 정상 대수 지표만 하나 낮춰 명령 지연을 본다.",
                    "미게시는 해당 분 값을 거짓으로 취급한다. missed_advance는 선증설 조건을 처음 만족하는 분, missed_both는 추가로 첫 250건 이상 분이 비는 경우다.",
                    "비용은 명령 시점부터 과금한다. 기동 지연에는 다운로드·컨테이너 기동·대상 등록을 모두 포함한다. 기동 허용치는 3단계 첫 요청보다 엄격히 빠른 조건이다.",
                    "점수 차는 정답 수와 나머지 항목이 모두 같을 때의 비용 항목 증분이다. 1ms 전수 정답·즉시 복구·한가 마지막 180초 2대는 이상적 가정이다.",
                    "early_fault는 1·2단계 첫 요청 직전 한 대가 사라진 별도 가정이다. 초기 전원 등록과 추가 기동 300초, 경로 제외 5~12초를 사용한다.",
                    "분배 경계 비교에만 독립 균등 분배 평균과 같은 요청 순번을 기준으로 한 순환 분배 각 위상을 사용했다. 실제 템플릿의 미완료 요청 최소 방식은 별도 확인이 필요하다.",
                    "초기 장애 비교에서는 살아 있는 서버의 처리 실패와 장애 직전 진행 중이던 요청이 없다고 본다. 경로 제외 전 종료된 서버로 배정된 요청은 모두 실패로 처리한다.",
                    "추가 감점은 장애 단계의 성공률과 복구 점수만 비교한다. 점수 차는 비용 항목과 합친 반올림 전 차이며 정답 감소에 따른 비용 분모·응답 지연 변화는 제외한다.",
                    "최악 순환 분배와 비용 절감 범위의 조합은 민감도 비교다. 전체 시험의 최악·평균 점수나 실제 분배·장애 확률은 예측하지 않는다.",
                    "one_late는 초기 한 대의 등록을 기다리지 않고 워밍업을 시작하는 경우에 한한다. 장애 대상이 제외된 뒤 8대 구성의 정상 호스트는 전부 제때 맞힌다고 본다.",
                    "한가 최소 1대 표는 2대로 줄이는 현행 명령을 같은 시각에 1대로 바꾼 민감도다. 장애 시점은 미공개라 축소 후에도 장애가 올 수 있다는 반례를 포함한다.",
                    "실제 CloudWatch의 지연과 누락 재평가, 할당 성공, 장애 실측, 배포와 채점은 확인하지 않았다.",
                ])


if __name__ == "__main__":
    print(json.dumps(overview(), ensure_ascii=False, allow_nan=False))
