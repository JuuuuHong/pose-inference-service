"""한가 구간 ASG 축소의 비용과 잔여 정상 대수 민감도를 오프라인에서 대조한다.

0초는 한가 구간 진입 시각이다. report()와 CLI의 결과는 모의 JSON이며 배포나 공식 채점이 아니다.
"""
from collections import Counter
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
import json

import demand_review as demand
import elastic
import scaling_review as sr


CURRENT, SEVEN, EIGHT, TIERS = "current", "min7", "min8", "seven_to_3_eight_to_2"
POLICIES = (CURRENT, SEVEN, EIGHT, TIERS)
PERIOD = demand.PERIOD
END = sr.END - sr.IDLE
WINDOW = 180
COOLDOWN = 60


def validate():
    """기존의 실제 수식·전달 경로 검증에 가격, 종료 순서와 시간표 가정을 추가한다."""
    checks = demand.validate_template()
    doc = demand.kit.load_template((sr.ROOT / "exam/template.yaml").read_text(encoding="utf-8"))
    host = doc["Resources"]["HostGroup"]["Properties"]
    launch = doc["Resources"]["HostTemplate"]["Properties"]["LaunchTemplateData"]
    if (checks["gpu_max"] != 8 or checks["healthy_minimum"] != 2 or checks["long_periods"] != 20
            or host["TerminationPolicies"] != ["NewestInstance"] or host.get("HealthCheckType", "EC2") != "EC2"
            or host.get("TargetGroupARNs") or launch["InstanceType"] != "g6.xlarge"
            or (sr.GPU_HOURLY, sr.ALB_HOURLY, PERIOD, sr.METER) != (.989, .0225, 60, 15)
            or sr.STAGES[-1] != ("idle", 100, 360) or sr.IDLE != 1860):
        raise ValueError("한가 구간 시간표·요금 또는 호스트 정책이 모의 가정과 다릅니다.")
    return checks


def target(policy, recent):
    """가장 최근 분부터 나열한 (요청, ALB 5xx, 정상 대상 수)에 기존 급감 수식을 적용한다."""
    if policy not in POLICIES or not recent:
        raise ValueError("정책과 분별 관측값이 필요합니다.")
    if not demand.signals(recent)[0]:
        return None
    healthy = recent[0][2]
    if policy == TIERS and healthy == 7:
        return 3
    return 2 if healthy >= {CURRENT: 2, SEVEN: 7, EIGHT: 8, TIERS: 8}[policy] else None


def bounds(healthy, keep):
    """정상 대상과 8대 중 정상 호스트가 일치하고 상태가 바뀌지 않을 때만 성립한다."""
    if type(healthy) is not int or not 0 <= healthy <= 8 or type(keep) is not int or not 2 <= keep <= 8:
        raise ValueError("정상·잔여 대수가 범위를 벗어났습니다.")
    return [max(0, healthy - (8 - keep)), min(healthy, keep)]


@dataclass(frozen=True)
class Fault:
    """단일 강제 종료와 대체 태스크의 ALB 등록·정상 판정 시각. 모두 한가 시작 기준 초다."""
    at: int
    registered: int
    ready: int
    detection: int = 12

    def __post_init__(self):
        if (any(type(t) is not int for t in vars(self).values())
                or not -sr.IDLE <= self.at < END or not self.at <= self.registered <= self.ready
                or self.detection < 0 or self.at + self.detection > self.ready):
            raise ValueError("장애·등록·정상 시각 또는 감지 지연이 잘못되었습니다.")

    def state(self, t):
        if t < self.at:
            return "prior"
        if t < self.registered:
            return "replacing"
        return "registered" if t < self.ready else "ready"


@dataclass
class _Slot:
    """과금은 교체 공백 없이 이어진다고 가정한다. 실제 준비와 ALB 관측 시각은 분리한다."""
    born: int = -sr.IDLE
    warm: int = -sr.IDLE
    cut: int = END
    detach: int = END
    release: int = END
    fault: Fault | None = None

    def up(self, t, observed=False):
        if not self.warm <= t < (self.detach if observed else self.cut):
            return False
        if self.fault is None:
            return True
        start = self.fault.at + (self.fault.detection if observed else 0)
        return not start <= t < self.fault.ready


def _pieces(slots, begin, end, observed=False):
    """경계마다 구간을 나눠 정상 대수의 최솟값과 실제 지속 시간을 계산한다."""
    edges = {begin, end}
    for slot in slots:
        edges.update((slot.warm, slot.detach if observed else slot.cut))
        if slot.fault:
            f = slot.fault
            edges.update((f.at + (f.detection if observed else 0), f.ready))
    edges = sorted(t for t in edges if begin <= t <= end)
    return [(a, b, sum(slot.up(a, observed) for slot in slots)) for a, b in zip(edges, edges[1:])]


@lru_cache(maxsize=4096)
def score(cost):
    """명세 10장의 지속가능성 항목을 score_frontier.grade와 같은 방식으로 반올림한다."""
    value = -5 * Decimal(str(cost)).log10() / 4
    return float(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


@lru_cache(maxsize=2048)
def _costs(charges):
    plan = sr.Schedule((), (), charges)
    return tuple(plan.cost(sr.END - WINDOW, sr.END, i) / 3 for i in range(sr.METER))


def trace(policy, *, clock=sr.Clock(), fault=None, retain=True, changes=None, deregister=0, pending=()):
    """한 위상을 재생한다. changes는 첫 저부하 분 마감 기준 상대 분과 대체 Reading의 사전이다.

    retain은 축소 시 미준비 교체 호스트를 남기거나 먼저 줄이는 두 극단이다.
    pending은 같은 시각 또는 늦은 경보의 반례를 넣는 (한가 경과 초, ExactCapacity) 쌍이다.
    """
    if (policy not in POLICIES or not isinstance(clock, sr.Clock) or clock.skew != 0
            or fault is not None and not isinstance(fault, Fault) or type(retain) is not bool
            or type(deregister) is not int or deregister < 0):
        raise ValueError("정책, 시계, 장애와 등록 해제 시차를 확인하세요.")
    rows = sr.minutes(clock.phase, clock.probes)
    first = demand.dr.first_low(rows)
    indices = {(t - first) // PERIOD: i for i, (t, _) in enumerate(rows)}
    changes = {} if changes is None else changes
    if not isinstance(changes, dict) or any(type(k) is not int or k not in indices
                                             or not isinstance(v, demand.Reading) for k, v in changes.items()):
        raise ValueError("관측값 교체는 시간표 안의 상대 분과 Reading으로 지정하세요.")
    changes = {indices[k]: v for k, v in changes.items()}
    # 고부하 말미에 이미 8대다. 이때 발령된 증설 경보가 한가 초반에 도착할 수 있다.
    ticks = {t - sr.IDLE + clock.delay: i for i, (t, _) in enumerate(rows)
             if 0 <= t - sr.IDLE + clock.delay < END}
    extra = {}
    for when, size in pending:
        if type(when) is not int or not 0 <= when < END or type(size) is not int or size not in (2, 3, 8):
            raise ValueError("추가 명령의 시각과 목표 대수를 확인하세요.")
        extra.setdefault(when, []).append(size)
    slots = [_Slot() for _ in range(8)]
    active = slots.copy()
    failed = None
    resume = 0
    actions, decisions = [], []

    def observe(i, now):
        stop, count = rows[i]
        if i in changes:
            return changes[i].visible(now - (stop - sr.IDLE))
        t = stop - sr.IDLE
        healthy = min(n for _, _, n in _pieces(slots, t - PERIOD, t, True))
        return count, None, healthy

    def long_low(i, now):
        span = elastic.RESERVE_LOW_PERIODS
        if i + 1 < span:
            return False
        for j in range(i, i - span, -1):
            value = changes[j].visible(now - (rows[j][0] - sr.IDLE))[0] if j in changes else rows[j][1]
            if value is None or value >= elastic.SCALE_IN:
                return False
        return True

    events = set(ticks).union(extra)
    if fault:
        events.add(fault.at)
    for now in sorted(events):
        if fault and now == fault.at:
            # 단일 종료가 먼저 일어난다. 재배치가 진행 중이어도 단순 증감 정책의 쿨다운과 독립이다.
            failed = active[0 if retain else -1]
            failed.fault = fault
        if now not in ticks and now not in extra:
            continue
        orders = list(extra.get(now, ()))
        report_end = healthy = None
        if now in ticks:
            i = ticks[now]
            report_end = rows[i][0] - sr.IDLE
            observation = observe(i, now)
            count, _, healthy = observation
            if count is not None and count >= elastic.PAST_SCALE_OUT:
                orders.append(8)
            elif count is not None and 0 < count < elastic.SCALE_IN:
                prior = [observe(j, now) for j in range(i - 1, max(i - 3, -1), -1)]
                desired = target(policy, [observation, *prior])
                if desired is not None:
                    orders.append(desired)
            if long_low(i, now):
                orders.append(2)
        # 동시 동작은 더 큰 용량을 우선한다. 늦게 도착한 별도 명령은 쿨다운 뒤 다시 실행될 수 있다.
        selected = max(orders, default=None)
        before = len(active)
        outcome = "none"
        if selected is not None:
            if now < resume:
                outcome = "cooldown"
            elif selected == before:
                outcome = "unchanged"
            else:
                if selected < before:
                    for slot in active[selected:]:
                        slot.cut = now
                        slot.detach = now + deregister
                        slot.release = min(now + clock.drain, END)
                    del active[selected:]
                    resume = now + clock.drain + COOLDOWN
                    outcome = "shrink"
                else:
                    new = [_Slot(born=now, warm=now + clock.boot) for _ in range(selected - before)]
                    slots.extend(new)
                    active.extend(new)
                    resume = now + clock.boot + COOLDOWN
                    outcome = "expand"
                actions.append((now, selected))
        decisions.append(dict(at=now, sample_end=report_end, observed=healthy, orders=orders,
                              selected=selected, outcome=outcome, before=before, after=len(active),
                              ready_after=sum(slot.up(now) for slot in active),
                              fault_state=fault.state(now) if fault and failed in active else None))
    pieces = _pieces(slots, 0, END)
    below = sum(b - a for a, b, n in pieces if n < 2)
    charges = tuple((slot.born + sr.IDLE, slot.release + sr.IDLE) for slot in slots)
    return dict(actions=actions, decisions=decisions, healthy=pieces, terminal=len(active),
                min_healthy=min(n for _, _, n in pieces), below_two_s=below,
                zero_s=sum(b - a for a, b, n in pieces if n == 0), costs=_costs(charges))


def _range(values):
    return [min(values), max(values)] if values else None


def _safety(traces):
    below = [r["below_two_s"] for r in traces]
    return dict(min_healthy=_range([r["min_healthy"] for r in traces]),
                phases_below_two=sum(s > 0 for s in below), below_two_s=_range(below),
                mean_below_two_s=round(sum(below) / len(below), 2), worst_zero_s=max(r["zero_s"] for r in traces))


def _summarize(traces, drain):
    costs = [cost for row in traces for cost in row["costs"]]
    points = [score(cost) for cost in costs]
    first = [r["actions"][0] if r["actions"] else None for r in traces]
    release = [pair[0] + drain for pair in first if pair and pair[0] + drain < END]
    return dict(first_target=dict(Counter(str(v[1]) if v else "none" for v in first)),
                terminal=dict(Counter(str(r["terminal"]) for r in traces)),
                no_shrink=len(traces) - len(release), release_after_idle_s=_range(release),
                last_180s_usd_per_min=[round(x, 7) for x in _range(costs)],
                mean_usd_per_min=round(sum(costs) / len(costs), 7),
                sustainability_range=_range(points), mean_sustainability=round(sum(points) / len(points), 4),
                cooldown_conflicts=sum(any(d["outcome"] == "cooldown" and d["selected"] != d["before"]
                                           for d in row["decisions"]) for row in traces))


def _compare_termination(kept, removed, drain):
    result = _summarize(kept, drain)
    result.update(retained=_safety(kept), removed_first=_safety(removed))
    if any(a["actions"] != b["actions"] for a, b in zip(kept, removed, strict=True)):
        result["removed_first_billing"] = _summarize(removed, drain)
    return result


def sweep(policy, *, lag=60, drain=30, fault=None, changes=None, deregister=0):
    """60개 위상·15개 계량 시차를 모두 계산한다. 평균은 관측 확률을 뜻하지 않는다."""
    def runs(retain):
        return [trace(policy, clock=sr.Clock(phase=i, delay=lag, drain=drain), fault=fault,
                      changes=changes, retain=retain, deregister=deregister) for i in range(PERIOD)]

    kept = runs(True)
    return _compare_termination(kept, runs(False) if fault else kept, drain)


def comparison(**settings):
    results = {p: sweep(p, **settings) for p in POLICIES}
    for row in results.values():
        baseline = results[CURRENT]["mean_sustainability"]
        row["difference_from_current"] = round(row["mean_sustainability"] - baseline, 4)
    return results


def peak_faults(recovery):
    """최고 부하 300초의 10초 창마다 강제 종료를 넣고 시작 위상과 과금 시차를 전부 열거한다."""
    if type(recovery) is not int or recovery < 12:
        raise ValueError("대체 호스트 준비 시간은 모의 감지 시간 12초 이상이어야 합니다.")
    starts = range(sr.BEGIN["5"] - sr.IDLE, 0, 10)
    cases = [Fault(t, t + min(60, recovery - 10), t + recovery) for t in starts]
    # 각 위상 결과에서 큰 이벤트 목록을 제외하고 비교에 필요한 항목만 남긴다.
    def collect(policy, retain):
        for fault in cases:
            for phase in range(PERIOD):
                sample = trace(policy, clock=sr.Clock(phase=phase), fault=fault, retain=retain)
                del sample["healthy"]
                sample["decisions"] = [d for d in sample["decisions"] if d["outcome"] == "cooldown"]
                yield sample

    results = {p: _compare_termination(list(collect(p, True)), list(collect(p, False)), 30) for p in POLICIES}
    return dict(fault_starts=len(starts), phase_combinations=len(starts) * PERIOD,
                meter_combinations=len(starts) * PERIOD * sr.METER, recovery_s=recovery, policies=results)


def _examples():
    """동시 명령과 직렬 명령의 결과를 구분한다. pending은 전달 지연에 대한 인위적인 반례다."""
    recovering = Fault(-30, 0, 60)
    examples = {
        "recovered_but_cooling": dict(fault=recovering),
        "recovered_faster_release": dict(fault=recovering, clock=sr.Clock(drain=0)),
        "late_failure_after_last_sample": dict(fault=Fault(90, 150, 390)),
        "detached_immediately": dict(clock=sr.Clock(delay=0)),
        "detach_delayed_one_minute": dict(clock=sr.Clock(delay=0), deregister=60),
        "same_time_2_and_3": dict(pending=((120, 3),)),
        "same_time_2_and_8": dict(pending=((120, 8),)),
        "queued_3_in_cooldown": dict(pending=((209, 3),)),
        "queued_3_after_cooldown": dict(pending=((210, 3),)),
    }
    rows = {}
    for name, options in examples.items():
        result = trace(TIERS, **options)
        rows[name] = dict(actions=result["actions"], below_two_s=result["below_two_s"],
                          decision_samples=[d for d in result["decisions"]
                                            if 0 < d["at"] <= 240 and (d["sample_end"] is None or d["sample_end"] >= 0)])
    return rows


def report():
    checks = validate()
    cases = {
        "normal": {},
        "quick": dict(lag=0, drain=15),
        "slow": dict(lag=120, drain=60),
        "ready_at_boundary": dict(fault=Fault(-300, -180, 0)),
        "ready_after_60": dict(fault=Fault(-60, 0, 60)),
        "ready_after_120": dict(fault=Fault(-60, 0, 120)),
        "ready_after_240": dict(fault=Fault(-60, 60, 240)),
        "still_registering": dict(fault=Fault(-30, 300, 420)),
        "registered_not_ready": dict(fault=Fault(-30, 0, 420)),
        "failure_at_plus_90": dict(fault=Fault(90, 150, 390)),
        "failure_at_plus_210": dict(fault=Fault(210, 270, 510)),
    }
    # 지표 자체의 누락·왜곡은 장애로 실제 정상 대수가 바뀌는 모형과 별도로 다룬다.
    signals = {
        "healthy_6": demand.Reading(100, healthy=6),
        "healthy_missing": demand.Reading(100, healthy=None),
        "healthy_late": demand.Reading(100, health_delay=61),
        "unrouted_5xx": demand.Reading(100, errors=100),
        "unrouted_5xx_late": demand.Reading(100, errors=100, error_delay=61),
        "request_missing": demand.Reading(None),
    }
    cases.update({name: dict(changes={0: row, 1: row}) for name, row in signals.items()})
    cases["first_health_missing"] = dict(changes={0: demand.Reading(100, healthy=None)})
    costs = {str(n): (sr.GPU_HOURLY * n + sr.ALB_HOURLY) / 60 for n in (2, 3, 8)}
    tail = {n: dict(usd_per_min=round(cost, 7), sustainability=score(cost)) for n, cost in costs.items()}
    # 연속 저부하 20분의 장기 경보는 현행과 모든 대안에서 별도로 작동한다.
    low = [(PERIOD * i, 100) for i in range(1, checks["long_periods"] + 1)]
    bad = {t: demand.Reading(n, errors=100, healthy=0) for t, n in low}
    independent = demand.first_actions(low, bad)[demand.CURRENT]
    comparisons = {}
    for name, settings in cases.items():
        description = dict(lag_s=settings.get("lag", 60), drain_s=settings.get("drain", 30))
        if "fault" in settings:
            description["fault"] = asdict(settings["fault"])
        if "changes" in settings:
            description["override_by_minute"] = {str(i): asdict(row) for i, row in settings["changes"].items()}
        comparisons[name] = dict(assumptions=description, policies=comparison(**settings))
    return dict(mode="offline_idle_sensitivity", checked=checks, phases=PERIOD, meter_offsets=sr.METER,
                idle_seconds=END, scored_idle_seconds=WINDOW, full_window_costs=tail,
                survivors_if_current_and_stable={str(h): {str(k): bounds(h, k) for k in (2, 3)}
                                                  for h in range(9)},
                cases=comparisons, event_examples=_examples(), long_low_alarm_s=independent,
                peak_failure_grid={str(t): peak_faults(t) for t in (60, 180, 300, 420)},
                findings=[
                    "정상 상태에서 네 정책의 비용은 같다. 단일 종료로 정상 수가 7 이상인 동안 최소 7 조건도 현행과 같다.",
                    "최소 8 조건은 복구가 늦을 때 두 차례의 급감 신호를 모두 놓칠 수 있다. 3대를 남기는 안은 비용 손실 폭을 줄인다.",
                    "교체 호스트가 먼저 제외되면 현행도 정상 2대를 유지할 수 있다. 반대로 최근 관측 뒤 장애가 나면 어떤 조건도 정상 2대를 보장하지 못한다.",
                    "3대 목표는 재호출로 2대에서 되레 늘어날 수 있다. 현행 대비 점수 이득은 확인하지 못했고 일괄 교체 근거는 부족하다.",
                ],
                notes=[
                    "한가 구간 360초와 그중 마지막 180초에 적용한 지속가능성 점수만 계산한다. 공식 점수와 실측값은 없다.",
                    "지연·장애 시각은 가정이다. 분 경계 위상 60개와 15개 1초 단위 계량 시차에 같은 가중치를 준다.",
                    "최고 부하 표는 마지막 5분의 10초 창 시작마다 한 대를 종료하고 교체 완료까지 60·180·300·420초를 가정한다. 경보 60초·종료 30초다.",
                    "current, min7, min8은 정상 대수가 각각 2·7·8 이상일 때 2대로 줄인다. 마지막 정책은 7일 때 3대, 8 이상일 때 2대다.",
                    "잔여 하한은 8대와 정상 대상의 일대일 대응이 유지될 때만 성립한다. 실제 최소 지표는 ALB 노드별 과거 표본의 최솟값이다.",
                    "모의는 관찰 구간의 모든 변경점을 반영한다. 실제 표본 시차, 관측 누락, 태스크 중복, 가용 영역 차이를 복원하지 못한다.",
                    "등록된 대상도 준비 전까지 정상 수에서 뺀다. 등록 해제로 정상 수가 줄어도 비정상 수가 늘 필요는 없다.",
                    "장애 슬롯 잔류·우선 제거는 종료 순서의 극단이다. ASG는 영역 균형을 먼저 맞추고 최신 호스트를 우선 종료한다.",
                    "기본은 종료 명령 때 새 요청 제외, 30초 뒤 과금 해제, 그 뒤 60초 쿨다운이다. 교체 공백에도 같은 슬롯을 과금한다.",
                    "한 번 끝난 급감 판정은 복구 뒤 자동 재발령되지 않는다. 병행 동작은 더 큰 목표 대수를 우선하고 쿨다운 중 명령은 보류 없이 버린다.",
                    "명령 지연 반례는 인위적으로 추가한 사건이다. CloudWatch의 결측 재평가와 실제 ASG 동작 시각을 예측하지 않는다.",
                    "20분 저부하 경보는 정상 수와 오류를 보지 않는다. 한가 6분 동안 새로 20분을 채울 수 없다.",
                    "실제 100건/분에서 정상 대상 한 대의 처리량, 응답 정답률과 장애 회복 점수는 추론하지 않는다.",
                ])


if __name__ == "__main__":
    print(json.dumps(report(), ensure_ascii=False, allow_nan=False, indent=2))
