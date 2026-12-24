"""검증한 단일 L4 표본으로 동시 요청 수를 이용한 일시적인 혼잡 완화를 모의한다."""
import argparse
from collections import deque
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import random
from itertools import product

import arrival_review as arrival
import balance_review as balance
import fleet_review
import request_rate


SECOND, MS = arrival.SECOND, arrival.MS
ROOT = Path(__file__).resolve().parent / "results/goal"
MODES = {
    "current": "현재 도착률 규칙, 최대 미완료 8개",
    "extra": "현재 도착률 규칙, 최대 미완료 12개",
    "burst": "짧은 창의 혼잡 규칙, 최대 8개",
    "batch": "지속 혼잡이거나 이번 배치가 4장일 때만 빠른 경로, 최대 8개",
    "pressure": "지속 혼잡이거나 4장 배치 중 가장 오래된 요청이 80ms 이상 밀렸으면 빠른 경로, 최대 8개",
    "guard": "짧은 창의 혼잡 규칙, 평시 12개·혼잡 시 8개까지 수락",
    "reserve": "guard와 같은 수락, 평시 4장 배치 뒤 준비·대기 요청이 지정 수(기본 2개) 이상이면 이 배치만 빠른 경로",
}
NOTES = (
    "모의 결과다. 서로 다른 직렬 L4 실행에서 검증한 시간과 오답률을 조합했다. AWS 또는 실제 전환 측정값이 아니다.",
    "실시간 판단에는 각 서버가 직접 받은 시각, 배치 크기, 준비·대기·실행 중 요청 수만 쓴다. "
    "current·extra는 기존 10건/200ms 규칙이다. 그 외는 짧은 창 또는 24건/250ms로 진입하고 "
    "퇴장은 마지막 폭주 후 500ms 이상이면서 최근 500ms 16건 이하인 첫 도착 때다. 거절 요청도 횟수에 포함한다.",
    "평시 FP32 시간은 T6 배치 완료 간격의 추정치다. 준비 시간은 두 경로에서 같게 두고 T8 빠른 경로는 "
    "크기별 직렬 워커 평균 표본을 복원 추출한다. 빠른 경로에서 판정 50개 미만인 크기는 전체 관측 오답률을 쓴다.",
    "오답은 판정당 독립 베르누이 표본이다. 관측 0건은 실제 무오류를 보장하지 않는다. "
    "예약 공간을 회수할 때 이미 수락한 요청은 완료시킨다. 새 배치의 경로만 바꾼다.",
    "분배는 템플릿의 최소 미완료 요청 방식이다. 동률은 순환하고 관측 영역이 여러 개면 "
    "송신자별 담당 영역에서만 미완료 수를 센다. 실제 ALB의 동률·관측 범위·장애 반영 시각은 모른다.",
    "1·2단계는 각 30초만 모의하고 3단계에서는 지정 시점에 1대를 중지했다가 복귀시킨다. "
    "seven은 제외 완료 뒤 첫 온전한 창부터 복귀 전까지다. 종료 서버행은 과부하 거절에 포함하지 않는다.",
    "3단계의 10초 성공률은 발송 시각에 귀속한다. 종료 시 유실과 제외 전 종료 서버행을 따로 센다. "
    "최종 99% 미만 창 종료를 복구 시간으로 보고 마지막 창까지 미달이면 이후는 알 수 없다.",
    "4·5단계는 정상 8대에 10초씩 연속 발송한 모의다. p95는 정답 지연이다. "
    "작업 시간과 배치 구성 고정 시 분배 개선만으로 얻는 처리량의 조건부 상한은 모든 워커 유휴 시간을 제거한 경우다. "
    "워커 점유율은 경로 전환 시간까지 포함하며 GPU 사용률과는 다르다.",
    "T8 신호 재생은 응답 완료 시각에서 요청 지연을 뺀 클라이언트 송신 시각을 사용한다. 반올림 오차는 1µs 이내다. "
    "급증은 3단계 2초 선부하 후 곧바로 해당 단계로 전환하며 최초 500ms의 8대별 신호와 첫 고속 배치를 구분한다. "
    "고속 시작은 새 단계 요청이 하나 이상 포함된 배치의 전환 지연을 더한 시각이다.",
)


@dataclass(frozen=True)
class Case:
    seed: int = 233
    shape: str = "independent"
    domains: int = 1
    failure_ms: int = 100
    exclude_s: int = 10
    onset_s: int = 60
    replace_s: int = 120
    seconds: int = 300
    slowdown: float = 1.
    switch_ms: float = 2.
    enter_count: int = 11
    enter_ms: int = 75
    relief_pending: int = 2

    def __post_init__(self):
        if (self.shape not in arrival.SHAPES or not 0 <= self.switch_ms <= 100 or not .5 <= self.slowdown <= 2
                or type(self.enter_count) is not int or not 2 <= self.enter_count <= 24
                or type(self.enter_ms) is not int or not 1 <= self.enter_ms <= 250
                or type(self.relief_pending) is not int or not 1 <= self.relief_pending <= 8
                or any(type(x) is not int or x < 10 or x % 10 for x in (self.seconds, self.onset_s, self.replace_s))
                or self.onset_s + 20 > self.seconds or self.replace_s < self.exclude_s):
            raise ValueError("도착·전환·장애 구간 조건이 잘못됐습니다.")
        self.trial()

    def trial(self):
        return balance.Trial("3", seed=self.seed, domains=self.domains, fault=0,
                             failure_ms=self.failure_ms, exclude_s=self.exclude_s)


class Slice(balance.Segment):
    def __init__(self, domains):
        super().__init__(domains)
        self.fast = self.switched = self.relief = self.borrowed = self.started = 0


class Gate:
    """정수 시각으로 짧은 폭주와 지속 혼잡을 구분한다. 현재 요청까지 포함하는 열린 왼쪽 경계다."""

    def __init__(self, count, ms, backup=True):
        if type(count) is not int or not 2 <= count <= 24 or type(ms) is not int or not 1 <= ms <= 250:
            raise ValueError("도착 횟수와 시간 창을 확인하세요.")
        self.count, self.span, self.backup = count, ms * MS, backup
        self.recent = deque(maxlen=24)
        self.last = None
        self.busy = False

    def arrival(self, now):
        times = self.recent
        if type(now) is not int or now < 0 or times and times[-1] > now:
            raise ValueError("도착 시각은 0부터 단조 증가해야 합니다.")
        times.append(now)
        burst = len(times) >= self.count and times[-self.count] > now - self.span
        if burst or self.backup and len(times) == 24 and times[0] > now - 250*MS:
            self.last = now
            self.busy = True
        elif (self.busy and self.last <= now - 500*MS
              and (len(times) <= 16 or times[-17] <= now - 500*MS)):
            self.busy = False
        return self.busy


class Switch:
    """기존 기준은 서비스와 같은 모듈을 호출하고, 대안은 재생 가능한 정수 시간 규칙을 쓴다."""

    def __init__(self, strategy, case):
        self.rate = request_rate.Routes("normal", "busy") if strategy in ("current", "extra") else None
        self.gate = None if self.rate else Gate(case.enter_count, case.enter_ms)
        self.relief_pending = case.relief_pending
        self.last_fast = False

    def arrival(self, now):
        if self.rate:
            return self.rate.arrival(now / SECOND) == "busy"
        return self.gate.arrival(now)

    def choose(self, now, size, active, age, strategy):
        if self.rate:
            fast = sustained = self.rate.choose(size) == "busy"
            self.rate.complete(size, 0)
        else:
            sustained = self.gate.busy
            rescue = (strategy == "batch" or strategy == "pressure" and age >= 80*MS
                      or strategy == "reserve" and active >= size + self.relief_pending)
            fast = sustained or (size == 4 and rescue)
        switched = self.last_fast != fast
        self.last_fast = fast
        return fast, switched, fast and not sustained


class Pool(arrival.Pool):
    """기존 도착·준비·배치·장애 처리를 그대로 쓰면서 실제 배치 시작 때 경로를 고른다."""

    def __init__(self, normal, busy, case, strategy):
        if normal.maximum != 4 or busy.maximum != 4 or strategy not in MODES:
            raise ValueError("두 경로 모두 최대 4장인 정책이 필요합니다.")
        if (set(busy.samples) != {1, 2, 3, 4} or busy.errors.keys() != busy.samples.keys()
                or any(not times or any(not 0 < v * case.slowdown < 9500 for v in times)
                       for times in busy.samples.values())
                or any(not 0 <= w <= n or not n for w, n in busy.errors.values())):
            raise ValueError("빠른 경로의 시간 또는 오답 표본이 유효하지 않습니다.")
        trial = case.trial()
        super().__init__(normal, trial, balance.Routing(balance.LOR, trial), 1, 0, case.slowdown)
        self.mode = strategy
        self.case = case
        self.busy_samples = {n: [max(1, round(ms * MS * case.slowdown)) for ms in samples]
                             for n, samples in busy.samples.items()}
        pooled = tuple(sum(pair[i] for pair in busy.errors.values()) for i in range(2))
        self.busy_rates = {n: pair if pair[1] >= 50 else pooled for n, pair in busy.errors.items()}
        self.fast_rng = random.Random(case.seed + 700001)
        self.errors_rng = random.Random(case.seed + 800001)
        self.switch = [Switch(strategy, case) for _ in self.nodes]
        self.triggered, self.fast_at = {}, {}
        self.ramp_start = 0
        self.penalty = round(case.switch_ms * MS)
        self.intervals = []

    def send(self, part, domain, now, host, down):
        if host != down:
            signal = self.switch[host]
            congested = signal.arrival(now)
            if congested:
                self.triggered.setdefault(host, now)
            # 혼잡 시 입장 한도만 낮춘다. 처리 중인 배치를 취소하지 않는다.
            reserve = self.mode in ("guard", "reserve") and not congested
            self.limit = 12 if self.mode == "extra" or reserve else 8
            node = self.nodes[host]
            part.borrowed += int(8 <= len(node.running)+len(node.waiting) < self.limit)
        super().send(part, domain, now, host, down)

    def _duration(self, node, now, size):
        host = self.host_id[node]
        age = now - node.running[0][0]
        fast, changed, relief = self.switch[host].choose(now, size, size+len(node.waiting), age, self.mode)
        for _, request in node.running:
            request.segment.started += 1
            request.segment.fast += int(fast)
            request.segment.relief += int(relief)
        part = node.running[0][1].segment
        part.switched += int(changed)
        if fast:
            # 급증 전 요청만 든 배치는 새 요청을 처리한 것으로 세지 않는다. 준비 순서는 선입선출이다.
            if node.running[-1][0] >= self.ramp_start:
                self.fast_at.setdefault(host, now + self.penalty * int(changed))
            self.times[size] = self.fast_rng.choice(self.busy_samples[size])
            ticks = balance.Observation._duration(self, node, now, size)
        else:
            ticks = super()._duration(node, now, size)
        ticks += self.penalty * int(changed)
        self.intervals.append((now, now+ticks, host))
        return ticks

    def _wrong(self, node, size):
        rates = self.busy_rates if self.switch[self.host_id[node]].last_fast else self.rates
        wrong, total = rates[size]
        return wrong > 0 and self.errors_rng.random() * total < wrong

    def crash(self, host, at, hold):
        super().crash(host, at, hold)
        self.switch[host] = Switch(self.mode, self.case)


def _events(stage, duration, case):
    seed = case.seed if stage == "3" else case.seed + int(stage)*10000
    if stage == "3":
        yield from arrival.schedule(duration, case.shape, seed)
    elif case.shape != "iid":
        yield from balance.arrivals(stage, case.shape, duration, seed)
    else:
        rng = random.Random(seed)
        n = (duration * balance.LOAD[stage][0] + 59) // 60
        yield from sorted((rng.randrange(duration*SECOND), rng.randrange(balance.SENDERS)) for _ in range(n))


def _summary(parts):
    # 초당 요청이 적은 1단계에서는 무작위 발송의 10초 창 하나가 비어 있을 수 있다.
    row = arrival._summary([p for p in parts if any(p.routes)], 4)
    routes = [sum(p.routes[i] for p in parts) for i in range(8)]
    row.update(routes=routes, fast_started=sum(p.fast for p in parts), relief_started=sum(p.relief for p in parts),
               extra_admissions=sum(p.borrowed for p in parts), switches=sum(p.switched for p in parts))
    row["missing"] = row["sent"] - row["correct"]
    started = sum(p.started for p in parts)
    row["busy_share"] = row["fast_started"] / started if started else None
    return row


def _simulate(pool, stages, case):
    """10초 단위로 보내되 ALB의 대상 제외는 정확한 초에 발생한다. 응답은 창을 넘어도 기다린다."""
    router = pool.router
    buckets, offsets, clock = {}, {}, 0
    for stage, duration in stages:
        offsets[stage] = clock
        parts = buckets[stage] = [Slice(case.domains) for _ in range(duration//10)]
        fault = clock + case.onset_s * SECOND if stage == "3" else None
        crashed = False
        for delay, sender in _events(stage, duration, case):
            now = clock + delay
            if fault is not None and now >= fault and not crashed:
                pool.advance(fault)
                router.advance(fault)
                pool.crash(0, fault, pool.failure)
                crashed = True
            pool.advance(now)
            router.advance(now)
            down = 0 if crashed and now < fault + case.replace_s * SECOND else None
            excluded = down if down is not None and now >= fault + case.exclude_s * SECOND else None
            domain = sender % case.domains
            host = router.choose(domain, excluded)
            part = parts[delay // (10*SECOND)]
            pool.send(part, domain, now, host, down)
        clock += duration * SECOND
        if sum(sum(p.routes) for p in parts) != (duration * balance.LOAD[stage][0] + 59)//60:
            raise ValueError("예약한 구간의 발송 수가 다릅니다.")
    pool.advance(clock + 10*SECOND)
    router.advance(clock + 10*SECOND)
    if any(arrival._pending(pool)) or any(any(r) for r in router.progress) or router.pending:
        raise ValueError("회수하지 못한 요청이 있습니다.")
    return buckets, offsets


def simulate(normal, busy, case, strategy, *, include_high=True):
    pool = Pool(normal, busy, case, strategy)
    buckets, _ = _simulate(pool, (("1", 30), ("2", 30), ("3", case.seconds)), case)
    rows = {k: _summary(parts) for k, parts in buckets.items()}
    i = case.onset_s // 10
    parts = buckets["3"]
    windows = []
    for n, part in enumerate(parts[i:], 1):
        row = _summary([part])
        windows.append(dict(end_s=n*10, **{k: row[k] for k in ("sent", "correct", "wrong", "rejected",
                            "lost_at_fault", "sent_to_dead", "fast_started", "extra_admissions", "routes")}))
    bad = [w["end_s"] for w in windows if 100*w["correct"] < 99*w["sent"]]
    last = max(bad, default=0)
    rows["3"].update(windows=windows, last_bad_s=last, censored=last == case.seconds-case.onset_s,
                     recovery_points_if_stage_3=0 if last == case.seconds-case.onset_s else 8*max(0, 1-last/300))
    first = (case.exclude_s + 9)//10
    seven = parts[i+first:i+case.replace_s//10]
    if seven:
        steady = _summary(seven)
        steady["max_to_mean"] = max(steady["routes"][1:])*7/steady["sent"]
        rows["3"]["seven"] = steady
    if include_high:
        # 4·5단계의 건강한 여덟 대 비교는 3단계 장애 복구 여부에 영향받지 않게 별도로 시작한다.
        pool = Pool(normal, busy, case, strategy)
        buckets, offsets = _simulate(pool, (("4", 10), ("5", 10)), case)
        for stage, start in offsets.items():
            occupied = sum(max(0, min(end, start+10*SECOND)-max(begin, start))
                           for begin, end, _ in pool.intervals)
            fraction = occupied / (80 * SECOND)
            if not 0 < fraction <= 1:
                raise ValueError("정상 8대의 워커 실행 시간 범위가 잘못됐습니다.")
            row = rows[stage] = _summary(buckets[stage])
            row["worker_occupancy"] = fraction
            row["ideal_routing_gain_pct"] = 100*(1/fraction - 1)
            row["correct_rps"] = row["correct"]/10
            row["required_judged_factor"] = row["sent"] / (row["correct"] + row["wrong"]) if row["correct"] + row["wrong"] else None
    return dict(strategy=strategy, case=asdict(case), stages=rows)


def sent_us(data):
    """T8 arrival_us는 클라이언트 응답 완료 시각이다. 송신 시각의 반올림 오차는 최대 1µs다."""
    return sorted(max(0, arrival_us - round(r[2] * 1000))
                  for arrival_us, r in zip(data["arrival_us"], data["records"], strict=True))


def replay(times_us, count=11, ms=75, *, backup=True):
    """송신 시각만 보고 규칙을 재생한다. 서버 도착·배치 실행 시각의 실측은 아니다."""
    gate = Gate(count, ms, backup)
    first, entries, active = None, 0, 0
    for us in times_us:
        before = gate.busy
        if gate.arrival(us * (MS//1000)):
            active += 1
            if not before:
                entries += 1
                if first is None:
                    first = us/1000
    return dict(sent=len(times_us), first_trigger_ms=first, entered=entries, busy_arrivals=active)


def read_stamps(folder, state, tag):
    suite, validator = arrival.trials.protocol("flow")
    tasks = suite.tasks()
    paths, _, _ = arrival.trials.groups(tasks)[tag]
    result = {}
    for stage, key in paths.items():
        raw = arrival.trials.projection.read_record(folder, key + ".json.gz")
        arrival.trials.focus.validate_record(raw, key, tasks[key], state, suite)
        validator(raw)
        result[stage] = sent_us(raw["data"])
    return result


def ramp(normal, busy, case, strategy, stage, *, warm_s=2):
    """3단계 직후에 도착률이 급증하면 첫 번째 빠른 배치가 언제 실행될 수 있는지 측정한다."""
    if stage not in ("4", "5") or type(warm_s) is not int or not 0 <= warm_s <= 30:
        raise ValueError("4·5단계 시작과 직전 모의 시간을 지정하세요.")
    pool = Pool(normal, busy, case, strategy)
    router = pool.router
    part = Slice(case.domains)

    def feed(now, sender):
        pool.advance(now)
        router.advance(now)
        domain = sender % case.domains
        pool.send(part, domain, now, router.choose(domain, None), None)

    if warm_s:
        for now, sender in _events("3", warm_s, case):
            feed(now, sender)
    start = warm_s * SECOND
    pool.advance(start)
    pool.ramp_start = start
    pool.triggered.clear()
    pool.fast_at.clear()
    for delay, sender in _events(stage, 1, case):
        if delay >= SECOND // 2:
            break
        feed(start + delay, sender)
    pool.advance(start + SECOND//2)
    lag = {k: [round((t-start)/MS, 3) for t in times.values() if t <= start + SECOND//2]
           for k, times in (("signal", pool.triggered), ("first_fast", pool.fast_at))}
    pool.advance(start+11*SECOND)
    router.advance(start+11*SECOND)
    if any(arrival._pending(pool)) or any(any(r) for r in router.progress):
        raise ValueError("급증 모의 요청이 남았습니다.")
    part.report()
    return {k: dict(hosts=len(values), missing_at_500ms=8-len(values), worst_ms=max(values, default=None),
                    within_100ms=sum(v <= 100 for v in values), within_200ms=sum(v <= 200 for v in values))
            for k, values in lag.items()}


def load(root=ROOT, tag="flow-four-main"):
    if tag not in ("flow-four-main", "flow-head-main"):
        raise ValueError("최대 4장인 T8 직렬 엔진만 사용할 수 있습니다.")
    norm, n, ni = arrival.collect(root/"bundles/kernels1/pilot", root/"gce/l4trial6/out", "search-float-main")
    folder = root/"gce/l4trial8/out"
    busy, b, bi = arrival.collect(root/"bundles/flow2/pilot", folder, tag)
    stamps = read_stamps(folder, b["state"], tag)
    actual = {k: b["stages"][k]["sections"][0] for k in ("high", "peak")}
    return norm, busy, stamps, dict(normal_tag=n["tag"], busy_tag=b["tag"], measured=actual,
                                   normal_estimate=ni, busy_estimate=bi)


def ceiling(measured):
    """실측한 단일 서버를 8대 복제했을 때 전수 판정을 위해 필요한 장당 시간을 계산한다."""
    result = {}
    for stage, label in (("4", "high"), ("5", "peak")):
        data = measured[label]
        rps = balance.LOAD[stage][0] / 60
        judged = data["correct"] + data["wrong"]
        # 209·750 RPS의 10초 측정 원본만 사용한다.
        if (data["sent"] != {"4": 2090, "5": 7500}[stage] or not 0 < judged <= data["sent"]
                or min(data["correct"], data["wrong"]) < 0):
            raise ValueError("고부하·최고 부하 10초 측정이 필요합니다.")
        result[stage] = dict(target_rps=rps, projected_judged_rps=8*judged/10,
                             projected_correct_rps=8*data["correct"]/10,
                             required_judged_factor=rps/(8*judged/10),
                             full_batch_budget_ms=4*1000*8/rps)
    return result


def compare(normal, busy, cases, strategies, *, include_high=True, ramp_only=False):
    seen = set()
    for case in cases:
        for strategy in strategies:
            key = (strategy, case if strategy == "reserve" else replace(case, relief_pending=2))
            if key in seen:
                continue
            seen.add(key)
            result = (dict(strategy=strategy, case=asdict(case)) if ramp_only
                      else simulate(normal, busy, case, strategy, include_high=include_high))
            result["ramp"] = {stage: ramp(normal, busy, case, strategy, stage) for stage in ("4", "5")}
            yield result


def ramp_summary(results):
    """신호가 없거나 500ms 안에 실행하지 못한 서버도 분모 여덟 대에 남긴다."""
    groups = {}
    for row in results:
        policy, case = row["strategy"], row["case"]
        relief = case["relief_pending"] if policy == "reserve" else None
        for stage, data in row["ramp"].items():
            key = policy, relief, case["slowdown"], stage
            item = groups.setdefault(key, dict(strategy=policy, relief_pending=relief, slowdown=case["slowdown"],
                                               stage=stage, total=0))
            item["total"] += 8
            for label, numbers in data.items():
                group = item.setdefault(label, dict(within_100ms=0, within_200ms=0, missing_at_500ms=0, worst_ms=None))
                for k in ("within_100ms", "within_200ms", "missing_at_500ms"):
                    group[k] += numbers[k]
                if numbers["worst_ms"] is not None:
                    group["worst_ms"] = max(group["worst_ms"] or 0, numbers["worst_ms"])
    return list(groups.values())


def brief(result):
    yield from result["notes"]
    settings = result["simulations"][0]["case"]
    yield (f"짧은 창 {settings['enter_count']}건/{settings['enter_ms']}ms, 전환 {settings['switch_ms']}ms, "
           f"장애 응답 {settings['failure_ms']}ms, 제외 {settings['exclude_s']}초, 복귀 {settings['replace_s']}초")
    for key, stats in result["ceiling"].items():
        yield (f"{key}단계 8대 환산 판정 {stats['projected_judged_rps']:.1f}장/s, "
               f"필요 배수 {stats['required_judged_factor']:.2f}, 4장당 한계 {stats['full_batch_budget_ms']:.2f}ms")
    for stage, signal in result["replayed"].items():
        first = "없음" if signal["first_trigger_ms"] is None else f"{signal['first_trigger_ms']}ms"
        yield f"T8 {stage} 송신 시각 재생 진입 {signal['entered']}회, 첫 신호 {first}"
    for name, text in result["strategies"].items():
        yield f"{name} {text}"
    yield "급증 조건(정책·구제 대기 수·소요 배수·단계) | 신호/첫 고속 실행 순으로 100ms·200ms 이내/전체, 500ms 미관측, 관측 최대 ms"
    for item in result["ramp_summary"]:
        key = f"{item['strategy']} {item['relief_pending'] or '-'} {item['slowdown']} {item['stage']}"
        values = [f"{s['within_100ms']}·{s['within_200ms']}/{item['total']}, {s['missing_at_500ms']}, "
                  f"{s['worst_ms'] if s['worst_ms'] is not None else '-'}"
                  for s in (item["signal"], item["first_fast"])]
        yield " | ".join([key, *values])
    if "stages" not in result["simulations"][0]:
        return
    yield ("모의 조건(분포·영역·시드·소요 배수·정책·구제 대기 수) | 1·2단계 미정답 | "
           "3단계 오답/거절/장애대상행/장애유실/마지막 미달 종료초 | 7대 p95 ms/최대분배÷평균 | "
           "4·5단계 200ms 안에 첫 고속 실행한 대수와 시작 최대 ms | 4·5단계 초당 정답/분배 개선 상한 %")
    for row in result["simulations"]:
        case = row["case"]
        stage = row["stages"]["3"]
        phases = stage.get("seven", {})
        ramp_data = [r["first_fast"] for r in row["ramp"].values()]
        held = case["relief_pending"] if row["strategy"] == "reserve" else "-"
        cells = [" ".join(str(case[k]) for k in ("shape", "domains", "seed", "slowdown")) + f" {row['strategy']} {held}",
                 "/".join(str(row["stages"][k]["missing"]) for k in ("1", "2")),
                 "/".join(str(stage[k]) for k in ("wrong", "rejected", "sent_to_dead", "lost_at_fault", "last_bad_s")),
                 f"{phases.get('p95_ms')}/{round(phases.get('max_to_mean',0),3)}",
                 " ".join(f"{v['within_200ms']}/8 {v['worst_ms']}" for v in ramp_data),
                 " ".join(f"{v['correct_rps']:.1f}/{v['ideal_routing_gain_pct']:.2f}"
                          for k, v in row["stages"].items() if k in ("4", "5")) or "생략"]
        yield " | ".join(cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--busy", choices=("flow-four-main", "flow-head-main"), default="flow-four-main")
    parser.add_argument("--shape", nargs="+", choices=arrival.SHAPES, default=["iid"])
    parser.add_argument("--domains", nargs="+", type=int, choices=(1, 3), default=[1, 3])
    parser.add_argument("--seed", nargs="+", type=int, default=[233])
    parser.add_argument("--factor", nargs="+", type=float, default=[1.])
    parser.add_argument("--exclude-s", type=int, default=10)
    parser.add_argument("--replace-s", type=int, default=120)
    parser.add_argument("--failure-ms", type=int, default=100)
    parser.add_argument("--switch-ms", type=float, default=2.)
    parser.add_argument("--enter-count", type=int, default=11)
    parser.add_argument("--enter-ms", type=int, default=75)
    parser.add_argument("--relief-pending", nargs="+", type=int, choices=range(1, 9), default=[2])
    parser.add_argument("--strategies", nargs="+", choices=tuple(MODES), default=["current", "guard", "reserve"])
    parser.add_argument("--skip-high", action="store_true", help="4·5단계 10초 부하 생략, 급증 검사는 유지")
    parser.add_argument("--ramp-only", action="store_true", help="각 급증 직전 2초와 직후 500ms만 모의한다.")
    parser.add_argument("--brief", action="store_true")
    args = parser.parse_args()
    cases = [Case(seed, shape, domains, args.failure_ms, args.exclude_s, replace_s=args.replace_s, slowdown=factor,
                  switch_ms=args.switch_ms, enter_count=args.enter_count, enter_ms=args.enter_ms, relief_pending=pending)
             for shape, domains, seed, factor, pending in product(args.shape, args.domains, args.seed,
                                                                 args.factor, args.relief_pending)]
    normal, busy, stamps, evidence = load(args.root, args.busy)
    # exam/template.yaml의 상태 확인 간격 5초·제한 2초·연속 실패 2회. 경로·계정은 읽지 않는다.
    interval = fleet_review.exclusion_window(dict(HealthCheckIntervalSeconds=5, HealthCheckTimeoutSeconds=2,
                                                 UnhealthyThresholdCount=2))
    result = dict(notes=NOTES, measured_input=evidence, strategies={k: MODES[k] for k in args.strategies},
                  exclusion_interval_s=interval, ceiling=ceiling(evidence["measured"]),
                  replayed={k: replay(v, args.enter_count, args.enter_ms) for k, v in stamps.items()},
                  simulations=list(compare(normal, busy, cases, args.strategies, include_high=not args.skip_high,
                                           ramp_only=args.ramp_only)))
    result["ramp_summary"] = ramp_summary(result["simulations"])
    if args.brief:
        print("\n".join(brief(result)))
    else:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
