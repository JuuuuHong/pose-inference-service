"""송신자 15개의 시간차와 ALB 분산 방식이 8대의 대기열·거절·장애 피해에 미치는 영향을 계산한다."""
import argparse
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from heapq import heappop, heappush
from pathlib import Path

import yaml

from adaptive_frontier import STRATEGIES, AdaptivePool, Timing, measurements
from fleet_review import exclusion_window
from policy_kit import template_check as kit
from scaling_review import declared_images
from score_frontier import LOAD, SECOND, TICKS, Policy, Pool, Window, percentiles_ms

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "local/results/balance-review"
HOSTS, SENDERS = 8, 15
RR, LOR = "round_robin", "least_outstanding_requests"
SHAPES = ("spread", "independent", "together")
PROFILES = ("dual8", "fixed4", "reference")
# 각 길이는 15개 송신자의 한 주기 배수다. 저부하는 긴 표본을, 고부하는 짧은 표본을 쓴다.
SECONDS = {"1": 90, "2": 90, "3": 18, "4": 9, "5": 5}


@dataclass(frozen=True)
class Trial:
    stage: str
    profile: str = "dual8"
    shape: str = "spread"
    domains: int = 1
    slower_pct: int = 0
    reject_ms: int = 1
    failure_ms: int = 0
    fault: int | None = None
    exclude_s: int = 10
    seed: int = 233
    aligned: bool = False
    full_stage: bool = False
    reference_waiting: int = 1
    mixed: bool = False

    def __post_init__(self):
        if (self.stage not in LOAD or self.profile not in PROFILES or self.shape not in SHAPES
                or any(type(v) is not int for v in (self.domains, self.slower_pct, self.reject_ms,
                                                    self.failure_ms, self.exclude_s, self.seed))
                or type(self.aligned) is not bool or self.domains not in (1, 3) or not 0 <= self.slower_pct <= 30
                or type(self.mixed) is not bool or self.mixed and self.domains == 1
                or type(self.reference_waiting) is not int or self.reference_waiting not in (0, 1, 4)
                or self.reference_waiting != 1 and self.profile != "reference"
                or type(self.full_stage) is not bool or self.full_stage and self.stage not in ("2", "3")
                or self.full_stage and self.fault is not None and (self.stage != "3" or self.exclude_s != 10)
                or not 0 <= self.reject_ms <= 10 or not 0 <= self.failure_ms <= 10_000
                or self.fault is not None and (type(self.fault) is not int or not 0 <= self.fault < HOSTS)
                or not 5 <= self.exclude_s <= 12):
            raise ValueError("부하·추론·분산·장애 조건을 확인하세요.")


def arrivals(stage, shape, seconds, seed=233):
    """각 송신자는 같은 주기로 응답을 기다리지 않고 발송한다. 분산 방식과 무관한 일정이다."""
    step, rem = divmod(60 * SECOND, LOAD[stage][0])
    if rem or shape not in SHAPES or type(seconds) is not int or seconds < 1:
        raise ValueError("송신 간격·모양·길이를 확인하세요.")
    period = step * SENDERS
    rng = random.Random(seed)
    if shape == "spread":
        phases = [(i * step, i) for i in range(SENDERS)]
    elif shape == "together":
        phases = [(0, i) for i in range(SENDERS)]
    else:
        phases = sorted((rng.randrange(period), i) for i in range(SENDERS))
    end = seconds * SECOND
    remaining = (end + step - 1) // step
    for base in range(0, end, period):
        for offset, sender in phases:
            if not remaining:
                return
            # 마지막 불완전한 한 주기에서만 남은 요청을 구간 종료 직전까지 발송한다.
            yield min(base + offset, end - 1), sender
            remaining -= 1


class Routing:
    """각 ALB 노드는 자신이 보낸 미완료 요청만 관측한다고 가정한다. 실제 대상의 큐는 공유한다."""

    def __init__(self, algorithm, trial):
        if algorithm not in (RR, LOR):
            raise ValueError("분산 방식이 유효하지 않습니다.")
        self.lor = algorithm == LOR
        self.progress = [[0] * HOSTS for _ in range(trial.domains)]
        self.turn = [0 if trial.aligned else i * HOSTS // trial.domains for i in range(trial.domains)]
        self.pending = []

    def advance(self, now):
        while self.pending and self.pending[0][0] <= now:
            _, domain, host = heappop(self.pending)
            self.progress[domain][host] -= 1

    def choose(self, domain, excluded):
        # 동률이면 다음 대상부터 순환한다. 실제 동률 처리와 ALB 노드 간 상태 공유 방식은 미공개다.
        candidate = self.turn[domain]
        if candidate == excluded:
            candidate = (candidate + 1) % HOSTS
        if self.lor:
            active = self.progress[domain]
            best = active[candidate]
            if best:
                first = candidate
                for j in range(1, HOSTS):
                    i = (first + j) % HOSTS
                    if i != excluded and active[i] < best:
                        candidate, best = i, active[i]
                        if not best:
                            break
        self.turn[domain] = (candidate + 1) % HOSTS
        return candidate

    def hold(self, domain, host, now, ticks):
        # 거절 및 연결 실패가 관측되기 전까지 미결 요청으로 잡힌다는 가정을 바꿔 본다.
        if ticks:
            self.progress[domain][host] += 1
            heappush(self.pending, (now + ticks, domain, host))


@dataclass
class Source(Window):
    domain: int = 0
    segment: object = None


class Segment:
    def __init__(self, domains):
        self.sources = [Source(0, domain=i, segment=self) for i in range(domains)]
        self.routes = [0] * HOSTS
        self.accepted = [0] * HOSTS
        self.dead = 0
        self.wait_us = Counter()
        self.batches = Counter()

    def report(self):
        total = sum(s.sent for s in self.sources)
        correct = sum(s.checked_count() for s in self.sources)
        wrong = sum(s.wrong for s in self.sources)
        rejected = sum(s.rejected for s in self.sources)
        lost = sum(s.lost for s in self.sources)
        timeout = sum(s.timeout for s in self.sources)
        if (not total or total != sum(self.routes)
                or sum(self.accepted) + rejected + self.dead != total or lost < self.dead):
            raise ValueError("경로별 발송 수와 수락·거절·손실 집계가 일치하지 않습니다.")
        latencies = Counter()
        for source in self.sources:
            latencies.update(source.correct)
        return dict(sent=total, correct=correct, wrong=wrong, rejected=rejected, timeout=timeout,
                    lost_at_fault=lost - self.dead, sent_to_dead=self.dead,
                    success_pct=round(correct * 100 / total, 5),
                    rejected_pct=round(rejected * 100 / total, 5), dead_pct=round(self.dead * 100 / total, 5),
                    target_requests=self.routes, target_accepted=self.accepted,
                    queue_p95_ms=percentiles_ms(self.wait_us).get("p95_ms"),
                    p95_ms=percentiles_ms(latencies).get("p95_ms"), dispatches=dict(self.batches))


class Observation:
    """기존 Pool의 대기열·배치·오답 모델에 서버별 속도와 미결 요청 계수만 더한다."""

    def attach(self, router, trial):
        self.router = router
        self.host_id = {node: i for i, node in enumerate(self.nodes)}
        self.factors = [1] * 6 + [100 / (100 - trial.slower_pct)] * 2

    def _duration(self, node, now, size):
        # 발송 구간으로 귀속한다. 경계를 걸친 배치는 첫 요청의 구간에서 한 번만 센다.
        node.running[0][1].segment.batches[size] += 1
        for start, record in node.running:
            record.segment.wait_us[round((now - start) * 1000 / TICKS)] += 1
        return round(super()._duration(node, now, size) * self.factors[self.host_id[node]])

    def _complete(self, node):
        index = self.host_id[node]
        for _, record in node.running:
            self.router.progress[record.domain][index] -= 1
        super()._complete(node)

    def crash(self, host, at, hold):
        node = self.nodes[host]
        for _, record in node.running + node.waiting:
            self.router.progress[record.domain][host] -= 1
            self.router.hold(record.domain, host, at, hold)
        node.drop()


class Fixed(Observation, Pool):
    pass


class Adaptive(Observation, AdaptivePool):
    pass


@lru_cache(maxsize=1)
def pilot():
    path = ROOT / "local/measurements/l4-gcp-20261222.json"
    return measurements(json.loads(path.read_text(encoding="utf-8")))


def service(profile):
    if profile == "reference":
        # 공식 예제의 GPU당 120건/분 주석에 근거한 단건 500ms·대기 한 건 가정이다.
        return Fixed(Policy(batch=1), {1: 500}, {1: 0}, 1)
    data = pilot()
    if profile == "dual8":
        return Adaptive(data, STRATEGIES[profile], Timing())
    return Fixed(Policy(), data["ms"]["fp16"], data["wrong"]["fp16"], data["denominator"])


def simulate(trial, algorithm):
    router = Routing(algorithm, trial)
    pool = service(trial.profile)
    if trial.profile == "reference":
        pool.limit = 1 + trial.reference_waiting
    pool.attach(router, trial)
    if trial.fault is None:
        intervals = [("healthy", LOAD[trial.stage][1] if trial.full_stage else SECONDS[trial.stage])]
    else:
        intervals = [("before", 10), ("detecting", trial.exclude_s), ("excluded", 10)]
        if trial.full_stage:
            intervals.extend((f"after_{t}", 10) for t in range(30, LOAD[trial.stage][1], 10))
    parts = {name: Segment(trial.domains) for name, _ in intervals}
    # 연결 풀에서 요청마다 다른 ALB 노드가 선택되는 극단을 같은 난수열로 비교한다.
    connections = random.Random(100_000 + trial.seed)
    total_s = sum(t for _, t in intervals)
    flow = iter(arrivals(trial.stage, trial.shape, total_s, trial.seed))
    event = next(flow, None)
    end = 0
    for name, seconds in intervals:
        pool.advance(end)
        router.advance(end)
        if name == "detecting":
            pool.crash(trial.fault, end, trial.failure_ms * TICKS)
        down = trial.fault if name != "before" else None
        excluded = trial.fault if name not in ("before", "detecting") else None
        end += seconds * SECOND
        part = parts[name]
        while event is not None and event[0] < end:
            now, sender = event
            pool.advance(now)
            router.advance(now)
            domain = connections.randrange(trial.domains) if trial.mixed else sender % trial.domains
            host = router.choose(domain, excluded)
            part.routes[host] += 1
            source = part.sources[domain]
            source.sent += 1
            node = pool.nodes[host]
            if host == down:
                source.lost += 1
                part.dead += 1
                router.hold(domain, host, now, trial.failure_ms * TICKS)
            elif len(node.running) + len(node.waiting) >= pool.limit:
                source.rejected += 1
                if pool.track_rejected and node.running:
                    node.rejected = True
                router.hold(domain, host, now, trial.reject_ms * TICKS)
            else:
                router.progress[domain][host] += 1
                part.accepted[host] += 1
                pool._admit(node, now, source)
                if not node.running:
                    pool._collect(node, now)
            event = next(flow, None)
    pool.advance(end + 10 * SECOND)
    router.advance(end + 10 * SECOND)
    if event is not None or any(any(row) for row in router.progress) or router.pending:
        raise ValueError("완료되지 않은 요청이나 관측 상태가 남았습니다.")
    return {name: part.report() for name, part in parts.items()}


def paired(trial):
    """같은 송신 일정·장애·추론 지연에서 최소 미결 방식에서 순환 방식을 뺀 차이다."""
    rr, lor = simulate(trial, RR), simulate(trial, LOR)
    full = {}
    if trial.full_stage and trial.fault is not None:
        for key, windows in (("rr", rr), ("lor", lor)):
            counts = [(w["sent"], w["correct"]) for w in windows.values()]
            total = sum(sent for sent, _ in counts)
            correct = sum(ok for _, ok in counts)
            # 장애는 10초에 주입한다. 첫 창의 진행 중 손실은 단계 성공률에만 들어간다.
            bad = max((i * 10 for i, (sent, ok) in enumerate(counts) if i and 100 * ok < 99 * sent), default=0)
            full[key] = dict(sent=total, correct=correct, success_pct=round(100 * correct / total, 5),
                             last_bad_window_end_s=bad, recovery_censored=bad == (len(counts) - 1) * 10,
                             windows=counts)
            for name in list(windows):
                if name.startswith("after_"):
                    del windows[name]
    diff = {}
    for name, a in rr.items():
        b = lor[name]
        if a["sent"] != b["sent"]:
            raise ValueError("동일한 송신 일정을 비교해야 합니다.")
        diff[name] = dict(correct=b["correct"] - a["correct"],
                          success_pp=round(b["success_pct"] - a["success_pct"], 5),
                          rejected=b["rejected"] - a["rejected"],
                          sent_to_dead=b["sent_to_dead"] - a["sent_to_dead"],
                          p95_ms=round(b["p95_ms"] - a["p95_ms"], 3)
                          if b["p95_ms"] is not None and a["p95_ms"] is not None else None)
    return dict(trial=asdict(trial), rr=rr, lor=lor, lor_minus_rr=diff, full_fault=full)


def healthy():
    for stage in LOAD:
        for shape in SHAPES:
            for domains in (1, 3):
                for speed in (0, 10, 30):
                    yield Trial(stage, shape=shape, domains=domains, slower_pct=speed)
    for profile in ("reference", "fixed4"):
        for stage in ("2", "3", "5"):
            for shape in ("spread", "independent"):
                for domains in (1, 3):
                    for speed in (0, 30):
                        yield Trial(stage, profile, shape, domains, speed)


def fault():
    for stage in LOAD:
        for shape, domains in (("spread", 1), ("independent", 3)):
            for speed in (0, 30):
                for failure in (0, 1, 100, 10_000):
                    yield Trial(stage, shape=shape, domains=domains, slower_pct=speed, failure_ms=failure, fault=0)
    for profile in ("reference", "fixed4"):
        for stage in ("2", "3", "5"):
            for failure in (0, 10_000):
                yield Trial(stage, profile, "independent", 3, 30, failure_ms=failure, fault=0)


def sensitivity():
    for stage in ("3", "5"):
        for shape in SHAPES:
            t = Trial(stage, shape=shape, domains=3, slower_pct=30)
            for reject in (0, 1, 5):
                yield replace(t, reject_ms=reject, aligned=True)
        for seed in (11, 109, 233, 2026, 1207):
            yield Trial(stage, shape="independent", domains=3, seed=seed, slower_pct=30)
        for victim in (0, 7):
            for exclusion, failure in ((5, 0), (12, 10_000)):
                yield Trial(stage, shape="independent", domains=3, slower_pct=30,
                            fault=victim, exclude_s=exclusion, failure_ms=failure)
    for speed in (0, 10, 30):
        for failure in (0, 1, 5, 10, 20, 50, 100, 200, 1000, 10_000):
            yield Trial("3", slower_pct=speed, fault=0, failure_ms=failure)


def reference():
    for domains in (1, 3):
        for speed in (0, 10, 30):
            for pending in (0, 1, 4):
                for seed in (11, 109, 233, 493, 541, 1207, 2026):
                    yield Trial("2", "reference", "independent", domains, speed, seed=seed,
                                full_stage=True, reference_waiting=pending)


def full_fault():
    for profile in ("dual8", "fixed4"):
        for shape, domains in (("spread", 1), ("independent", 3)):
            for speed in (0, 10, 30):
                for failure in (0, 10_000):
                    yield Trial("3", profile, shape, domains, speed, failure_ms=failure, fault=0, full_stage=True)


def connections():
    for speed in (0, 10, 30):
        for seed in (11, 109, 233, 493, 541, 1207, 2026):
            yield Trial("2", "reference", "independent", 3, speed, seed=seed, full_stage=True, mixed=True)
            for mixed in (False, True):
                yield Trial("3", "dual8", "independent", 3, speed, seed=seed, mixed=mixed)
        for failure in (0, 10_000):
            yield Trial("3", "dual8", "independent", 3, speed, failure_ms=failure,
                        fault=0, full_stage=True, mixed=True)


def validate_template():
    results = {}
    doc = kit.load_template((ROOT / "exam/template.yaml").read_text(encoding="utf-8"))
    target = doc["Resources"]["Targets"]["Properties"]
    attrs = {a["Key"]: a for a in target["TargetGroupAttributes"]}
    routing = attrs["load_balancing.algorithm.type"]
    selected = routing["Value"]
    if (selected not in (LOR, RR) or target["Protocol"] != "HTTP"
            or attrs.get("stickiness.enabled", {}).get("Value") == "true"
            or attrs.get("slow_start.duration_seconds", {}).get("Value", "0") != "0"):
        raise ValueError("현재 대상 그룹의 프로토콜, 분산 방식과 고정 세션 여부를 확인하세요.")
    for algorithm in (LOR, RR):
        routing["Value"] = algorithm
        text = yaml.safe_dump(doc, allow_unicode=True, sort_keys=False)
        result = kit.check(text, declared_images())
        if (not result.ok or result.security_points != 10 or result.ops_points != 5 or result.gpu_max != HOSTS):
            raise ValueError(f"정적 검사 실패 {result.violations}")
        results[algorithm] = dict(security=result.security_points, ops=result.ops_points,
                                  gpu_max=result.gpu_max, max_hourly_usd=result.max_hourly_usd)
    return dict(active=selected, alternatives=results, exclusion=exclusion_window(target))


SUITES = dict(healthy=healthy, fault=fault, sensitivity=sensitivity, reference=reference,
              full_fault=full_fault, connections=connections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", nargs="+", choices=SUITES, default=list(SUITES))
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    details = dict(mode="local_simulation_only", template=validate_template(), pilot=pilot(),
                   sources=["https://docs.aws.amazon.com/elasticloadbalancing/latest/application/edit-target-group-attributes.html",
                            "https://docs.aws.amazon.com/elasticloadbalancing/latest/userguide/how-elastic-load-balancing-works.html",
                            "https://docs.aws.amazon.com/elasticloadbalancing/latest/application/target-group-health-checks.html",
                            "https://docs.aws.amazon.com/elasticloadbalancing/latest/application/load-balancer-troubleshooting.html"],
                   notes=[
                       "명세 9장 송신자 15개와 분당 요청 수, 연습 도구의 고정 주기 전송을 참조했다. 송신 시작 위상은 미공개다.",
                       "spread는 15개 송신자가 고르게 교차, independent는 각자 고정된 임의 위상, together는 모두 동시 발송한다.",
                       "대상은 항상 8대다. domains=1은 공통 미결 수를, 3은 송신자 5개씩 묶은 독립 관측 세 곳을 가정한다.",
                       "같은 송신자가 같은 ALB 노드를 쓴다고 가정해도 대상 서버 선택은 요청별이다. 동률은 순환 처리한다.",
                       "mixed가 참인 경우에는 여러 연결에서 매 요청마다 임의 ALB 노드에 도달한다. 실제 연결 수·지연을 모사하지는 않는다.",
                       "ALB의 실제 노드 수, 상태 공유, 연결 재사용, 동률 처리, 재시도 및 응답 인식 시간은 실측하지 않았다.",
                       "slower_pct는 6·7번 호스트의 처리율 감소율이다. 30이면 같은 배치 처리 시간은 기준의 1/0.7배다.",
                       "reference는 예제의 GPU당 120건/분을 500ms·단건 대기로 가정했다. 대기 0·1·4건을 비교하며 실제 값은 미확인이다.",
                       "fixed4는 L4 FP16, dual8은 저부하 FP32·고부하 FP16으로 전환한다. 오답은 측정 빈도로 균등 분산한다.",
                       "reject_ms와 failure_ms는 포화 거절과 장애 연결이 미결 수에서 빠질 때까지의 가상 지연이다. 재전송하지 않는다.",
                       "각 실험은 준비를 마친 빈 대기열에서 시작한다. 짧은 장애 실험은 10초 후 호스트를 잃고 제외 직후 10초까지 관측한다.",
                       "full_stage는 2단계 540초 또는 3단계 300초를 재생한다. full_fault는 10초 시점 한 대 장애 후 교체 없이 유지한다.",
                       "마지막 불완전한 송신자 주기에서 예정량이 남으면 구간 안에서 마지막 틱까지 보낸다. 단계가 끝날 때까지 복구 미확인은 따로 표시한다.",
                       "lost_at_fault는 종료 당시 미완료 요청을 발송 시각에 귀속한다. sent_to_dead는 종료 후 제외 전 새로 라우팅된 요청이다.",
                       "p95_ms는 정답 추론 지연이고 queue_p95_ms는 처리 시작에 도달한 요청의 대기 시간이다. 네트워크는 포함하지 않는다.",
                       "송신 위상에 따라 짧은 장애 구간의 발송 수가 달라진다. 분산 방식 간 비교는 같은 일정만 쓴다.",
                       "실제 시험 전체 점수, AWS 실측 및 예측 확률을 나타내지 않는다.",
                   ])
    for suite in args.suite:
        rows = [paired(t) for t in SUITES[suite]()]
        path = DEST / f"{suite}.json"
        path.write_text(json.dumps(dict(details, cases=rows), ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                        encoding="utf-8")
        print(f"{path.relative_to(ROOT)} {len(rows)}쌍", flush=True)


if __name__ == "__main__":
    main()
