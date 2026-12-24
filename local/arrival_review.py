"""검증한 단일 L4의 배치 표본을 이용해 3단계 8대→7대의 대기열과 분배를 모의한다."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
import json
import math
from pathlib import Path
import random
from statistics import mean, median

import balance_review as balance
import fleet_trials as trials
import l4_batch_errors
from simulate_batches import interpolate


SECOND, MS = balance.SECOND, balance.TICKS
ROUTES = ("rr", "random", "least")
SHAPES = (*balance.SHAPES, "iid")
NOTES = (
    "measured는 검증한 단일 L4 루프백 결과다. inferred와 simulated는 로컬 추정이다. AWS 측정값이나 시험 점수가 아니다.",
    "measured의 직접 모델·디코딩 시간은 완전한 배치 기준이다. HTTP의 client_by_batch_ms는 대기 포함 200 응답 지연이다.",
    "T6·T7은 HTTP 왕복 시간과 배치 크기만 있다. 크기별로 예정 시각+왕복 시간을 정렬해 n개씩 묶고 "
    "완료 시각 중앙값의 차이를 쓴다. 실발송 지연·배치 식별자가 없어 순서와 작업 시간 모두 근사다.",
    "전후 배치의 완료 시각 폭이 각 10ms 이내이고 마지막 예정 발송+장당 직접 디코딩 시간까지 이전 완료보다 "
    "빠르면 대기 중이던 배치로 본다. T8 직렬은 계측한 크기별 워커 평균으로 대체한다.",
    "준비 시간은 장당 직접 디코딩과 21 RPS 단건 중앙값에서 단건 작업 중앙값을 뺀 값 중 큰 값이다. "
    "준비가 겹친다고 가정하며 클라이언트와 전송·디코딩의 실제 분해는 불가능하다.",
    "독립 부하로만 추정하며 연속 21→24→21 RPS는 검증용이다. 배치별 관측 오답 비율을 균등하게 누적한다. "
    "표본이 비면 작업 시간은 인접 크기의 선형 보간, 오답률은 전체 HTTP 판정 비율을 쓴다.",
    "spread는 균등, independent는 송신자 15개의 시작 위상만 무작위, together는 동시 발송, "
    "iid는 총량을 유지한 무작위 시각이다. least는 미완료 최소 서버를 고르고 동률이면 순환한다.",
    "요청은 발송 시각에 귀속한다. 서버 하나가 사라질 때 처리·대기·준비 중 작업은 유실되고 제외 전까지 "
    "해당 서버로 간 요청은 별도 집계한다. 장애 시점과 ALB 관측 범위·실패 응답 시간은 가정이다.",
    "기본은 300초 중 150초에 0번 서버 종료, 10초 후 제외, 장애 응답 100ms, 거절 응답 1ms다. "
    "서버 복구는 생략한다. first_seven은 seven의 첫 10초다. 99% 미만인 마지막 10초 구간의 종료를 표시한다.",
    "크기별 작업 시간은 복원 추출한다. 연속된 지연 간의 상관관계는 유지되지 않는다. "
    "factor는 작업 시간의 배수다. queue는 실행 외 추가 배치 수다. "
    "fill_ms 0은 단독 즉시 처리·동시 요청 2ms, 양수는 단독에도 적용하는 고정 채움 대기다. "
    "정답 지연과 배치 시작까지의 지연은 각각 응답 완료와 배치 실행 시작까지 밀리초로 센다.",
    "관측 오답이 없어도 미지의 요청에서 모두 정답이라는 의미는 아니다. 특히 소표본에서 신뢰가 낮다.",
)


@dataclass
class Profile:
    maximum: int
    prep_ms: float
    samples: dict
    errors: dict


def _stats(values):
    return dict(count=len(values), mean_ms=mean(values), min_ms=min(values), max_ms=max(values),
                **trials.judge.scorer._percentiles(values))


def _batches(task, data, decode_ms):
    """개별 요청의 왕복 시간을 배치 연산 시간으로 중복 합산하지 않는다."""
    by_size = defaultdict(list)
    for i, (r, n) in enumerate(zip(data["records"], data["request_batches"], strict=True)):
        if n:
            start = i * 1000 / task["rps"]
            by_size[n].append((start + r[2], start))
    batches = []
    for n, rows in by_size.items():
        if len(rows) != n * data["batches"][str(n)]:
            raise ValueError("요청별 크기와 실제 배치 횟수가 일치하지 않습니다.")
        rows.sort()
        for i in range(0, len(rows), n):
            group = rows[i:i+n]
            batches.append((median(x for x, _ in group), max(t for _, t in group), n,
                            group[-1][0] - group[0][0]))
    batches.sort()
    for prev, (end, last, n, span) in zip(batches, batches[1:]):
        if max(span, prev[3]) <= 10 and last + decode_ms <= prev[0] < end:
            yield n, end - prev[0]


def _fit(direct, samples, singles, errors, worker_means):
    maximum, decode = direct["batch"], direct["decode_ms_per_image"]
    counts = {n: len(samples[n]) for n in range(1, maximum + 1)}
    how = {n: "worker_mean" if worker_means else "completion_gap" for n in counts}
    if not samples[1]:
        if not singles:
            raise ValueError("단건 시간을 추정할 관측 표본이 없습니다.")
        samples[1].append(median(singles) - decode)
        how[1] = "single_minus_decode"
    if not samples[maximum]:
        samples[maximum].append(direct["model_ms_per_image"] * maximum)
        how[maximum] = "direct"
    curve = interpolate({n: median(v) for n, v in samples.items() if v})
    prep = max(decode, median(singles) - curve[1] if singles else 0)
    pooled = tuple(sum(pair[i] for pair in errors.values()) for i in range(2))
    if not pooled[1] or prep <= 0 or any(not math.isfinite(x) or x <= 0 for row in samples.values() for x in row):
        raise ValueError("디코딩 또는 오답률 추정 표본이 없습니다.")
    stats, probabilities = {}, {}
    for n in sorted(counts):
        if not samples[n]:
            samples[n].append(curve[n])
            how[n] = "linear"
        wrong, judged = errors[n]
        probabilities[n] = (wrong, judged) if judged else pooled
        stats[n] = dict(source=how[n], samples=counts[n], median_ms=curve[n], mean_ms=mean(samples[n]),
                        min_ms=min(samples[n]), max_ms=max(samples[n]), wrong=wrong, judged=judged,
                        error_rate=probabilities[n][0] / probabilities[n][1])
    return Profile(maximum, prep, dict(samples), probabilities), dict(prep_ms=prep, by_size=stats)


def collect(package, folder, tag):
    """선택한 직렬 정책의 직접·독립 6구간·연속 원본을 같은 환경에서 다시 검증한다."""
    judge, projection = trials.judge, trials.projection
    manifest = judge.bundle.verify(package)
    if manifest.get("suite") not in ("kernels", "peaks", "flow"):
        raise ValueError("T6, T7 또는 T8 패키지를 지정하세요.")
    suite, validator = trials.protocol(manifest["suite"])
    state = suite.identity(manifest, False)
    if projection.read_record(folder, "state.gz") != state:
        raise ValueError("패키지와 실행 원본이 다릅니다.")
    tasks = suite.tasks()
    groups = trials.groups(tasks)
    if tag not in groups:
        raise ValueError("선택한 후보가 측정 계획에 없습니다.")
    http, final, _ = groups[tag]
    policy = tasks[http["transition"]]["policy"]
    if policy["two_stage"] or policy["queue"] != 1 or policy["overload_wait_ms"] or policy["admission_ms"]:
        raise ValueError("기준 대기열 하나를 둔 직렬 main 정책만 비교합니다.")
    answers, tol = judge.bundle.answers()
    samples, errors, singles = defaultdict(list), defaultdict(lambda: [0, 0]), []
    measured = dict(tag=tag, state=state, policy=policy, stages={})
    signature = None
    worker_means = suite.SUITE == "flow"
    for stage, key in {"direct": final, **http}.items():
        record = projection.read_record(folder, key + ".json.gz")
        task, data = tasks[key], record["data"]
        trials.focus.validate_record(record, key, task, state, suite)
        if (trials.fingerprint(task) != trials.fingerprint(record["task"])
                or trials.fingerprint(record["config"]) != trials.fingerprint(suite.configurations()[task["name"]])):
            raise ValueError("실행한 설정이 계획과 다릅니다.")
        validator(record)
        current = trials.fingerprint([record["runtime"], record["observed"]["placement"]])
        if signature is not None and signature != current:
            raise ValueError("실행 환경 또는 엔진 구성이 다릅니다.")
        signature = current
        row, _ = judge.score(task, data, answers, tol)
        if stage == "direct":
            fields = ("n", "batch", "correct", "wrong", "timeouts", "decode_ms_per_image",
                      "model_ms_per_image", "images_per_second")
            direct = measured["direct"] = {k: row[k] for k in fields}
            complete = row["n"] // row["batch"]
            direct["model_batch_ms"] = _stats(data["model_ms"][:complete])
            direct["decode_batch_ms"] = _stats(data["decode_ms"][:complete])
            distances = judge.l4_errors.distances(data["predictions"], answers)
            continue
        if (not math.isfinite(data["elapsed_s"])
                or data["elapsed_s"] < sum(s["seconds"] for s in projection.sections(task))
                or any((r[1] != 200 or n == 0) and (r[1] != 503 or n != 0)
                       for r, n in zip(data["records"], data["request_batches"], strict=True))):
            raise ValueError("완료한 배치와 200·503 응답만으로 재구성할 수 없습니다.")
        if task["kind"] == "http":
            projection.duration(task, data)
        parts = row.get("stages", [row])
        metrics = ("stage", "sent", "correct", "wrong", "http_503", "p50_ms", "p95_ms", "p99_ms")
        clients = defaultdict(list)
        for r, n in zip(data["records"], data["request_batches"], strict=True):
            if n:
                clients[n].append(r[2])
        measured["stages"][stage] = dict(sections=[{k: p[k] for k in metrics} for p in parts],
                                         batches=data["batches"], max_send_lag_ms=data["max_send_lag_ms"],
                                         client_by_batch_ms={n: _stats(v) for n, v in clients.items()})
        if any(p["timeouts"] or p["bad_format"] for p in parts):
            raise ValueError("시간 초과·형식 오류를 모델 오답으로 간주할 수 없습니다.")
        if stage == "transition":
            continue
        by_size = l4_batch_errors.summarize(data, distances, answers, tol)["judged_by_batch"]
        for n, c in by_size.items():
            pair = errors[int(n)]
            pair[0] += c["new_wrong"] + c["both_wrong"]
            pair[1] += sum(c.values())
        if stage in ("normal", "return"):
            singles.extend(clients[1])
        if worker_means:
            for n, group in data["step_times"]["model"]["model"].items():
                samples[int(n)].extend([group["operations"]["total"]["mean_ms"]] * group["count"])
        else:
            for n, ms in _batches(task, data, direct["decode_ms_per_image"]):
                samples[n].append(ms)
    reported = [p for key, r in measured["stages"].items() if key != "transition" for p in r["sections"]]
    if (sum(pair[0] for pair in errors.values()) != sum(p["wrong"] for p in reported)
            or sum(pair[1] for pair in errors.values()) != sum(p["correct"] + p["wrong"] for p in reported)):
        raise ValueError("배치별 재판정과 원본의 정답·오답 집계가 다릅니다.")
    profile, inferred = _fit(direct, samples, singles, errors, worker_means)
    return profile, measured, inferred


class Pool(balance.Fixed):
    """기존 미완료 요청 계수와 장애 손실 처리를 유지하고 준비·시간 표본·오답률만 교체한다."""

    def __init__(self, profile, trial, router, queue, fill_ms, factor):
        size = profile.maximum
        if (type(queue) is not int or not 0 <= queue <= 3 or type(fill_ms) is not int or not 0 <= fill_ms <= 50
                or not .5 <= factor <= 2 or not 0 < profile.prep_ms < 9500
                or any(not 0 < v * factor < 9500 for costs in profile.samples.values() for v in costs)
                or profile.errors.keys() != profile.samples.keys() or set(profile.errors) != set(range(1, size+1))
                or any(not 0 <= a <= b or b < 1 for a, b in profile.errors.values())):
            raise ValueError("대기열·대기 시간·처리 시간·오답률을 확인하세요.")
        super().__init__(balance.Policy(batch=size), {k: median(v) for k, v in profile.samples.items()},
                         dict.fromkeys(profile.samples, 0), 1)
        self.attach(router, trial)
        self.failure = trial.failure_ms * MS
        self.limit = (1 + queue) * size
        self.prep = max(1, round(profile.prep_ms * MS))
        self.fill_ms = fill_ms
        self.samples = {n: [max(1, round(v * factor * MS)) for v in costs] for n, costs in profile.samples.items()}
        self.rng = {n: random.Random(100003 * trial.seed + n) for n in self.samples}
        self.rates = profile.errors
        self.phase = {n: total // 2 for n, (_, total) in self.rates.items()}

    def _wrong(self, node, size):
        numerator, denominator = self.rates[size]
        self.phase[size] += numerator
        if self.phase[size] < denominator:
            return False
        self.phase[size] -= denominator
        return True

    def _duration(self, node, now, size):
        self.times[size] = self.rng[size].choice(self.samples[size])
        return super()._duration(node, now, size)

    def _collect(self, node, now):
        # 준비 중에도 입장 슬롯과 ALB의 미완료 요청 수를 점유한다. 준비 순서는 보존한다.
        if not node.waiting:
            node.event = math.inf
            return
        first = node.waiting[0][0] + self.prep
        if first > now:
            node.event = first
            return
        if now - node.waiting[0][0] >= 9500 * MS:
            raise ValueError("대기 중 만료가 발생해 이 짧은 대기열 모형으로 분석할 수 없습니다.")
        ready = 1
        while ready < min(len(node.waiting), self.policy.batch) and node.waiting[ready][0] + self.prep <= now:
            ready += 1
        # 기본은 단독 요청을 즉시 처리하고, 준비 중인 요청이 있거나 둘 이상 모이면 2ms를 기다린다.
        wait = self.fill_ms or (self.policy.wait_ms if len(node.waiting) > 1 else 0)
        deadline = first + wait * MS
        if ready < self.policy.batch and now < deadline:
            next_ready = node.waiting[ready][0] + self.prep if ready < len(node.waiting) else math.inf
            node.event = min(next_ready, deadline)
            return
        node.running, node.waiting = node.waiting[:ready], node.waiting[ready:]
        self.batches[ready] += 1
        node.busy_until = node.event = now + self._duration(node, now, ready)

    def send(self, part, domain, now, host, down):
        source = part.sources[domain]
        part.routes[host] += 1
        source.sent += 1
        node = self.nodes[host]
        if host == down:
            source.lost += 1
            part.dead += 1
            self.router.hold(domain, host, now, self.failure)
        elif len(node.running) + len(node.waiting) >= self.limit:
            source.rejected += 1
            self.router.hold(domain, host, now, MS)
        else:
            self.router.progress[domain][host] += 1
            part.accepted[host] += 1
            self._admit(node, now, source)
            if not node.running:
                self._collect(node, now)


def _summary(parts, batch):
    counts = Counter()
    latency, batches, prep_wait = Counter(), Counter(), Counter()
    for part in parts:
        counters = part.report()
        counts.update({k: counters[k] for k in ("sent", "correct", "wrong", "rejected", "timeout",
                                                "lost_at_fault", "sent_to_dead")})
        for source in part.sources:
            latency.update(source.correct)
        prep_wait.update(part.wait_us)
        batches.update(part.batches)
    dispatched = sum(n*c for n, c in batches.items())
    judged = counts["correct"] + counts["wrong"]
    return dict(counts, model_error_rate=counts["wrong"]/judged if judged else None,
                rejected_rate=counts["rejected"]/counts["sent"],
                correct_rate=counts["correct"]/counts["sent"],
                batches=dict(batches), fill=dispatched/(sum(batches.values())*batch) if dispatched else None,
                arrival_to_dispatch_p95_ms=balance.percentiles_ms(prep_wait).get("p95_ms"),
                **balance.percentiles_ms(latency))


def schedule(seconds, shape, seed):
    if shape != "iid":
        yield from balance.arrivals("3", shape, seconds, seed)
        return
    rng = random.Random(seed)
    n = math.ceil(seconds * balance.LOAD["3"][0] / 60)
    yield from sorted((rng.randrange(seconds*SECOND), rng.randrange(balance.SENDERS)) for _ in range(n))


def _pending(pool):
    return [len(node.running) + len(node.waiting) for node in pool.nodes]


def _run(profile, events, trial, route, queue, fill_ms, factor, *, transition=False):
    router = balance.Routing(balance.LOR if route == "least" else balance.RR, trial)
    pool = Pool(profile, trial, router, queue, fill_ms, factor)
    rng = random.Random(trial.seed + 100000)
    parts, pending = [], {}
    it = iter(events)
    event = next(it, None)
    for i in range(trial.seconds // 10):
        start = i * 10
        pool.advance(start * SECOND)
        router.advance(start * SECOND)
        down = trial.fault if start >= trial.onset else None
        excluded = down if start >= trial.onset + trial.exclude_s else None
        if transition or start in (trial.onset, trial.onset + trial.exclude_s):
            pending[start] = _pending(pool)
        if down is not None and start == trial.onset:
            pool.crash(down, start * SECOND, pool.failure)
        part = balance.Segment(trial.domains)
        parts.append(part)
        while event is not None and event[0] < (start+10) * SECOND:
            now, sender = event
            pool.advance(now)
            router.advance(now)
            domain = sender % trial.domains
            if transition:
                host = 0
            elif route == "random":
                host = rng.randrange(balance.HOSTS - int(excluded is not None))
                if excluded is not None and host >= excluded:
                    host += 1
            else:
                host = router.choose(domain, excluded)
            pool.send(part, domain, now, host, down)
            event = next(it, None)
    end = (trial.seconds + 10) * SECOND
    pool.advance(end)
    router.advance(end)
    if event is not None or any(_pending(pool)) or any(any(r) for r in router.progress) or router.pending:
        raise ValueError("구간 종료 후 미완료 요청이 남았습니다.")
    return parts, pending


@dataclass(frozen=True)
class Scenario(balance.Trial):
    seconds: int = 300
    onset: int = 150


def simulate(profile, *, route="least", shape="spread", queue=1, fill_ms=0, factor=1., seed=233,
             seconds=300, onset=150, domains=1, failure_ms=100):
    """기본 50,000건 중 150초에 한 대를 잃고 10초 뒤부터 해당 대상에 새 요청을 보내지 않는다."""
    if (route not in ROUTES or shape not in SHAPES or type(seconds) is not int or seconds % 10
            or type(onset) is not int or onset % 10 or not 10 <= onset <= seconds-20):
        raise ValueError("도착·분배 방식과 10초 구간 경계를 확인하세요.")
    trial = Scenario("3", domains=domains, fault=0, seed=seed, failure_ms=failure_ms, seconds=seconds, onset=onset)
    parts, pending = _run(profile, schedule(seconds, shape, seed), trial, route, queue, fill_ms, factor)
    i = onset//10
    phases = {"eight": parts[:i], "detecting": [parts[i]], "first_seven": [parts[i+1]], "seven": parts[i+1:]}
    result = {key: _summary(values, profile.maximum) for key, values in phases.items()}
    total = _summary(parts, profile.maximum)
    if total["sent"] != math.ceil(seconds * 10000/60) or pending[onset][0] != total["lost_at_fault"]:
        raise ValueError("전체 발송 수 또는 장애 시점 손실 집계가 다릅니다.")
    windows = [(sum(source.sent for source in p.sources), sum(source.checked_count() for source in p.sources))
               for p in parts[i:]]
    last = max((10*k for k, (sent, ok) in enumerate(windows, 1) if 100*ok < 99*sent), default=0)
    return dict(route=route, shape=shape, queue=queue, fill_ms=fill_ms, factor=factor, seed=seed,
                seconds=seconds, onset=onset, domains=domains, failure_ms=failure_ms,
                pending=pending, total=total, phases=result, last_bad_window_end_s=last,
                below_99_pct_s=[10*k for k, (sent, ok) in enumerate(windows, 1) if 100*ok < 99*sent],
                recovery_censored=last == seconds-onset)


def replay(profile, seed=233):
    """보류한 단일 서버 전환의 예정 발송을 그대로 사용한다. 이전 구간 작업을 지우지 않는다."""
    events = ((i*10*SECOND + round(j * SECOND / rps), 0)
              for i, rps in enumerate((21, 24, 21)) for j in range(10*rps))
    trial = Scenario("3", seed=seed, seconds=30)
    parts, pending = _run(profile, events, trial, "rr", 1, 0, 1., transition=True)
    return dict(pending=pending, sections=[_summary([p], profile.maximum) for p in parts])


def brief(result):
    actual = result["measured"]
    yield from NOTES
    d = actual["direct"]
    yield (f"{actual['tag']} L4 직접 측정 {d['correct']}/{d['n']} 정답, {d['images_per_second']:.2f}장/s, "
           f"{d['batch']}장 모델 p50/p95 {d['model_batch_ms']['p50_ms']:.2f}/{d['model_batch_ms']['p95_ms']:.2f}ms. "
           f"모의 준비 시간 {result['inferred']['prep_ms']:.2f}ms")
    for n, r in result["inferred"]["by_size"].items():
        yield (f"{n}장 {r['source']} {r['samples']}표본, 모의 작업 중앙값 {r['median_ms']:.2f}ms, "
               f"독립 부하 실측 오답/판정 {r['wrong']}/{r['judged']}")
    yield "단일 서버 전환 대조 (오답/거절/정답 p95 ms)"
    for row in result["holdout"]:
        for a, b in zip(actual["stages"]["transition"]["sections"], row["sections"], strict=True):
            yield (f"  {a['stage']} 실측 {a['wrong']}/{a['http_503']}/{a['p95_ms']} "
                   f"모의(seed={row['seed']}) {b['wrong']}/{b['rejected']}/{b.get('p95_ms')}")
    yield ("모의 조건(도착 분배 시드 큐 채움ms 배수 관측범위수 장애ms) | "
           "8대·7대(각각 오답/거절/정답 p95 ms/채움%) | 장애유실/종료서버행/마지막 99% 미만 창 종료초")
    for row in result["simulated"]:
        opts = ("shape", "route", "seed", "queue", "fill_ms", "factor", "domains", "failure_ms")
        cells = [" ".join(str(row[k]) for k in opts)]
        for phase in ("eight", "seven"):
            p = row["phases"][phase]
            fill = f"{100*p['fill']:.1f}" if p["fill"] is not None else "?"
            cells.append(f"{p['wrong']}/{p['rejected']}/{p.get('p95_ms')}/{fill}")
        total = row["total"]
        cells.append(f"{total['lost_at_fault']}/{total['sent_to_dead']}/{row['last_bad_window_end_s']}")
        yield " | ".join(cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="예시 local/results/goal/bundles/kernels1/pilot")
    parser.add_argument("folder", type=Path, help="예시 local/results/goal/gce/l4trial6/out")
    parser.add_argument("--tag", default="search-float-main")
    parser.add_argument("--route", choices=ROUTES, nargs="+", default=ROUTES)
    parser.add_argument("--shape", choices=SHAPES, nargs="+", default=SHAPES)
    parser.add_argument("--queue", type=int, choices=range(4), nargs="+", default=[1])
    parser.add_argument("--fill-ms", type=int, nargs="+", default=[0])
    parser.add_argument("--factor", type=float, nargs="+", default=[1.])
    parser.add_argument("--seed", type=int, nargs="+", default=[233])
    parser.add_argument("--domains", choices=(1, 3), type=int, nargs="+", default=[1])
    parser.add_argument("--failure-ms", type=int, nargs="+", default=[100])
    parser.add_argument("--onset", type=int, default=150)
    parser.add_argument("--brief", action="store_true")
    args = parser.parse_args()
    profile, measured, inferred = collect(args.package, args.folder, args.tag)
    holdout = [dict(seed=seed, **replay(profile, seed)) for seed in args.seed]
    options = ("shape", "route", "seed", "queue", "fill_ms", "factor", "domains", "failure_ms")
    cases = product(*(getattr(args, k) for k in options))
    simulated = [simulate(profile, onset=args.onset, **dict(zip(options, values))) for values in cases]
    result = dict(notes=NOTES, measured=measured, inferred=inferred, holdout=holdout, simulated=simulated)
    if args.brief:
        print("\n".join(brief(result)))
    else:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
