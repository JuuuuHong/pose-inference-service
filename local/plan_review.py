"""기존 L4 기록으로 35~45분 사용 창 안의 최초 한 번, 최대 1,800초 측정을 모의한다."""
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from itertools import permutations
from pathlib import Path

import adaptive_frontier as af
import l4_plan as plan
import l4_sweep as sweep
import score_frontier as sf
from simulate_batches import interpolate


ROOT = Path(__file__).resolve().parent
PILOT = ROOT / "measurements/l4-gcp-20261222.json"
OUT = ROOT / "results/plan-review"
RESPONSE_LIMIT = 10
SUITES = ("full", "native", *(s for s in plan.SUITES if s != "full"))
WINDOWS = (35, 40, 45)


@dataclass(frozen=True)
class Assumptions:
    name: str = "기준"
    curve: str = "mean"
    variant_latency: float = 1
    setup_factor: float = 1
    child_s: float = 2
    checkpoint_s: float = .02
    per_prediction_s: float = .0002
    response_s: float = .001
    recovery_s: float = 0


CASES = (
    Assumptions("준비·저장비 제외", setup_factor=0, child_s=0, checkpoint_s=0,
                per_prediction_s=0, response_s=0),
    Assumptions("낙관", variant_latency=.75, setup_factor=.5),
    Assumptions(),
    Assumptions("준비 지연", setup_factor=1.5, child_s=4, recovery_s=5),
    Assumptions("복합 지연", curve="p95", variant_latency=1.15, setup_factor=2, child_s=5,
                checkpoint_s=.05, per_prediction_s=.0004, response_s=.005, recovery_s=10),
)


@dataclass(frozen=True)
class Job:
    key: str
    task: dict
    setup: float
    work: float
    save: float
    batch_s: float = 0
    last_batch_s: float = 0
    rejected: int = 0

    @property
    def demand(self):
        return self.setup + self.work + self.save


def pilot_summary(raw):
    elapsed = sum(row["seconds"] for row in raw["results"])
    groups = len({(r["profile"], r["precision"]) for r in raw["results"]})
    return dict(device=raw["runtime"]["device_name"], seconds=raw["seconds"], rows=len(raw["results"]),
                images_per_row=raw["results"][0]["n"], groups=groups, timed_s=elapsed,
                residual_per_group_s=(raw["seconds"] - elapsed) / groups,
                direct_ms=af.measurements(raw)["ms"])


def batches(task, times):
    """각 장을 한 번씩 처리하며 마지막 부분 배치는 실제 크기의 지연을 쓴다."""
    n, size = task["n"], task["batch"]
    full, rest = divmod(n, size)
    delay = times[size] / 1000
    tail = times[rest] / 1000 if rest else 0
    return full * delay + tail, delay, tail or delay


def arrival_bound(rate, seconds, capacity, first_ms):
    """발송 즉시 서버에 도착하고 별도 대기열이 없을 때 무거절을 위한 필요조건."""
    n = int(rate * seconds)
    last = (n - 1) / rate
    early = min(n, math.ceil(rate * first_ms / 1000))
    return dict(sent=n, last_send_s=last, capacity=capacity,
                min_rps_by_timeout=n / (last + RESPONSE_LIMIT),
                min_rps_by_last_send=max(0, n - capacity) / last,
                first_completion_limit_ms=1000 * capacity / rate,
                first_ms=first_ms, rejects_before_first=max(0, early - capacity))


def latency_curve(measured, factor, padded=False):
    """고정 엔진에서만 모델 배치를 네 장으로 채운다. JPEG는 원래 사진만 디코딩한다."""
    times = measured["ms"]["fp16"]
    if padded:
        decode = measured["fp16_batch4_decode_ms"]
        full = times[plan.ORT_BATCH]
        times = {n: full - (plan.ORT_BATCH - n) * decode for n in range(1, plan.ORT_BATCH + 1)}
    return {n: v * factor for n, v in times.items()}


def http_estimator(measured):
    """시간 계산에만 사용하는 한 대의 모형. 전환 구간 안에서는 배처를 유지한다."""
    @lru_cache(None)
    def estimate(schedule, adaptive, batch, queue, wait, factor, padded):
        if adaptive:
            pool = af.AdaptivePool(measured, af.STRATEGIES["adaptive8"], af.Timing())
        else:
            policy = sf.Policy(batch=batch, queue=queue, overload_wait_ms=wait)
            times = latency_curve(measured, factor, padded)
            pool = sf.Pool(policy, times, dict.fromkeys(times, 0), 1)
        elapsed, windows = 0, []
        # 한 대에만 발송한다. 각 구간의 첫 시각은 원점 기준으로 따로 정한다.
        for rate, duration in schedule:
            record = sf.Window(rate * duration)
            pool.block(record, elapsed * sf.SECOND, round(sf.SECOND / rate),
                       ready=1, down=False, excluded=False, fast=False)
            windows.append(record)
            elapsed += duration
        pool.advance((elapsed + RESPONSE_LIMIT) * sf.SECOND)
        total = sum(w.sent for w in windows)
        rejected = sum(w.rejected for w in windows)
        predictions = sum(w.checked_count() + w.wrong for w in windows)
        assert total == rejected + predictions + sum(w.timeout for w in windows)
        return pool.nodes[0].busy_until / sf.SECOND, predictions, rejected
    return estimate


def build_groups(raw, assumptions):
    """새 세션의 execute 순서대로 시간을 산정한다. 프로세스나 네트워크를 시작하지 않는다."""
    measured = af.measurements(raw, assumptions.curve)
    group_s = pilot_summary(raw)["residual_per_group_s"]
    http = http_estimator(measured)
    groups = defaultdict(list)

    def add(name, maximum=None):
        core = name in plan.variants()
        group = "core" if core else name
        baseline = name in (plan.CONTROL, "fp32", plan.ADAPTIVE)
        padded = name.endswith("-fixed")
        factor = 1 if baseline else assumptions.variant_latency
        if core or name == plan.ADAPTIVE:
            setup = group_s * (2 if name == plan.ADAPTIVE else 1)
        else:
            # 빈 작업의 상대 가중치를 미실측 엔진 준비 시간의 초 단위 가정으로만 사용한다.
            setup = sweep.workload(name, [], False)[1]
        tasks = plan.tasks(name, maximum) if maximum else plan.isolated_tasks(name)
        for i, (key, task) in enumerate(tasks):
            batch_s = last_s = rejected = 0
            if task["kind"] in ("http", "transition"):
                p = task["policy"]
                schedule = (plan.TRANSITION if task["kind"] == "transition"
                            else ((task["rps"], task["seconds"]),))
                busy, count, rejected = http(schedule, name == plan.ADAPTIVE, p["batch"], p["queue"],
                                             p["overload_wait_ms"], factor, padded)
                last = sweep.last_send(task)
                work = min(last + RESPONSE_LIMIT, max(last, busy) + assumptions.response_s)
            else:
                fp32 = name == "fp32" or task.get("low_load")
                times = interpolate(measured["ms"]["fp32"] if fp32 else latency_curve(measured, factor, padded))
                work, batch_s, last_s = batches(task, times)
                count = task["n"]
            save = assumptions.checkpoint_s + assumptions.per_prediction_s * count
            init = 0 if i else setup * assumptions.setup_factor
            groups[group].append(Job(key, task, init, work, save, batch_s, last_s, rejected))

    add(plan.CONTROL)
    add(plan.CONTROL, 4)
    for name in plan.variants():
        if name != plan.CONTROL:
            add(name)
    screens = {j.key: j.work for j in groups["core"] if j.task["kind"] == "screen"}
    for name, batch in plan.shortlist(screens):
        add(name, batch)
    # 전체 계획은 기존 엔진 네 개다. 최고점 요약 두 개는 선택 계획에서만 등장한다.
    for name in dict.fromkeys(n for suite in plan.SUITES for n in plan.experiments(True, suite)):
        add(name)
    return dict(groups)


def structure(jobs):
    """검사 종류가 확보된 정책 수만 센다. 정답·발송 지연·배포 가능 여부는 판정하지 않는다."""
    checks, stages, transitions = set(), defaultdict(set), set()
    for job in jobs:
        t = job.task
        key = t["name"], t["batch"]
        if t["kind"] == "validation" and t["n"] == plan.COUNT:
            checks.add(key)
        elif t["kind"] in ("http", "transition"):
            policy = key, tuple(sorted(t["policy"].items()))
            if t["kind"] == "http":
                stages[policy].add(t["stage"])
            else:
                transitions.add(policy)
    rank_sets = {key for key, s in stages.items() if key[0] in checks and s == set(dict(plan.RATES))}
    return dict(count=len(jobs), kinds=dict(Counter(j.task["kind"] for j in jobs)),
                ranked_sets=len(rank_sets), transition_sets=len(rank_sets & transitions))


def consume(jobs, cap, child_s):
    """자식 시한은 부모 제한 1초 전이다. 끝나지 않은 검사는 다음 실행에 전부 다시 필요하다."""
    deadline, elapsed = cap - 1, child_s
    for i, job in enumerate(jobs):
        last_send = sweep.last_send(job.task)
        if elapsed + last_send >= deadline:
            break
        elapsed += job.setup
        if elapsed + last_send >= deadline:
            break
        if job.batch_s:
            # direct는 각 배치 직전에만 시한을 검사한다. 마지막 배치 시작이 늦으면 저장하지 않는다.
            if elapsed + job.work - job.last_batch_s >= deadline:
                elapsed += math.ceil((deadline - elapsed) / job.batch_s) * job.batch_s
                break
        elif elapsed + job.work >= deadline:
            elapsed = deadline
            break
        elapsed += job.work + job.save
        if elapsed >= cap:
            break
    else:
        return elapsed, len(jobs)
    return min(cap, elapsed), i


def scopes(groups):
    fresh = OUT / "빈-계획"
    if fresh.exists():
        raise ValueError("최초 검사 순서 대조용 경로에 파일이 있습니다.")
    actual = {}
    for scope in SUITES:
        manifest = dict(onnx=scope != "native")
        if scope not in ("full", "native"):
            manifest["suite"] = scope
        state = sweep.state_for(manifest, False)
        pending = sweep.pending_groups(fresh, state)
        actual[scope] = list(pending)
        if not set(actual[scope]).issubset(groups):
            raise ValueError("검사 순서와 시간 모형이 다릅니다.")
        for name, tasks in pending.items():
            # 결선 대상은 측정 후 달라질 수 있으므로 core는 작업 수·가중치만 비교한다.
            simulated = [j.task for j in groups[name]]
            if (len(tasks) != len(simulated)
                    or sweep.workload(name, tasks, False) != sweep.workload(name, simulated, False)
                    or name != "core" and tasks != simulated):
                raise ValueError("실제 최초 검사와 예상 작업 수·가중치가 다릅니다.")
    engines = ["core", plan.ADAPTIVE, *plan.ORT]
    return dict(**actual, adaptive_second=engines + actual["native"][2:],
                no_compile=engines, dynamic_core_first=engines[:4], dynamic_plus_cuda_fixed=engines[:5])


def trimmed(groups, mode):
    """4개 외부 엔진을 우선할 때 사전에 별도 계획으로 선언할 검사 묶음을 비교한다."""
    orders = scopes(groups)
    if mode in SUITES:
        return {name: groups[name] for name in orders[mode]}
    selected = {name: list(groups[name]) for name in orders["no_compile"]}
    if mode == "all":
        return selected
    # 배치 3·8 결선만 빼고 1~8 사전 검사와 두 가지 배치 4 본선은 유지한다.
    core = [j for j in groups["core"] if j.task["kind"] == "screen" or j.task["batch"] == 4]
    if mode in ("short", "compact", "short_two"):
        # 선택 파일은 다시 설계해야 한다. 변경안 1개를 미리 지정하고 대조군·FP32를 함께 둔다.
        chosen = next(j.task["name"] for j in core if j.task["kind"] == "transition")
        core = [j for j in core if j.task["name"] in (plan.CONTROL, "fp32", chosen)]
    if mode in ("compact", "short_two"):
        # 변경안의 기존 연속 부하 검사가 있는 정책과 동일한 대기·선행 처리 설정을 남긴다.
        def keep(job):
            if job.task["kind"] != "http":
                return True
            p = job.task["policy"]
            return p["queue"] == 0 and (mode == "short_two" or p["prefetch"])
        core = [j for j in core if keep(j)]
    elif mode == "direct":
        core = [j for j in core if j.task["name"] == plan.CONTROL]
    elif mode == "two_ort":
        # 4개 엔진을 남기되 추가 대기만 있는 정책의 HTTP 6개와 전환 1개씩을 제외한다.
        for name in plan.ORT:
            selected[name] = [j for j in selected[name] if "policy" not in j.task
                              or j.task["policy"]["queue"] == 0 or j.task["policy"].get("two_stage")]
    elif mode not in ("b4", "short"):
        raise ValueError("등록된 별도 계획을 지정하세요.")
    selected["core"] = core
    return selected


def weights(groups):
    return {n: sweep.workload(n, [j.task for j in jobs], False) for n, jobs in groups.items()}


def min_slack(order, loads, costs, left, stop_at=None):
    """이전 단계들을 중단 없이 완료하면 가장 촉박한 단계에서 몇 초가 남는지 계산한다."""
    remaining = {n: loads[n] for n in order}
    smallest = math.inf
    for name in order:
        # 모든 새 그룹은 직접 실행 사전 검사로 시작한다. 시한 1초 전 종료까지 확보한다.
        cap = sweep.time_share(name, remaining, max(0, left), 3)
        del remaining[name]
        smallest = min(smallest, cap - costs[name] - 1)
        left -= costs[name]
        if name == stop_at:
            break
    return smallest


def tolerance(groups, names, a, budget=sweep.MAX_SECONDS):
    """한 항목씩 더 오래 걸릴 때 모든 단계에서 종료용 1초를 남길 수 있는 한계다."""
    selected = {n: groups[n] for n in names}
    loads = weights(selected)
    costs = {name: a.child_s + sum(j.demand for j in jobs) for name, jobs in selected.items()}
    left = budget - a.recovery_s
    if min_slack(names, loads, costs, left) < 0:
        return None

    def allowance(multipliers):
        lo, hi = 0, budget
        for _ in range(32):
            mid = (lo + hi) / 2
            adjusted = {n: costs[n] + mid * multipliers.get(n, 0) for n in names}
            if min_slack(names, loads, adjusted, left) >= 0:
                lo = mid
            else:
                hi = mid
        return lo

    counts = {n: sum("policy" in j.task for j in jobs) for n, jobs in selected.items()}
    return dict(one_group_extra_s={n: allowance({n: 1}) for n in names},
                per_http_bundle_extra_s=allowance(counts),
                per_child_extra_s=allowance(dict.fromkeys(names, 1)))


def order_review(cases, mode, budget=sweep.MAX_SECONDS):
    """순서별로 제때 모두 끝낸다는 전제하에 가장 부족한 그룹의 예산 여유를 최대화한다."""
    subsets = {a: trimmed(g, mode) for a, g in cases.items()}
    sample = next(iter(subsets.values()))
    loads = weights(sample)
    if not all(weights(group) == loads for group in subsets.values()):
        raise ValueError("가정별 계획 가중치가 달라 순서를 동일하게 비교할 수 없습니다.")
    costs = {a: {n: a.child_s + sum(j.demand for j in jobs) for n, jobs in group.items()}
             for a, group in subsets.items()}

    def slack(order, case):
        return min_slack(order, loads, costs[case], budget - case.recovery_s)

    def score(order):
        limits = [slack(order, a) for a in cases]
        return (sum(x >= 0 for x in limits), min(limits), -order.index(plan.ADAPTIVE),
                -order.index("core"), -next(i for i, n in enumerate(order) if n.startswith("cuda")))

    best = max(permutations(sample), key=score)
    runs = {a.name: evaluate(g, best, a, budget) for a, g in subsets.items()}
    inventory_all = structure([j for jobs in sample.values() for j in jobs])
    return dict(order=best, orders_tested=math.factorial(len(best)), inventory=inventory_all,
                min_cap_slack_s={a.name: slack(best, a) for a in cases},
                tolerance={a.name: tolerance(g, best, a, budget) for a, g in subsets.items()},
                complete_cases=sum(r["all_scheduled_saved"] for r in runs.values()), runs=runs)


def readiness(name):
    """설치 확인 파일은 측정 패키지 외부에 있다. 여기서는 이름만 매핑한다."""
    if name in plan.ALL_ORT:
        return "trt-ready" if name.startswith("trt-") else "ort-ready"
    return None


def evaluate(groups, names, assumptions, budget=sweep.MAX_SECONDS, *, ready=("ort-ready", "trt-ready")):
    """초회 분배만 재현한다. 이미 지난 그룹에는 남은 시간을 소급 배정하지 않는다."""
    if type(budget) is not int or not 1 <= budget <= sweep.MAX_SECONDS:
        raise ValueError("단일 측정 시간은 실행기가 허용한 정수 초 범위여야 합니다.")
    skipped = [n for n in names if readiness(n) and readiness(n) not in ready]
    loads = weights({name: groups[name] for name in names if name not in skipped})
    elapsed = min(budget, assumptions.recovery_s)
    desired = assumptions.recovery_s
    details, done = {}, []
    for name in names:
        jobs = groups[name]
        demand = assumptions.child_s + sum(j.demand for j in jobs)
        desired += demand
        if name in skipped:
            continue
        left = budget - elapsed
        first = sweep.last_send(jobs[0].task)
        minimum = 3 + first
        cap = sweep.time_share(name, loads, left, minimum) if left >= 3 and first + 1 < left else 0
        fixed, work = loads[name]
        del loads[name]
        taken, n = consume(jobs, cap, assumptions.child_s) if cap else (0, 0)
        details[name] = dict(start_s=elapsed, cap_s=cap, demand_s=demand, elapsed_s=taken,
                             startup_s=sum(j.setup for j in jobs), child_init_s=assumptions.child_s,
                             fixed_weight=fixed, work_weight=work, requires=readiness(name),
                             child_deadline_s=elapsed + cap - 1 if cap else None,
                             cutoff_s=elapsed + cap if cap else None,
                             needed=len(jobs), next_missing=jobs[n].key if n < len(jobs) else None,
                             **structure(jobs[:n]))
        done.extend(jobs[:n])
        elapsed += taken
    return dict(demand_s=desired, budget_margin_s=budget-desired, elapsed_s=elapsed, skipped=skipped,
                unused_s=budget-elapsed, all_scheduled_saved=not skipped and all(
                    d["next_missing"] is None for d in details.values()),
                groups=details, **structure(done))


def minimum_seconds(groups, names, a, stop_at=None):
    """각 자식 단계마다 종료 1초를 확보하는 최초 실행의 정수 초 상한을 찾는다."""
    if stop_at is not None and stop_at not in names:
        raise ValueError("현재 계획에 없는 중간 목표입니다.")
    selected = {name: groups[name] for name in names}
    loads = weights(selected)
    costs = {name: a.child_s + sum(j.demand for j in jobs) for name, jobs in selected.items()}

    def fits(seconds):
        return min_slack(names, loads, costs, seconds - a.recovery_s, stop_at) >= 0

    lo, hi = 1, sweep.MAX_SECONDS
    if not fits(hi):
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if fits(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def wall_windows(groups, names, a):
    """임대 총시간에서 생성·설치·전송·회수·종료에 쓸 수 있는 시간과 중단 구간을 계산한다."""
    minimum = minimum_seconds(groups, names, a)
    reserve = {minutes: minutes * 60 - minimum if minimum is not None else None for minutes in WINDOWS}
    # 외부 작업이 5·10·15·20분인 예시에서 중복되는 내부 예산은 한 번만 계산한다.
    windows = {minutes: {outside: min(sweep.MAX_SECONDS, 60 * (minutes - outside))
                         for outside in (5, 10, 15, 20)} for minutes in WINDOWS}
    available = sorted({seconds for sample in windows.values() for seconds in sample.values()})
    checkpoints = {}
    for seconds in available:
        r = evaluate(groups, names, a, seconds)
        checkpoints[seconds] = dict(saved=r["count"], transition_sets=r["transition_sets"],
                                    all_scheduled_saved=r["all_scheduled_saved"],
                                    missing={n: d["next_missing"] for n, d in r["groups"].items()
                                             if d["next_missing"]})
    # 뒤 그룹의 가중치는 유지한다. 목표까지만 실행하도록 계획을 바꾸는 해석은 허용하지 않는다.
    prefix, jobs, elapsed = {}, [], a.recovery_s
    for name in names:
        jobs.extend(groups[name])
        elapsed += a.child_s + sum(j.demand for j in groups[name])
        prefix[name] = dict(guarded_minimum_s=minimum_seconds(groups, names, a, stop_at=name),
                            end_if_uninterrupted_s=elapsed, **structure(jobs))
    return dict(order=list(names), guarded_minimum_s=minimum, outside_allowance_s=reserve, prefix=prefix,
                available_by_minutes=windows, checkpoints=checkpoints)


def install_failures(groups, names, a):
    """같은 패키지에서 일부 엔진 설치가 실패하는 경우 진단용으로 남을 수 있는 기록 수다."""
    cases = {}
    for mode, flags in (("cuda_only", ("ort-ready",)), ("torch_only", ())):
        result = evaluate(groups, names, a, ready=flags)
        cases[mode] = dict(skipped=result["skipped"], saved=result["count"],
                           all_scheduled_saved=result["all_scheduled_saved"],
                           transition_sets=result["transition_sets"])
    return cases


def startup_sensitivity(groups, names, a):
    """설치가 끝난 뒤 측정 자식에서 생성하는 세션과 엔진의 준비 시간만 바꿔 본다."""
    slack = tolerance(groups, names, a)
    cases = {}
    for name in names:
        if name not in plan.ALL_ORT:
            continue
        tasks = groups[name]
        if any(j.setup for j in tasks[1:]):
            raise ValueError("외부 엔진은 후보별로 한 번만 준비해야 합니다.")
        seconds = (80, 160, 240, 300, 420) if name.startswith("trt-") else (10, 30, 60, 120)
        checks = {}
        for setup in seconds:
            # 설치 확인과 첫 측정 프로세스의 초기화 시간은 그대로 둔다.
            modified = {**groups, name: [replace(tasks[0], setup=setup), *tasks[1:]]}
            r = evaluate(modified, names, a)
            checks[setup] = dict(saved=r["count"], all_scheduled_saved=r["all_scheduled_saved"],
                                 missing={n: d["next_missing"] for n, d in r["groups"].items()
                                          if d["next_missing"]})
        extra = slack["one_group_extra_s"][name] if slack else None
        cases[name] = dict(assumed_s=tasks[0].setup, tested_s=checks,
                           guarded_limit_s=tasks[0].setup + extra if extra is not None else None)
    return cases


def inventory(groups):
    jobs = [job for group in groups.values() for job in group]
    floor = sum(sweep.last_send(j.task) for j in jobs)
    bundles = sum(j.task["kind"] in ("http", "transition") for j in jobs)
    return dict(**structure(jobs), requests=sum(
        sum(r * d for r, d in plan.TRANSITION) if j.task["kind"] == "transition"
        else j.task.get("rps", 0) * plan.SECONDS for j in jobs),
        bundles=bundles, last_send_sum_s=floor,
        all_last_responses_at_timeout_s=floor + bundles * RESPONSE_LIMIT,
        timed_by_kind_s={kind: sum(j.work for j in jobs if j.task["kind"] == kind)
                         for kind in ("screen", "validation", "http", "transition")},
        setup_s=sum(j.setup for j in jobs), save_s=sum(j.save for j in jobs))


def run():
    raw = json.loads(PILOT.read_text())
    pilot = pilot_summary(raw)
    reports, cases = {}, {}
    for a in CASES:
        groups = build_groups(raw, a)
        cases[a] = groups
        orders = scopes(groups)
        scenarios = {scope: evaluate(groups, names, a) for scope, names in orders.items()}
        catalogs = {scope: inventory({n: groups[n] for n in orders[scope]}) for scope in SUITES}
        reports[a.name] = dict(assumptions=asdict(a), inventory=catalogs["full"], scopes=scenarios,
                               suite_inventory=catalogs,
                               wall_windows={s: wall_windows(groups, orders[s], a) for s in SUITES},
                               startup_sensitivity={s: startup_sensitivity(groups, orders[s], a)
                                                    for s in SUITES if s != "native"},
                               install_failures={s: install_failures(groups, orders[s], a)
                                                 for s in SUITES if s != "native"})
    bounds = {f"{stage}-{prec}": arrival_bound(rate, plan.SECONDS, 8, pilot["direct_ms"][prec][1])
              for stage, rate in plan.RATES if stage in ("high", "peak") for prec in ("fp16", "fp32")}
    modes = ("dynamic", "fixed", "ranked", "all", "b4", "short", "short_two", "compact", "direct", "two_ort")
    orders = {mode: order_review(cases, mode) for mode in modes}
    return dict(pilot=pilot, budget_s=sweep.MAX_SECONDS, scenarios=reports, immediate_arrival=bounds,
                order_review=orders,
                notes=[
                    "기존 L4 64장 기록만 실측이다. 신규 엔진, 조합, 빌드 및 저장 시간과 완료 수는 가정이다.",
                    "기존 시간의 잔차에는 초기화·진단·저장이 섞인다. PyTorch 준비비 대용으로만 사용한다.",
                    "미실측 엔진은 direct FP16 지연에 배수를 적용한다. 분할·선행 처리·고정 형상 효과는 미상이다.",
                    "미측정 배치는 선형 보간한다. 복합 지연은 배치마다 p95를 쓴 민감도이며 총시간 분위수는 아니다.",
                    "발송 후 응답 대기는 겹친다. 단일 서버의 일정 간격 즉시 도착과 제한된 큐를 가정한다.",
                    "큐 거절은 응답 대기를 줄일 수 있다. 모든 검사가 저장돼도 성공률이나 정답률은 보장되지 않는다.",
                    "기본은 설치 성공, 빈 기록, 정상 발송, 재개 없음이다. 설치 실패 사례는 별도이며 모두 완주 불가다.",
                    "full, native, dynamic, fixed, ranked는 실행기의 최초 순서다. 다른 조합은 설계 검토용이다.",
                    "full은 기본 외부 엔진 네 개만 실행한다. ranked에서는 최고점 요약 CUDA와 TensorRT 두 개만 비교한다.",
                    "ranked와 dynamic에는 같은 지연을 가정한다. 요약·버퍼·검출 결과 복원 비용은 L4에서 미측정이다.",
                    "fixed는 추론만 네 장으로 채운다. 디코딩은 실제 사진 수만 반영한 direct FP16 시간으로 근사한다.",
                    "엔진별 예열은 한 번이다. ORT 준비 시간은 가중치 10·80에 준비비 배수를 곱한 가정이다.",
                    "startup_sensitivity는 다른 작업을 고정하고 해당 엔진 준비 시간만 바꾼 1,800초 모의다.",
                    "gcp_setup.sh의 ORT 설치 240초 제한은 측정 전 별도 구간이다. 신규 TensorRT 엔진 생성 시간은 포함하지 않는다.",
                    "순서 비교는 컴파일 4개를 제외한다. 선택 모드는 외부 엔진 2개, all은 4개다.",
                    "35·40·45분은 전체 사용 가능 시간의 예시다. 단일 실행은 1,800초 이하로 잘라 계산한다.",
                    "외부 시간에는 생성, 전송, 설치, 실행 전 확인, 회수와 종료를 모두 넣는다. 그 길이는 미측정이다.",
                    "guarded_minimum_s는 모든 그룹에서 종료용 1초를 확보할 수 있는 최소 정수 초다. null은 상한 내 불가다.",
                    "prefix는 뒤 그룹까지 배분한 상태에서 앞 그룹을 순차 완료할 때의 조건이다. 일부 저장만으로 채택할 수 없다.",
                    "실행시간 제한은 과금을 막지 못한다. --resume이나 추가 세션은 자동으로 실행하지 않는다.",
                    "b4는 3·8장 결선을 추가로 제외한다. short는 FP32, 대조군과 변경안 한 개만 남긴다.",
                    "short_two와 compact는 short에서 core의 큐 0 정책 2개 또는 선행 처리 켠 한 개만 남긴다.",
                    "direct는 core 대조군만 유지한다. two_ort는 b4에서 외부 엔진별 큐 1 단일 처리 정책을 제외한다.",
                    "단계별 최소 여유는 이전 단계를 전부 마친 경우를 전제한다. 음수이면 실제 중단 흐름은 runs에서 확인한다.",
                    "허용 지연은 각각 독립이다. HTTP 묶음당 추가 시간은 한 번의 부하 검사 전체에서 늘어나는 경과 시간이다.",
                    "완료 가정 수는 확률이 아니다. 알려지지 않은 준비비나 과부하 영향이 이 범위를 넘어설 수 있다.",
                    "정책 수는 필요한 기록 묶음 수다. 실측의 모든 조건과 전체 계획의 완전성은 기존 채점기가 판정한다.",
                ])


if __name__ == "__main__":
    report = run()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    for name, case in report["scenarios"].items():
        for scope, result in case["scopes"].items():
            print(name, scope, round(result["demand_s"], 1), result["count"], result["transition_sets"])
