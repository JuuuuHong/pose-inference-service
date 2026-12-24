"""단일 L4 기록으로 GPU 대수별 비용·실패·점수 민감도를 비교하는 오프라인 도구."""
import argparse
import json
from bisect import bisect_right
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

import fleet_trials
import l4_projection as lp
import scaling_review as scaling
import score_frontier as sf


W = sf.WINDOW
THRESHOLDS = (250, 2_500, 25_000, 200_000)


@dataclass(frozen=True)
class Fleet:
    name: str
    initial: int
    targets: tuple
    idle: int

    def __post_init__(self):
        if (not self.name or len(self.targets) != 5
                or any(type(n) is not int or not 1 <= n <= 8 for n in (self.initial, *self.targets, self.idle))):
            raise ValueError("시작·5개 수요 구간·한가 구간의 대수는 각각 1~8이어야 합니다.")


@dataclass(frozen=True)
class Scenario:
    name: str = "기준"
    delay: int = 60
    boot: int = 300
    drain: int = 30
    exclude: int = 10
    replace: int = 300
    onset: int = 0
    guarded: bool = False
    include_tail: bool = False
    continuous: bool = True

    def __post_init__(self):
        if (not self.name or any(type(t) is not int or t < 0 or t % W for t in (
                self.delay, self.boot, self.drain, self.exclude, self.replace, self.onset))
                or self.onset >= min(d for _, d in sf.LOAD.values()) or self.exclude > self.replace
                or any(type(b) is not bool for b in (self.guarded, self.include_tail, self.continuous))):
            raise ValueError("증설과 장애 시각은 10초 경계이며 제외는 복귀 이하여야 합니다.")


SCENARIOS = (
    Scenario(),
    Scenario("검증 정확도", guarded=True),
    Scenario("지연", 120, 420, 60, 20, 420, 120, guarded=True, include_tail=True),
    Scenario("조기 복귀", 60, 180, 30, 10, 120, 0, continuous=False),
)


def default_fleets():
    """각 단계의 미래 시간표 대신 직전 1분 수요에 반응할 목표 대수를 정한다."""
    fixed = [Fleet(f"fixed-{n}", n, (n,)*5, n) for n in range(1, 9)]
    early = [Fleet(f"early-{n}", n, (n, 8, 8, 8, 8), 2) for n in range(1, 8)]
    mid = [Fleet(f"step-{n}", 1, (1, n, 8, 8, 8), 1) for n in range(1, 9)]
    return [*fixed, Fleet("guard8", 8, (8,)*5, 2), *early, *mid]


def schedule(fleet, case):
    """첫 대수는 준비 완료다. 증설은 요청 시점부터, 축소는 종료 지연까지 과금한다."""
    active = [(0, 0)] * fleet.initial
    spans, actions = [], []
    history, low = [], 0
    for stop, count in scaling.minutes(0, 0):
        now = stop + case.delay
        if now >= scaling.END:
            break
        low = low + 1 if count < scaling.SCALE_IN else 0
        drop = 0 < count < scaling.SCALE_IN and any(x >= scaling.DROP_MINIMUM for x in history)
        history = [*history[-1:], count]
        if drop or low >= scaling.GUARD_RULE.low_periods:
            desired = fleet.idle
        elif low > 1 and actions and actions[-1][2] == "idle":
            # 급감 직후 다음 저부하 분이 원래의 초기 대수로 되돌리지 않도록 한다.
            desired = fleet.idle
        else:
            desired = fleet.targets[bisect_right(THRESHOLDS, count)]
        if desired == len(active):
            continue
        if desired > len(active):
            active.extend([(now, now+case.boot)] * (desired-len(active)))
        else:
            spans.extend((a, b, now, now+case.drain) for a, b in active[desired:])
            active = active[:desired]
        actions.append((now, desired, "idle" if drop or low >= scaling.GUARD_RULE.low_periods else "demand"))
    spans.extend((launch, ready, scaling.END, scaling.END) for launch, ready in active)
    events = Counter()
    for _, start, stop, _ in spans:
        if start < stop:
            events[start] += 1
            events[stop] -= 1
    n, slots = 0, []
    for t, change in sorted(events.items()):
        n += change
        if t < scaling.END and change:
            slots.append((t, n))
    return scaling.Schedule(tuple(actions), tuple(slots), tuple((a, d) for a, _, _, d in spans))


def charges(fleet, sched):
    scored, idle = sched.prices()
    maximum = max(fleet.initial, *fleet.targets, fleet.idle)
    return dict(scored_29min_usd=scored, idle_per_min_usd=idle,
                load_37min_usd=sched.cost(0, scaling.END, 0),
                precheck_62min_usd=(maximum*sf.GPU_HOURLY + sf.ALB_HOURLY)*62/60,
                actions=sched.actions, ready=sched.ready)


def inputs(report, raw, package, candidates):
    """기존 판정기의 측정 식별자·정답 대조·전환 조건을 그대로 사용한다."""
    if report["state"].get("suite") in fleet_trials.SUITES:
        return fleet_trials.inputs(report, raw, package, candidates)
    report = lp.normalized(report)
    configs, tasks = lp.validate_report(report)
    if package is not None and lp.sweep.state_for(lp.l4_bundle.verify(Path(package)), False) != report["state"]:
        raise ValueError("패키지와 보고서의 실행 조건이 다릅니다.")
    if raw is not None:
        raw = Path(raw)
        if lp.read_record(raw, "state.gz") != report["state"]:
            raise ValueError("회수한 원본이 같은 실행의 결과가 아닙니다.")
        answers, tolerance = lp.l4_bundle.answers()
    verified, periods, selected, excluded = {}, {}, {}, {}
    scores = report["scores"]
    for pid, task, keys, checks, required, reasons, blocked in lp.evidence(report, tasks):
        if candidates is not None and pid not in candidates:
            continue
        if reasons:
            excluded[pid] = reasons
            continue
        if raw is not None:
            for key in required:
                if key not in verified:
                    t = tasks[key]
                    item = lp.read_record(raw, key + ".json.gz")
                    verified[key] = lp.recheck(item, report, key, t, configs[t["name"]], answers, tolerance)
                    if t.get("stage") in ("high", "peak") and "elapsed_s" in item["data"]:
                        periods[key] = lp.duration(t, item["data"])
        samples, hists = {}, {}
        for role, k in keys.items():
            for row in scores[k]["stages"] if role == "transition" else [scores[k]]:
                label = ("t-" if role == "transition" else "") + row["stage"]
                samples[label] = row
                hists[label] = lp.histograms(row, verified[k][row["stage"]] if raw is not None else None)
        elapsed = {role: periods[k] for role, k in keys.items() if k in periods}
        if elapsed and set(elapsed) != {"high", "peak"}:
            raise ValueError("고부하 표본 두 구간의 경과 시간이 모두 필요합니다.")
        validations = {b: lp.validation(tasks[k], scores[k]) for b, k in checks.items()}
        selected[pid] = dict(name=task["name"], samples=samples, hists=hists, elapsed=elapsed,
                             validations=validations, blocked_by=blocked,
                             rates={g: lp.rates(samples, validations, task["name"], g) for g in (False, True)})
    if candidates is not None and set(candidates) - selected.keys() - excluded.keys():
        raise ValueError("측정 계획에 없는 후보가 있습니다.")
    return selected, excluded, len(verified)


def sample_for(stage, routed, returned, continuous):
    """한 대당 요청률에 대응할 검사 구간과, 직접 증거가 없는 구간의 근사 방법을 돌려준다."""
    if not routed:
        return None, "unavailable"
    rps = sf.LOAD[stage][0] / (60 * routed)
    if stage in ("1", "2"):
        if rps <= 3:
            return "low", "low_proxy"
        return "t-before" if continuous else "normal", "middle_proxy"
    if stage == "3":
        if rps <= 21:
            key = "return" if returned else "before"
            return ("t-" + key if continuous else ("normal" if key == "before" else key)), "rounded"
        return ("t-loss" if continuous else "loss"), "rounded" if rps <= 24 else "above_24"
    if stage == "4":
        return "high", "rounded" if rps <= 209 else "above_209"
    return "peak", "matching_rate" if rps <= 750 else "above_750"


def simulate(source, sched, case, fault, cache):
    """10초 창의 발송·판정·정답 수를 정수로 보존한다. 지연 순위는 원래 채점기를 사용한다."""
    beginning = scaling.BEGIN[fault] + case.onset
    samples, rates = source["samples"], source["rates"][case.guarded]
    periods = source["elapsed"] if case.include_tail else {}
    # 원본 지연이 있을 때 두 경계의 분포가 같으므로 한 번만 계산한다.
    exact = all(fast is slow for fast, slow in source["hists"].values())
    stages = [{s: [] for s in sf.LOAD} for _ in range(1 if exact else 2)]
    evidence = Counter()
    for stage, (rpm, duration) in sf.LOAD.items():
        prev, capacity = Counter(), Counter()
        repeated = Counter()
        aggregate = sf.Window(0)
        for t in range(0, duration, W):
            now = scaling.BEGIN[stage] + t
            ready = sched.available(now)
            down = beginning <= now < beginning + case.replace
            removed = down and now >= beginning + case.exclude
            healthy, routed = ready - int(down), ready - int(removed)
            first = scaling.count_at(t, rpm)
            sent = scaling.count_at(t+W, rpm) - first
            returned = beginning + case.replace <= now < beginning + case.replace + W
            if healthy <= 0:
                evidence["unavailable"] += sent
                if stage == fault:
                    for windows in stages:
                        windows[stage].append(sf.Window(sent, lost=sent))
                else:
                    aggregate.sent += sent
                    aggregate.lost += sent
                continue
            lost = (first+sent)//ready - first//ready if down and not removed else 0
            role, tag = sample_for(stage, routed, returned, case.continuous)
            evidence[tag] += sent
            row = samples[role]
            service = sent-lost
            if stage in ("4", "5") or tag == "above_24":
                # 실측보다 높은 부하는 측정한 대당 판정 처리량 이상을 인정하지 않는다.
                period = periods.get(role, row["seconds"])
                start = capacity[role]
                capacity[role] += W * healthy
                service = min(service, int(capacity[role]*row["sent"]/period) - int(start*row["sent"]/period))
            before = prev[role]
            prev[role] += service
            n = row["sent"]
            finished = lp.ratio(prev[role], row["judged"], n)
            earlier = lp.ratio(before, row["judged"], n)
            judged = finished-earlier
            num, den = rates[role].as_integer_ratio()
            ok = lp.ratio(finished, num, den) - lp.ratio(earlier, num, den)
            timeout = min(service-judged, lp.ratio(prev[role], row["timeouts"], n)
                          - lp.ratio(before, row["timeouts"], n))
            # 복구는 장애 단계만 10초 창을 보며, 그 외 단계는 같은 지연 분포를 한 번만 합산한다.
            if stage != fault:
                aggregate.sent += sent
                aggregate.wrong += judged-ok
                aggregate.lost += lost
                aggregate.timeout += timeout
                aggregate.rejected += sent-lost-judged-timeout
                repeated[role, ok] += 1
                continue
            for i, windows in enumerate(stages):
                key = (role, ok, i)
                if key not in cache:
                    cache[key] = lp.scaled(source["hists"][role][i], ok)
                windows[stage].append(sf.Window(sent, cache[key], wrong=judged-ok, lost=lost,
                                                timeout=timeout, rejected=sent-lost-judged-timeout))
        if stage != fault:
            for i, windows in enumerate(stages):
                hist = Counter()
                for (role, ok), multiple in repeated.items():
                    key = (role, ok, i)
                    if key not in cache:
                        cache[key] = lp.scaled(source["hists"][role][i], ok)
                    for us, amount in cache[key].items():
                        hist[us] += multiple * amount
                windows[stage].append(sf.Window(aggregate.sent, hist, aggregate.wrong, aggregate.rejected,
                                                aggregate.lost, aggregate.timeout))
    prices = sched.prices()
    fast = sf.grade(stages[0], fault, case.onset, *prices)
    slow = fast if exact else sf.grade(stages[1], fault, case.onset, *prices)
    return dict(fault=fault, low=slow["conservative_total"], high=fast["stage_end_total"],
                correct=slow["correct"], failed=slow["failed"], wrong=slow["wrong"],
                accuracy=slow["accuracy"], eligible=slow["eligible"], approximations=dict(evidence),
                last_bad_s=slow["last_bad_window_end_s"], censored=slow["recovery_censored"],
                stage_correct={s: r["correct"] for s, r in slow["stages"].items()})


def bounds(values):
    values = list(values)
    return [min(values), max(values)] if values and None not in values else None


def summary(trials):
    ok = all(r["low"] is not None for r in trials)
    bad = [r["failed"] + r["wrong"] for r in trials]
    low = min(r["low"] for r in trials) if ok else None
    return dict(cases=len(trials), eligible=sum(t["eligible"] for t in trials), all_gradable=ok,
                worst_score=low, worst_gap_to_100=round(100-low, 2) if ok else None,
                mean_score_range=([round(mean(t[k] for t in trials), 3) for k in ("low", "high")]
                                  if ok else None),
                mean_correct=mean(t["correct"] for t in trials), mean_failed=mean(t["failed"] for t in trials),
                correct_range=bounds(t["correct"] for t in trials), failed_range=bounds(t["failed"] for t in trials),
                wrong_range=bounds(t["wrong"] for t in trials), worst_noncorrect=max(bad),
                accuracy_range=bounds(t["accuracy"] for t in trials),
                last_bad_s_range=bounds(t["last_bad_s"] for t in trials),
                recovery_censored=sum(t["censored"] for t in trials),
                extrapolated_requests=bounds(sum(v for k, v in r["approximations"].items()
                                                 if k.startswith("above_")) for r in trials),
                proxy_requests=bounds(sum(v for k, v in r["approximations"].items()
                                          if k.endswith("_proxy")) for r in trials),
                unserved_during_outage=bounds(r["approximations"].get("unavailable", 0) for r in trials))


def failure_order(row):
    """사용자 목표는 정답 누락 최소화다. 공식 순위와 구별한 비교용 정렬이다."""
    return (row["worst_noncorrect"], -row["mean_correct"], -row["worst_score"],
            row["total_37min_usd"][1], row["id"])


def pareto(rows):
    """최악 정답 누락·최악 점수·최대 37분 비용 기준으로 지배되지 않는 조합만 표시한다."""
    values = {r["id"]: (r["worst_noncorrect"], -r["worst_score"], r["total_37min_usd"][1])
              for r in rows if r["all_gradable"]}
    return [name for name, value in values.items()
            if not any(other != value and all(a <= b for a, b in zip(other, value))
                       for other in values.values())]


def compare(report, *, raw=None, package=None, candidates=None, fleets=None, scenarios=SCENARIOS,
            detail=False):
    if isinstance(candidates, str):
        candidates = [candidates]
    fleets = default_fleets() if fleets is None else tuple(fleets)
    if (not fleets or not scenarios or len({f.name for f in fleets}) != len(fleets)
            or len({s.name for s in scenarios}) != len(scenarios)):
        raise ValueError("고유한 대수 계획과 지연 가정을 하나 이상 지정하세요.")
    selected, excluded, verified = inputs(report, raw, package, candidates)
    schedules = {(f.name, s.name): schedule(f, s) for f in fleets for s in scenarios}
    catalogs = {f.name: dict(plan=asdict(f),
                             costs={s.name: charges(f, schedules[f.name, s.name]) for s in scenarios})
                for f in fleets}
    rows = []
    for pid, data in selected.items():
        cache = {}
        for fleet in fleets:
            by_case, combined = {}, []
            for case in scenarios:
                sched = schedules[fleet.name, case.name]
                trials = [simulate(data, sched, case, fault, cache) for fault in sf.LOAD]
                by_case[case.name] = summary(trials)
                if detail:
                    by_case[case.name]["faults"] = trials
                combined.extend(trials)
            costs = catalogs[fleet.name]["costs"].values()
            rows.append(dict(id=pid + "/" + fleet.name, candidate=pid, fleet=fleet.name,
                             total_37min_usd=bounds(c["load_37min_usd"] for c in costs),
                             scored_29min_usd=bounds(c["scored_29min_usd"] for c in costs),
                             idle_per_min_usd=bounds(c["idle_per_min_usd"] for c in costs),
                             by_case=by_case, **summary(combined)))
    valid = sorted((r for r in rows if r["all_gradable"]), key=failure_order)
    score_order = sorted(valid, key=lambda r: (-r["worst_score"], -r["mean_score_range"][0],
                                               r["worst_noncorrect"], r["id"]))
    trial = report["state"].get("suite") in fleet_trials.SUITES
    return dict(
        mode="local_fleet_projection_only", source_state=report["state"], source_complete=report["complete"],
        raw_rechecked=verified, package_verified=package is not None, scored_requests=sf.REQUESTS,
        assumptions=[asdict(s) for s in scenarios], threshold_rpm=THRESHOLDS, fleets=catalogs,
        evidence={pid: {k: row[k] for k in ("name", "blocked_by", "elapsed", "validations", "trial") if k in row}
                  for pid, row in selected.items()}, excluded=excluded,
        failure_ranking=[r["id"] for r in valid], score_ranking=[r["id"] for r in score_order],
        frontier=pareto(valid), rows=rows,
        notes=[
            "단일 L4 표본을 반복한 가상 비교다. 각 정책은 같은 엔진·배치·큐·전환 검사 기록을 갖춰야 한다.",
            ("선별 실험의 패키지와 원본을 재검사하고 매 요청의 정답 지연을 다시 채점했다. 실제 37분 측정값이 아니다."
             if trial else "원본이 없으면 구간별 백분위 순위 제약 내 가능한 지연 범위를 쓴다. 실제 37분 측정값이 아니다."),
            "입력 보고서가 미완성이거나 blocked_by가 남는 조합은 채택할 수 없다. 모의 순위는 이 조건을 바꾸지 않는다.",
            "고정 대수는 한가 구간에도 유지한다. 단계형은 직전 온전한 1분 요청 수로 증설·축소를 결정한다.",
            "시작 대수는 준비 완료다. 신규 GPU는 증설 명령부터 과금하고 부팅 후 투입한다. 축소는 종료 지연까지 과금한다.",
            "60초 집계 경계, 경보 지연, 이상적인 균등 분배를 가정한다. 현행 템플릿은 guard8이며 비교안의 배포 적합성은 미검증이다.",
            "부하 전체 37분과 채점 29분, 유휴 마지막 180초 분당 비용을 구분한다. 제출 전 62분 값은 최대 구성 사전 계산이다.",
            "생성·삭제 실비는 모른다. 15초 간격으로 GPU와 ALB를 계량한다. 보안·운영 15점을 가정한다.",
            "각 단계에서 한 대 이탈을 한 번씩 따로 가정한다. 제외 전에는 균등 배분 몫을 잃고 대체 중에도 목표 대수를 과금한다.",
            "사용 가능 GPU가 없으면 모두 유실이다. 이전 단계의 처리 중 요청, 재시도, 네트워크 경합은 별도로 모형화하지 않았다.",
            "1·2단계는 대당 3건/초 이하에 1건/초, 그 위에 21건/초의 표본을 대신 쓴다. 3단계는 21·24건/초를 대입한다.",
            "3·4·5단계에서 대당 24·209·750건/초를 넘는 요청은 해당 대당 관측 처리량으로 제한하고 외삽 건수로 표시한다.",
            "검증 정확도 가정은 HTTP 조건부 정확도와 대응하는 1,000장 검증 중 낮은 값이다. 민감도는 신뢰구간이 아니다.",
            ("include_tail은 각 고부하 표본의 실제 발송 구간과 응답 대기를 포함한 경과 시간을 매번 반영한다."
             if trial else "include_tail은 원본 경과 시간이 있으면 고부하 2초 발송 후 응답 대기까지 매번 반영한다. 없으면 발송 시간만 사용한다."),
            "장애 뒤 99% 미만인 마지막 10초 창의 종료 시각을 기록한다. 관측이 끊긴 경우 보수 합계의 복구 점수는 0으로 둔다.",
            "실패는 오답과 별도다. 누락은 둘의 합이다. 비교는 모든 가정에서 95% 이상이며 점수를 계산할 수 있는 후보에 한한다.",
            "failure_ranking은 최악 정답 누락 최소, 평균 정답 최대 순이다. score_ranking은 보수 점수 최저·평균 최대 순이다.",
            "평균은 시나리오와 장애 단계를 동일 비중으로 취급한다. 예상 확률이나 공식 순위를 뜻하지 않는다.",
        ])


def parse_steps(value):
    try:
        values = tuple(int(n) for n in value.split(","))
        if len(values) == 7:
            return Fleet("custom-" + value, values[0], values[1:-1], values[-1])
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("시작, 5개 수요 구간, 한가 구간 순서로 대수 7개를 지정하세요.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="기존 L4 또는 focus·refine·finish·mixed 수집 보고서")
    parser.add_argument("--raw", type=Path, help="state.gz가 있는 원본 디렉터리. 선별 실험은 필수")
    parser.add_argument("--bundle", type=Path, help="manifest.json이 있는 측정 패키지. 선별 실험은 필수")
    parser.add_argument("--candidate", action="append", help="l4_projection 식별자 또는 선별 보고서의 estimates 키")
    parser.add_argument("--steps", type=parse_steps, action="append", help="사용자 지정 단계형 대수 일곱 개")
    parser.add_argument("--detail", action="store_true", help="장애 단계별 환산값도 출력")
    args = parser.parse_args()
    try:
        output = compare(json.loads(args.report.read_text(encoding="utf-8")), raw=args.raw, package=args.bundle,
                         candidates=args.candidate, fleets=default_fleets() + (args.steps or []), detail=args.detail)
        print(json.dumps(output, ensure_ascii=False, allow_nan=False, indent=2))
    except (ValueError, KeyError, OSError, IndexError, TypeError, *lp.sweep.BROKEN_RECORD) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
