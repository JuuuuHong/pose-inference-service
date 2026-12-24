"""회수한 단일 L4 측정을 8대 부하로 환산한다. 원본과 제출 후보를 변경하지 않는다."""
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import median

import l4_bundle
import l4_plan as plan
import l4_score
import l4_session as session
import l4_sweep as sweep
import scaling_review as scaling
import score_frontier as sf


PCTS = ("p50_ms", "p95_ms", "p99_ms")
LABELS = ("before", "loss", "return")
WINDOW = sf.WINDOW
WORKERS = 8


def normalized(value):
    """JSON으로 회수한 객체의 정수 키와 메모리에 있는 정수 키를 통일한다."""
    return json.loads(json.dumps(value, allow_nan=False))


def check_counts(row, n, http):
    fields = ["correct", "wrong", "judged", "bad_format", "timeouts"]
    if http:
        fields += ["planned", "sent", "failed", "http_503", "http_504", "transport_errors"]
    if any(type(row[k]) is not int or not 0 <= row[k] <= n for k in fields):
        raise ValueError("정답·오답·실패 집계 범위가 다릅니다.")
    judged, ok = row["judged"], row["correct"]
    if (ok + row["wrong"] != judged or row["bad_format"] > row["wrong"]
            or row["accuracy"] != (ok / judged if judged else None)):
        raise ValueError("정답률 분모와 판정 수가 다릅니다.")
    if not http:
        if row["n"] != n or judged != n:
            raise ValueError("직접 검사의 입력 수와 판정 수가 다릅니다.")
        return
    codes = row["status_codes"]
    if (row["sent"] != n or row["planned"] != n or row["failed"] != n-judged
            or row["success_rate"] != ok/n or row["timeouts"] > row["failed"]
            or any(type(v) is not int or v <= 0 for v in codes.values()) or sum(codes.values()) != n
            or any(row[k] != codes.get(code, 0) for k, code in (
                ("http_503", "503"), ("http_504", "504"), ("transport_errors", "0")))
            or not judged <= codes.get("200", 0) <= judged + row["timeouts"]):
        raise ValueError("발송 수·판정 수·HTTP 상태가 서로 다릅니다.")
    if ok:
        q = [row[k] for k in PCTS]
        if any(type(x) not in (int, float) or not 0 < x <= l4_score.LIMIT_MS for x in q) or q != sorted(q):
            raise ValueError("정답 지연 백분위가 유효하지 않습니다.")
    elif any(row[k] is not None for k in PCTS):
        raise ValueError("정답이 없는데 정답 지연이 있습니다.")


def sections(task):
    """연속 측정은 660개 요청을 실제 발송 순서와 사진 번호대로 나눈다."""
    if task["kind"] == "http":
        yield task
        return
    offset = task["offset"]
    for label, (rate, seconds) in zip(LABELS, plan.TRANSITION, strict=True):
        yield dict(task, kind="http", stage=label, offset=offset, rps=rate, seconds=seconds)
        offset = (offset + rate * seconds) % plan.COUNT


def validate_report(report):
    state, scores = report["state"], report["scores"]
    if (state["mode"] != "L4" or type(state["onnx"]) is not bool
            or ("suite" in state and state["suite"] not in ("dynamic", "fixed", "ranked"))
            or not re.fullmatch("[a-f0-9]{64}", state["bundle"])
            or report["checked"] != len(scores) or type(report["complete"]) is not bool):
        raise ValueError("리허설 또는 무효한 L4 집계입니다.")
    fallback = dict(state=state, finalists=report["finalists"]) if report["finalists"] else None
    configs, tasks, finalists = session.expected_tasks(Path("."), state, skip_selection=True, fallback=fallback)
    missing = sorted(tasks.keys() - scores.keys())
    complete = bool(finalists) and not (missing or report["events"] or report["invalid"])
    if set(scores) - set(tasks) or report["missing"] != missing or report["complete"] != complete:
        raise ValueError("예정 목록과 보고서의 누락·완료 상태가 다릅니다.")
    for key, row in scores.items():
        t = tasks[key]
        backend = configs[t["name"]].get("backend", "torch")
        rt = report["runtimes"][backend]
        if (rt["device"].split()[-1:] != ["L4"] or
                backend in plan.ALL_ORT and not rt.get("onnxruntime")
                or backend.startswith("trt-") and not rt.get("tensorrt")):
            raise ValueError("L4 실행 환경과 엔진이 다릅니다.")
        if any(row[k] != t[k] for k in ("kind", "name", "batch")):
            raise ValueError(f"검사 대상이 다릅니다. {key}")
        if t["kind"] in ("screen", "validation"):
            check_counts(row, t["n"], False)
            if t["name"] == plan.ADAPTIVE and row["observed"]["precision"] != (
                    "fp32" if t.get("low_load") else "fp16"):
                raise ValueError("적응형 단독 검사의 정밀도가 다릅니다.")
            continue
        rows = [row] if t["kind"] == "http" else row["stages"]
        if (row["policy"] != t["policy"] or row.get("offset") != t["offset"]
                or type(row["schedule_ok"]) is not bool
                or row["schedule_ok"] != all(x["schedule_ok"] is True for x in rows)
                or (not row["schedule_ok"] and key not in report["invalid"])):
            raise ValueError("측정한 배치 정책이나 사진 시작 위치가 다릅니다.")
        for x, expected in zip(rows, sections(t), strict=True):
            if any(x[k] != expected[k] for k in ("stage", "policy", "rps", "seconds", "offset")):
                raise ValueError("요청 일정이나 전환 정책이 다릅니다.")
            check_counts(x, expected["rps"] * expected["seconds"], True)
            if x.get("schedule_ok") is True and not 0 <= x["max_send_lag_ms"] <= 1000:
                raise ValueError("발송 지연이 1초를 초과합니다.")
    return configs, tasks


def read_record(folder, filename):
    path = folder / filename
    if folder.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError(f"원본 기록이 없거나 연결 경로입니다. {filename}")
    return sweep.read(path)


def recheck(item, report, key, task, config, answers, tol):
    """동일한 측정 조건·실행 근거·사진별 좌표를 재판정하고 보고서와 대조한 지연만 복원한다."""
    expected = report["scores"][key]
    backend = config.get("backend", "torch")
    if (item["state"] != report["state"] or item["key"] != key or item["task"] != task
            or item["config"] != config or item["runtime"] != report["runtimes"][backend]
            or item["observed"] != expected["observed"]):
        raise ValueError(f"원본 식별자·환경·실행 근거가 다릅니다. {key}")
    session.check_evidence(task, config, item)
    raw, delays = item["data"], {}
    if task["kind"] in ("validation", "screen"):
        row = l4_score.score(task, raw, answers, tol)
    else:
        rows, offset = [], 0
        for part in sections(task):
            n = part["rps"] * part["seconds"]
            data = dict(raw, records=raw["records"][offset:offset+n], sent=n, planned=n)
            scored = l4_score.score(part, data, answers, tol)
            delays[part["stage"]] = scored.pop("ok_ms")
            rows.append(scored)
            offset += n
        if not offset == raw["sent"] == raw["planned"] == len(raw["records"]):
            raise ValueError("원본의 발송 수와 사진별 응답 수가 다릅니다.")
        row = rows[0] if task["kind"] == "http" else dict(
            task, stages=rows, schedule_ok=all(x["schedule_ok"] for x in rows),
            return_ge_99=rows[-1]["success_rate"] >= .99)
    row["observed"] = item["observed"]
    if "batches" in raw:
        row["batches"] = raw["batches"]
    if normalized(row) != expected:
        raise ValueError(f"원본을 재판정한 결과와 보고서가 다릅니다. {key}")
    return delays


def duration(task, data):
    """원본의 전체 경과 시간이 마지막 응답 시각보다 짧으면 중단한다."""
    elapsed = data["elapsed_s"]
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < task["seconds"]:
        raise ValueError("문맥에 맞지 않는 부하 측정 시간입니다.")
    # 발송 지연은 음수가 아니다. 응답 지연·전체 시간의 소수점 반올림에는 1ms 여유를 둔다.
    if any(i / task["rps"] + r[2] / 1000 > elapsed + .001 for i, r in enumerate(data["records"])):
        raise ValueError("원본 경과 시간이 응답 완료 시각보다 짧습니다.")
    return elapsed


def histograms(row, ok_ms=None):
    """정답 지연의 가능한 양 끝 분포를 μs로 만든다. 원본이 있으면 양 끝이 일치한다."""
    n = row["correct"]
    if ok_ms is not None:
        if len(ok_ms) != n or any(not 0 < t <= l4_score.LIMIT_MS for t in ok_ms):
            raise ValueError("정답별 원본 지연 수 또는 시간 범위를 확인하세요.")
        exact = Counter(max(1, round(x*1000)) for x in ok_ms)
        return exact, exact
    if not n:
        return Counter(), Counter()
    # 연습 도구의 순위가 같은 두 분위수는 같은 표본값이어야 한다.
    fast, slow = Counter(), Counter()
    previous, lower = 0, 1
    for p in (50, 95, 99):
        rank = min(n, max(1, round(p / 100 * n + .5)))
        us = max(1, round(row[f"p{p}_ms"] * 1000))
        if rank == previous:
            if lower != us:
                raise ValueError("동일한 순위의 지연 값이 서로 다릅니다.")
            continue
        fast[lower] += rank - previous - 1
        fast[us] += 1
        slow[us] += rank - previous
        previous, lower = rank, us
    fast[lower] += n - previous
    slow[round(l4_score.LIMIT_MS * 1000)] += n - previous
    return +fast, +slow


def ratio(n, numerator, denominator):
    """음수가 아닌 집계의 비율을 곱하고 반올림한다."""
    return (2 * n * numerator + denominator) // (2 * denominator) if denominator else 0


def scaled(histogram, n):
    """누적 분포의 순위를 보존하며 단계별 정답 수로 재가중한다."""
    total = sum(histogram.values())
    if n and not total:
        raise ValueError("정답 지연 근거가 없는 구간입니다.")
    result, seen, prev = Counter(), 0, 0
    for us, count in sorted(histogram.items()):
        seen += count
        current = ratio(n, seen, total)
        if current > prev:
            result[us] = current - prev
        prev = current
    return result


def policy_id(name, batch, policy):
    split = "-split" if policy.get("two_stage") else ""
    return f"{name}-b{batch}-p{int(policy['prefetch'])}-q{policy['queue']}{split}"


def evidence(report, tasks):
    """배치·대기·분할 설정이 하나라도 다르면 전환 기록을 공유하지 않는다."""
    scores = report["scores"]
    groups = defaultdict(dict)
    for key, t in tasks.items():
        if "policy" not in t:
            continue
        pid = policy_id(t["name"], t["batch"], t["policy"])
        groups[pid][t.get("stage", "transition")] = key
    # 로컬 자격·무실패 조건만 원래 채점기에서 가져온다. 집계 백분위로 재정렬하지 않는다.
    ranked = l4_score.rank({k: dict(v, ok_ms=[]) for k, v in scores.items()})
    ranks = {policy_id(v["name"], v["batch"], v["policy"]): v for v in ranked}
    for pid, keys in groups.items():
        t = tasks[keys["low"]]
        n, batch = t["name"], t["batch"]
        required = list(keys.values())
        sizes = (*plan.ADAPTIVE_CHECKS, batch) if n == plan.ADAPTIVE else (batch,)
        checks = {b: f"final-{n}-b{b}" for b in sizes}
        required.extend(checks.values())
        required.extend(k for k, screen in plan.screening(n) if screen["batch"] <= batch)
        reasons = []
        if "transition" not in keys or keys["transition"] not in scores:
            reasons.append("일치하는 연속 전환 없음")
        if any(k not in scores for k in required):
            reasons.append("필수 측정 누락")
        if any(k in report["invalid"] or scores.get(k, {}).get("schedule_ok") is False for k in required):
            reasons.append("발송 일정 무효")
        if pid not in ranks:
            reasons.append("기존 로컬 비교 자격 미달")
        primary = scores.get(checks[batch])
        if primary and (primary["timeouts"] or primary["accuracy"] < .95):
            reasons.append("최대 배치 1,000장 정확도 또는 시간 초과")
        yield pid, t, keys, checks, required, reasons, ranks.get(pid, {}).get("blocked_by", [])


def validation(t, row):
    name = t["name"]
    if name == plan.ADAPTIVE:
        precision = row["observed"]["precision"]
    elif name in plan.ALL_ORT:
        precision = "TensorRT FP16 허용" if name.startswith("trt-") else "CUDA TF32 비활성"
    else:
        precision = plan.variants()[name]["precision"]
    return dict(name=name, precision=precision, batch=t["batch"], **{
        k: row[k] for k in ("n", "correct", "wrong", "accuracy", "timeouts", "images_per_second", *PCTS)})


def target(name, role, validation_rows, row, guarded):
    """HTTP로 이미 관측한 오답을 독립 사건처럼 다시 곱하지 않는다."""
    accuracy = Fraction(row["correct"], row["judged"] or 1)
    if not guarded:
        return accuracy
    if name == plan.ADAPTIVE:
        sizes = (1, 2) if role == "low" else ((8,) if role in ("high", "peak") else (3, 4))
    else:
        sizes = tuple(validation_rows)
    # 고부하에서 재검사를 줄이는 후보는 그 경로 자체의 전수 결과로 감도를 계산한다.
    def validation_cases(batch):
        tested = validation_rows[batch]
        return tested.get("busy", tested) if role in ("high", "peak") else tested
    return min(accuracy, *(Fraction(validation_cases(b)["correct"], plan.COUNT) for b in sizes))


def rates(samples, checks, name, guarded):
    """정답률 민감도는 정답과 오답 사이에서만 이동하고 판정 가능한 처리량은 유지한다."""
    return {k: target(name, k, checks, row, guarded) for k, row in samples.items()}


def replay(samples, hists, accuracies, fault, transition, replace, *, onset, exclude, prices, elapsed):
    """약속한 도착률의 요청 수를 10초 창마다 보존한다. 이탈 전후 같은 배처의 근거만 쓴다."""
    start = scaling.BEGIN[fault] + onset
    stages = [{s: [] for s in sf.LOAD} for _ in range(2)]
    cache = {}
    for stage, (rpm, duration) in sf.LOAD.items():
        totals, worker_seconds = Counter(), 0
        for t in range(0, duration, WINDOW):
            now = scaling.BEGIN[stage] + t
            down = start <= now < start + replace
            removed = down and now >= start + exclude
            returned = start + replace <= now < start + replace + WINDOW
            before = scaling.count_at(t, rpm)
            sent = scaling.count_at(t + WINDOW, rpm) - before
            lost = ((before + sent) // WORKERS - before // WORKERS) if down and not removed else 0
            role = {"1": "low", "2": "low", "4": "high", "5": "peak"}.get(stage)
            if stage == "3":
                mid = "loss" if removed else "return" if returned else "before"
                role = "t-" + mid if transition else ("normal" if mid == "before" else mid)
            source = samples[role]
            # 4·5단계 이탈 시 더 높은 송신률에서 같은 대당 처리량까지만 허용한다.
            service = sent - lost
            if stage in ("4", "5"):
                # 저장된 응답 대기까지 포함하면 2초마다 매번 큐를 비우는 경우의 보수적 추산이다.
                period = elapsed.get(role, source["seconds"])
                until = worker_seconds + WINDOW * (WORKERS - int(down))
                budget = int(until * source["sent"] / period) - int(worker_seconds * source["sent"] / period)
                service = min(service, budget)
                worker_seconds = until
            prev = totals[role]
            totals[role] += service
            n = source["sent"]

            def share(numerator, denominator):
                return (ratio(totals[role], numerator, denominator)
                        - ratio(prev, numerator, denominator))

            judged = share(source["judged"], n)
            # 오답 수도 누적 판정 수에 비례시켜 한 창의 정답 수가 판정 수를 넘지 않게 한다.
            seen = ratio(totals[role], source["judged"], n)
            numerator, denom = accuracies[role].as_integer_ratio()
            ok = ratio(seen, numerator, denom) - ratio(seen-judged, numerator, denom)
            timeout = min(service - judged, share(source["timeouts"], n))
            for endpoint, windows in enumerate(stages):
                key = role, ok, endpoint
                if key not in cache:
                    cache[key] = scaled(hists[role][endpoint], ok)
                windows[stage].append(sf.Window(sent, cache[key], wrong=judged-ok, lost=lost,
                                                timeout=timeout, rejected=sent-lost-judged-timeout))
    fast, slow = (sf.grade(windows, fault, onset, *prices) for windows in stages)
    points = {k: v for k, v in slow["points"].items() if k not in PCTS}
    result = dict(fault_stage=fault, eligible=slow["eligible"], correct=slow["correct"], wrong=slow["wrong"],
                  failed=slow["failed"], accuracy=slow["accuracy"], stages=slow["stages"],
                  last_bad_window_end_s=slow["last_bad_window_end_s"], recovery_censored=slow["recovery_censored"],
                  low=slow["conservative_total"], high=fast["stage_end_total"],
                  points_excluding_latency=points,
                  latency_ms={k: [fast.get(k), slow.get(k)] for k in PCTS},
                  latency_points={k: [slow["points"][k], fast["points"][k]] for k in PCTS})
    if result["low"] is not None:
        result["performance_floor"] = round(sum(slow["points"][k] for k in ("success", "accuracy", *PCTS)), 2)
    return result


def project_one(name, checks, samples, delays, *, onset, exclude, replacements, prices, elapsed):
    hists = {k: histograms(row, delays.get(k)) for k, row in samples.items()}
    trials = defaultdict(list)
    periods = ({}, elapsed) if elapsed else ({},)
    for period, guarded, transition, replace in product(periods, (False, True), (True, False), replacements):
        accuracy = rates(samples, checks, name, guarded)
        for fault in sf.LOAD:
            r = replay(samples, hists, accuracy, fault, transition, replace,
                       onset=onset, exclude=exclude, prices=prices, elapsed=period)
            trials[fault].append(dict(r, validation_guard=guarded, continuous=transition,
                                      replace_s=replace, include_drain=bool(period)))
    by_fault = {}
    for stage, rows in trials.items():
        valid = [r for r in rows if r["low"] is not None]
        bounds = None
        if valid:
            worst = min(valid, key=lambda x: (x["low"], x["performance_floor"], -x["latency_ms"]["p95_ms"][1]))
            bounds = dict(low=worst["low"], high=max(x["high"] for x in valid),
                          performance_floor=worst["performance_floor"], p95_ceiling=worst["latency_ms"]["p95_ms"][1])
        fields = ("validation_guard", "continuous", "replace_s", "include_drain", "low", "high", "accuracy",
                  "correct", "wrong", "failed", "recovery_censored", "last_bad_window_end_s")
        by_fault[stage] = dict(cases=len(rows), eligible_cases=sum(r["eligible"] for r in rows),
                               gradable_cases=len(valid), bounds=bounds, reference=rows[0],
                               sensitivity=[{k: r[k] for k in fields} for r in rows[1:]])
    all_valid = all(r["gradable_cases"] == len(trials[k]) for k, r in by_fault.items())
    outcome = dict(by_fault=by_fault, all_gradable=all_valid)
    if all_valid:
        lows = [r["bounds"]["low"] for r in by_fault.values()]
        outcome.update(low=min(lows), high=max(r["bounds"]["high"] for r in by_fault.values()),
                       median_floor=median(lows))
    return outcome


def project(report, *, raw=None, package=None, onset=0, exclude=10, replacements=(300, 120)):
    """요청·정책별 실측과 8대 환산 결과를 구분한다. 배포용 승자를 생성하지 않는다."""
    if (not replacements or any(type(t) is not int or t < 0 or t % WINDOW
                               for t in (onset, exclude, *replacements))
            or onset >= min(d for _, d in sf.LOAD.values()) or exclude > min(replacements)):
        raise ValueError("장애·제외·복귀 시각은 유효한 10초 경계로 지정하세요.")
    report = normalized(report)
    configs, tasks = validate_report(report)
    if package is not None:
        manifest = l4_bundle.verify(Path(package))
        if sweep.state_for(manifest, False) != report["state"]:
            raise ValueError("측정 패키지와 보고서가 일치하지 않습니다.")
    if raw is not None:
        raw = Path(raw)
        if read_record(raw, "state.gz") != report["state"]:
            raise ValueError("원본 디렉터리와 보고서가 다른 측정입니다.")
        answers, tolerance = l4_bundle.answers()
    schedule = scaling.schedule(scaling.GUARD_RULE, scaling.Clock())
    if any(schedule.available(scaling.BEGIN[s] + t) != WORKERS
           for s, (_, duration) in sf.LOAD.items() for t in range(0, duration, WINDOW)):
        raise ValueError("부하 중 8대 유지 가정과 현재 용량 정책이 일치하지 않습니다.")
    prices = schedule.prices()
    scores = report["scores"]
    validations = {k: validation(tasks[k], row) for k, row in scores.items() if row["kind"] == "validation"}
    candidates, excluded, restored, durations = {}, {}, {}, {}
    for pid, t, keys, checks, required, reasons, blocked in evidence(report, tasks):
        if reasons:
            excluded[pid] = reasons
            continue
        if raw is not None:
            for k in required:
                if k not in restored:
                    item = read_record(raw, k + ".json.gz")
                    task = tasks[k]
                    restored[k] = recheck(item, report, k, task, configs[task["name"]], answers, tolerance)
                    if task.get("stage") in ("high", "peak") and "elapsed_s" in item["data"]:
                        durations[k] = duration(task, item["data"])
        samples, delays = {}, {}
        for role, key in keys.items():
            rows = scores[key]["stages"] if role == "transition" else [scores[key]]
            for row in rows:
                label = ("t-" if role == "transition" else "") + row["stage"]
                samples[label] = row
                if raw is not None:
                    delays[label] = restored[key][row["stage"]]
        elapsed = {role: durations[k] for role, k in keys.items() if k in durations}
        if elapsed and set(elapsed) != {"high", "peak"}:
            raise ValueError("고부하 두 구간 중 한 구간에만 실행 시간이 있습니다.")
        data = project_one(t["name"], {b: validations[k] for b, k in checks.items()}, samples, delays,
                           onset=onset, exclude=exclude, replacements=replacements, prices=prices, elapsed=elapsed)
        fields = ("rps", "seconds", "offset", "planned", "sent", "correct", "wrong", "failed", "timeouts",
                  "http_503", "transport_errors", "accuracy", "success_rate", *PCTS)
        candidates[pid] = dict(name=t["name"], policy=t["policy"], validation_keys=list(checks.values()),
                               measured_elapsed_s=elapsed,
                               blocked_by=blocked, observed={k: {f: r[f] for f in fields}
                                                            for k, r in samples.items()}, **data)
    ranked = sorted((k for k, c in candidates.items() if c["all_gradable"]),
                    key=lambda k: (-candidates[k]["low"], -candidates[k]["median_floor"], k))
    by_fault = {}
    for stage in sf.LOAD:
        def order(k):
            r = candidates[k]["by_fault"][stage]["bounds"]
            return -r["low"], -r["performance_floor"], r["p95_ceiling"], k
        valid = [k for k, c in candidates.items()
                 if c["by_fault"][stage]["gradable_cases"] == c["by_fault"][stage]["cases"]]
        by_fault[stage] = sorted(valid, key=order)
    return dict(
        mode="local_projection_only", source_state=report["state"], source_complete=report["complete"],
        raw_rechecked=len(restored), package_verified=package is not None,
        delay_basis="원본 정답 지연" if raw is not None else "구간별 순위 제약에서 도출한 범위",
        guard8=dict(workers=WORKERS, scored_usd=prices[0], idle_usd_per_min=prices[1],
                    actions=schedule.actions, security_assumed=15, operations_assumed=5),
        fault=dict(onset_s=onset, exclude_s=exclude, replacements_s=list(replacements)),
        scored_requests=sf.REQUESTS, validations=validations, candidates=candidates, excluded=excluded,
        ranking=ranked, ranking_by_fault=by_fault,
        notes=[
            "공식 점수·배포 판정이 아닌 단일 L4 반복 모의다. 원본 미지정 시 입력 보고서의 판정을 신뢰한다.",
            "단일 정책의 6개 HTTP, 전환 3구간, 같은 엔진·배치의 사전 및 1,000장 검사만 사용한다.",
            "blocked_by는 기존 무실패 조건의 미달 사유다. 모의 순위로 이를 해제하지 않는다. 미완성 집계는 진단만 가능하다.",
            "요청은 단계별 500·9000·50000·500000·1800000건이다. 단계 전환 직전의 대기 중 유실은 미반영이다.",
            "1·2단계에는 대당 1건/초 표본 2개를 공용한다. 실제 0.21·2.08건/초는 측정하지 않았다.",
            "3단계는 21→24→21건/초의 10초 연속·2초 독립 측정 결과를 각각 적용한다. 복귀 첫 창만 return을 사용한다.",
            "4·5단계에는 209·750건/초의 2초 표본을 반복한다. 7대 구간도 대당 판정 처리량은 표본을 넘지 않는다.",
            "원본 elapsed_s가 있으면 include_drain에서 마지막 응답을 기다리는 시간까지 매번 포함한다. 실제 장기 처리량은 미측정이다.",
            "대수는 초기 8, 분당 250건 확장, 20분 저부하·급감 시 2대다. 종료된 한 대도 대체 중 과금한다.",
            "제외 전 1/8 유실 뒤 7대 균등 분산을 가정한다. rejected는 시간 초과·종료 유실 외의 모든 실패다.",
            "validation_guard는 HTTP 조건부 정확도를 해당 검증 정확도와 비교해 낮은 값을 적용한다. 실패율은 유지한다.",
            "적응형 검증은 저부하 FP32 배치 1·2, 중부하 FP16 3·4 중 최저, 고부하 FP16 8을 적용한 민감도다.",
            "정답 지연은 정책·구간별 정답 수로 재가중한다. 원본이 없으면 p50·95·99 순위와 1μs~10초 범위만 가정한다.",
            "10장의 정확도 5점과 5장의 95% 순위 자격을 모두 반영한다. 보안·운영은 합계 15점으로 가정한다.",
            "reference는 연속 측정, HTTP 판정률, 첫 교체 시각을 쓴다. 마지막 창이 99% 미만이면 하단 합계에서 복구 점수를 뺀다.",
            "범위는 지연·복구·부하 가정에 따른 비교이며 통계적 신뢰구간이 아니다. 지속 처리량과 AWS 전송 지연은 미확인이다.",
            "장애별 순위는 해당 단계의 전 경우 자격이 있는 후보만 하단 합계·성능·p95로 정렬한다.",
            "종합 순위는 다섯 단계 모두 통과한 후보의 하단 최저·중앙값 순이다. 범위가 겹치면 우열이 확정되지 않는다.",
            "검증 지연은 직접 추론 배치별 값이다. 응답 지연은 판정된 정답만 쓰며 배치 지연을 다시 더하지 않는다.",
            "짧은 실측의 실패·오답 비율은 10초 창마다 누적 수로 재분배한다. 표본 추출 오차나 사진별 오류 연속성은 미반영이다.",
        ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="l4_session.collect로 만든 report.json")
    parser.add_argument("--raw", "--results", type=Path, help="회수한 원본 out/L4 디렉터리")
    parser.add_argument("--bundle", type=Path, help="원본 측정 패키지 무결성 추가 대조")
    parser.add_argument("--onset", type=int, default=0)
    parser.add_argument("--exclude", type=int, default=10)
    parser.add_argument("--replace", type=int, nargs="+", default=[300, 120])
    args = parser.parse_args()
    try:
        result = project(json.loads(args.report.read_text(encoding="utf-8")), raw=args.raw, package=args.bundle,
                         onset=args.onset, exclude=args.exclude, replacements=args.replace)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    except (ValueError, KeyError, TypeError, IndexError, OSError, *sweep.BROKEN_RECORD) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
