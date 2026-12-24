"""오프라인에서 후보 HTTP 원본의 시각·상태를 다시 검사하고 연습 정답과 비교한다."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import l4_bundle
import l4_focus_report as judge
import l4_sweep as sweep
import live_http as live


NS = live.NS
NOTES = (
    "동일 호스트의 후보 HTTP 측정이다. 실제 인스턴스 중단·복구나 시험 점수를 측정하지 않는다.",
    "전환은 10초씩 21→24→21건/초다. 전체 정확도는 이번에 응답한 연습 표본을 기준으로 한다.",
    "wrong은 ID·형식 오류를 포함한다. failed는 보낸 뒤 판정하지 못한 건이며 unsent는 따로 센다.",
    "status_codes의 0은 연결·전송 오류 또는 시간 제한이다. 정답 응답만 지연 백분위에 포함한다.",
)


def reference():
    # 파일 순서 검증은 로컬의 동일한 묶음 로더를 사용한다. 입력 사진과 정답은 요약에 넣지 않는다.
    answers, tolerance = l4_bundle.answers()
    items, _ = l4_bundle._items()
    return answers, tolerance, live.digest(path.read_bytes() for path, _ in items)


def _require(condition):
    if not condition:
        raise ValueError("측정 원본의 설정·시각·상태 또는 요청 순서가 다릅니다.")


def _read(folder, name, digest=None):
    path = folder / name
    _require(not path.is_symlink() and path.is_file())
    if digest is not None:
        _require(digest == live.sha(path))
    data = sweep.read(path)
    _require(isinstance(data, dict))
    return data


def _event(row, cutoff, elapsed, *, health=False):
    sent, end, status, reason = row[:4]
    limit = (live.HEALTH_SECONDS if health else live.http.TIMEOUT) * NS
    _require(all(type(v) is int for v in (sent, end, status)) and 0 <= sent < cutoff
             and sent < end <= elapsed and (status == 0 or 100 <= status <= 599))
    if end >= cutoff:
        _require(status == 0 and reason == "deadline")
    elif end-sent > limit:
        _require(status == 0 and reason == "timeout")
    elif status == 0:
        _require(reason in ("transport", "timeout") or reason == "deadline" and cutoff-sent < limit)
    elif status != 200:
        _require(reason == "http")
    else:
        _require(reason == "ok" or not health and reason in ("format", "id_mismatch"))


def _health(startup, probes, base, budget, elapsed):
    cutoff = min(budget, live.READY_SECONDS*NS)
    _require(type(startup) is list and type(probes) is list)
    for i, row in enumerate(startup):
        _require(type(row) is list and len(row) == 4)
        _event(row, cutoff, elapsed, health=True)
        if i:
            _require(startup[i-1][2] != 200 and row[0] >= startup[i-1][1] + NS)
    ready = bool(startup and startup[-1][2] == 200)
    _require(ready or elapsed >= cutoff)
    if base is None:
        _require(not probes and (not ready or elapsed >= budget))
    else:
        _require(ready and type(base) is int and startup[-1][1] <= base <= elapsed)
        duration = sum(row[2] for row in live.stages())
        _require(elapsed >= min(base + duration*NS, budget) and len(probes) <= duration//live.PROBE_SECONDS+1)
        previous = base
        for i, row in enumerate(probes):
            _require(type(row) is list and len(row) == 5)
            target = row[0]
            _event(row[1:], budget, elapsed, health=True)
            _require(type(target) is int and target == base + i*live.PROBE_SECONDS*NS
                     and row[1] >= max(previous, target))
            previous = row[2]
    return dict(startup_attempts=len(startup), startup_codes=dict(Counter(str(r[2]) for r in startup)),
                startup_issues=dict(Counter(r[3] for r in startup)), issues=dict(Counter(r[4] for r in probes)),
                max_delay_ms=max(((r[1]-r[0])/1e6 for r in probes), default=None),
                max_latency_ms=max(((r[2]-r[1])/1e6 for r in probes), default=None))


def _section(spec, rows, answers, tolerance):
    label, rate, seconds, offset = spec
    planned = rate * seconds
    task = dict(kind="http", name="live", stage=label, batch=1, policy={}, rps=rate, seconds=seconds, offset=offset)
    lag = max((row[3] - row[2] for row in rows), default=0)
    reasons = Counter(row[6] for row in rows)
    valid = len(rows) == planned and lag <= NS and not reasons["deadline"]
    records = [[r[1], r[5], (r[4]-r[3])/1e6, r[7], r[8]] for r in rows]
    data = dict(records=records, planned=planned, sent=len(rows), max_send_lag_ms=lag/1e6,
                expired=bool(reasons["deadline"]), schedule_ok=valid)
    if valid:
        score, delays = judge.score(task, data, answers, tolerance)
        good = delays[label]
    else:
        # 미발송·지연 초과가 있어도 잔여 응답을 숨기지 않는다. 유효한 측정으로 인정하지 않는다.
        score = judge.scorer.score(task, data, answers, tolerance)
        good = score.pop("ok_ms")
    _require(score["bad_format"] == reasons["format"] + reasons["id_mismatch"])
    fields = ("rps", "seconds", "sent", "planned", "schedule_ok", "status_codes", "judged", "correct", "wrong",
              "bad_format", "failed", "accuracy", "success_rate", "http_503", "http_504", "p50_ms", "p95_ms", "p99_ms")
    result = {k: score[k] for k in fields}
    result["status_codes"] = {str(k): v for k, v in result["status_codes"].items()}
    result.update(unsent=planned-len(rows), max_send_lag_ms=lag/1e6 if rows else None,
                  late=sum(r[3]-r[2] > NS for r in rows), id_mismatch=reasons["id_mismatch"],
                  malformed=reasons["format"], transport_errors=reasons["transport"],
                  client_timeouts=reasons["timeout"], deadline_errors=reasons["deadline"],
                  timeouts=reasons["timeout"] + score["http_504"], correct_rps=len(good)/seconds if valid else None)
    return result, good


def _verify_rows(raw, targets, base, elapsed, budget, previous):
    _require(type(raw) is list and len(raw) <= len(targets))
    for r, (_, seq, index, offset) in zip(raw, targets):
        _require(type(r) is list and len(r) == 9 and all(type(k) is int for k in r[:3])
                 and r[:3] == [seq, index, base+offset])
        _event(r[3:7], budget, elapsed)
        _require(r[3] >= max(previous, r[2]))
        previous = r[3]
        if r[6] == "ok":
            _require(r[7] is not None and r[8] is not None)
        else:
            _require(r[7] is None and r[8] is None)
    return previous


def review(folder):
    _require(not folder.is_symlink() and folder.is_dir())
    summary = _read(folder, "summary.gz")
    state, base, elapsed, hashes = (summary[k] for k in ("state", "base_ns", "elapsed_ns", "files"))
    _require(set(summary) == {"state", "base_ns", "elapsed_ns", "files", "health", "stats"}
             and set(state) == {"run", "version", "inputs", "plan", "deadline_s"}
             and type(state["version"]) is int and state["version"] == live.VERSION
             and re.fullmatch("[a-f0-9]{32}", state["run"]) and state["plan"] == sweep.fingerprint(live.stages())
             and type(elapsed) is int and elapsed > 0 and type(state["deadline_s"]) is int
             and 1 <= state["deadline_s"] <= 1800 and isinstance(hashes, dict))
    budget = state["deadline_s"] * NS
    expected = {"startup.gz"}
    if base is not None:
        expected.update(label + ".json.gz" for label, *_ in live.stages())
    _require(set(hashes) == expected and {p.name for p in folder.glob("*.gz")} == expected | {"summary.gz"})
    startup_record = _read(folder, "startup.gz", hashes["startup.gz"])
    _require(set(startup_record) == {"state", "startup"}
             and sweep.fingerprint(startup_record["state"]) == sweep.fingerprint(state))
    startup, probes = startup_record["startup"], summary["health"]
    health = _health(startup, probes, base, budget, elapsed)
    answers, tolerance, signature = reference()
    _require(len(answers) == live.plan.COUNT and state["inputs"] == signature)
    stages, timings, compact = {}, [], {}
    planned = {label: [] for label, *_ in live.stages()}
    for target in live.targets():
        planned[target[0]].append(target)
    previous, missing = 0, False
    for spec in live.stages():
        label = spec[0]
        raw = []
        if base is not None:
            path = label + ".json.gz"
            source = _read(folder, path, hashes[path])
            _require(set(source) == {"state", "stage", "records"} and source["stage"] == label
                     and sweep.fingerprint(source["state"]) == sweep.fingerprint(state))
            raw = source["records"]
        _require(not missing or not raw)
        previous = _verify_rows(raw, planned[label], base, elapsed, budget, previous)
        missing = len(raw) < len(planned[label])
        compact[label] = [row[:7] for row in raw]
        stage, good = _section(spec, raw, answers, tolerance)
        # 마지막 확인 요청은 전 구간 종료 직후 별도로 집계한다.
        if base is not None:
            start = base + planned[label][0][-1]
            stage["health_codes"] = dict(Counter(str(p[3]) for p in probes if start <= p[0] < start+spec[2]*NS))
        timings.extend(good)
        stages[label] = stage
    stats = live._stats(startup, base, compact, probes, elapsed, budget)
    _require(sweep.fingerprint(stats) == sweep.fingerprint(summary["stats"]))
    totals = {key: sum(s[key] for s in stages.values()) for key in (
        "correct", "wrong", "judged", "failed", "bad_format", "id_mismatch", "malformed", "late",
        "http_503", "http_504", "transport_errors", "client_timeouts", "deadline_errors", "timeouts")}
    judged, correct = totals["judged"], totals["correct"]
    _require(correct == len(timings) and judged + totals["failed"] == stats["sent"])
    totals.update(accuracy=correct/judged if judged else None, success_rate=correct/stats["sent"] if stats["sent"] else None,
                  **judge.scorer._percentiles(timings))
    if not stats["ready"]:
        status = "not_ready"
    elif not stats["schedule_ok"]:
        status = "invalid_schedule"
    elif not stats["probe_ok"]:
        status = "unhealthy"
    elif totals["failed"] or totals["wrong"]:
        status = "failures"
    else:
        status = "clean"
    return dict(status=status, notes=NOTES, capture=stats, health=health, totals=totals, stages=stages)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    try:
        result = review(args.out)
    except sweep.BROKEN_RECORD + (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError,
                                 OverflowError, RecursionError, SystemExit):
        result = dict(status="invalid_evidence")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True))
    return {"clean": 0, "failures": 1}.get(result["status"], 2)


if __name__ == "__main__":
    raise SystemExit(main())
