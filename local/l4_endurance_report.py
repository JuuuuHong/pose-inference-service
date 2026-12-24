"""한 서버에서 연속 요청을 처리한 원본과 1,000장 직접 측정의 실행 조건을 대조한다."""
import argparse
from array import array
import base64
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import zlib

import fleet_trials
import l4_bundle as bundle
import l4_continuous_report as continuous
import l4_endurance as protocol
import l4_errors
import l4_focus_report as judge
import l4_projection as projection
import l4_sweep as sweep
import request_rate
import sustained_http as bench
import sustained_review


class Responses:
    """원본의 사진 순번·응답 코드 두 열만 남겨 실행 수와 한 번 더 대조한다."""
    def __init__(self):
        self.images = array("H")
        self.status = array("H")

    def __len__(self):
        return len(self.images)

    def __iter__(self):
        return zip(self.images, self.status, strict=True)

    def add(self, rows):
        self.images.extend(r[0] for r in rows)
        self.status.extend(r[1] for r in rows)


def _read(folder, name, receipts):
    """실제로 파싱한 바이트의 영수증을 남긴다. 중복 키로 가려진 값은 허용하지 않는다."""
    path = folder / name
    if folder.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError(f"원본 기록이 없거나 연결 경로입니다. {name}")
    try:
        raw = path.read_bytes()
        record = json.loads(gzip.decompress(raw), object_pairs_hook=continuous._unique)
    except (OSError, EOFError, ValueError, RecursionError, zlib.error) as exc:
        raise ValueError(f"연속 측정 기록을 읽을 수 없습니다. {name}") from exc
    if not isinstance(record, dict):
        raise ValueError(f"측정 기록 형식이 다릅니다. {name}")
    if receipts is not None:
        receipts[name] = hashlib.sha256(raw).hexdigest()
    return record


def inputs(package, folder, rehearsal, *, receipts=None):
    manifest = bundle.verify(package)
    state = _read(folder, "state.gz", receipts)
    expected = protocol.identity(manifest, state["source"], state["candidate"], rehearsal)
    if sweep.fingerprint(state) != sweep.fingerprint(expected):
        raise ValueError("묶음, 실행 모드, 표본 계획 또는 대상 정책이 다릅니다.")
    _, task, config, policy = protocol.selection(state["source"], state["candidate"])
    start, end = (_read(folder, key, receipts) for key in ("initial.gz", "summary.gz"))
    if (sweep.fingerprint(start["task"]) != sweep.fingerprint(task)
            or sweep.fingerprint(config) != sweep.fingerprint(start["config"])
            or sweep.fingerprint(start["state"]) != sweep.fingerprint(expected)
            or any(sweep.fingerprint(start[k]) != sweep.fingerprint(end[k])
                   for k in ("state", "config", "placement", "runtime", "startup_s"))):
        raise ValueError("직접 추론과 부하 측정의 모델·기동 정보가 일치하지 않습니다.")
    if (type(start["startup_s"]) not in (int, float)
            or not math.isfinite(start["startup_s"]) or start["startup_s"] <= 0):
        raise ValueError("기동 시간이 잘못되었습니다.")
    if "arrival_trace" in start or ("arrival_trace" in end) != (state["source"] == "surge"):
        raise ValueError("접수 전환 실험의 HTTP 요약에만 도착 기록이 필요합니다.")
    reserve = state["source"] == "reserve"
    if "reserve_mock" in start or ("reserve_mock" in end) != (reserve and rehearsal):
        raise ValueError("모의 경로 기록과 실제 실행 기록이 섞였습니다.")
    for record in (start, end):
        expected_trace = reserve and (record is end or not rehearsal)
        data = record.get("data", {})
        if reserve and (not isinstance(data, dict) or not isinstance(record.get("observed"), dict)
                        or {"arrivals", "decisions"}.intersection(record["observed"])):
            raise ValueError("도착 시각과 선택 원본은 연속 측정의 원본 데이터에만 들어갑니다.")
        if expected_trace:
            if (not isinstance(data.get("arrivals"), list) or not isinstance(data.get("decisions"), list)
                    or record.get("reserve_trace_sha256") != protocol.trace_digest(state, data)):
                raise ValueError("도착 시각과 배치 선택 원본이 누락되거나 변경됐습니다.")
        elif "reserve_trace_sha256" in record or reserve and ("arrivals" in data or "decisions" in data):
            raise ValueError("예비 경로의 관측 기록 위치가 다릅니다.")
    if state["source"] in ("surge", "branches", "reserve"):
        server = {k: v for k, v in policy.items() if k not in ("busy_wait_ms", "strategy", "spare")}
        if reserve:
            server["track_backlog"] = True
        if sweep.fingerprint(end["data"].get("server_policy")) != sweep.fingerprint(server):
            raise ValueError("실제 HTTP 서버의 시작 설정이 계획과 다릅니다.")
    return state, start, end, task, config, policy


def _replay(state, end, rehearsal):
    """발송 순서나 응답 순서가 아니라 서버가 실제로 받은 순서로 혼잡 전환을 재현한다."""
    trace, summary = end["arrival_trace"], end["data"]
    plan = bench.describe(protocol.WORKER, bench.QUICK if rehearsal else bench.FULL)
    n = plan["planned"]
    size = n * protocol.ARRIVAL.size
    elapsed = summary.get("elapsed_s")
    if (not isinstance(trace, dict) or set(trace) != {"events", "sha256"}
            or not isinstance(trace["events"], str) or len(trace["events"]) != 4 * ((size + 2) // 3)
            or summary.get("sent") != n or type(elapsed) not in (int, float)
            or not math.isfinite(elapsed) or elapsed < plan["seconds"]):
        raise ValueError("서버 도착 기록의 크기·요청 수·경과 시간이 다릅니다.")
    raw = base64.b64decode(trace["events"], validate=True)
    digest = hashlib.sha256(sweep.fingerprint(state).encode() + raw).hexdigest()
    if (len(raw) != size or trace["sha256"] != digest
            or base64.b64encode(raw).decode("ascii") != trace["events"]):
        raise ValueError("서버 도착 기록의 내용이나 실행 조건이 변조되었습니다.")
    routes = request_rate.Routes("normal", "busy")
    counts = dict(normal=0, busy=0)
    wait = state["policy"].get("busy_wait_ms")
    first = None
    for now, queue, delay in protocol.ARRIVAL.iter_unpack(raw):
        if first is None:
            first = now
        mode = routes.arrival(now)
        counts[mode] += 1
        expected = (-1, -1) if wait is None else ((1, wait) if mode == "busy" else (2, 0))
        if (queue, delay) != expected or now - first > elapsed + 1e-6:
            raise ValueError("실제 도착 간격에 따른 접수 한도나 적용 시간이 일치하지 않습니다.")
    report = routes.report()
    transitions = {k: report[k] for k in ("arrivals", "entered", "left", "final")}
    if not rehearsal:
        execution = end["observed"].get("execution", {})
        if any(execution.get("routes", {}).get(k) != v for k, v in transitions.items()):
            raise ValueError("실제 HTTP 도착과 엔진의 부하 전환 기록이 다릅니다.")
        if wait is not None and any(execution.get("admission", {}).get(k) != v for k, v in counts.items()):
            raise ValueError("서버의 접수 한도별 도착 수와 모델 관측 수가 다릅니다.")
    return dict(**transitions, **counts, busy_wait_ms=wait, sha256=digest)


def _reserve_counts(end, rehearsal):
    """요청별 시각이나 큐의 원본은 반환하지 않고 두 한도별 건수만 남긴다."""
    execution = end["reserve_mock"] if rehearsal else end["observed"]["execution"]
    routes = execution["routes"]
    counts = {k: routes[k] for k in ("arrivals", "entered", "left", "final")}
    counts.update({k: execution["admission"][k] for k in ("normal", "busy", "busy_wait_ms")})
    return dict(counts, rescued=execution["demand"]["rescued"], sha256=end["reserve_trace_sha256"])


def _replay_reserve_mock(task, policy, end):
    """모의 서버에서도 실제 도착, 배치 크기, 검출 시 대기 건수와 선택을 순서대로 확인한다."""
    import l4_reserve_report
    data = end["data"]
    http = dict(name=task["name"], kind="http", stage="duration", batch=task["batch"], policy=policy)
    try:
        execution = end["reserve_mock"]
        elapsed = data["elapsed_s"]
        if (type(elapsed) not in (int, float) or not math.isfinite(elapsed)
                or elapsed < bench.describe(protocol.WORKER, bench.QUICK)["seconds"]):
            raise ValueError("모의 HTTP 워커 실행 시간이 짧거나 유효하지 않습니다.")
        if (set(execution) != {"routes", "demand", "admission", "batches"}
                or set(execution["admission"]) != {"normal", "busy", "busy_wait_ms", "normal_queue", "busy_queue"}
                or any(type(n) is not int or n < 0 for n in execution["admission"].values())
                or execution["admission"]["busy_wait_ms"] != policy["busy_wait_ms"]
                or execution["admission"]["normal_queue"] != 2 or execution["admission"]["busy_queue"] != 1):
            raise ValueError("모의 엔진 실행 기록 또는 접수 정책이 다릅니다.")
        l4_reserve_report.replay(http, data, execution)
        batches = Counter(execution["batches"]["normal"]) + Counter(execution["batches"]["busy"])
        if sweep.fingerprint(batches) != sweep.fingerprint(data["batches"]):
            raise ValueError("모의 HTTP와 경로별 배치 집계가 다릅니다.")
        return _reserve_counts(end, True)
    except (KeyError, TypeError, AttributeError, OverflowError, IndexError) as exc:
        raise ValueError("모의 도착 기록이나 배치 경로가 불완전합니다.") from exc


def rehearse(package, source, policy):
    # 리허설은 실행 경로, 발송 순서와 파일 완결성만 본다. 모의 좌표를 점수로 바꾸지 않는다.
    path = package.resolve()
    manifest = bundle.verify(path)
    expected = protocol.identity(manifest, source, policy, True)
    folder = path / "out" / "rehearsal"
    subprocess.run([sys.executable, "-B", str(path / "l4_endurance.py"), "--source", source,
                    "--policy", policy, "--rehearse"], check=True, timeout=90)
    return review_rehearsal(path, folder, expected)


def review_rehearsal(path, folder, expected):
    state, start, end, task, config, settings = inputs(path, folder, True)
    if (state != expected or start["runtime"] != {"device": "mock"} or start["observed"]
            or end["observed"] or start["data"] != {"checked": 1000} or start["placement"]):
        raise ValueError("리허설에 실제 측정 정보가 있습니다.")
    summary = end["data"]
    plan = bench.describe(protocol.WORKER, bench.QUICK)
    n = plan["planned"]
    if (summary["expired"] or not summary["schedule_ok"] or summary["sent"] != n
            or summary["planned"] != n or summary["parts"] != len(plan["stages"])):
        raise ValueError("짧은 모의 실행을 완주하지 못했습니다.")
    total = 0
    codes = Counter()
    worst = 0
    for i, row in enumerate(plan["stages"]):
        part = projection.read_record(folder, f"part-{i:04d}.json.gz")
        if (part["state"] != expected or part["part"] != i or part["stage"] != row["stage"]
                or part["seconds"] != row["seconds"] or part["start_s"] != row["start_s"]
                or len(part["records"]) != row["planned"]):
            raise ValueError("리허설 시간표와 실제 파일이 다릅니다.")
        for index, status, ms, xy, xyz, lag in part["records"]:
            # 실제 고부하 전송 때는 모의 모델도 과부하를 거절할 수 있다. 좌표와 분리해 실패로 집계한다.
            if (index != total % 1000 or not 0 <= lag <= 1000 or not 0 <= ms <= 10000
                    or status not in (200, 503)
                    or status == 503 and (xy is not None or xyz is not None or row["stage"] not in ("4", "5"))
                    or status == 200 and (xy != [[0, 0]] * 133 or xyz != [[0, 0, 0]] * 133)):
                raise ValueError("리허설 입력과 반환 순서 확인 실패")
            total += 1
            codes[str(status)] += 1
            worst = max(lag, worst)
    if (total != n or codes != summary["status_codes"] or worst != summary["max_send_lag_ms"]
            or sum(int(k) * v for k, v in summary["batches"].items()) != codes["200"]):
        raise ValueError("모의 실행 요청 수가 다릅니다.")
    extra = dict(arrivals=_replay(state, end, True)) if state["source"] == "surge" else {}
    if state["source"] == "reserve":
        extra["arrivals"] = _replay_reserve_mock(task, settings, end)
    return dict(state=state, verified=total, parts=len(plan["stages"]), status_codes=dict(codes), **extra,
                failed=codes["503"], all_served=codes["200"] == n, accounting_verified=True)


def collect(package, folder):
    receipts = {}
    state, start, end, task, config, policy = inputs(package, folder, False, receipts=receipts)
    _, validate = fleet_trials.protocol(state["source"])
    if start["runtime"]["device"].split()[-1] != "L4":
        raise ValueError("L4 실측 기록이 필요합니다.")
    answers, tol = bundle.answers()

    def check(record, check_task, data):
        obs = dict(record["observed"], startup_s=record["startup_s"], placement=record["placement"])
        validate(dict(state=state, task=check_task, config=config, runtime=record["runtime"],
                      data=data, observed=obs))

    check(start, task, start["data"])
    arrivals = _replay(state, end, False) if state["source"] == "surge" else None
    direct, _ = judge.score(task, start["data"], answers, tol)
    distances = l4_errors.distances(start["data"]["predictions"], answers)
    metrics = l4_errors.analyze({task["name"]: distances}, tol)
    status = Responses()
    report = continuous.collect(folder, state, end["data"], answers, tol, on_chunk=status.add,
                                worker_index=protocol.WORKER, interval=protocol.INTERVAL)
    http = dict(name=task["name"], kind="http", stage="duration", batch=task["batch"], policy=policy)
    check(end, http, dict(end["data"], records=status, admission_ms=policy["admission_ms"]))
    if state["source"] == "reserve":
        # 방금 호출한 전용 검사기가 전수 검사와 HTTP 원본을 각각 재생했다.
        arrivals = _reserve_counts(end, False)
    if Counter(map(str, status.status)) != end["data"]["status_codes"]:
        raise ValueError("보존한 HTTP 응답 코드 수가 집계와 다릅니다.")
    if arrivals is not None:
        report["settings"]["arrivals"] = arrivals
    review = sustained_review.review(report)
    return dict(state=state, runtime=start["runtime"], placement=start["placement"],
                startup_s=start["startup_s"], receipts=receipts, direct=direct, distances=metrics,
                direct_observed=start["observed"], http_observed=end["observed"], report=report, review=review,
                note="8대에 고르게 분배한 0번 인스턴스 몫을 단일 L4에서만 재현했다. 실제 장애와 AWS 비용은 측정하지 않았다.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("pack", "rehearse", "collect"))
    p.add_argument("package", type=Path)
    p.add_argument("--results", type=Path)
    p.add_argument("--source", choices=protocol.SERIES)
    p.add_argument("--policy")
    args = p.parse_args()
    if args.action == "collect":
        if not args.results:
            p.error("회수한 원본 경로가 필요합니다.")
        data = collect(args.package, args.results)
    else:
        if not args.source or not args.policy:
            p.error("계열과 정책을 모두 지정하세요.")
        protocol.selection(args.source, args.policy)
        if args.action == "pack":
            manifest = bundle.build(args.package, onnx=True, suite=protocol.SUITE)
            data = dict(files=len(manifest["files"]), **protocol.identity(manifest, args.source, args.policy, True))
        else:
            data = rehearse(args.package, args.source, args.policy)
    print(json.dumps(data, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
