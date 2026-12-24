"""단일 L4의 연속 HTTP 기록을 원래 발송 순서로 읽고 로컬 연습 정답만으로 판정한다."""
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import zlib

if __package__:
    from . import l4_score, sustained_http as bench, sustained_review as review
else:
    import l4_score
    import sustained_http as bench
    import sustained_review as review


def _number(value):
    return type(value) in (int, float) and 0 <= value < math.inf


def _canonical(item):
    # 파이썬에서는 False와 0이 같아도 측정 조건의 자료형은 구분한다.
    return json.dumps(item, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("중복 JSON 키가 있는 측정 기록입니다.")
    return obj


def _read(path, state_key, number, segment, offset, seconds, planned):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"연속 측정 조각이 일반 파일이 아닙니다. {number}")
    try:
        raw = path.read_bytes()
        data = json.loads(gzip.decompress(raw), object_pairs_hook=_unique)
    except (OSError, EOFError, ValueError, RecursionError, zlib.error) as exc:
        raise ValueError(f"연속 측정 조각을 열 수 없습니다. {number}") from exc
    expected = dict(part=number, stage=segment.name, start_s=segment.start + offset, seconds=seconds)
    if (not isinstance(data, dict) or set(data) != set(expected) | {"state", "records"}
            or _canonical(data["state"]) != state_key
            or any(type(data[k]) is not type(v) or data[k] != v for k, v in expected.items())
            or not isinstance(data["records"], list) or len(data["records"]) != planned):
        raise ValueError(f"실험·구간·발송 건수와 맞지 않는 조각입니다. {number}")
    return data["records"], hashlib.sha256(raw).hexdigest()


def _counts(table, allowed):
    normalized = {}
    if not isinstance(table, dict):
        raise ValueError("건수 표가 필요합니다.")
    for key, count in table.items():
        value = str(key)
        if (type(key) not in (int, str) or value not in allowed or value in normalized
                or type(count) is not int or count <= 0):
            raise ValueError("집계 키가 잘못되었거나 건수가 양의 정수가 아닙니다.")
        normalized[value] = count
    return normalized


def _outcome(record, expected_index, answers, tolerance):
    if not isinstance(record, list) or len(record) != 6:
        raise ValueError("HTTP 기록에는 사진·상태·지연·좌표 두 묶음·발송 지연이 필요합니다.")
    index, status, ms, xy, xyz, lag_ms = record
    if type(index) is not int or index != expected_index:
        raise ValueError("발송 순서와 연습 사진 번호가 다릅니다.")
    if (type(status) is not int or not (status == 0 or 100 <= status <= 599)
            or not _number(ms) or not _number(lag_ms) or lag_ms > 1000):
        raise ValueError("HTTP 상태 또는 응답 시간·발송 시각을 확인하세요.")
    # _post는 바르지 않은 응답이나 ID 불일치를 두 개의 null로 저장한다.
    if (xy is None) != (xyz is None) or (status != 200 and xy is not None):
        raise ValueError("응답 상태와 기록한 좌표가 모순됩니다.")
    if ms > l4_score.LIMIT_MS or (status == 0 and ms == l4_score.LIMIT_MS):
        outcome = "timeout"
    elif status == 0:
        outcome = "conn_error"
    elif status != 200:
        outcome = "http_error"
    else:
        outcome = l4_score._judge((xy, xyz), answers[index], tolerance)
        if xy is not None and outcome == "bad_format":
            raise ValueError("HTTP 수신 단계에서 검증한 관절 좌표가 손상됐습니다.")
    return status, outcome, ms, lag_ms


def _row(counter, seconds):
    row = counter.report()
    # 원래 Stats는 HTTP 상태를 받은 경우만 세므로 상태 0의 실패 건수를 분리해 복원한다.
    status = {str(k): v for k, v in row["status_codes"].items()}
    lost = row["sent"] - sum(status.values())
    if lost:
        status["0"] = lost
    row.update(status_codes=status, transport_errors=lost,
               correct_per_second=row["correct"] / seconds if seconds else None)
    review.validate(row, counter.planned)
    return row


def _settings(state, summary, photos):
    policy = state.get("policy")
    if not isinstance(policy, dict) or type(state.get("seed")) is not int:
        raise ValueError("묶음의 사진 순서와 HTTP 정책을 확인하세요.")
    batch, queue, admission = (policy.get(k) for k in ("batch", "queue", "admission_ms"))
    if (type(batch) is not int or not 1 <= batch <= 32 or type(queue) is not int or not 0 <= queue <= 3
            or type(admission) is not int or not 0 <= admission <= 2000
            or not _number(policy.get("overload_wait_ms")) or policy["overload_wait_ms"] > 50
            or type(policy.get("prefetch")) is not bool or type(policy.get("two_stage")) is not bool
            or policy["overload_wait_ms"] and queue != int(policy["two_stage"])
            or policy["two_stage"] and (policy["prefetch"] or queue not in (1, 2))):
        raise ValueError("배치·대기열·선행 처리·단계 분리 조건이 올바르지 않습니다.")
    mode = "split" if policy["two_stage"] else "overload" if not queue and policy["overload_wait_ms"] else "static"
    settings = dict(seed=state["seed"], photos=photos, device=state.get("mode"),
                    prefetch=policy["prefetch"], overload_wait_ms=policy["overload_wait_ms"])
    batches = _counts(summary.get("batches"), {str(i) for i in range(1, batch + 1)})
    peak, maximum = summary.get("peak_inflight"), summary.get("max_inflight")
    if ((peak is not None and (type(peak) is not int or not 0 <= peak <= summary["sent"]
                              or summary["sent"] > 0 and peak == 0))
            or maximum is not None and (type(maximum) is not int or maximum < 1
                                        or peak is not None and peak > maximum)):
        raise ValueError("동시 요청 수와 발송 상한이 모순됩니다.")
    return dict(settings=settings, policy=mode, batch=batch, queue=queue, admission_ms=admission,
                batches=batches, peak_inflight=peak, max_inflight=maximum)


def _check_answers(answers, tolerance):
    if (not isinstance(answers, (tuple, list)) or not answers or not isinstance(tolerance, dict)
            or any(not _number(tolerance.get(k)) or tolerance[k] <= 0
                   for k in ("keypoints_2d_px", "keypoints_3d_mm"))):
        raise ValueError("연습 정답과 2D·3D 허용 오차가 필요합니다.")
    for item in answers:
        for k, dims in (("k2", 2), ("k3", 3)):
            points = item.get(k) if isinstance(item, dict) else None
            if (not isinstance(points, (list, tuple)) or len(points) != bench.reference().NUM_KEYPOINTS
                    or any(not isinstance(p, (list, tuple)) or len(p) != dims
                           or any(type(x) not in (int, float) or not -math.inf < x < math.inf for x in p)
                           for p in points)):
                raise ValueError("연습 정답의 관절 수·차원·좌표를 확인하세요.")


def _idle(windows):
    # 복귀 뒤 실패한 마지막 창을 확인한다. 이 값은 인스턴스 장애 복구 시간이 아니다.
    idle = [w for w in windows if w["stage"] == "idle" and w["planned"]]
    if not idle:
        return None
    misses = [w for w in idle if w["correct"] * 100 < 99 * w["planned"]]
    cutoff = misses[-1]["start_s"] + misses[-1]["seconds"] if misses else idle[0]["start_s"]
    return dict(below_99_windows=len(misses), first_window_success_rate=idle[0]["success_rate"],
                last_window_success_rate=idle[-1]["success_rate"],
                stable_99_after_s=cutoff - idle[0]["start_s"] if cutoff <= idle[-1]["start_s"] else None)


def collect(folder, state, summary, answers, tolerance, *, worker_index=0, stages=bench.FULL,
            interval=10, on_chunk=None):
    """한 조각씩 대조한다. on_chunk는 그 조각의 검증이 끝나면 발송 순서의 원본 여섯 열을 받는다."""
    folder = Path(folder)
    if (folder.is_symlink() or not folder.is_dir() or type(interval) is not int or interval < 1
            or not isinstance(state, dict) or not isinstance(summary, dict)
            or on_chunk is not None and not callable(on_chunk)):
        raise ValueError("기록 폴더·실험 조건·집계 단위와 콜백을 확인하세요.")
    stages = tuple(stages)
    plan = bench.describe(worker_index, stages)
    segments = bench.segments(worker_index, stages)
    for key, expected in (("worker_index", worker_index), ("interval", interval)):
        if key in state and (type(state[key]) is not int or state[key] != expected):
            raise ValueError("원본의 워커 번호나 집계 간격이 실험 조건과 다릅니다.")
    n = sum(len(range(0, part.seconds, interval)) for part in segments)
    if (summary.get("expired") is not False or summary.get("schedule_ok") is not True
            or any(type(summary.get(k)) is not int or summary[k] != expected
                   for k, expected in (("planned", plan["planned"]), ("sent", plan["planned"]), ("parts", n)))
            or not all(_number(summary.get(k)) for k in ("ready_s", "elapsed_s", "max_send_lag_ms"))
            or summary["elapsed_s"] < plan["seconds"] or summary["max_send_lag_ms"] > 1000):
        raise ValueError("전체 요청 발송·측정 시한 또는 발송 지연이 계획과 맞지 않습니다.")
    if {p.name for p in folder.glob("part-*")} != {f"part-{i:04d}.json.gz" for i in range(n)}:
        raise ValueError("누락되거나 중복된 연속 측정 조각이 있습니다.")
    _check_answers(answers, tolerance)
    options = _settings(state, summary, len(answers))
    state_key = _canonical(state)
    observed = _counts(summary.get("status_codes"), {"0"} | {str(k) for k in range(100, 600)})
    windows, rows = [], []
    overall, measured = bench.Stats(plan["planned"]), bench.Stats(plan["measured_planned"])
    for segment, config in zip(segments, plan["stages"], strict=True):
        group = bench.Stats(config["planned"])
        first = len(windows)
        for t in range(0, segment.seconds, interval):
            seconds = min(interval, segment.seconds - t)
            window = bench.Stats(segment.before(t + seconds) - segment.before(t))
            part = len(windows)
            records, digest = _read(folder / f"part-{part:04d}.json.gz", state_key, part,
                                    segment, t, seconds, window.planned)
            counts = (window, group, overall, measured) if segment.included else (window, group, overall)
            for record in records:
                status, outcome, ms, lag_ms = _outcome(record, overall.sent % len(answers), answers, tolerance)
                for counter in counts:
                    counter.start(lag_ms / 1000)
                    counter.finish(outcome, status, ms)
            windows.append(dict(stage=segment.name, part=part, start_s=segment.start + t,
                                seconds=seconds, sha256=digest, **_row(window, seconds)))
            if on_chunk is not None:
                on_chunk(records)
            del records
        stage = {**config, **_row(group, segment.seconds)}
        review.reconcile(stage, windows[first:])
        rows.append(stage)
    scored = [row for row in rows if row["included"]]
    result = _row(measured, sum(row["seconds"] for row in scored))
    total = _row(overall, plan["seconds"])
    review.reconcile(result, scored)
    review.reconcile(total, rows)
    if observed != total["status_codes"] or summary["max_send_lag_ms"] != total["max_send_lag_ms"]:
        raise ValueError("상태별 응답 수 또는 최대 발송 지연이 원본과 다릅니다.")
    processed = sum(int(size) * count for size, count in options["batches"].items())
    if not observed.get("200", 0) <= processed <= total["sent"]:
        raise ValueError("준비·한가 구간까지 합한 처리 수와 실제 배치 수가 다릅니다.")
    rates = [row["success_rate"] for row in scored if row["planned"]]
    return dict(**options, plan=plan, state="finished", ready_s=summary["ready_s"],
                elapsed_s=summary["elapsed_s"], interval_s=interval, schedule_ok=True,
                lanes=dict(main=processed), all_correct=total["correct"] == total["planned"],
                transport_ok=total["transport_errors"] == 0, overall=total, measured=result,
                stages=rows, windows=windows, idle_return=_idle(windows),
                five_stage_success_mean=mean(rates) if len(rates) == 5 else None,
                note="단일 서버의 연속 루프백 측정이다. 워밍업·한가 구간은 채점 대상에서 제외했다. "
                     "상태 0은 전송 실패나 시한 초과이며, 형식과 ID 오류는 bad_format으로 합쳤다. "
                     "한가 구간의 회복은 주입 장애의 복구 기록과 다르다.")
