"""단일 L4의 고부하·최고 부하 HTTP 원본에서 정답 도착 시각과 유효 처리량을 집계한다."""
import argparse
from collections import Counter, defaultdict
import gzip
from importlib import import_module
import json
import math
from pathlib import Path

import l4_bundle as bundle
import l4_focus as focus
import l4_score as scorer
import l4_sweep as sweep


SUITES = ("finish", "mixed", "kernels", "peaks", "flow", "routed", "dual", "tensor", "branches", "surge", "reserve", "tactics", "warp")
RATES = {"high": 209, "peak": 750}
SECOND = 1_000_000


def _us(value, factor):
    """기록 형식이 보장하는 마이크로초 정밀도를 확인하고 정수로 변환한다."""
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("시간은 유한한 음이 아닌 수여야 합니다.")
    raw = value * factor
    if not math.isfinite(raw) or abs(raw - round(raw)) > 1e-6:
        raise ValueError("원본 시간의 정밀도가 다릅니다.")
    return round(raw)


def _counts(raw):
    if not isinstance(raw, dict):
        raise ValueError("배치 또는 상태 집계가 누락됐습니다.")
    result = {}
    for key, value in raw.items():
        if (type(key) not in (int, str) or not str(key).isdecimal() or str(int(key)) != str(key)
                or int(key) in result or type(value) is not int or value < 1):
            raise ValueError("배치 또는 상태 집계 형식이 다릅니다.")
        result[int(key)] = value
    return result


def _interval(low, high):
    return dict(min=low, max=high)


def _arrivals(data, rate, seconds):
    """각 요청의 완료 시각 범위를 구한다. 완료 순서로 정렬하면 지연이 다른 요청끼리 섞인다."""
    elapsed = _us(data["elapsed_s"], SECOND)
    lag = _us(data["max_send_lag_ms"], 1000)
    if elapsed < seconds * SECOND or lag > SECOND:
        raise ValueError("전체 경과 시간 또는 최대 발송 지연이 계획과 다릅니다.")
    records = data["records"]
    arrivals = data.get("arrival_us")
    if "arrival_us" in data and (not isinstance(arrivals, list) or len(arrivals) != len(records)):
        raise ValueError("요청별 응답 완료 시각의 수가 다릅니다.")
    # i/rate의 분수 오차를 피하기 위해 모든 시각에 rate를 곱한 정수로 계산한다.
    cutoff = seconds * SECOND * rate
    latest = (elapsed + 1) * rate
    max_lag = None
    for i, row in enumerate(records):
        if not isinstance(row, (tuple, list)) or len(row) != 5:
            raise ValueError("요청 원본은 다섯 열이어야 합니다.")
        latency = _us(row[2], 1000)
        nominal = i * SECOND + latency * rate
        # 지연은 실제 발송부터 본문 확인까지다. 발송 지연·응답 지연의 반올림을 합쳐 1μs를 둔다.
        lower = nominal - rate
        upper = min(nominal + (lag + 1) * rate, latest)
        if arrivals is not None:
            arrival = arrivals[i]
            if type(arrival) is not int or arrival < 0 or arrival > elapsed + 1:
                raise ValueError("개별 완료 시각이 측정 범위를 벗어났습니다.")
            observed = arrival * rate - nominal
            # 완료 시각과 지연은 각각 0.5μs 이내로 반올림된다. 실측 검증기와 같은 허용차를 쓴다.
            if observed < -1.1 * rate or observed > (lag + 1.51) * rate:
                raise ValueError("개별 완료 시각과 발송 일정 또는 지연이 다릅니다.")
            max_lag = observed if max_lag is None else max(max_lag, observed)
            lower, upper = (arrival - 1) * rate, (arrival + 1) * rate
        if lower > upper:
            raise ValueError("응답 완료 전에 측정이 끝난 기록이 있습니다.")
        yield upper < cutoff, lower <= cutoff
    if max_lag is not None and abs(max_lag - lag * rate) > 1.51 * rate:
        raise ValueError("개별 시각으로 복원한 최대 발송 지연이 원본과 다릅니다.")


def _batch_summary(data, maximum, statuses, by_size):
    counts = _counts(data["batches"])
    total = sum(counts.values())
    executed = sum(n * v for n, v in counts.items())
    if (any(not 1 <= n <= maximum for n in counts) or not statuses[200] <= executed <= data["sent"]
            or set(statuses) <= {200, 503} and executed != statuses[200]):
        raise ValueError("실제 배치 실행 장수와 HTTP 응답 수가 다릅니다.")
    if by_size is not None:
        for n, row in by_size.items():
            if row["traced"] > n * counts.get(n, 0):
                raise ValueError("요청별 배치 크기와 모델 실행 수가 다릅니다.")
    return dict(batches={str(n): count for n, count in sorted(counts.items())}, batch_count=total,
                executed=executed, mean_batch=executed / total if total else None,
                batch_fill=executed / (maximum * total) if total else None,
                full_batch_fraction=counts.get(maximum, 0) / total if total else None,
                by_batch=None if by_size is None else {str(n): dict(row) for n, row in sorted(by_size.items())})


def summarize(task, data, answers, tolerance):
    """각 원본을 로컬 허용 오차로 판정한다. 응답 마감과 포화 구간 경계는 따로 집계한다."""
    rate, seconds, maximum = task["rps"], task["seconds"], task["batch"]
    if (task["kind"] != "http" or type(rate) is not int or rate != RATES.get(task["stage"])
            or type(seconds) is not int or seconds != 10 or type(maximum) is not int or maximum < 1
            or type(task["offset"]) is not int or task["offset"] < 0
            or not answers or any(row is None for row in answers)
            or any(type(tolerance[k]) not in (int, float) or not math.isfinite(tolerance[k])
                   or tolerance[k] <= 0 for k in ("keypoints_2d_px", "keypoints_3d_mm"))):
        raise ValueError("10초 포화 실험 조건과 로컬 정답을 확인하세요.")
    count = rate * seconds
    if (data["schedule_ok"] is not True or data["expired"] is not False
            or any(type(data[k]) is not int or data[k] != count for k in ("sent", "planned"))
            or not isinstance(data["records"], list) or len(data["records"]) != count):
        raise ValueError("예정된 발송이 완료되지 않았습니다.")
    trace = data.get("request_batches")
    if "request_batches" in data and (not isinstance(trace, list) or len(trace) != count):
        raise ValueError("요청별 배치 기록의 수가 다릅니다.")
    by_size = None if trace is None else defaultdict(lambda: Counter(traced=0, correct=0, wrong=0))
    statuses, outcomes = Counter(), Counter()
    ok_ms, rejected_ms = [], []
    min_ok = max_ok = min_200 = max_200 = timeouts = 0
    for i, (certain, possible) in enumerate(_arrivals(data, rate, seconds)):
        idx, status, latency, xy, xyz = data["records"][i]
        if (type(idx) is not int or idx != (task["offset"] + i) % len(answers)
                or type(status) is not int or not (status == 0 or 100 <= status <= 599)
                or status != 0 and latency > scorer.LIMIT_MS
                or status != 200 and (xy is not None or xyz is not None)):
            raise ValueError("발송 순서, HTTP 상태 또는 지연이 원본 형식과 다릅니다.")
        statuses[status] += 1
        timeouts += int(status == 504 or latency > scorer.LIMIT_MS)
        if trace is not None:
            n = trace[i]
            if (type(n) is not int or not 0 <= n <= maximum or status == 200 and n == 0
                    or status not in (0, 200) and n):
                raise ValueError("응답 상태와 실제 배치 추적 기록이 다릅니다.")
            if n:
                by_size[n]["traced"] += 1
        if status == 503:
            rejected_ms.append(latency)
        if status != 200:
            continue
        min_200 += certain
        max_200 += possible
        outcome = scorer._judge((xy, xyz), answers[idx], tolerance)
        # 응답 파서가 잘못된 형식이나 요청 ID를 만나면 두 좌표를 모두 null로 저장한다.
        if outcome == "bad_format" and (xy is not None or xyz is not None):
            raise ValueError("직렬화된 좌표의 모양 또는 값이 유효하지 않습니다.")
        outcomes[outcome] += 1
        if trace is not None:
            by_size[n]["correct" if outcome == "ok" else "wrong"] += 1
        if outcome == "ok":
            ok_ms.append(latency)
            min_ok += certain
            max_ok += possible
    if _counts(data["status_codes"]) != statuses:
        raise ValueError("상태별 원본 수와 기록된 집계가 다릅니다.")
    elapsed, correct, http_200 = data["elapsed_s"], len(ok_ms), statuses[200]
    return dict(name=task["name"], stage=task["stage"], rps=rate, seconds=seconds, batch=maximum,
                elapsed_s=elapsed, tail_s=round(elapsed - seconds, 6), max_send_lag_ms=data["max_send_lag_ms"],
                sent=count, status_codes={str(k): v for k, v in sorted(statuses.items())},
                http_200=http_200, http_503=statuses[503], http_504=statuses[504], transport_errors=statuses[0],
                timeouts=timeouts, failed=count - http_200, unsuccessful=count - correct, success_rate=correct / count,
                **scorer._accuracy(outcomes), **scorer._percentiles(ok_ms),
                http_503_p95_ms=scorer._percentiles(rejected_ms)["p95_ms"],
                correct_per_send_s=correct / seconds, correct_per_elapsed_s=correct / elapsed,
                http_200_per_send_s=http_200 / seconds, http_200_per_elapsed_s=http_200 / elapsed,
                timing="arrival_us" if "arrival_us" in data else "scheduled_bounds",
                correct_in_window=_interval(min_ok, max_ok),
                correct_after_window=_interval(correct - max_ok, correct - min_ok),
                correct_in_window_per_s=_interval(min_ok / seconds, max_ok / seconds),
                http_200_in_window_per_s=_interval(min_200 / seconds, max_200 / seconds),
                **_batch_summary(data, maximum, statuses, by_size))


def _compare(rows):
    def identity(row):
        return row["name"], row["stage"], row.get("placement_id")

    main = {identity(r): r for r in rows if r["suffix"] == "main"}
    comparisons = []
    for row in rows:
        base = main.get(identity(row))
        if base is None or row is base:
            continue
        delta = {}
        for key in ("batch_fill", "correct", "wrong", "failed", "http_503", "p50_ms", "p95_ms", "p99_ms",
                    "http_503_p95_ms", "correct_per_send_s", "correct_per_elapsed_s",
                    "http_200_per_send_s", "http_200_per_elapsed_s"):
            delta[key] = row[key] - base[key] if None not in (row[key], base[key]) else None
        for key in ("correct_in_window_per_s", "http_200_in_window_per_s", "correct_after_window"):
            delta[key] = _interval(row[key]["min"] - base[key]["max"], row[key]["max"] - base[key]["min"])
        comparisons.append(dict(name=row["name"], stage=row["stage"], suffix=row["suffix"], delta=delta))
    return comparisons


def _unique(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("측정 원본에 중복 JSON 필드가 있습니다.")
    return fields


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("원본 파일이 누락되었거나 연결 파일입니다.")
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream, object_pairs_hook=_unique)
    except sweep.BROKEN_RECORD as error:
        raise ValueError("측정 원본이 손상됐습니다.") from error


def collect(package, folder, *, partial=False, by_engine=False):
    """완전한 포화 구간만 비교한다. 개별 사진과 요청 배열은 한 구간을 처리한 뒤 버린다."""
    manifest = bundle.verify(package)
    kind = manifest.get("suite")
    if kind not in SUITES:
        raise ValueError("지원하지 않는 포화 실험 패키지입니다.")
    suite = import_module("l4_" + kind)
    check = import_module("l4_" + kind + "_report").check_evidence
    state = suite.identity(manifest, False)
    if folder.is_symlink() or _read(folder / "state.gz") != state:
        raise ValueError("실험 패키지와 원본의 실행 정보가 다릅니다.")
    tasks = suite.tasks()
    planned = {k: t for k, t in tasks.items() if t["kind"] == "http" and t["stage"] in RATES}
    files = {p.name.removesuffix(".json.gz"): p for p in folder.glob("*.json.gz")}
    if files.keys() - tasks.keys():
        raise ValueError("계획에 없는 원본이 있습니다.")
    missing = sorted(planned.keys() - files.keys())
    if len(missing) == len(planned) or missing and not partial:
        raise ValueError(f"포화 구간 원본이 부족합니다. 누락 {len(missing)}건")
    answers, tolerance = bundle.answers()
    if len(answers) != manifest["count"]:
        raise ValueError("패키지와 로컬 정답의 사진 수가 다릅니다.")
    rows, runtimes, placements = [], {}, {}
    for key, task in planned.items():
        if key not in files:
            continue
        name, stage = task["name"], task["stage"]
        suffix = key.removeprefix(f"http-{name}-").removesuffix("-" + stage)
        try:
            record = _read(files[key])
            focus.validate_record(record, key, task, state, suite)
            check(record)
            runtime = record["runtime"]
            group = record["config"]["group"]
            if runtimes.setdefault(group, runtime) != runtime:
                raise ValueError("같은 실험 묶음에서 실행 환경이 변경됐습니다.")
            signature = sweep.fingerprint(record["observed"]["placement"])
            if placements.setdefault(name, signature) != signature and not by_engine:
                raise ValueError("같은 후보의 실행 엔진 구성이 변경됐습니다.")
            if kind not in ("flow", "warp") and "arrival_us" in record["data"]:
                raise ValueError("개별 완료 시각을 기록하지 않은 실험에 해당 필드가 있습니다.")
            row = summarize(task, record["data"], answers, tolerance)
            if by_engine:
                row["placement_id"] = signature
            rows.append(dict(row, suffix=suffix))
            del record
        except (AttributeError, KeyError, IndexError, TypeError, OverflowError) as error:
            raise ValueError("포화 구간의 원본 형식이 다릅니다. " + key) from error
    isolation = {}
    if by_engine:
        versions = defaultdict(set)
        for row in rows:
            versions[row["name"]].add(row["placement_id"])
        isolation = dict(by_engine=True, placements={k: sorted(v) for k, v in versions.items()},
                         placement_note="엔진 로드 방식이나 예열 조건이 다른 측정은 합치거나 서로 빼지 않는다.")
    return dict(suite=kind, complete=not missing, checked=len(rows), missing=missing, **isolation,
                rows=rows, comparisons=_compare(rows),
                notes=["발송 시간 기준 처리량에는 구간 종료 뒤 도착한 결과도 포함된다.",
                       "전체 경과 시간은 발송 시작부터 마지막 응답 수집까지이며 최소 10초로 기록된다.",
                       "배치 채움률은 실행 장수를 최대 배치 크기와 배치 실행 수의 곱으로 나눈 값이다.",
                       "구간 내 정답 처리량은 완료 시각의 범위로 계산하며 경계 1μs 이내는 미확정이다.",
                       "차이는 같은 후보와 단계에서 비교 정책 값에서 main 값을 뺀 결과다."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--partial", action="store_true", help="완료된 포화 구간만 비교")
    parser.add_argument("--by-engine", action="store_true", help="재개 전후의 다른 엔진 기록을 별도 집계")
    args = parser.parse_args()
    print(json.dumps(collect(args.package, args.results, partial=args.partial, by_engine=args.by_engine), ensure_ascii=False,
                     allow_nan=False, indent=2))
