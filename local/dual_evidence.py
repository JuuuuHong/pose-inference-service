"""평시와 혼잡 시 TensorRT 엔진의 배치 선택과 검출·관절 실행 근거를 대조한다."""
from collections import Counter
import math

import l4_focus as focus
import l4_kernels_report as kernels
import l4_plan as plan
import l4_refine_report as refine
import l4_sweep as sweep
import request_rate


def _counts(raw, maximum):
    # 실행 직후의 정수 키와 JSON으로 저장한 문자열 키를 모두 받되 같은 키의 중복은 거절한다.
    normalized = {str(k): v for k, v in raw.items()}
    counts = refine.counts(normalized, maximum)
    if len(counts) != len(raw):
        raise ValueError("중복된 배치 크기 또는 실행 횟수 0인 배치가 있습니다.")
    return normalized


def _finite(n):
    return type(n) in (int, float) and math.isfinite(n)


def _requests(task, data, maximum, *, trigger=request_rate.ENTER_COUNT):
    kind = task["kind"]
    if kind in ("validation", "screen"):
        if (type(task["n"]) is not int or task["n"] != plan.COUNT
                or len(data["predictions"]) != task["n"]):
            raise ValueError("각 경로에서 연습 사진 전부를 한 번씩 실행해야 합니다.")
        sizes = focus.sizes_for(task, data)
        for key in ("model_ms", "decode_ms"):
            if len(data[key]) != len(sizes) or any(not _finite(x) or x < 0 for x in data[key]):
                raise ValueError("직접 실행의 배치별 측정 기록이 다릅니다.")
        return sizes, 0 if kind == "validation" else trigger

    if kind not in ("http", "transition"):
        raise ValueError("알 수 없는 측정 종류입니다.")
    policy, planned = task["policy"], data["planned"]
    lag = data.get("max_send_lag_ms", 0)
    if (type(planned) is not int or planned <= 0 or type(data["sent"]) is not int
            or not planned == data["sent"] == len(data["records"])
            or type(policy.get("batch", maximum)) is not int or policy.get("batch", maximum) != maximum
            or not _finite(data["admission_ms"]) or data["admission_ms"] != policy["admission_ms"]
            or not _finite(data["ready_s"]) or data["ready_s"] < 0 or data["expired"] is not False
            or not _finite(data["elapsed_s"]) or data["elapsed_s"] <= 0
            or data["schedule_ok"] is not True or not _finite(lag) or not 0 <= lag <= 1000):
        raise ValueError("HTTP 준비 시간·발송 결과와 계획이 다릅니다.")
    duration = task.get("stage") == "duration"
    if duration and (kind != "http" or "request_batches" in data):
        raise ValueError("장시간 측정은 요약된 응답 코드와 서버 배치 수를 사용합니다.")
    if (kind == "http" and "rps" in task and planned != int(task["rps"] * task["seconds"])
            or kind == "transition" and planned != sum(int(r * s) for r, s in plan.TRANSITION)):
        raise ValueError("구간별 계획 요청 수가 다릅니다.")
    batches = _counts(data["batches"], maximum)
    if sum(int(k) * v for k, v in batches.items()) > planned:
        raise ValueError("요청 수보다 더 많은 사진을 처리했습니다.")
    data = dict(data, batches=batches)
    if not duration:
        kernels.check_batches(data, maximum)
    # 장시간 측정은 원본을 복사하지 않고 Responses의 두 열만 순회한다.
    codes = Counter()
    for i, row in enumerate(data["records"]):
        status = row[1]
        if type(status) is not int or not (status == 0 or 100 <= status <= 599):
            raise ValueError("응답 코드가 잘못됐습니다.")
        if not duration and status not in (0, 200) and data["request_batches"][i]:
            raise ValueError("거절된 요청에 성공한 추론 배치가 연결되었습니다.")
        codes[str(status)] += 1
    if "status_codes" in data:
        raw = data["status_codes"]
        if (len(codes) != len(raw) or any(type(v) is not int for v in raw.values())
                or {str(k): v for k, v in raw.items()} != dict(codes)):
            raise ValueError("상태별 응답 수와 원본이 다릅니다.")
    sizes = focus.sizes_for(task, data)
    if sum(sizes) > planned - codes["503"]:
        raise ValueError("거절한 요청 외에 응답과 연결되지 않은 배치가 있습니다.")
    return sizes, planned


def _check_arrivals(routes, arrivals, elapsed_s, windows=request_rate.Routes.windows):
    # 10번째 도착이 0.2초 안에 있으면 수용·거절 여부와 무관하게 혼잡 상태에 진입한다.
    # 정확히 0.2초 떨어진 도착은 다음 창이다. 6자리 반올림과 끝점에 1µs의 여유를 둔다.
    upper = elapsed_s + 1e-6
    limit = min(math.ceil(upper / seconds) * (count - 1) for count, seconds in windows)
    if not routes["entered"] and arrivals > limit:
        raise ValueError("실제 경과 시간과 전체 도착 수에 필요한 혼잡 전환이 누락되었습니다.")
    # 각 복귀에는 직전 급증 이후 최소 대기 시간이 필요하고, 이 구간들은 겹치지 않는다.
    if routes["left"] * request_rate.LEAVE_SECONDS > upper:
        raise ValueError("실제 경과 시간 안에 평시로 복귀할 수 있는 횟수를 넘었습니다.")


def _fallback(config, sizes, execution, placement):
    stats = execution["fallback"]
    if (placement["reference"] is not None or placement["reference_reused"] is not False
            or execution["reference"] is not None or stats["rule"] != "off"
            or type(stats["retry_batch"]) is not int or stats["retry_batch"] != config["retry"]
            or stats["reasons"] != {} or stats["batches"]["retry"] != {}
            or set(stats["batches"]) != {"det", "pose", "retry"}):
        raise ValueError("재추론을 끈 엔진에 다른 실행 경로가 섞였습니다.")
    if not sizes:
        # 기존 검사기는 재추론 비율을 전체 사진 수로 나누므로 비활성 엔진은 직접 대조한다.
        calls = dict(batches=0, received=0, detected=0, first=0, selected=0, repeated=0,
                     retry_batches=0, replaced=0, completed=0, failed_batches=0)
        if (sweep.fingerprint(stats["calls"]) != sweep.fingerprint(calls)
                or stats["batches"]["det"] != {} or stats["batches"]["pose"] != {}
                or stats["selected_fraction"] is not None or stats["retry_fraction"] is not None):
            raise ValueError("선택되지 않은 경로에 실행 기록이 있습니다.")
        return
    if any(not _finite(stats[k]) for k in ("selected_fraction", "retry_fraction")):
        raise ValueError("재추론 비율 형식이 올바르지 않습니다.")
    batches = {k: _counts(v, config["maximum"]) for k, v in stats["batches"].items()}
    checked = dict(execution, fallback=dict(stats, batches=batches))
    refine.check_fallback(config, sizes, checked, placement)


def _stage(stage, info, actual, config, sizes, runtime):
    if any(type(actual[k]) is not int for k in ("images", "input_bytes", "read_bytes", "dense_images")):
        raise ValueError("실행 수와 전송량은 정수여야 합니다.")
    actual = dict(actual, batches=_counts(actual["batches"], config["maximum"]),
                  graph_replays=_counts(actual["graph_replays"], config["maximum"]))
    refine.check_stage(stage, info, actual, config, sizes, runtime)


def _engine(config, placement, execution, runtime, sizes):
    maximum = config["maximum"]
    fast = placement["fast"]
    kernels.check_builder(config, runtime, fast)
    if set(execution["fast"]) != {"det", "pose"}:
        raise ValueError("검출과 관절 단계의 실행 근거가 모두 필요합니다.")
    feed = None
    if config["pinned"]:
        feed = dict(pinned=True, maximum=maximum, detector_bytes=maximum * refine.PIXELS["det"],
                    pose_bytes=maximum * refine.PIXELS["pose"], scratch_bytes=refine.PIXELS["pose"])
    if sweep.fingerprint(placement["input"]) != sweep.fingerprint(feed):
        raise ValueError("호스트 전송 버퍼가 지정한 설정과 다릅니다.")
    for stage, info in fast.items():
        if (any(type(n) is not int for n in info["captured_batches"])
                or any(type(info[k]) is not int for k in ("context_count", "engine_bytes",
                                                          "summary_bytes", "raw_bytes_per_image"))
                or info.get("device", "cuda:0") != "cuda:0"
                or any(type(v) is not int for k, v in info["formats"].items() if k.endswith("_conv_io"))
                or info.get("confidence", False) is not False):
            raise ValueError("CUDA 그래프 또는 엔진 구성의 형식이 다릅니다.")
        # 준비 과정의 크기별 한 번씩의 호출은 실측 배치에 더하지 않는다.
        if "warmup" not in info:
            raise ValueError("기동 시 검출·관절 엔진의 예열 기록이 누락됐습니다.")
        _stage(stage, info, info["warmup"], config, range(1, maximum + 1), runtime)
        _stage(stage, info, execution["fast"][stage], config, sizes, runtime)
    _fallback(config, sizes, execution, placement)


def _check(record, expected):
    config, task, observed = record["config"], record["task"], record["observed"]
    maximum = config["maximum"]
    if (config != expected or sweep.fingerprint(config) != sweep.fingerprint(expected)
            or type(maximum) is not int or not 1 <= maximum <= 32
            or type(task["batch"]) is not int or task["batch"] != maximum
            or any(not _finite(observed[k]) or observed[k] <= 0 for k in ("startup_s", "peak_allocated_mib"))):
        raise ValueError("실험 설정·최대 배치·기동 시간·메모리가 올바르지 않습니다.")
    placement, execution = observed["placement"], observed["execution"]
    trigger = min(pair[0] for pair in expected["windows"]) if "windows" in expected else request_rate.ENTER_COUNT
    sizes, arrivals = _requests(task, record["data"], maximum, trigger=trigger)
    check_execution(config, task, placement, execution, record["runtime"], sizes, arrivals,
                    record["data"].get("elapsed_s"))


def check_admission(execution, policy, arrivals, *, trigger=request_rate.ENTER_COUNT):
    """응답한 요청뿐 아니라 접수 전 거절까지 각 수요 단계의 전체 건수와 대조한다."""
    dynamic = "busy_wait_ms" in policy
    required = {"routes", "batches", "engines"}
    if set(execution) != (required | {"admission"} if dynamic else required):
        raise ValueError("두 단계 실행과 접수 한도 증거의 범위가 다릅니다.")
    if not dynamic:
        return
    data, routes = execution["admission"], execution["routes"]
    if (set(data) != {"normal", "busy", "normal_queue", "busy_queue", "busy_wait_ms"}
            or any(type(v) is not int or v < 0 for v in data.values())
            or type(policy["busy_wait_ms"]) is not int or policy["busy_wait_ms"] not in (0, 8)
            or (policy["queue"], policy["overload_wait_ms"], policy["admission_ms"]) != (2, 0, 0)
            or policy["two_stage"] is not True or policy["prefetch"] is not False
            or data["normal_queue"] != 2 or data["busy_queue"] != 1
            or data["busy_wait_ms"] != policy["busy_wait_ms"]
            or data["normal"] + data["busy"] != arrivals or data["busy"] < routes["entered"]
            or bool(data["busy"]) != bool(routes["entered"])
            or data["normal"] < (trigger - 1) * int(bool(routes["entered"])) + routes["left"]):
        raise ValueError("혼잡 진입·복귀 횟수와 대기열별 접수 기록이 다릅니다.")


def check_execution(config, task, placement, execution, runtime, sizes, arrivals, elapsed_s=None):
    """원본과 요약 기록에 같은 경로 검증을 적용한다."""
    maximum = config["maximum"]
    policy = task.get("policy", {})
    windows, relief = request_rate.Routes.windows, 0
    if "windows" in config:
        import reserve_runtime
        windows = reserve_runtime.windows_for(policy.get("strategy", "guard"))
        if config["windows"] != [list(w) for w in reserve_runtime.WINDOWS]:
            raise ValueError("혼잡 신호 기준이 실제 계획과 다릅니다.")
        demand = execution["demand"]
        relief = demand["rescued"]
        if relief and not policy.get("spare"):
            raise ValueError("허용하지 않은 배치 가속이 기록되었습니다.")
        execution = {k: v for k, v in execution.items() if k != "demand"}
    trigger = min(c for c, _ in windows)
    check_admission(execution, policy, arrivals, trigger=trigger)
    if any(set(d) != set(request_rate.MODES) for d in (placement, execution["batches"], execution["engines"])):
        raise ValueError("평시와 혼잡 시 두 경로의 배치 및 엔진 증거가 모두 필요합니다.")
    routes = execution["routes"]
    request_rate.verify(routes, "normal", "busy", arrivals=arrivals, sizes=sizes, repeated=0,
                        enter_count=trigger, relief=relief)
    direct = {"validation": "normal", "screen": "busy"}.get(task["kind"])
    if direct and (routes["final"] != direct or routes["modes"][direct]["images"] != plan.COUNT):
        raise ValueError("직접 실행 중에 지정한 경로가 유지되지 않았습니다.")
    if not direct:
        if not _finite(elapsed_s):
            raise ValueError("정상적인 HTTP 측정 시간이 필요합니다.")
        _check_arrivals(routes, arrivals, elapsed_s, windows)
    remaining = Counter(sizes)
    for mode in request_rate.MODES:
        branch = config[mode]
        if type(branch["maximum"]) is not int or branch["maximum"] != maximum or branch["rule"] != "off":
            raise ValueError("두 엔진의 최대 배치가 같고 재추론이 꺼져 있어야 합니다.")
        raw = _counts(execution["batches"][mode], maximum)
        counts = Counter({int(k): v for k, v in raw.items()})
        remaining.subtract(counts)
        if any(n < 0 for n in remaining.values()):
            raise ValueError("경로별 배치 합계가 실제 배치 수를 넘었습니다.")
        group = list(counts.elements())
        if routes["modes"][mode] != dict(batches=len(group), images=sum(group), repeated=0):
            raise ValueError("선택한 경로별 배치·사진 수와 실제 실행 수가 다릅니다.")
        _engine(branch, placement[mode], execution["engines"][mode], runtime, group)
    if any(remaining.values()):
        raise ValueError("추론 경로에 집계되지 않은 요청 배치가 있습니다.")
    normal, busy = placement["normal"]["fast"], placement["busy"]["fast"]
    for stage in ("det", "pose"):
        if normal[stage]["engine_sha256"] == busy[stage]["engine_sha256"]:
            raise ValueError(f"{stage} 단계의 서로 다른 정밀도에 동일한 엔진이 기록되었습니다.")
    return routes


def check_evidence(record, expected):
    """사전에 정한 설정과 두 경로의 독립적인 실행 근거가 일치하지 않으면 거절한다."""
    try:
        _check(record, expected)
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError("경로별 실행 기록에 필수 값이 없거나 형식이 다릅니다.") from exc
