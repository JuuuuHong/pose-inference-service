"""TensorRT 단계별 TF32 허용 설정과 실측 기록을 대조한다.

빌더 플래그와 합성곱의 FP32 입출력만으로 실제 TF32 연산이나 누산 정밀도를 확정할 수 없다.
"""
from collections import Counter
import math

import l4_kernels_report as kernels
import l4_plan as plan
import l4_refine_report as refine
import l4_sweep as sweep
import l4_tensor as suite


def _number(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def _requests(task, data, maximum):
    kind = task["kind"]
    if kind == "validation":
        if (type(task["n"]) is not int or task["n"] != plan.COUNT
                or len(data["predictions"]) != task["n"] or "policy" in task):
            raise ValueError("직접 측정한 사진 수와 계획이 다릅니다.")
        for key in ("model_ms", "decode_ms"):
            if len(data[key]) != math.ceil(task["n"] / maximum) or not all(map(_number, data[key])):
                raise ValueError("배치별 측정 수 또는 소요 시간이 잘못됐습니다.")
        return
    if kind not in ("http", "transition"):
        raise ValueError("알 수 없는 검사 종류입니다.")
    planned = data["planned"]
    policy = task["policy"]
    lag = data.get("max_send_lag_ms", 0)
    if (type(planned) is not int or planned <= 0 or type(data["sent"]) is not int
            or not planned == data["sent"] == len(data["records"])
            or type(policy.get("batch", maximum)) is not int or policy.get("batch", maximum) != maximum
            or not _number(data["admission_ms"])
            or not _number(data["ready_s"]) or data["expired"] is not False
            or not _number(lag) or lag > 1000):
        raise ValueError("예정 요청 수·발송 이력·서버 준비 조건이 다릅니다.")
    if (kind == "http" and "rps" in task and planned != int(task["rps"] * task["seconds"])
            or kind == "transition" and planned != sum(int(r * s) for r, s in plan.TRANSITION)):
        raise ValueError("예정한 부하와 발송 수가 다릅니다.")
    duration = task.get("stage") == "duration"
    if duration:
        if kind != "http" or "request_batches" in data:
            raise ValueError("연속 측정의 응답 기록 형식이 다릅니다.")
    else:
        kernels.check_batches(data, maximum)
    codes = Counter()
    offset = task.get("offset", 0 if duration else None)
    for i, row in enumerate(data["records"]):
        if offset is not None and (type(row[0]) is not int or row[0] != (offset + i) % plan.COUNT):
            raise ValueError("예정 사진 순서와 응답 순서가 다릅니다.")
        code = row[1]
        if (type(code) is not int or not (code == 0 or 100 <= code <= 599)
                or not duration and code not in (0, 200) and data["request_batches"][i]):
            raise ValueError("응답 상태와 처리한 요청 배치가 다릅니다.")
        codes[str(code)] += 1
    if "status_codes" in data and sweep.fingerprint(dict(codes)) != sweep.fingerprint(data["status_codes"]):
        raise ValueError("원본과 응답 코드별 건수가 다릅니다.")
    batches = refine.counts(data["batches"], maximum)
    if sum(n * count for n, count in batches.items()) > planned - codes["503"]:
        raise ValueError("거절한 요청까지 처리한 것으로 집계됐습니다.")


def _stage(stage, info, actual, config, runtime, override):
    precision = config.get(stage + "_precision", "fp16")
    # 혼합 구성도 두 엔진이 한 프로세스를 사용한다. 키 누락을 환경 변수 해제로 간주하지 않는다.
    if (precision not in ("tf32", "fp32", "fp16") or info["options"]["precision"] != precision
            or info["tf32"] is not (precision == "tf32") or info["runtime"]["tf32_override"] != override):
        raise ValueError(f"{stage} 엔진의 정밀도와 TF32 허용 설정이 다릅니다.")
    formats = info["formats"]
    half, single = formats["fp16_conv_io"], formats.get("fp32_conv_io", 0)
    if (any(type(x) is not int or x < 0 for x in (half, single))
            or precision == "fp16" and not half
            or precision != "fp16" and (not single or half or config[stage + "_scope"] is not None)):
        raise ValueError(f"{stage} 엔진의 합성곱 입출력 형식이 다릅니다.")
    if "convolutions" in formats and (type(formats["convolutions"]) is not int
                                       or formats["convolutions"] < max(half, single)):
        raise ValueError(f"{stage} 전체 합성곱보다 많은 입출력이 보고됐습니다.")
    if "cache_key" in info:
        # direct_trt._key와 같은 입력을 사용하되 로컬 채점기에서는 GPU 모듈을 불러오지 않는다.
        identity = dict(schema=1, name=stage, graph=info["graph_sha256"], options=info["options"],
                        runtime=info["runtime"])
        scope = config[stage + "_scope"]
        if scope is not None:
            identity["selective"] = dict(scope=scope, policy_sha256=info["selective"]["policy_sha256"])
        if info["cache_key"] != sweep.fingerprint(identity):
            raise ValueError(f"{stage} 엔진의 캐시 식별자와 실제 빌드 설정이 다릅니다.")
    if (info.get("device", "cuda:0") != "cuda:0" or info.get("confidence", False) is not False
            or any(type(v) is not int for v in info["captured_batches"])
            or any(type(info[k]) is not int for k in ("engine_bytes", "context_count", "summary_bytes",
                                                      "raw_bytes_per_image"))
            or any(type(actual[k]) is not int for k in ("images", "input_bytes", "read_bytes", "dense_images"))):
        raise ValueError(f"{stage} 엔진의 실행 횟수와 전송량 형식이 다릅니다.")
    if "warmup" in info:
        refine.check_stage(stage, info, info["warmup"], config, range(1, config["maximum"] + 1), runtime)


def _check(record, experiment=suite):
    task, config, runtime = record["task"], record["config"], record["runtime"]
    expected = experiment.configurations()[task["name"]]
    observed = record["observed"]
    if (config != expected or sweep.fingerprint(config) != sweep.fingerprint(expected)
            or type(task["batch"]) is not int or task["batch"] != config["maximum"]
            or not all(_number(observed[k]) for k in ("startup_s", "peak_allocated_mib"))):
        raise ValueError("측정 후보의 정밀도·배치 설정이나 실행 조건이 다릅니다.")
    placement, execution = observed["placement"], observed["execution"]
    fallback = execution["fallback"]
    if (config["rule"] != "off" or placement["reference_reused"] is not False
            or type(fallback["retry_batch"]) is not int or fallback["reasons"] != {}
            or fallback["batches"]["retry"] != {}
            or not all(_number(fallback[k]) for k in ("selected_fraction", "retry_fraction"))):
        raise ValueError("재추론이 비활성화된 조건과 실행 기록이 다릅니다.")
    override = None if suite.runtime.tf32(config) else "0"
    if runtime["tf32_override"] != override or set(execution["fast"]) != {"det", "pose"}:
        raise ValueError("프로세스의 TF32 설정 또는 두 단계의 실행 기록이 다릅니다.")
    kernels.check_builder(config, runtime, placement["fast"])
    for stage, info in placement["fast"].items():
        _stage(stage, info, execution["fast"][stage], config, runtime, override)
    _requests(task, record["data"], config["maximum"])
    refine.check_evidence(record)


def check_evidence(record, experiment=suite):
    """정밀도 허용 여부, 원본 요청과 실제 엔진의 실행 증거를 대조한다."""
    try:
        _check(record, experiment)
    except (KeyError, AttributeError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("실험의 필수 실행 기록이 누락되었거나 형식이 다릅니다.") from exc


if __name__ == "__main__":
    import l4_focus_report as report
    report.main(suite, check_evidence)
