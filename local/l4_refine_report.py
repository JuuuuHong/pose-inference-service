"""로컬 정답으로 TensorRT 비교를 채점하고 실행, 전송, 정밀도 기록을 함께 검사한다."""
from collections import Counter
import math
import re

import l4_focus as focus
import l4_refine as suite
import trt_selective as selective


DET_BYTES = 84 * 8400 * 4
PIXELS = {"det": 640 * 640 * 3, "pose": 384 * 288 * 3}
FIELDS = {"det": DET_BYTES, "pose": 133 * (576 + 768 + 576) * 4}


def counts(raw, maximum):
    if (not isinstance(raw, dict) or any(k not in {str(n) for n in range(1, maximum + 1)}
            or type(v) is not int or v < 0 for k, v in raw.items())):
        raise ValueError("실행 횟수나 배치 크기가 올바르지 않습니다.")
    return Counter({int(k): v for k, v in raw.items() if v})


def check_stage(stage, data, actual, config, sizes, runtime):
    maximum, n = config["maximum"], sum(sizes)
    capture = suite.captures(config)
    replays = Counter(s for s in sizes if s in capture)
    options = data["options"]
    summary = 36 if stage == "det" else 133 * (3 + (config["rule"] != "off")) * 4
    extra = 6 if stage == "pose" and config.get("peak_features") is True else 0
    if type(data.get("peak_bins", 0)) is not int or data.get("peak_bins", 0) != extra:
        raise ValueError("관절 후보 이동량의 장치 측 집계 수가 다릅니다.")
    summary += extra * 4
    precision = config.get(stage + "_precision", "fp16")
    allow_tf32 = precision == "tf32"
    # TensorRT의 TF32는 계산 허용 플래그다. 합성곱 입출력 자료형은 여전히 FP32다.
    io_type = "fp32" if allow_tf32 else precision
    if (data["tf32"] is not allow_tf32 or data["int8"] is not False or data["dedicated_stream"] is not True
            or data["runtime"]["tensorrt"] != runtime["tensorrt"] or options["maximum"] != maximum
            or io_type not in ("fp32", "fp16") or options["precision"] != precision
            or allow_tf32 and (runtime["tf32_override"] is not None
                                or data["runtime"]["tf32_override"] is not None)
            or options["optimum"] != config["optimum"] or data["formats"][io_type + "_conv_io"] <= 0
            or io_type == "fp32" and data["formats"]["fp16_conv_io"] != 0
            or options["optimization_level"] != config["optimization_level"]
            or data["input_dtype"] != "uint8" or data["output_dtype"] != "float32"
            or not re.fullmatch("[0-9a-f]{64}", data["engine_sha256"]) or data["engine_bytes"] <= 0
            or data["graph_sha256"] != selective.SOURCE[stage]
            or data["captured_batches"] != list(capture) or data["context_count"] != 1 + len(capture)
            or data.get("confidence", False) != (config["rule"] != "off")
            or type(data["cache_hit"]) is not bool or type(data["engine_reused"]) is not bool
            or data["cache_hit"] and data["engine_reused"]):
        raise ValueError("엔진 배치·형식과 실행 조건이 다릅니다. " + stage)
    if (counts(actual["batches"], maximum) != Counter(sizes) or actual["images"] != n
            or counts(actual["graph_replays"], maximum) != replays or data["summary_bytes"] != summary
            or not 0 <= actual["dense_images"] <= (n if stage == "det" else 0)
            or actual["input_bytes"] != n * PIXELS[stage] or data["raw_bytes_per_image"] != FIELDS[stage]
            or actual["read_bytes"] != n * summary + actual["dense_images"] * FIELDS[stage]):
        raise ValueError("입출력 바이트 또는 그래프 실행 수가 다릅니다. " + stage)
    scope = config[stage + "_scope"]
    if not scope:
        if "selective" in data:
            raise ValueError("일반 경로에서 FP32 구간 설정이 발견됐습니다.")
        return
    selection = data["selective"]
    receipt, audit = selection["receipt"], selection["inspection"]
    if (not re.fullmatch("[a-f0-9]{64}", selection["policy_sha256"])
            or receipt["scope"] != scope or receipt["model"] != stage
            or receipt["source_sha256"] != data["graph_sha256"]
            or receipt["precision_constraints"] != "obey" or receipt["tf32"] is not False
            or receipt["fp32_targets"] != len(receipt["targets"]) or not receipt["targets"]
            or any(audit[k] != v for k, v in receipt.items() if k != "targets")
            or audit["batch"] != options["optimum"] or audit["conflicting_io"]
            or audit["accumulation_verified"] is not False):
        raise ValueError("선택 정밀도 설정 또는 엔진 검사에 모순이 있습니다.")
    tensors = [t[2] for t in receipt["targets"]]
    if (sorted(tensors) != sorted(audit["confirmed_fp32_io"] + list(audit["inconclusive"]))
            or len(set(tensors)) != len(tensors)
            or audit["complete_io_evidence"] != bool(audit["fp16_conv_io"] and not audit["inconclusive"])):
        raise ValueError("검사하지 못한 정밀도 구간이 누락됐습니다.")


def check_fallback(config, sizes, execution, placement):
    maximum, n = config["maximum"], sum(sizes)
    rule, batch = config["rule"], config["retry"]
    stats, reference = execution["fallback"], execution["reference"]
    calls, reasons = stats["calls"], stats["reasons"]
    if any(type(k) is not int or k < 0 for k in (*calls.values(), *reasons.values())):
        raise ValueError("선택 재추론 집계가 올바르지 않습니다.")
    retry = counts(stats["batches"]["retry"], batch)
    selected = sum(k * v for k, v in retry.items())
    if (stats["rule"] != rule or stats["retry_batch"] != batch or calls["failed_batches"]
            or calls["batches"] != len(sizes) or calls["retry_batches"] != sum(retry.values())
            or any(calls[k] != n for k in ("received", "detected", "first", "completed"))
            or any(calls[k] != selected for k in ("selected", "repeated", "replaced"))
            or any(counts(stats["batches"][k], maximum) != Counter(sizes) for k in ("det", "pose"))
            or selected > n or selected != sum(reasons.values()) or stats["selected_fraction"] != selected / n
            or stats["retry_fraction"] != selected / n):
        raise ValueError("지정한 재추론 설정과 실행 횟수가 다릅니다.")
    if rule == "off":
        if selected or reference is not None or placement["reference"] is not None or placement["reference_reused"]:
            raise ValueError("재추론을 끈 경로에 FP32 실행 결과가 섞였습니다.")
        return
    if (set(placement["reference"]) != {"det", "pose"} or reference["images"] != selected
            or counts(reference["batches"], batch) != retry or not 0 <= reference["dense_images"] <= selected
            or reference["detector_bytes"] != 36 * selected + reference["dense_images"] * DET_BYTES
            or reference["pose_bytes"] != selected * 133 * 3 * 4):
        raise ValueError("재추론 출력 전송량이 올바르지 않습니다.")
    for stage, p in placement["reference"].items():
        if (p["use_tf32"] is not False or p["io_binding"] is not True or p["dedicated_stream"] is not True
                or p["warmup_batches"] != [1, 2, 3, 4] or set(p["convolutions"]) != {"CUDAExecutionProvider"}
                or p["convolutions"]["CUDAExecutionProvider"] < 1
                or stage == "det" and (p["summary_bytes"] != 36 or p["per_image"] is not True
                                       or not re.fullmatch("[0-9a-f]{64}", p["ranked_sha256"]))):
            raise ValueError("FP32 재추론의 실행 공급자, 예열, 입출력을 확인하세요.")


def check_evidence(record):
    data, task, runtime = record["data"], record["task"], record["runtime"]
    config, observed = record["config"], record["observed"]
    sizes = focus.sizes_for(task, data)
    maximum = config["maximum"]
    if (not sizes or task["batch"] != maximum or not runtime.get("onnxruntime")
            or not runtime["tensorrt"].startswith("10.4.")
            or not all(math.isfinite(observed[k]) and observed[k] > 0 for k in ("startup_s", "peak_allocated_mib"))):
        raise ValueError("배치·버전·메모리·준비 시간이 올바르지 않습니다.")
    if "policy" in task:
        if (not math.isfinite(data["ready_s"]) or data["ready_s"] < 0
                or data["admission_ms"] != task["policy"]["admission_ms"]
                or data["expired"] or data["schedule_ok"] is not True):
            raise ValueError("서버 준비 또는 발송 시한을 확인하세요.")
    execution, placement = observed["execution"], observed["placement"]
    feed = placement["input"]
    if config["pinned"]:
        if (feed["pinned"] is not True or feed["maximum"] != maximum
                or feed["detector_bytes"] != PIXELS["det"] * maximum
                or feed["pose_bytes"] != PIXELS["pose"] * maximum or feed["scratch_bytes"] != PIXELS["pose"]):
            raise ValueError("호스트 전송 버퍼 조건이 다릅니다.")
    elif feed is not None:
        raise ValueError("호스트 버퍼를 끈 경로에 고정 버퍼가 있습니다.")
    for stage in ("det", "pose"):
        check_stage(stage, placement["fast"][stage], execution["fast"][stage], config, sizes, runtime)
    check_fallback(config, sizes, execution, placement)


if __name__ == "__main__":
    import l4_focus_report as report
    report.main(suite, check_evidence)
