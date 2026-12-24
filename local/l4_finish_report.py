"""정밀도·병렬 전처리·전송량·검출 순위 복구의 실제 실행 기록을 함께 확인한다."""
from collections import Counter
import math
import re

import l4_finish as suite
import l4_focus as focus
import l4_refine_report as refine


def check_workers(stats, sizes, count):
    if count == 1:
        if stats is not None:
            raise ValueError("단일 작업자 구성에 전처리 분할 내역이 섞였습니다.")
        return
    if (stats["workers"] != count or stats["minimum"] != dict(det=None, pose=4)
            or stats["extra_scratch_bytes"] != (count - 1) * refine.PIXELS["pose"]
            or set(stats["jobs"]) != {"det", "pose"}):
        raise ValueError("전처리 작업자 수·분할 기준·임시 공간이 다릅니다.")
    for stage in ("det", "pose"):
        expected = {str(n): hits * (min(count, n) if stage == "pose" and n >= 4 else 1)
                    for n, hits in Counter(sizes).items()}
        if stats["jobs"][stage] != expected:
            raise ValueError("전처리 실행 수가 실측 배치 수와 다릅니다.")


def check_provider(placement, config):
    if set(placement) != {"det", "pose"}:
        raise ValueError("검출·관절 엔진 두 개의 기록이 모두 필요합니다.")
    for stage, info in placement.items():
        if info["use_tf32"] is not config["tf32"]:
            raise ValueError("공급자의 TF32 허용 설정이 다릅니다.")
        if config["backend"].startswith("cuda"):
            if "trt_builder_optimization_level" in info or info.get("trt_kernels", 0):
                raise ValueError("순수 CUDA 비교에 TensorRT가 포함됐습니다.")
            continue
        dims = "640x640x3" if stage == "det" else "384x288x3"
        profile = {k: f"pixels:{n}x{dims}" for k, n in (
            ("min", 1), ("opt", config["optimum"]), ("max", config["maximum"]))}
        if (not re.fullmatch("[0-9a-f]{64}", info["cast_first_sha256"])
                or type(info["trt_builder_optimization_level"]) is not int
                or info["trt_builder_optimization_level"] != config["optimization_level"]
                or info["trt_profile"] != profile or info["trt_fp16_enable"] is not True):
            raise ValueError("TensorRT 입력·빌더 수준·배치 설정을 확인하세요.")


def check_evidence(record):
    import l4_focus_report as report
    import l4_session as session
    config, runtime = record["config"], record["runtime"]
    observed = record["observed"]
    task, data = record["task"], record["data"]
    sizes = focus.sizes_for(task, data)
    if runtime["tf32_override"] != (None if config["group"] in suite.TF32_GROUPS else "0"):
        raise ValueError("TF32 실행 환경이 계획과 다릅니다.")
    check_workers(observed.get("stream"), sizes, config.get("workers", 1))
    if "backend" not in config:
        return refine.check_evidence(record)
    check_provider(observed["placement"], config)
    if config["backend"].endswith("-levels"):
        return report.check_evidence(record)
    if (not sizes or runtime.get("onnxruntime") != "1.20.2" or task["batch"] != config["maximum"]
            or not all(math.isfinite(observed[k]) and observed[k] > 0 for k in ("startup_s", "peak_allocated_mib"))
            or observed["output_bytes"]["pose"] != sum(sizes) * 133 * 3 * 4):
        raise ValueError("ONNX 정밀도 비교의 배치·버전·전송량이 다릅니다.")
    if "policy" in task and (not math.isfinite(data["ready_s"]) or data["ready_s"] < 0
                             or data["admission_ms"] != task["policy"]["admission_ms"]
                             or data["expired"] or data["schedule_ok"] is not True):
        raise ValueError("HTTP 실행 준비 시간·발송 기록을 확인하세요.")
    if config["backend"].startswith("trt") and not str(runtime["tensorrt"]).startswith("10.4."):
        raise ValueError("선택한 TensorRT 버전으로 측정한 자료가 필요합니다.")
    session.check_evidence(task, config, record, use_tf32=config["tf32"])


if __name__ == "__main__":
    import l4_focus_report as report
    report.main(suite, check_evidence)
