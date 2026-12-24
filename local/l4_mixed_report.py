"""입력·출력 정밀도 지정과 실제 그래프 재생 수를 검증한 뒤 로컬 정답으로 채점한다."""
import math

import l4_focus as focus
import l4_mixed as suite
import l4_refine_report as refine
import torch_math
import trt_accuracy


def check_evidence(record):
    data, task, runtime = record["data"], record["task"], record["runtime"]
    config, observed = record["config"], record["observed"]
    group, name = config["group"], task["name"]
    override = None if group in suite.TF32_GROUPS else "0"
    if runtime["tf32_override"] != override or config != suite.configurations()[name]:
        raise ValueError("정밀도 실험의 프로세스 설정 또는 과제가 다릅니다.")
    if group == suite.TRT_GROUP:
        if (runtime["torch"] != "2.5.1+cu124" or runtime["cuda"] != "12.4"
                or runtime["onnxruntime"] != "1.20.2" or runtime["tensorrt"] != "10.4.0"):
            raise ValueError("직접 실행과 재추론의 라이브러리 버전이 다릅니다.")
        refine.check_evidence(record)
        for stage, info in observed["placement"]["fast"].items():
            scope = config[stage + "_scope"]
            if (scope not in trt_accuracy.SCOPES[stage]
                    or info["selective"]["policy_sha256"] != trt_accuracy.policy_sha256(scope)):
                raise ValueError("입력·출력 정밀도 설정 코드의 해시를 확인하세요.")
        return
    sizes = focus.sizes_for(task, data)
    placement = observed["placement"]
    if (not sizes or task["batch"] != config["maximum"] or group not in suite.PRIMARY
            or runtime["torch"] != "2.1.2+cu121" or runtime["cuda"] != "12.1"
            or runtime["architecture"] != "x86_64" or not runtime["cudnn"]
            or placement["tf32_override"] != override
            or not all(math.isfinite(observed[k]) and observed[k] > 0 for k in ("startup_s", "peak_allocated_mib"))):
        raise ValueError("PyTorch 실측의 버전·실행 환경·준비 시간 또는 배치를 확인하세요.")
    if "policy" in task and (not math.isfinite(data["ready_s"]) or data["ready_s"] < 0
                             or data["admission_ms"] != task["policy"]["admission_ms"]
                             or data["expired"] or data["schedule_ok"] is not True):
        raise ValueError("워커 준비 또는 발송 시한을 확인하세요.")
    torch_math.check_evidence(name, placement, observed["execution"], sizes,
                              batches=tuple(range(1, config["maximum"] + 1)))


if __name__ == "__main__":
    import l4_focus_report as report
    report.main(suite, check_evidence)
