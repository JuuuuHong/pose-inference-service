"""L4 재검사 조건을 로컬에서 재구성하고 엔진 실행 횟수와 대조한다."""
import math

import l4_focus
import l4_kernels_report
import l4_peaks as suite
import peak_policy


def check_evidence(record):
    import peak_runtime
    config, runtime, task = record["config"], record["runtime"], record["task"]
    data, observed = record["data"], record["observed"]
    required = dict(torch="2.1.2+cu121", cuda="12.1", tf32_override="0",
                    architecture="x86_64", device="NVIDIA L4")
    if (config != suite.configurations()[task["name"]] or task["batch"] != suite.BATCH
            or any(runtime.get(k) != v for k, v in required.items()) or not runtime.get("cudnn")
            or not all(math.isfinite(observed[k]) and observed[k] > 0 for k in ("startup_s", "peak_allocated_mib"))):
        raise ValueError("재검사 환경의 배치·CUDA·기동 조건을 확인하세요.")
    sizes = l4_focus.sizes_for(task, data)
    rule, actual = config["rule"], observed["execution"]
    peak_runtime.check_evidence(observed["placement"], actual, sizes, rule)
    if "policy" in task:
        if (not math.isfinite(data["ready_s"]) or data["ready_s"] < 0 or data["expired"]
                or data["schedule_ok"] is not True or data["admission_ms"] != task["policy"]["admission_ms"]
                or "features" in data):
            raise ValueError("HTTP 예열·발송 일정 또는 수집 범위가 다릅니다.")
        if task.get("stage") != "duration":
            l4_kernels_report.check_batches(data, config["maximum"])
    else:
        rows = data["features"]
        if (task["kind"] != "validation" or len(rows) != task["n"]
                or sum(peak_policy.decision(rule, r) for r in rows) != actual["selected"]):
            raise ValueError("실제 선택 수와 재검사 기준으로 재구성한 수가 다릅니다.")


if __name__ == "__main__":
    import l4_focus_report as report
    report.main(suite, check_evidence)
