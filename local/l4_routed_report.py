"""직접 실행과 HTTP의 수요 규칙, 실제 재검사 수, 정확도 입력을 대조한다."""
from collections import Counter
import math

import l4_focus
import l4_kernels_report as kernels
import l4_refine_report as refine
import l4_routed as suite
import peak_adaptive
import peak_policy
import request_rate


def _exposures(task, data, config, stats, selected):
    normal, busy = config["rule"], config["busy"]
    kind = task["kind"]
    sizes = l4_focus.sizes_for(task, data)
    arrivals = {"validation": 0, "screen": request_rate.ENTER_COUNT}.get(kind, data.get("planned"))
    request_rate.verify(stats, normal, busy, arrivals=arrivals, sizes=sizes, repeated=selected)
    if kind == "validation":
        rows = data["features"]
        if (len(rows) != task["n"] or stats["modes"]["normal"]["images"] != task["n"]
                or sum(peak_policy.decision(normal, row) for row in rows) != selected):
            raise ValueError("평시 전수 검사의 재검사 선택 근거가 다릅니다.")
    elif "features" in data:
        raise ValueError("평시 직접 실행에서만 신호를 수집해야 합니다.")
    if kind == "screen":
        if (stats["entered"] != 1 or stats["left"] or stats["modes"]["busy"]["images"] != task["n"]):
            raise ValueError("혼잡 시 재검사 정책을 전수 검사하지 못했습니다.")
    elif kind in ("http", "transition"):
        if (not math.isfinite(data["ready_s"]) or data["ready_s"] < 0 or data["expired"]
                or data["schedule_ok"] is not True or data["admission_ms"] != task["policy"]["admission_ms"]
                or data["sent"] != arrivals):
            raise ValueError("실제 HTTP 발송과 도착 또는 지연이 다릅니다.")
        if task.get("stage") != "duration":
            kernels.check_batches(data, config["maximum"])
    return arrivals


def check_evidence(record):
    task, config, observed, runtime = (record[k] for k in ("task", "config", "observed", "runtime"))
    if (config != suite.configurations()[task["name"]] or task["batch"] != config["maximum"]
            or runtime.get("tf32_override") != "0" or runtime["device"] != "NVIDIA L4"
            or not all(math.isfinite(observed[k]) and observed[k] > 0 for k in ("startup_s", "peak_allocated_mib"))):
        raise ValueError("전환 검사의 모델 설정·장치·기동 시간이 다릅니다.")
    data = record["data"]
    sizes = l4_focus.sizes_for(task, data)
    execution, placement = observed["execution"], observed["placement"]
    stats = execution["routes"]
    if config["group"] in suite.PRIMARY:
        if (runtime["torch"] != "2.1.2+cu121" or runtime["cuda"] != "12.1"
                or runtime["architecture"] != "x86_64" or not runtime.get("cudnn")):
            raise ValueError("관절 재검사용 PyTorch 환경을 확인하세요.")
        arrivals = _exposures(task, data, config, stats, execution["selected"])
        peak_adaptive.check_evidence(placement, execution, sizes, config["rule"], config["busy"],
                                     arrivals=arrivals)
    else:
        kernels.check_builder(config, runtime, placement["fast"])
        refine.check_evidence(record)
        fallback = execution["fallback"]
        _exposures(task, data, config, stats, fallback["calls"]["selected"])
        expected = Counter()
        for mode, row in stats["modes"].items():
            expected[stats["rules"][mode]] += row["repeated"]
        if dict(+expected) != fallback["reasons"]:
            raise ValueError("혼잡도별 재검사 이유와 처리 수가 다릅니다.")


if __name__ == "__main__":
    import l4_focus_report as report
    report.main(suite, check_evidence)
