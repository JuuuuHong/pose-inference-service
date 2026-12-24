"""관절 입력의 정수표·픽셀 전송량과 실행 엔진·좌표가 일치하는지 검사한다."""
import re

import gpu_pose_evidence as evidence
import l4_flow_report as flow
import l4_kernels_report as kernels
import l4_refine_report as refine
import l4_warp as suite
import nvjpeg_review


def check_warp(mode, observed, runtime):
    feed = observed["placement"]["input"]
    fast = observed["execution"]["fast"]
    if runtime.get("triton") != "3.1.0" or runtime.get("opencv") != "4.10.0":
        raise ValueError("관절 입력 라이브러리 버전이 다릅니다.")
    if mode == "opencv":
        if "warp" in feed or "warp" in fast["pose"]:
            raise ValueError("CPU 대조군에 장치 보간 결과가 포함되어 있습니다.")
        return
    evidence.check(feed, fast, mode)
    info = feed["warp"]
    if info["version"] != runtime[mode] or info["opencv"] != runtime["opencv"]:
        raise ValueError("장치 보간 라이브러리와 측정 환경의 버전이 다릅니다.")


def check_evidence(record):
    task, config = record["task"], record["config"]
    if (config != suite.configurations()[task["name"]]
            or task != suite.tasks().get(record["key"])):
        raise ValueError("관절 입력 계획과 실제 실행 설정이 다릅니다.")
    observed, runtime = record["observed"], record["runtime"]
    kernels.check_builder(config, runtime, observed["placement"]["fast"])
    if "policy" in task:
        kernels.check_batches(record["data"], config["maximum"])
        flow.check_times(task, record["data"])
    refine.check_evidence(record)
    check_warp(config["warp"], observed, runtime)
    nvjpeg_review.check(record)


def compare(scores, placements):
    """엔진이 다르면 속도나 좌표의 차이를 보간 방식의 효과로 해석하지 않는다."""
    result = {}
    for precision in suite.runtime.PRECISIONS:
        control = None
        for mode in suite.runtime.MODES:
            name = f"warp-{precision}-{mode}"
            key = "final-" + name + "-b4"
            if key not in scores:
                continue
            direct = scores[key]
            placement_id = direct["placement_id"]
            stages = placements[placement_id]["fast"]
            fingerprint = tuple(stages[k]["engine_sha256"] for k in ("det", "pose"))
            coordinates = direct["coordinates_sha256"]
            if any(not re.fullmatch("[0-9a-f]{64}", v) for v in (*fingerprint, coordinates)):
                raise ValueError("엔진 또는 좌표 지문이 잘못되었습니다.")
            if any(scores[k]["placement_id"] != placement_id for k, task in suite.tests(name) if k in scores):
                raise ValueError("관절 입력 경로별 직접 측정과 HTTP 실행 상태가 다릅니다.")
            if mode == "opencv":
                control = (fingerprint, coordinates)
            same = None if control is None else fingerprint == control[0]
            pose = direct["observed"]["execution"]["fast"]["pose"]
            transfer = pose.get("warp")
            result[name] = dict(same_engine=same,
                                same_coordinates=coordinates == control[1] if same else None,
                                gpu=transfer["gpu"] if transfer else 0,
                                images=pose["images"],
                                pose_h2d=transfer["table_h2d_bytes"] + transfer["crop_h2d_bytes"]
                                if transfer else pose["input_bytes"],
                                additional_d2d=transfer["snapshot_d2d_bytes"] if transfer else 0)
    return result


if __name__ == "__main__":
    import l4_focus_report as report
    report.main(suite, check_evidence)
