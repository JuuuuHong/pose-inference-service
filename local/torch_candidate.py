"""PyTorch 서비스의 고정 환경과 수집 보고서만 로컬에서 대조한다. 배포 파일은 만들지 않는다."""
import argparse
import json
from pathlib import Path
import re

import candidate
import l4_mixed
import l4_peaks
import l4_plan
from l4_sweep import fingerprint
import peak_service
import startup_review
import torch_math_service


_SUITES = {s.SUITE: s for s in (l4_mixed, l4_peaks)}
_MATH = frozenset((name, "main") for name in torch_math_service.torch_math.profiles())
_ERRORS = (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError)


def _suite(profile, policy):
    if (profile, policy) in _MATH:
        return l4_mixed
    if (profile, policy) in peak_service.SUPPORTED:
        return l4_peaks
    raise ValueError("검사할 수 없는 PyTorch 프로필 또는 대기 정책입니다.")


def _policy(env):
    return dict(batch=int(env["BATCH_SIZE"]), prefetch=env["DETECTION_PREFETCH"] == "1",
                queue=int(env["MAX_PENDING_BATCHES"]), overload_wait_ms=int(env["OVERLOAD_WAIT_MS"]),
                two_stage=env["TWO_STAGE"] == "1", admission_ms=int(env["ADMISSION_MS"]))


def environment(profile, policy="main"):
    """서비스 설정 함수를 새 사전에 적용한다. 현재 프로세스나 이미지 환경은 변경하지 않는다."""
    suite = _suite(profile, policy)
    if suite is l4_mixed:
        env = dict(torch_math_service.FIXED, MATH_PROFILE=profile)
        if torch_math_service.configure_math(env) != profile:
            raise ValueError("합성곱 정밀도 설정이 다릅니다.")
    else:
        queue, wait = peak_service.POLICIES[policy]
        env = dict(peak_service.FIXED, PEAK_PROFILE=profile, PEAK_POLICY=policy,
                   MAX_PENDING_BATCHES=str(queue), OVERLOAD_WAIT_MS=str(wait))
        if peak_service.configure_peak(env) != (profile, policy):
            raise ValueError("재검사 서비스 설정이 다릅니다.")
    config = suite.configurations()[profile]
    transition = suite.tasks()[f"transition-{profile}-{policy}"]
    # 실험 실행기가 고정한 값도 대조한다. 서비스에서 기본값을 바꿔도 옛 실측과 섞이지 않는다.
    peaks = suite is l4_peaks
    fixed = dict(DEVICE="cuda:0", MODEL_PROFILE="direct", BATCH_PIXELS="1", DETECTOR_GRAPH_BATCHES="1,2,3,4",
                 POSE_GRAPH_BATCHES="1,2,3,4", RATE_SWITCH="0", ORT_PIPELINE="0", WAIT_MS="2", ADAPTIVE_WAIT="1",
                 OVERLOAD_WINDOW_MS="100", PRECISION="fp16" if peaks else "fp32", PRECONVERT_HALF=str(int(peaks)))
    if (any(env.get(k) != v for k, v in fixed.items()) or config["service"] != profile
            or config["maximum"] != int(env["BATCH_SIZE"])
            or not candidate.same_policy(_policy(env), transition["policy"])
            or (suite is l4_peaks and config["rule"] != peak_service.PROFILES[profile])
            or (suite is l4_mixed and config["tf32"] != ("NVIDIA_TF32_OVERRIDE" not in env))):
        raise ValueError("서비스와 실험의 프로필·정밀도 또는 배치 정책이 다릅니다.")
    return env


def render(profile, policy="main"):
    """예약 도메인으로 메모리에서만 공식 검사기를 실행하고 컨테이너 환경을 다시 읽는다."""
    env = environment(profile, policy)
    name = "math" if "MATH_PROFILE" in env else "peaks"
    image = f"registry.invalid/motiphysio/{name}:offline"
    text, images, check = candidate._render(image, 2, True, env)
    task = candidate.kit.load_template(text)["Resources"]["Task"]["Properties"]
    containers = [c for c in task["ContainerDefinitions"] if c["Name"] == "inference"]
    if len(containers) != 1 or not check.ok or images != {"Pose": image}:
        raise ValueError("검사한 태스크나 이미지 매핑이 다릅니다.")
    container = containers[0]
    entries = container["Environment"]
    if (container["Image"] != {"Ref": "ImagePose"} or container.get("Command") or container.get("EntryPoint")
            or len(entries) != len(env) or {item["Name"]: item["Value"] for item in entries} != env):
        raise ValueError("검사한 템플릿의 서비스 진입점이나 환경 변수가 다릅니다.")
    return text, images, check


def _validate_report(report, suite):
    state = report["state"]
    expected = suite.identity(dict(suite=suite.SUITE, onnx=suite is l4_mixed, count=l4_plan.COUNT), False)
    if (any(state[k] != expected[k] for k in ("mode", "suite", "plan"))
            or not re.fullmatch("[a-f0-9]{64}", state["bundle"])):
        raise ValueError("다른 실험의 실행 기록입니다.")
    scores, summary = report["scores"], report["summary"]
    tasks = suite.tasks()
    missing = sorted(tasks.keys() - scores.keys())
    if (type(report["checked"]) is not int or report["checked"] != len(scores)
            or scores.keys() - tasks.keys() or report["missing"] != missing
            or summary is not None and (summary["state"] != state
                                        or any(type(summary[k]) is not list for k in ("missing", "events")))
            or report["complete"] is not bool(summary and not (missing or summary["missing"] or summary["events"]))
            or not isinstance(report["runtimes"], dict) or not isinstance(report["placements"], dict)):
        raise ValueError("예정 과제와 수집된 과제의 개수, 누락 또는 완료 기록이 다릅니다.")


def _measurement(report, suite, config, env, task, row):
    """원본 사진이나 좌표를 읽지 않고 집계에 있는 배치·그래프·처리 수를 대조한다."""
    runtime = report["runtimes"][config["group"]]
    required = dict(device="NVIDIA L4", architecture="x86_64", torch="2.1.2+cu121", cuda="12.1",
                    tf32_override=env.get("NVIDIA_TF32_OVERRIDE"))
    if (any(runtime[k] != v for k, v in required.items())
            or type(runtime["cudnn"]) is not int or runtime["cudnn"] <= 0):
        raise ValueError("실측 장치 또는 실행 환경이 다릅니다.")
    placement = report["placements"][row["placement_id"]]
    observed = row["observed"]
    if (fingerprint(placement) != row["placement_id"] or ("policy" in row) != ("policy" in task)
            or any(startup_review._seconds(observed[k]) <= 0 for k in ("startup_s", "peak_allocated_mib"))):
        raise ValueError("실행 프로필, 시작 또는 메모리 기록이 다릅니다.")
    samples = startup_review._outcomes(row, task)
    sizes = startup_review._sizes(row, samples, config["maximum"])
    if "policy" in task:
        startup_review._seconds(row["ready_s"])
        if (not candidate.same_policy(row["policy"], _policy(env)) or row["batches"] != observed["execution"]["batches"]
                or startup_review._seconds(row["elapsed_s"]) < sum(s["seconds"] for s in samples)
                or any(s["name"] != task["name"] or s["kind"] != "http" or s["batch"] != task["batch"]
                       for s in samples)):
            raise ValueError("HTTP 설정, 전환 구간 또는 경과 시간이 다릅니다.")
    if suite is l4_mixed:
        if placement["tf32_override"] != runtime["tf32_override"]:
            raise ValueError("캡처 당시 TF32 설정이 다릅니다.")
        torch_math_service.torch_math.check_evidence(task["name"], placement, observed["execution"], sizes,
                                                     batches=torch_math_service.BATCHES)
    else:
        peak_service.peak_runtime.check_evidence(placement, observed["execution"], sizes, config["rule"])
    return samples


def _status(result):
    if result["invalid"]:
        return "invalid"
    if result["missing"]:
        return "incomplete"
    return "failures" if result["failures"] else "matched"


def assess(report, profile, policy="main"):
    """동일 프로필의 직접 검사와 지정한 대기 정책에 속하는 부하·전환 구간만 비교한다."""
    suite = _suite(profile, policy)
    result = dict(profile=profile, policy=policy, status="invalid", matched=0, missing=[], invalid=[],
                  failures={}, startup_verified=False, max_model_and_worker_s=None)
    try:
        _, _, check = render(profile, policy)
        env = environment(profile, policy)
    except _ERRORS:
        result["invalid"].append("template")
        return result
    result["template"] = dict(security=check.security_points, operations=check.ops_points, gpu_max=check.gpu_max)
    try:
        _validate_report(report, suite)
    except _ERRORS:
        result["invalid"].append("report")
        return result
    config = suite.configurations()[profile]
    setup = []
    target = _policy(env)
    for key, task in suite.tests(profile):
        if "policy" in task and not candidate.same_policy(task["policy"], target):
            continue
        if key in report["missing"]:
            result["missing"].append(key)
            continue
        row = report["scores"][key]
        try:
            samples = _measurement(report, suite, config, env, task, row)
        except _ERRORS:
            result["invalid"].append(key)
            continue
        result["matched"] += 1
        if "policy" in task:
            setup.append(row["observed"]["startup_s"] + row["ready_s"])
        if task["kind"] == "validation":
            result["validation"] = {k: row[k] for k in ("correct", "wrong", "judged", "timeouts")}
        if task.get("stage") == "peak":
            result["peak"] = dict(correct=row["correct"], sent=row["sent"], rejected=row["http_503"],
                                  correct_per_second=row["correct"] / row["elapsed_s"])
        for sample in samples:
            failures = {k: sample.get(k, 0) for k in ("wrong", "failed", "timeouts", "http_503")}
            if any(failures.values()):
                label = key + "/" + sample["stage"] if task["kind"] == "transition" else key
                result["failures"][label] = failures
    if result["matched"] + len(result["missing"]) + len(result["invalid"]) != len(l4_plan.RATES) + 2:
        result["invalid"].append("policy")
    result["max_model_and_worker_s"] = max(setup, default=None)
    result["status"] = _status(result)
    return result


def review(report):
    """보고서에 해당하는 모든 PyTorch 조합을 검사한다. 순위를 매기거나 후보를 선택하지 않는다."""
    result = dict(mode="offline", status="invalid", candidates=[])
    try:
        suite = _SUITES[report["state"]["suite"]]
        _validate_report(report, suite)
    except _ERRORS:
        result["invalid"] = ["report"]
        return result
    pairs = _MATH if suite is l4_mixed else peak_service.SUPPORTED
    rows = [assess(report, *pair) for pair in sorted(pairs)]
    statuses = {r["status"] for r in rows}
    if not report["complete"]:
        statuses.add("incomplete")
    status = next(k for k in ("invalid", "incomplete", "failures", "matched") if k in statuses)
    return dict(mode="offline", suite=suite.SUITE, status=status, report_complete=report["complete"], candidates=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="혼합 정밀도 또는 재검사 실험의 로컬 수집 JSON")
    args = parser.parse_args(argv)
    try:
        result = review(json.loads(args.report.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        result = dict(mode="offline", status="invalid", invalid=["report"], candidates=[])
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 2 if result["status"] == "invalid" else 0


if __name__ == "__main__":
    raise SystemExit(main())
