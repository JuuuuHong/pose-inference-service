"""도착량 전환 서비스와 L4 수집 보고서를 로컬에서 대조한다. 후보를 선택하거나 저장하지 않는다."""
import argparse
from collections import Counter
import inspect
import json
import math
from pathlib import Path
import re
import shlex
import sys

import candidate
import fleet_trials
import l4_kernels_report as kernels
import l4_refine_report as refine
import l4_routed as suite
from l4_sweep import fingerprint
import peak_adaptive
import request_rate
import routed_runtime as runtime
import startup_review

# 명시한 로컬 검사 경로를 서비스의 기본 소스 경로보다 먼저 확인한다.
INFERENCE = Path(__file__).resolve().parents[1] / "inference"
sys.path.append(str(INFERENCE))
import server
import routed_service


_ERRORS = (ValueError, KeyError, TypeError, AttributeError, IndexError, ArithmeticError, OSError, EOFError, RuntimeError)
_ORDER = ("invalid", "incomplete", "failures", "matched")
_BASE = {runtime.TORCH: "motiphysio-peaks:local", runtime.TRT: "motiphysio-ort:local"}


def _env(source):
    env = {}
    for line in source.replace("\\\n", " ").splitlines():
        if line.startswith("ENV "):
            env.update(item.split("=", 1) for item in shlex.split(line[4:]))
    return env


def image(group):
    """Dockerfile의 정적 설정만 읽는다. 실제 빌드 산출물과 장치 기동은 별도 검증 대상이다."""
    source = (INFERENCE / "Dockerfile.routed").read_text()
    stages = re.split(r"^FROM (\S+) AS (\S+)\s*$", source, flags=re.MULTILINE)
    blocks = {name: (base, body) for base, name, body in zip(stages[1::3], stages[2::3], stages[3::3], strict=True)}
    if len(stages) != 7 or {name: row[0] for name, row in blocks.items()} != _BASE:
        raise ValueError("처리 방식과 기본 이미지의 연결이 다릅니다.")
    body = blocks[group][1]
    if group == runtime.TORCH:
        base = (INFERENCE / "Dockerfile.peaks").read_text()
        if "FROM motiphysio-service:local" not in base:
            raise ValueError("관절 재검사 기본 이미지가 다릅니다.")
        env = _env((INFERENCE / "Dockerfile").read_text() + "\n" + base)
    else:
        env, trt = startup_review.image("ort-runtime")
        if not trt:
            raise ValueError("TensorRT 실행 패키지를 확인하세요.")
    env.update(_env(body))
    expected = dict(ROUTED_BACKEND=group, PORT="8080", NVIDIA_TF32_OVERRIDE="0",
                    OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    commands = [line for line in body.splitlines() if line.startswith(("CMD ", "ENTRYPOINT "))]
    if (any(env.get(k) != v for k, v in expected.items()) or env.get("ORT_BACKEND")
            or commands != ['CMD ["python", "-B", "routed_service.py"]']
            or "USER 10001:10001" not in body.splitlines() or "EXPOSE 8080" not in body.splitlines()
            or routed_service.create_app is not server.create_app
            or "on_arrival" not in inspect.signature(server.create_app).parameters):
        raise ValueError("서비스 진입점, 도착 콜백 또는 고정 이미지 환경이 다릅니다.")
    return env


def environment(profile, policy):
    """백엔드는 이미지에서만 가져온다. 잘못된 이미지에 백엔드 이름을 덮어쓰지 않는다."""
    config = suite.configurations().get(profile)
    task = suite.tasks().get(f"transition-{profile}-{policy}")
    if not config or not task or config["service"] != profile:
        raise ValueError("측정 계획에 없는 프로필과 정책입니다.")
    group, option = config["group"], task["policy"]
    env = dict(ROUTED_PROFILE=profile, ROUTED_POLICY=policy)
    name, actual, setting = routed_service.configure({**image(group), **env})
    if (name != profile or fingerprint(config) != fingerprint(actual)
            or not candidate.same_policy(setting, option) or config["maximum"] != option["batch"]
            or option["prefetch"] is not (group == runtime.TORCH)
            or option["two_stage"] is not (group == runtime.TRT and policy != "main")
            or option["admission_ms"] or option["overload_wait_ms"]):
        raise ValueError("프로필과 운영 서비스의 처리 단계 또는 대기 정책이 다릅니다.")
    return env


def render(profile, policy):
    """예약 도메인의 템플릿과 이미지 매핑을 메모리에서만 검사한다."""
    env = environment(profile, policy)
    group = suite.configurations()[profile]["group"]
    uri = f"registry.invalid/motiphysio/{group}:offline"
    text, images, check = candidate._render(uri, 2, True, env)
    resources = candidate.kit.load_template(text)["Resources"]
    container, = [c for c in resources["Task"]["Properties"]["ContainerDefinitions"] if c["Name"] == "inference"]
    entries = container["Environment"]
    if (not check.ok or images != {"Pose": uri} or container["Image"] != {"Ref": "ImagePose"}
            or container.get("Command") or container.get("EntryPoint") or len(entries) != len(env)
            or {e["Name"]: e["Value"] for e in entries} != env or resources["Targets"]["Properties"]["Port"] != 8080):
        raise ValueError("템플릿의 이미지, 포트, 명령 또는 환경 변수가 다릅니다.")
    return text, images, check


def _plan(report):
    state = report["state"]
    expected = suite.identity(dict(suite=suite.SUITE, onnx=True, count=1000), False)
    tasks, scores, summary = suite.tasks(), report["scores"], report["summary"]
    missing = sorted(tasks.keys() - scores.keys())
    if (any(state[k] != expected[k] for k in ("mode", "suite", "plan"))
            or not re.fullmatch("[0-9a-f]{64}", state["bundle"]) or report.get("winner") is not None
            or type(report["checked"]) is not int or report["checked"] != len(scores)
            or scores.keys() - tasks.keys() or missing != report["missing"]
            or summary is not None and (summary["state"] != state or type(summary["missing"]) is not list
                                        or type(summary["events"]) is not list)
            or report["complete"] is not bool(summary and not (missing or summary["missing"] or summary["events"]))
            or any(not isinstance(report[k], dict) for k in ("placements", "runtimes", "estimates"))):
        raise ValueError("실측 계획 또는 수집 상태가 다릅니다.")
    groups = fleet_trials.groups(tasks)
    if len(groups) != 15 or report["estimates"].keys() - groups.keys():
        raise ValueError("측정 정책 개수 또는 추정 대상이 다릅니다.")
    return tasks, groups


def _trt(config, device, placement, execution, sizes, arrivals):
    kernels.check_builder(config, device, placement["fast"])
    maximum = config["maximum"]
    feed = dict(pinned=True, maximum=maximum, detector_bytes=refine.PIXELS["det"] * maximum,
                pose_bytes=refine.PIXELS["pose"] * maximum, scratch_bytes=refine.PIXELS["pose"])
    if (not candidate.same_policy({k: placement["input"][k] for k in feed}, feed)
            or type(placement["reference_reused"]) is not bool or config["peak_features"] is not True):
        raise ValueError("고정 전송 버퍼 또는 FP32 재검사 설정이 다릅니다.")
    for step in ("det", "pose"):
        stage = placement["fast"][step]
        refine.check_stage(step, stage, execution["fast"][step], config, sizes, device)
    refine.check_fallback(config, sizes, execution, placement)
    stats, fallback = execution["routes"], execution["fallback"]
    request_rate.verify(stats, config["rule"], config["busy"], arrivals=arrivals, sizes=sizes,
                        repeated=fallback["calls"]["selected"])
    reasons = Counter()
    for mode, usage in stats["modes"].items():
        reasons[stats["rules"][mode]] += usage["repeated"]
    if dict(+reasons) != fallback["reasons"]:
        raise ValueError("실제 재검사 규칙과 부하별 재검사 집계가 다릅니다.")


def _comparison(data, samples, sizes, direct):
    """정상·혼잡 전수 검사와 대조한 배치별 정답 및 미판정 건수를 HTTP 집계와 비교한다."""
    failed, judged = Counter(), Counter()
    for part in samples:
        failed.update({str(k): v for k, v in part["status_codes"].items()})
        failed["200"] -= part["judged"]
        judged.update({key: part[key] for key in ("correct", "wrong")})
    if not candidate.same_policy(data["failed_by_status"], dict(+failed)):
        raise ValueError("실패한 HTTP 상태 집계가 다릅니다.")
    actual = {}
    batches = Counter(sizes)
    previous_wrong = 0
    for k, row in data["judged_by_batch"].items():
        if (set(row) != {"both_correct", "recovered", "new_wrong", "both_wrong"}
                or any(type(v) is not int or v < 0 for v in row.values())
                or k != str(int(k)) or not 0 < sum(row.values()) <= int(k) * batches[int(k)]):
            raise ValueError("배치별 판정 수가 실제 처리 수와 다릅니다.")
        actual[k] = row["both_correct"] + row["recovered"], row["new_wrong"] + row["both_wrong"]
        previous_wrong += row["both_wrong"] + row["recovered"]
    if any(sum(v[i] for v in actual.values()) != judged[k] for i, k in enumerate(("correct", "wrong"))):
        raise ValueError("배치별 판정과 HTTP 정답·오답 수가 다릅니다.")
    # 발송 순서가 순환하므로 한 바퀴마다 전수 검사의 각 오답이 한 번씩 나타난다.
    rounds, rest = divmod(sum(s["sent"] for s in samples), direct["n"])
    base = rounds * direct["wrong"]
    if (previous_wrong > base + min(rest, direct["wrong"])
            or previous_wrong + sum(failed.values()) < base + max(0, rest - direct["correct"])):
        raise ValueError("HTTP 재판정에서 기록한 전수 검사 오답 수가 불가능합니다.")
    return actual


def _measurement(report, key, task, config, direct):
    row = report["scores"][key]
    observed = row["observed"]
    placement = report["placements"][row["placement_id"]]
    device = report["runtimes"][config["group"]]
    if (fingerprint(placement) != row["placement_id"] or fingerprint({k: row[k] for k in task}) != fingerprint(task)
            or ("policy" in row) != ("policy" in task)
            or any(startup_review._seconds(observed[k]) <= 0 for k in ("startup_s", "peak_allocated_mib"))):
        raise ValueError("실행 엔진, 측정 정책 또는 기동 기록이 다릅니다.")
    samples = startup_review._outcomes(row, task)
    sizes = startup_review._sizes(row, samples, config["maximum"])
    kind = task["kind"]
    if "policy" in task:
        arrivals = sum(s["sent"] for s in samples)
        startup_review._seconds(row["ready_s"])
        if (startup_review._seconds(row["elapsed_s"]) < sum(s["seconds"] for s in samples)
                or any(s["name"] != task["name"] or s["kind"] != "http" or s["batch"] != task["batch"]
                       or s["timeouts"] < s["http_504"] for s in samples)
                or any(v <= 0 for v in row["batches"].values())):
            raise ValueError("HTTP 구간의 발송 수·시간 또는 배치 크기가 다릅니다.")
        prior = None
        for field, ref in zip(("comparison", "busy_comparison"), direct, strict=True):
            if (field in row) != (ref in report["scores"]):
                raise ValueError("전수 검사와 HTTP 배치별 판정의 대조 기록이 다릅니다.")
            if field in row:
                current = _comparison(row[field], samples, sizes, report["scores"][ref])
                if prior is not None and current != prior:
                    raise ValueError("같은 HTTP 응답의 일반·혼잡 비교 결과가 다릅니다.")
                prior = current
    else:
        arrivals = request_rate.ENTER_COUNT if kind == "screen" else 0
        errors = report["errors"]["summary"][key]
        if (row["n"] != 1000 or row["partial_images"] != row["n"] % row["batch"]
                or errors["n"] != row["n"] or errors["wrong"] != row["wrong"]
                or sum(errors[k] for k in ("xy_only", "xyz_only", "both")) != row["wrong"]
                or not math.isclose(startup_review._seconds(row["seconds"]) * 1000 / row["n"],
                                    sum(startup_review._seconds(row[k]) for k in
                                        ("model_ms_per_image", "decode_ms_per_image")))
                or not math.isclose(startup_review._seconds(row["images_per_second"]) * row["seconds"], row["n"])):
            raise ValueError("전수 입력 수 또는 추론과 디코딩의 총 시간이 다릅니다.")
    execution = observed["execution"]
    if config["group"] == runtime.TORCH:
        required = dict(device="NVIDIA L4", torch="2.1.2+cu121", cuda="12.1", architecture="x86_64", tf32_override="0")
        if (any(device[k] != v for k, v in required.items()) or type(device["cudnn"]) is not int
                or device["cudnn"] <= 0 or "policy" in task and execution["batches"] != row["batches"]):
            raise ValueError("관절 재검사 환경이나 실행 배치가 다릅니다.")
        peak_adaptive.check_evidence(placement, execution, sizes, config["rule"], config["busy"], arrivals=arrivals)
    else:
        _trt(config, device, placement, execution, sizes, arrivals)
    routes = execution["routes"]
    if kind == "screen" and (routes["entered"] != 1 or routes["left"] or routes["modes"]["busy"]["images"] != 1000):
        raise ValueError("혼잡 경로를 전수 검사하지 않았습니다.")
    if "policy" in task and not routes["entered"]:
        # 각 관측 구간에 진입 기준보다 한 건씩 적게 도착하더라도 넘을 수 없는 수다.
        windows = 1 + math.floor(row["elapsed_s"] / request_rate.ENTER_SECONDS)
        if arrivals > windows * (request_rate.ENTER_COUNT - 1):
            raise ValueError("발송량에 필요한 혼잡 진입 기록이 없습니다.")
    return samples, routes


def _assess(report, profile, policy, tasks, groups):
    tag = f"{profile}-{policy}"
    result = dict(profile=profile, policy=policy, status="invalid", matched=0, missing=[], invalid=[], failures={},
                  http={}, startup_verified=False, max_model_and_worker_s=None)
    try:
        http, validation, (screen,) = groups[tag]
        _, _, check = render(profile, policy)
        config = suite.configurations()[profile]
    except _ERRORS:
        result["invalid"].append("template")
        return result
    result["template"] = dict(group=config["group"], security=check.security_points,
                              operations=check.ops_points, gpu_max=check.gpu_max)
    direct = (validation, screen)
    placements, setup, blocked = set(), [], []
    for key in (*direct, *http.values()):
        task = tasks[key]
        if key in report["missing"]:
            result["missing"].append(key)
            continue
        row = report["scores"][key]
        try:
            samples, routes = _measurement(report, key, task, config, direct)
        except _ERRORS:
            result["invalid"].append(key)
            continue
        placements.add(row["placement_id"])
        result["matched"] += 1
        if "policy" in task:
            setup.append(row["observed"]["startup_s"] + row["ready_s"])
            role = task.get("stage", "transition")
            aggregate = {k: sum(s[k] for s in samples) for k in ("sent", "correct", "wrong", "failed")}
            judged = aggregate["correct"] + aggregate["wrong"]
            result["http"][role] = dict(**aggregate, accuracy=aggregate["correct"] / judged if judged else None,
                                        success_rate=aggregate["correct"] / aggregate["sent"],
                                        correct_per_second=aggregate["correct"] / row["elapsed_s"],
                                        normal=routes["modes"]["normal"], busy=routes["modes"]["busy"])
        else:
            result[task["kind"]] = {k: row[k] for k in ("n", "correct", "wrong", "timeouts", "accuracy")}
        for sample in samples:
            failures = {k: sample.get(k, 0) for k in (
                "wrong", "failed", "bad_format", "timeouts", "http_503", "http_504", "transport_errors")}
            if any(failures.values()):
                label = ("t-" if task["kind"] == "transition" else "") + sample.get("stage", "validation")
                if task["kind"] == "screen":
                    label = screen
                blocked.append(label)
                result["failures"][label] = failures
    if len(placements) > 1:
        result["invalid"].append("placement")
    # 0건 정답인 부하 구간은 지연 분포도 추정값도 만들 수 없다.
    try:
        estimate = report["estimates"].get(tag)
        if not result["invalid"]:
            available = not result["missing"] and all(s["correct"] for k in http.values()
                                                       for s in report["scores"][k].get("stages", [report["scores"][k]]))
            if ((tag in report["estimates"]) != available or available and (
                    estimate["name"] != profile or not candidate.same_policy(estimate["policy"], tasks[http["transition"]]["policy"])
                    or sorted(estimate["blocked_by"]) != sorted(blocked))):
                raise ValueError("무실패 조건과 추정 기록이 다릅니다.")
    except _ERRORS:
        result["invalid"].append("estimate")
    result["max_model_and_worker_s"] = max(setup, default=None)
    if not result["invalid"]:
        result["status"] = "incomplete" if result["missing"] else "failures" if result["failures"] else "matched"
        result["blocked_by"] = sorted(blocked)
    return result


def assess(report, profile, policy):
    """일부만 회수한 보고서에서도 선택한 정책의 누락과 오류를 구별한다."""
    try:
        return _assess(report, profile, policy, *_plan(report))
    except _ERRORS:
        return dict(profile=profile, policy=policy, status="invalid", invalid=["report"])


def review(report, *, raw=None, bundle=None):
    """집계 대조와 원본 재채점을 구별한다. 원본과 측정 패키지는 항상 한 쌍으로 받는다."""
    result = dict(mode="offline", suite=suite.SUITE, status="invalid", candidates=[],
                  raw_verified=False, image_verified=False, startup_verified=False)
    try:
        tasks, groups = _plan(report)
        if raw is not None or bundle is not None:
            if raw is None or bundle is None:
                raise ValueError("원본과 측정 패키지가 모두 필요합니다.")
            selected, excluded, checked = fleet_trials.inputs(report, raw, bundle, None)
            if checked != report["checked"] or selected.keys() | excluded.keys() != groups.keys():
                raise ValueError("원본 재채점 범위가 수집 보고서와 다릅니다.")
            result["raw_verified"] = True
        rows = [_assess(report, *tag.rsplit("-", 1), tasks, groups) for tag in sorted(groups)]
        statuses = {r["status"] for r in rows}
        if not report["complete"]:
            statuses.add("incomplete")
        result.update(status=next(k for k in _ORDER if k in statuses), candidates=rows, report_complete=report["complete"])
    except _ERRORS:
        result["invalid"] = ["raw" if raw is not None or bundle is not None else "report"]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="로컬 L4 도착량 전환 실험의 수집 JSON")
    parser.add_argument("--raw", type=Path, help="원본 측정 폴더")
    parser.add_argument("--bundle", type=Path, help="원본에 대응하는 로컬 측정 패키지")
    args = parser.parse_args(argv)
    try:
        data = json.loads(args.report.read_text(encoding="utf-8"))
        result = review(data, raw=args.raw, bundle=args.bundle)
    except (OSError, ValueError):
        result = dict(mode="offline", status="invalid", invalid=["report"], candidates=[])
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 2 if result["status"] == "invalid" else 0


if __name__ == "__main__":
    raise SystemExit(main())
