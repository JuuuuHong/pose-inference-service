"""TF32 허용 범위별 서비스 설정과 L4 측정 근거를 로컬에서만 검사한다."""
import argparse
import json
import math
from pathlib import Path
import re

import candidate
import dual_candidate as dual
import dual_evidence as evidence
import fleet_review
import fleet_trials
import l4_projection as projection
from l4_sweep import BROKEN_RECORD, fingerprint
import l4_tensor as suite
import l4_branches as branches
import l4_tensor_report as judge
import routed_candidate as common
import startup_review
import tensor_service as service


DOCKERFILE = Path(__file__).resolve().parents[1] / "inference/Dockerfile.tensor"
_ERRORS = common._ERRORS + BROKEN_RECORD + (candidate.kit.TemplateError,)


def image():
    """기본 이미지의 환경과 서비스가 물려받는 빈 TF32 설정을 그대로 검사한다."""
    source = DOCKERFILE.read_text(encoding="utf-8")
    env, trt = startup_review.image("ort-runtime")
    lines = [s.strip() for s in source.replace("\\\n", " ").splitlines() if s.strip() and not s.lstrip().startswith("#")]
    env.update(common._env("\n".join(lines)))
    commands = [s for s in lines if not s.startswith(("ENV ", "RUN "))]
    expected = dict(ORT_BACKEND="", HOST="0.0.0.0", PORT="8080", NVIDIA_TF32_OVERRIDE="",
                    OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    if (not trt or any(env.get(k) != v for k, v in expected.items())
            or {"TENSOR_PROFILE", "TENSOR_POLICY"} & env.keys()
            or "compute" not in env.get("NVIDIA_DRIVER_CAPABILITIES", "").split(",")
            or commands != ["FROM motiphysio-ort:local AS trt-tensor", "WORKDIR /app",
                            "COPY local/tensor_runtime.py local/tensor_service.py local/trt_branches.py local/branch_runtime.py ./",
                            "USER 10001:10001",
                            "EXPOSE 8080", 'CMD ["python", "-B", "tensor_service.py"]']
            or service.create_app is not common.server.create_app):
        raise ValueError("TensorRT 이미지의 대상·운영 모듈·기본 연산 조건이 다릅니다.")
    return env


def environment(profile, policy):
    """설정 사본에만 서비스 진입점을 적용하고 템플릿용 변수 두 개를 돌려준다."""
    study = branches if profile in branches.configurations() else suite
    config = study.configurations().get(profile)
    task = study.tasks().get(f"transition-{profile}-{policy}")
    if not config or not task or config["service"] != profile:
        raise ValueError("측정 계획에 없는 프로필 또는 정책입니다.")
    env = dict(TENSOR_PROFILE=profile, TENSOR_POLICY=policy)
    process = {**image(), **env}
    name, actual, option = service.configure(process)
    allow = config["group"] in study.TF32_GROUPS
    if (name != profile or fingerprint(actual) != fingerprint(config)
            or not candidate.same_policy(option, task["policy"]) or option["batch"] != config["maximum"]
            or option["prefetch"] is not False or option["two_stage"] is not (policy == "split")
            or allow != any(config[k + "_precision"] == "tf32" for k in ("det", "pose"))
            or (service.OVERRIDE in process if allow else process.get(service.OVERRIDE) != "0")):
        raise ValueError("프로세스에 적용한 TF32 허용 조건이나 대기 정책이 다릅니다.")
    return env


def render(profile, policy):
    env = environment(profile, policy)
    uri = "registry.invalid/motiphysio/trt-tensor:offline"
    text, images, check = candidate._render(uri, 2, True, env)
    resources = candidate.kit.load_template(text)["Resources"]
    container, = (c for c in resources["Task"]["Properties"]["ContainerDefinitions"] if c["Name"] == "inference")
    entries = container["Environment"]
    if (not check.ok or images != {"Pose": uri} or container["Image"] != {"Ref": "ImagePose"}
            or container.get("Command") or container.get("EntryPoint") or len(entries) != len(env)
            or {e["Name"]: e["Value"] for e in entries} != env or resources["Targets"]["Properties"]["Port"] != 8080
            or check.gpu_max != 8):
        raise ValueError("검사할 이미지·태스크·포트·프로필 또는 GPU 수가 다릅니다.")
    for prefix, checks, n in (("S", check.security, 15), ("O", check.ops, 5)):
        if (len(checks) != n or {r["id"] for r in checks} != {f"{prefix}{i:02}" for i in range(1, n + 1)}
                or any(r["passed"] is not True for r in checks)):
            raise ValueError("보안 15개 및 운영 5개 검사를 모두 통과해야 합니다.")
    return text, images, check


def _plan(report):
    state, scores, summary = report["state"], report["scores"], report["summary"]
    suite = _study(state)
    expected = suite.identity(dict(suite=suite.SUITE, onnx=True, count=1000), False)
    tasks = suite.tasks()
    groups = fleet_trials.groups(tasks)
    missing = sorted(tasks.keys() - scores.keys())
    if (len(tasks) != 84 or len(groups) != 11 or len(suite.configurations()) != 7
            or state != dict(expected, bundle=state["bundle"]) or not re.fullmatch("[a-f0-9]{64}", state["bundle"])
            or report.get("winner") is not None or type(report["checked"]) is not int
            or report["checked"] != len(scores) or scores.keys() - tasks.keys() or report["missing"] != missing
            or summary is not None and (summary["state"] != state or type(summary["missing"]) is not list
                                        or type(summary["events"]) is not list)
            or report["complete"] is not bool(summary and not (missing or summary["missing"] or summary["events"]))
            or report["estimates"].keys() - groups.keys() or not isinstance(report["placements"], dict)
            or report["runtimes"].keys() - suite.LIMITS.keys()):
        raise ValueError("실측 계획, 실험 묶음 또는 수집 상태가 다릅니다.")
    return tasks, groups


def _study(state):
    return {s.SUITE: s for s in (suite, branches)}[state["suite"]]


def _engine(config, runtime, placement, observed, sizes):
    # 원본 요청을 합성하지 않는다. 집계에서 검증 가능한 공통 엔진 및 TF32 증거만 대조한다.
    execution = observed["execution"]
    if set(execution) != {"fast", "reference", "fallback"} or observed.get("stream") is not None:
        raise ValueError("여러 경로나 워커의 실행 기록이 섞였습니다.")
    evidence._engine(config, placement, execution, runtime, sizes)
    override = None if suite.runtime.tf32(config) else "0"
    for stage, info in placement["fast"].items():
        if ("warmup" not in info or "cache_key" not in info
                or set(info["options"]) != {"maximum", "optimum", "optimization_level", "workspace_mib", "precision"}):
            raise ValueError("배치별 예열 기록이나 엔진 빌드 조건을 확인할 수 없습니다.")
        judge._stage(stage, info, execution["fast"][stage], config, runtime, override)


def _measurement(report, key, task, config, validation):
    row = report["scores"][key]
    placement = report["placements"][row["placement_id"]]
    observed = row["observed"]
    if (fingerprint(placement) != row["placement_id"] or fingerprint({k: row[k] for k in task}) != fingerprint(task)
            or ("policy" in row) != ("policy" in task) or "busy_comparison" in row
            or any(startup_review._seconds(observed[k]) <= 0 for k in ("startup_s", "peak_allocated_mib"))):
        raise ValueError("실험 조건·엔진 해시·모델 준비 시간이 다릅니다.")
    samples = startup_review._outcomes(row, task)
    if any(s["accuracy"] is not None and type(s["accuracy"]) not in (float, int) for s in samples):
        raise ValueError("정확도는 판정한 사진 중 정답의 비율이어야 합니다.")
    if key == validation:
        errors = report["errors"]["summary"][key]
        milliseconds = sum(startup_review._seconds(row[k]) for k in ("model_ms_per_image", "decode_ms_per_image"))
        percentiles = [startup_review._seconds(row[k]) for k in projection.PCTS]
        if (row["n"] != 1000 or type(row["partial_images"]) is not int
                or row["partial_images"] != row["n"] % row["batch"] or row["bad_format"]
                or row.keys() & {"stage", "failed", "http_503", "http_504", "transport_errors", "comparison"}
                or errors["n"] != row["n"] or errors["wrong"] != row["wrong"]
                or any(type(errors[k]) is not int or errors[k] < 0 for k in ("n", "wrong", "xy_only", "xyz_only", "both"))
                or sum(errors[k] for k in ("xy_only", "xyz_only", "both")) != row["wrong"]
                or percentiles != sorted(percentiles) or row["timeouts"] % row["batch"]
                or not math.isclose(startup_review._seconds(row["seconds"]) * 1000, milliseconds * row["n"])
                or not math.isclose(startup_review._seconds(row["images_per_second"]) * row["seconds"], row["n"])):
            raise ValueError("전수 검사의 장수·오답·측정 시간이 다릅니다.")
    else:
        total = sum(s["sent"] for s in samples)
        batches = evidence._counts(row["batches"], config["maximum"])
        if (startup_review._seconds(row["ready_s"]) <= 0
                or not math.isfinite(observed["startup_s"] + row["ready_s"])
                or startup_review._seconds(row["elapsed_s"]) < sum(s["seconds"] for s in samples)
                or sum(int(k) * n for k, n in batches.items()) > total - sum(s["http_503"] for s in samples)
                or ("comparison" in row) != (validation in report["scores"])):
            raise ValueError("발송 시간·배치·전수 검사 대조 기록이 다릅니다.")
        for sample, expected in zip(samples, projection.sections(task), strict=True):
            if (fingerprint({k: sample[k] for k in expected}) != fingerprint(expected)
                    or startup_review._seconds(sample["max_send_lag_ms"]) > 1000
                    or type(sample["success_rate"]) not in (float, int)
                    or sample["timeouts"] < sample["http_504"]
                    or any(not re.fullmatch("0|[1-5][0-9]{2}", str(k)) for k in sample["status_codes"])):
                raise ValueError("HTTP 발송 구간 또는 응답 상태가 다릅니다.")
    sizes = startup_review._sizes(row, samples, config["maximum"])
    if key != validation and "comparison" in row:
        common._comparison(row["comparison"], samples, sizes, report["scores"][validation])
    _engine(config, report["runtimes"][config["group"]], placement, observed, sizes)
    return samples


def _setup(report, keys, limit):
    """한 번의 모델 준비 시간과 각 작업자 예열 시간을 합산한다. 이미지 기동 시간은 별도다."""
    rows = [report["scores"][k] for k in keys]
    result = dict(engine_build_status="unverified", cached_engines=[], model_setup_s=None,
                  max_model_and_worker_s=None, max_fresh_model_and_worker_s=None, planned_startup_limit_s=limit,
                  fresh_setup_exceeds_limit=None, startup_verified=False)
    if not rows:
        return result
    ids = {r["placement_id"] for r in rows}
    times = {r["observed"]["startup_s"] for r in rows}
    if len(ids) != 1 or len(times) != 1:
        return dict(result, engine_build_status="mixed")
    fast = report["placements"][ids.pop()]["fast"]
    cached = sorted(stage for stage, info in fast.items() if info["cache_hit"])
    status = "cached" if len(cached) == 2 else "partial_cache" if cached else "fresh"
    setup = times.pop()
    total = max((setup + row["ready_s"] for row in rows if "policy" in row), default=None)
    fresh = None if cached else total
    return dict(result, engine_build_status=status, cached_engines=cached, model_setup_s=setup,
                max_model_and_worker_s=total, max_fresh_model_and_worker_s=fresh,
                fresh_setup_exceeds_limit=None if fresh is None else fresh > limit)


def _assess(report, profile, policy, tasks, groups):
    tag = f"{profile}-{policy}"
    result = dict(profile=profile, policy=policy, status="invalid", missing=[], invalid=[], failures={},
                  matched=0, http={}, startup_verified=False, tf32_execution_verified=False)
    try:
        http, validation, screens = groups[tag]
        if screens:
            raise ValueError("두 번째 검사 경로가 없는 단일 엔진 실험입니다.")
        text, _, check = render(profile, policy)
        limit = fleet_review.review(candidate.kit.load_template(text))["planned_startup_limit_s"]
        config = _study(report["state"]).configurations()[profile]
    except _ERRORS:
        result["invalid"].append("template")
        return result
    result["template"] = dict(group=config["group"], security=check.security_points, operations=check.ops_points,
                              security_passed=len(check.security), operations_passed=len(check.ops), gpu_max=check.gpu_max,
                              environment=dict(TENSOR_PROFILE=profile, TENSOR_POLICY=policy))
    result["precision"] = dict(det=config["det_precision"], pose=config["pose_precision"],
                               tf32_override=None if suite.runtime.tf32(config) else "0")
    keys, has_latencies = [], True
    for key in (validation, *http.values()):
        if key in report["missing"]:
            result["missing"].append(key)
            continue
        task = tasks[key]
        try:
            samples = _measurement(report, key, task, config, validation)
        except _ERRORS:
            result["invalid"].append(key)
            continue
        row = report["scores"][key]
        keys.append(key)
        stats = dual._counts(samples)
        if key == validation:
            result["validation"] = dict(n=row["n"], batch=row["batch"], **stats)
        else:
            has_latencies = has_latencies and all(s["correct"] for s in samples)
            role = task.get("stage", "transition")
            sent = sum(s["sent"] for s in samples)
            summary = dict(stats, sent=sent, success_rate=stats["correct"] / sent, worker_setup_s=row["ready_s"],
                           correct_per_second=stats["correct"] / row["elapsed_s"], batches=row["batches"])
            if role == "transition":
                summary["stages"] = {s["stage"]: dict(dual._counts([s]), sent=s["sent"]) for s in samples}
            result["http"][role] = summary
        for sample in samples:
            if sample["wrong"] or sample.get("failed") or sample["timeouts"]:
                label = ("t-" if task["kind"] == "transition" else "") + sample.get("stage", "validation")
                result["failures"][label] = dual._counts([sample])
    result["matched"] = len(keys)
    result.update(_setup(report, [] if result["invalid"] else keys, limit))
    if result["invalid"]:
        return result
    if result["engine_build_status"] == "mixed":
        return dict(result, status="mixed")
    try:
        expected = not result["missing"] and has_latencies
        estimate = report["estimates"].get(tag)
        blocked = sorted(result["failures"])
        if ((tag in report["estimates"]) != expected or expected and (
                estimate["name"] != profile or sorted(estimate["blocked_by"]) != blocked
                or not candidate.same_policy(estimate["policy"], tasks[http["transition"]]["policy"]))):
            raise ValueError("추정치의 정책 또는 실패 사유가 다릅니다.")
    except _ERRORS:
        result["invalid"].append("estimate")
        return result
    result["blocked_by"] = blocked
    result["status"] = "incomplete" if result["missing"] else "failures" if blocked else "matched"
    return result


def assess(report, profile, policy):
    try:
        return _assess(report, profile, policy, *_plan(report))
    except _ERRORS:
        return dict(profile=profile, policy=policy, status="invalid", invalid=["report"])


def review(report, *, raw=None, bundle=None):
    """원본이 있으면 같은 수집기로 다시 채점한다. 집계만으로는 원본 검증을 인정하지 않는다."""
    result = dict(mode="offline", suite=suite.SUITE, candidates=[], status="invalid",
                  raw_verified=False, image_verified=False, startup_verified=False)
    try:
        tasks, groups = _plan(report)
        result["suite"] = report["state"]["suite"]
    except _ERRORS:
        return dict(result, invalid=["report"])
    if raw is not None or bundle is not None:
        try:
            if raw is None or bundle is None:
                raise ValueError("원본과 측정 패키지가 모두 필요합니다.")
            selected, excluded, count = fleet_trials.inputs(report, raw, bundle, None)
            if (count != report["checked"] or selected.keys() & excluded.keys()
                    or selected.keys() | excluded.keys() != groups.keys()):
                raise ValueError("원본 재채점 범위가 다릅니다.")
            result["raw_verified"] = True
        except _ERRORS:
            return dict(result, invalid=["raw"])
    rows = [_assess(report, *tag.rsplit("-", 1), tasks, groups) for tag in sorted(groups)]
    statuses = {row["status"] for row in rows}
    if not report["complete"]:
        statuses.add("incomplete")
    return dict(result, candidates=rows, report_complete=report["complete"], checked=report["checked"],
                planned=len(tasks), status=next(k for k in dual._ORDER if k in statuses))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="TF32 비교 실험의 수집 보고서")
    parser.add_argument("--raw", type=Path, help="재채점할 원본 기록")
    parser.add_argument("--bundle", type=Path, help="원본에 대응하는 측정 패키지")
    args = parser.parse_args(argv)
    try:
        result = review(json.loads(args.report.read_text(encoding="utf-8")), raw=args.raw, bundle=args.bundle)
    except (OSError, ValueError):
        result = dict(mode="offline", status="invalid", invalid=["report"], candidates=[])
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 2 if result["status"] in ("invalid", "mixed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
