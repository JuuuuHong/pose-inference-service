"""평시와 혼잡 시의 독립 TensorRT 엔진을 로컬에서만 검사한다. 배포나 후보 선택은 하지 않는다."""
import argparse
from collections import Counter
import inspect
import json
import math
from pathlib import Path
import re
import shlex

import candidate
import dual_evidence as evidence
import fleet_review
import fleet_trials
import l4_dual as suite
import l4_reserve as reserve
import l4_surge as surge
from l4_sweep import BROKEN_RECORD, fingerprint
import request_rate
import routed_candidate as common
import startup_review
import dual_service as service


DOCKERFILE = Path(__file__).resolve().parents[1] / "inference" / "Dockerfile.dual"
_ERRORS = common._ERRORS + BROKEN_RECORD + (candidate.kit.TemplateError,)
_ORDER = ("invalid", "mixed", "incomplete", "failures", "matched")
_DIRECT = ("validation", "screen")


def _study(state):
    # 한 이미지로 실행해도 각 실험의 계획과 수집 상태는 별도로 검증한다.
    return {s.SUITE: s for s in (suite, surge, reserve)}[state["suite"]]


def image():
    """기본 ORT 이미지에서 상속한 환경까지 합친다. 이미지를 빌드하거나 실행하지 않는다."""
    source = DOCKERFILE.read_text(encoding="utf-8")
    env, trt = startup_review.image("ort-runtime")
    lines = [s.strip() for s in source.replace("\\\n", " ").splitlines() if s.strip() and not s.lstrip().startswith("#")]
    env.update(common._env("\n".join(lines)))
    copies = [shlex.split(line)[1:] for line in lines if line.startswith("COPY ")]
    copied = {f for fields in copies for f in fields[:-1]}
    required = {"local/" + key + ".py" for key in ("request_rate", "dual_engine", "dual_runtime", "dual_service",
                                                   "reserve_runtime", "surge_runtime", "branch_runtime",
                                                   "tensor_runtime", "trt_branches")}
    checks = [shlex.split(line) for line in lines if line.startswith("RUN ")]
    commands = [line for line in lines if line.startswith(("FROM ", "WORKDIR ", "USER ", "CMD ", "ENTRYPOINT ", "EXPOSE "))]
    expected = dict(DUAL_BACKEND=suite.runtime.TRT, ORT_BACKEND="", NVIDIA_TF32_OVERRIDE="0",
                    TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0", HOST="0.0.0.0", PORT="8080",
                    OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    if (not trt or copied != required or sum(len(fields)-1 for fields in copies) != len(required)
            or any(len(fields) < 2 or fields[-1] != "./" for fields in copies)
            or len(checks) != 1 or len(checks[0]) != 5 or checks[0][:4] != ["RUN", "python", "-B", "-c"]
            or any(field not in checks[0][-1] for field in ("track_backlog", "reserve_runtime.Engine.configure",
                   "reserve_runtime.Engine.detect_people", "s.runtime, surge_runtime, reserve_runtime"))
            or any(env.get(k) != v for k, v in expected.items()) or {"DUAL_PROFILE", "DUAL_POLICY"} & env.keys()
            or commands != ["FROM motiphysio-ort:local AS trt-dual", "WORKDIR /app", "USER 10001:10001",
                            "EXPOSE 8080", 'CMD ["python", "-B", "dual_service.py"]']
            or service.create_app is not common.server.create_app
            or "on_arrival" not in inspect.signature(service.create_app).parameters):
        raise ValueError("두 엔진 이미지의 기본 설정·운영 모듈·도착 콜백이 다릅니다.")
    return env


def environment(profile, policy):
    study = reserve if profile in reserve.configurations() else surge if profile in surge.configurations() else suite
    config = study.configurations().get(profile)
    task = study.tasks().get(f"transition-{profile}-{policy}")
    if not config or not task or config["service"] != profile or task["name"] != profile:
        raise ValueError("측정 계획에 없는 독립 엔진 구성입니다.")
    # 이미지별 백엔드와 정밀도는 템플릿 환경으로 바꾸지 않는다.
    env = dict(DUAL_PROFILE=profile, DUAL_POLICY=policy)
    name, actual, option = service.configure({**image(), **env})
    if (name != profile or fingerprint(actual) != fingerprint(config)
            or not candidate.same_policy(option, task["policy"]) or option["prefetch"] is not False
            or option["batch"] != config["maximum"] or option["batch"] != task["batch"]):
        raise ValueError("서비스의 엔진이나 처리 단계가 시험 계획과 다릅니다.")
    if study is surge:
        # 두 동적 정책은 평상시 대기 설정이 같다. 혼잡 시의 0ms와 8ms를 명시적으로 구분한다.
        expected = dict(batch=4, prefetch=False, queue=1, overload_wait_ms=0, two_stage=True, admission_ms=0)
        if policy in ("trim", "fill"):
            expected.update(queue=2, busy_wait_ms=8 if policy == "fill" else 0)
            # 이전 서버도 도착 콜백은 받지만 반환한 접수 설정을 적용하는 기능이 없다.
            if (not callable(getattr(common.server.PendingAdmission, "adjust", None))
                    or service.experiment(profile) is not study.runtime
                    or not callable(getattr(study.runtime.Engine, "set_admission", None))):
                raise ValueError("도착 신호로 대기열을 전환할 수 있는 엔진과 서버가 필요합니다.")
        if policy not in ("split", "trim", "fill") or not candidate.same_policy(option, expected):
            raise ValueError("혼잡 시의 대기열이나 응답 대기 정책이 다릅니다.")
    if study is reserve:
        limits = {"base": None, "guard": None, "reserve": 2, "tight": 3}
        expected = dict(batch=4, prefetch=False, queue=2, overload_wait_ms=0, two_stage=True, admission_ms=0,
                        busy_wait_ms=8, strategy=policy, spare=limits[policy])
        engine = reserve.runtime.Engine
        if (not candidate.same_policy(option, expected)
                or fingerprint(config["windows"]) != fingerprint([[11, .075], [24, .250]])
                or service.experiment(profile) is not reserve.runtime
                or engine.track_backlog is not True or engine.screen_signals != 11
                or not callable(getattr(common.server.PendingAdmission, "adjust", None))
                or "track_backlog" not in inspect.signature(common.server.Batcher).parameters
                or "backlog" not in inspect.signature(engine.detect_people).parameters
                or "trace" not in inspect.signature(engine.configure).parameters):
            raise ValueError("서버와 검출 엔진의 대기 수 전달 또는 가속 조건이 다릅니다.")
    return env


def render(profile, policy):
    env = environment(profile, policy)
    uri = "registry.invalid/motiphysio/trt-dual:offline"
    text, images, check = candidate._render(uri, 2, True, env)
    resources = candidate.kit.load_template(text)["Resources"]
    task = resources["Task"]["Properties"]
    container, = (c for c in task["ContainerDefinitions"] if c["Name"] == "inference")
    entries = container["Environment"]
    if (not check.ok or images != {"Pose": uri} or container["Image"] != {"Ref": "ImagePose"}
            or container.get("Command") or container.get("EntryPoint") or len(entries) != len(env)
            or {e["Name"]: e["Value"] for e in entries} != env or resources["Targets"]["Properties"]["Port"] != 8080
            or check.gpu_max != 8):
        raise ValueError("검사할 태스크의 이미지·포트·환경이 다릅니다.")
    for prefix, checks, n in (("S", check.security, 15), ("O", check.ops, 5)):
        if (len(checks) != n or {r["id"] for r in checks} != {f"{prefix}{i:02}" for i in range(1, n + 1)}
                or any(r["passed"] is not True for r in checks)):
            raise ValueError("보안 15개 및 운영 5개 검사를 모두 통과해야 합니다.")
    return text, images, check


def _plan(report):
    state, scores, summary = report["state"], report["scores"], report["summary"]
    suite = _study(state)
    expected = suite.identity(dict(suite=suite.SUITE, count=1000, onnx=True), False)
    tasks = suite.tasks()
    groups = fleet_trials.groups(tasks)
    missing = sorted(tasks.keys() - scores.keys())
    if (any(state[k] != expected[k] for k in ("mode", "suite", "plan"))
            or not re.fullmatch("[a-f0-9]{64}", state["bundle"]) or report.get("winner") is not None
            or type(report["checked"]) is not int or report["checked"] != len(scores)
            or scores.keys() - tasks.keys() or report["missing"] != missing
            or summary is not None and (summary["state"] != state or type(summary["missing"]) is not list
                                        or type(summary["events"]) is not list)
            or report["complete"] is not bool(summary and not (missing or summary["missing"] or summary["events"]))
            or report["estimates"].keys() - groups.keys() or not isinstance(report["placements"], dict)
            or report["runtimes"].keys() - {suite.runtime.TRT}):
        raise ValueError("다른 실험이거나 계획과 수집 상태가 일치하지 않습니다.")
    return tasks, groups


def _demand(task, execution, sizes, arrivals):
    """요약본에서는 가능한 배치·대기 수만 대조한다. 개별 결정의 재생은 원본 검사기가 담당한다."""
    data = execution["demand"]
    counts, first, rescued = data["by_backlog"], data["first_fast"], data["rescued"]
    if (set(data) != {"by_backlog", "first_fast", "rescued"}
            or type(counts) is not list or len(counts) != 13 or any(type(v) is not int or v < 0 for v in counts)
            or type(rescued) is not int or rescued < 0
            or first is not None and (type(first) is not int or not 1 <= first <= arrivals)):
        raise ValueError("대기 수와 첫 가속 시점의 형식이 다릅니다.")
    if task["kind"] in _DIRECT:
        # 직접 전수 검사는 대기 수를 전달하지 않으며 혼잡 신호는 첫 배치 전에만 준다.
        if any(counts) or rescued or first != (arrivals or None):
            raise ValueError("직접 실행에 대기 중인 HTTP 요청이나 순간 가속이 섞였습니다.")
        return
    policy = task["policy"]
    settings = reserve.runtime.Routes(policy["strategy"])
    spare = settings.spare
    routes = execution["routes"]
    busy = routes["modes"]["busy"]["batches"]
    earliest = min(settings.trigger, 4 + spare) if rescued and spare is not None else settings.trigger
    full = {mode: evidence._counts(raw, 4).get("4", 0) for mode, raw in execution["batches"].items()}
    # 준비·대기 수와 현재 배치의 합은 최대 접수량 12건 이하이다. 대기 수가 큰 배치부터
    # 가능한 작은 크기와 연결해도 남으면 두 히스토그램이 서로 모순된다.
    cap = min(arrivals, 12)
    eligible = sum(counts[spare:max(0, cap-3)]) if spare is not None else 0
    histogram = Counter(sizes)
    if (sum(counts) != len(sizes)
            or any(sum(counts[k:]) > sum(n for size, n in histogram.items() if size <= cap-k) for k in range(1, 13))
            or bool(busy) != (first is not None) or first is not None and first < earliest
            or rescued > min(full["busy"], eligible)
            or spare is not None and full["normal"] > sum(counts[:spare])):
        raise ValueError("대기 수·4장 배치·순간 가속 또는 첫 고속 실행 수가 일치하지 않습니다.")


def _measurement(report, key, task, config, direct):
    row = report["scores"][key]
    placement = report["placements"][row["placement_id"]]
    observed = row["observed"]
    if (fingerprint(placement) != row["placement_id"] or fingerprint({k: row[k] for k in task}) != fingerprint(task)
            or ("policy" in task) != ("policy" in row)
            or any(startup_review._seconds(observed[k]) <= 0 for k in ("startup_s", "peak_allocated_mib"))):
        raise ValueError("실험 조건·엔진 해시·모델 준비 시간이 다릅니다.")
    samples = startup_review._outcomes(row, task)
    kind = task["kind"]
    if kind in _DIRECT:
        trigger = reserve.runtime.Engine.screen_signals if "windows" in config else request_rate.ENTER_COUNT
        arrivals = 0 if kind == "validation" else trigger
        errors = report["errors"]["summary"][key]
        milliseconds = sum(startup_review._seconds(row[k]) for k in ("model_ms_per_image", "decode_ms_per_image"))
        if (row["n"] != 1000 or type(row["partial_images"]) is not int or row["partial_images"] != row["n"] % row["batch"]
                or any(type(errors[k]) is not int or errors[k] < 0 for k in ("n", "wrong", "xy_only", "xyz_only", "both"))
                or errors["n"] != row["n"] or errors["wrong"] != row["wrong"]
                or sum(errors[k] for k in ("xy_only", "xyz_only", "both")) != row["wrong"]
                or not math.isclose(startup_review._seconds(row["seconds"]) * 1000, milliseconds * row["n"])
                or not math.isclose(startup_review._seconds(row["images_per_second"]) * row["seconds"], row["n"])):
            raise ValueError("전수 검사의 장수·오답·측정 시간이 일치하지 않습니다.")
    else:
        arrivals = sum(part["sent"] for part in samples)
        batches = evidence._counts(row["batches"], config["maximum"])
        if (startup_review._seconds(row["ready_s"]) <= 0 or sum(int(k) * v for k, v in batches.items()) > arrivals
                or startup_review._seconds(row["elapsed_s"]) < sum(s["seconds"] for s in samples)
                or any(s["kind"] != "http" or s["name"] != task["name"] or s["batch"] != task["batch"]
                       or s["timeouts"] < s["http_504"] for s in samples)):
            raise ValueError("HTTP 발송 일정·배치·관측 시간이 다릅니다.")
    sizes = startup_review._sizes(row, samples, config["maximum"])
    # 원본 재채점과 동일하게 양쪽 엔진·예열·경로 전환·접수 정책의 실행 근거를 확인한다.
    routes = evidence.check_execution(config, task, placement, observed["execution"],
                                      report["runtimes"][config["group"]], sizes, arrivals,
                                      elapsed_s=None if kind in _DIRECT else row["elapsed_s"])
    if "windows" in config:
        _demand(task, observed["execution"], sizes, arrivals)
    if kind not in _DIRECT:
        codes = Counter()
        for sample in samples:
            codes.update({str(k): v for k, v in sample["status_codes"].items()})
        if set(codes) <= {"200", "503"} and sum(sizes) != codes["200"]:
            raise ValueError("HTTP 응답과 배치 수 또는 전환 기록이 다릅니다.")
        comparison = None
        for field, ref in zip(("comparison", "busy_comparison"), direct, strict=True):
            if (field in row) != (ref in report["scores"]):
                raise ValueError("대응하는 직접 검사 또는 배치별 판정이 누락됐습니다.")
            if field in row:
                current = common._comparison(row[field], samples, sizes, report["scores"][ref])
                if comparison is not None and current != comparison:
                    raise ValueError("같은 HTTP 응답의 경로별 비교 집계가 다릅니다.")
                comparison = current
    return samples, routes


def _setup(report, keys, limit):
    """같은 준비 시간이 여러 행에 반복된다. 네 엔진 모두 새로 만든 경우만 최초 준비 시간으로 센다."""
    rows = [report["scores"][k] for k in keys]
    ids = {row["placement_id"] for row in rows}
    times = {row["observed"]["startup_s"] for row in rows}
    result = dict(engine_build_status="unverified", cached_engines=[], model_setup_s=None,
                  max_model_and_worker_s=None, max_fresh_model_and_worker_s=None, planned_startup_limit_s=limit,
                  fresh_setup_exceeds_limit=None, startup_verified=False)
    if not rows:
        return result
    if len(ids) != 1 or len(times) != 1:
        return dict(result, engine_build_status="mixed")
    placement = report["placements"][ids.pop()]
    cached = [mode + "-" + stage for mode, part in placement.items()
              for stage, info in part["fast"].items() if info["cache_hit"]]
    status = "cached" if len(cached) == 4 else "partial_cache" if cached else "fresh"
    setup = times.pop()
    # 이 합계에는 이미지 다운로드·컨테이너 시작·대상 그룹 등록 시간이 없다.
    total = max((setup + r["ready_s"] for r in rows if "policy" in r), default=None)
    fresh = None if cached else total
    return dict(result, engine_build_status=status, cached_engines=sorted(cached), model_setup_s=setup,
                max_model_and_worker_s=total, max_fresh_model_and_worker_s=fresh,
                fresh_setup_exceeds_limit=None if fresh is None else fresh > limit)


def _counts(samples):
    data = {k: sum(s.get(k, 0) for s in samples) for k in
            ("correct", "wrong", "failed", "timeouts", "bad_format", "http_503", "http_504", "transport_errors")}
    judged = data["correct"] + data["wrong"]
    return dict(data, accuracy=data["correct"] / judged if judged else None)


def _assess(report, profile, policy, tasks, groups):
    tag = f"{profile}-{policy}"
    result = dict(profile=profile, policy=policy, status="invalid", missing=[], invalid=[], failures={},
                  matched=0, http={}, startup_verified=False)
    try:
        http, validation, (screen,) = groups[tag]
        text, _, check = render(profile, policy)
        limit = fleet_review.review(candidate.kit.load_template(text))["planned_startup_limit_s"]
        config = _study(report["state"]).configurations()[profile]
    except _ERRORS:
        result["invalid"].append("template")
        return result
    result["template"] = dict(group=config["group"], security=check.security_points,
                              operations=check.ops_points, gpu_max=check.gpu_max)
    direct = (validation, screen)
    keys, has_latencies = [], True
    for key in (*direct, *http.values()):
        if key in report["missing"]:
            result["missing"].append(key)
            continue
        task = tasks[key]
        try:
            samples, routes = _measurement(report, key, task, config, direct)
        except _ERRORS:
            result["invalid"].append(key)
            continue
        row = report["scores"][key]
        keys.append(key)
        if key in direct:
            result[task["kind"]] = dict(n=row["n"], route=routes["final"], **_counts(samples))
        else:
            role = task.get("stage", "transition")
            has_latencies = has_latencies and all(s["correct"] for s in samples)
            stats = _counts(samples)
            sent = sum(s["sent"] for s in samples)
            summary = dict(stats, sent=sent, success_rate=stats["correct"] / sent, worker_setup_s=row["ready_s"],
                           correct_per_second=stats["correct"] / row["elapsed_s"], routes=routes)
            if "busy_wait_ms" in task["policy"]:
                summary["admission"] = row["observed"]["execution"]["admission"]
            if "strategy" in task["policy"]:
                summary["demand"] = row["observed"]["execution"]["demand"]
            if role == "transition":
                summary["stages"] = {s["stage"]: dict(_counts([s]), sent=s["sent"]) for s in samples}
            result["http"][role] = summary
        for sample in samples:
            if sample["wrong"] or sample.get("failed") or sample["timeouts"]:
                if key in direct:
                    label = "validation" if key == validation else screen
                else:
                    label = ("t-" if task["kind"] == "transition" else "") + sample["stage"]
                result["failures"][label] = _counts([sample])
    result["matched"] = len(keys)
    result.update(_setup(report, [] if result["invalid"] else keys, limit))
    if result["invalid"]:
        return result
    if result["engine_build_status"] == "mixed":
        return dict(result, status="mixed")
    try:
        # 추정기 역시 두 전수 검사와 HTTP 단일·연속 구간에서 무실패 여부를 따로 판정한다.
        expected = not result["missing"] and has_latencies
        estimate = report["estimates"].get(tag)
        blocked = sorted(result["failures"])
        if ((tag in report["estimates"]) != expected or expected and (
                estimate["name"] != profile or sorted(estimate["blocked_by"]) != blocked
                or not candidate.same_policy(estimate["policy"], tasks[http["transition"]]["policy"]))):
            raise ValueError("추정 기록과 실제 오답·실패가 다릅니다.")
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
    rows = [_assess(report, *name.rsplit("-", 1), tasks, groups) for name in sorted(groups)]
    statuses = {row["status"] for row in rows}
    if not report["complete"]:
        statuses.add("incomplete")
    return dict(result, candidates=rows, report_complete=report["complete"], checked=report["checked"], planned=len(tasks),
                status=next(k for k in _ORDER if k in statuses))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="두 엔진의 로컬 L4 측정 보고서")
    parser.add_argument("--raw", type=Path, help="재채점할 원본 기록")
    parser.add_argument("--bundle", type=Path, help="원본의 실험 패키지")
    args = parser.parse_args(argv)
    try:
        result = review(json.loads(args.report.read_text(encoding="utf-8")), raw=args.raw, bundle=args.bundle)
    except (OSError, ValueError):
        result = dict(mode="offline", status="invalid", invalid=["report"], candidates=[])
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 2 if result["status"] in ("invalid", "mixed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
