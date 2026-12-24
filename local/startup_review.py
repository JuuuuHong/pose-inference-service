"""GPU 이미지 구성과 로컬 실험 근거를 대조한다. 실제 컨테이너 기동 여부는 별도 확인이 필요하다."""
import argparse
import json
import math
from pathlib import Path
import re
import shlex

import candidate
import fleet_review
import l4_plan as plan
from policy_kit import template_check as kit


ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "inference/Dockerfile.ort"
RUNTIMES = ("ort-runtime", "ort-cuda")
BUILDER_SUITES = ("kernels", "flow")
PLAN_SUITES = ("mixed", *BUILDER_SUITES)
PLAN_BACKENDS = frozenset(name for suite in PLAN_SUITES for name in candidate.EXPERIMENTS[suite])
CREATE_LIMIT = 1200
ENDPOINT_LIMIT = 600


def image(runtime):
    """현재 Dockerfile의 두 실행 단계만 구분한다. 레지스트리 태그로 실제 내용을 추정하지 않는다."""
    source = DOCKERFILE.read_text()
    if runtime not in RUNTIMES or "FROM ${ORT_RUNTIME} AS ort-service" not in source:
        raise ValueError("ONNX 이미지 빌드 단계를 확인하세요.")
    stages = re.split(r"^FROM [^\n]+ AS (ort-\w+)\n", source, flags=re.MULTILINE)
    layers = dict(zip(stages[1::2], stages[2::2], strict=True))
    selected = "\n".join(layers[name] for name in ("ort-base", runtime, "ort-service"))
    if "onnxruntime-gpu==" not in selected or 'CMD ["python", "-B", "ort_service.py"]' not in selected:
        raise ValueError("ONNX 실행 패키지와 기본 명령을 확인하세요.")
    env = {}
    for line in selected.replace("\\\n", " ").splitlines():
        if line.startswith("ENV "):
            env.update(item.split("=", 1) for item in shlex.split(line[4:]))
    return env, "tensorrt-cu12==" in selected


def _seconds(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("시간은 유한한 0 이상의 초 단위 값이어야 합니다.")
    return value


def _matching_policy(env):
    """접수 보류와 단계별 스레드가 다른 실행의 결과를 공유하지 않는다."""
    if "MATH_PROFILE" in env:
        # PyTorch 전용 이미지의 프로필이 지정됐으면 ORT 기동과 연결하지 않는다.
        return None
    defaults = dict(ORT_PIPELINE="0", ADMISSION_MS="0", ORT_THREADS="2", DETECTION_PREFETCH="0")
    actual = {**defaults, **env}
    for policy in candidate.ort_policies(env.get("ORT_BACKEND")):
        expected = {**defaults, **candidate._ort_environment(policy)}
        if all(actual.get(k) == str(v) for k, v in expected.items()):
            return policy


def _task_name(report, backend):
    return candidate.EXPERIMENTS.get(report["state"].get("suite"), {}).get(backend, backend)


def _finish_config(backend):
    if backend in candidate.FINISH_NAMES:
        return candidate.experiment(backend).configurations()[candidate.FINISH_NAMES[backend]]
    return {}


def _needs_trt(backend):
    # 서비스의 별칭으로는 ORT가 CUDA만 쓰는지 TensorRT를 추가로 쓰는지 구별할 수 없다.
    config = _finish_config(backend)
    if config:
        return "backend" not in config or config["backend"].startswith("trt-")
    return backend.startswith(("trt-", "direct-trt-"))


def _runtime(report, backend):
    # 재추론 비교는 개별 구성의 점수와 같은 프로세스의 공통 실행 환경을 따로 저장한다.
    series = report["state"].get("suite")
    if series in PLAN_SUITES and backend not in candidate.EXPERIMENTS[series]:
        return None
    name = _task_name(report, backend)
    if backend in candidate.EXPERIMENT_NAMES:
        suite = candidate.experiment(backend)
        if report["state"].get("suite") != suite.SUITE:
            return None
        name = suite.configurations()[name]["group"]
    runtime = report.get("runtimes", {}).get(name)
    if (report["state"]["mode"] not in ("L4", "modal-ort")
            or runtime is not None and runtime.get("device", "").split()[-1:] != ["L4"]):
        raise ValueError("같은 실행 공급자의 L4 측정 보고서만 비교할 수 있습니다.")
    return runtime


def _report_policy(backend, policy):
    # 선별 실험은 실행 방식을 그룹 이름으로 이미 구별하므로 내부 정책에는 backend가 없다.
    if backend in candidate.EXPERIMENT_NAMES:
        return {k: v for k, v in policy.items() if k != "backend"}
    return policy


def recorded_builds(report, backend, policy=None, *, proof=None):
    """L4 모델 준비에 걸린 부분 시간만 읽는다. 컨테이너 최초 기동 시간을 대신할 수 없다."""
    if report is None:
        return []
    if backend in PLAN_BACKENDS and policy is None:
        # 사용자가 정책을 지정하지 않은 경우에도 검증하지 않은 행을 그대로 합치지 않는다.
        return sorted({t for p in candidate.ort_policies(backend)
                       for t in recorded_builds(report, backend, p)})
    if (backend in candidate.FINISH_NAMES or backend in PLAN_BACKENDS) and policy is not None:
        # 공급자나 정밀도가 다른 실행의 시간은 프로필 이름이 같더라도 합치지 않는다.
        checked = proof if proof is not None else evidence(report, backend, policy)
        return sorted(set(checked["model_startup_s"].values()))
    name = _task_name(report, backend)
    runtime = _runtime(report, backend)
    if runtime is None:
        return []
    expected = _report_policy(backend, policy) if policy else None
    # 같은 프로세스에서 측정한 각 작업에는 동일한 초기화 시간이 반복 기록된다.
    return sorted({_seconds(row["observed"]["startup_s"]) for row in report.get("scores", {}).values()
                   if row.get("name") == name and "startup_s" in row.get("observed", {})
                   and ("policy" not in row or expected is None or candidate.same_policy(row["policy"], expected))})


def _tasks(report, backend, policy):
    """같은 실행 방식의 공통 검증과 해당 대기 정책의 HTTP·전환만 선택한다."""
    name = _task_name(report, backend)
    if backend in candidate.EXPERIMENT_NAMES:
        suite = candidate.experiment(backend)
        if report["state"].get("suite") != suite.SUITE:
            return
        tasks = suite.tests(name)
    elif report["state"].get("suite") in ("refine", "finish", *PLAN_SUITES):
        return
    elif report["state"].get("suite") == "focus":
        import l4_focus
        if name not in l4_focus.configurations():
            return
        tasks = l4_focus.tests(name)
    elif backend in plan.ALL_ORT:
        tasks = plan.isolated_tasks(name)
    else:
        return
    expected = _report_policy(backend, policy)
    for key, task in tasks:
        if "policy" not in task or candidate.same_policy(task["policy"], expected):
            yield key, task


def _outcomes(row, task):
    """집계본의 분모와 발송 일정까지 확인한다. 재채점이나 새 채택 조건은 적용하지 않는다."""
    from l4_projection import check_counts, normalized, sections

    if any(row[k] != task[k] for k in ("name", "kind", "batch")):
        raise ValueError("실험 이름 또는 배치가 일치하지 않습니다.")
    _seconds(row["observed"]["startup_s"])
    if "policy" not in task:
        check_counts(row, task["n"], False)
        return [row]
    if not candidate.same_policy(row["policy"], task["policy"]) or row["offset"] != task["offset"]:
        raise ValueError("선택한 정책과 측정 기록이 다릅니다.")
    rows = row["stages"] if task["kind"] == "transition" else [row]
    for sample, expected in zip(rows, sections(task), strict=True):
        if (not candidate.same_policy(sample["policy"], expected["policy"])
                or any(sample[k] != expected[k] for k in ("stage", "rps", "seconds", "offset"))
                or sample["schedule_ok"] is not True or not 0 <= sample["max_send_lag_ms"] <= 1000):
            raise ValueError("발송 일정 또는 상태가 다릅니다.")
        check_counts(normalized(sample), expected["rps"] * expected["seconds"], True)
    return rows


def _sizes(row, samples, maximum):
    """원본 요청이 없는 집계본에서 배치 수와 실행 내역을 대조한다. 회수 시의 원본 검사는 별도다."""
    import l4_focus
    import l4_refine_report as judge

    if "policy" not in row:
        return l4_focus.sizes_for(row, {})
    counts = judge.counts(row["batches"], maximum)
    n = sum(k * v for k, v in counts.items())
    ok = sum(s["status_codes"].get("200", s["status_codes"].get(200, 0)) for s in samples)
    if not n or not ok <= n <= sum(s["sent"] for s in samples):
        raise ValueError("배치별 추론 수와 요청 수가 다릅니다.")
    return list(counts.elements())


def _finish_provider(placement, observed, config, sizes, runtime):
    """세션의 TF32 허용과 엔진 설정을 확인한다. 내부 연산 정밀도까지 추정하지 않는다."""
    import l4_finish_report
    import l4_focus_report

    l4_finish_report.check_provider(placement, config)
    for stage in placement.values():
        if "engine_cache" in stage or stage.get("cache_hit") or stage.get("engine_reused"):
            raise ValueError("ORT 대조군은 별도 엔진 캐시를 지정하지 않습니다.")
        if config["backend"].startswith("cuda") and ("trt_fp16_enable" in stage or "trt_profile" in stage):
            raise ValueError("CUDA 단독 세션에 TensorRT 실행 설정이 들어 있습니다.")
    backend = config["backend"]
    if backend.endswith("-levels"):
        l4_focus_report.check_engine(dict(observed, placement=placement), config, sizes, runtime)
        return
    _standard_build(placement, backend, maximum=config["maximum"], tf32=config["tf32"])
    n = sum(sizes)
    if observed["output_bytes"]["pose"] != n * 133 * 3 * 4:
        raise ValueError("관절 출력 전송량이 다릅니다.")
    if backend.endswith("-ranked"):
        for stage in placement.values():
            expected = "CUDAExecutionProvider" if backend.startswith("cuda") else "TensorrtExecutionProvider"
            if (stage["dedicated_stream"] is not True or stage.get("fixed_batch") is not None
                    or set(stage["convolutions"]) - {expected}):
                raise ValueError("가변 배치 전용 스트림 또는 합성곱 실행 위치가 다릅니다.")
        det, dense = placement["det"], observed["dense_images"]
        if (det["summary_bytes"] != 36 or det["per_image"] is not True
                or not re.fullmatch("[0-9a-f]{64}", det["ranked_sha256"])
                or type(dense) is not int or not 0 <= dense <= n
                or observed["detector_bytes"] != n * 36 + dense * 84 * 8400 * 4):
            raise ValueError("검출 요약 또는 전체 후보 복원 전송량이 다릅니다.")


def _mixed_build(placement, config, runtime):
    """집계본에 남은 실행 환경과 각 엔진의 정밀도 정책을 대조한다. 추론 결과를 재생성하지 않는다."""
    import l4_mixed
    import trt_accuracy

    required = dict(torch="2.5.1+cu124", cuda="12.4", tensorrt="10.4.0", onnxruntime="1.20.2",
                    tf32_override="0", architecture="x86_64")
    if (config["group"] != l4_mixed.TRT_GROUP or any(runtime[k] != v for k, v in required.items())
            or set(placement["fast"]) != {"det", "pose"}):
        raise ValueError("입력 정밀도 비교의 프로세스·엔진 또는 전처리 기록이 다릅니다.")
    for step, info in placement["fast"].items():
        scope = config[step + "_scope"]
        stage_runtime = info["runtime"]
        selection = info["selective"]
        if (scope not in trt_accuracy.SCOPES[step]
                or selection["policy_sha256"] != trt_accuracy.policy_sha256(scope)
                or any(stage_runtime[k] != runtime[k] for k in ("torch", "cuda", "architecture", "tf32_override"))
                or stage_runtime["gpu"] != runtime["device"] or stage_runtime["onnx"] != "1.17.0"):
            raise ValueError("입력·출력 정밀도 설정 또는 엔진별 실행 환경이 다릅니다.")


def _grouped_build(report, row, backend, placement, samples):
    import l4_refine_report as judge

    suite = candidate.experiment(backend)
    config = suite.configurations()[candidate.EXPERIMENT_NAMES[backend]]
    maximum = config["maximum"]
    runtime, observed = _runtime(report, backend), row["observed"]
    if ((_needs_trt(backend) and not runtime["tensorrt"].startswith("10.4."))
            or observed["startup_s"] <= 0 or _seconds(observed["peak_allocated_mib"]) <= 0):
        raise ValueError("엔진 버전이나 기동·메모리 측정값이 다릅니다.")
    sizes = _sizes(row, samples, maximum)
    if suite.SUITE in PLAN_SUITES:
        from l4_sweep import fingerprint
        if row["placement_id"] != fingerprint(placement) or observed.get("stream") is not None:
            raise ValueError("선택한 엔진의 식별자 또는 워커 설정이 다릅니다.")
        if suite.SUITE in BUILDER_SUITES:
            import l4_kernels_report
            # 원본 수집기와 같은 기준으로 두 엔진의 빌더 수준·최적 배치와 실제 검사 시점을 대조한다.
            l4_kernels_report.check_builder(config, runtime, placement["fast"])
        else:
            _mixed_build(placement, config, runtime)
    if suite.SUITE == "finish":
        import l4_finish_report

        allow = config.get("tf32", False)
        if (runtime["onnxruntime"] != "1.20.2" or allow != (config["group"] in suite.TF32_GROUPS)
                or runtime["tf32_override"] != (None if allow else "0")):
            raise ValueError("ORT 버전이나 TF32 실행 환경이 다릅니다.")
        l4_finish_report.check_workers(observed.get("stream"), sizes, config.get("workers", 1))
        if "backend" in config:
            _finish_provider(placement, observed, config, sizes, runtime)
            return [], []
    if type(placement["reference_reused"]) is not bool:
        raise ValueError("재추론 엔진 재사용 여부를 확인할 수 없습니다.")
    feed = placement["input"]
    if config["pinned"]:
        if (feed["pinned"] is not True or feed["maximum"] != maximum
                or feed["detector_bytes"] != judge.PIXELS["det"] * maximum
                or feed["pose_bytes"] != judge.PIXELS["pose"] * maximum
                or feed["scratch_bytes"] != judge.PIXELS["pose"]):
            raise ValueError("고정 호스트 버퍼 기록이 다릅니다.")
    elif feed is not None:
        raise ValueError("고정 호스트 버퍼가 없는 구성입니다.")
    execution = observed["execution"]
    cached, reused = [], []
    for step in ("det", "pose"):
        stage = placement["fast"][step]
        if (stage["options"]["workspace_mib"] != 1024
                or type(stage["options"]["optimization_level"]) is not int):
            raise ValueError("서비스와 엔진의 작업 공간 또는 빌더 수준을 확인하세요.")
        judge.check_stage(step, stage, execution["fast"][step], config, sizes, runtime)
        if stage["cache_hit"]:
            cached.append(step)
        if stage["engine_reused"]:
            reused.append(step)
    judge.check_fallback(config, sizes, execution, placement)
    if placement["reference_reused"]:
        reused.append("reference")
    return cached, reused


def _standard_build(placement, backend, *, maximum=plan.ORT_BATCH, tf32=False):
    cached = []
    sizes = list(range(1, maximum + 1))
    for step in ("det", "pose"):
        stage = placement[step]
        if backend.startswith("direct-trt-"):
            options = stage["options"]
            if (options["maximum"] != plan.ORT_BATCH or options["optimum"] != plan.ORT_BATCH
                    or options["workspace_mib"] != 1024 or options["optimization_level"] != 3
                    or options["precision"] != "fp16" or type(stage["cache_hit"]) is not bool
                    or stage["captured_batches"] != (sizes if backend.endswith("-graph") else [])):
                raise ValueError("직접 TensorRT 엔진의 정밀도, 배치 또는 그래프가 다릅니다.")
            if stage["cache_hit"]:
                cached.append(step)
            continue
        # 집계 과정에서 검증한 실행 공급자가 이 설정의 두 모델에 모두 대응해야 한다.
        trt = backend.startswith("trt-")
        kernels = stage["trt_kernels"] if trt else stage["convolutions"].get("CUDAExecutionProvider", 0)
        if (stage["warmup_batches"] != sizes or stage["io_binding"] is not True
                or stage["use_tf32"] is not tf32 or type(kernels) is not int or kernels <= 0
                or trt and stage["trt_fp16_enable"] is not True
                or backend.endswith("-levels") and step == "det" and stage["captured_batches"] != sizes):
            raise ValueError("검출·관절 예열 또는 GPU 실행 설정이 다릅니다.")
    return cached


def _startup(report, row, backend, samples):
    """같은 실행의 모델 준비와 HTTP 스레드 예열만 더한다. 캐시와 엔진 재사용은 별도로 표시한다."""
    observed = row["observed"]
    suite = report["state"].get("suite")
    grouped = suite in candidate.EXPERIMENTS
    placement = report["placements"][row["placement_id"]] if grouped else observed["placement"]
    if suite in ("refine", "finish", *PLAN_SUITES):
        cached, reused = _grouped_build(report, row, backend, placement, samples)
    else:
        cached, reused = _standard_build(placement, backend), []
    warmup = None
    if grouped and "policy" in row:
        worker = _seconds(row["ready_s"])
        warmup = dict(worker_s=worker, model_and_worker_s=observed["startup_s"] + worker)
    return cached, reused, warmup


def evidence(report, backend, policy):
    """특정 후보에 해당하는 측정만 확인한다. 다른 후보의 누락과 winner는 판단 근거로 쓰지 않는다."""
    result = dict(status="unverified", report_complete=None, matched=0, missing=[], invalid=[],
                  failures={}, model_startup_s={}, worker_warmups={}, cached_engines=[], reused_engines=[],
                  fresh_engine_startup_s=[], engine_build_status="unverified")
    if report is None or policy is None:
        return result
    result["report_complete"] = report.get("complete")
    if backend in candidate.EXPERIMENT_NAMES and report["state"].get("suite") != candidate.experiment(backend).SUITE:
        result["status"] = "incomplete"
        result["missing"].append(candidate.experiment(backend).SUITE)
        return result
    if backend in PLAN_BACKENDS:
        suite = candidate.experiment(backend)
        state = report["state"]
        # 전체 입력이 필요한 묶음 해시는 수집기에서 검증한다. 여기서는 실행 계획의 해시를 다시 계산한다.
        expected = suite.identity(dict(suite=suite.SUITE, onnx=True, count=plan.COUNT), False)
        if (any(state.get(k) != expected[k] for k in ("mode", "suite", "plan"))
                or not isinstance(state.get("bundle"), str) or not re.fullmatch("[0-9a-f]{64}", state["bundle"])
                or not any(candidate.same_policy(policy, p) for p in candidate.ort_policies(backend))):
            result["status"] = "incomplete"
            result["invalid"].append("plan")
            return result
    runtime = _runtime(report, backend) or {}
    if not runtime.get("onnxruntime") or (_needs_trt(backend) and not runtime.get("tensorrt")):
        result["missing"].append("runtime")
    for key, task in _tasks(report, backend, policy):
        row = report.get("scores", {}).get(key)
        if row is None or key in report.get("missing", ()):
            result["missing"].append(key)
            continue
        try:
            if key in report.get("invalid", ()) or row.get("schedule_ok", True) is not True:
                raise ValueError("유효하지 않은 발송입니다.")
            samples = _outcomes(row, task)
            cached, reused, warmup = _startup(report, row, backend, samples)
        except (KeyError, TypeError, ValueError, AttributeError, IndexError):
            result["invalid"].append(key)
            continue
        result["matched"] += 1
        result["model_startup_s"][key] = row["observed"]["startup_s"]
        if backend.startswith("direct-trt-"):
            fresh = not (cached or reused)
            if fresh:
                result["fresh_engine_startup_s"].append(row["observed"]["startup_s"])
            if warmup:
                warmup["fresh_engines"] = fresh
        if warmup:
            result["worker_warmups"][key] = warmup
        result["cached_engines"] = sorted(set(result["cached_engines"]) | set(cached))
        result["reused_engines"] = sorted(set(result["reused_engines"]) | set(reused))
        for part in samples:
            counts = {k: part.get(k, 0) for k in ("failed", "wrong", "timeouts", "http_503")}
            if any(counts.values()):
                label = key + "/" + part["stage"] if task["kind"] == "transition" else key
                result["failures"][label] = counts
    # 재사용된 실행의 시간이 실제 이미지의 첫 엔진 빌드 비용을 포함한다고 가정하지 않는다.
    if result["matched"] and backend.startswith("direct-trt-"):
        result["fresh_engine_startup_s"] = sorted(set(result["fresh_engine_startup_s"]))
        if result["cached_engines"] or result["reused_engines"]:
            result["engine_build_status"] = "mixed" if result["fresh_engine_startup_s"] else "reused_only"
        else:
            result["engine_build_status"] = "fresh"
    if result["missing"] or result["invalid"]:
        result["status"] = "incomplete"
    elif result["matched"]:
        result["status"] = "failures" if result["failures"] else "matched"
    return result


def assess(document, runtime, *, ready_s=None, registered_s=0, creation_s=None, endpoint_s=None, report=None):
    """ready_s와 registered_s의 원점은 태스크 시작이다. 나머지 두 제한은 시험 명세의 독립 구간이다."""
    _seconds(registered_s)
    for value in (ready_s, creation_s, endpoint_s):
        if value is not None:
            _seconds(value)
    fleet = fleet_review.review(document)
    resources = document["Resources"]
    service = resources["Service"]["Properties"]
    host = resources["HostGroup"]["Properties"]
    target = resources["Targets"]["Properties"]
    task = resources["Task"]["Properties"]
    container = next(row for row in task["ContainerDefinitions"] if row["Name"] == "inference")
    checks = container["HealthCheck"]
    env, trt = image(runtime)
    overrides = {e["Name"]: e["Value"] for e in container.get("Environment", [])}
    if len(overrides) != len(container.get("Environment", [])):
        raise ValueError("중복된 서비스 환경 변수입니다.")
    backend = overrides.get("ORT_BACKEND")
    if (not isinstance(backend, str) or backend not in (*plan.ALL_ORT, *candidate.EXPERIMENT_NAMES)
            or container.get("Image") != {"Ref": "ImagePose"}):
        raise ValueError("ORT 서비스 이미지용 GPU 실험 후보 템플릿이 필요합니다.")
    env.update(overrides)
    issues = []
    if _needs_trt(backend) and not trt:
        issues.append("runtime_without_tensorrt")
    if container.get("Command") or container.get("EntryPoint"):
        issues.append("overridden_service_command")
    if not {"compute", "all"}.intersection(env.get("NVIDIA_DRIVER_CAPABILITIES", "").split(",")):
        issues.append("missing_driver_capabilities")
    if env.get("HOST") != "0.0.0.0" or env.get("PORT") != str(target["Port"]):
        issues.append("unreachable_task_port")
    # 최종 이미지의 빈 값은 서버에서 TF32 대조군만 미설정, 나머지는 0으로 정리한다.
    allow_tf32 = _finish_config(backend).get("tf32", False)
    override = env.get("NVIDIA_TF32_OVERRIDE")
    if override not in ((None, "") if allow_tf32 else (None, "", "0")):
        issues.append("tf32_override_conflict")
        policy = None
    else:
        policy = _matching_policy(env)
    if policy is None:
        issues.append("unmeasured_profile")
    # ALB 신규 대상은 한 번, 준비 중 이미 비정상이 된 대상은 연속 성공 횟수만큼 검사한다.
    interval = target["HealthCheckIntervalSeconds"]
    initial = interval + target["HealthCheckTimeoutSeconds"]
    recovered = interval * target["HealthyThresholdCount"] + target["HealthCheckTimeoutSeconds"]
    container_wait = checks["Interval"] + checks["Timeout"]
    grace = service["HealthCheckGracePeriodSeconds"]
    required = None
    if ready_s is not None:
        # 두 헬스체크는 병행된다. 컨테이너 StartPeriod를 서비스 유예에 더하지 않는다.
        required = max(ready_s + container_wait, max(registered_s, ready_s) + recovered)
    if (required if required is not None else registered_s + recovered) > grace:
        issues.append("insufficient_grace_margin")
    if creation_s is not None and creation_s > CREATE_LIMIT:
        issues.append("creation_timeout")
    if endpoint_s is not None and endpoint_s > ENDPOINT_LIMIT:
        issues.append("post_creation_health_timeout")
    proof = evidence(report, backend, policy)
    builds = recorded_builds(report, backend, policy, proof=proof) if policy else []
    warmups = proof["worker_warmups"].values()
    setup = [sample["model_and_worker_s"] for sample in warmups]
    fresh = [sample["model_and_worker_s"] for sample in warmups if sample.get("fresh_engines")]
    return dict(mode="offline_scenario", backend=backend, runtime_assumption=runtime, issues=issues,
                policy=policy, evidence=proof,
                startup_verified=False, asg_health=host.get("HealthCheckType", "EC2"),
                asg_grace_s=host.get("HealthCheckGracePeriod", 0), service_grace_s=grace,
                container_start_period_s=checks["StartPeriod"], container_check_allowance_s=container_wait,
                alb_initial_allowance_s=initial, alb_recovery_allowance_s=recovered,
                planned_startup_limit_s=fleet["planned_startup_limit_s"], assumed_ready_s=ready_s,
                assumed_registration_s=registered_s, required_service_grace_s=required,
                service_margin_s=None if required is None else grace - required,
                creation_limit_s=CREATE_LIMIT, post_creation_health_limit_s=ENDPOINT_LIMIT,
                assumed_creation_s=creation_s, assumed_post_creation_health_s=endpoint_s,
                recorded_model_build_s=builds,
                max_model_and_worker_s=max(setup, default=None),
                max_fresh_engine_and_worker_s=max(fresh, default=None),
                fresh_setup_exceeds_ready_budget=None if not fresh else max(fresh) > fleet["planned_startup_limit_s"],
                setup_exceeds_ready_budget=None if not setup else max(setup) > fleet["planned_startup_limit_s"],
                build_exceeds_ready_budget=bool(builds and max(builds) > fleet["planned_startup_limit_s"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path, help="ORT 서비스 이미지용 GPU 후보 템플릿")
    parser.add_argument("--runtime", required=True, choices=RUNTIMES, help="실제로 선택한 Dockerfile 빌드 단계")
    parser.add_argument("--report", type=Path, help="로컬 L4 보고서에서 같은 설정의 기동·실패·누락 확인")
    parser.add_argument("--check-evidence", action="store_true",
                        help="해당 설정의 측정 근거가 없거나 누락·실패가 있으면 종료 코드 2")
    parser.add_argument("--ready-seconds", type=float, help="태스크 시작부터 실제 서비스 준비까지의 가정값")
    parser.add_argument("--registered-seconds", type=float, default=0, help="태스크 시작 이후 등록 지연 가정값")
    parser.add_argument("--creation-seconds", type=float, help="스택 생성 소요 시간")
    parser.add_argument("--endpoint-seconds", type=float, help="생성 완료 후 진입점 준비까지의 시간")
    args = parser.parse_args(argv)
    try:
        result = assess(kit.load_template(args.template.read_text()), args.runtime,
                        ready_s=args.ready_seconds, registered_s=args.registered_seconds,
                        creation_s=args.creation_seconds, endpoint_s=args.endpoint_seconds,
                        report=json.loads(args.report.read_text()) if args.report else None)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(f"후보 템플릿 또는 보고서 내용을 확인하세요. {exc}")
    print(json.dumps(result, allow_nan=False))
    missing_or_failed = args.check_evidence and result["evidence"]["status"] != "matched"
    return 2 if result["issues"] or result["build_exceeds_ready_budget"] or missing_or_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
