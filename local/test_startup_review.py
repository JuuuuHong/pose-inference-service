"""실제 장치나 런타임 없이 최초 기동 조건과 서비스·실험 프로필의 일치 여부를 검증한다."""
import importlib.util
import json
import sys
import unittest
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import l4_finish
import l4_focus
import l4_refine
import l4_refine_report as judge
from l4_projection import sections
from l4_sweep import fingerprint
import ort_service
import startup_review as review
import trt_accuracy


def render(backend="cuda", policy=None):
    config = policy if policy is not None else next(review.candidate.ort_policies(backend))
    text, _, report = review.candidate.candidate_from_result("ghcr.io/example/pose:fixture", config)
    return review.kit.load_template(text), report


def refine_fixture(config, device):
    """실제 원본을 읽지 않고 엔진별 배치·전송·재추론 검사를 통과할 집계 예시를 만든다."""
    batch = config["maximum"]
    retry = config["rule"] != "off"
    captures = list(l4_refine.captures(config))
    placement = dict(fast={}, input=None, reference=None, reference_reused=False)
    if config["pinned"]:
        placement["input"] = dict(pinned=True, maximum=batch, detector_bytes=batch * judge.PIXELS["det"],
                                  pose_bytes=batch * judge.PIXELS["pose"], scratch_bytes=judge.PIXELS["pose"])
    if retry:
        ref = dict(io_binding=True, use_tf32=False, dedicated_stream=True, warmup_batches=[1, 2, 3, 4],
                   convolutions={"CUDAExecutionProvider": 1})
        placement["reference"] = dict(det=dict(ref, per_image=True, summary_bytes=36, ranked_sha256="a" * 64), pose=ref)
    for stage in ("det", "pose"):
        precision = config.get(stage + "_precision", "fp16")
        options = dict(maximum=batch, optimum=config["optimum"], precision=precision,
                       optimization_level=config["optimization_level"], workspace_mib=1024)
        info = dict(tf32=False, int8=False, dedicated_stream=True, options=options, runtime=device,
                    confidence=retry, captured_batches=captures, context_count=1 + len(captures),
                    graph_sha256=judge.selective.SOURCE[stage], engine_sha256="a" * 64, engine_bytes=100,
                    cache_hit=False, engine_reused=False, input_dtype="uint8", output_dtype="float32",
                    formats=dict(fp16_conv_io=int(precision == "fp16"), fp32_conv_io=int(precision == "fp32")),
                    raw_bytes_per_image=judge.FIELDS[stage],
                    summary_bytes=36 if stage == "det" else 133 * (3 + retry) * 4)
        scope = config[stage + "_scope"]
        if scope:
            receipt = dict(scope=scope, model=stage, source_sha256=info["graph_sha256"],
                           precision_constraints="obey", tf32=False, fp32_targets=1)
            audit = dict(receipt, conflicting_io=[], accumulation_verified=False, confirmed_fp32_io=["out"],
                         inconclusive=[], batch=batch, complete_io_evidence=True, fp16_conv_io=1)
            info["selective"] = dict(receipt=dict(receipt, targets=[["layer", "ACTIVATION", "out"]]),
                                     policy_sha256="a" * 64, inspection=audit)
        placement["fast"][stage] = info
    return placement


def finish_provider(config):
    placement = {}
    sizes = list(range(1, config["maximum"] + 1))
    for stage, dims in (("det", "640x640x3"), ("pose", "384x288x3")):
        attrs = dict(use_tf32=config["tf32"], io_binding=True, warmup_batches=sizes, dedicated_stream=True)
        if config["backend"].startswith("cuda"):
            attrs.update(convolutions={"CUDAExecutionProvider": 1})
        else:
            attrs.update(trt_fp16_enable=True, trt_builder_optimization_level=config["optimization_level"],
                         convolutions={}, trt_kernels=1, cast_first_sha256="c" * 64,
                         trt_profile={k: f"pixels:{n}x{dims}" for k, n in (
                             ("min", 1), ("opt", config["optimum"]), ("max", config["maximum"]))})
        placement[stage] = attrs
    det = placement["det"]
    det.update(summary_bytes=36, per_image=True)
    if config["backend"].endswith("-ranked"):
        det.update(ranked_sha256="a" * 64)
    else:
        det.update(raw_outputs=list(range(6)), captured_batches=sizes, raw_bytes_per_image=judge.DET_BYTES)
    return placement


def grouped_execution(row, config, placement, n):
    full, rest = divmod(n, config["maximum"])
    counts = dict(Counter(map(str, [config["maximum"]] * full + ([rest] if rest else []))))
    if "policy" in row:
        row["batches"] = counts
    observed = row["observed"]
    observed["peak_allocated_mib"] = 100.
    if "backend" in config:
        observed.update(output_bytes=dict(pose=n * 133 * 12))
        if config["backend"].endswith("-ranked"):
            observed.update(dense_images=0, detector_bytes=n * 36)
        else:
            observed.update(levels=dict(dense_images=0, detector_bytes=n * 36,
                                        summary_calls=counts, summary_replays=counts))
        return
    workers = config.get("workers", 1)
    if workers > 1:
        jobs = {k: v * (min(int(k), workers) if int(k) >= 4 else 1) for k, v in counts.items()}
        observed["stream"] = dict(workers=workers, minimum=dict(det=None, pose=4), jobs=dict(det=counts, pose=jobs),
                                  extra_scratch_bytes=(workers - 1) * judge.PIXELS["pose"])
    selected = int(config["rule"] != "off")
    retry = {"1": 1} if selected else {}
    calls = dict(batches=sum(counts.values()), received=n, first=n, detected=n, completed=n,
                 selected=selected, repeated=selected, replaced=selected, retry_batches=selected, failed_batches=0)
    stats = dict(rule=config["rule"], retry_batch=config["retry"], calls=calls, reasons=dict(weak=selected),
                 selected_fraction=selected / n, retry_fraction=selected / n, batches=dict(det=counts, pose=counts, retry=retry))
    execution = dict(fallback=stats, reference=None, fast={})
    if selected:
        execution["reference"] = dict(images=1, batches=retry, dense_images=0, detector_bytes=36, pose_bytes=133 * 12)
    for stage, info in placement["fast"].items():
        replays = {k: v for k, v in counts.items() if int(k) in info["captured_batches"]}
        execution["fast"][stage] = dict(batches=counts, images=n, graph_replays=replays, dense_images=0,
                                         input_bytes=n * judge.PIXELS[stage], read_bytes=n * info["summary_bytes"])
    observed["execution"] = execution


def synthetic(backend, *, focus=False):
    """예정된 작업과 동일한 집계 필드만 만든다. 이미지와 추론 결과는 읽지 않는다."""
    state = dict(mode="L4")
    name = backend
    finish = backend in review.candidate.FINISH_NAMES
    builder = backend in review.candidate.KERNEL_NAMES or backend in review.candidate.FLOW_NAMES
    grouped = finish or builder or backend in ort_service.TUNED
    if grouped:
        suite = review.candidate.experiment(backend)
        state["suite"] = suite.SUITE
        name = review.candidate.EXPERIMENT_NAMES[backend]
        config = suite.configurations()[name]
        tasks = suite.tests(name)
    elif focus:
        state["suite"] = "focus"
        name = review.candidate.FOCUS_NAMES.get(backend, backend)
        tasks = l4_focus.tests(name)
    else:
        tasks = review.plan.isolated_tasks(name)
    device = dict(device="NVIDIA L4", onnxruntime="1.20.2", tensorrt="10.4.0")
    sizes = [1, 2, 3, 4]
    if finish:
        device["tf32_override"] = None if config["group"] in l4_finish.TF32_GROUPS else "0"
        if config.get("backend", "").startswith("cuda"):
            del device["tensorrt"]
    if grouped:
        placement = finish_provider(config) if "backend" in config else refine_fixture(config, device)
        if builder:
            state = suite.identity(dict(suite=suite.SUITE, onnx=True, count=1000), False)
            device.update(tf32_override="0", architecture="x86_64", torch="2.5.1+cu124", cuda="12.4")
            for stage, info in placement["fast"].items():
                optimum, level = config["optimum"], config["optimization_level"]
                info.update(inspected_batch=optimum, runtime=dict(device, gpu=device["device"], onnx="1.17.0"),
                            profile=[[n, *trt_accuracy.base.INPUT[stage]] for n in (1, optimum, config["maximum"])])
                if config[stage + "_scope"] is not None:
                    selection = info["selective"]
                    selection["policy_sha256"] = trt_accuracy.policy_sha256(config[stage + "_scope"])
                    selection["receipt"]["optimization_level"] = level
                    selection["inspection"].update(optimization_level=level, batch=optimum)
    elif backend in ort_service.DIRECT:
        attrs = dict(options=dict(maximum=4, optimum=4, precision="fp16", workspace_mib=1024, optimization_level=3),
                     captured_batches=sizes if backend.endswith("-graph") else [])
        placement = dict(det=dict(attrs, cache_hit=True), pose=dict(attrs, cache_hit=False))
    else:
        attrs = dict(warmup_batches=sizes, io_binding=True, use_tf32=False)
        if backend.startswith("cuda"):
            attrs.update(convolutions={"CUDAExecutionProvider": 1})
        else:
            attrs.update(trt_kernels=1, trt_fp16_enable=True)
        placement = dict(det=dict(attrs), pose=dict(attrs))
        if backend.endswith("-levels"):
            placement["det"]["captured_batches"] = sizes
    tag = fingerprint(placement) if builder else "sample"
    scores = {}
    for key, task in tasks:
        row = dict(task, observed=dict(startup_s=35.2))
        if focus or grouped:
            row["placement_id"] = tag
        else:
            row["observed"]["placement"] = placement
        common = dict(wrong=0, timeouts=0, bad_format=0, accuracy=1.0)
        if "policy" not in task:
            row.update(common, correct=task["n"], judged=task["n"])
        else:
            parts = []
            for part in sections(task):
                n = part["seconds"] * part["rps"]
                parts.append(dict(part, **common, planned=n, sent=n, correct=n, judged=n, failed=0,
                                  schedule_ok=True, success_rate=1., max_send_lag_ms=4.,
                                  http_503=0, http_504=0, transport_errors=0, status_codes={"200": n},
                                  p50_ms=65., p95_ms=87., p99_ms=110.))
            if task["kind"] == "http":
                row.update(parts[0])
            else:
                row.update(stages=parts)
                if not (focus or grouped):
                    row.update(schedule_ok=True)
            if focus or grouped:
                row.update(ready_s=1.25)
        if grouped:
            n = task["n"] if "n" in task else sum(part["sent"] for part in parts)
            grouped_execution(row, config, placement, n)
        scores[key] = deepcopy(row)
    group = config["group"] if grouped else name
    return dict(state=state, scores=scores, runtimes={group: device}, complete=True,
                placements={tag: placement}, winner=None)


def change_kernel(report, stage, edit):
    """변경한 엔진 기록으로 해시를 갱신해 실행 설정 검사까지 확인한다."""
    placement, = report["placements"].values()
    edit(placement["fast"][stage])
    tag = fingerprint(placement)
    report["placements"] = {tag: placement}
    for row in report["scores"].values():
        row["placement_id"] = tag


class StartupTests(unittest.TestCase):
    def test_kernel_policies_use_their_own_builder_and_startup_only(self):
        for backend in (*review.candidate.KERNEL_NAMES, *review.candidate.FLOW_NAMES):
            report = synthetic(backend)
            for policy in review.candidate.ort_policies(backend):
                with self.subTest(backend=backend, policy=policy):
                    doc, _ = render(policy=policy)
                    result = review.assess(doc, "ort-runtime", report=report)
                    proof = result["evidence"]
                    self.assertFalse(result["issues"])
                    self.assertEqual((proof["status"], proof["matched"], proof["engine_build_status"]),
                                     ("matched", 8, "fresh"))
                    self.assertAlmostEqual(result["max_fresh_engine_and_worker_s"], 36.45)
                    self.assertFalse(result["startup_verified"])
            self.assertEqual(review.recorded_builds(report, backend), [35.2])
            self.assertEqual(review.recorded_builds(report, "direct-trt-stem-det"), [])

    def test_flow_and_kernel_startup_are_separate_even_for_equivalent_builders(self):
        flow, kernel = "direct-trt-flow-four", "direct-trt-search-one"
        current, previous = synthetic(flow), synthetic(kernel)
        self.assertNotEqual(current["state"]["plan"], previous["state"]["plan"])
        config = next(review.candidate.ort_policies(flow))
        self.assertEqual(review.evidence(previous, flow, config)["missing"], ["flow"])
        self.assertEqual(review.recorded_builds(current, kernel), [])
        for field in ("plan", "suite"):
            changed = deepcopy(current)
            changed["state"][field] = previous["state"][field]
            self.assertEqual(review.recorded_builds(changed, flow), [])
        for stage in ("det", "pose"):
            for edit in (lambda s: s["options"].update(optimization_level=3),
                         lambda s: s["options"].update(optimum=2), lambda s: s.pop("inspected_batch"),
                         lambda s: s["selective"].update(policy_sha256="0" * 64)):
                altered = deepcopy(current)
                change_kernel(altered, stage, edit)
                self.assertEqual(review.evidence(altered, flow, config)["matched"], 0)
        altered = deepcopy(current)
        altered["scores"]["transition-flow-four-buffer"]["policy"]["queue"] = 1
        buffer = next(p for p in review.candidate.ort_policies(flow) if p["queue"] == 2)
        self.assertEqual(review.evidence(altered, flow, buffer)["invalid"], ["transition-flow-four-buffer"])
        self.assertEqual(review.evidence(altered, flow, config)["status"], "matched")

    def test_kernel_report_rejects_unconfirmed_options_for_both_stages(self):
        changes = [
            ("one", lambda t: t["options"].update(optimization_level=True)),
            ("two", lambda t: t["options"].update(optimization_level=1)),
            ("three", lambda t: t["selective"]["receipt"].pop("optimization_level")),
            ("small", lambda t: t["options"].update(optimum=True)),
            ("small", lambda t: t.update(inspected_batch=4)),
            ("small", lambda t: t["profile"][1].__setitem__(0, True)),
            ("wide", lambda t: t["options"].update(maximum=4)),
            ("head", lambda t: t["selective"].update(policy_sha256="0" * 64)),
            ("float", lambda t: t["options"].update(precision="fp16")),
            ("stem", lambda t: t["runtime"].update(tf32_override=None)),
            ("one", lambda t: t.pop("engine_reused")),
            ("two", lambda t: t.update(engine_reused=True)),
            ("three", lambda t: t.pop("cache_hit")),
        ]
        for suffix, edit in changes:
            backend = "direct-trt-search-" + suffix
            policy = next(review.candidate.ort_policies(backend))
            for stage in ("det", "pose"):
                with self.subTest(backend=backend, stage=stage, edit=edit):
                    report = synthetic(backend)
                    change_kernel(report, stage, edit)
                    proof = review.evidence(report, backend, policy)
                    self.assertEqual((proof["status"], proof["matched"], len(proof["invalid"])),
                                     ("incomplete", 0, 8))
                    self.assertEqual(review.recorded_builds(report, backend), [])

    def test_kernel_report_rejects_stale_plans_and_separates_disk_cache(self):
        backend = "direct-trt-search-one"
        policy = next(review.candidate.ort_policies(backend))
        for update in (dict(suite="mixed"), dict(mode="rehearsal"), dict(plan="0" * 64)):
            report = synthetic(backend)
            report["state"].update(update)
            self.assertEqual(review.recorded_builds(report, backend), [])
        report = synthetic(backend)
        change_kernel(report, "pose", lambda info: info.update(cache_hit=True))
        proof = review.evidence(report, backend, policy)
        self.assertEqual(proof["engine_build_status"], "reused_only")
        self.assertEqual(proof["fresh_engine_startup_s"], [])
        next(iter(report["placements"].values()))["fast"]["pose"]["engine_bytes"] += 1
        self.assertEqual(review.recorded_builds(report, backend), [])

    def test_finish_schedules_and_startup_use_only_matching_profile_and_policy(self):
        for backend, name in review.candidate.FINISH_NAMES.items():
            config = l4_finish.configurations()[name]
            report = synthetic(backend)
            for policy in review.candidate.ort_policies(backend):
                with self.subTest(backend=backend, policy=policy):
                    result = review.assess(render(policy=policy)[0], "ort-runtime", report=report)
                    proof = result["evidence"]
                    self.assertFalse(result["issues"])
                    self.assertEqual(result["policy"], policy)
                    self.assertEqual((proof["status"], proof["matched"]), ("matched", len(review.plan.RATES) + 2))
                    self.assertEqual(result["recorded_model_build_s"], [35.2])
                    self.assertEqual(result["max_model_and_worker_s"], 36.45)
                    self.assertEqual(result["max_fresh_engine_and_worker_s"], None if "backend" in config else 36.45)
                    self.assertFalse(result["startup_verified"])
                    self.assertIsNone(report["winner"])
                    wrong = synthetic("direct-trt-graphs")
                    self.assertEqual(review.evidence(wrong, backend, policy)["missing"], ["finish"])
                    self.assertEqual(review.recorded_builds(wrong, backend, policy), [])

    def test_finish_tf32_image_defaults_inherited_override_and_tasks_follow_service(self):
        env, _ = review.image("ort-cuda")
        self.assertEqual(env.get("NVIDIA_TF32_OVERRIDE"), "")
        for backend in ("ort-tf", "ort-control"):
            doc, _ = render(backend)
            report = synthetic(backend)
            for value in ("", "0", "1"):
                with self.subTest(backend=backend, value=value):
                    task = deepcopy(doc)
                    container = task["Resources"]["Task"]["Properties"]["ContainerDefinitions"][0]
                    container["Environment"].append(dict(Name="NVIDIA_TF32_OVERRIDE", Value=value))
                    actual = dict(ORT_BACKEND=backend, NVIDIA_TF32_OVERRIDE=value)
                    result = review.assess(task, "ort-cuda", report=report)
                    try:
                        ort_service.configure_math(actual)
                    except ValueError:
                        self.assertIn("tf32_override_conflict", result["issues"])
                        self.assertEqual(result["evidence"]["status"], "unverified")
                    else:
                        self.assertEqual(result["issues"], [])
                        self.assertEqual(result["evidence"]["status"], "matched")
                        runtime = next(iter(report["runtimes"].values()))
                        self.assertEqual(actual.get("NVIDIA_TF32_OVERRIDE"), runtime["tf32_override"])
            with patch.object(review, "image", return_value=(dict(env, NVIDIA_TF32_OVERRIDE="0"), False)):
                issues = review.assess(doc, "ort-cuda")["issues"]
                self.assertEqual("tf32_override_conflict" in issues, backend == "ort-tf")

    def test_finish_rejects_incorrect_ep_precision_profile_or_cache(self):
        for backend in ("ort-tf", "ort-control", "ort-ranked-zero", "ort-levels-zero"):
            policy = next(review.candidate.ort_policies(backend))
            for stage in ("det", "pose"):
                updates = [dict(use_tf32=backend != "ort-tf"), dict(engine_cache={}),
                           dict(trt_builder_optimization_level=3)]
                if review._needs_trt(backend):
                    updates.extend([dict(trt_fp16_enable=False), dict(trt_profile={}),
                                    dict(trt_builder_optimization_level=False)])
                for update in updates:
                    with self.subTest(backend=backend, stage=stage, update=update):
                        report = synthetic(backend)
                        report["placements"]["sample"][stage].update(update)
                        proof = review.evidence(report, backend, policy)
                        self.assertEqual((proof["status"], proof["matched"]), ("incomplete", 0))
            report = synthetic(backend)
            runtime = next(iter(report["runtimes"].values()))
            runtime["tf32_override"] = "0" if backend == "ort-tf" else None
            self.assertEqual(review.evidence(report, backend, policy)["matched"], 0)
            self.assertEqual(review.recorded_builds(report, backend, policy), [])

    def test_finish_direct_rejects_wrong_precision_worker_counts_and_traces_reuse(self):
        for backend in ("direct-trt-float", "direct-trt-float-det", "direct-trt-float-pose", "direct-trt-parallel"):
            policy = next(review.candidate.ort_policies(backend))
            for stage in ("det", "pose"):
                for field in ("precision", "optimization_level"):
                    with self.subTest(backend=backend, stage=stage, field=field):
                        report = synthetic(backend)
                        opts = report["placements"]["sample"]["fast"][stage]["options"]
                        opts[field] = (("fp32" if opts[field] == "fp16" else "fp16") if field == "precision"
                                       else (opts[field] + 1) % 6)
                        self.assertEqual(review.evidence(report, backend, policy)["matched"], 0)
        backend = "direct-trt-parallel"
        policy = next(review.candidate.ort_policies(backend))
        report = synthetic(backend)
        stages = report["placements"]["sample"]["fast"]
        stages["det"]["engine_reused"] = stages["pose"]["cache_hit"] = True
        result = review.assess(render(backend)[0], "ort-runtime", report=report)
        self.assertEqual(result["evidence"]["engine_build_status"], "reused_only")
        self.assertIsNone(result["max_fresh_engine_and_worker_s"])
        self.assertIsNone(result["fresh_setup_exceeds_ready_budget"])
        scores = report["scores"]
        del scores["transition-parallel-main"]["observed"]["stream"]
        scores["http-parallel-main-high"]["observed"]["stream"]["jobs"]["pose"]["4"] += 1
        scores["http-parallel-main-low"]["seconds"] = review.plan.SECONDS
        scores["http-parallel-main-low"]["observed"]["startup_s"] = 450
        self.assertEqual(review.recorded_builds(report, backend, policy), [35.2])
        self.assertEqual(set(review.evidence(report, backend, policy)["invalid"]),
                         {"transition-parallel-main", "http-parallel-main-high", "http-parallel-main-low"})

    def test_refine_group_runtime_tasks_and_queues_are_distinct(self):
        for backend in ort_service.TUNED:
            report = synthetic(backend)
            for settings in review.candidate.ort_policies(backend):
                with self.subTest(backend=backend, settings=settings):
                    proof = review.evidence(report, backend, settings)
                    self.assertEqual((proof["status"], proof["matched"]), ("matched", 8))
                    self.assertEqual((proof["engine_build_status"], proof["fresh_engine_startup_s"]), ("fresh", [35.2]))
                    self.assertEqual(len(proof["worker_warmups"]), 7)
                    self.assertIsNone(report["winner"])
        backend = "direct-trt-large"
        report = synthetic(backend)
        report["complete"] = False
        report["missing"] = ["transition-large-main"]
        settings = next(p for p in review.candidate.ort_policies(backend) if p["queue"] == 0)
        result = review.assess(render(policy=settings)[0], "ort-runtime", report=report)
        self.assertEqual(result["recorded_model_build_s"], [35.2])
        self.assertEqual(result["evidence"]["status"], "matched")
        self.assertEqual(result["max_fresh_engine_and_worker_s"], 36.45)
        self.assertFalse(result["startup_verified"])
        report["runtimes"]["large"] = report["runtimes"].pop("trt-large")
        self.assertEqual(review.evidence(report, backend, settings)["status"], "incomplete")

    def test_refine_engine_reuse_does_not_establish_cold_start(self):
        backend = "direct-trt-wide-retry"
        doc, _ = render(backend)
        report = synthetic(backend)
        placement = report["placements"]["sample"]
        report["placements"]["fresh"] = deepcopy(placement)
        placement["fast"]["det"]["cache_hit"] = True
        placement["fast"]["pose"]["engine_reused"] = True
        placement["reference_reused"] = True
        result = review.assess(doc, "ort-runtime", report=report)
        proof = result["evidence"]
        self.assertEqual((proof["status"], proof["engine_build_status"]), ("matched", "reused_only"))
        self.assertEqual(proof["cached_engines"], ["det"])
        self.assertEqual(proof["reused_engines"], ["pose", "reference"])
        self.assertEqual(proof["fresh_engine_startup_s"], [])
        self.assertIsNone(result["max_fresh_engine_and_worker_s"])
        self.assertIsNone(result["fresh_setup_exceeds_ready_budget"])
        self.assertFalse(result["startup_verified"])
        row = report["scores"]["http-wide-retry-main-peak"]
        row["placement_id"] = "fresh"
        row["observed"]["startup_s"] = 283.
        result = review.assess(doc, "ort-runtime", report=report)
        self.assertEqual(result["evidence"]["engine_build_status"], "mixed")
        self.assertEqual(result["max_fresh_engine_and_worker_s"], 284.25)
        self.assertFalse(result["fresh_setup_exceeds_ready_budget"])

    def test_refine_rejects_wrong_engines_policy_retry_counts_or_batch_evidence(self):
        backend = "direct-trt-scoped-retry"
        settings = next(review.candidate.ort_policies(backend))
        report = synthetic(backend)
        scores = report["scores"]
        scores["final-scoped-retry-b4"]["observed"]["execution"]["fallback"]["rule"] = "off"
        scores["http-scoped-retry-main-high"]["batches"] = {"1": 100000000}
        scores["http-scoped-retry-main-low"]["observed"]["execution"]["fast"]["det"]["input_bytes"] = 42
        scores["transition-scoped-retry-main"]["stages"][0]["policy"]["queue"] = 0
        proof = review.evidence(report, backend, settings)
        self.assertEqual((proof["status"], len(proof["invalid"])), ("incomplete", 4))
        report = synthetic(backend)
        report["placements"]["sample"]["fast"]["det"]["selective"]["receipt"]["scope"] = "head"
        proof = review.evidence(report, backend, settings)
        self.assertEqual((proof["status"], proof["matched"]), ("incomplete", 0))
        self.assertEqual(review.evidence(None, backend, settings)["status"], "unverified")
        other = synthetic("direct-trt-fp16", focus=True)
        proof = review.evidence(other, backend, settings)
        self.assertEqual((proof["status"], proof["missing"]), ("incomplete", ["refine"]))

    def test_refine_name_collision_wrong_answers_and_missing_transition(self):
        backend = "direct-trt-cautious"
        settings = next(review.candidate.ort_policies(backend))
        report = synthetic(backend)
        row = report["scores"]["final-cautious-b4"]
        row.update(correct=999, wrong=1, accuracy=.999)
        proof = review.evidence(report, backend, settings)
        self.assertEqual((proof["status"], proof["failures"]["final-cautious-b4"]["wrong"]), ("failures", 1))
        del report["scores"]["transition-cautious-main"]
        proof = review.evidence(report, backend, settings)
        self.assertEqual((proof["status"], proof["missing"]), ("incomplete", ["transition-cautious-main"]))
        # 선별 비교의 PyTorch 정밀도 실험도 같은 이름을 쓴다. TensorRT의 근거로 사용하지 않는다.
        report["state"]["suite"] = "focus"
        report["runtimes"]["precision"] = report["runtimes"].pop("trt-retry")
        proof = review.evidence(report, backend, settings)
        self.assertEqual((proof["status"], proof["missing"], proof["matched"]), ("incomplete", ["refine"], 0))
        self.assertEqual(review.recorded_builds(report, backend, settings), [])

    def test_supported_policies_match_report_without_selecting_a_winner(self):
        for backend in ("cuda", "trt-fp16-ranked", *review.candidate.FOCUS_NAMES):
            for settings in review.candidate.ort_policies(backend):
                focus = backend != "cuda"
                report = synthetic(backend, focus=focus)
                doc, _ = render(policy=settings)
                result = review.assess(doc, "ort-runtime", report=report)
                proof = result["evidence"]
                self.assertEqual(result["policy"], settings)
                self.assertEqual(proof["status"], "matched")
                self.assertEqual(proof["matched"], 8 if backend in review.candidate.FOCUS_NAMES else 12)
                self.assertEqual(len(proof["worker_warmups"]), 7 if focus else 0)
                self.assertEqual(result["max_model_and_worker_s"], 36.45 if focus else None)
                self.assertEqual(proof["cached_engines"], ["det"] if backend in ort_service.DIRECT else [])
                self.assertIsNone(report["winner"])
                self.assertFalse(result["startup_verified"])

    def test_focus_checks_only_matching_admission_and_worker_configuration(self):
        backend = "direct-trt-fp16"
        main, hold = review.candidate.ort_policies(backend)
        report = synthetic(backend, focus=True)
        report["complete"] = False
        del report["scores"]["http-trt-main-peak"]
        report["scores"]["transition-trt-main"]["observed"]["startup_s"] = 1000
        first = review.assess(render(policy=main)[0], "ort-runtime", report=report)
        self.assertEqual(first["evidence"]["missing"], ["http-trt-main-peak"])
        self.assertTrue(first["build_exceeds_ready_budget"])
        second = review.assess(render(policy=hold)[0], "ort-runtime", report=report)
        self.assertEqual(second["evidence"]["status"], "matched")
        self.assertFalse(second["evidence"]["report_complete"])
        self.assertEqual(second["recorded_model_build_s"], [35.2])
        self.assertFalse(second["build_exceeds_ready_budget"])

    def test_worker_warmup_is_paired_with_its_own_build_and_cache_evidence(self):
        backend = "direct-trt-fp16-graph"
        doc, _ = render(backend)
        report = synthetic(backend, focus=True)
        rows = report["scores"]
        rows["http-trt-graph-main-peak"]["observed"]["startup_s"] = 884
        rows["http-trt-graph-main-loss"]["ready_s"] = 5
        result = review.assess(doc, "ort-runtime", report=report)
        self.assertEqual(result["max_model_and_worker_s"], 885.25)
        self.assertTrue(result["setup_exceeds_ready_budget"])
        self.assertFalse(result["build_exceeds_ready_budget"])
        self.assertFalse(result["startup_verified"])
        report["placements"]["sample"]["pose"]["captured_batches"] = []
        proof = review.assess(doc, "ort-runtime", report=report)["evidence"]
        self.assertEqual((proof["status"], proof["matched"]), ("incomplete", 0))

    def test_invalid_service_overrides_prevent_assuming_model_results(self):
        doc, _ = render("cuda-levels")
        container = doc["Resources"]["Task"]["Properties"]["ContainerDefinitions"][0]
        container["EntryPoint"] = ["/other"]
        env = container["Environment"]
        env.extend([{"Name": "ADMISSION_MS", "Value": "150"},
                    {"Name": "NVIDIA_DRIVER_CAPABILITIES", "Value": "utility"}])
        result = review.assess(doc, "ort-cuda", report=synthetic("cuda-levels", focus=True))
        self.assertEqual(result["issues"], ["overridden_service_command", "missing_driver_capabilities",
                                            "unmeasured_profile"])
        self.assertEqual(result["evidence"]["status"], "unverified")
        self.assertEqual(result["recorded_model_build_s"], [])
        env.append({"Name": "ADMISSION_MS", "Value": "0"})
        with self.assertRaisesRegex(ValueError, "중복"):
            review.assess(doc, "ort-cuda")

    def test_http_failures_and_wrong_answers_are_separate_from_missing_rows(self):
        doc, _ = render("cuda-levels")
        report = synthetic("cuda-levels", focus=True)
        scores = report["scores"]
        test = scores["http-levels-main-peak"]
        n = test["planned"]
        test.update(judged=n-3, correct=n-3, success_rate=(n-3)/n, failed=3, http_503=3,
                    status_codes={"200": n-3, "503": 3})
        loss = scores["transition-levels-main"]["stages"][1]
        n = loss["planned"]
        loss.update(correct=n-1, wrong=1, accuracy=(n-1)/n, success_rate=(n-1)/n)
        proof = review.assess(doc, "ort-cuda", report=report)["evidence"]
        self.assertEqual(proof["status"], "failures")
        self.assertEqual(proof["failures"]["http-levels-main-peak"]["http_503"], 3)
        self.assertEqual(proof["failures"]["transition-levels-main/loss"]["wrong"], 1)
        scores["http-levels-main-low"]["policy"] = dict(test["policy"], two_stage=True)
        del scores["final-levels-b4"]
        proof = review.assess(doc, "ort-cuda", report=report)["evidence"]
        self.assertEqual(proof["status"], "incomplete")
        self.assertEqual(proof["missing"], ["final-levels-b4"])
        self.assertEqual(proof["invalid"], ["http-levels-main-low"])
        self.assertEqual(len(proof["failures"]), 2)

    def test_unmatched_or_corrupt_records_do_not_demonstrate_success(self):
        doc, _ = render("trt-fp16-levels")
        report = synthetic("cuda-levels", focus=True)
        proof = review.assess(doc, "ort-runtime", report=report)["evidence"]
        self.assertEqual((proof["status"], proof["matched"]), ("incomplete", 0))
        report = synthetic("trt-fp16-levels", focus=True)
        scores = report["scores"]
        scores["http-levels-trt-main-low"]["schedule_ok"] = False
        scores["http-levels-trt-main-normal"]["status_codes"] = {"503": 42}
        scores["http-levels-trt-main-loss"]["observed"].clear()
        scores["transition-levels-trt-main"]["stages"].pop()
        proof = review.assess(doc, "ort-runtime", report=report)["evidence"]
        self.assertEqual(len(proof["invalid"]), 4)
        self.assertEqual(proof["status"], "incomplete")

    def test_provider_or_engine_settings_must_match_both_models(self):
        for backend, key in (("cuda-levels", "convolutions"), ("trt-fp16-levels", "trt_kernels"),
                             ("direct-trt-fp16", "options")):
            with self.subTest(backend=backend):
                doc, _ = render(backend)
                report = synthetic(backend, focus=True)
                stage = report["placements"]["sample"]["pose"]
                if key == "options":
                    stage[key]["workspace_mib"] = 2048
                else:
                    del stage[key]
                proof = review.assess(doc, "ort-runtime", report=report)["evidence"]
                self.assertEqual((proof["status"], proof["matched"], len(proof["invalid"])), ("incomplete", 0, 8))

    def test_evidence_cli_is_opt_in_and_read_only(self):
        policy = next(review.candidate.ort_policies("cuda"))
        text, _, _ = review.candidate.candidate_from_result("ghcr.io/example/pose:fixture", policy)
        read = Path.read_text
        report = synthetic("cuda")
        def load(path):
            if path.name == "local.yaml":
                return text
            return json.dumps(report) if path.name == "sample.json" else read(path)

        def run(*options):
            out = StringIO()
            with redirect_stdout(out):
                code = review.main(["local.yaml", "--runtime", "ort-cuda", *options])
            data = json.loads(out.getvalue())
            self.assertFalse(data["startup_verified"])
            return code, data["evidence"]["status"]

        with patch.object(Path, "read_text", load), patch.object(Path, "write_text") as write:
            self.assertEqual(run(), (0, "unverified"))
            self.assertEqual(run("--check-evidence"), (2, "unverified"))
            opts = "--report", "sample.json", "--check-evidence"
            self.assertEqual(run(*opts), (0, "matched"))
            report["scores"]["final-cuda-b4"]["timeouts"] = 1
            self.assertEqual(run(*opts), (2, "failures"))
            del report["scores"]["screen-cuda-b1"]
            self.assertEqual(run(*opts), (2, "incomplete"))
            write.assert_not_called()

    def test_static_checker_accepts_trt_with_a_cuda_only_image(self):
        # 이미지 태그만으로 포함된 라이브러리는 판정할 수 없다.
        document, policy = render("trt-fp16-fixed")
        self.assertEqual((policy.security_points, policy.ops_points), (10, 5))
        result = review.assess(document, "ort-cuda")
        self.assertEqual(result["issues"], ["runtime_without_tensorrt"])
        self.assertFalse(result["startup_verified"])

    def test_all_twelve_ort_profiles_and_two_runtime_stages(self):
        checked = 0
        for backend in review.plan.ORT:
            for config in review.plan.policies(backend, 4):
                document, _ = render(backend, config)
                for runtime in review.RUNTIMES:
                    result = review.assess(document, runtime)
                    unsupported = runtime == "ort-cuda" and backend.startswith("trt-")
                    self.assertEqual(bool(result["issues"]), unsupported)
                    self.assertEqual(result["backend"], backend)
                checked += 1
        self.assertEqual(checked, 12)

    def test_registration_and_container_timers_overlap(self):
        document, _ = render()
        result = review.assess(document, "ort-cuda", ready_s=885)
        self.assertEqual((result["asg_health"], result["asg_grace_s"]), ("EC2", 0))
        self.assertEqual(result["alb_initial_allowance_s"], 7)
        self.assertEqual(result["alb_recovery_allowance_s"], 12)
        self.assertEqual(result["container_check_allowance_s"], 15)
        self.assertEqual(result["service_margin_s"], 0)
        self.assertFalse(result["issues"])
        for ready, registered in ((886, 0), (875, 889)):
            late = review.assess(document, "ort-runtime", ready_s=ready, registered_s=registered)
            self.assertEqual(late["required_service_grace_s"], 901)
            self.assertEqual(late["issues"], ["insufficient_grace_margin"])
        late = review.assess(document, "ort-runtime", registered_s=889)
        self.assertEqual(late["issues"], ["insufficient_grace_margin"])
        document["Resources"]["Service"]["Properties"]["HealthCheckGracePeriodSeconds"] = 360
        extended = review.assess(document, "ort-runtime", ready_s=330)
        self.assertEqual(extended["container_start_period_s"], 300)
        self.assertEqual(extended["service_margin_s"], 15)

    def test_creation_and_post_creation_have_separate_deadlines(self):
        document, _ = render()
        for creation, endpoint, errors in ((1200, 600, []), (1201, 0, ["creation_timeout"]),
                                           (1, 601, ["post_creation_health_timeout"])):
            result = review.assess(document, "ort-runtime", creation_s=creation, endpoint_s=endpoint)
            self.assertEqual(result["issues"], errors)
        for invalid in (float("nan"), -1, True, float("inf")):
            with self.assertRaises(ValueError):
                review.assess(document, "ort-runtime", ready_s=invalid)

    def test_loopback_only_health_or_unmeasured_environment_is_detected(self):
        doc, _ = render()
        env = doc["Resources"]["Task"]["Properties"]["ContainerDefinitions"][0]["Environment"]
        env.append({"Name": "HOST", "Value": "127.0.0.1"})
        env.append({"Name": "ORT_THREADS", "Value": "6"})
        self.assertEqual(review.assess(doc, "ort-cuda")["issues"],
                         ["unreachable_task_port", "unmeasured_profile"])

    def test_model_build_is_not_proof_of_healthy_launch(self):
        doc, _ = render()
        sample = dict(name="cuda", observed=dict(startup_s=889))
        report = dict(state=dict(mode="L4"), runtimes={"cuda": dict(device="NVIDIA L4")},
                      scores=dict(one=sample, two=sample))
        result = review.assess(doc, "ort-cuda", report=report)
        self.assertEqual(result["recorded_model_build_s"], [889])
        self.assertTrue(result["build_exceeds_ready_budget"])
        self.assertFalse(result["startup_verified"])
        report["state"]["mode"] = "rehearsal"
        with self.assertRaises(ValueError):
            review.assess(doc, "ort-cuda", report=report)

    def test_service_and_sweep_call_same_ort_profiles_before_serving(self):
        # 모의 워밍업과 단일 모형만 사용한다. 장치나 실제 사진에 접근하지 않는다.
        bench = Mock()
        bench.prepare.return_value = (Mock(), {"det": {}, "pose": {}})
        with patch.dict(sys.modules, dict(onnx_bench=bench, native_cpu=Mock(), torch=Mock(), numpy=Mock())):
            spec = importlib.util.spec_from_file_location("mock_ort", review.ROOT / "local/l4_ort.py")
            loader = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(loader)
            for backend in review.plan.ORT:
                ort_service.load_model(backend, 4, 2)
                startup = bench.prepare.call_args
                loader.load(backend, [b"x"] * 4)
                sweep = bench.prepare.call_args
                self.assertEqual(startup.args[:3], (backend, 2, (1, 2, 3, 4)))
                self.assertEqual(startup.args[:3], sweep.args[:3])
                self.assertEqual(startup.kwargs, sweep.kwargs)
                optimum = {"trt-fp16": 3, "trt-fp16-fixed": 4}.get(backend)
                self.assertEqual(startup.kwargs, dict(compact=True, packaged=True, trt_opt_batch=optimum))

    def test_service_and_focus_use_same_engine_options_except_local_cache(self):
        # 실제 그래프를 만들지 않고 두 호출부가 제공하는 준비 인수만 비교한다.
        bench, direct = Mock(), Mock()
        bench.prepare.return_value = direct.prepare.return_value = (Mock(), {"det": {}, "pose": {}})
        modules = dict(onnx_bench=bench, direct_trt=direct, native_cpu=Mock(), torch=Mock(), numpy=Mock(),
                       onnxruntime=Mock(__version__="1.20.2"), tensorrt=Mock(__version__="10.4.0"))
        with patch.dict(sys.modules, modules), patch.object(Path, "mkdir"):
            for backend, group in review.candidate.FOCUS_NAMES.items():
                with self.subTest(backend=backend):
                    prepare = direct.prepare if backend in ort_service.DIRECT else bench.prepare
                    prepare.reset_mock()
                    ort_service.load_model(backend, 4, 2)
                    l4_focus.model_setup(group, [b"x"] * 4, False, {})
                    startup, experiment = prepare.call_args_list
                    expected = dict(experiment.kwargs)
                    if backend in ort_service.DIRECT:
                        expected.pop("cache_dir")
                        expected.setdefault("capture_batches", ())
                    else:
                        self.assertEqual(startup.args[:3], (backend, 2, (1, 2, 3, 4)))
                        self.assertEqual(startup.args[:3], experiment.args[:3])
                    self.assertEqual(startup.kwargs, expected)


if __name__ == "__main__":
    unittest.main()
