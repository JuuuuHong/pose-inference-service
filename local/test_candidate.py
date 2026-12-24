"""임시 이미지 주소로 서버 설정 전달과 공식 정책 검사를 로컬에서 검증한다."""
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import finish_runtime
import flow_runtime
import kernel_runtime
import l4_finish
import l4_flow
import l4_focus
import l4_kernels
import l4_plan
import l4_refine
import ort_service
from candidate import (FINISH_NAMES, FLOW_NAMES, FOCUS_NAMES, KERNEL_NAMES, MIXED_NAMES, REFINE_NAMES, ROOT, candidate,
                       candidate_from_result, graph_sizes, main, ort_policies)
from policy_kit.template_check import load_template


IMAGE = "ghcr.io/example/pose:fixture"
RESULT = dict(profile="direct", precision="fp16", batch=4, batch_pixels=True, preconvert_half=True,
              detector_graph=True, pose_graph=True, prefetch=True, queue=0, overload_wait_ms=35,
              compile_features=False)
ORT_RESULT = dict(backend="cuda", batch=4, prefetch=False, queue=0, overload_wait_ms=35)


def task(text):
    return load_template(text)["Resources"]["Task"]["Properties"]["ContainerDefinitions"][0]


def environment(text):
    return {entry["Name"]: entry["Value"] for entry in task(text)["Environment"]}


class CandidateTests(unittest.TestCase):
    def test_focus_settings_follow_the_gpu_service_and_actual_test_plan(self):
        gpu = {name for name in ort_service.SUPPORTED if not name.startswith("cpu")}
        self.assertEqual(set(l4_plan.ALL_ORT) | set(FOCUS_NAMES) | set(REFINE_NAMES) | set(FINISH_NAMES)
                         | set(MIXED_NAMES) | set(KERNEL_NAMES) | set(FLOW_NAMES), gpu)
        self.assertEqual(set(ort_service.DIRECT), {k for k in FOCUS_NAMES if k.startswith("direct-trt-")})
        for backend, name in FOCUS_NAMES.items():
            policies = [dict(task["policy"], backend=backend) for _, task in l4_focus.tests(name)
                        if task["kind"] == "transition"]
            self.assertEqual(list(ort_policies(backend)), policies)
            for settings in policies:
                with self.subTest(settings=settings):
                    runtime = "ort-runtime" if "trt" in backend else "ort-cuda"
                    text, images, report = candidate_from_result(IMAGE, settings, runtime=runtime)
                    self.assertEqual((images, report.ok), ({"Pose": IMAGE}, True))
                    env = environment(text)
                    self.assertEqual((env["ORT_BACKEND"], env["BATCH_SIZE"]), (backend, "4"))
                    self.assertEqual(env.get("ADMISSION_MS", "0"), str(settings["admission_ms"]))
                    self.assertEqual(env.get("ORT_PIPELINE", "0"), str(int(settings["two_stage"])))
                    if "trt" in backend:
                        with self.assertRaisesRegex(ValueError, "runtime_without_tensorrt"):
                            candidate_from_result(IMAGE, settings, runtime="ort-cuda")

    def test_kernel_profiles_require_the_planned_batch_pipeline_and_runtime(self):
        self.assertEqual(KERNEL_NAMES, kernel_runtime.SERVICES)
        self.check_builder_profiles(KERNEL_NAMES, l4_kernels, (8, 12))

    def test_flow_profiles_require_the_planned_batch_pipeline_and_runtime(self):
        self.assertEqual(FLOW_NAMES, flow_runtime.SERVICES)
        self.assertTrue(set(FLOW_NAMES).isdisjoint(KERNEL_NAMES))
        self.assertTrue(set(FLOW_NAMES.values()).isdisjoint(KERNEL_NAMES.values()))
        self.check_builder_profiles(FLOW_NAMES, l4_flow, (5, 18))
        for backend, name in FLOW_NAMES.items():
            wait = dict(flow_runtime.policies(name))["wait"]
            for change in (dict(two_stage=False), dict(queue=2), dict(queue=True), dict(overload_wait_ms=10)):
                with self.subTest(name=name, change=change), self.assertRaises(ValueError):
                    candidate_from_result(IMAGE, dict(wait, backend=backend, **change))

    def check_builder_profiles(self, services, suite, expected):
        self.assertTrue(set(services).isdisjoint(set(FOCUS_NAMES) | set(REFINE_NAMES)
                                                | set(FINISH_NAMES) | set(MIXED_NAMES)))
        count = 0
        for backend, name in services.items():
            policies = [dict(t["policy"], backend=backend) for _, t in suite.tests(name)
                        if t["kind"] == "transition"]
            self.assertEqual(list(ort_policies(backend)), policies)
            for p in policies:
                with self.subTest(policy=p):
                    count += 1
                    text, _, report = candidate_from_result(IMAGE, p, runtime="ort-runtime")
                    self.assertTrue(report.ok)
                    self.assertEqual((report.security_points, report.ops_points, report.gpu_max), (10, 5, 8))
                    env = environment(text)
                    self.assertEqual((env["ORT_BACKEND"], env["BATCH_SIZE"]), (backend, str(p["batch"])))
                    self.assertEqual(env.get("ORT_PIPELINE", "0"), str(int(p["two_stage"])))
                    self.assertEqual(env["MAX_PENDING_BATCHES"], str(p["queue"]))
                    self.assertEqual(env["OVERLOAD_WAIT_MS"], str(p["overload_wait_ms"]))
            with self.assertRaisesRegex(ValueError, "runtime_without_tensorrt"):
                candidate_from_result(IMAGE, policies[0], runtime="ort-cuda")
            for change in (dict(batch=3), dict(optimization_level=1), dict(optimum=4), dict(prefetch=True),
                           dict(queue=0, overload_wait_ms=8, two_stage=True)):
                with self.assertRaises(ValueError):
                    candidate_from_result(IMAGE, dict(policies[0], **change))
        self.assertEqual((len(services), count), expected)

    def test_finish_profiles_use_the_runtime_and_queue_from_the_measurement_plan(self):
        services = {v["service"]: k for k, v in finish_runtime.profiles().items()}
        self.assertEqual(FINISH_NAMES, services)
        self.assertFalse(set(services) & (set(FOCUS_NAMES) | set(REFINE_NAMES)))
        for backend, name in services.items():
            config = l4_finish.configurations()[name]
            runtime = "ort-cuda" if config.get("backend", "").startswith("cuda") else "ort-runtime"
            policies = [dict(task["policy"], backend=backend) for _, task in l4_finish.tests(name)
                        if task["kind"] == "transition"]
            self.assertEqual(list(ort_policies(backend)), policies)
            for settings in policies:
                with self.subTest(settings=settings):
                    text, _, report = candidate_from_result(IMAGE, settings, runtime=runtime)
                    self.assertTrue(report.ok)
                    env = environment(text)
                    self.assertEqual((env["ORT_BACKEND"], env["BATCH_SIZE"]), (backend, str(config["maximum"])))
                    self.assertEqual(env.get("ORT_PIPELINE", "0"), str(int(settings["two_stage"])))
                    self.assertNotIn("NVIDIA_TF32_OVERRIDE", env)
            if runtime == "ort-runtime":
                with self.assertRaisesRegex(ValueError, "runtime_without_tensorrt"):
                    candidate_from_result(IMAGE, policies[0], runtime="ort-cuda")
            for change in (dict(batch=config["maximum"] + 1), dict(use_tf32=True), dict(optimization_level=0)):
                with self.assertRaises(ValueError):
                    candidate_from_result(IMAGE, dict(policies[0], **change))

    def test_refine_settings_follow_service_profiles_and_measured_queue_variants(self):
        self.assertEqual(REFINE_NAMES, ort_service.TUNED)
        self.assertEqual(set(REFINE_NAMES.values()), set(l4_refine.configurations()))
        for backend, name in REFINE_NAMES.items():
            maximum = l4_refine.configurations()[name]["maximum"]
            policies = [dict(task["policy"], backend=backend) for _, task in l4_refine.tests(name)
                        if task["kind"] == "transition"]
            self.assertEqual(list(ort_policies(backend)), policies)
            for settings in policies:
                with self.subTest(settings=settings):
                    text, _, report = candidate_from_result(IMAGE, settings, runtime="ort-runtime")
                    self.assertTrue(report.ok)
                    env = environment(text)
                    self.assertEqual((env["ORT_BACKEND"], env["BATCH_SIZE"]), (backend, str(maximum)))
                    self.assertEqual(env["MAX_PENDING_BATCHES"], str(settings["queue"]))
                    self.assertEqual(env["OVERLOAD_WAIT_MS"], str(settings["overload_wait_ms"]))
                    self.assertEqual(env.get("ORT_PIPELINE", "0"), str(int(settings["two_stage"])))
            with self.assertRaisesRegex(ValueError, "runtime_without_tensorrt"):
                candidate_from_result(IMAGE, policies[0], runtime="ort-cuda")
            for change in (dict(batch=8 if maximum == 4 else 4), dict(admission_ms=150),
                           dict(queue=0, overload_wait_ms=8, two_stage=True)):
                with self.subTest(backend=backend, change=change), self.assertRaises(ValueError):
                    candidate_from_result(IMAGE, dict(policies[0], **change))

    def test_focus_rejects_unplanned_hold_and_split_combinations(self):
        base = dict(ORT_RESULT, backend="direct-trt-fp16", queue=1, overload_wait_ms=0)
        self.assertEqual(environment(candidate_from_result(IMAGE, base)[0])["ORT_BACKEND"], base["backend"])
        for update in (dict(admission_ms=149), dict(admission_ms=150.0), dict(admission_ms=False),
                       dict(two_stage=True), dict(two_stage=0), dict(batch=3), dict(backend="cpu-levels"),
                       dict(backend="direct-trt-fp16-graph", admission_ms=150),
                       dict(backend="cuda-levels", admission_ms=150),
                       dict(backend="trt-fp16-levels", queue=0, overload_wait_ms=35)):
            with self.subTest(update=update), self.assertRaises(ValueError):
                candidate_from_result(IMAGE, dict(base, **update))

    def test_measured_onnx_policy_needs_a_matching_runtime_when_given(self):
        settings = dict(backend="trt-fp16-fixed", prefetch=False, batch=4, queue=1, overload_wait_ms=0)
        for runtime in ("torch", "ort-cuda"):
            with self.assertRaises(ValueError):
                candidate_from_result(IMAGE, settings, runtime=runtime)
        self.assertTrue(candidate_from_result(IMAGE, settings, runtime="ort-runtime")[2].ok)
        self.assertTrue(candidate_from_result(IMAGE, dict(settings, backend="cuda"), runtime="ort-cuda")[2].ok)
        with self.assertRaises(ValueError):
            candidate_from_result(IMAGE, RESULT, runtime="ort-runtime")

    def test_reference_stays_unconfigured(self):
        text, images, _ = candidate()
        self.assertEqual(images, {})
        self.assertEqual(task(text)["Image"], {"Ref": "ReferenceImageUri"})
        self.assertNotIn("Environment", task(text))
        for option in (dict(prefetch=True), dict(wait_ms=0), dict(profile="direct"),
                       dict(adaptive_wait=False), dict(overload_window_ms=70)):
            with self.assertRaises(ValueError):
                candidate(**option)

    def test_selected_server_is_valid_and_starts_with_eight_hosts(self):
        text, images, report = candidate_from_result(IMAGE, RESULT)
        self.assertTrue(report.ok)
        self.assertEqual((report.security_points, report.ops_points, report.gpu_max), (10, 5, 8))
        self.assertEqual(images, {"Pose": IMAGE})
        self.assertEqual(task(text)["Image"], {"Ref": "ImagePose"})
        self.assertEqual(load_template(text)["Resources"]["HostGroup"]["Properties"]["DesiredCapacity"], "8")
        self.assertEqual(environment(text), dict(DEVICE="cuda:0", PRECISION="fp16", MODEL_PROFILE="direct",
                         BATCH_SIZE="4", DETECTOR_GRAPH_BATCHES="1,2,3,4", POSE_GRAPH_BATCHES="1,2,3,4",
                         PRECONVERT_HALF="1", BATCH_PIXELS="1", DETECTION_PREFETCH="1", MAX_PENDING_BATCHES="0",
                         ADAPTIVE_WAIT="1", WAIT_MS="2", OVERLOAD_WAIT_MS="35", OVERLOAD_WINDOW_MS="100"))

    def test_ort_candidates_only_pass_measured_runtime_options(self):
        for backend in ("cuda", "trt-fp16"):
            for queue, delay in ((0, 35), (1, 0)):
                with self.subTest(backend=backend, queue=queue):
                    settings = dict(ORT_RESULT, backend=backend, queue=queue, overload_wait_ms=delay)
                    text, images, report = candidate_from_result(IMAGE, settings)
                    self.assertTrue(report.ok)
                    self.assertEqual((report.security_points, report.ops_points, report.gpu_max), (10, 5, 8))
                    self.assertEqual(images, {"Pose": IMAGE})
                    self.assertEqual(task(text)["Image"], {"Ref": "ImagePose"})
                    self.assertEqual(load_template(text)["Resources"]["HostGroup"]["Properties"]["DesiredCapacity"], "8")
                    self.assertEqual(environment(text), dict(ORT_BACKEND=backend, BATCH_SIZE="4",
                                     MAX_PENDING_BATCHES=str(queue), WAIT_MS="2", ADAPTIVE_WAIT="1",
                                     OVERLOAD_WAIT_MS=str(delay), OVERLOAD_WINDOW_MS="100"))

    def test_adaptive_precision_is_bound_to_the_measured_settings(self):
        settings = dict(rate_switch=True, prefetch=False, batch=8, queue=0, overload_wait_ms=35)
        text, _, report = candidate_from_result(IMAGE, settings)
        self.assertTrue(report.ok)
        env = environment(text)
        self.assertEqual((env["RATE_SWITCH"], env["BATCH_SIZE"], env["PRECISION"]), ("1", "8", "fp16"))
        for change in (dict(rate_switch=1), dict(backend="cuda"), dict(queue=False), dict(prefetch=True),
                       dict(batch=4), dict(overload_wait_ms=0)):
            with self.assertRaises(ValueError):
                candidate_from_result(IMAGE, {**settings, **change})

    def test_ort_split_preserves_health_alarm_and_queue(self):
        settings = dict(ORT_RESULT, queue=1, overload_wait_ms=0, two_stage=True)
        text, _, report = candidate_from_result(IMAGE, settings, minimum=3)
        self.assertTrue(report.ok)
        self.assertEqual(environment(text)["ORT_PIPELINE"], "1")
        self.assertEqual(environment(text)["MAX_PENDING_BATCHES"], "1")
        alarm = load_template(text)["Resources"]["HealthyFloorAlarm"]
        self.assertEqual(alarm["Properties"]["Threshold"], 3)

    def test_ort_rejects_unmeasured_mixed_and_partial_settings(self):
        for change in (dict(backend="cpu"), dict(backend="trt"), dict(batch=3), dict(batch=4.0),
                       dict(prefetch=True), dict(prefetch=0), dict(queue=False), dict(queue=1),
                       dict(overload_wait_ms=0), dict(queue=1, overload_wait_ms=False),
                       dict(overload_wait_ms=35.0), dict(wait_ms=2), dict(profile="direct"),
                       dict(two_stage=True), dict(queue=1, overload_wait_ms=0, two_stage=1),
                       dict(two_stage=False),
                       dict(compile_features=False), dict(detector_graph=False), RESULT):
            with self.subTest(change=change), self.assertRaises(ValueError):
                candidate_from_result(IMAGE, dict(ORT_RESULT, **change))
        for missing in ORT_RESULT:
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                candidate_from_result(IMAGE, {k: v for k, v in ORT_RESULT.items() if k != missing})
        for image in (None, " ", "127.0.0.1/test:fixture"):
            with self.subTest(image=image), self.assertRaises(ValueError):
                candidate_from_result(image, ORT_RESULT)
        for options in (dict(minimum=1), dict(minimum=True), dict(reserve=1)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                candidate_from_result(IMAGE, ORT_RESULT, **options)

    def test_independent_graphs_and_postprocess(self):
        env = environment(candidate(IMAGE, profile="direct", detector_graph_batches=(4, 1, 3))[0])
        self.assertEqual(env["DETECTOR_GRAPH_BATCHES"], "1,3,4")
        self.assertNotIn("POSE_GRAPH_BATCHES", env)
        env = environment(candidate(IMAGE, profile="postprocess", adaptive_wait=False, wait_ms=1.25)[0])
        self.assertEqual((env["MODEL_PROFILE"], env["WAIT_MS"], env["ADAPTIVE_WAIT"]),
                         ("postprocess", "1.25", "0"))
        self.assertEqual(graph_sizes(True, 16), (1, 2, 3, 4, 8, 16))
        for batch in range(1, 17):
            sizes = graph_sizes(True, batch)
            self.assertEqual((len(sizes), max(sizes)), (min(batch, 6), batch))
        for sizes in ([True], [4, 4], [0], [17], list(range(1, 8)), "1,2"):
            with self.assertRaises(ValueError):
                graph_sizes(sizes, 16)

    def test_incompatible_or_incomplete_measurement_is_rejected(self):
        for change in (dict(compile_features=True), dict(profile="postprocess"), dict(queue=1),
                       dict(overload_wait_ms=float("nan")), dict(overload_window_ms=0), dict(wait_ms=51),
                       dict(adaptive_wait=False), dict(extra=1), dict(prefetch="0"), dict(pose_graph=1),
                       dict(batch_pixels=False), dict(precision="fp32"), dict(batch=True), dict(batch=17)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                candidate_from_result(IMAGE, dict(RESULT, **change))
        for value in (None, {}, [], {"profile": "direct"}):
            with self.assertRaises(ValueError):
                candidate_from_result(IMAGE, value)
        for image in (None, "127.0.0.1/test:fixture"):
            with self.assertRaises(ValueError):
                candidate_from_result(image, RESULT)

    def test_cli_never_writes_to_exam_or_combines_measurement_and_manual_flags(self):
        read = Path.read_text
        def load(path):
            if path.name == "ort.json":
                return json.dumps(ORT_RESULT)
            return json.dumps(RESULT) if path.name == "winner.json" else read(path)

        with (patch.object(Path, "read_text", load), patch.object(Path, "mkdir"),
              patch.object(Path, "write_text", autospec=True) as save, redirect_stdout(StringIO())):
            main(["--image", IMAGE, "--result", "winner.json"])
            target = ROOT / "local/results/custom-reserve"
            self.assertEqual([c.args[0] for c in save.call_args_list],
                             [target / "template.yaml", target / "images.json"])
            self.assertEqual(environment(save.call_args_list[0].args[1])["DETECTION_PREFETCH"], "1")
            main(["--image", IMAGE, "--profile", "direct", "--batch-pixels", "--detector-graph",
                  "--pose-graph-batches", "1", "2", "--precision", "fp16", "--preconvert-half"])
            self.assertEqual(environment(save.call_args_list[2].args[1])["POSE_GRAPH_BATCHES"], "1,2")
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(["--result", "winner.json", "--image", IMAGE, "--queue", "0"])
            main(["--image", IMAGE, "--result", "ort.json"])
            self.assertEqual(environment(save.call_args_list[4].args[1])["ORT_BACKEND"], "cuda")
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(["--result", "ort.json", "--image", IMAGE, "--profile", "direct"])
            self.assertEqual(save.call_count, 6)


if __name__ == "__main__":
    unittest.main()
