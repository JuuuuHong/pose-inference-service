"""검출·관절 대조 실험과 서버의 정밀도·스레드·준비 조건을 검사한다."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import Mock, patch

import finish_runtime
import l4_finish as suite
import l4_finish_report as judge
import l4_focus as focus
import l4_plan as plan
import ort_service


class PlanTest(unittest.TestCase):
    def test_process_defaults(self):
        for backend in sorted(ort_service.SUPPORTED):
            for current in ("", None, "0", "1"):
                env = {"ORT_BACKEND": backend}
                if current is not None:
                    env["NVIDIA_TF32_OVERRIDE"] = current
                if current == "1" or backend == "ort-tf" and current == "0":
                    with self.assertRaises(ValueError):
                        ort_service.configure_math(env)
                else:
                    ort_service.configure_math(env)
                    self.assertEqual(env.get("NVIDIA_TF32_OVERRIDE"), None if backend == "ort-tf" else "0")

    def test_unique_policies_and_equal_inputs(self):
        c = suite.configurations()
        self.assertEqual({v["group"] for v in c.values()}, set(suite.LIMITS))
        self.assertEqual(len(c), len(finish_runtime.SERVICES))
        self.assertEqual(c["float-head"]["det_precision"], "fp32")
        self.assertEqual(c["float-head"]["pose_scope"], "head")
        self.assertEqual(c["float-head"]["pose_precision"], "fp16")
        serial, parallel = (dict(c[k]) for k in ("serial", "parallel"))
        for key in ("service", "workers"):
            serial.pop(key)
            parallel.pop(key)
        self.assertEqual(serial, parallel)
        self.assertEqual({v["group"] for v in c.values() if v.get("tf32")}, set(suite.TF32_GROUPS))
        self.assertEqual(len(suite.tasks()), sum(len(list(suite.tests(n))) for n in c))
        reference = None
        for name, item in c.items():
            self.assertEqual(finish_runtime.SERVICES[item["service"]], name)
            self.assertIn(item["service"], ort_service.SUPPORTED)
            tasks = [v for _, v in suite.tests(name)]
            self.assertEqual([t["n"] for t in tasks if t["kind"] == "validation"], [1000])
            for t in tasks:
                if t["kind"] != "transition":
                    continue
                rows = [r for r in tasks if r.get("policy") == t["policy"] and r["kind"] == "http"]
                self.assertEqual([(r["stage"], r["rps"]) for r in rows], list(plan.RATES))
                a = [(r["stage"], r["offset"], r["seconds"]) for r in rows]
                if reference is None:
                    reference = a
                self.assertEqual(a, reference)
                self.assertTrue(all(0 <= r["offset"] < plan.COUNT for r in rows))
                self.assertEqual(rows[-1]["rps"]*rows[-1]["seconds"], 7500)
        manifest = dict(suite=suite.SUITE, count=1000, onnx=True)
        self.assertNotEqual(suite.identity(manifest, False), suite.identity(manifest, True))
        with self.assertRaises(ValueError):
            suite.identity(dict(manifest, suite="refine"), False)

    def test_loopback(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
        self.addCleanup(sys.path.pop, 0)
        blobs = [b"\xff\xd8x"] * 1000
        for group in suite.LIMITS:
            models, decode = suite.model_setup(group, blobs, True, {})
            for name, (model, graphs, _) in models.items():
                for key, task in suite.tests(name):
                    if task["kind"] == "http" and task["stage"] != "peak":
                        continue
                    c = suite.configurations()[name]
                    d, o = suite.measure(model, c, graphs, decode, blobs, task, None, time.monotonic() + 10)
                    state = dict(mode="rehearsal")
                    r = dict(state=state, task=task, key=key, runtime=dict(device="mock"), observed=o, data=d, config=c)
                    focus.validate_record(r, key, task, state, suite)
                    with self.assertRaises(ValueError):
                        focus.validate_record(dict(r, config=dict(c, service="different")), key, task, state, suite)

    def test_stream_proof(self):
        sizes = [1, 4, 3, 4]
        stats = dict(workers=2, minimum=dict(det=None, pose=4), extra_scratch_bytes=331776,
                     jobs=dict(det={"1": 1, "3": 1, "4": 2}, pose={"1": 1, "3": 1, "4": 4}))
        judge.check_workers(stats, sizes, 2)
        judge.check_workers(None, sizes, 1)
        wrong = deepcopy(stats)
        wrong["jobs"]["pose"]["4"] = 2
        for value, count in ((stats, 1), (wrong, 2), (dict(stats, extra_scratch_bytes=0), 2)):
            with self.assertRaises(ValueError):
                judge.check_workers(value, sizes, count)

    def test_provider_proof(self):
        cases = suite.configurations()
        cuda = {k: dict(use_tf32=True) for k in ("det", "pose")}
        judge.check_provider(cuda, cases["tf"])
        with self.assertRaises(ValueError):
            judge.check_provider(cuda, cases["control"])
        for key in ("levels-zero", "ranked-zero"):
            conf = cases[key]
            data = {stage: dict(use_tf32=False, trt_fp16_enable=True, cast_first_sha256="f"*64,
                                trt_builder_optimization_level=0, trt_profile={
                                    level: f"pixels:{size}x{dims}" for level, size in (
                                        ("min", 1), ("opt", conf["optimum"]), ("max", 4))})
                    for stage, dims in (("det", "640x640x3"), ("pose", "384x288x3"))}
            judge.check_provider(data, conf)
            for invalid in (True, 1, 3, False):
                bad = deepcopy(data)
                bad["pose"]["trt_builder_optimization_level"] = invalid
                with self.assertRaises(ValueError):
                    judge.check_provider(bad, conf)

    def test_dispatch(self):
        model = Mock()
        with (patch.object(ort_service, "load_model", return_value=(model, len)) as load,
              patch.object(ort_service, "create_app") as create):
            for backend, name in finish_runtime.SERVICES.items():
                size = str(suite.configurations()[name]["maximum"])
                with self.assertRaises(ValueError):
                    ort_service.build_app(dict(ORT_BACKEND=backend, BATCH_SIZE="1"))
                ort_service.build_app(dict(ORT_BACKEND=backend, BATCH_SIZE=size))
                self.assertEqual(load.call_args.args[0:2], (backend, int(size)))
                self.assertIs(create.call_args.args[0], model)

    @unittest.skipUnless(importlib.util.find_spec("onnxruntime"), "ONNX 환경에서 실행")
    def test_flags_for_each_model(self):
        import onnx_bench
        samples = list(range(4))
        factory = finish_runtime.Factory(samples)
        with patch.object(onnx_bench, "prepare", return_value=(Mock(), {})) as prepare:
            for name in ("tf", "control", "levels-zero", "ranked-zero"):
                item = suite.configurations()[name]
                factory.prepare(name)
                self.assertEqual(prepare.call_args.args[0], item["backend"])
                self.assertEqual(prepare.call_args.args[2], (1, 2, 3, 4))
                options = prepare.call_args.kwargs
                self.assertIs(options["use_tf32"], item["tf32"])
                self.assertEqual(options["trt_builder_optimization_level"], item["optimization_level"])
                self.assertEqual(options["capture_levels"], item["capture"])


if __name__ == "__main__":
    unittest.main()
