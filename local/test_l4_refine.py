"""실제 GPU 없이 후보 구성, 선택적 재추론 계수 및 엔진 측정 근거를 검사한다."""
from copy import deepcopy
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest

import l4_focus as focus
import l4_refine as suite
import l4_refine_report as judge


class TestRefine(unittest.TestCase):
    def test_disjoint_plan_and_width(self):
        cases = suite.configurations()
        self.assertEqual({c["group"] for c in cases.values()}, set(suite.LIMITS))
        self.assertEqual(len(suite.tasks()), sum(len(list(suite.tests(n))) for n in cases))
        self.assertTrue({4, 8, 16}.issubset({c["maximum"] for c in cases.values()}))
        for key, c in cases.items():
            tasks = list(suite.tests(key))
            self.assertEqual([t["n"] for _, t in tasks if t["kind"] == "validation"], [1000])
            for _, task in tasks:
                self.assertEqual(task["batch"], c["maximum"])
                if task["kind"] == "transition":
                    stage = [(t["stage"], t["rps"]) for _, t in tasks
                             if t.get("policy") == task["policy"] and t["kind"] == "http"]
                    self.assertEqual(stage, list(suite.plan.RATES))
        manifest = dict(suite="refine", onnx=True, count=1000)
        self.assertNotEqual(suite.identity(manifest, True), suite.identity(manifest, False))
        with self.assertRaises(ValueError):
            focus.identity(manifest, True)
        with self.assertRaises(ValueError):
            suite.identity(dict(manifest, suite="focus"), False)

    def test_mock_all_policies(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
        self.addCleanup(sys.path.pop, 0)
        blobs = [b"\xff\xd8x"] * 1000
        for group in suite.LIMITS:
            models, decode = suite.model_setup(group, blobs, True, {})
            for name, (model, graphs, _) in models.items():
                for key, task in suite.tests(name):
                    if task["kind"] == "http" and task["stage"] != "low":
                        continue
                    c = suite.configurations()[name]
                    data, obs = suite.measure(model, c, graphs, decode, blobs, task, None, time.monotonic() + 10)
                    state = dict(mode="rehearsal")
                    record = dict(state=state, key=key, config=c, task=task, observed=obs, data=data,
                                  runtime=dict(device="mock"))
                    focus.validate_record(record, key, task, state, suite)
                    record["config"] = dict(c, rule="invalid")
                    with self.assertRaises(ValueError):
                        focus.validate_record(record, key, task, state, suite)

    def test_reference_telemetry(self):
        class Fake:
            fixed_detector = SimpleNamespace()

            def __call__(self, images):
                self.fixed_detector.read_bytes += 36 * len(images)
                self.output_bytes["pose"] += len(images) * 133 * 3 * 4
                return images
        reference = suite.Reference(Fake())
        self.assertEqual(reference.execution([])["images"], 0)
        reference([1, 2])
        reference([3])
        self.assertEqual(reference.execution([1, 2])["images"], 3)
        with self.assertRaises(RuntimeError):
            reference.execution([1, 1, 1])
        reference.model.fixed_detector.read_bytes += 1
        with self.assertRaises(RuntimeError):
            reference.execution([2, 1])
        reference.reset_counters()
        reference.execution([])

    def test_stage_width_replay_and_transfer(self):
        c = suite.configurations()["large"]
        self.assertEqual(suite.captures(c), (1, 2, 3, 4, 8, 16))
        runtime = dict(tensorrt="10.4.0")
        p = dict(tf32=False, int8=False, dedicated_stream=True, runtime=runtime, input_dtype="uint8",
                 output_dtype="float32", formats=dict(fp16_conv_io=15), cache_hit=False, engine_reused=False,
                 options=dict(maximum=16, optimum=16, precision="fp16", optimization_level=0),
                 captured_batches=list(suite.captures(c)), context_count=7, engine_sha256="a" * 64,
                 engine_bytes=10, graph_sha256=judge.selective.SOURCE["det"],
                 summary_bytes=36, raw_bytes_per_image=judge.DET_BYTES)
        sizes = [5, 8, 16]
        actual = dict(batches={"5": 1, "8": 1, "16": 1}, images=29, graph_replays={"8": 1, "16": 1},
                      dense_images=1, read_bytes=29 * 36 + judge.DET_BYTES, input_bytes=29 * judge.PIXELS["det"])
        judge.check_stage("det", p, actual, c, sizes, runtime)
        for bad in (dict(graph_replays=actual["batches"]), dict(images=30), dict(read_bytes=29 * 36),
                    dict(input_bytes=1), dict(batches={"05": 1, "8": 1, "16": 1})):
            with self.assertRaises(ValueError):
                judge.check_stage("det", p, {**actual, **bad}, c, sizes, runtime)
        with self.assertRaises(ValueError):
            judge.check_stage("det", dict(p, selective={}), actual, c, sizes, runtime)

    def test_retry_reference_and_failed_counts(self):
        c = suite.configurations()["paired"]
        calls = dict(batches=2, received=6, detected=6, first=6, completed=6, selected=3, repeated=3,
                     retry_batches=2, replaced=3, failed_batches=0)
        dist = {"4": 1, "2": 1}
        retry = {"2": 1, "1": 1}
        stats = dict(calls=calls, reasons=dict(pose_weak=3), rule=c["rule"], retry_batch=2,
                     batches=dict(det=dist, pose=dist, retry=retry), selected_fraction=.5, retry_fraction=.5)
        actual = dict(fallback=stats, reference=dict(images=3, batches=retry, detector_bytes=108, dense_images=0,
                                                   pose_bytes=3 * 133 * 12))
        layer = dict(use_tf32=False, io_binding=True, dedicated_stream=True, warmup_batches=[1, 2, 3, 4],
                     convolutions={"CUDAExecutionProvider": 20})
        placement = dict(reference=dict(det=dict(layer, summary_bytes=36, per_image=True, ranked_sha256="a" * 64),
                                        pose=layer))
        judge.check_fallback(c, [2, 4], actual, placement)
        for k in ("repeated", "selected", "failed_batches", "batches", "received", "detected"):
            bad = deepcopy(actual)
            bad["fallback"]["calls"][k] += 1
            with self.assertRaises(ValueError):
                judge.check_fallback(c, [2, 4], bad, placement)
        with self.assertRaises(ValueError):
            judge.check_fallback(c, [2, 4], actual, dict(reference=dict(det=layer)))
        placement["reference"]["pose"]["use_tf32"] = True
        with self.assertRaises(ValueError):
            judge.check_fallback(c, [2, 4], actual, placement)


if __name__ == "__main__":
    unittest.main()
