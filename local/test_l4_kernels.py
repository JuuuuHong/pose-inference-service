"""다른 후보의 프로파일이나 빌더 수준으로 집계할 수 없도록 대조한다."""
from copy import deepcopy
import os
from unittest.mock import patch
import unittest

import fleet_trials
import kernel_runtime
import l4_batch_errors
import l4_bundle as bundle
import l4_kernels as suite
import l4_kernels_report as judge
import l4_mixed
import trt_accuracy


def fixture(name):
    config = suite.configurations()[name]
    runtime = dict(torch="2.5.1+cu124", cuda="12.4", onnxruntime="1.20.2", tensorrt="10.4.0",
                   tf32_override="0", architecture="x86_64", device="NVIDIA L4")
    parts = {}
    for stage in ("det", "pose"):
        level, size, opt = config["optimization_level"], config["maximum"], config["optimum"]
        scope = config[stage + "_scope"]
        data = dict(options=dict(optimization_level=level, maximum=size, optimum=opt, workspace_mib=1024),
                    runtime=dict(runtime, gpu=runtime["device"], onnx="1.17.0"),
                    inspected_batch=opt, engine_reused=False,
                    profile=[[n, *trt_accuracy.base.INPUT[stage]] for n in (1, opt, size)])
        if scope:
            data["selective"] = dict(policy_sha256=trt_accuracy.policy_sha256(scope),
                                     receipt=dict(optimization_level=level))
        parts[stage] = data
    return config, runtime, parts


class PlanTest(unittest.TestCase):
    def test_grid(self):
        configs, tasks = suite.configurations(), suite.tasks()
        self.assertEqual(len(configs), 8)
        self.assertEqual(len(suite.LIMITS), len(configs))
        self.assertEqual(len(tasks), 92)
        self.assertEqual(len(fleet_trials.groups(tasks)), 12)
        self.assertEqual(fleet_trials.protocol("kernels"), (suite, judge.check_evidence))
        self.assertEqual(set(suite.LIMITS), {c["group"] for c in configs.values()})
        self.assertFalse(set(configs).intersection(l4_mixed.configurations()))
        for name, c in configs.items():
            self.assertEqual(kernel_runtime.SERVICES[c["service"]], name)
            self.assertEqual(c["maximum"] % c["optimum"], 0)
            models, _ = suite.model_setup(c["group"], [], True, {})
            self.assertEqual(list(models), [name])
            for key, t in suite.tests(name):
                self.assertEqual(tasks[key], t)
                self.assertEqual(t["batch"], c["maximum"])
                if t["kind"] == "http":
                    self.assertEqual(t["seconds"], suite.previous.SECONDS[t["stage"]])
        self.assertTrue(set(bundle.KERNELS) < set(bundle.ENDURANCE))
        self.assertTrue({"kernel_runtime.py", "l4_kernels.py"} <= set(bundle.KERNELS))

    def test_provenance(self):
        for name in suite.configurations():
            judge.check_builder(*fixture(name))
        config, runtime, parts = fixture("search-small")
        for path, value in ((("options", "optimization_level"), True), (("options", "optimum"), True),
                            (("inspected_batch",), True), (("options", "maximum"), 8),
                            (("selective", "receipt", "optimization_level"), 2),
                            (("selective", "policy_sha256"), "a"*64), (("runtime", "cuda"), "12.3"),
                            (("engine_reused",), True), (("profile", 0, 0), True)):
            altered = deepcopy(parts)
            slot = altered["det"]
            for key in path[:-1]:
                slot = slot[key]
            slot[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                judge.check_builder(config, runtime, altered)

    def test_batch_trace(self):
        data = dict(batches={"1": 1, "2": 1}, records=[[i, code] for i, code in enumerate((200,503,200,200))],
                    planned=4, request_batches=[1, 0, 2, 2])
        judge.check_batches(data, 4)
        for sizes in ([1, 0, 2], [1, 0, 2, 0], [1, 1, 2, 2], [True, 0, 2, 2], [0, 1, 2, 2]):
            with self.assertRaises(ValueError):
                judge.check_batches(dict(data, request_batches=sizes), 4)

    def test_compare_to_full_batch(self):
        xy, xyz = [[0., 0.]] * 133, [[0., 0., 0.]] * 133
        bad = [[4., 0.]] * 133
        answers = [dict(k2=xy, k3=xyz)] * 2
        tol = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25.)
        data = dict(records=[[0, 200, 2, xy, xyz], [1, 200, 3, xy, xyz], [0, 200, 5, bad, xyz],
                             [1, 200, 8, None, None], [0, 503, 1, None, None]],
                    request_batches=[2, 2, 1, 1, 0], planned=5)
        stats = l4_batch_errors.summarize(data, [(3.5, 25.), (4., 5.)], answers, tol)
        self.assertEqual(stats["failed_by_status"], {"503": 1})
        self.assertEqual(stats["judged_by_batch"]["1"], dict(both_correct=0, recovered=0,
                                                             new_wrong=1, both_wrong=1))
        self.assertEqual(stats["judged_by_batch"]["2"], dict(both_correct=1, recovered=1,
                                                             new_wrong=0, both_wrong=0))
        with self.assertRaises(ValueError):
            l4_batch_errors.summarize(dict(data, planned=6), [(0., 0.)] * 2, answers, tol)

    def test_group_and_identity(self):
        manifest = dict(suite=suite.SUITE, onnx=True, count=1000)
        self.assertNotEqual(suite.identity(manifest, True), suite.identity(manifest, False))
        with self.assertRaises(ValueError):
            suite.identity(dict(manifest, suite="mixed"), False)
        with self.assertRaises(ValueError):
            suite.model_setup("trt-absent", [], True, {})
        with patch.dict(os.environ, NVIDIA_TF32_OVERRIDE="1"), self.assertRaises(RuntimeError):
            suite.model_setup("trt-search-one", [], False, {})


if __name__ == "__main__":
    unittest.main()
