"""실제 L4와 독립적인 재검사 계획, 위험 신호, 실행 증거 회귀 검사."""
from copy import deepcopy
from importlib.util import find_spec
from itertools import product
import json
import os
from unittest.mock import patch
import unittest

import fleet_trials
import l4_bundle as bundle
import l4_finish
import l4_peaks as suite
import l4_peaks_report as judge
import peak_explore
import peak_policy as policy
import test_peak_runtime as mocks


class PlanTest(unittest.TestCase):
    def test_plan(self):
        tasks = suite.tasks()
        self.assertEqual(len(tasks), 106)
        self.assertEqual(len(fleet_trials.groups(tasks)), 14)
        self.assertEqual(fleet_trials.protocol("peaks"), (suite, judge.check_evidence))
        self.assertEqual(set(suite.LIMITS), set(suite.PRIMARY))
        self.assertFalse(suite.USE_ONNX)
        self.assertFalse(set(bundle.PEAKS) & set(bundle.ONNX))
        self.assertLess(set(bundle.PEAKS), set(bundle.ENDURANCE))
        models, _ = suite.model_setup(*suite.PRIMARY, [], True, {})
        self.assertEqual(list(models), list(suite.configurations()))
        original = {(t["kind"], t.get("stage")): t for _, t in l4_finish.tests("serial")}
        for name in models:
            for key, task in suite.tests(name):
                self.assertEqual(task, tasks[key])
                for field, value in original[task["kind"], task.get("stage")].items():
                    if field not in ("name", "policy"):
                        self.assertEqual(task[field], value)
                if task["kind"] == "validation":
                    self.assertEqual(task["n"], 1000)
                else:
                    settings = task["policy"]
                    self.assertTrue(settings["prefetch"])
                    self.assertFalse(settings["two_stage"])
                    self.assertEqual(settings["overload_wait_ms"], 8 if "-short" in key else 0)
                    self.assertEqual(settings["queue"], 0 if "-short" in key else 3 if "-buffer" in key else 1)

    def test_identity(self):
        manifest = dict(suite=suite.SUITE, count=1000, onnx=False)
        self.assertNotEqual(suite.identity(manifest, False), suite.identity(manifest, True))
        for change in (dict(suite="finish"), dict(count=999), dict(onnx=True)):
            with self.assertRaises(ValueError):
                suite.identity(dict(manifest, **change), False)
        with patch.dict(os.environ, NVIDIA_TF32_OVERRIDE="1"), self.assertRaises(RuntimeError):
            suite.model_setup(*suite.PRIMARY, [], False, {})
        with self.assertRaises(ValueError):
            suite.model_setup("unknown", [], True, {})

    def test_thresholds(self):
        for p, x, z, a, b in product((.30, .35, .3501, .50, .5001), (1.74, 1.75), (0, 12.5),
                                     (0, .21875, .875), (0, 12.5)):
            row = [p, .8, .6, x, z, a, b, a, b]
            expect = peak_explore.flags(p, x, z, a, b)
            for rule, target in zip(("low", "margin", "guard"), ("05", "10", "15"), strict=True):
                self.assertEqual(policy.decision(rule, row), expect["target_" + target])
            self.assertFalse(policy.decision("off", row))
        row = [.9, .8, .3, 0, 0, 0, 0, 0, 0]
        for bad in (row[:-1], [float("nan"), *row[1:]], [True, *row[1:]],
                    [*row[:-1], -1], [.3, .6, .61, *row[3:]]):
            with self.assertRaises(ValueError):
                policy.decision("off", bad)
        with self.assertRaises(ValueError):
            policy.decision("absent", row)

    @unittest.skipUnless(find_spec("numpy"), "NumPy 환경에서 실행한다.")
    def test_observation_scopes(self):
        import numpy as np
        signals = {key: np.zeros(2) for key in policy.SIGNALS}
        scores = np.tile(np.arange(133) / 132., (2, 1))
        det = np.array([[.9, .8], [.6, .3]])
        with policy.observe() as outer:
            policy.select("off", scores, det, signals)
            with policy.observe() as inner:
                policy.select("guard", scores[:, ::-1], det, signals)
            self.assertEqual(outer, inner)
            self.assertAlmostEqual(outer[0][0], .1)
        policy.select("margin", scores, det, signals)
        self.assertEqual(len(outer), 2)
        for invalid in (dict(signals, wrong=np.zeros(2)), dict(signals, near_xy=np.zeros(3)),
                        dict(signals, mid_z=np.full(2, float("inf")))):
            with self.assertRaises(ValueError):
                policy.select("off", scores, det, invalid)
        scores[1, 51] = np.nan
        with self.assertRaises(ValueError):
            policy.select("off", scores, det, signals)

    @unittest.skipUnless(find_spec("numpy"), "NumPy 환경에서 실행한다.")
    def test_observed_counts(self):
        import numpy as np
        import peak_runtime
        fast, slow, place = mocks._prepare()
        images = [np.full((2, 3, 3), i, np.uint8) for i in range(7)]
        runtime = dict(torch="2.1.2+cu121", cuda="12.1", tf32_override="0", cudnn=8902,
                       architecture="x86_64", device="NVIDIA L4")
        for name, config in suite.configurations().items():
            model = peak_runtime.Engine(fast, slow, config["rule"])
            with policy.observe() as features:
                model(images[:4])
                model(images[4:])
            observed = dict(placement=place, startup_s=1., peak_allocated_mib=256.,
                            execution=model.execution([4, 3]))
            task = dict(suite.tasks()["final-" + name + "-b4"], n=7)
            rec = dict(runtime=runtime, config=config, task=task, observed=observed, data=dict(features=features))
            judge.check_evidence(json.loads(json.dumps(rec)))
            for path in (("observed", "startup_s"), ("runtime", "tf32_override"), ("data", "features"),
                         ("observed", "execution", "completed")):
                wrong = deepcopy(rec)
                node = wrong
                for k in path[:-1]:
                    node = node[k]
                node[path[-1]] = [] if path[0] == "data" else 0
                with self.assertRaises(ValueError):
                    judge.check_evidence(wrong)
            http = dict(suite.tasks()["http-" + name + "-main-peak"])
            data = dict(sent=8, planned=8, records=[[i, 200] for i in range(7)] + [[7, 503]],
                        batches={"4": 1, "3": 1}, request_batches=[4]*4 + [3]*3 + [0],
                        ready_s=.1, expired=False, schedule_ok=True, admission_ms=0)
            judge.check_evidence(dict(rec, task=http, data=data))
            with self.assertRaises(ValueError):
                judge.check_evidence(dict(rec, task=http, data=dict(data, features=features)))


if __name__ == "__main__":
    unittest.main()
