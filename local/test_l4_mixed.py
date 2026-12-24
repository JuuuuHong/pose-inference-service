"""환경 격리, 후보 간 사진 일치, 실행 기록 불일치와 HTTP 구성을 검증한다."""
from copy import deepcopy
import json
import os
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import l4_bundle as bundle
import l4_finish
import l4_mixed as suite
import l4_mixed_report as judge
import mixed_runtime
import ort_service
import torch_math
import trt_accuracy


class PlanTest(unittest.TestCase):
    def test_plan(self):
        cases = suite.configurations()
        self.assertEqual(set(suite.PRIMARY), set(torch_math.profiles()))
        self.assertEqual(set(suite.LIMITS), {c["group"] for c in cases.values()})
        self.assertEqual(set(suite.TF32_GROUPS), {n for n, c in cases.items() if c.get("tf32")})
        self.assertTrue(set(mixed_runtime.SERVICES) <= ort_service.SUPPORTED)
        self.assertEqual(cases, json.loads(json.dumps(cases)))
        self.assertEqual(len(suite.tasks()), 94)
        self.assertEqual(len(cases) + len(suite.SPLIT), 12)
        self.assertEqual(sum(len(list(suite.tests(n))) for n in cases), len(suite.tasks()))
        self.assertTrue(set(bundle.FINISH) < set(bundle.MIXED))
        state = dict(suite="mixed", onnx=True, count=1000)
        self.assertNotEqual(suite.identity(state, False), suite.identity(state, True))
        with self.assertRaises(ValueError):
            suite.identity(dict(state, suite="finish"), False)
        base = list(l4_finish.tests("serial"))
        for name, config in cases.items():
            tasks = list(suite.tests(name))
            self.assertEqual([t["n"] for _, t in tasks if t["kind"] == "validation"], [1000])
            for _, row in tasks[1:]:
                match = next(item for _, item in base if item["kind"] == row["kind"]
                             and item.get("stage") == row.get("stage"))
                self.assertEqual({k: v for k, v in row.items() if k not in ("name", "policy")},
                                 {k: v for k, v in match.items() if k not in ("name", "policy")})
                self.assertIs(row["policy"]["prefetch"], name in suite.PRIMARY)
                self.assertEqual(row["policy"]["queue"], 1)
                if row["policy"]["two_stage"]:
                    self.assertIn(name, suite.SPLIT)
            if name not in suite.PRIMARY:
                self.assertEqual(mixed_runtime.SERVICES[config["service"]], name)
                for stage in ("det", "pose"):
                    self.assertIn(config[stage + "_scope"], trt_accuracy.SCOPES[stage])

    def test_rehearsal(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
        self.addCleanup(sys.path.pop, 0)
        blobs = [b"\xff\xd8x"] * 1000
        for group in suite.LIMITS:
            models, decode = suite.model_setup(group, blobs, True, {})
            for name, (model, graphs, _) in models.items():
                for key, task in suite.tests(name):
                    if task["kind"] != "transition":
                        continue
                    d, o = suite.measure(model, suite.configurations()[name], graphs, decode, blobs,
                                         task, None, time.monotonic() + 10)
                    self.assertEqual(d, {"checked": 3})
                    self.assertFalse(o)

    def test_wrong_environment_precedes_imports(self):
        for group in suite.LIMITS:
            override = "0" if group in suite.TF32_GROUPS else "1"
            with patch.dict(os.environ, NVIDIA_TF32_OVERRIDE=override), self.assertRaises(RuntimeError):
                suite.model_setup(group, [], False, {})
        with self.assertRaises(ValueError):
            suite.model_setup("missing", [], False, {})

    def test_wrong_tensor_policy(self):
        name = "stem-det"
        task = next(suite.tests(name))[1]
        config = suite.configurations()[name]
        fast = {k: dict(selective=dict(policy_sha256=trt_accuracy.policy_sha256(config[k + "_scope"])))
                for k in ("det", "pose")}
        record = dict(data={}, task=task, config=config, observed=dict(placement=dict(fast=fast)),
                      runtime=dict(tf32_override="0", torch="2.5.1+cu124", cuda="12.4",
                                   tensorrt="10.4.0", onnxruntime="1.20.2"))
        with patch.object(judge.refine, "check_evidence") as check:
            judge.check_evidence(record)
            check.assert_called_once_with(record)
            for stage in ("det", "pose"):
                altered = deepcopy(record)
                altered["observed"]["placement"]["fast"][stage]["selective"]["policy_sha256"] = "0" * 64
                with self.assertRaises(ValueError):
                    judge.check_evidence(altered)

    def test_mixed_service(self):
        for backend in mixed_runtime.SERVICES:
            env = dict(ORT_BACKEND=backend, BATCH_SIZE="4")
            ort_service.configure_math(env)
            self.assertEqual(env["NVIDIA_TF32_OVERRIDE"], "0")
            with patch.object(ort_service, "load_model", return_value=(object(), len)) as load, \
                    patch.object(ort_service, "create_app"):
                ort_service.build_app(env)
                load.assert_called_once_with(backend, 4, 2)
                with self.assertRaises(ValueError):
                    ort_service.build_app(dict(env, BATCH_SIZE="3"))


if __name__ == "__main__":
    unittest.main()
