"""정답 좌표를 담지 않는 모의 서버로 병렬 배치 제한과 시간 계측을 함께 검증한다."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch
import unittest

import fleet_trials
import flow_runtime
import l4_bundle as bundle
import l4_flow as suite
import l4_flow_report as judge
import l4_kernels_report as kernels

if not (Path(__file__).resolve().parents[1] / "inference").as_posix() in sys.path:
    sys.path.append(str(Path(__file__).resolve().parents[1] / "inference"))
import l4_http
from server import Batcher


class Model:
    @staticmethod
    def detect_people(images, mark):
        mark("det_prepare")
        time.sleep(.002)
        mark("det_forward")
        mark("pick_boxes")
        return list(images)

    @staticmethod
    def estimate_poses(images, mark):
        mark("pose_prepare")
        time.sleep(.001)
        mark("pose_forward")
        output = [([[n, 0]] * 133, [[n, 0, 1]] * 133) for n in images]
        mark("coordinates")
        return output

    def __call__(self, images, mark):
        return self.estimate_poses(self.detect_people(images, mark), mark)


class PlanTests(unittest.TestCase):
    def test_all_policies_are_measurable(self):
        tasks = suite.tasks()
        self.assertEqual(len(tasks), 131)
        self.assertEqual(len(fleet_trials.groups(tasks)), 18)
        self.assertEqual(fleet_trials.protocol("flow"), (suite, judge.check_evidence))
        self.assertTrue(set(bundle.KERNELS) < set(bundle.FLOW) < set(bundle.ENDURANCE))
        self.assertEqual(set(suite.LIMITS), {c["group"] for c in suite.configurations().values()})
        for name, config in suite.configurations().items():
            self.assertEqual(flow_runtime.SERVICES[config["service"]], name)
            self.assertEqual((config["det_scope"], config["optimization_level"]),
                             ("logits", 1) if name == "flow-four" else ("head", 0))
            self.assertEqual(config["maximum"], config["optimum"])
            self.assertEqual(list(suite.model_setup(config["group"], [], True, {})[0]), [name])
            for suffix, policy in flow_runtime.policies(name):
                transition = tasks["transition-" + name + "-" + suffix]
                self.assertEqual(transition["policy"], policy)
                self.assertEqual(transition["batch"], config["maximum"])
                for stage, rate in suite.plan.RATES:
                    task = tasks["http-" + name + "-" + suffix + "-" + stage]
                    self.assertEqual((task["policy"], task["rps"], task["seconds"]),
                                     (policy, rate, suite.previous.SECONDS[stage]))

    def test_environments(self):
        manifest = dict(suite=suite.SUITE, count=1000, onnx=True)
        self.assertNotEqual(suite.identity(manifest, False), suite.identity(manifest, True))
        for change in (dict(suite="kernels"), dict(count=999), dict(onnx=False)):
            with self.assertRaises(ValueError):
                suite.identity(dict(manifest, **change), False)
        with patch.dict(os.environ, NVIDIA_TF32_OVERRIDE="1"), self.assertRaises(RuntimeError):
            suite.model_setup("trt-flow-four", [], False, {})
        with self.assertRaises(ValueError):
            suite.model_setup("invalid", [], False, {})

    def test_queue_cap(self):
        model = Model()
        for n in (0, 1, 2, 3):
            self.assertEqual(Batcher(model, batch_size=4, pending_batches=n).capacity, (1+n)*4)
        for n in (False, True, 0., -1, 4):
            with self.assertRaises(ValueError):
                Batcher(model, pending_batches=n)
        for n in (0, 3):
            with self.assertRaises(ValueError):
                Batcher(model, detect=model, pending_batches=n)
        for n, wait in ((1, 8), (2, 0)):
            b = Batcher(model, detect=model, pending_batches=n, overload_wait_ms=wait)
            self.assertEqual(b.capacity, 4 * (1 + n))
        for n, adaptive in ((1, False), (2, True)):
            with self.assertRaises(ValueError):
                Batcher(model, detect=model, pending_batches=n, overload_wait_ms=8, adaptive_wait=adaptive)


class StageTests(unittest.IsolatedAsyncioTestCase):
    async def test_duration_and_aggregation(self):
        for suffix, policy in flow_runtime.policies("flow-four"):
            with self.subTest(policy=suffix):
                task = dict(suite.tasks()["http-flow-four-" + suffix + "-peak"], rps=36, seconds=1)
                data = await l4_http.run_stage(Model(), lambda b: b[-1],
                    [b"\xff\xd8" + bytes([n]) for n in range(3)], rps=task["rps"], seconds=task["seconds"],
                    **policy, deadline=time.monotonic()+7, trace_steps=True, trace_batches=True)
                raw = json.loads(json.dumps(data))
                self.assertTrue(raw["schedule_ok"])
                self.assertEqual(raw["sent"], 36)
                self.assertEqual(len(raw["arrival_us"]), 36)
                self.assertEqual(list(raw["step_times"]["model"].keys()) == ["model"], suffix == "main")
                kernels.check_batches(raw, 4)
                judge.check_times(task, raw)
                self.assertEqual(sum(row[1] == 200 for row in raw["records"]), 36)
                for path in (("arrival_us", 0), ("max_send_lag_ms",), ("step_times", "http", "200", "count"),
                             ("step_times", "http", "200", "operations", "decode", "max_ms")):
                    tampered = deepcopy(raw)
                    node = tampered
                    for key in path[:-1]:
                        node = node[key]
                    node[path[-1]] = -1
                    with self.assertRaises(ValueError):
                        judge.check_times(task, tampered)


if __name__ == "__main__":
    unittest.main()
