"""측정·서비스의 동일 경로와 평시 및 혼잡 시의 독립적인 전수 검사 계획을 검증한다."""
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch, Mock

import dual_runtime as runtime
import fleet_trials
import l4_dual as suite
import l4_dual_report as judge
import l4_routed
import request_rate
import dual_engine
from test_dual_engine import Model, Image

sys.path.append(str(Path(__file__).resolve().parents[1] / "inference"))
from server import create_app


class DualPlanTests(unittest.TestCase):
    def test_real_http_separates_warmup_from_service(self):
        # 측정 코드와 동일한 스레드, 실제 HTTP, 지연이 있는 모의 모델로 두 경로를 연속 검사한다.
        class TestModel(Model):
            def estimate_poses(self, rows, mark=None):
                time.sleep(.035)
                pairs = super().estimate_poses(rows, mark)
                return [([[i, 1.]] * 133, [[i, 1., 2.]] * 133) for _, i in pairs]

        profile = "dual-head"
        config = runtime.profiles()[profile]
        cuda = Mock()
        cuda.max_memory_allocated.return_value = 1024 * 1024
        for label in ("main", "split"):
            model = dual_engine.Engine(TestModel("normal"), TestModel("busy"))
            task = dict(name=profile, kind="http", policy=dict(runtime.policies(profile))[label],
                        stage="peak", batch=4, rps=220, seconds=1, offset=0)
            blobs = [bytes((255, 216, i)) for i in range(8)]
            data, obs = suite.measure(model, config, {}, lambda b: Image(b[-1]), blobs, task, cuda,
                                      time.monotonic() + 7)
            routes = obs["execution"]["routes"]
            self.assertEqual(routes["arrivals"], 220)
            self.assertGreaterEqual(routes["entered"], 1)
            self.assertGreater(routes["modes"]["busy"]["images"], 0)
            self.assertEqual({row[1] for row in data["records"]}, {200, 503})
            served = [i for i, status, *_ in data["records"] if status == 200]
            self.assertEqual(sum(d["images"] for d in routes["modes"].values()), len(served))
            for i, status, ms, xy, xyz in data["records"]:
                if status == 200:
                    self.assertEqual((xy[0], xyz[-1]), ([i, 1.], [i, 1., 2.]))
            self.assertTrue(data["schedule_ok"])

    def test_workload(self):
        self.assertEqual(fleet_trials.protocol("dual"), (suite, judge.check_evidence))
        manifest = dict(suite="dual", count=1000, onnx=True)
        self.assertNotEqual(suite.identity(manifest, True), suite.identity(manifest, False))
        for key, value in (("suite", "routed"), ("count", 999), ("onnx", 1)):
            with self.assertRaises(ValueError):
                suite.identity(dict(manifest, **{key: value}), True)
        tasks = suite.tasks()
        groups = fleet_trials.groups(tasks)
        self.assertEqual((len(tasks), len(groups)), (76, 10))
        for name, (http, ordinary, screens) in groups.items():
            busy, = screens
            self.assertEqual(tasks[ordinary]["n"], 1000)
            self.assertEqual(tasks[busy]["n"], 1000)
            task = tasks[http["transition"]]
            profile, policy = task["name"], task["policy"]
            self.assertTrue(all(tasks[k]["policy"] == policy for k in http.values()))
            self.assertFalse(policy["prefetch"])
            self.assertEqual(dict(runtime.policies(profile))[name.removeprefix(profile + "-")], policy)
            config = suite.configurations()[profile]
            normal, peak = config["normal"], config["busy"]
            for step in ("det", "pose"):
                self.assertEqual(normal[step + "_precision"], "fp32")
                self.assertIsNone(normal[step + "_scope"])
                self.assertIsNotNone(peak[step + "_scope"])
            self.assertEqual((normal["maximum"], peak["maximum"]), (4, 4))
            self.assertIn(profile, suite.model_setup(config["group"], [], True, {})[0])
            create_app(lambda x: x, len, batch_size=policy["batch"], pending_batches=policy["queue"],
                       adaptive_wait=True, wait_ms=2, admission_ms=0, overload_wait_ms=policy["overload_wait_ms"],
                       overload_window_ms=100, on_arrival=lambda now: None,
                       detect=(lambda x: x) if policy["two_stage"] else None)

    def test_screen(self):
        config = runtime.profiles()["dual-head"]
        model = Mock()
        with patch.object(suite.focus, "measure", side_effect=lambda *a, **k: a[0]):
            direct, screen, network = [suite.measure(model, config, {}, len, [], dict(kind=k), object(), 5)
                                       for k in ("validation", "screen", "http")]
            self.assertIs(direct, model)
            self.assertIs(network, model)
            self.assertIsInstance(screen, l4_routed.Busy)
            screen.reset_counters()
            model.reset_counters.assert_called_once()
            self.assertEqual(model.on_arrival.call_count, request_rate.ENTER_COUNT)
            self.assertIs(suite.measure(model, config, {}, len, [], dict(kind="screen"), None, 5), model)

    def test_experiment_forbids_tf32(self):
        with patch.dict(suite.os.environ, {"NVIDIA_TF32_OVERRIDE": "1"}):
            with self.assertRaises(RuntimeError):
                suite.model_setup(runtime.TRT, [], False, {})
        with self.assertRaises(ValueError):
            suite.model_setup("wrong", [], True, {})


if __name__ == "__main__":
    unittest.main()
