"""실제 HTTP에서 수요별 접수 한도, 혼잡 판단, 원본 집계와 재설정을 확인한다."""
from copy import deepcopy
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import Mock, patch

sys.path.append(str(Path(__file__).resolve().parents[1] / "inference"))
import dual_evidence
import dual_service
import fleet_trials
import l4_surge as study
import l4_surge_report as report
import surge_runtime as runtime
from test_dual_engine import Image, Model


class SlowModel(Model):
    def estimate_poses(self, rows, mark=None):
        time.sleep(.035)
        return [([[i, 1.]] * 133, [[i, 1., 2.]] * 133) for _, i in super().estimate_poses(rows, mark)]


def make_engine(factory=Model):
    return runtime.Engine(factory("normal"), factory("busy"))


class SurgeTests(unittest.TestCase):
    def test_fixed_and_dynamic_contract(self):
        self.assertEqual(fleet_trials.protocol("surge"), (study, report.check_evidence))
        self.assertEqual(len(study.tasks()), 69)
        self.assertEqual(len(fleet_trials.groups(study.tasks())), 9)
        self.assertEqual(study.model_setup(runtime.TRT, [], True, {})[0].keys(), runtime.BUSY.keys())
        for profile, c in study.configurations().items():
            self.assertEqual((c["normal"]["det_precision"], c["normal"]["pose_precision"]), ("fp32", "fp32"))
            for label, policy in runtime.policies(profile):
                env = dict(DUAL_BACKEND=runtime.TRT, DUAL_PROFILE=profile, DUAL_POLICY=label)
                self.assertEqual(dual_service.configure(env.copy()), (profile, c, policy))
                model = make_engine()
                with patch.object(dual_service, "load", return_value=(model, model.estimate_poses, len, {})), \
                        patch.object(dual_service, "create_app") as create:
                    dual_service.build_app(env)
                    options = create.call_args.kwargs
                    self.assertEqual(options["pending_batches"], policy["queue"])
                    self.assertEqual(options["on_arrival"], model.on_arrival)
                    self.assertEqual(model.busy_wait_ms, policy.get("busy_wait_ms"))

    def test_arrival_transitions_and_corruption(self):
        m = make_engine()
        for bad in (1, True, 8., -1, "8", {}):
            with self.assertRaises(ValueError):
                m.set_admission(bad)
        m.set_admission(8)
        self.assertEqual([m.on_arrival(t / 100) for t in range(10)], [(2, 0)] * 9 + [(1, 8)])
        self.assertEqual(m.on_arrival(.61), (2, 0))
        result = m.execution(())
        policy = dict(runtime.policies("surge-fast"))["fill"]
        self.assertEqual(result["admission"]["busy"], 1)
        dual_evidence.check_admission(result, policy, 11)
        for k, v in (("busy_wait_ms", 0), ("busy", True), ("normal_queue", 1), ("busy_queue", 2),
                     ("normal", 11), ("normal", -1)):
            bad = deepcopy(result)
            bad["admission"][k] = v
            with self.subTest(k=k, v=v), self.assertRaises(ValueError):
                dual_evidence.check_admission(bad, policy, 11)
        with self.assertRaises(ValueError):
            dual_evidence.check_admission(result, {}, 11)
        m.reset_counters()
        m.set_admission(None)
        self.assertIsNone(m.on_arrival(0.))
        self.assertNotIn("admission", m.execution(()))

    def test_http_control_and_variable_capacity_use_one_model(self):
        name = "surge-fast"
        config = study.configurations()[name]
        model = make_engine(SlowModel)
        cuda = Mock()
        cuda.max_memory_allocated.return_value = 1024 * 1024
        blobs = [bytes((255, 216, i)) for i in range(8)]
        for suffix in ("fill", "trim", "split"):
            task = deepcopy(study.tasks()["http-" + name + "-" + suffix + "-peak"])
            task.update(seconds=1, rps=240, offset=0)
            saved = deepcopy(task)
            data, observed = study.measure(model, config, {}, lambda b: Image(b[-1]), blobs, task, cuda,
                                           time.monotonic() + 8)
            self.assertEqual(saved, task)
            self.assertTrue(data["schedule_ok"])
            self.assertEqual({r[1] for r in data["records"]}, {200, 503})
            result = observed["execution"]
            self.assertEqual(result["routes"]["arrivals"], 240)
            self.assertGreater(result["routes"]["modes"]["busy"]["images"], 0)
            dual_evidence.check_admission(result, task["policy"], 240)
            if suffix == "split":
                self.assertNotIn("admission", result)
            else:
                stats = result["admission"]
                self.assertEqual(stats["normal"] + stats["busy"], 240)
                self.assertEqual(stats["busy_wait_ms"], 8 if suffix == "fill" else 0)
            for i, status, _, xy, xyz in data["records"]:
                if status == 200:
                    self.assertEqual((xy[0], xyz[-1]), ([i, 1.], [i, 1., 2.]))


if __name__ == "__main__":
    unittest.main()
