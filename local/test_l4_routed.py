"""전수 검사 두 경로와 실제 접수 이전의 혼잡 관측을 검증한다."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
import unittest

import fleet_trials
import l4_routed as plan
import l4_routed_report as judge
import request_rate
import routed_runtime

sys.path.append(str(Path(__file__).resolve().parents[1] / "inference"))
import l4_http
from server import create_app


class Fake:
    def __init__(self, delay=0):
        self.routes = request_rate.Routes("guard", "off")
        self.delay = delay

    def on_arrival(self, now):
        self.routes.arrival(now)

    def reset_counters(self):
        self.routes.reset()

    def detect_people(self, images):
        return list(images)

    def estimate_poses(self, rows):
        n = len(rows)
        rule = self.routes.choose(n)
        time.sleep(self.delay)
        self.routes.complete(n, int(rule == "guard"))
        return [([[x, 0]] * 133, [[x, 0, 1]] * 133) for x in rows]

    def __call__(self, images):
        return self.estimate_poses(self.detect_people(images))

    def execution(self, sizes):
        return self.routes.report()


class ConfigurationTests(unittest.TestCase):
    def test_variants(self):
        suite, validate = fleet_trials.protocol("routed")
        self.assertIs(validate, judge.check_evidence)
        manifest = dict(suite="routed", count=1000, onnx=True)
        self.assertNotEqual(plan.identity(manifest, True), plan.identity(manifest, False))
        for field, value in [("suite", "flow"), ("count", 999), ("onnx", 1)]:
            with self.assertRaises(ValueError):
                plan.identity(dict(manifest, **{field: value}), True)
        tasks = suite.tasks()
        groups = fleet_trials.groups(tasks)
        self.assertEqual(len(groups), 15)
        self.assertEqual(len(tasks), 2 * len(plan.configurations()) + 7 * len(groups))
        for tag, (http, validation, screens) in groups.items():
            self.assertEqual(len(screens), 1)
            self.assertEqual(tasks[screens[0]]["n"], tasks[validation]["n"])
            t = tasks[http["transition"]]
            self.assertEqual(tag, http["transition"].removeprefix("transition-"))
            cfg = plan.configurations()[t["name"]]
            self.assertIn(t["name"], plan.model_setup(cfg["group"], [], True, {})[0])
            self.assertEqual(cfg["group"] == routed_runtime.TORCH, t["policy"]["prefetch"])
            self.assertFalse(t["policy"]["two_stage"] and t["policy"]["prefetch"])
            self.assertTrue(all(tasks[k]["policy"] == t["policy"] for k in http.values()))

    def test_screen_distinguished_from_actual_arrivals(self):
        f = Fake()
        normal = dict(kind="validation", n=4, batch=4)
        f([1, 2, 3, 4])
        cfg = dict(rule="guard", busy="off")
        row = [.8, .9, .8, 0, 0, 0, 0, 0, 0]
        data = dict(features=[row] * 3 + [[.3] + row[1:]])
        self.assertEqual(judge._exposures(normal, data, cfg, f.routes.report(), 1), 0)
        with self.assertRaises(ValueError):
            judge._exposures(normal, dict(features=[row] * 4), cfg, f.routes.report(), 1)
        busy = dict(normal, kind="screen")
        model = plan.Busy(f)
        model.reset_counters()
        self.assertEqual(len(model([1, 2, 3, 4])), 4)
        report = model.execution([4])
        self.assertEqual(judge._exposures(busy, {}, cfg, report, 0), request_rate.ENTER_COUNT)
        with self.assertRaises(ValueError):
            judge._exposures(busy, data, cfg, report, 0)
        with self.assertRaises(ValueError):
            judge._exposures(normal, data, cfg, report, 0)
        f.reset_counters()
        self.assertEqual(f.routes.report()["final"], "normal")

    def test_invalid_callback(self):
        with self.assertRaises(ValueError):
            create_app(Fake(), len, on_arrival=42)


class HttpTests(unittest.IsolatedAsyncioTestCase):
    async def test_counts_include_503s(self):
        for split in (True, False):
            model = Fake(.06)
            policy = dict(batch=4, queue=1, prefetch=False, two_stage=split, overload_wait_ms=0, admission_ms=0)
            records = await l4_http.run_stage(
                model, lambda b: b[-1], [b"\xff\xd8\x01"], **policy, rps=250, seconds=1,
                deadline=time.monotonic() + 7, trace_batches=True)
            record = json.loads(json.dumps(records))
            self.assertTrue(record["schedule_ok"])
            self.assertEqual({r[1] for r in record["records"]}, {200, 503})
            stats = model.routes.report()
            self.assertEqual(stats["arrivals"], 250)
            self.assertGreater(stats["modes"]["busy"]["images"], 0)
            task = dict(kind="http", policy=policy, batch=4, stage="peak")
            cfg = dict(maximum=4, busy="off", rule="guard")
            selected = stats["modes"]["normal"]["repeated"]
            self.assertEqual(judge._exposures(task, record, cfg, stats, selected), 250)
            bad = deepcopy(stats)
            bad["arrivals"] = sum(r[1] == 200 for r in record["records"])
            with self.assertRaises(ValueError):
                judge._exposures(task, record, cfg, bad, selected)


if __name__ == "__main__":
    unittest.main()
