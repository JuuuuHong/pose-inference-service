"""실제 HTTP와 두 모형을 연결해 전환 경계, 일시적인 가속과 원본 대조를 검사한다."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import Mock

sys.path.append(str(Path(__file__).resolve().parents[1] / "inference"))
import dual_evidence
import fleet_trials
import l4_reserve as exp
import l4_reserve_report as report
import reserve_runtime as runtime
from test_dual_engine import Image, Model
from test_dual_evidence import RUNTIME, _engine
from test_l4_surge import SlowModel


def new_engine(model=Model):
    return runtime.Engine(model("normal"), model("busy"))


def device_record(key, row, result):
    task = exp.tasks()[key]
    config = exp.configurations()[task["name"]]
    placement = {}
    execution = deepcopy(result)
    for mode in ("normal", "busy"):
        sizes = sorted(Counter(execution["batches"][mode]).elements())
        placement[mode], execution["engines"][mode] = _engine(config[mode], sizes)
    observed = dict(placement=placement, execution=execution, startup_s=60., peak_allocated_mib=600.)
    data = dict(config=config, observed=observed, runtime=RUNTIME, key=key, task=task, data=row)
    return json.loads(json.dumps(data))


class ReserveTest(unittest.TestCase):
    def test_report_plan(self):
        tasks = exp.tasks()
        self.assertEqual(len(tasks), 90)
        self.assertEqual(len(fleet_trials.groups(tasks)), 12)
        self.assertEqual(fleet_trials.protocol(exp.SUITE), (exp, report.check_evidence))
        self.assertEqual(sum(t.get("arrival_seed") == 947 for t in tasks.values()), 12)
        self.assertTrue(all(("arrival_seed" in t) == (t["kind"] == "transition") for t in tasks.values()))
        self.assertEqual(exp.model_setup(runtime.TRT, [], True, {})[0].keys(), exp.configurations().keys())
        for policy in ("base", "guard", "reserve", "tight"):
            m = new_engine()
            m.configure(policy, 8)
            workers = m.measurement_warmup([Image(i) for i in range(4)], True)
            workers["pose_warmup"](workers["warmup"]())
            self.assertEqual(m.execution(())["routes"]["arrivals"], 0)

    def test_fast_and_sustained_boundaries(self):
        m = new_engine()
        for _ in range(10):
            self.assertEqual(m.on_arrival(0.), (2, 0))
        self.assertEqual(m.on_arrival(.075), (2, 0))
        for i in range(1, 11):
            self.assertEqual(m.on_arrival(.075 + .003 * i), (1, 8) if i == 10 else (2, 0))
        self.assertEqual(m.on_arrival(.6), (1, 8))
        self.assertEqual(m.on_arrival(.61), (2, 0))
        m.reset_counters()
        for i in range(24):
            self.assertEqual(m.on_arrival(.01 * i), (1, 8) if i == 23 else (2, 0))
        for bad in (-1, 1.5, True, 13):
            with self.assertRaises(ValueError):
                m.routes.choose(4, backlog=bad)

    def test_single_use_does_not_change_admission(self):
        for policy, needed in runtime.STRATEGIES.items():
            m = new_engine()
            m.configure(policy, 8, trace=True)
            for i in range(7):
                self.assertEqual(m.on_arrival(i / 24), (2, 0))
            outputs = []
            for n, waiting in ((4, 2), (3, 3), (4, 3), (4, 0)):
                detected = m.detect_people([Image(i) for i in range(n)], backlog=waiting)
                outputs.append(m.estimate_poses(detected)[0][0])
            self.assertEqual(outputs, ["busy" if needed == 2 else "normal", "normal",
                                       "busy" if needed else "normal", "normal"])
            ev = m.execution([4, 3, 4, 4])
            self.assertEqual(ev["demand"]["rescued"], outputs.count("busy"))
            self.assertEqual(ev["routes"]["entered"], 0)
            self.assertEqual(m.on_arrival(.5), (2, 0))
            self.assertIsNone(new_engine().routes.choices)

    def test_direct_measures_each_path_without_backlog(self):
        for mode, prefix in (("normal", "final"), ("busy", "screen")):
            key = prefix + "-reserve-fast-b4"
            m = new_engine()
            m.configure("guard", None, trace=True)
            if mode == "busy":
                for _ in range(11):
                    m.on_arrival(0.)
            for _ in range(250):
                self.assertEqual(m([Image(i) for i in range(4)])[0][0], mode)
            data = dict(arrivals=m.routes.times, decisions=m.routes.choices, model_ms=[12.] * 250,
                        decode_ms=[1.] * 250, predictions=[None] * 1000)
            record = device_record(key, data, m.execution([4] * 250))
            report.check_evidence(record)
            record["data"]["decisions"][0][2] = 0
            with self.assertRaises(ValueError):
                report.check_evidence(record)

    def test_http_tracking_and_replay(self):
        policy_name = "reserve"
        model = new_engine(SlowModel)
        key = "http-reserve-fast-" + policy_name + "-peak"
        task = dict(exp.tasks()[key], seconds=1, rps=240, offset=0)
        config = exp.configurations()[task["name"]]
        cuda = Mock()
        cuda.max_memory_allocated.return_value = 1048576
        images = [bytes((255, 216, i)) for i in range(8)]
        data, observed = exp.measure(model, config, {}, lambda b: Image(b[-1]), images, task,
                                     cuda, time.monotonic() + 8.)
        result = observed["execution"]
        self.assertTrue(data["schedule_ok"])
        self.assertEqual(set(row[1] for row in data["records"]), {200, 503})
        self.assertGreater(result["routes"]["modes"]["busy"]["images"], 0)
        self.assertEqual(len(data["arrivals"]), 240)
        self.assertTrue(all(type(x[2]) is int for x in data["decisions"]))
        dual_evidence.check_admission({k: v for k, v in result.items() if k != "demand"},
                                      task["policy"], 240, trigger=11)
        report.replay(task, data, result)
        for key, update in (("arrivals", lambda arr: arr.pop()),
                            ("decisions", lambda rows: rows[0].__setitem__(2, None)),
                            ("decisions", lambda rows: rows[0].__setitem__(3, "neither")),
                            ("decisions", lambda rows: rows[0].__setitem__(0, -1))):
            corrupted = deepcopy(data)
            update(corrupted[key])
            with self.assertRaises(ValueError):
                report.replay(task, corrupted, result)
        stale = deepcopy(result)
        stale["demand"]["rescued"] += 1
        with self.assertRaises(ValueError):
            report.replay(task, data, stale)


if __name__ == "__main__":
    unittest.main()
