"""시간표가 다른 실행 병합과 모의 부하의 성능 오인을 막는다."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import l4_endurance as plan
import l4_endurance_report as local
import l4_sweep
import sustained_http as bench


MOCK = dict(seed=bench.SEED, count=1000, onnx=True, suite="endurance")


class PlanTests(unittest.TestCase):
    def test_all_actual_policies(self):
        names = set()
        for source, protocol in plan.SERIES.items():
            for key in protocol.tasks():
                if not key.startswith("transition-"):
                    continue
                policy = key.removeprefix("transition-")
                state = plan.identity(MOCK, source, policy, False)
                self.assertEqual(state, json.loads(json.dumps(state)))
                self.assertEqual(state["mode"], "L4")
                _, task, _, settings = plan.selection(source, policy)
                self.assertEqual(settings["batch"], task["batch"])
                self.assertFalse(settings["prefetch"] and settings["two_stage"])
                self.assertNotEqual(state["plan"], plan.identity(MOCK, source, policy, True)["plan"])
                names.add((source, policy))
        extra = {"routed", "dual", "tensor", "branches", "surge", "reserve"}
        self.assertEqual(len([n for n in names if n[0] not in extra]), 114)
        self.assertEqual(len([n for n in names if n[0] == "reserve"]), 12)
        self.assertEqual(len([n for n in names if n[0] == "branches"]), 11)
        self.assertEqual(len([n for n in names if n[0] == "surge"]), 9)
        self.assertEqual(len([n for n in names if n[0] == "tensor"]), 11)
        self.assertEqual(len([n for n in names if n[0] == "dual"]), 10)
        self.assertEqual(len([n for n in names if n[0] == "routed"]), 15)
        with self.assertRaises(ValueError):
            plan.identity(MOCK, "focus", "absent", True)
        for change in (dict(count=100), dict(seed=2), dict(onnx=False), dict(suite="focus")):
            with self.assertRaises(ValueError):
                plan.identity(dict(MOCK, **change), "finish", "control-main", True)

    def test_records_keep_real_status_and_order(self):
        status = local.Responses()
        status.add([[12, 200, 1, [], [], 0], [13, 0, 2, None, None, 0]])
        status.add([[14, 503, 3, None, None, 1]])
        self.assertEqual(len(status), 3)
        self.assertEqual(list(status), [(12, 200), (13, 0), (14, 503)])

    def test_inconsistent_start_and_end(self):
        state = plan.identity(MOCK, "finish", "tf-main", False)
        _, task, config, _ = plan.selection("finish", "tf-main")
        base = dict(state=state, config=config, runtime=dict(device="NVIDIA L4"), placement={}, startup_s=1.)
        with tempfile.TemporaryDirectory() as directory, patch.object(local.bundle, "verify", return_value=MOCK):
            d = Path(directory)
            l4_sweep.save(d / "state.gz", state)
            l4_sweep.save(d / "initial.gz", dict(base, task=task))
            l4_sweep.save(d / "summary.gz", base)
            self.assertEqual(local.inputs(d, d, False)[0], state)
            with self.assertRaises(ValueError):
                local.inputs(d, d, True)
            for k, v in (("runtime", {}), ("startup_s", 12), ("config", {}), ("placement", {"foreign": 0})):
                l4_sweep.save(d / "summary.gz", dict(base, **{k: v}))
                with self.assertRaises(ValueError):
                    local.inputs(d, d, False)

    def test_mock_rejections_remain_failures(self):
        state = plan.identity(MOCK, "refine", "scoped-split", True)
        schedule = bench.describe(0, bench.QUICK)
        n = schedule["planned"]
        xy, xyz = [[0, 0]] * 133, [[0, 0, 0]] * 133
        parts = {}
        total = 0
        for i, stage in enumerate(schedule["stages"]):
            rows = []
            for j in range(stage["planned"]):
                if j == 0 and stage["stage"] == "5":
                    rows.append([total, 503, 1, None, None, 0])
                else:
                    rows.append([total, 200, 1, xy, xyz, 0])
                total += 1
            parts[f"part-{i:04d}.json.gz"] = dict(state=state, part=i, start_s=stage["start_s"],
                                                   seconds=stage["seconds"], stage=stage["stage"], records=rows)
        summary = dict(expired=False, schedule_ok=True, sent=n, planned=n, status_codes={"200": n-1, "503": 1},
                       parts=len(parts), batches={"1": n-1}, max_send_lag_ms=0)
        start = dict(runtime={"device": "mock"}, observed={}, placement={}, data=dict(checked=1000))
        end = dict(observed={}, data=summary)
        with patch.object(local, "inputs", return_value=(state, start, end, {}, {}, {})), \
                patch.object(local.projection, "read_record", side_effect=lambda folder, name: parts[name]):
            output = local.review_rehearsal(Path("."), Path("."), state)
            self.assertEqual(output["failed"], 1)
            self.assertFalse(output["all_served"])
            altered = deepcopy(summary)
            altered["status_codes"] = {"200": n}
            end["data"] = altered
            with self.assertRaises(ValueError):
                local.review_rehearsal(Path("."), Path("."), state)


if __name__ == "__main__":
    unittest.main()
