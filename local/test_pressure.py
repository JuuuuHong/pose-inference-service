"""단축 부하의 발송·복귀 기록과 교차 비교를 검증한다."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch

import pressure
import sustained_http as bench
from test_sustained_review import stats


def sample(loss=0, recovery=0):
    plan = bench.describe(0, pressure.STAGES)
    stages, windows = [], []
    for row in plan["stages"]:
        name = row["stage"]
        rejected = {"peak": loss, "return": recovery}.get(name, 0)
        n = row["planned"]
        stages.append(dict(row, **stats(n, rejected)))
        for sec in range(0, row["seconds"], 2):
            missed = rejected if sec == 0 else 0
            windows.append(dict(stage=name, start_s=row["start_s"]+sec, seconds=2,
                                **stats(n*2//row["seconds"], missed)))
    total = plan["measured_planned"]
    ok = total-loss-recovery
    return dict(plan=plan, state="finished", schedule_ok=True, interval_s=2, elapsed_s=64,
                measured=stats(total, loss+recovery), batches={"1": ok}, lanes={"main": ok},
                stages=stages, windows=windows, all_correct=total == ok)


class PressureTest(unittest.TestCase):
    def test_plan_and_order(self):
        self.assertEqual(pressure.order(["four", "wait"], 7),
                         [(0, "four", 7), (0, "wait", 7), (1, "wait", 8), (1, "four", 8)])
        for names in (["four"], ["four", "four"], ["four", "invalid"]):
            with self.assertRaises(ValueError):
                pressure.order(names, 7)
        with patch.object(bench, "metal", side_effect=AssertionError), redirect_stdout(StringIO()):
            self.assertEqual(pressure.main(["four", "adaptive"]), 0)
            self.assertEqual(bench.main(["--policy", "adaptive8", "--batch", "8", "--queue", "0",
                                         "--adaptive-fp32"]), 0)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                bench.main(["--adaptive-fp32"])

    def test_steady_does_not_hide_return_or_peak_loss(self):
        report = pressure.analyze(sample(12, 1))
        self.assertFalse(report["all_correct"])
        self.assertEqual(report["stages"]["peak"]["middle_rps"], 750)
        self.assertEqual(report["stages"]["peak"]["correct_rps"], 749)
        self.assertEqual(report["stages"]["return"]["first_2s_missed"], 1)
        self.assertEqual(report["stages"]["return"]["later_missed"], 0)

    def test_incomplete_or_reordered_data_is_ineligible(self):
        for change in (lambda r: r["windows"].reverse(), lambda r: r["windows"].pop(),
                       lambda r: r.update(elapsed_s=62), lambda r: r.update(lanes={"main": 0}),
                       lambda r: r.update(all_correct=True), lambda r: r.update(measured=stats(32))):
            row = sample(1)
            change(row)
            with self.assertRaises(ValueError):
                pressure.analyze(row)

    def test_repeated_comparison_requires_all_responses(self):
        names = ["four", "split"]
        samples = [dict(pair=pair, name=name, seed=seed, **pressure.analyze(sample(int(name == "split"), 0)))
                   for pair, name, seed in pressure.order(names, 8)]
        report = pressure.compare(samples, names, 8)
        self.assertEqual(report["perfect"], ["four"])
        self.assertEqual(report["comparison"]["split"]["missed"], 2)
        with self.assertRaises(ValueError):
            pressure.compare(samples[1:], names, 8)
        with self.assertRaises(ValueError):
            pressure.compare(samples[::-1], names, 8)
