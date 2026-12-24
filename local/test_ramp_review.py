"""시작 대수별 기동·비용·장애 경계를 기존 분 단위 모형과 독립적인 수식으로 대조한다."""
from bisect import bisect_left
import math
import unittest

import ramp_review as ramp
import scaling_review as sr


class TimingTests(unittest.TestCase):
    def test_every_phase_matches_calendar_even_with_missing_signal(self):
        normal = ramp.commands()
        missed = ramp.commands(missed=1)
        for phase, offset in enumerate(normal):
            clock = sr.Clock(phase=phase)
            first = sr.schedule(sr.RULES["early4"], clock).actions[0][0]
            self.assertEqual(first, sr.BEGIN["2"] + offset)
            retry = sr.schedule(sr.RULES["early4"], clock, missing_ends=(first - clock.delay,))
            self.assertEqual(retry.actions[0][0], sr.BEGIN["2"] + missed[phase])
        self.assertEqual((normal[50], normal[51], missed[51]), (70, 129, 189))

    def test_integer_boot_seconds_and_ties(self):
        offsets = ramp.commands()
        t = ramp.timing(offsets)
        self.assertEqual(t["strict_all_phases_max_boot_s"], 410)
        self.assertEqual(ramp.timing(ramp.commands(missed=1))["strict_all_phases_max_boot_s"], 350)
        budgets = sorted(t["inclusive_budget_s_by_phase"])
        for boot in range(60, 601):
            self.assertEqual(60 - bisect_left(budgets, boot), sum(s + boot <= 540 for s in offsets))
        self.assertEqual(t["ready_at_or_before_out_of_60"][420], 51)
        self.assertEqual(t["ready_at_or_before_out_of_60"][600], 0)

    def test_signal_slip_and_lower_threshold(self):
        old = ramp.commands()
        lower = ramp.commands(threshold=201)
        changes = [i for i in range(60) if old[i] != lower[i]]
        self.assertEqual(changes, [51, 52, 53])
        self.assertTrue(all(old[i] - lower[i] == 60 for i in changes))
        self.assertEqual(max(ramp.commands(slip=1)), 131)
        for shape in ramp.SHAPES:
            for slip in (0, 1):
                normal = ramp.commands(shape, slip=slip)
                lower = ramp.commands(shape, threshold=201, slip=slip)
                self.assertTrue(all(a >= b for a, b in zip(normal, lower, strict=True)))
                self.assertEqual(max(ramp.commands(shape, slip=slip, missed=1)), max(normal) + 60)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            ramp.timing([100] * 59)
        for kwargs in (dict(lag=-1), dict(threshold=200), dict(slip=True), dict(shape="bad"), dict(missed=2)):
            with self.assertRaises(ValueError):
                ramp.commands(**kwargs)
        for hosts, rate in (([0] * 8, 1), ([0] * 6 + [-1], 1), ([0] * 7, math.nan)):
            with self.assertRaises(ValueError):
                ramp.outage("3", hosts, rate)

    def test_worst_alignment_with_signal_loss(self):
        options = [dict(shape=shape, slip=slip, missed=missed, threshold=threshold, lag=60)
                   for shape in ramp.SHAPES for slip in (0, 1) for missed in (0, 1) for threshold in (201, 250)]
        rows = ramp.envelope([dict(c, **ramp.timing(ramp.commands(**c))) for c in options])
        limits = {(row["missed"], row["threshold"]): row["strict_max_boot_s"] for row in rows}
        self.assertEqual(limits, {(0, 250): 408, (1, 250): 348, (0, 201): 411, (1, 201): 351})


class CostTests(unittest.TestCase):
    def test_guard_and_all_meter_offsets(self):
        for n in ramp.INITIAL:
            actual = []
            for phase in range(60):
                plan = sr.schedule(sr.RULES[f"early{n}"], sr.Clock(phase=phase))
                actual.extend(ramp.GUARD_COST - plan.prices(m)[0] for m in range(sr.METER))
            result = ramp.savings(n, ramp.commands())
            self.assertEqual(result["saved_scored_usd"], [round(min(actual), 6), round(max(actual), 6)])
            for saved, seconds in zip((min(actual), max(actual)), result["additional_recovery_break_even_s"]):
                gain = 20 / 3 * (math.log10(ramp.GUARD_COST) - math.log10(ramp.GUARD_COST - saved))
                self.assertAlmostEqual(seconds * 8 / 300, gain, places=3)

    def test_cloudformation_changes_only_requested_fields(self):
        reports = ramp.templates()
        self.assertEqual(set(reports), {"guard8", "early2", "early3", "early4", "early4-201"})
        for row in reports.values():
            self.assertEqual((row["security"], row["operations"], row["gpu_max"]), (10, 5, 8))
            self.assertAlmostEqual(row["precheck_62min_usd"], 8.19898)


class CapacityTests(unittest.TestCase):
    def test_ten_second_deadlines_and_latest_bad_window(self):
        # 2단계 진입 후 30초까지 아무도 처리할 수 없으면 처음 20초 동안 보낸 334건이 늦어진다.
        bound = ramp.outage("2", [30] * 7, 1000)
        self.assertEqual(bound, {"min_overdue": 334, "min_last_bad_end_s": 20})
        self.assertEqual(ramp.outage("2", [0] * 7, 1000)["min_overdue"], 0)

    def test_partial_activation_and_surviving_capacity(self):
        data = ramp.capacity()
        self.assertEqual(data["stage3_need_healthy"], 6)
        cases = data["cases"]
        self.assertEqual([cases[n]["added_needed_by_stage3_one_down"] for n in (2, 3, 4, 8)], [5, 4, 3, 0])
        self.assertIsNone(cases[2]["required_rps_stage2_one_down_one_late"])
        self.assertEqual(cases[4]["stage3_boot480"], {"min_overdue": 3741, "min_last_bad_end_s": 50})
        self.assertEqual(data["stage3_one_late"]["min_overdue"], 0)
        self.assertGreater(cases[2]["stage2_boot300"]["min_overdue"], 0)
        self.assertEqual(cases[8]["stage3_boot480"]["min_overdue"], 0)


if __name__ == "__main__":
    unittest.main()
