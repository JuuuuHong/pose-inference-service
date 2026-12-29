"""분 경보, 15초 계량, 10초 복구 창을 각각 별도 계산식과 비교한다."""
from collections import Counter
from dataclasses import replace
import json
import math
import unittest
from unittest.mock import patch

import lead_scaling as lead
import ramp_review as ramp
import scaling_review as sr
import score_frontier as sf


LEAD = lead.Lead(4, 4)
BASE = lead.Lead(8)


class AlarmTests(unittest.TestCase):
    def test_parameter_range(self):
        for args in ((1,), (9,), (True,), (4, True), (4, 2), (4, 6), (8, 3), (2, 3), (3.0, 0)):
            with self.assertRaises(ValueError):
                lead.Lead(*args)
        self.assertEqual(len({p.name for p in lead.PROPOSALS}), len(lead.PROPOSALS))
        self.assertEqual(BASE.name, "guard8")
        self.assertEqual(LEAD.name, "lead4-4of5")

    def test_signal_and_healthy_boundaries(self):
        for h in (None, *range(9)):
            for n in (None, 0, 6, 79, 80, 100, 199, 200, 249, 250, 1000):
                self.assertEqual(LEAD.signal(n, h), h in (3, 4) and n in (80, 100, 199))
                self.assertFalse(lead.Lead(4).signal(n, h))
        for n, h in ((False, 4), (-1, 4), (100, -2), (100, 3.), (80.1, 3)):
            with self.assertRaises(ValueError):
                LEAD.signal(n, h)

    def test_four_of_five_and_expansion_fallback(self):
        rows = [(60*i, 100, 4) for i in range(1, 8)]
        self.assertEqual(lead.trigger(LEAD, rows), (240, "advance"))
        for missing in ((120, None, 4), (120, 100, None), (120, 100, 2), (120, 200, 4)):
            changed = [rows[0], missing, *rows[2:]]
            self.assertEqual(lead.trigger(LEAD, changed), (300, "advance"))
            # 두 개 분이 빠지면 최초 60초는 일곱째 시점의 창에서 빠져야 한다.
            changed[2] = (180, None, 4)
            self.assertEqual(lead.trigger(LEAD, changed), (420, "advance"))
        self.assertEqual(lead.trigger(LEAD, rows[:3] + [(240, 250, None)]), (240, "expand"))
        self.assertEqual(lead.trigger(BASE, []), (0, "initial"))

    def test_invalid_input_is_not_a_valid_period(self):
        for rows in ([], [(60, 249, 4)], [(True, 100, 4)], [(60, 100, 4), (180, 250, 4)],
                     [(60, 100, 4), (60, 250, 4)], [(60, 250, -1)]):
            with self.assertRaises(ValueError):
                lead.trigger(LEAD, rows)
        for missing in ((11,), (60, 60), (True,), (sr.IDLE+60,), None):
            with self.assertRaises(ValueError):
                lead.first(LEAD, sr.Clock(), missing)
        for bad in (dict(missing="signal"), dict(skew=960), dict(damaged=1), dict(lag=-1)):
            with self.assertRaises(ValueError):
                lead.timing(LEAD, **bad)
        with self.assertRaises(ValueError):
            lead.plan(LEAD, sr.Clock(boot=1800))

    def test_template_is_an_in_memory_variant(self):
        path = sr.ROOT / "exam/template.yaml"
        original = path.read_bytes()
        source = sr.kit.load_template(original.decode())
        variant, _ = lead.template(LEAD)
        alarm = variant["Resources"].pop("AdvanceAlarm")["Properties"]
        # 이 비교는 지난 측정의 확대 기준으로 한다. 그 밖에는 제출 템플릿과 같아야 한다.
        source["Resources"]["HostGroup"]["Properties"]["DesiredCapacity"] = "4"
        source["Resources"]["ScaleOutAlarm"]["Properties"]["Threshold"] = 250
        self.assertEqual(source, variant)
        self.assertEqual(original, path.read_bytes())
        self.assertEqual(alarm["AlarmActions"], [{"Ref": "ScaleOut"}])
        self.assertEqual((alarm["DatapointsToAlarm"], alarm["EvaluationPeriods"]), (4, 5))
        self.assertEqual(alarm["TreatMissingData"], "notBreaching")
        actual = {item["Id"]: item for item in alarm["Metrics"]}
        self.assertEqual(set(actual), {"requests", "healthy", "advance"})
        for key, stat, name in (("requests", "Sum", "RequestCount"),
                                ("healthy", "Minimum", "HealthyHostCount")):
            query = actual[key]
            self.assertFalse(query["ReturnData"])
            self.assertEqual(query["MetricStat"]["Stat"], stat)
            self.assertEqual(query["MetricStat"]["Period"], 60)
            self.assertEqual(query["MetricStat"]["Metric"]["MetricName"], name)
        self.assertEqual(actual["advance"], dict(Id="advance", ReturnData=True, Expression=(
            "IF((requests >= 80) AND (requests < 200) AND (healthy >= 3) AND (healthy <= 4), 1, 0)")))


class ScheduleTests(unittest.TestCase):
    def test_calendar_without_advance_matches_existing_model(self):
        for n in (2, 4, 6, 8):
            rule = replace(sr.GUARD_RULE, initial=n)
            for phase in range(60):
                clock = sr.Clock(phase=phase, probes=600, skew=(phase % 2)*180)
                expected = sr.schedule(rule, clock)
                actual = lead.plan(lead.Lead(n), clock)
                self.assertEqual(actual.actions, expected.actions)
                self.assertEqual(actual.ready, expected.ready)
                self.assertEqual(sorted(actual.charges), sorted(expected.charges))
        offsets = ramp.commands()
        self.assertEqual(lead.timing(lead.Lead(4))["strict_max_boot_s"],
                         ramp.timing(offsets)["strict_all_phases_max_boot_s"])

    def test_worst_alignment_and_meter_totals(self):
        shifts = []
        for phase in range(60):
            clock = sr.Clock(phase=phase, probes=600, boot=600)
            action = 300 + (-phase % 60)
            plan = lead.plan(LEAD, clock)
            self.assertEqual(plan.actions[0], (action, 8, "advance"))
            self.assertEqual(plan.available(action+599), 4)
            self.assertEqual(plan.available(action+600), 8)
            self.assertEqual(plan.available(959), 8)
            for offset in range(15):
                active = sum(4 if t < action else 8 for t in range(120+offset, 1860, 15))
                expense = (.989*15*active + .0225*1740)/3600
                self.assertAlmostEqual(plan.prices(offset)[0], expense)
                shifts.append((20/3) * math.log10(lead.GUARD/expense))
        self.assertEqual(len(shifts), 900)
        self.assertEqual(round(sum(shifts)/900, 4), .1793)
        self.assertEqual(lead.timing(LEAD)["cost_gain_equal_correct"],
                         [round(x, 6) for x in (min(shifts), max(shifts))])

    def test_missing_first_valid_signal_and_delayed_registration(self):
        # 59초짜리 첫 분에는 요청이 80건을 넘지만 정상 4대인 온전한 분이 아니다.
        clock = sr.Clock(phase=1)
        self.assertEqual(lead.first(LEAD, clock, (59,)), (359, "advance"))
        self.assertEqual(lead.first(LEAD, clock, (119,)), (419, "advance"))
        self.assertEqual(lead.timing(LEAD, missing="advance")["strict_max_boot_s"], 540)
        self.assertEqual(lead.timing(LEAD, skew=180)["by_signal"], {"advance": 7, "expand": 53})
        trial = lead.timing(LEAD, skew=180, lag=120, damaged=True, missing="both")
        self.assertEqual(trial["by_signal"], {"expand": 60})
        self.assertEqual(trial["strict_max_boot_s"], 290)
        self.assertEqual(trial["missing_full_fleet_at_3"]["300"], 10)
        self.assertEqual(lead.timing(lead.Lead(3, 4), damaged=True)["by_signal"], {"expand": 60})
        self.assertEqual(lead.timing(LEAD, damaged=True)["by_signal"], {"advance": 60})

    def test_admission_strictly_before_the_first_request(self):
        nominal = lead.timing(LEAD)
        self.assertEqual(nominal["missing_full_fleet_at_3"]["600"], 0)
        missed = lead.timing(LEAD, missing="advance")
        self.assertEqual(missed["action_from_warmup_s"], [360, 419])
        self.assertEqual(missed["missing_full_fleet_at_3"]["600"], 60)
        # 최초 경계와 같은 시각 등록은 계획표에는 나타나지만 보수적 준비 건수에서는 빠진다.
        tied = lead.plan(LEAD, sr.Clock(boot=600), (60,))
        self.assertEqual([tied.available(t) for t in (959, 960)], [4, 8])

    def test_single_survivor_in_idle(self):
        result = lead.idle_floor()
        self.assertEqual(result["mean_gain"], .3142)
        self.assertEqual(result["by_minimum"]["1"]["min_healthy_one_out"], 0)
        self.assertEqual(result["by_minimum"]["2"]["mean_points"], 1.7943)
        self.assertEqual(result["example"], dict(shrink_s_from_idle=120, fault_s_from_idle=180, replace_s=300,
                                                  possible_no_gpu_s=180, exposed_requests=300))

    def test_one_delayed_registration_and_one_interruption(self):
        result = lead.one_late()
        self.assertEqual(result["guard8"]["max_lost"], 17)
        self.assertEqual(result["early2"]["min_overdue"],
                         sum(600*i+10_000 < 60_000 for i in range(500)))
        self.assertEqual(result["early2"]["last_bad_at_least_s"], 50)
        self.assertEqual(result["extra_penalty_at_least"], 2.674667)
        self.assertGreater(result["extra_penalty_at_least"], result["max_equal_correct_gain"])


class FaultTests(unittest.TestCase):
    def test_expected_impact_two_independent_windows(self):
        fault = lead.fault_impact("1", 4, 20)
        self.assertEqual(fault["lost"], 5)
        self.assertAlmostEqual(fault["bad"][0], 1-.75**17)
        self.assertAlmostEqual(fault["bad"][1], 1-.75**3)
        self.assertAlmostEqual(fault["last_bad_s"], 10*(1-.75**20) + 10*(1-.75**3))
        # 2단계의 첫 창은 167건이므로 유실 1건까지는 정상이다.
        self.assertEqual(lead.fault_impact("2", 8, 1)["bad"], [0, 0])
        self.assertAlmostEqual(lead.fault_impact("2", 8, 2)["bad"][0], 1/64)

    def test_round_robin_counterexample_matches_full_grading(self):
        # 각 창에 속하는 요청을 하나씩 배정해 채점 함수로 복구 시간과 안정성을 검산한다.
        for stage, n, phase, exposed in (("1", 8, 5, 18), ("1", 4, 1, 18),
                                          ("2", 8, 4, 177), ("2", 4, 0, 177)):
            windows = {}
            for name, (rpm, duration) in sr.LOAD.items():
                parts = windows[name] = []
                for start in range(0, duration, 10):
                    lo = math.ceil(start*rpm/60)
                    hi = math.ceil((start+10)*rpm/60)
                    lost = sum(i % n == phase for i in range(lo, min(hi, exposed))) if name == stage else 0
                    parts.append(sf.Window(hi-lo, Counter({1000: hi-lo-lost}), lost=lost))
            actual = lead.fault_impact(stage, n, exposed, phase=phase)
            grade = sf.grade(windows, stage, 0, lead.GUARD, .033)
            self.assertEqual(actual["lost"], grade["failed"])
            self.assertEqual(actual["last_bad_s"], grade["last_bad_window_end_s"])
            self.assertAlmostEqual(20 - actual["penalty"],
                                   grade["points"]["recovery"] + grade["points"]["fault_success"], delta=.01)

    def test_paired_penalty_and_gain_cannot_be_treated_as_guaranteed(self):
        impact = lead.fault_comparison(LEAD, lead.timing(LEAD))
        self.assertEqual(impact["1"]["uniform_extra_penalty"], [.076544, .143756])
        self.assertEqual(impact["1"]["round_robin_extra_penalty"], [.024, .338667])
        self.assertLess(impact["1"]["worst_case_delta"][1], 0)
        self.assertGreater(impact["1"]["uniform_delta_range"][0], 0)
        self.assertEqual(impact["2"]["round_robin_extra_penalty"][1], .297333)
        self.assertEqual(lead.fault_comparison(BASE, lead.timing(BASE))["2"]["worst_case_delta"], [0, 0])

    def test_fault_validation(self):
        for stage, n, count, phase in (("3", 4, 1, 2), ("1", 9, 2, None), ("1", 3, 35, None),
                                       ("1", 4, True, None), ("2", 4, 1, 4), ("2", 4, 1, -1)):
            with self.assertRaises(ValueError):
                lead.fault_impact(stage, n, count, phase=phase)
        with self.assertRaises(ValueError):
            lead.fault_comparison(LEAD, {"action_from_warmup_s": [100, 200]})


class ReportTests(unittest.TestCase):
    def test_offline_report_and_ten_templates(self):
        doc = json.loads(json.dumps(lead.overview(), allow_nan=False))
        self.assertEqual(doc["mode"], "offline_advance")
        self.assertEqual(len(doc["rules"]), 10)
        self.assertEqual(len(doc["conditions"]), 7)
        for row in doc["rules"].values():
            check = row["checked"]
            self.assertEqual((check["security"], check["operations"], check["precheck_62min_usd"]), (10, 5, 8.19898))
            for case in row["scenarios"].values():
                self.assertEqual((case["phases"], case["meters"]), (60, 900))
        self.assertEqual(doc["rules"]["early4"]["scenarios"]["nominal"]["mean_cost_gain_equal_correct"], .352)

    def test_changed_schedule_is_rejected(self):
        with patch.object(lead, "THIRD", 1020), self.assertRaises(ValueError):
            lead.overview()


if __name__ == "__main__":
    unittest.main()
