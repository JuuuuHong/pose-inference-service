"""소형 합성 표본으로 대수 변화와 점수 경계를 검증한다. 파일과 원격 장비를 사용하지 않는다."""
import json
import unittest
from unittest.mock import patch

import fleet_frontier as fleet
import l4_projection as lp
import scaling_review as scaling
import score_frontier as sf
import test_l4_projection as synthetic


PLANS = {f.name: f for f in fleet.default_fleets()}


class FleetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report, _ = synthetic.fixture()
        cls.out = fleet.compare(cls.report, detail=True)
        cls.rows = {r["fleet"]: r for r in cls.out["rows"]}

    def test_real_guard8_equivalence_with_synthetic_data(self):
        reference = lp.project(self.report)
        original = reference["candidates"][synthetic.PID]["by_fault"]
        for result in self.rows["guard8"]["by_case"]["기준"]["faults"]:
            measured = original[result["fault"]]["reference"]
            for field in ("correct", "failed", "wrong", "accuracy", "eligible", "low", "high"):
                self.assertEqual(result[field], measured[field])
            self.assertEqual(result["last_bad_s"], measured["last_bad_window_end_s"])
            self.assertEqual(result["censored"], measured["recovery_censored"])
        guard = self.out["fleets"]["guard8"]["costs"]["기준"]
        self.assertEqual(guard["scored_29min_usd"], reference["guard8"]["scored_usd"])
        self.assertEqual(guard["idle_per_min_usd"], reference["guard8"]["idle_usd_per_min"])

    def test_population_and_request_conservation(self):
        self.assertEqual(len(PLANS), 24)
        for n in range(1,9):
            self.assertEqual(PLANS[f"fixed-{n}"].targets, (n,)*5)
        self.assertFalse(self.out["source_complete"])
        self.assertNotIn("winner", self.out)
        self.assertEqual(len(self.rows), len(PLANS))
        for row in self.rows.values():
            self.assertEqual(row["cases"], 20)
            for result in row["by_case"].values():
                for trial in result["faults"]:
                    self.assertEqual(trial["correct"] + trial["failed"] + trial["wrong"], sf.REQUESTS)
                    self.assertEqual(sum(trial["approximations"].values()), sf.REQUESTS)
                    self.assertEqual(trial["correct"], sum(trial["stage_correct"].values()))
                    if trial["low"] is not None:
                        self.assertLessEqual(trial["low"], trial["high"])
        json.dumps(self.out, allow_nan=False)

    def test_no_service_after_only_gpu_lost(self):
        one = self.rows["fixed-1"]["by_case"]["기준"]["faults"]
        self.assertEqual(one[0]["stage_correct"]["1"], 0)
        self.assertEqual(one[0]["approximations"]["unavailable"], 500)
        self.assertEqual(one[0]["last_bad_s"], 300)
        self.assertTrue(one[0]["censored"])
        self.assertEqual(one[-1]["approximations"]["unavailable"], 1_800_000)
        self.assertEqual(self.rows["fixed-8"]["unserved_during_outage"], [0, 0])

    def test_relative_load_and_cost(self):
        for n in range(1,9):
            name = f"fixed-{n}"
            hourly = n*sf.GPU_HOURLY + sf.ALB_HOURLY
            for case in self.out["fleets"][name]["costs"].values():
                self.assertAlmostEqual(case["scored_29min_usd"], hourly*29/60)
                self.assertAlmostEqual(case["load_37min_usd"], hourly*37/60)
                self.assertAlmostEqual(case["precheck_62min_usd"], hourly*62/60)
                self.assertAlmostEqual(case["idle_per_min_usd"], hourly/60)
            trial = self.rows[name]["by_case"]["기준"]["faults"][0]
            self.assertEqual(trial["stage_correct"]["5"], 750 * n * 300 // 2)
        fixed, guard = self.rows["fixed-8"], self.rows["guard8"]
        self.assertEqual(fixed["correct_range"], guard["correct_range"])
        self.assertGreater(fixed["idle_per_min_usd"][0], guard["idle_per_min_usd"][1])
        self.assertGreater(fixed["total_37min_usd"][0], guard["total_37min_usd"][1])

    def test_known_pareto_and_order(self):
        fixed, guard = self.rows["fixed-8"], self.rows["guard8"]
        self.assertNotIn(fixed["id"], self.out["frontier"])
        self.assertIn(guard["id"], self.out["frontier"])
        ordered = sorted(self.rows.values(), key=fleet.failure_order)
        self.assertEqual([r["id"] for r in ordered], self.out["failure_ranking"])
        for key in ("failure_ranking", "score_ranking"):
            self.assertEqual(set(self.out[key]), {r["id"] for r in self.rows.values() if r["all_gradable"]})

    def test_minute_signal_and_drain(self):
        case = fleet.Scenario()
        schedule = fleet.schedule(PLANS["early-2"], case)
        request = scaling.BEGIN["2"] + 60 + case.delay
        self.assertEqual(schedule.actions[0], (request, 8, "demand"))
        self.assertEqual(schedule.available(request+case.boot-1), 2)
        self.assertEqual(schedule.available(request+case.boot), 8)
        self.assertEqual(schedule.available(scaling.IDLE+120), 2)
        self.assertEqual(sum(a == request and b == scaling.IDLE+150 for a, b in schedule.charges), 6)
        self.assertEqual(schedule.prices(), scaling.schedule(scaling.RULES["early2"], scaling.Clock()).prices())
        late = fleet.schedule(PLANS["early-2"], fleet.SCENARIOS[2])
        self.assertEqual(late.available(scaling.BEGIN["3"]), 2)
        self.assertGreater(late.prices()[1], schedule.prices()[1])

    def test_lower_and_upper_rate_approximations_are_visible(self):
        self.assertEqual(fleet.sample_for("3", 6, False, True), ("t-loss", "above_24"))
        self.assertEqual(fleet.sample_for("3", 7, False, False), ("loss", "rounded"))
        self.assertEqual(fleet.sample_for("4", 7, False, False), ("high", "above_209"))
        self.assertEqual(fleet.sample_for("5", 7, False, False), ("peak", "above_750"))
        self.assertEqual(fleet.sample_for("2", 2, False, False), ("normal", "middle_proxy"))
        self.assertGreater(self.rows["fixed-3"]["extrapolated_requests"][0], 0)
        self.assertEqual(self.rows["fixed-8"]["proxy_requests"], [9500, 9500])

    def test_reverified_raw_and_tail_sensitivity(self):
        report, raw = synthetic.fixture()
        raw["http-pixels-b4-p1-q0-high.json.gz"]["data"]["elapsed_s"] = 12.1
        raw["http-pixels-b4-p1-q0-peak.json.gz"]["data"]["elapsed_s"] = 2.5
        options = dict(raw="가상", fleets=[PLANS["guard8"]], candidates=synthetic.PID,
                       scenarios=[fleet.Scenario(), fleet.Scenario("대기 포함", include_tail=True)])
        with patch.object(lp, "read_record", side_effect=lambda _, k: raw[k]), \
                patch.object(lp.l4_bundle, "answers", return_value=(synthetic.ANSWERS, {})), \
                patch.object(lp.l4_score, "_judge", synthetic.synthetic_judge):
            out = fleet.compare(report, **options)
            self.assertGreater(out["raw_rechecked"], 7)
            by_case = out["rows"][0]["by_case"]
            self.assertGreater(by_case["기준"]["mean_correct"], by_case["대기 포함"]["mean_correct"])
            raw["state.gz"] = {}
            with self.assertRaises(ValueError):
                fleet.compare(report, **options)

    def test_missing_transition_is_not_a_ranked_policy(self):
        report, _ = synthetic.fixture()
        key = "transition-pixels"
        report["scores"].pop(key)
        report["missing"] = sorted([*report["missing"], key])
        report["checked"] -= 1
        out = fleet.compare(report, fleets=[PLANS["guard8"]])
        self.assertEqual(out["rows"], [])
        self.assertIn("일치하는 연속 전환 없음", out["excluded"][synthetic.PID])

    def test_config_input(self):
        steps = fleet.parse_steps("2,2,3,4,7,8,1")
        self.assertEqual((steps.initial, steps.targets, steps.idle), (2, (2,3,4,7,8), 1))
        with self.assertRaises(ValueError):
            fleet.Fleet("불가", 0, (1,)*5, 1)
        with self.assertRaises(ValueError):
            fleet.Scenario(exclude=11)
        with self.assertRaises(ValueError):
            fleet.compare(self.report, fleets=[steps, steps])
        with self.assertRaises(ValueError):
            fleet.compare(self.report, candidates=["없는 후보"])


if __name__ == "__main__":
    unittest.main()
