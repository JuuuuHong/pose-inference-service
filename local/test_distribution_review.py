"""도착률 판정과 장애 모의를 작은 합성 표본으로 확인한다."""
import json
import unittest

import distribution_review as review


def profile(image_ms, wrong=0):
    return review.arrival.Profile(4, 2., {n: [n*image_ms] for n in range(1, 5)},
                                  {n: (wrong, 100) for n in range(1, 5)})


class GateTests(unittest.TestCase):
    def test_threshold_counts_current_request_and_excludes_exact_left_edge(self):
        before = [0] * 10
        self.assertEqual(review.replay(before + [75000])["entered"], 0)
        self.assertEqual(review.replay(before + [74999]), dict(sent=11, first_trigger_ms=74.999,
                                                              entered=1, busy_arrivals=1))
        self.assertEqual(review.replay([0]*23 + [250000], count=24, ms=1)["entered"], 0)

    def test_backup_nonburst_and_quiet_period(self):
        # 10ms 간격이면 75ms에 11개가 찰 수 없지만 250ms 내 24개가 들어온다.
        times = [i*10000 for i in range(24)]
        self.assertEqual(review.replay(times, backup=False)["entered"], 0)
        self.assertEqual(review.replay(times)["first_trigger_ms"], 230)
        gate = review.Gate(11, 75)
        for stamp in times:
            gate.arrival(stamp*(review.MS//1000))
        self.assertTrue(gate.arrival(729*review.MS))
        self.assertFalse(gate.arrival(730*review.MS))

    def test_sustained_moderate_load_holds_busy_until_quiet(self):
        gate = review.Gate(11, 75)
        for _ in range(11):
            gate.arrival(0)
        for i in range(1, 31):
            self.assertTrue(gate.arrival(i*25*review.MS))
        self.assertFalse(gate.arrival(1250*review.MS))

    def test_existing_switch_matches_service(self):
        rate = review.request_rate.Routes("normal", "busy")
        switch = review.Switch("current", review.Case())
        for i in [*range(0, 1400, 11), 2000, 3010]:
            switch.arrival(i*review.MS)
            mode = rate.arrival(i/1000)
            fast, _, relief = switch.choose(i*review.MS, 4, 8, 0, "current")
            self.assertEqual(fast, mode == "busy")
            self.assertFalse(relief)

    def test_replay_recovers_send_order_without_payloads(self):
        data = dict(arrival_us=[10000, 5000, 1005], records=[[12, 200, 4], [5, 503, 1.02], [7, 200, 1.006]])
        self.assertEqual(review.sent_us(data), [0, 3980, 6000])
        data["records"].pop()
        with self.assertRaises(ValueError):
            review.sent_us(data)

    def test_invalid_parameters(self):
        for case in (dict(onset_s=3), dict(domains=0), dict(slowdown=0), dict(enter_count=1),
                     dict(enter_ms=251), dict(relief_pending=0), dict(shape="unknown")):
            with self.subTest(case=case), self.assertRaises(ValueError):
                review.Case(**case)
        for stamps in ([2, 1], [-1], [1.5]):
            with self.subTest(stamps=stamps), self.assertRaises(ValueError):
                review.replay(stamps)
        with self.assertRaises(ValueError):
            review.replay([], 1)


class DistributionTests(unittest.TestCase):
    def test_rescue_is_once_and_pending_excludes_this_batch(self):
        switch = review.Switch("reserve", review.Case(relief_pending=3))
        calls = [(4, 6), (4, 7), (3, 8), (4, 4)]
        self.assertEqual([switch.choose(0, n, active, 0, "reserve") for n, active in calls],
                         [(False, False, False), (True, True, True), (False, True, False), (False, False, False)])
        self.assertFalse(switch.gate.busy)

    def test_shrinking_cap_does_not_cancel_admissions(self):
        pool = review.Pool(profile(20), profile(10, wrong=100), review.Case(), "guard")
        part = review.Slice(1)
        for _ in range(11):
            pool.send(part, 0, 0, 0, None)
        # 11번째 요청도 도착률에 반영하고, 그 요청부터 8장 제한을 적용한다.
        self.assertTrue(pool.switch[0].gate.busy)
        self.assertEqual(pool.limit, 8)
        self.assertEqual(len(pool.nodes[0].waiting), 10)
        pool.advance(review.SECOND)
        pool.router.advance(review.SECOND)
        row = review._summary([part])
        self.assertEqual((row["correct"], row["wrong"], row["rejected"]), (0, 10, 1))
        self.assertEqual((row["extra_admissions"], row["fast_started"], row["switches"]), (2, 10, 1))
        self.assertFalse(any(pool.router.progress[0]))

    def test_fast_batch_from_previous_stage_is_not_credited(self):
        pool = review.Pool(profile(20), profile(10), review.Case(), "reserve")
        part = review.Slice(1)
        for _ in range(6):
            pool.send(part, 0, 0, 0, None)
        pool.ramp_start = review.MS
        pool.advance(3*review.MS)
        self.assertEqual(part.relief, 4)
        self.assertEqual(pool.fast_at, {})
        for _ in range(4):
            pool.send(part, 0, 4*review.MS, 0, None)
        pool.advance(review.SECOND)
        self.assertEqual(part.relief, 8)
        self.assertGreater(pool.fast_at[0], 4*review.MS)
        self.assertEqual(review._summary([review.Slice(1), part])["correct"], 10)

    def test_invalid_fast_samples(self):
        bad = profile(10)
        bad.samples[2] = []
        with self.assertRaises(ValueError):
            review.Pool(profile(20), bad, review.Case(), "reserve")
        with self.assertRaises(ValueError):
            review.Pool(profile(20), profile(10, wrong=101), review.Case(), "guard")

    def test_fault_conservation_exclusion_and_replacement(self):
        case = review.Case(seconds=40, onset_s=10, replace_s=20, domains=3, shape="spread")
        args = profile(15), profile(5), case, "reserve"
        result = review.simulate(*args, include_high=False)
        self.assertEqual(result, review.simulate(*args, include_high=False))
        json.dumps(result, allow_nan=False)
        for row in result["stages"].values():
            self.assertEqual(row["sent"], sum(row[k] for k in
                             ("correct", "wrong", "rejected", "lost_at_fault", "sent_to_dead", "timeout")))
            self.assertEqual(row["sent"], sum(row["routes"]))
        stage = result["stages"]["3"]
        windows = stage["windows"]
        self.assertEqual([w["end_s"] for w in windows], [10, 20, 30])
        self.assertGreater(windows[0]["sent_to_dead"], 0)
        self.assertEqual(windows[1]["routes"][0], 0)
        self.assertGreater(windows[2]["routes"][0], 0)
        self.assertEqual(stage["seven"]["sent"], windows[1]["sent"])
        self.assertEqual(stage["last_bad_s"], 10)
        self.assertFalse(stage["censored"])

    def test_censored_recovery_has_no_guaranteed_points(self):
        case = review.Case(seconds=30, onset_s=10, replace_s=20, shape="iid")
        row = review.simulate(profile(20, 100), profile(10, 100), case, "guard", include_high=False)["stages"]["3"]
        self.assertEqual(row["correct"], 0)
        self.assertEqual(row["last_bad_s"], 20)
        self.assertTrue(row["censored"])
        self.assertEqual(row["recovery_points_if_stage_3"], 0)

    def test_ramp_separates_gate_from_execution(self):
        for stage in ("4", "5"):
            row = review.ramp(profile(2), profile(1), review.Case(shape="spread"), "guard", stage)
            self.assertEqual(row["signal"]["hosts"], 8)
            self.assertEqual(row["first_fast"]["within_200ms"], 8)
            self.assertGreaterEqual(row["first_fast"]["worst_ms"], row["signal"]["worst_ms"])

    def test_ramp_summary_keeps_missing_workers_and_groups_by_policy(self):
        cases = [review.Case(seed=seed, relief_pending=n) for seed in (11, 22) for n in (2, 3)]
        rows = list(review.compare(profile(600), profile(10), cases, ["guard", "reserve"], ramp_only=True))
        self.assertEqual(len(rows), 6)
        self.assertTrue(all("stages" not in row for row in rows))
        groups = review.ramp_summary(rows)
        self.assertEqual(len(groups), 6)
        for item in groups:
            self.assertEqual(item["total"], 16)
            self.assertGreater(item["first_fast"]["missing_at_500ms"], 0)
            self.assertLessEqual(item["first_fast"]["within_200ms"] + item["first_fast"]["missing_at_500ms"], 16)

    def test_healthy_high_load_and_rounded_occupancy(self):
        case = review.Case(seconds=30, onset_s=10, shape="spread")
        row = review.simulate(profile(20), profile(12), case, "reserve")
        for stage, sent in (("4", 16667), ("5", 60000)):
            phase = row["stages"][stage]
            self.assertEqual(phase["sent"], sent)
            self.assertGreater(phase["rejected"], 0)
            self.assertEqual(phase["wrong"], 0)
            self.assertEqual(phase["correct_rps"], phase["correct"] / 10)
            self.assertGreater(phase["worker_occupancy"], .97)
            self.assertGreaterEqual(phase["ideal_routing_gain_pct"], 0)

    def test_measured_ceiling_counts_wrong_as_judged(self):
        rows = {"high": dict(sent=2090, correct=720, wrong=30), "peak": dict(sent=7500, correct=640, wrong=60)}
        result = review.ceiling(rows)
        self.assertEqual(result["4"]["projected_judged_rps"], 600)
        self.assertEqual(result["4"]["projected_correct_rps"], 576)
        self.assertAlmostEqual(result["4"]["full_batch_budget_ms"], 19.2)
        self.assertAlmostEqual(result["5"]["full_batch_budget_ms"], 16/3)
        rows["high"]["sent"] = 0
        with self.assertRaises(ValueError):
            review.ceiling(rows)


if __name__ == "__main__":
    unittest.main()
