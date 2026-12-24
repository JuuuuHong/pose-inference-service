"""송신자 주기, 미결 수, 장애 중 손실과 대기열 동작을 독립적으로 확인한다."""
import unittest
from collections import Counter
from dataclasses import replace

import balance_review as br
from score_frontier import Policy, Pool, Window, percentiles_ms


class SenderTests(unittest.TestCase):
    def test_complete_load_and_equal_sender_counts(self):
        for stage, duration in br.SECONDS.items():
            expected = duration * br.LOAD[stage][0] // 60
            for shape in br.SHAPES:
                rows = list(br.arrivals(stage, shape, duration))
                self.assertEqual(len(rows), expected)
                self.assertEqual(set(Counter(i for _, i in rows).values()), {expected // 15})
                self.assertEqual(rows, sorted(rows))
                self.assertLess(rows[-1][0], duration * br.SECOND)

    def test_only_incomplete_cycle_is_clipped(self):
        for shape in br.SHAPES:
            sent = list(br.arrivals("3", shape, 300))
            self.assertEqual(len(sent), 50_000)
            self.assertLess(sent[-1][0], 300 * br.SECOND)
            self.assertEqual(set(Counter(s for _, s in sent).values()), {3333, 3334})
        sent = list(br.arrivals("3", "spread", 1))
        self.assertEqual([t for t, _ in sent], [k * 6 * br.TICKS for k in range(167)])

    def test_simultaneous_and_independent_arrivals(self):
        rows = list(br.arrivals("2", "together", 9))
        self.assertEqual(len({t for t, _ in rows}), 10)
        a = list(br.arrivals("2", "independent", 9))
        self.assertEqual(a, list(br.arrivals("2", "independent", 9)))
        self.assertNotEqual(a, list(br.arrivals("2", "independent", 9, seed=44)))


class RoutingTests(unittest.TestCase):
    def test_round_robin_skips_only_the_excluded_host(self):
        router = br.Routing(br.RR, br.Trial("1"))
        router.progress[0][1] = 3
        self.assertEqual([router.choose(0, 4) for _ in range(14)], [0, 1, 2, 3, 5, 6, 7] * 2)

    def test_lor_outstanding_is_per_observer_and_expires(self):
        router = br.Routing(br.LOR, br.Trial("1", domains=3, aligned=True))
        router.hold(0, 0, 0, 100)
        router.advance(99)
        self.assertEqual(router.choose(0, None), 1)
        self.assertEqual(router.choose(1, None), 0)
        router.advance(100)
        self.assertEqual(router.progress[0][0], 0)
        router.progress[0] = [2, 2, 1, 2, 2, 0, 2, 2]
        self.assertEqual(router.choose(0, 5), 2)
        self.assertEqual(router.choose(0, None), 5)

    def test_invalid_trial(self):
        for opts in (dict(stage="6"), dict(stage="3", fault=8), dict(stage="1", slower_pct=31),
                     dict(stage="2", domains=0), dict(stage="5", failure_ms=-10), dict(stage="3", reject_ms=20),
                     dict(stage="4", full_stage=True), dict(stage="3", reference_waiting=4)):
            with self.assertRaises(ValueError):
                br.Trial(**opts)


class SimulationTests(unittest.TestCase):
    def test_one_observer_no_feedback_matches_original_frontier(self):
        pilot = br.pilot()
        for stage in ("1", "3", "4"):
            trial = br.Trial(stage, profile="fixed4", reject_ms=0)
            result = br.simulate(trial, br.LOR)["healthy"]
            single = Pool(Policy(), pilot["ms"]["fp16"], pilot["wrong"]["fp16"], pilot["denominator"])
            record = Window(result["sent"])
            single.block(record, 0, 60 * br.SECOND // br.LOAD[stage][0], 8, False, False, fast=False)
            single.advance((br.SECONDS[stage] + 10) * br.SECOND)
            self.assertEqual(result["correct"], record.checked_count())
            self.assertEqual(result["wrong"], record.wrong)
            self.assertEqual(result["rejected"], record.rejected)
            self.assertEqual(result["p95_ms"], percentiles_ms(record.correct)["p95_ms"])
            self.assertEqual(result["dispatches"], single.batches)

    def test_healthy_reference_slow_hosts_and_synchronized_load(self):
        trial = br.Trial("1", "reference", slower_pct=30)
        data = br.simulate(trial, br.RR)["healthy"]
        self.assertEqual(data["correct"], 150)
        self.assertEqual(data["queue_p95_ms"], 0)
        self.assertAlmostEqual(data["p95_ms"], 500 / .7, places=3)
        burst = br.simulate(replace(trial, shape="together", reference_waiting=0), br.RR)["healthy"]
        self.assertEqual(burst["rejected"], 70)
        self.assertEqual(burst["correct"], 80)

    def test_failed_host_loss_is_distinct_from_already_running_work(self):
        trial = br.Trial("3", "reference", fault=0, failure_ms=10_000)
        data = br.simulate(trial, br.RR)
        # 0번의 20번째 500ms 작업은 정확히 10초에 완료된다. 6ms 늦게 시작한 1번은 아직 실행 중이다.
        self.assertEqual(data["before"]["lost_at_fault"], 1)
        self.assertEqual(br.simulate(replace(trial, fault=1), br.RR)["before"]["lost_at_fault"], 2)
        self.assertEqual(data["before"]["sent_to_dead"], 0)
        self.assertEqual(data["detecting"]["sent_to_dead"], data["detecting"]["target_requests"][0])
        self.assertEqual(data["excluded"]["target_requests"][0], 0)
        self.assertEqual(data["excluded"]["sent_to_dead"], 0)
        for part in data.values():
            self.assertEqual(part["sent"], sum(part[k] for k in ("correct", "wrong", "rejected", "timeout",
                                                                  "lost_at_fault", "sent_to_dead")))

    def test_blackhole_and_fast_failure_do_not_have_the_same_lor_loss(self):
        crash = br.Trial("3", fault=0, slower_pct=30)
        immediate = br.paired(crash)
        held = br.paired(replace(crash, failure_ms=10_000))
        self.assertEqual(immediate["rr"], held["rr"])
        self.assertGreater(immediate["lor"]["detecting"]["dead_pct"], 50)
        self.assertLess(held["lor"]["detecting"]["dead_pct"], 1)

    def test_mixed_connections_repeat_under_both_algorithms(self):
        trial = br.Trial("3", domains=3, mixed=True, shape="independent", slower_pct=30)
        pair = br.paired(trial)
        self.assertEqual(pair, br.paired(trial))
        self.assertEqual(pair["lor"]["healthy"]["sent"], pair["rr"]["healthy"]["sent"])
        self.assertNotEqual(pair["lor"], br.simulate(replace(trial, mixed=False), br.LOR))

    def test_full_stage_aggregates_all_sent_and_confines_recovery_to_post_crash(self):
        pair = br.paired(br.Trial("3", shape="independent", fault=0, domains=3, full_stage=True))
        for cohort in pair["full_fault"].values():
            self.assertEqual(cohort["sent"], 50_000)
            self.assertEqual(len(cohort["windows"]), 30)
            self.assertEqual(sum(ok for _, ok in cohort["windows"]), cohort["correct"])
            bad = [i for i, (sent, ok) in enumerate(cohort["windows"][1:], 1) if ok / sent < .99]
            self.assertEqual(cohort["last_bad_window_end_s"], max(bad, default=0) * 10)
            self.assertEqual(cohort["recovery_censored"], 29 in bad)

    def test_both_target_group_options_pass_policy_checks(self):
        result = br.validate_template()
        self.assertEqual(set(result["alternatives"]), {br.RR, br.LOR})
        self.assertEqual(result["exclusion"], {"fast_failure_s": [5, 10], "no_reply_s": [7, 12]})
        self.assertEqual(result["alternatives"][br.RR], result["alternatives"][br.LOR])


if __name__ == "__main__":
    unittest.main()
