"""검증량 경계, 반복 사진 오답, 10초 창 확률과 기존 모의 응답 수를 대조한다."""
import json
import math
import unittest
from itertools import product

import accuracy_review as ar


class BoundTests(unittest.TestCase):
    def test_exact_single_setting_bounds(self):
        for n, e in ((24, 0), (64, 0), (64, 1), (1000, 0), (1000, 1)):
            for alpha in (.05, .01, .005):
                p = ar.cp_upper(n, e, alpha)
                cdf = sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(e + 1))
                self.assertAlmostEqual(cdf, alpha, places=12)
        self.assertLess(ar.cp_upper(64), .05)
        self.assertGreater(ar.cp_upper(64, 1), .05)
        self.assertAlmostEqual(ar.cp_upper(1000), .002991249545095, places=12)

    def test_least_sample_count_is_minimal(self):
        for desired, errors, alpha, n in ((.01, 0, .05, 299), (.01, 1, .05, 473), (.05, 0, .05, 59),
                                           (.05, 1, .05, 93), (.01, 0, .005, 528), (.01, 1, .005, 740)):
            self.assertEqual(ar.minimum_n(desired, errors, alpha), n)
            self.assertLessEqual(ar.cp_upper(n, errors, alpha), desired)
            self.assertGreater(ar.cp_upper(n - 1, errors, alpha), desired)

    def test_finite_upper_matches_direct_hypergeometric_enumeration(self):
        for population, n, e in ((18, 8, 1), (31, 9, 0), (24, 24, 1), (24, 24, 0), (20, 1, 0)):
            valid = []
            for bad in range(population + 1):
                num = sum(math.comb(bad, k) * math.comb(population - bad, n - k) for k in range(e + 1))
                if 20 * num >= math.comb(population, n):
                    valid.append(bad)
            self.assertEqual(ar.finite_upper(n, e, population), max(valid))

    def test_finite_sample_count_inverts_upper_bound(self):
        for target in (.001, .01, .05):
            n = ar.finite_clean_n(target)
            self.assertLessEqual(ar.finite_upper(n) / ar.POPULATION, target)
            self.assertGreater(ar.finite_upper(n - 1) / ar.POPULATION, target)

    def test_input_checks(self):
        for args in ((0, 0), (64, 2), (64, -1), (64, 0, 1)):
            with self.assertRaises(ValueError):
                ar.cp_upper(*args)
        with self.assertRaises(ValueError):
            ar.minimum_n(0)
        with self.assertRaises(ValueError):
            ar.finite_upper(ar.POPULATION + 1)
        with self.assertRaises(ValueError):
            ar.repeated("1", 0)


class RecoveryTests(unittest.TestCase):
    def test_first_stage_after_fault_has_483_remaining_requests(self):
        p = ar.cp_upper(1000)
        self.assertEqual(sum(ar.window_counts("1")[1:]), 483)
        self.assertAlmostEqual(ar.independent("1", p)["any_later_bad"], 1 - (1 - p) ** 483)
        self.assertAlmostEqual(ar.target_for_recovery("1"), 1 - .95 ** (1 / 483))
        self.assertEqual(ar.independent("2", 0)["mean_recovery_points"], 7.73)

    def test_same_marginal_error_can_have_different_last_bad_times(self):
        self.assertGreater(ar.independent("2", .001)["any_later_bad"], .4)
        self.assertEqual(ar.repeated("2", 1000)["any_later_bad"], 0)
        self.assertEqual(ar.repeated("2", 64)["mean_last_bad_s"], 540)
        self.assertEqual(ar.repeated("3", 64)["mean_recovery_points"], 0)
        self.assertAlmostEqual(ar.repeated("1", 1000)["any_later_bad"], .483)

    def test_recovery_inverse_and_exact_window_counts(self):
        for stage, target in zip(ar.STAGES, (28210, 11151, 670)):
            rpm, seconds = ar.sf.LOAD[stage]
            self.assertEqual(sum(ar.window_counts(stage)), rpm * seconds // 60)
            p = ar.target_for_recovery(stage)
            self.assertAlmostEqual(ar.independent(stage, p)["any_later_bad"], .05, places=8)
            self.assertEqual(ar.minimum_n(p), target)

    def test_two_batch_mixture_matches_explicit_independent_outcomes(self):
        # 97건은 정답 고정, 나머지 세 장은 서로 다른 두 오답률을 적용한다.
        probabilities = [.07, .07, .15]
        exact = sum(math.prod(p if event else 1 - p for p, event in zip(probabilities, events))
                    for events in product((False, True), repeat=3) if sum(events) > 1)
        mixture = ar.mixed_bad(100, {"a": 97, "b": 2, "c": 1}, {"a": 0., "b": .07, "c": .15})
        self.assertAlmostEqual(mixture, exact)

    def test_failures_consume_the_error_allowance(self):
        self.assertEqual(ar.mixed_bad(100, {"a": 99}, {"a": 0}), 0)
        self.assertEqual(ar.mixed_bad(100, {"a": 98}, {"a": 0}), 1)
        self.assertAlmostEqual(ar.mixed_bad(100, {"a": 99}, {"a": .01}), 1 - .99 ** 99)
        self.assertEqual(ar.mixed_bad(17, {"a": 16}, {"a": 0}), 1)


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = ar.review()

    def test_full_batches_exclude_partial_group_and_duplicate_tests(self):
        entries = self.report["validation_plan"]["lanes"]
        self.assertEqual(len(entries), 10)
        for row in entries.values():
            n = row["distinct_full_batch_images"]
            self.assertEqual(n % row["batch"], 0)
            self.assertLessEqual(n, row["including_matching_tail_positions"])
            self.assertLessEqual(row["including_matching_tail_positions"], ar.l4_plan.COUNT)
        self.assertEqual(entries["fp16-b8"]["distinct_full_batch_images"], 1000)
        self.assertEqual(entries["fp32-b1"]["distinct_full_batch_images"], 1000)
        if 3 in ar.l4_plan.ADAPTIVE_CHECKS:
            self.assertEqual(entries["fp16-b3"]["distinct_full_batch_images"], 999)

    def test_legacy_counts_and_simulated_batch_coverage(self):
        raw = json.loads((ar.METRICS / "score-frontier-20261223.json").read_text(encoding="utf-8"))
        old = raw["baseline"]["by_fault_stage"][2]
        fixed = self.report["strategies"]["fixed4"]
        for key in ("correct", "wrong", "failed"):
            self.assertEqual(fixed["legacy"][key], old[key])
        for policy in self.report["strategies"].values():
            baseline = policy["legacy"]
            judged = sum(sum(row.values()) for row in policy["judged_by_stage_and_batch"].values())
            self.assertEqual(judged, baseline["correct"] + baseline["wrong"])
            self.assertEqual(judged + baseline["failed"], ar.sf.REQUESTS)
            self.assertGreater(policy["unmeasured_judged_by_stage"]["3"], 25_000)
            self.assertEqual(policy["bad_windows_even_if_all_responses_correct"]["5"], 30)

    def test_batch_three_inverse_depends_on_other_batch_errors(self):
        for policy in self.report["strategies"].values():
            risks = policy["stage3_b3_only_change"]
            self.assertGreater(risks["others_at_point"]["minimum_clean_n95"], 1000)
            self.assertLess(risks["others_clean"]["minimum_clean_n95"], 1000)
            self.assertLess(risks["b3_clean"]["any_later_bad"], .05)
            for name in ("others_at_point", "others_clean"):
                n = risks[name]["minimum_clean_n95"]
                self.assertLessEqual(ar.cp_upper(n), risks[name]["ceiling"])
                self.assertGreater(ar.cp_upper(n - 1), risks[name]["ceiling"])

    def test_planned_samples_are_not_added_to_the_same_pilot_images(self):
        plan = self.report["validation_plan"]
        self.assertGreaterEqual(plan["additional_evaluations_excluding_first_64"],
                                plan["additional_evaluations_if_clean"]["mean99"])
        for row in plan["lanes"].values():
            self.assertLessEqual(row["planned_outside_first_64"], ar.l4_plan.COUNT - self.report["intervals"][1]["distinct"])
            self.assertGreaterEqual(row["if_clean"]["batch_any_error_upper_95"], row["if_clean"]["cp_upper_95"])
            self.assertGreaterEqual(row["mean99_one_error"]["min_full_target"], 740)

    def test_conditional_accuracy_cost_and_success_have_different_denominators(self):
        for policy in self.report["strategies"].values():
            perfect, wrong = (policy["sensitivity"][key] for key in ("all_clean", "one_per_64"))
            self.assertAlmostEqual(perfect["expected_accuracy"], 1.)
            self.assertAlmostEqual(wrong["expected_accuracy"], 63 / 64)
            self.assertLess(perfect["stage_success"]["5"], .05)
            self.assertAlmostEqual(wrong["usd_per_1000_at_expected_count"],
                                   perfect["usd_per_1000_at_expected_count"] * 64 / 63)
            self.assertAlmostEqual(wrong["cost_points_at_expected_count"] - perfect["cost_points_at_expected_count"],
                                   20 * math.log10(63 / 64) / 3)


if __name__ == "__main__":
    unittest.main()
