"""실제 부하를 만들지 않고 짧은 부하표로 복구·비용 계산의 경계를 검증한다."""
import math
import unittest
from unittest.mock import patch

import optimize
import simulate


def schedule():
    return [(name, 60, 60) for name in ("warmup", "1", "2", "3", "4", "5")] + [("idle", 60, 180)]


class RecoveryAndCostTests(unittest.TestCase):
    def test_end_of_stage_cannot_prove_recovery(self):
        with patch.object(simulate, "STAGES", schedule()):
            result = simulate.simulate(1, 2, 0, "5", 30, 0, 60, 1)
        self.assertTrue(result["recovery_censored"])
        self.assertEqual(result["recovery_points_range"], [0, 7.2])
        self.assertEqual(result["score_components"]["resilience"], 13.2)
        self.assertEqual(result["conservative_resilience"], 6)
        self.assertAlmostEqual(result["estimated_total"] - result["conservative_total"], 7.2)

    def test_recovered_or_below_accuracy_cutoff(self):
        with patch.object(simulate, "STAGES", schedule()):
            recovered = simulate.simulate(1, 2, 0, "5", 30, 0, 10, 1)
            failed = simulate.simulate(1, 2, 0, "5", 30, 0, 10, .94)
        self.assertEqual(recovered["recovery_points_range"], [7.73, 7.73])
        self.assertFalse(recovered["recovery_censored"])
        self.assertEqual(recovered["estimated_total"], recovered["conservative_total"])
        self.assertIsNone(failed["estimated_total"])
        self.assertIsNone(failed["conservative_total"])
        self.assertEqual(failed["scored_usd"], recovered["scored_usd"])

    def test_optimization_uses_the_lower_bound(self):
        # 정확도가 95%이면 지연·과부하가 없어도 99% 복구 기준에는 미달한다.
        with patch.object(simulate, "STAGES", schedule()):
            trial = optimize.evaluate(8, 1, 30, .95, onset=30)
        for case in trial["scenarios"]:
            self.assertTrue(case["censored"])
            self.assertAlmostEqual(case["stage_end_total"] - case["total"], 7.2)

    def test_failed_validation_reports_only_the_retained_config(self):
        def fake_trial(minimum, queue, rate, accuracy, *, onset=0, reserve=False):
            # 하한 2대가 탐색에서 이기지만, 검증에서만 복구가 늦어지는 경우다.
            candidate = minimum == 2
            score = (45 if onset else 60) if candidate else 50
            recovery = 20 if candidate and onset else 10
            row = dict(boot=300, stage="3", resilience=10, recovery=recovery, censored=False)
            return dict(onset=onset, minimum=minimum, queue=queue, reserve=reserve,
                        worst=score, average=score, scenarios=[row])

        with patch.object(optimize, "evaluate", fake_trial), patch("builtins.print"):
            result = optimize.search(30, 1)
        self.assertFalse(result["validation"][0]["passed"])
        self.assertEqual(result["winner"]["minimum"], 8)
        self.assertEqual(result["verified_worst"], 50)

    def test_uncapped_threshold_uses_unclipped_cost(self):
        hourly = 2 * simulate.GPU_HOURLY + simulate.ALB_HOURLY
        scored = hourly * 29 / 60
        limits = simulate.score_limits(scored, hourly / 60, 2359500)
        self.assertEqual(limits["all_correct_cost_points"], 20)
        cost = -20 * math.log10(scored / 2359.5) / 3
        idle = -5 * math.log10(hourly / 60) / 4
        latency = 15 * (1 - math.log10(limits["uncapped_latency_geomean_ms_for_100"]) / 4)
        self.assertGreater(cost, 20)
        self.assertAlmostEqual(60 + cost + idle + latency, 100, places=4)


if __name__ == "__main__":
    unittest.main()
