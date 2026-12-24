import unittest

from score_targets import LOAD, points_at, report, scenario, transmission


class ScoreTargetsTests(unittest.TestCase):
    def test_transmission_units_and_percentile_order(self):
        wire = transmission([1250000, 1250000, 2500000, 3750000])
        self.assertEqual(wire["payload_ms"], [1., 3., 3.])
        self.assertAlmostEqual(wire["geometric_mean_ms"], 9**(1/3))
        self.assertEqual(points_at([1, 1, 1], 95.44), 95.44)
        self.assertEqual(points_at([10, 10, 10], 95.44), 91.69)
        self.assertEqual(points_at([.01]*3, 95.44), 102.94)

    def test_current_conditions_and_optimistic_transition(self):
        plans = report([157000]*1000)["scenarios"]
        current = plans["current"]
        self.assertAlmostEqual(current["scored_usd"], 7.9345*29/60)
        self.assertEqual(current["all_correct_1ms"], 95.44)
        self.assertEqual(current["steady_needed_per_gpu"], 750)
        self.assertAlmostEqual(current["steady_needed_per_gpu_after_loss"], 6000/7)
        self.assertLess(current["payload_only_points"], 100)
        self.assertGreater(current["required_gbps_payload_only"], 10)
        self.assertIsNone(plans["single_idle"]["steady_needed_per_gpu_after_loss"])
        self.assertGreater(plans["immediate_scaling"]["all_correct_1ms"], 95.44)

    def test_invalid_cost_and_samples(self):
        for sizes in ([], [0], [True], [-5]):
            with self.assertRaises(ValueError):
                transmission(sizes)
        for n in (0, True, 9):
            with self.assertRaises(ValueError):
                scenario(dict.fromkeys(LOAD, n), 2, {})
        with self.assertRaises(ValueError):
            points_at([0, 1, 10], 95)
