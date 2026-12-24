"""인터넷 연결과 GPU 없이 실행하는 부하 모델 및 채점 회귀 테스트."""
import unittest
from unittest.mock import patch

import simulate
from capacity import Outage, Pool, STAGES
from simulate import percentiles, points, recovery


class PoolTests(unittest.TestCase):
    def test_waiting_limit_and_release(self):
        pool = Pool(1, 2, 1)
        self.assertEqual(pool.reserve(0), (200, 0.5))
        self.assertEqual(pool.reserve(0.25), (200, 0.75))
        self.assertEqual(pool.reserve(0.3), (503, 0))
        self.assertEqual(pool.reserve(0.5), (200, 1))

    def test_healthy_target_keeps_serving(self):
        pool = Pool(2, 2, 0, Outage(0.25, 0, 1))
        self.assertEqual(pool.reserve(0), (502, 0.25))
        self.assertEqual(pool.reserve(0.25), (200, 0.5))
        self.assertEqual(pool.reserve(0.5), (503, 0))
        self.assertEqual(pool.reserve(1.25), (200, 0.5))
        self.assertEqual(pool.reserve(1.25), (200, 0.5))

    def test_lost_pending_requests_do_not_survive_replacement(self):
        pool = Pool(1, 1, 1, Outage(0.25, 0.25, 0.5))
        self.assertEqual(pool.reserve(0), (502, 0.25))
        self.assertEqual(pool.reserve(0.125), (502, 0.125))
        self.assertEqual(pool.reserve(0.25), (502, 0))
        self.assertEqual(pool.reserve(0.5), (503, 0))
        self.assertEqual(pool.reserve(0.75), (200, 1))

    def test_bad_settings(self):
        for params in [(9, 1, 1), (0, 2, 1), (2, 0, 1), (1, 1, -1), (1, float("nan"), 0)]:
            with self.assertRaises(ValueError):
                Pool(*params)
        with self.assertRaises(ValueError):
            Outage(10, 2, 1)


class ScoreTests(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(sum(s for _, _, s in STAGES), 37 * 60)
        self.assertEqual([rpm * s // 60 for _, rpm, s in STAGES],
                         [200, 500, 9000, 50000, 500000, 1800000, 600])

    def test_last_bad_window(self):
        self.assertEqual(recovery([[100, 99], [100, 98], [100, 100]], 1), (20, False))
        self.assertEqual(recovery([[100, 100]], .95), (10, True))
        self.assertEqual(recovery([[100, 99]], 1), (0, False))

    def test_percentiles_and_cost(self):
        self.assertEqual(percentiles({2000: 4, 1000: 95, 8000: 1}),
                         {"p50_ms": 1, "p95_ms": 1, "p99_ms": 2})
        self.assertAlmostEqual(points(0.01, 20, 3), 40 / 3)
        self.assertAlmostEqual(points(0.001, 5, 4), 3.75)

    def test_full_flow_on_short_schedule(self):
        schedule = [("warmup", 60, 10), ("1", 60, 10), ("2", 120, 10), ("3", 60, 10),
                    ("4", 60, 10), ("5", 60, 10), ("idle", 60, 10)]
        with patch.object(simulate, "STAGES", schedule):
            report = simulate.simulate(1, 1, 0, "3", 0, 0, 10, 1)
            self.assertEqual(report["normal_mean_success"], .875)
            self.assertEqual(report["stages"]["3"]["http_503"], 10)
            self.assertEqual(report["last_bad_window_end_s"], 10)
            self.assertEqual(report["p95_ms"], 1000)
            self.assertAlmostEqual(report["scored_usd_per_1000_correct"],
                                   (0.989 + 0.0225) * 50 / 3600 * 1000 / 40, places=6)
            self.assertIsNone(simulate.simulate(1, 1, 0, "3", 0, 0, 10, .94)["estimated_total"])
            late = simulate.simulate(1, .05, 0, "3", 0, 0, 10, 1)
            self.assertIsNone(late["estimated_total"])
            self.assertEqual(late["stages"]["2"]["http_502"], 1)
            self.assertEqual(late["stages"]["4"]["timeout"], 1)


if __name__ == "__main__":
    unittest.main()
