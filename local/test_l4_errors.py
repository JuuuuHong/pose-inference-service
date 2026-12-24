"""오차 집계의 등호, 비정상 좌표, 중복과 분모 처리를 확인한다."""
import math
import unittest

import l4_errors as errors


TOL = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25)


class ErrorTest(unittest.TestCase):
    def test_boundary(self):
        rows = [(3.5, 25), (math.nextafter(3.5, 4), 25), (1, 25.1), (4, 26)]
        result = errors.analyze({"a": rows}, TOL)["summary"]["a"]
        self.assertEqual(result["wrong"], 3)
        self.assertEqual(result["within_last_tenth"], 1)
        self.assertEqual((result["xy_only"], result["xyz_only"], result["both"]), (1, 1, 1))

    def test_overlap(self):
        bad, ok = (4., 0.), (0., 0.)
        report = errors.analyze({"a": [bad, ok, bad], "b": [bad, bad, ok]}, TOL)
        self.assertEqual(report["overlap"], [dict(a="a", b="b", a_only=1, b_only=1, same_failures=1)])
        self.assertEqual(report["wrong_run_histogram"], {1: 2, 2: 1})
        self.assertEqual(report["distinct_wrong"], 3)
        self.assertNotIn("predictions", report)

    def test_mean_and_units(self):
        zero = dict(k2=[[0, 0]] * 133, k3=[[0, 0, 0]] * 133)
        got = errors.distances([([[3., 4.]] * 133, [[0., 0., .003]] * 133)], [zero])
        self.assertEqual(got[0][0], 5.)
        self.assertAlmostEqual(got[0][1], 3.)
        for invalid in [[], [[True, 4]] * 133, [[0, float("nan")]] * 133, [[1]] * 133]:
            with self.assertRaises(ValueError):
                errors.distances([(invalid, zero["k3"])], [zero])

    def test_not_comparable(self):
        for rows in ({}, {"a": [(0, 0)], "b": [(0, 0)] * 2}, {"a": [(0, math.nan)]}):
            with self.assertRaises(ValueError):
                errors.analyze(rows, TOL)
