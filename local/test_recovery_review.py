"""장애 직전과 경계 뒤의 지연, 복구 시간, 세 번 중앙값의 확률을 검사한다."""
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import sys
import unittest

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import recovery_review as study
from test_endurance_projection import _perfect


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = _perfect()
        cls.base = study.ep.project(cls.samples)
        cls.report = study.review(cls.samples, cls.base)

    def test_credit(self):
        self.assertEqual(float(study.credit(0)), 8)
        self.assertEqual(float(study.credit(10)), 7.73)
        self.assertEqual(float(study.credit(290)), .27)
        self.assertEqual(study.credit(300), 0)
        self.assertEqual(study.credit(400), 0)
        for x in (-10, 25, True, 1.0):
            with self.assertRaises(ValueError):
                study.credit(x)

    def test_late_outage(self):
        for profile in ("best", "conservative"):
            cases = self.report["profiles"][profile]["scenarios"]
            self.assertEqual(len(cases), 174)
            end = next(r for r in cases if r["stage"] == "1" and r["at_s"] == 290)
            if profile == "best":
                self.assertEqual((end["stage_s"], end["through_scoring_s"], end["under_99_windows"]), (0, 0, 0))
                self.assertEqual(end["stage_total"], end["through_scoring_total"])
            else:
                self.assertEqual((end["stage_s"], end["through_scoring_s"], end["under_99_windows"]), (10, 300, 30))
                self.assertAlmostEqual(end["stage_total"] - end["through_scoring_total"], 7.73)
                self.assertEqual(cases[-1]["through_scoring_s"], 10)

    def test_exact_boundary_and_prior_window(self):
        group = study.ep._fleet(self.samples)[0]
        correct = {id(w): w.sent for rows in group.values() for w in rows}
        high = group["5"]
        self.assertEqual(high[1].sent, 60_000)
        correct[id(high[0])] = 0
        correct[id(high[1])] = 59_400
        self.assertEqual(study.last_bad(group, "5", 10, correct), (0, 0, 0))
        correct[id(high[1])] -= 1
        self.assertEqual(study.last_bad(group, "5", 10, correct), (10, 10, 1))
        self.assertEqual(study.last_bad(group, "4", 290, correct), (0, 30, 2))

    def test_median_distribution(self):
        out = study._quantiles(Counter({10: Fraction(4, 5), 30: Fraction(1, 5)}))
        self.assertEqual(out["one"]["mean"], 14)
        self.assertEqual(out["median_of_three"]["mean"], 12.08)
        self.assertEqual(out["median_of_three"]["p90"], 30)
        self.assertIsNone(study._quantiles({}))
        with self.assertRaises(ValueError):
            study._quantiles({10: 5, 30: -1})

    def test_denominators(self):
        cases = deepcopy(self.report["profiles"]["best"]["scenarios"])
        for r in cases:
            if r["stage"] == "2":
                r["stage_total"] = r["through_scoring_total"] = None
        self.assertAlmostEqual(study.distribution(cases, "time_uniform")["gradable"], 120/174)
        self.assertAlmostEqual(study.distribution(cases, "stage_uniform")["all_three_gradable"], .8**3)
        self.assertIsNotNone(study.distribution(cases, "time_uniform")["conditional"]["stage"])
        with self.assertRaises(ValueError):
            study.distribution(cases[:-1], "stage_uniform")

    def test_mismatch(self):
        for field in ("correct", "wrong", "last_bad_window_end_s", "stage_end_total"):
            with self.subTest(field=field):
                report = deepcopy(self.base)
                report["scenarios"][1][field] += 1
                with self.assertRaises(ValueError):
                    study.review(self.samples, report)
        for duplicate in (True, False):
            report = deepcopy(self.base)
            if duplicate:
                report["scenarios"][1] = report["scenarios"][0]
            else:
                report["scenarios"].pop()
            with self.assertRaises(ValueError):
                study.review(self.samples, report)


if __name__ == "__main__":
    unittest.main()
