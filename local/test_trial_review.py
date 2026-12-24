"""비교표에서 실패한 요청과 자격 밖 후보가 사라지지 않게 한다."""
from copy import deepcopy
import unittest

import trial_review as review


def example(suite="test", length=2):
    samples = {}
    for key, rate in review.RATES.items():
        seconds = 10 if key in review.CONTINUOUS else length
        if length == 10 and key in ("low", "normal", "loss", "return"):
            seconds = 4 if key == "low" else 8
        n = seconds * rate
        samples[key] = dict(sent=n, correct=n, wrong=0, failed=0, rps=rate, seconds=seconds)
    valid = dict(n=1000, correct=1000, wrong=0, timeouts=0, accuracy=1, batch=4, images_per_second=40.)
    source = dict(name="sample", trial=dict(samples=samples, policy=dict(batch=4)),
                  validations={"4": valid}, blocked_by=[])
    row = dict(fleet="guard8", candidate="sample-main", cases=20, eligible=20, all_gradable=True,
               worst_score=51., mean_score_range=[61., 62.])
    return dict(mode="local_fleet_projection_only", package_verified=True, scored_requests=2359500,
                raw_rechecked=8, source_state=dict(mode="L4", suite=suite, bundle="test"), source_complete=True,
                excluded={}, evidence={"sample-main": source}, rows=[row])


class Sensitivity(unittest.TestCase):
    def test_busy_measurement_is_an_independent_prerequisite(self):
        import l4_projection
        from fractions import Fraction
        data = example("routed", length=10)
        v = data["evidence"]["sample-main"]["validations"]["4"]
        with self.assertRaises(ValueError):
            review.compare([data])
        v["busy"] = dict(v, correct=949, wrong=51, accuracy=.949)
        result = review.compare([data])["rows"][0]
        self.assertFalse(result["perfect"])
        self.assertFalse(result["comparable"])
        for stage in ("high", "peak", "normal"):
            self.assertEqual(l4_projection.target("sample", stage, {4: v}, dict(correct=8, judged=8), True),
                             Fraction(1) if stage == "normal" else Fraction(949, 1000))
        v["busy"].update(correct=950, wrong=50, accuracy=.95)
        self.assertTrue(review.compare([data])["rows"][0]["comparable"])
        v["busy"]["batch"] = 3
        with self.assertRaises(ValueError):
            review.compare([data])

    def test_three_outcomes(self):
        first, second = example(), example("long", 10)
        intact = review.compare([first, second])
        self.assertEqual(len(intact["rows"]), 2)
        self.assertEqual(intact["by_peak_seconds"]["10"]["perfect"], ["long/sample-main"])
        peak = second["evidence"]["sample-main"]["trial"]["samples"]["peak"]
        peak.update(correct=61, failed=7439)
        reduced = review.compare([first, second])
        self.assertEqual(reduced["by_peak_seconds"]["10"]["perfect"], [])
        self.assertEqual(reduced["rows"][1]["peak_correct_per_s"], 6.1)
        self.assertEqual(reduced["rows"][1]["http_accuracy"], 1.)
        self.assertEqual(reduced["rows"][1]["http_failed"], 7439)
        self.assertEqual(reduced["rows"][1]["transition"]["correct"], 660)
        peak.update(correct=61, wrong=4, failed=7435)
        self.assertEqual(review.compare([second])["rows"][0]["http_wrong"], 4)

    def test_accuracy_below_floor(self):
        data = example()
        check = data["evidence"]["sample-main"]["validations"]["4"]
        check.update(correct=949, wrong=51, accuracy=.949)
        result = review.compare([data])
        self.assertIsNone(result["by_peak_seconds"]["2"]["most_peak_correct"])
        self.assertIsNone(result["rows"][0]["simulated_worst"])
        check.update(correct=950, wrong=50, accuracy=.95)
        self.assertTrue(review.compare([data])["rows"][0]["comparable"])
        data["rows"][0].update(eligible=19, all_gradable=False)
        self.assertFalse(review.compare([data])["rows"][0]["comparable"])

    def test_mixed_sources_or_missing(self):
        base = example()
        with self.assertRaises(ValueError):
            review.compare([base, base])
        for obj in (dict(package_verified=False), dict(raw_rechecked=0), dict(rows=[]),
                    dict(source_state={"mode": "rehearsal", "suite": "test", "bundle": "test"})):
            with self.assertRaises(ValueError):
                review.compare([dict(base, **obj)])
        altered = deepcopy(base)
        altered["evidence"]["sample-main"]["trial"]["samples"]["peak"]["sent"] -= 1
        with self.assertRaises(ValueError):
            review.compare([altered])


if __name__ == "__main__":
    unittest.main()
