"""실제 GPU 없이 부하 순서·누락·판정의 독립성을 검사한다."""
import unittest

if __package__:
    from .metal_crossover import schedule, summarize
else:
    from metal_crossover import schedule, summarize


def make_trials():
    trials = schedule(1000, [8, 10, 12.5], 541)
    for row in trials:
        row["stage"] = dict(planned=1000, sent=1000, counts=dict(ok=1000), schedule_ok=True,
                            p95_ms=90 if row["path"] == "B" else 100)
    return trials


class CrossoverTest(unittest.TestCase):
    def test_load_and_order(self):
        trials = make_trials()
        self.assertEqual([x["seconds"] for x in trials], [125, 125, 100, 100, 80, 80, 80, 80, 100, 100, 125, 125])
        self.assertEqual([x["path"] for x in trials if x["rps"] == 8], list("ABBA"))
        self.assertEqual([x["seed"] for x in trials if x["rps"] == 8], [541, 541, 542, 542])
        for row in summarize(trials):
            self.assertEqual(row["faster_both_runs"], "B")
            self.assertAlmostEqual(row["p95_ratio_geomean"], .9)
            self.assertEqual(row["counts"]["A"]["ok"], 2000)

    def test_failures_and_timeouts_cannot_win(self):
        trials = make_trials()
        trials[1]["stage"]["counts"] = dict(ok=999, timeout=1)
        row = summarize(trials)[0]
        self.assertTrue(row["schedule_ok"])
        self.assertFalse(row["all_correct"])
        self.assertIsNone(row["faster_both_runs"])
        trials[1]["stage"]["sent"] = 999
        row = summarize(trials)[0]
        self.assertFalse(row["schedule_ok"])
        self.assertIsNone(row["p95_ratio_geomean"])

    def test_order_reversal_and_missing_pair(self):
        trials = make_trials()
        trials[1]["stage"]["p95_ms"] = 120
        self.assertIsNone(summarize(trials)[0]["faster_both_runs"])
        for incomplete in (trials[:-1], trials + [trials[0]]):
            with self.assertRaises(ValueError):
                summarize(incomplete)
        trials[1]["seed"] = 2
        with self.assertRaises(ValueError):
            summarize(trials)

    def test_incomplete_photo_coverage_is_invalid(self):
        for rates in ([], [0], [8, 8], [12], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                schedule(1000, rates, 541)
