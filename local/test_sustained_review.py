"""정답 전체, 과부하, 일부 누락과 분모 변경을 독립적으로 확인한다."""
from copy import deepcopy
import unittest

import sustained_http as bench
from sustained_review import compare, review


def stats(n, fail=0):
    counter = bench.Stats(n)
    counter.sent = n
    counter.outcomes.update(ok=n - fail, http_error=fail)
    counter.status[200] = n - fail
    counter.status[503] = fail
    if n > fail:
        counter.ok_ms.append(20)
    return counter.report()


def result(fail=0, worker=0):
    plan = bench.describe(worker)
    stages, windows = [], []
    for part, row in zip(bench.segments(worker), plan["stages"], strict=True):
        missing = fail if part.name == "5" else 0
        stages.append(dict(row, **stats(row["planned"], missing)))
        for t in range(0, part.seconds, 10):
            count = part.before(t + 10) - part.before(t)
            windows.append(dict(stage=part.name, start_s=part.start + t, seconds=10,
                                **stats(count, missing if t == 0 else 0)))
    return dict(state="finished", elapsed_s=2220, plan=plan, stages=stages, windows=windows, settings={},
                interval_s=10, measured=stats(plan["measured_planned"], fail), schedule_ok=True,
                all_correct=not fail, batches={"1": plan["planned"] - fail}, batch=4, queue=1, peak_inflight=8)


class SustainedReviewTest(unittest.TestCase):
    def test_full_and_overloaded_runs_are_distinct(self):
        data = compare([result(), result(1000)])
        self.assertEqual(data["exact_runs"], [0])
        full, limited = data["runs"]
        self.assertEqual(full["measured"]["planned"], 294938)
        self.assertEqual(limited["measured"]["accuracy"], 1)
        self.assertLess(limited["measured"]["success_rate"], 1)
        self.assertLess(limited["five_stage_success_mean"], 1)
        self.assertEqual(limited["stages"][5]["below_99_windows"], 1)
        self.assertEqual(limited["stages"][5]["last_miss_end_s"], 10)
        self.assertNotIn("score", full)

    def test_reject_missing_windows_unsent_rows_and_ambiguous_flags(self):
        source = result()
        for change in (lambda r: r["windows"].pop(1), lambda r: r["windows"].append(r["windows"][-1]),
                       lambda r: r["windows"][0].update(sent=0), lambda r: r.update(schedule_ok=False),
                       lambda r: r.update(state="running"), lambda r: r.update(all_correct=False),
                       lambda r: r["stages"][3].update(accuracy=.85), lambda r: r["measured"].update(p95_ms=50000),
                       lambda r: r["windows"][8].update(late_over_1s=1), lambda r: r.update(batches={})):
            bad = deepcopy(source)
            change(bad)
            with self.assertRaises(ValueError):
                review(bad)

    def test_cannot_compare_different_worker_partitions(self):
        with self.assertRaises(ValueError):
            compare([result(), result(worker=1)])
        with self.assertRaises(ValueError):
            compare([])
