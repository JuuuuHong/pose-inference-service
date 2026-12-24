"""명세 채점 예시, 실측 기반 배치 처리, 장애 경계와 전체 발송 수를 확인한다."""
import json
import math
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import score_frontier as sf
from score_frontier import LOAD, SECOND, TICKS, Policy, Pool, Window, grade


def window(sent=100, ok=100, us=1000, wrong=0):
    return Window(sent, Counter({us: ok}) if ok else Counter(), wrong, sent - ok - wrong)


def perfect():
    return {s: [window()] for s in LOAD}


class Scoring(unittest.TestCase):
    def test_chapter_ten_examples(self):
        stages = {s: [Window(2000, Counter({100_000: 600, 1_000_000: 400}), wrong=2, rejected=998)]
                  for s in LOAD}
        stages["5"] = [window(1000, n, us=8_000_000, wrong=2) for n in (733, 734, 733)] + [window(1000, 1000)]
        result = grade(stages, "5", 0, .72, .01, security=12, operations=4)
        self.assertEqual(result["points"], dict(success=10., accuracy=4.99, p50_ms=2.5, p95_ms=1.25,
                                                p99_ms=1.25, fault_success=9.6, recovery=7.2, cost=6.67,
                                                sustainability=2.5, security=8, operations=4))
        self.assertEqual(result["conservative_total"], 57.96)
        self.assertEqual(result["last_bad_window_end_s"], 30)
        self.assertFalse(result["recovery_censored"])

    def test_uncapped_logarithms_and_item_rounding(self):
        stages = {s: [window(100, 100, 100)] for s in LOAD}
        result = grade(stages, "5", 0, .0000005, .00001)
        self.assertEqual(result["points"]["cost"], 40.)
        self.assertEqual(result["points"]["sustainability"], 6.25)
        self.assertEqual(result["points"]["p99_ms"], 6.25)
        self.assertEqual(result["conservative_total"], 125.)
        stages["1"] = [window(40, 1, 100)]
        result = grade(stages, "5", 0, 10, 10)
        self.assertLess(result["points"]["cost"], 0)
        self.assertEqual(result["points"]["success"], 15.13)
        self.assertEqual(result["points"]["sustainability"], -1.25)
        self.assertEqual(result["conservative_total"], round(sum(result["points"].values()), 2))

    def test_stage_mean_and_pooled_correct_latency(self):
        stages = perfect()
        stages["1"] = [window(1_000_000, 100, 9_000_000)]
        stages["2"] = [window(100_000, 100_000, 50_000)]
        stages["3"] = [window(1_000_000, 1_000_000, 8_000_000)]
        result = grade(stages, "3", 0, 1, 1)
        self.assertAlmostEqual(result["normal_mean_success"], .750025)
        self.assertEqual(result["points"]["success"], 15)
        self.assertEqual([result[k] for k in ("p50_ms", "p95_ms", "p99_ms")], [50, 50, 50])
        self.assertEqual(result["failed"], 999900)
        self.assertEqual(result["accuracy"], 1.)
        self.assertEqual(result["correct"], 1100300)

    def test_practice_percentile_ties(self):
        # 연습 도구에서 20개 중 p95는 round(19.5)인 20번째이며 p50은 round(10.5)이다.
        hist = Counter({i * 1000: 1 for i in range(1, 21)})
        self.assertEqual(sf.percentiles_ms(hist), dict(p50_ms=10, p95_ms=20, p99_ms=20))

    def test_qualification_uses_correct_plus_wrong_and_includes_fault(self):
        stages = {s: [window(10000, 19, wrong=1)] for s in LOAD}
        result = grade(stages, "5", 0, 1, 1)
        self.assertTrue(result["eligible"])
        self.assertEqual(result["accuracy"], .95)
        self.assertIsNotNone(result["conservative_total"])
        stages["5"] = [window(10000, 18, wrong=2)]
        result = grade(stages, "5", 0, 1, 1)
        self.assertFalse(result["eligible"])
        self.assertIsNone(result["stage_end_total"])
        self.assertIsNone(result["conservative_total"])

    def test_no_latency_samples_or_no_answers(self):
        stages = {s: [window(ok=0)] for s in LOAD}
        result = grade(stages, "5", 0, 1, 1)
        self.assertFalse(result["eligible"])
        self.assertIsNone(result["accuracy"])
        self.assertIsNone(result["points"]["cost"])
        self.assertIsNone(result["conservative_total"])
        stages["5"] = [window()]
        result = grade(stages, "5", 0, 1, 1)
        self.assertTrue(result["eligible"])
        self.assertIsNone(result["stage_end_total"])
        self.assertIsNone(result["points"]["p95_ms"])

    def test_recovery_starts_at_fault_and_includes_last_bad_window_only(self):
        stages = perfect()
        stages["2"] = [window(ok=0), window(ok=99), window(ok=98), window(ok=99)]
        result = grade(stages, "2", 10, 1, 1)
        self.assertEqual(result["last_bad_window_end_s"], 20)
        self.assertFalse(result["recovery_censored"])
        self.assertEqual(result["points"]["recovery"], 7.47)
        self.assertEqual(result["points"]["fault_success"], 8.88)
        stages["2"].pop()
        result = grade(stages, "2", 10, 1, 1)
        self.assertTrue(result["recovery_censored"])
        self.assertAlmostEqual(result["stage_end_total"] - result["conservative_total"], 7.47)
        stages["2"] = [window(ok=0) for _ in range(36)]
        self.assertEqual(grade(stages, "2", 0, 1, 1)["points"]["recovery"], 0.)

    def test_ideal_arithmetic(self):
        active = (8 * .989 + .0225) * 1740 / 3600
        idle = (2 * .989 + .0225) / 60
        result = sf.ideal(active, idle)
        self.assertEqual(result["all_correct_1ms_total"], 95.44)
        threshold = result["latency_geomean_ms_for_100_before_rounding"]
        self.assertAlmostEqual(threshold, .06081189448)
        self.assertAlmostEqual(75 - 20 * math.log10(active / 2359.5) / 3
                               - 5 * math.log10(idle) / 4 - 3.75 * math.log10(threshold), 100)

    def test_invalid_and_incomplete_input(self):
        for kwargs in (dict(security=16), dict(operations=True), dict(operations=-1)):
            with self.assertRaises(ValueError):
                grade(perfect(), "1", 0, 1, 1, **kwargs)
        for s, start, cost, idle in (("idle", 0, 1, 1), ("1", 10, 1, 1), ("1", 0, 0, 1),
                                    ("2", 0, 1, math.nan), ("1", True, 1, 1)):
            with self.assertRaises(ValueError):
                grade(perfect(), s, start, cost, idle)
        stages = perfect()
        for invalid in (window(1, 2), Window(2, Counter({10: 1})), window(us=10_000_001), window(us=0)):
            stages["2"] = [invalid]
            with self.assertRaises(ValueError):
                grade(stages, "5", 0, 1, 1)


class Replay(unittest.TestCase):
    def test_fast_forward_matches_individual_arrivals(self):
        for queue in (0, 1):
            policy = Policy(maximum=3, batch=4, queue=queue, overload_wait_ms=0 if queue else 35)
            outputs = []
            for fast in (False, True):
                pool = Pool(policy, {1: 87, 2: 102, 4: 136}, {1: 1, 2: 1, 4: 0}, 64)
                records = []
                now = 0
                for i, interval in enumerate((60, 7, 2, 2, 1, 12, 40)):
                    if i == 2:
                        pool.advance(now)
                        pool.nodes[0].drop()
                    record = Window(2401)
                    records.append(record)
                    pool.block(record, now, interval * TICKS, 3, i in (2, 3), i == 3, fast=fast)
                    now += record.sent * interval * TICKS
                pool.advance(now + 10 * SECOND)
                self.assertTrue(all(r.checked_count() > 0 for r in records))
                self.assertGreater(records[2].lost, 0)
                self.assertGreater(records[4].rejected, 0)
                outputs.append((records, pool.batches, pool.next, pool.phase))
            self.assertEqual(*outputs)

    def test_loss_pending_and_inflight_is_charged_to_send_window(self):
        pool = Pool(Policy(maximum=2, batch=1), {1: 50}, {1: 0}, 64)
        old = Window(5)
        pool.block(old, 0, TICKS, 2, False, False)
        pool.nodes[0].drop()
        new = Window(2)
        pool.block(new, 5 * TICKS, TICKS, 2, True, True)
        pool.advance(SECOND)
        self.assertEqual((old.checked_count(), old.lost, old.rejected), (2, 2, 1))
        self.assertEqual((new.checked_count(), new.rejected), (0, 2))
        self.assertEqual(old.correct, {50_000: 1, 98_000: 1})

    def test_deadline_timeout_and_interpolated_error(self):
        policy = Policy(maximum=2, batch=1, extra_ms=9000)
        pool = Pool(policy, {1: 1000}, {1: 0}, 64)
        record = Window(4)
        pool.block(record, 0, TICKS, 2, False, False)
        pool.advance(5 * SECOND)
        self.assertEqual((record.checked_count(), record.timeout), (2, 2))
        self.assertEqual(record.correct, {10_000_000: 2})
        pool = Pool(Policy(maximum=2, batch=3), {1: 80, 2: 100, 4: 140}, {1: 1, 2: 2, 4: 0}, 64)
        self.assertEqual((pool.times[3], pool.errors[3]), (120 * TICKS, 2))

    def test_real_report_stage_counts_and_cost(self):
        path = Path(__file__).parent / "measurements/l4-gcp-20261222.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        measured = next(m for p, k, m in sf.curves(report) if (p, k) == ("direct", "fp16"))
        errors = {k: 0 if k == 4 else 1 for k in measured}
        result = sf.simulate(Policy(), measured, errors, 64, "5", -30)
        self.assertEqual(result["fault_at_s"], 270)
        self.assertEqual(result["correct"] + result["wrong"] + result["failed"], 2359500)
        self.assertEqual([s["sent"] for s in result["stages"].values()], [500, 9000, 50000, 500000, 1800000])
        self.assertEqual(len(result["recovery_windows_sent_correct"]), 3)
        self.assertTrue(result["recovery_censored"])
        self.assertAlmostEqual(result["scored_usd"], (8 * .989 + .0225) * 1740 / 3600)
        self.assertAlmostEqual(result["idle_usd_per_min"], (2 * .989 + .0225) / 60)
        self.assertLess(result["stages"]["5"]["success"], .05)
        self.assertGreater(result["stages"]["5"]["success"], .03)

    def test_padding_has_two_explicit_error_assumptions(self):
        selected = [dict(batch=4, decode_ms_per_image=3, partial_images=0)]
        measured = {1: 85, 2: 103, 4: 135}
        errors = {1: 1, 2: 1, 4: 0}
        original = sf.padded_projection(selected, measured, errors, 4, "off")
        self.assertEqual(original, (measured, errors))
        timing = sf.padded_projection(selected, measured, errors, 4, "timing")
        full = sf.padded_projection(selected, measured, errors, 4, "full")
        self.assertEqual(timing[0], {1: 126, 2: 129, 3: 132, 4: 135})
        self.assertEqual(full[0], timing[0])
        self.assertEqual(timing[1], {1: 1, 2: 1, 3: 1, 4: 0})
        self.assertEqual(full[1], {1: 0, 2: 0, 3: 0, 4: 0})
        with self.assertRaises(ValueError):
            sf.padded_projection(selected, measured, errors, 3, "timing")
        selected[0]["partial_images"] = 1
        with self.assertRaises(ValueError):
            sf.padded_projection(selected, measured, errors, 4, "full")

    def test_initial_reserve_keeps_peak_and_idle_limits_separate(self):
        policy = Policy(initial=6, boot_seconds=600, batch=1, exclude_seconds=0)
        result = sf.simulate(policy, {1: 5000}, {1: 0}, 64, "5")
        self.assertEqual(result["capacity_events_s_billed_healthy_routed"],
                         [(0, 6, 6, 6), (480, 8, 6, 6), (1080, 8, 8, 8),
                          (1560, 8, 7, 7), (1860, 8, 8, 8), (1920, 2, 2, 2)])
        self.assertAlmostEqual(result["scored_usd"], ((6 * 360 + 8 * 1380) * .989 + 1740 * .0225) / 3600)
        self.assertAlmostEqual(result["idle_usd_per_min"], (2 * .989 + .0225) / 60)

    def test_sweep_checks_all_fault_stages_and_excludes_no_qualification(self):
        model = dict(device="cuda:0", profile="direct", precision="fp16", folded=1,
                     runtime={"device_name": "NVIDIA L4"}, threads=1, seed=233, n=64,
                     batch=1, accuracy=.75, wrong=16, partial_images=0, ms_per_image={},
                     full_batch_model=dict(images_per_second=10, p50_ms=100, p95_ms=120, samples=64),
                     decode_ms_per_image=2)
        report = dict(runtime=model["runtime"], results=[model])
        short = [(s, 600, 10) for s in LOAD]
        with patch.object(sf, "STAGES", [("warmup", 60, 10), *short, ("idle", 60, 180)]):
            result = sf.compare(report, workers=(2, 3), sizes=(1,), queues=(0,))
            self.assertEqual(len(result["ranked"]), 2)
            for rank in result["ranked"]:
                self.assertFalse(rank["all_gradable"])
                self.assertIsNone(rank["mean"])
                self.assertEqual([r["fault_stage"] for r in rank["scenarios"]], list(LOAD))
            rank = sf.compare(report, workers=(2,), queues=(0,), all_correct=True)["ranked"][0]
            self.assertTrue(rank["all_gradable"])
            self.assertIsNotNone(rank["worst"])

    def test_bad_inputs_fail_closed(self):
        for kwargs in (dict(maximum=9), dict(minimum=1), dict(overload_wait_ms=35),
                       dict(boot_seconds=-10), dict(exclude_seconds=30, replace_seconds=10),
                       dict(extra_ms=math.inf), dict(initial=9), dict(initial=7, reserve=False)):
            with self.assertRaises(ValueError):
                Policy(**kwargs)
        with self.assertRaises(ValueError):
            Pool(Policy(batch=4), {1: 100}, {1: 0}, 10)
        with self.assertRaises(ValueError):
            sf.simulate(Policy(batch=1), {1: 1}, {1: 0}, 64, "1", 300)
        with self.assertRaises(ValueError):
            sf.compare(dict(results=[]))


if __name__ == "__main__":
    unittest.main()
