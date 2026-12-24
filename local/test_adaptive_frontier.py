"""서버가 본 요청만으로 하는 전환, 측정 자료 검증, 오답 민감도를 검사한다."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import adaptive_frontier as af
import score_frontier as sf
from adaptive_frontier import HIGH, LOW, MIDDLE, STRATEGIES, AdaptivePool, RateNode, Timing
from score_frontier import SECOND, TICKS, Window


def report():
    return json.loads((Path(__file__).parent / "measurements/l4-gcp-20261222.json").read_text(encoding="utf-8"))


class LocalControl(unittest.TestCase):
    def test_recent_acceptance_and_hysteresis(self):
        node = RateNode()
        config, timing = STRATEGIES["adaptive8"], Timing()
        node.accepted.extend([0] * 5)
        self.assertEqual(node.choose(0, config, timing), LOW)
        node.accepted.append(0)
        self.assertEqual(node.choose(0, config, timing), MIDDLE)
        node.active = MIDDLE
        node.accepted.extend([SECOND] * 4)
        self.assertEqual(node.choose(SECOND, config, timing), MIDDLE)
        node.accepted.extend([2 * SECOND] * 3)
        self.assertEqual(node.choose(2 * SECOND, config, timing), LOW)
        node.waiting = [(2 * SECOND, None)] * 3
        self.assertEqual(node.choose(2 * SECOND, config, timing), MIDDLE)

    def test_peak_and_cooldown_after_rejection(self):
        node = RateNode()
        config, timing = STRATEGIES["adaptive16"], Timing()
        node.accepted.extend([0] * 40)
        self.assertEqual(node.choose(0, config, timing), HIGH)
        node.active = HIGH
        node.accepted.extend([SECOND] * 32)
        self.assertEqual(node.choose(SECOND, config, timing), HIGH)
        node.last_reject = 2 * SECOND
        self.assertEqual(node.choose(3 * SECOND - 1, config, timing), HIGH)
        self.assertEqual(node.choose(3 * SECOND, config, timing), LOW)
        self.assertEqual(node.choose(3 * SECOND, STRATEGIES["fp16-rate16"], timing), MIDDLE)

    def test_lost_worker_does_not_inherit_traffic_history(self):
        node = RateNode()
        record = Window(2)
        node.running = [(0, record)]
        node.waiting = [(0, record)]
        node.active = HIGH
        node.last_reject = 0
        node.accepted.extend([0] * 64)
        node.drop()
        self.assertEqual(record.lost, 2)
        self.assertIsNone(node.active)
        self.assertEqual(node.choose(0, STRATEGIES["adaptive8"], Timing()), LOW)

    def test_transition_cost_is_applied_once_on_dispatch(self):
        data = af.measurements(report())
        pool = AdaptivePool(data, STRATEGIES["adaptive8"], Timing(switch_ms=25))
        node = pool.nodes[0]
        node.next_mode = LOW
        self.assertEqual(pool._duration(node, 0, 1), pool.low_times[1])
        node.next_mode = MIDDLE
        self.assertEqual(pool._duration(node, SECOND, 4), pool.times[4] + 25 * TICKS)
        self.assertEqual(pool._duration(node, 2 * SECOND, 4), pool.times[4])
        node.next_mode = HIGH
        self.assertEqual(pool._duration(node, 3 * SECOND, 8), pool.times[8] + 25 * TICKS)
        self.assertEqual(pool.diagnostics()["transition_ms_across_gpus"], 50)

    def test_dispatch_and_state_are_host_local(self):
        data = af.measurements(report())
        pool = AdaptivePool(data, STRATEGIES["adaptive8"], Timing())
        one, two = pool.nodes[:2]
        one.accepted.extend([0] * 45)
        self.assertEqual(pool._batch_policy(one, 0).batch, 8)
        self.assertEqual(pool._batch_policy(two, 0).batch, 2)
        self.assertEqual(pool._batch_policy(two, 0).overload_wait_ms, 0)

    def test_two_routes_and_middle_padding_are_distinct_hypotheses(self):
        data = af.measurements(report())
        node = RateNode()
        node.accepted.extend([0] * 20)
        self.assertEqual(node.choose(0, STRATEGIES["dual8"], Timing()), HIGH)
        self.assertEqual(node.choose(0, STRATEGIES["adaptive8"], Timing()), MIDDLE)
        for name in ("adaptive8-pad-time", "adaptive8-pad-full"):
            pool = AdaptivePool(data, STRATEGIES[name], Timing())
            node = pool.nodes[0]
            node.next_mode = MIDDLE
            elapsed = pool._duration(node, 0, 3)
            self.assertEqual(elapsed, round((data["ms"]["fp16"][4] - data["fp16_batch4_decode_ms"]) * TICKS))
            self.assertEqual(pool.padding_slots, 1)
            expected = 0 if name.endswith("full") else data["denominator"] // 64
            self.assertEqual(pool._error_model(node)[1][3], expected)
            node.next_mode = HIGH
            self.assertEqual(pool._duration(node, SECOND, 8), pool.times[8] + 5 * TICKS)
            self.assertEqual(pool.padding_slots, 1)
            self.assertEqual(pool._error_model(node)[1][3], data["denominator"] // 64)

    def test_latency_noise_is_bounded_and_independent_by_host(self):
        data = af.measurements(report())
        timing = Timing(jitter_pct=5, independent_errors=True)
        first = AdaptivePool(data, STRATEGIES["adaptive8"], timing)
        second = AdaptivePool(data, STRATEGIES["adaptive8"], timing)
        for pool in (first, second):
            for node in pool.nodes:
                node.next_mode = HIGH
        for _ in range(10):
            first._duration(first.nodes[1], 0, 8)
            first._wrong(first.nodes[1], 8)
        for _ in range(64):
            elapsed = first._duration(first.nodes[0], 0, 8)
            self.assertEqual(elapsed, second._duration(second.nodes[0], 0, 8))
            self.assertLessEqual(abs(elapsed - first.times[8]), .05 * first.times[8] + .5)
            self.assertEqual(first._wrong(first.nodes[0], 8), second._wrong(second.nodes[0], 8))


class Sensitivity(unittest.TestCase):
    def test_exact_boundary_and_independent_error_probability(self):
        p = 1 / 64
        self.assertAlmostEqual(af.bad_window_probability(17, p), 1 - (1 - p) ** 17)
        self.assertAlmostEqual(af.bad_window_probability(100, p), 1 - (1 - p) ** 100 - 100 * p * (1 - p) ** 99)
        self.assertAlmostEqual(af.bad_window_probability(1667, 0), 0)
        self.assertEqual([row["allowed_wrong"] for row in af.sensitivity().values()], [[0], [1], [16]])
        with self.assertRaises(ValueError):
            af.bad_window_probability(0, p)

    def test_measured_errors_and_perturbations_do_not_mix_denominators(self):
        samples = report()
        for error, expected in (("observed", (0, 1 / 64, 0)), ("low-one", (1 / 64, 1 / 64, 0)),
                                ("all-one", (1 / 64,) * 3), ("all-clean", (0,) * 3), ("threshold", (.01,) * 3)):
            data = af.measurements(samples, errors=error)
            actual = [data["wrong"][precision][batch] / data["denominator"]
                      for precision, batch in (("fp32", 1), ("fp16", 1), ("fp16", 4))]
            self.assertEqual(actual, list(expected))
        self.assertEqual(samples["results"][0]["n"], 64)

    def test_incompatible_or_partial_data_is_rejected(self):
        for field, value in (("seed", 0), ("partial_images", 1), ("peak_allocated_mib", -1)):
            data = report()
            row = next(r for r in data["results"] if r["profile"] == "direct")
            row[field] = value
            with self.assertRaises(ValueError):
                af.measurements(data)
        with self.assertRaises(ValueError):
            af.compare(report(), strategies=("unknown",))
        with self.assertRaises(ValueError):
            Timing(mid_on=3)
        with self.assertRaises(ValueError):
            Timing(jitter_pct=90)


class Replay(unittest.TestCase):
    def test_short_replay_skips_only_equivalent_rejections(self):
        data = af.measurements(report())
        short = [(s, rpm, 10) for s, rpm, _ in af.STAGES]
        with patch.object(af, "STAGES", short), patch.object(sf, "STAGES", short):
            for strategy in (STRATEGIES["adaptive8"], STRATEGIES["adaptive16-queue"]):
                fast = af.replay_one(data, strategy, Timing(), "4", exclude_seconds=0)
                slow = af.replay_one(data, strategy, Timing(), "4", exclude_seconds=0, fast=False)
                self.assertEqual(fast, slow)
                started = fast["including_warmup_and_idle"]["images_started_by_mode"]
                self.assertEqual(set(started), {LOW, MIDDLE, HIGH})

    def test_fixed_strategies_match_previous_simulator(self):
        data = af.measurements(report())
        short = [(s, rpm, 10) for s, rpm, _ in af.STAGES]
        with patch.object(af, "STAGES", short), patch.object(sf, "STAGES", short):
            for name in ("fixed4", "fixed8", "fixed16"):
                strategy = STRATEGIES[name]
                result = af.replay_one(data, strategy, Timing(), "3")
                diagnostics = result.pop("including_warmup_and_idle")
                self.assertEqual(diagnostics["transitions"], {})
                policy = sf.Policy(batch=strategy.peak, queue=strategy.queue,
                                   overload_wait_ms=0 if strategy.queue else 35)
                reference = sf.simulate(policy, data["ms"]["fp16"], data["wrong"]["fp16"],
                                        data["denominator"], "3")
                self.assertEqual(result, reference)

    def test_seeded_stress_is_reproducible_with_or_without_grouped_rejections(self):
        data = af.measurements(report())
        short = [(s, rpm, 10) for s, rpm, _ in af.STAGES]
        with patch.object(af, "STAGES", short), patch.object(sf, "STAGES", short):
            strategy = STRATEGIES["adaptive8"]
            settings = dict(jitter_pct=5, independent_errors=True)
            first = af.replay_one(data, strategy, Timing(**settings), "3")
            again = af.replay_one(data, strategy, Timing(**settings), "3", fast=False)
            other = af.replay_one(data, strategy, Timing(**settings, stress_seed=541), "3")
            self.assertEqual(first, again)
            self.assertNotEqual(first["including_warmup_and_idle"], other["including_warmup_and_idle"])


if __name__ == "__main__":
    unittest.main()
