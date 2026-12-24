"""합성 배치로 시간 복원·장애 손실·배치 준비·분산의 회귀를 확인한다."""
from collections import defaultdict
from pathlib import Path
import unittest
from unittest.mock import patch

import arrival_review as ar


def profile(ms=40, error=(0, 100)):
    return ar.Profile(4, 2, {n: [n*ms] for n in range(1, 5)}, dict.fromkeys(range(1, 5), error))


def run(p=None, **opts):
    return ar.simulate(p or profile(), seconds=30, onset=10, **opts)


class EstimationTests(unittest.TestCase):
    def test_gaps_not_response_latency(self):
        data = dict(records=[[0, 200, 55], [1, 200, 118], [2, 200, 108], [3, 503, 1],
                             [4, 200, 188], [5, 200, 178]],
                    request_batches=[1, 2, 2, 0, 2, 2], batches={"1": 1, "2": 2})
        task = dict(rps=100)
        self.assertEqual(list(ar._batches(task, data, 4)), [(2, 73), (2, 100)])
        data["records"][2][2] += 20
        self.assertEqual(list(ar._batches(task, data, 4)), [])
        data["batches"]["2"] += 1
        with self.assertRaises(ValueError):
            list(ar._batches(task, data, 4))

    def test_interpolation_and_missing_error_sample(self):
        direct = dict(batch=4, decode_ms_per_image=3, model_ms_per_image=39)
        times = defaultdict(list, {1: [42], 4: [150]})
        errors = defaultdict(lambda: [0, 0], {1: [1, 10], 4: [0, 20]})
        p, info = ar._fit(direct, times, [49, 51], errors, False)
        self.assertEqual(p.prep_ms, 8)
        self.assertEqual(p.samples[2], [78])
        self.assertEqual(p.samples[3], [114])
        self.assertEqual(info["by_size"][3]["samples"], 0)
        self.assertEqual(info["by_size"][3]["source"], "linear")
        self.assertEqual(p.errors[3], (1, 30))
        self.assertEqual(p.errors[4], (0, 20))

    def test_wrong_bundle_and_split_rejected_before_loading_answers(self):
        manifest = dict(suite="flow", count=1000, onnx=True)
        suite, _ = ar.trials.protocol("flow")
        state = suite.identity(manifest, False)
        with (patch.object(ar.trials.judge.bundle, "verify", return_value=manifest),
              patch.object(ar.trials.projection, "read_record", return_value={}) as read,
              patch.object(ar.trials.judge.bundle, "answers") as answers):
            with self.assertRaisesRegex(ValueError, "원본"):
                ar.collect(Path("."), Path("."), "flow-four-main")
            read.return_value = state
            with self.assertRaisesRegex(ValueError, "직렬"):
                ar.collect(Path("."), Path("."), "flow-four-split")
            answers.assert_not_called()


class ArrivalTests(unittest.TestCase):
    def test_open_loop_schedules(self):
        for shape in ar.SHAPES:
            with self.subTest(shape=shape):
                events = list(ar.schedule(30, shape, 17))
                self.assertEqual(len(events), 5000)
                self.assertEqual(events, list(ar.schedule(30, shape, 17)))
                self.assertTrue(all(a[0] <= b[0] for a, b in zip(events, events[1:])))
                self.assertTrue(all(0 <= t < 30*ar.SECOND and 0 <= sender < 15 for t, sender in events))
        self.assertEqual([t for t, _ in list(ar.schedule(1, "spread", 1))[:3]], [0, 6*ar.MS, 12*ar.MS])
        self.assertEqual(sum(t == 0 for t, _ in ar.schedule(1, "together", 1)), 15)

    def test_fault_and_window_conservation(self):
        row = run(route="rr")
        phases, total = row["phases"], row["total"]
        self.assertEqual((total["sent"], total["rejected"], total["wrong"]), (5000, 0, 0))
        self.assertEqual(total["sent_to_dead"], 208)
        self.assertEqual(total["lost_at_fault"], 1)
        self.assertEqual(total["lost_at_fault"], row["pending"][10][0])
        self.assertEqual(phases["eight"]["lost_at_fault"], 1)
        self.assertEqual(phases["detecting"]["sent_to_dead"], 208)
        self.assertEqual(phases["seven"]["sent_to_dead"], 0)
        self.assertEqual(total["correct"], 5000 - 208 - 1)
        self.assertEqual(phases["eight"]["p95_ms"], 42)
        self.assertEqual(row["below_99_pct_s"], [10])
        self.assertFalse(row["recovery_censored"])

    def test_concurrency_and_fixed_wait(self):
        trial = ar.Scenario("3")
        router = ar.balance.Routing(ar.balance.LOR, trial)
        pool = ar.Pool(profile(), trial, router, 0, 8, 1.)
        part = ar.balance.Segment(1)
        for _ in range(5):
            pool.send(part, 0, 0, 0, None)
        pool.send(part, 0, 0, 1, None)
        pool.advance(2*ar.MS)
        self.assertEqual(len(pool.nodes[0].running), 4)
        self.assertEqual(len(pool.nodes[1].running), 0)
        pool.advance(10*ar.MS)
        self.assertEqual(len(pool.nodes[1].running), 1)
        pool.advance(ar.SECOND)
        router.advance(ar.SECOND)
        result = ar._summary([part], 4)
        self.assertEqual(result["rejected"], 1)
        self.assertEqual(result["correct"], 5)
        self.assertEqual(result["fill"], 5/8)
        self.assertEqual(result["arrival_to_dispatch_p95_ms"], 10)
        self.assertFalse(any(router.progress[0]))

    def test_model_errors_separate_from_saturation(self):
        p = profile(60, (1, 2))
        first = run(p, route="random", queue=0, shape="iid")
        self.assertEqual(first, run(p, route="random", queue=0, shape="iid"))
        total = first["total"]
        self.assertGreater(total["rejected"], 0)
        self.assertAlmostEqual(total["model_error_rate"], .5, delta=.002)
        self.assertEqual(total["rejected_rate"], total["rejected"] / 5000)
        self.assertTrue(first["recovery_censored"])
        full = run(profile(error=(1, 1)))["total"]
        self.assertEqual(full["model_error_rate"], 1)
        self.assertNotIn("p95_ms", full)

    def test_transition_keeps_outstanding(self):
        replay = ar.replay(profile(45))
        self.assertEqual([p["sent"] for p in replay["sections"]], [210, 240, 210])
        self.assertGreater(replay["pending"][20][0], 0)
        self.assertEqual(sum(replay["pending"][20][1:]), 0)
        self.assertGreater(replay["sections"][1]["rejected"], 0)
        self.assertEqual(replay["sections"][0]["rejected"], 0)

    def test_observation_scope_and_dead_hold(self):
        immediate = run(failure_ms=0, domains=3, shape="independent")
        held = run(failure_ms=10000, domains=3, shape="independent")
        self.assertGreater(immediate["total"]["sent_to_dead"], held["total"]["sent_to_dead"])
        self.assertEqual(immediate["total"]["sent"], held["total"]["sent"])

    def test_invalid_configuration(self):
        for opts in (dict(queue=4), dict(fill_ms=-1), dict(factor=float("nan")), dict(route="fast"),
                     dict(shape="other"), dict(domains=0)):
            with self.subTest(**opts), self.assertRaises(ValueError):
                run(**opts)


if __name__ == "__main__":
    unittest.main()
