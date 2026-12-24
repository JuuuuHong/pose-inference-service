"""모의 그래프로 도착량 전환과 두 정밀도의 재생 수를 함께 확인한다."""
from copy import deepcopy
from importlib.util import find_spec
import json
import unittest
from unittest.mock import patch

if __package__:
    from . import peak_adaptive as adaptive
    from . import test_peak_runtime as samples
else:
    import peak_adaptive as adaptive
    import test_peak_runtime as samples


def _burst(engine):
    for i in range(10):
        engine.on_arrival(.1 + i * .005)


class EvidenceTests(unittest.TestCase):
    def test_axis_threshold_only_in_second_comparison(self):
        policy = adaptive.peak_policy
        self.assertNotIn("axis", policy.RULES)
        for value, expected in ((.43749999, False), (.4375, True), (.43750001, True)):
            values = (.1, .30001, .3, 4., 21., value, 63., 17., 45.)
            self.assertEqual(policy.decision("axis", values), expected)
        with self.assertRaises(ValueError):
            adaptive.Engine(None, None, "margin", "axis")

    def test_no_arrivals_requires_normal_mode(self):
        _, _, placement = samples._prepare()
        routes = adaptive.request_rate.Routes("margin", "off")
        self.assertEqual(routes.choose(2), "margin")
        routes.complete(2, 1)
        replays = {p + "-" + s: {"1": 0, "2": 1, "3": 0, "4": 0} if p == "fp16" else {"1": 1}
                   for p in ("fp16", "fp32") for s in ("det", "pose")}
        data = dict(rule="margin", images=2, completed=2, selected=1, recomputed=1, failures=0,
                    batches={"2": 1}, graph_replays=replays, routes=routes.report())
        adaptive.check_evidence(placement, data, [2], "margin")
        data["routes"].update(entered=1, final="busy")
        with self.assertRaises(ValueError):
            adaptive.check_evidence(placement, data, [2], "margin")

    def test_invalid_rules(self):
        for normal, busy in (("off", "off"), ("unknown", "low"), ("margin", "balanced")):
            with self.subTest(normal=normal, busy=busy), self.assertRaises(ValueError):
                adaptive.Engine(None, None, normal, busy)


@unittest.skipUnless(find_spec("numpy"), "모의 사진에는 NumPy가 필요합니다.")
class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.fast, self.reference, self.placement = samples._prepare()
        self.engine = adaptive.Engine(self.fast, self.reference, "margin")

    def test_fixed_axis_on_both_sides(self):
        forward = self.fast.estimate_poses

        def run(*args, **kwargs):
            results = forward(*args, **kwargs)
            self.fast.signals["mid_xy"][:2] = [.4375, .437499]
            return results

        engine = adaptive.Engine(self.fast, self.reference, "axis", "axis")
        with patch.object(self.fast, "estimate_poses", side_effect=run):
            engine(samples._images(2))
            _burst(engine)
            engine(samples._images(2))
        data = engine.execution([2, 2])
        self.assertEqual(data["recomputed"], 2)
        for row in data["routes"]["modes"].values():
            self.assertEqual(row, dict(images=2, batches=1, repeated=1))
        adaptive.check_evidence(self.placement, data, [2, 2], "axis", "axis", arrivals=10)

    def test_direct_and_reset(self):
        self.assertTrue(self.engine.batch_pixels)
        _burst(self.engine)
        self.engine(samples._images(4))
        self.assertEqual(self.engine.execution([4])["selected"], 0)
        self.engine.reset_counters()
        sizes = (1, 2, 3, 4)
        for size in sizes:
            self.engine(samples._images(size))
        data = self.engine.execution(iter(sizes))
        self.assertEqual(data["routes"]["arrivals"], 0)
        self.assertEqual(data["routes"]["modes"]["normal"], dict(batches=4, images=10, repeated=4))
        self.assertEqual(data["routes"]["modes"]["busy"], dict(batches=0, images=0, repeated=0))
        adaptive.check_evidence(self.placement, json.loads(json.dumps(data)), iter(sizes), "margin")

    def test_switch_only_between_batches(self):
        engine = self.engine
        engine.on_arrival(0.)
        engine.on_arrival(.05)

        def burst(name):
            if name == "det_forward":
                _burst(engine)
                with self.assertRaises(RuntimeError):
                    engine(samples._images(1))
                with self.assertRaises(RuntimeError):
                    engine.reset_counters()

        def quiet(name):
            if name == "det_forward":
                for t in (1., 1.05, 1.1):
                    engine.on_arrival(t)

        with adaptive.peak_policy.observe() as features:
            first = engine(samples._images(2), burst, prepared=[1, 1])
            second = engine(samples._images(4), quiet)
            third = engine(samples._images(3))
        self.assertEqual(len(features), 9)
        self.assertEqual(self.fast.calls[0], ("det", [0, 1], True, True))
        # 모의 모델은 홀수 인덱스에서 경고한다. 두 번째 배치에서만 빠른 결과를 유지한다.
        self.assertEqual([row[1].tolist() for row in (first, second, third)], [[1, 0, 0], [1, 1, 1], [1, 0, 0]])
        data = engine.execution([2, 4, 3])
        routes = data["routes"]
        self.assertEqual((data["rule"], data["selected"], data["recomputed"]), ("margin", 2, 2))
        self.assertEqual((routes["entered"], routes["left"], routes["final"]), (1, 1, "normal"))
        self.assertEqual(routes["modes"]["normal"], dict(batches=2, images=5, repeated=2))
        self.assertEqual(routes["modes"]["busy"], dict(batches=1, images=4, repeated=0))
        adaptive.check_evidence(self.placement, data, [2, 4, 3], "margin", arrivals=15)

    def test_busy_low_and_evidence(self):
        engine = adaptive.Engine(self.fast, self.reference, "guard", "low")
        _burst(engine)
        for n in (4, 2):
            engine(samples._images(n))
        data = engine.execution([4, 2])
        self.assertEqual(data["routes"]["modes"]["busy"], dict(batches=2, images=6, repeated=3))
        adaptive.check_evidence(self.placement, data, [4, 2], "guard", "low", arrivals=10)
        for normal, busy, count in (("guard", "low", 0), ("margin", "low", 10), ("guard", "off", 10)):
            with self.assertRaises(ValueError):
                adaptive.check_evidence(self.placement, data, [4, 2], normal, busy, arrivals=count)
        for path, value in ((("routes",), None), (("graph_replays", "fp32-det", "1"), 2),
                            (("routes", "modes", "busy", "repeated"), 2), (("routes", "entered"), 0)):
            bad = deepcopy(data)
            node = bad
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                adaptive.check_evidence(self.placement, bad, [4, 2], "guard", "low", arrivals=10)

    def test_failure_aborts_only_current_batch(self):
        engine = adaptive.Engine(self.fast, self.reference, "guard", "low")
        _burst(engine)
        engine(samples._images(2))
        with patch.object(self.reference, "estimate_poses", side_effect=RuntimeError("모의 오류")):
            with self.assertRaisesRegex(RuntimeError, "모의 오류"):
                engine(samples._images(4))
        self.assertEqual(engine.rule, "guard")
        self.assertEqual(engine.routes.report()["modes"]["busy"], dict(batches=1, images=2, repeated=1))
        with self.assertRaises(ValueError):
            engine.execution([2, 4])
        engine.reset_counters()
        engine(samples._images(2))
        adaptive.check_evidence(self.placement, engine.execution([2]), [2], "guard", "low")


if __name__ == "__main__":
    unittest.main()
