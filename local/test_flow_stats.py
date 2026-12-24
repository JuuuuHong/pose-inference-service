"""사진·모델·통신 없이 실제 콜백 형식과 고정 시계로 시간 집계를 점검한다."""
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
import json
from threading import Barrier
import unittest
from unittest.mock import patch
import weakref

if __package__:
    from . import flow_stats
else:
    import flow_stats


class ObserverTests(unittest.TestCase):
    def setUp(self):
        self.obs = flow_stats.Observer()

    def test_http_only_reported_steps_and_no_double_count(self):
        self.assertEqual(self.obs.summary(), {"http": {}, "model": {}})
        self.obs.on_timing(HTTPStatus.OK, dict(admission=1, read=2, decode=3, det_prepare=4, queue=5,
                                               detector_wait=6, inference_wait=11, response=.125))
        self.obs.on_timing(200, dict(read=0, decode=1, queue=0, inference_wait=1, response=.375))
        self.obs.on_timing(504, dict(read=2, queue=9))
        self.obs.on_timing(400, {})
        data = self.obs.summary()["http"]
        self.assertEqual(set(data), {"200", "504", "400"})
        self.assertEqual(data["200"]["count"], 2)
        self.assertEqual(data["400"], dict(count=1, operations={}))
        self.assertEqual(set(data["504"]["operations"]), {"read", "queue"})
        ops = data["200"]["operations"]
        self.assertEqual(ops["response"]["mean_ms"], .25)
        self.assertEqual(ops["read"]["p50_ms"], 0.)
        self.assertEqual(ops["admission"]["count"], 1)
        self.assertEqual(ops["det_prepare"]["count"], 1)
        self.assertEqual(ops["inference_wait"]["sum_ms"], 12)
        self.assertEqual(ops["detector_wait"]["sum_ms"], 6)
        self.assertNotIn("total", ops)
        ops["admission"]["count"] = 100
        self.assertEqual(self.obs.summary()["http"]["200"]["operations"]["admission"]["count"], 1)

    def test_percentile_bounds_and_exact_totals(self):
        values = [0] + [i / 7 for i in range(1, 200)]
        for value in reversed(values):
            self.obs.on_timing(200, {"read": value})
        data = self.obs.summary()["http"]["200"]["operations"]["read"]
        self.assertEqual(data["count"], 200)
        rounded = [round(ms * 1e6) for ms in values]
        self.assertEqual(data["sum_ms"], sum(rounded) / 1e6)
        self.assertEqual(data["mean_ms"], sum(rounded) / 200 / 1e6)
        self.assertEqual(data["max_ms"], rounded[-1] / 1e6)
        for pct in (50, 95, 99):
            expected = rounded[pct * 2 - 1] / 1e6
            observed = data[f"p{pct}_ms"]
            self.assertLessEqual(expected, observed)
            self.assertLess(observed, expected * (1 + 1 / 128))
        json.dumps(self.obs.summary(), allow_nan=False)

    def test_model_marks_and_repeated_retries(self):
        def predict(items, mark):
            for label in ("det_prepare", "det_forward", "pick_boxes", "pose_prepare", "pose_forward",
                          "coordinates", "confidence_select", "retry_forward", "retry_forward"):
                mark(label)
            return items

        forward = self.obs.wrap(predict, "model")
        inputs = [object(), object(), object(), object()]
        times = [10, 11, 16, 18, 20, 24, 25, 26, 30, 36, 38]
        with patch.object(flow_stats, "perf_counter_ns", side_effect=[n * 1_000_000 for n in times]):
            self.assertIs(forward(inputs), inputs)
        group = self.obs.summary()["model"]["model"]["4"]
        self.assertEqual((group["count"], group["images"], group["failed"]), (1, 4, 0))
        ops = group["operations"]
        self.assertEqual({k: v["sum_ms"] for k, v in ops.items()},
                         dict(det_prepare=1, det_forward=5, pick_boxes=2, pose_prepare=2, pose_forward=4,
                              coordinates=1, confidence_select=1, retry_forward=10, tail=2, total=28))
        self.assertEqual(ops["retry_forward"]["count"], 2)
        self.assertEqual(ops["retry_forward"]["mean_ms"], 5)

    def test_propagates_exceptions_and_isolates_sizes(self):
        error = RuntimeError("모의 검출 오류")

        def predict(items, mark):
            mark("det_prepare")
            if len(items) == 1:
                raise error
            return items

        forward = self.obs.wrap(predict, "det")
        with self.assertRaises(RuntimeError) as caught:
            forward([0])
        self.assertIs(caught.exception, error)
        self.assertEqual(forward([1, 2]), [1, 2])
        group = self.obs.summary()["model"]["det"]
        self.assertEqual(group["1"]["failed"], 1)
        self.assertEqual(group["1"]["operations"]["total"]["count"], 1)
        self.assertNotIn("det_forward", group["1"]["operations"])
        self.assertEqual(group["2"]["failed"], 0)
        self.assertEqual(group["2"]["images"], 2)

    def test_concurrent_model_calls_do_not_serialize_each_other(self):
        barrier = Barrier(2, timeout=2)

        def run(stage):
            def predict(items, mark):
                barrier.wait()
                mark(stage + "_forward")
                return items

            forward = self.obs.wrap(predict, stage)
            for _ in range(8):
                forward([0, 0])
                self.obs.on_timing(200, {"read": .5})

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run, ("det", "pose")))
        snapshot = self.obs.summary()
        self.assertEqual(snapshot["http"]["200"]["count"], 16)
        for name in ("det", "pose"):
            data = snapshot["model"][name]["2"]
            self.assertEqual(data["images"], 16)
            self.assertEqual(data["operations"][name + "_forward"]["count"], 8)

    def test_does_not_retain_inputs_or_arbitrary_labels(self):
        class Item:
            pass

        def predict(items, mark):
            mark("private-id")
            return [Item()]

        forward = self.obs.wrap(predict, "pose")
        obj = Item()
        result = forward([obj])
        refs = [weakref.ref(obj), weakref.ref(result[0])]
        self.obs.on_timing(200, {"private-id": obj, "response": 1})
        del result, obj
        self.assertTrue(all(ref() is None for ref in refs))
        data = json.dumps(self.obs.summary(), allow_nan=False)
        self.assertNotIn("private-id", data)
        self.assertIn('"other"', data)

    def test_invalid_values_do_not_commit_partial_measurements(self):
        for value in (False, None, "x", -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.obs.on_timing(200, dict(read=1, queue=value))
        for status in (False, 0, "200", 600):
            with self.assertRaises(ValueError):
                self.obs.on_timing(status, {})
        with self.assertRaises(ValueError):
            self.obs.wrap(None, "pose")
        with self.assertRaises(ValueError):
            self.obs.wrap(len, "private-id")
        for size in (0, 33):
            with self.assertRaises(ValueError):
                self.obs.wrap(len, "model")([0] * size)
        self.assertEqual(self.obs.summary(), dict(http={}, model={}))


if __name__ == "__main__":
    unittest.main()
