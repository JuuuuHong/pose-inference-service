"""합성 입력으로 신뢰도 전달, 부분 재추론 순서와 실행량을 검증한다."""
import json
import sys
import unittest
import weakref
from collections import Counter
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch


AVAILABLE = find_spec("numpy") is not None
ENGINES = AVAILABLE and all(find_spec(name) is not None for name in ("torch", "cv2", "onnx", "onnxruntime"))
if AVAILABLE:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import numpy as np
    from trt_precision import PrecisionFallback


def photos(*levels):
    return [np.full((12, 13, 3), level, np.uint8) for level in levels]


def value(image):
    return int(image[0, 0, 0])


def prediction(x):
    return ([[x, x]] * 133, [[x, x, x]] * 133)


def reference(images):
    return [prediction(100 + value(im)) for im in images]


class Double:
    confidence = True

    def __init__(self):
        self.refs = []
        self.reset_counters()

    @contextmanager
    def collect_scores(self):
        self.values = {}
        try:
            yield self.values
        finally:
            self.values.clear()
            del self.values

    def reset_counters(self):
        self.batches = {"det": Counter(), "pose": Counter()}

    def execution(self, sizes):
        counts = Counter(sizes)
        if any(stats != counts for stats in self.batches.values()):
            raise RuntimeError("실행 수 불일치")
        return dict(batches=dict(counts))

    def publish(self, name, scores):
        if self.confidence:
            self.refs.append(weakref.ref(scores))
            self.values[name] = scores
        self.batches[name][len(scores)] += 1

    def detect_people(self, images, mark=None):
        top = np.float32([[.9, .4]] * len(images))
        for i, im in enumerate(images):
            if value(im) == 1:
                top[i] = [.3, .1]
            elif value(im) == 2:
                top[i] = [.9, .8995]
            elif value(im) == 3:
                top[i] = [.47, .1]
        self.publish("det", top)
        if mark:
            mark("det_forward")
        return [(im, np.float32([0, 0, 13, 12])) for im in images]

    def estimate_poses(self, rows, mark=None):
        joints = np.full((len(rows), 133), .9, np.float32)
        for i, (im, _) in enumerate(rows):
            if value(im) == 4:
                joints[i, :15] = .5
            if value(im) == 5:
                joints[i] = .59
            if value(im) == 6:
                joints[i, 0] = np.nan
        self.publish("pose", joints)
        if mark:
            mark("pose_forward")
        return [prediction(value(im)) for im, _ in rows]


@unittest.skipUnless(AVAILABLE, "NumPy 환경 필요")
class RuleTests(unittest.TestCase):
    def test_rules_and_partial_callables(self):
        batch = photos(*range(7))
        for rule, selected in (("off", []), ("weak", [4, 6]), ("cautious", [1, 2, 4, 6]),
                               ("strict", [1, 2, 3, 4, 5, 6])):
            def retry(images):
                seen.append([value(im) for im in images])
                return reference(images)

            fast, seen = Double(), []
            fast.confidence = rule != "off"
            adapter = PrecisionFallback(fast, retry, rule=rule, retry_batch=3)
            marks = []
            result = adapter(batch, marks.append)
            self.assertEqual(result, [prediction(i+100 if i in selected else i) for i in range(7)])
            self.assertEqual(seen, [selected[i:i+3] for i in range(0, len(selected), 3)])
            self.assertEqual(marks, ["det_forward", "pose_forward"] + (
                ["confidence_select"] + ["retry_forward"] * len(seen) if selected else []))
            evidence = adapter.execution([7])
            self.assertIsNone(evidence["reference"])
            stats = evidence["fallback"]
            self.assertEqual(stats["calls"]["completed"], 7)
            self.assertEqual(stats["calls"]["replaced"], len(selected))
            self.assertEqual(stats["selected_fraction"], len(selected) / 7)
            self.assertEqual(stats["batches"]["retry"], Counter(map(len, seen)))
            if rule == "strict":
                self.assertEqual(stats["reasons"], dict(nonfinite=1, det_close=1, det_threshold=1,
                                                        det_strict=1, pose_weak=1, pose_strict=1))
            json.dumps(evidence, allow_nan=False)
            self.assertTrue(all(ref() is None for ref in fast.refs))
            self.assertEqual(adapter.report(reset=True)["calls"], stats["calls"])
            self.assertIsNone(adapter.execution([])["fallback"]["selected_fraction"])

    def test_split_reference_and_interleaved_batches(self):
        class Split:
            def detect_people(self, inputs):
                groups.append([value(im) for im in inputs])
                return [(im, 1) for im in inputs]

            def estimate_poses(self, rows):
                return reference([im for im, box in rows])

        groups = []
        model = PrecisionFallback(Double(), Split(), retry_batch=2)
        first = model.detect_people(photos(0, 1, 4))
        second = model.detect_people(photos(2, 3))
        self.assertEqual(model.estimate_poses(second), [prediction(102), prediction(3)])
        self.assertEqual(model.estimate_poses(first), [prediction(0), prediction(101), prediction(104)])
        self.assertEqual(groups, [[2], [1, 4]])
        self.assertEqual(model.execution([3, 2])["fallback"]["calls"]["repeated"], 3)
        with self.assertRaises(RuntimeError):
            model.execution([5])
        with patch.object(model.reference, "detect_people", return_value=[]), self.assertRaises(ValueError):
            model(photos(1))

    def test_no_previous_result_after_a_failed_partial_retry_or_missing_scores(self):
        def fail(images):
            if value(images[0]) == 2:
                raise RuntimeError("재추론 실패")
            return reference(images)

        model = PrecisionFallback(Double(), fail)
        with self.assertRaisesRegex(RuntimeError, "재추론 실패"):
            model(photos(1, 2, 0))
        counts = model.report()["calls"]
        self.assertEqual((counts["repeated"], counts["replaced"], counts["completed"], counts["failed_batches"]),
                         (2, 1, 0, 1))
        with self.assertRaises(RuntimeError):
            model.execution()
        model.reset_counters()
        self.assertEqual(model(photos(0)), [prediction(0)])
        self.assertEqual(model.execution([1])["fallback"]["calls"]["repeated"], 0)
        for invalid in ([], [None], [([[0, 0]] * 133, [[0, 0, np.nan]] * 133)]):
            adapter = PrecisionFallback(Double(), lambda _: invalid)
            with self.assertRaises(ValueError):
                adapter(photos(1))
        for bad in (np.float32([[3, -2]]), np.float32([[.7, .9]]), np.float32([[.7]]), None):
            def malformed(name, scores):
                if bad is not None:
                    model.fast.values[name] = bad

            with patch.object(model.fast, "publish", side_effect=malformed), self.assertRaises(ValueError):
                model(photos(0))

    def test_no_request_state_and_bad_configuration(self):
        model = PrecisionFallback(Double(), reference)

        def call():
            image, = photos(2)
            model([image])
            return weakref.ref(image)

        self.assertIsNone(call()())
        self.assertTrue(all(ref() is None for ref in model.fast.refs))
        for options in (dict(retry_batch=True), dict(retry_batch=33), dict(retry_batch=0), dict(rule="bad")):
            with self.assertRaises(ValueError):
                PrecisionFallback(Double(), reference, **options)
        with self.assertRaises(ValueError):
            PrecisionFallback(Double())
        with patch.object(reference, "precision", "fp16", create=True), self.assertRaises(ValueError):
            PrecisionFallback(Double(), reference)
        with patch.object(reference, "half", True, create=True), self.assertRaises(ValueError):
            PrecisionFallback(Double(), reference)
        fast = Double()
        fast.confidence = False
        with self.assertRaises(ValueError):
            PrecisionFallback(fast, reference)
        with self.assertRaises(ValueError):
            model([])


@unittest.skipUnless(ENGINES, "합성 TensorRT 실행을 위한 ONNX 환경 필요")
class EngineTests(unittest.TestCase):
    def test_graph_pinned_inputs_mixed_precision_and_reference_transfers(self):
        import torch
        from fast_jpeg import PinnedInputs
        from test_direct_trt import direct, paired, mock_graphs

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        sample = photos(3, 7)
        with paired() as (folder, build), mock_graphs():
            common = dict(batches=(1, 2), capture_batches=(1, 2), cache_dir=folder)
            mixed, _ = direct.prepare(sample, pose_precision="fp32", confidence=True, **common)
            exact, _ = direct.prepare(sample, precision="fp32", **common)
            self.assertEqual(build.call_count, 3)
            fast = PinnedInputs(mixed, 2, pin_memory=False)
            fp32 = PinnedInputs(exact, 2, pin_memory=False)
            with self.assertRaises(ValueError):
                PrecisionFallback(fast, mixed)
            with self.assertRaises(ValueError):
                PrecisionFallback(fast, fp32, retry_batch=3)
            small = PinnedInputs(exact, 1, pin_memory=False)
            with self.assertRaisesRegex(ValueError, "전송 버퍼"):
                PrecisionFallback(fast, small, retry_batch=2)
            adapter = PrecisionFallback(fast, fp32)
            # 7은 검출 동점, 5는 관절 신뢰도가 낮은 사례다. 두 경우 모두 한 장만 재실행한다.
            a = adapter.detect_people(sample)
            b = adapter.detect_people(photos(5, 3))
            self.assertEqual(len(adapter.estimate_poses(a)), 2)
            self.assertEqual(len(adapter.estimate_poses(b)), 2)
            adapter(photos(3))
            report = adapter.execution([2, 2, 1])
            self.assertEqual(report["fallback"]["reasons"], {"det_close": 1, "pose_weak": 1})
            self.assertEqual(report["fast"]["pose"]["read_bytes"], 5 * 2128)
            self.assertEqual(report["fast"]["det"]["read_bytes"], 5 * 36 + 2822400)
            self.assertEqual(report["reference"]["det"]["read_bytes"], 2 * 36 + 2822400)
            self.assertEqual(report["reference"]["pose"]["read_bytes"], 2 * 1596)
            for stage in ("det", "pose"):
                self.assertEqual(report["fast"][stage]["graph_replays"], {2: 2, 1: 1})
                self.assertEqual(report["reference"][stage]["graph_replays"], {1: 2})
            adapter.reset_counters()
            self.assertEqual(adapter.execution([])["reference"]["pose"]["read_bytes"], 0)
            adapter(sample)
            exact.stages["pose"].read_bytes += 1
            with self.assertRaises(RuntimeError):
                adapter.execution([2])


if __name__ == "__main__":
    unittest.main()
