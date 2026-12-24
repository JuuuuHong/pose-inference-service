"""실제 사진·가중치 없이 선택적 재추론의 경계, 정밀도, 집계와 입력 순서를 검사한다."""
from importlib.util import find_spec
import json
import unittest
from unittest.mock import patch
import weakref

if find_spec("numpy"):
    import numpy as np
    if __package__:
        from .confidence_rules import RULES, select
        from .precision_fallback import MODES, PrecisionFallback, compare_batch
    else:
        from confidence_rules import RULES, select
        from precision_fallback import MODES, PrecisionFallback, compare_batch


def images(n):
    return [np.full((2, 2, 3), i, np.uint8) for i in range(n)]


class DirectDouble:
    """픽셀의 첫 숫자는 출력 순서 확인에만 쓴다. 신뢰도 입력은 별도 배열로 전달한다."""
    direct = batch_pixels = True

    def __init__(self, half):
        self.half = half
        self.precision = "fast" if half else "fp32"
        self.top = self.joints = None
        self.det_calls, self.pose_calls = [], []

    def detect(self, batch, mark=None, *, prepared=None, return_scores=False):
        ids = [int(x[0, 0, 0]) for x in batch]
        self.det_calls.append((ids, prepared is not None, return_scores))
        if mark:
            mark("det_forward")
        boxes = [(i, self.precision) for i in ids]
        scores = self.top if self.top is not None else np.tile(np.array([.9, .6], np.float32), (len(batch), 1))
        return (boxes, scores) if return_scores else boxes

    def estimate_poses(self, batch, boxes, mark=None, *, return_scores=False):
        ids = [int(x[0, 0, 0]) for x in batch]
        self.pose_calls.append((ids, return_scores))
        if ids != [box[0] for box in boxes]:
            raise ValueError("사진과 상자 순서가 다릅니다.")
        if mark:
            mark("pose_forward")
        output = [(i, det, self.precision) for i, det in boxes]
        scores = self.joints if self.joints is not None else np.full((len(batch), 133), .9, np.float32)
        return (output, scores) if return_scores else output


@unittest.skipUnless(find_spec("numpy"), "NumPy 전용 환경이 필요합니다.")
class RuleTests(unittest.TestCase):
    def test_original_masks_and_exclusive_reasons(self):
        signals = np.full((8, 133), .8, np.float32)
        signals[0, 9] = np.nan
        signals[1, :14] = .25
        signals[4, :] = .59
        signals[7, :] = .5
        det = np.array([[.8, .5], [.8, .7], [.3, .3], [.9, .8995],
                        [.8, .7], [.45, .1], [.9, .5], [.3, .299]], np.float32)
        expected = dict(off=[], weak=[0, 1, 7], cautious=[0, 1, 2, 3, 7], strict=[0, 1, 2, 3, 4, 5, 7])
        for rule in RULES:
            mask, counts = select(signals, det, rule, return_reasons=True)
            np.testing.assert_array_equal(mask, select(signals, det, rule))
            self.assertEqual(np.flatnonzero(mask).tolist(), expected[rule])
            self.assertEqual(sum(counts.values()), len(expected[rule]))
        self.assertEqual(select(signals, det, "strict", return_reasons=True)[1],
                         dict(nonfinite=1, pose_weak=2, det_threshold=1, det_close=1, pose_strict=1, det_strict=1))

    def test_quantiles_and_thresholds_agree_with_previous_implementation(self):
        rng = np.random.default_rng(588)
        for dtype in (np.float16, np.float32):
            scores = rng.uniform(.35, 1.45, (97, 133)).astype(dtype)
            det = np.sort(rng.uniform(.2, 1, (97, 2)).astype(np.float32), axis=1)[:, ::-1].copy()
            det[:4] = [[.30199, .2], [.30201, .2], [.8, .79901], [.8, .79899]]
            scores[:4] = .9
            low = np.percentile(scores.astype(np.float64), 10, axis=1)
            first, second = det.T
            weak = low <= .5
            cautious = weak | (np.abs(first - .3) < .002) | ((first >= .3) & (first - second <= .001))
            for rule, expected in (("weak", weak), ("cautious", cautious),
                                   ("strict", cautious | (low <= .6) | (first <= .5))):
                np.testing.assert_array_equal(select(scores, det, rule), expected)


@unittest.skipUnless(find_spec("numpy"), "NumPy 전용 환경이 필요합니다.")
class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.fast, self.full = DirectDouble(True), DirectDouble(False)

    def test_mixed_order_partial_retry_and_no_consumed_preparation(self):
        self.fast.joints = np.full((7, 133), .95, np.float32)
        self.fast.joints[[1, 3, 6]] = .25
        fn = PrecisionFallback(self.fast, self.full, "weak", retry_batch=2)
        marks = []
        result = fn(images(7), marks.append, prepared=[object() for _ in range(7)])
        self.assertEqual(result, [(i, "fp32", "fp32") if i in (1, 3, 6) else (i, "fast", "fast")
                                  for i in range(7)])
        self.assertEqual(self.fast.det_calls, [(list(range(7)), True, True)])
        self.assertEqual(self.full.det_calls, [([1, 3], False, False), ([6], False, False)])
        self.assertEqual(marks, ["det_forward", "pose_forward", "confidence_select"]
                         + ["retry_det_forward", "retry_pose_forward"] * 2)
        stats = fn.report(reset=True)
        self.assertEqual(stats["retry_fraction"], 3 / 7)
        self.assertEqual(stats["calls"]["redetected"], 3)
        self.assertEqual(stats["reasons"], {"pose_weak": 3})
        json.dumps(stats, allow_nan=False)
        self.assertIsNone(fn.report()["selected_fraction"])

    def test_fp32_detector_reuses_only_current_boxes(self):
        self.full.top = np.array([[.92, .5], [.3, .2]])
        fn = PrecisionFallback(self.fast, self.full, mode="det_fp32_pose_fast")
        self.assertEqual(fn(images(2)), [(0, "fp32", "fast"), (1, "fp32", "fp32")])
        self.assertEqual(self.full.det_calls, [([0, 1], False, True)])
        self.assertFalse(self.fast.det_calls)
        self.assertEqual(fn.calls["reused_current_boxes"], 1)
        self.full.top = None
        self.assertEqual(fn(images(1)), [(0, "fp32", "fast")])
        self.assertEqual(fn.report()["selected_fraction"], 1 / 3)

    def test_fp32_pose_recomputed_on_new_fp32_boxes(self):
        self.fast.top = np.array([[.9, .8999], [.8, .5]])
        fn = PrecisionFallback(self.fast, self.full, mode="det_fast_pose_fp32")
        self.assertEqual(fn(images(2)), [(0, "fp32", "fp32"), (1, "fast", "fp32")])
        self.assertEqual(self.full.pose_calls, [([0, 1], True), ([0], False)])
        self.assertFalse(self.fast.pose_calls)
        self.assertEqual(fn.calls["redetected"], 1)

    def test_cross_comparison_matches_independent_off_runs(self):
        batch = images(3)
        rows = compare_batch(self.fast, self.full, batch)
        self.assertEqual(set(rows), set(MODES))
        for m in (self.fast, self.full):
            self.assertEqual(len(m.det_calls), 1)
            self.assertEqual(len(m.pose_calls), 2)
        for mode in MODES:
            fn = PrecisionFallback(self.fast, self.full, "off", mode=mode)
            self.assertEqual(rows[mode], fn(batch))
            self.assertEqual(fn.report()["retry_fraction"], 0)
            self.assertFalse(fn.reasons)

    def test_failure_does_not_return_unverified_first_results(self):
        self.fast.joints = np.zeros((3, 133))
        fn = PrecisionFallback(self.fast, self.full)
        with patch.object(self.full, "estimate_poses", return_value=[]), self.assertRaises(ValueError):
            fn(images(3))
        self.assertEqual((fn.calls["selected"], fn.calls["repeated"], fn.calls["replaced"]), (3, 1, 0))
        self.assertEqual((fn.calls["failed_batches"], fn.calls["completed"]), (1, 0))
        self.fast.joints = np.ones((1, 132))
        with self.assertRaises(ValueError):
            fn(images(1))
        self.fast.top = np.ones((2, 2))
        with self.assertRaises(ValueError):
            fn(images(1))

    def test_no_input_or_scores_survive_between_calls(self):
        fn = PrecisionFallback(self.fast, self.full)

        def once():
            batch = images(1)
            signal = np.full((1, 133), .3)
            self.fast.joints = signal
            self.assertEqual(fn(batch), [(0, "fp32", "fp32")])
            self.fast.joints = None
            return weakref.ref(batch[0]), weakref.ref(signal)

        self.assertTrue(all(ref() is None for ref in once()))
        self.assertEqual(fn(images(1)), [(0, "fast", "fast")])
        self.assertEqual(fn.calls["repeated"], 1)

    def test_invalid_mode_or_non_pixels_rejected(self):
        for kwargs in (dict(rule="other"), dict(mode="both_fp32"), dict(mode="other"),
                       dict(retry_batch=True), dict(retry_batch=0)):
            with self.assertRaises(ValueError):
                PrecisionFallback(self.fast, self.full, **kwargs)
        with self.assertRaises(ValueError):
            PrecisionFallback(self.full, self.fast)
        fn = PrecisionFallback(self.fast, self.full)
        for batch in ([], ["photo.jpg"], [np.ones((2, 2))]):
            with self.assertRaises(ValueError):
                fn(batch)
        self.fast.batch_pixels = False
        with self.assertRaises(ValueError):
            PrecisionFallback(self.fast, self.full)


if __name__ == "__main__":
    unittest.main()
