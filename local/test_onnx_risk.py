"""실제 모델·사진 없이 정밀도 재검사 기준과 배치 내 대응을 확인한다."""
from importlib.util import find_spec
import unittest
from unittest.mock import Mock


AVAILABLE = all(find_spec(name) is not None for name in ("torch", "onnx", "numpy", "cv2"))
if AVAILABLE:
    import numpy as np
    if __package__:
        from .metal_confidence import Retry, select
        from .metal_risk import Guard
        from .precision_risk import box_signals, competing_peaks, needs_retry, pose_signals
    else:
        from metal_confidence import Retry, select
        from metal_risk import Guard
        from precision_risk import box_signals, competing_peaks, needs_retry, pose_signals


@unittest.skipUnless(AVAILABLE, "ONNX 전용 환경에서 실행하세요.")
class RiskTests(unittest.TestCase):
    def test_compact_pose_only_requires_the_same_unmodified_detector(self):
        models = [Mock(), Mock()]
        layer = object()
        for runner in models:
            runner.layers = {"det": layer}
            runner.precisions = {"det": (False, False, None, "model", "config")}
        fast, full = models
        fast.top_two = np.array([[.7, .3], [.9, .2]])
        fast.scores = np.full((2, 133), .8)
        fast.scores[1, :21] = .15
        fast.detect_people.side_effect = lambda images: [(im, im + 1) for im in images]
        fast.estimate_poses.side_effect = lambda people: [x + y for x, y in people]
        full.estimate_poses.side_effect = lambda people: [x * y for x, y in people]
        fn = Retry(fast, full, "weak", pose_only=True)
        self.assertEqual(fn([1, 2]), [3, 6])
        self.assertEqual(fn([4, 5]), [9, 30])
        full.estimate_poses.assert_called_with([(5, 6)])
        full.assert_not_called()
        self.assertEqual(fn.calls["reused_current_boxes"], 2)
        full.layers["det"] = object()
        with self.assertRaises(ValueError):
            Retry(fast, full, "weak", pose_only=True)
        full.layers["det"] = layer
        for runner in models:
            runner.precisions["det"] = (True, False, None, "model", "config")
        with self.assertRaises(ValueError):
            Retry(fast, full, "weak", pose_only=True)

    def test_confidence_matches_quantiles_and_uses_only_current_scores(self):
        scores = np.random.default_rng(732).uniform(.41, 1.3, (64, 133)).astype(np.float16)
        det = np.tile(np.array([[.7, .2]], np.float32), (64, 1))
        expected = np.percentile(scores.astype(np.float64), 10, axis=1) <= .5
        np.testing.assert_array_equal(select(scores, det, "weak"), expected)
        np.testing.assert_array_equal(select(scores, det, "cautious"), expected)
        np.testing.assert_array_equal(select(scores, det, "strict"),
                                      np.percentile(scores.astype(np.float64), 10, axis=1) <= .6)
        with self.assertRaises(ValueError):
            select(scores[:, :132], det, "weak")
        with self.assertRaises(ValueError):
            select(scores, det[:1], "strict")

    def test_compact_retry_updates_only_selected_images(self):
        quick = Mock(side_effect=lambda images: [v + 10 for v in images])
        full = Mock(side_effect=lambda images: [v + 100 for v in images])
        quick.scores = np.full((6, 133), .8)
        quick.scores[2, :16] = .2
        quick.scores[5, 42] = np.nan
        quick.top_two = np.array([[.8, .7], [.8, .7995], [.7, .6], [.3, .1], [.2, .2], [.9, .7]])
        predictor = Retry(quick, full, "cautious")
        self.assertEqual(predictor(list(range(6))), [10, 101, 102, 103, 14, 105])
        full.assert_called_once_with([1, 2, 3, 5])
        self.assertEqual(predictor.calls["first"], 6)
        self.assertEqual(predictor.calls["repeated"], 4)
        quick.scores = np.full((1, 133), .8)
        quick.top_two = np.array([[.6, .5]])
        self.assertEqual(predictor([9]), [19])
        self.assertEqual(full.call_count, 1)
        quick.scores = np.full((2, 133), .8)
        quick.top_two = np.array([[.6, .5], [.7, .6]])
        with self.assertRaises(ValueError):
            predictor([10])

    def test_peaks_from_other_labels_do_not_affect_gap(self):
        a = np.array([[[[1., .7]], [[12., 99.]]], [[[2., 2.]], [[-1., 7.]]]])
        b = np.array([[[[.95]], [[.2]]], [[[1.]], [[9.]]]])
        first, second = box_signals([a, b])
        self.assertAlmostEqual(first["gap"], .05)
        self.assertAlmostEqual(second["gap"], 0.)
        a[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            box_signals([a, b])

    def test_z_is_in_millimeters_and_xy_in_pixels(self):
        x, y, z = (np.zeros((133, n), np.float32) for n in (576, 768, 576))
        for axis in (x, y, z):
            axis[:, 0:2] = [1., .999]
        before = pose_signals((x, y, z), (288., 384.))
        self.assertEqual((before["wide_xy"], before["wide_z"]), (0., 0.))
        x[:, 20], z[:, 40] = .999, .999
        after = pose_signals((x, y, z), (288., 384.))
        self.assertEqual(after["near_xy"], 10.)
        self.assertAlmostEqual(after["near_z"], 2174.4869 * 40 / 288)
        with self.assertRaises(ValueError):
            competing_peaks(z[:3])

    def test_partial_retry_must_not_shift_other_results(self):
        good = dict(border=1., peak=3., gap=.9, min_abs_score=2., mid_xy=0, mid_z=0)
        bad = dict(good, gap=.0001)
        self.assertFalse(needs_retry(bad, "mid", det_half=False))
        fast = Mock(return_value=[0, 1, 2, 3], signals=[good, bad, good, bad])
        full = Mock(return_value=[10, 30])
        checked = Guard(fast, full, "mid", True)
        self.assertEqual(checked(["a", "b", "c", "d"]), [0, 10, 2, 30])
        self.assertEqual(checked.last, [0, 1, 2, 3])
        self.assertEqual(checked.retried, 2)
        full.assert_called_once_with(["b", "d"])

    def test_pose_retry_uses_same_crop(self):
        good = dict(min_abs_score=2., near_xy=0, near_z=0)
        fast = Mock(return_value=[1, 2], signals=[dict(good, near_z=13), good], last_boxes=[12, 20])
        full = Mock()
        full.estimate_poses.return_value = [10]
        self.assertEqual(Guard(fast, full, "near", False)(["a", "b"]), [10, 2])
        full.assert_not_called()
        full.estimate_poses.assert_called_once_with([("a", 12)])
