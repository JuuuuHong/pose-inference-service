"""원본 분리, 임곗값 선택과 새 집합 평가의 경계를 확인한다."""
from importlib.util import find_spec
from pathlib import Path
import unittest

AVAILABLE = all(find_spec(p) is not None for p in ("torch", "onnx", "numpy", "cv2"))
if AVAILABLE:
    import numpy as np
    from metal_calibrate import split_sources
    from risk_features import apply, features
    import risk_frontier as fit


@unittest.skipUnless(AVAILABLE, "ONNX 환경에서 실행")
class RiskTests(unittest.TestCase):
    def test_source_images_never_overlap(self):
        paths = [Path(f"photo-{i:04d}.jpg") for i in range(1000)]
        groups = split_sources(paths, 5)
        self.assertEqual([len(g) for g in groups], [600, 200, 200])
        self.assertEqual(groups, split_sources(paths[::-1], 5))
        self.assertEqual(set().union(*groups), set(paths))
        with self.assertRaises(ValueError):
            split_sources(paths[:-1] + [paths[0]], 1)

    def test_signals_and_limits(self):
        scores = np.random.default_rng(8).uniform(-.1, .9, (4, 133)).astype(np.float32)
        top = np.array([[.9, .8999], [.301, .25], [.299, .299], [.28, .15]])
        x = features(scores, top)
        np.testing.assert_allclose(x["tenth"], np.percentile(scores.astype(np.float64), 10, axis=1))
        np.testing.assert_array_equal(apply(x, [("gap", .001), ("border", .002)]),
                                      [True, True, True, False])
        self.assertEqual(set(x), {k for k, _ in fit.grid()})
        with self.assertRaises(ValueError):
            features(scores, top[:, ::-1])
        with self.assertRaises(ValueError):
            features(scores[:2], top)
        scores[0, 2] = float("inf")
        with self.assertRaises(ValueError):
            features(scores, top)

    def test_selection_cannot_access_the_held_out_partition(self):
        x = features(np.ones((20, 133)), np.tile([.91, .36], (20, 1)))
        x["gap"][:2] = [1e-5, .0002]
        x["border"][2:4] = .0005
        flags = {k: np.zeros(20, dtype=bool) for k in fit.BASELINES}
        sample = x, flags, np.array([1.02]*4 + [.1]*16)
        chosen, rankings = fit.choose(sample, sample)
        self.assertEqual(rankings[0]["validation"]["remaining"], 0)
        self.assertEqual(rankings[0]["validation"]["selected"], 4)
        held_out = x, flags, np.array([0]*19 + [1.02])
        self.assertEqual(fit.evaluate(held_out, chosen)["remaining"], 1)
        self.assertEqual(fit.summary(np.array([1., 1.001]), np.array([False, False]))["first_wrong"], 1)
        self.assertEqual(fit.number(np.array([True, False, False, True])), 9)


if __name__ == "__main__":
    unittest.main()
