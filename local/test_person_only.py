"""사람 단일 채널의 반례와 변환 합성곱의 모든 위치별 기저를 검증한다."""

import sys
import unittest
from importlib.util import find_spec
from pathlib import Path


AVAILABLE = all(find_spec(n) is not None for n in ("numpy", "onnx", "onnxruntime"))
if AVAILABLE:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import numpy as np
    import person_only as person


@unittest.skipUnless(AVAILABLE, "ONNX 환경 필요")
class PersonOnlyTests(unittest.TestCase):
    def test_same_person_different_rank(self):
        w = np.array([[1, -1], [0, 1]], np.float32)
        b = np.array([-1, -2], np.float32)
        for side in (80, 40, 20):
            for limit in (100, 300):
                case = person.collision(w, b, side, limit, 30000)
                self.assertTrue(case["person_equal"])
                self.assertEqual(case["sparse_rank"], 1)
                self.assertEqual(case["crowded_rank_lower_bound"], limit + 1)
                self.assertGreater(case["rival_logit"], case["person_logit"])

    def test_preconditions(self):
        w = np.array([[1, -1], [0, 1]], np.float32)
        b = np.array([-1, -2], np.float32)
        for grid, limit, pre in ((20, 361, 30000), (20, 300, 10), (40, 0, 30000), (17, 100, 30000)):
            with self.assertRaises(ValueError):
                person.collision(w, b, grid, limit, pre)
        with self.assertRaises(ValueError):
            person.collision(np.abs(w), b, 80, 100, 30000)
        with self.assertRaises(ValueError):
            person.collision(np.stack((w[0], w[0])), b, 80, 100, 30000)

    def test_individual_basis_impulses(self):
        # 입력 위치와 필터 위치의 모든 조합을 검사하면 이중선형 연산 전체를 확인하게 된다.
        kernels = np.eye(9).reshape(9, 1, 3, 3)
        for m, stride, balanced in ((2, 1, False), (4, 1, False), (4, 2, False), (4, 1, True)):
            with self.subTest(tile=m, stride=stride, balanced=balanced):
                size = (m - 1) * stride + 3
                x = np.eye(size**2).reshape(size**2, 1, size, size)
                pred = person.winograd(x, kernels, m, stride=stride, balanced=balanced)
                patches = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(-2, -1))
                ref = patches[:, 0, ::stride, ::stride].reshape(-1, m, m, 9).transpose(0, 3, 1, 2)
                np.testing.assert_allclose(pred, ref, rtol=0, atol=1e-13)

    def test_multiple_input_channels(self):
        kernel = np.random.default_rng(9).standard_normal((6, 11, 3, 3), dtype=np.float32)
        for m, stride in ((2, 1), (4, 1), (4, 2)):
            scores = person.sample_error(kernel, m, stride)
            self.assertLess(scores["transform64"]["relative_rms"], 1e-12)
            self.assertLess(scores["transform32"]["relative_rms"], 1e-4)
            self.assertGreater(scores["transform_round16"]["relative_rms"], 0)

    def test_conversion_cost_counts_border_and_untouched_layers(self):
        a = dict(cin=4, cout=5, h=7, w=9, direct=22680, eligible=True, stride2=False)
        b = dict(a, eligible=False, stride2=True)
        c = dict(a, eligible=False)
        count = person.cost([a, b, c], 4, True)
        self.assertEqual(count["eligible_count"], 2)
        self.assertEqual(count["core"], 2 * 4 * 5 * (36 + 81) * 2 * 3)
        self.assertEqual(count["remaining"], 22680)
        self.assertEqual(count["core_plus_remaining"], count["remaining"] + count["core"])
        self.assertGreater(count["with_transforms"], count["core_plus_remaining"])
        self.assertEqual(person.cost([a, b, c], 4)["eligible_count"], 1)

    def test_unsupported_tile_or_shape(self):
        with self.assertRaises(ValueError):
            list(person.phases(2, 2))
        with self.assertRaises(ValueError):
            list(person.phases(4, 3))
        with self.assertRaises(ValueError):
            person.winograd(np.ones((1, 1, 4, 4)), np.ones((3, 1, 3, 3)), 4)

    def test_isolated_onnx_projection(self):
        weights = np.random.default_rng(3).standard_normal((80, 16), dtype=np.float32)
        measured = person.cpu_projection(weights, np.zeros(80, np.float32), 7)
        self.assertEqual(measured["cells"], 49)
        self.assertLessEqual(measured["changed"], measured["cells"])
        self.assertLess(measured["max_delta"], 1e-4)


if __name__ == "__main__":
    unittest.main()
