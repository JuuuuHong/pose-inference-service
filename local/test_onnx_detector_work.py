"""두 층의 경계 패딩과 모든 클래스의 후보가 선택적 회귀에서도 유지되는지 확인한다."""
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock


AVAILABLE = all(find_spec(n) is not None for n in ("numpy", "onnx", "onnxruntime", "torch"))
if AVAILABLE:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper
    from detector_work import (Head, cpu_session, dependencies, halo, plan, profile,
                               regression_rows, selected_regression, split_graph)


def stencil(x):
    # 경계 밖의 0도 편향이 있는 첫 층을 통과하면 값이 달라진다. 층마다 별도로 패딩한다.
    h, w = x.shape[-2:]
    for _ in range(2):
        padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
        x = 1 + sum(padded[:, :, y:y+h, z:z+w] for y in range(3) for z in range(3))
        x = np.maximum(x, 0)
    return np.repeat(x, 4, axis=1)


def mock_detector():
    # 가중치를 쓰지 않는 분류 경로와 편향이 있는 실제 3×3 합성곱 두 층으로 나눈다.
    nodes, inputs, classes, regression, heads = [], [], [], [], []
    for s in (8, 16, 32):
        side, feature = 640 // s, f"f{s}"
        shape = ["batch", 1, side, side]
        inputs.append(helper.make_tensor_value_info(feature, TensorProto.FLOAT, shape))
        classes.append(helper.make_tensor_value_info(f"cls{s}", TensorProto.FLOAT, shape))
        regression.append(helper.make_tensor_value_info(f"reg{s}", TensorProto.FLOAT, ["batch", 4, side, side]))
        nodes.append(helper.make_node("Identity", [feature], [f"cls{s}"]))
        start = len(nodes)
        value = feature
        for j in range(2):
            count = 1 if not j else 4
            prefix = f"n{s}_{j}"
            for suffix, array in (("w", np.ones((count, 1, 3, 3), np.float32)), ("b", np.ones(count, np.float32))):
                nodes.append(helper.make_node("Constant", [], [prefix+suffix], value=numpy_helper.from_array(array)))
            nodes.append(helper.make_node("Conv", [value, prefix+"w", prefix+"b"], [prefix], pads=[1] * 4))
            value = f"reg{s}" if j else prefix + "_relu"
            nodes.append(helper.make_node("Relu", [prefix], [value]))
        heads.append(Head(s, feature, 1, frozenset(range(start, len(nodes))), (18, 72, 0)))
    graph = helper.make_graph(nodes, "toy", inputs, classes + regression)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), heads


@unittest.skipUnless(AVAILABLE, "별도 ONNX 가상 환경에서 실행하세요.")
class WorkTests(unittest.TestCase):
    def test_partial_tiles_and_real_boundaries(self):
        rng = np.random.default_rng(501)
        for shape in ((1, 1), (2, 4), (8, 10), (19, 20), (40, 40), (80, 80)):
            feature = rng.integers(-4, 5, (1, 1, *shape)).astype(np.float32)
            baseline = stencil(feature)[0].transpose(1, 2, 0)
            for density in (0., .001, .05, .7, 1.):
                mask = rng.random(shape) < density
                if density > 0:
                    mask[0, 0] = mask[0, -1] = mask[-1, 0] = mask[-1, -1] = True
                for mode in ("dense", "levels", "bounds", "padded", "auto", "aligned", 4, 8, 16):
                    actual, area, _ = selected_regression(feature, mask, stencil, mode)
                    np.testing.assert_array_equal(actual, baseline[mask])
                    if mode in ("auto", "aligned", "levels"):
                        self.assertLessEqual(area, mask.size)

    def test_split_branches_keep_original_convolutions(self):
        model, heads = mock_detector()
        need = dependencies(model.graph)
        for h in heads:
            self.assertEqual(need[f"reg{h.stride}"], h.nodes)
            self.assertFalse(need[f"cls{h.stride}"] & h.nodes)
        original = cpu_session(model, 1)
        front, branches = split_graph(model, heads)
        rng = np.random.default_rng(501)
        feed = {h.feature: rng.integers(-4, 5, (1, 1, h.side, h.side)).astype(np.float32) for h in heads}
        baseline = original.run(None, feed)
        split = cpu_session(front, 1).run(None, feed)
        for i, (branch, h) in enumerate(zip(branches, heads, strict=True)):
            np.testing.assert_array_equal(split[i], baseline[i])
            session = cpu_session(branch, 1)
            mask = rng.random((h.side, h.side)) < .01
            mask[-1, -1] = mask[0, 0] = True
            result, _, _ = selected_regression(split[3+i], mask, lambda v: session.run(None, {h.feature: v})[0], 4)
            np.testing.assert_array_equal(result, baseline[3+i][0].transpose(1, 2, 0)[mask])
        # 다른 연산 구조에서 두 칸의 여백을 그대로 적용하지 않는다.
        with self.assertRaises(ValueError):
            profile(mock_detector()[0])

    def test_all_classes_and_cell_order(self):
        rng = np.random.default_rng(17)
        heads = [Head(s, "feature", 1, frozenset(), (18, 18, 8)) for s in (8, 16, 32)]
        scores = [np.full((1, 80, h.side, h.side), -10, np.float32) for h in heads]
        features = [rng.integers(-4, 5, (1, 1, h.side, h.side)).astype(np.float32) for h in heads]
        scores[0][0, 79, 0, 0] = -1
        scores[1][0, 0, 39, 39] = 4
        scores[1][0, 42, 39, 39] = 8
        scores[2][0, 0, 0, 1] = np.nextafter(np.float32(-1), np.float32(-2))
        scores[2][0, 0, -1, -1] = 4
        dense, _ = regression_rows(scores + features, heads, [stencil] * 3, "dense")
        rows, stats = regression_rows(scores + features, heads, [stencil] * 3, "auto")
        np.testing.assert_array_equal(rows, dense)
        np.testing.assert_array_equal(rows[:, 1], [0, 7999, 8399])
        self.assertEqual(rows[1, 2 + 42], 8)
        self.assertEqual([r["candidates"] for r in stats], [1, 1, 1])
        self.assertTrue(all(r["sparse_lower"] <= r["flops"] for r in stats))

    def test_no_candidates_and_sparse_neighborhood(self):
        mask = np.zeros((20, 20), dtype=bool)
        run = Mock()
        result, area, tiles = selected_regression(np.ones((1, 1, 20, 20), np.float32), mask, run)
        self.assertEqual((result.shape, area, tiles), ((0, 4), 0, 0))
        run.assert_not_called()
        mask[0, 0] = True
        self.assertEqual(halo(mask).sum(), 4)
        mask[0, 1] = True
        self.assertEqual(halo(mask).sum(), 6)
        mask[10, 10] = True
        self.assertEqual(halo(mask).sum(), 15)

    def test_level_skip_and_aligned_halo(self):
        mask = np.zeros((80, 80), dtype=bool)
        self.assertFalse(plan(mask, "levels")[0])
        mask[-1, -1] = True
        dense, _ = plan(mask, "levels")
        self.assertEqual(dense, [(0, 0, 80, 80)])
        rects, _ = plan(mask, "aligned")
        self.assertEqual(rects, [(48, 48, 32, 32)])
        mask[0, 0] = True
        rects, _ = plan(mask, "aligned")
        self.assertEqual(rects, [(0, 0, 32, 32), (48, 48, 32, 32)])
        self.assertEqual(plan(mask[:20, :20], "aligned")[0], [(0, 0, 20, 20)])

    def test_rejects_malformed_outputs(self):
        feature = np.ones((1, 1, 20, 20), np.float32)
        mask = np.ones((20, 20), bool)
        for invalid in (lambda x: x, lambda x: stencil(x).astype(np.float16), lambda x: stencil(x) * np.nan):
            with self.assertRaises(ValueError):
                selected_regression(feature, mask, invalid)
        for args in ((mask.astype(np.uint8), 4), (mask, 0), (mask, True), (mask, "bad")):
            with self.assertRaises(ValueError):
                plan(*args)


if __name__ == "__main__":
    unittest.main()
