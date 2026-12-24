"""실제 모델을 읽지 않고 보정 분리와 INT8 그래프의 가중치 형식을 검사한다."""
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path


AVAILABLE = all(find_spec(name) is not None for name in ("onnx", "onnxruntime", "torch", "cv2"))
if AVAILABLE:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import onnx
    from onnx import TensorProto, helper
    from int8_export import coverage, promote_weights, result_path, split
    from int8_validate import holdout


@unittest.skipUnless(AVAILABLE, "별도 ONNX 가상 환경에서 실행하세요.")
class Int8Checks(unittest.TestCase):
    def test_calibration_samples_cannot_be_tested(self):
        names = [f"{i:02}.jpg" for i in range(18)]
        calibration, evaluation = split(names, 878, 4)
        manifest = dict(seed=878, calibration=calibration)
        rows = [(Path(name), None) for name in reversed(names)]
        selected = holdout(rows, manifest, 14)
        self.assertEqual([p.name for p, _ in selected], evaluation)
        self.assertTrue(set(calibration).isdisjoint(evaluation))
        with self.assertRaises(ValueError):
            holdout(rows, manifest, 15)
        with self.assertRaises(ValueError):
            holdout(rows, dict(seed=878, calibration=["missing.jpg"]), 1)

    def test_duplicate_or_empty_split(self):
        for names, count in (([1, 1, 2], 1), ([1, 2], 2), ([1, 2], 0)):
            with self.assertRaises(ValueError):
                split(names, 878, count)

    def test_larger_calibration_preserves_holdout_and_artifacts(self):
        names = [f"{i:03}.jpg" for i in range(100)]
        first, first_eval = split(names, 878, 4)
        more, more_eval = split(names, 878, 32)
        self.assertEqual(first, more[:4])
        self.assertEqual(first_eval[:4], more_eval[:4])
        self.assertEqual(len(set(more) - set(first)), 28)
        self.assertTrue(set(more).isdisjoint(more_eval))
        self.assertEqual(set(more) | set(more_eval), set(names))
        self.assertNotEqual(result_path(878, 4), result_path(878, 32))
        with self.assertRaises(ValueError):
            split(names[:35], 878, 32)
        rows = [(Path(name), None) for name in names]
        with self.assertRaises(ValueError):
            holdout(rows, dict(seed=878, calibration=more, holdout=more[:4]), 4)

    def test_only_constant_weight_becomes_initializer(self):
        value = helper.make_tensor("v", TensorProto.FLOAT, [1, 1, 1, 1], [1.125])
        nodes = [helper.make_node("Constant", [], [key], value=value) for key in ("x", "w")]
        nodes.append(helper.make_node("Conv", ["x", "w"], ["y"]))
        graph = helper.make_graph(nodes, "sample", [], [])
        promote_weights(graph)
        self.assertEqual([n.op_type for n in graph.node], ["Constant", "Conv"])
        self.assertEqual([v.name for v in graph.initializer], ["w"])
        self.assertEqual(onnx.numpy_helper.to_array(graph.initializer[0]).item(), 1.125)
        self.assertEqual(graph.node[1].input[1], "w")

    def test_only_symmetric_per_output_channel_is_counted(self):
        nodes = [helper.make_node("DequantizeLinear", ["x", "sx", "zx"], ["xf"]),
                 helper.make_node("DequantizeLinear", ["w", "sw", "zw"], ["wf"], axis=0),
                 helper.make_node("Conv", ["xf", "wf"], ["y"])]
        values = [helper.make_tensor("w", TensorProto.INT8, [2, 1, 1, 1], [12, -8]),
                  helper.make_tensor("sw", TensorProto.FLOAT, [2], [.1, .2]),
                  helper.make_tensor("zw", TensorProto.INT8, [2], [0, 0]),
                  helper.make_tensor("zx", TensorProto.INT8, [], [0])]
        model = helper.make_model(helper.make_graph(nodes, "sample", [], [], values))
        self.assertEqual(coverage(model), 1)
        model.graph.initializer[-1].int32_data[0] = 1
        with self.assertRaises(ValueError):
            coverage(model)
        model.graph.initializer[-1].int32_data[0] = 0
        model.graph.node[1].attribute[0].i = 1
        with self.assertRaises(ValueError):
            coverage(model)


if __name__ == "__main__":
    unittest.main()
