"""실제 추론이나 모델 가중치 로드 없이 연산량·메타데이터 계산을 확인한다."""
import importlib.util
import io
import math
import unittest

import compute_floor as cf


class OperationTests(unittest.TestCase):
    def test_grouped_conv(self):
        # 3×3 입력에 둘레 한 칸을 추가하면 각 축에서 유효한 곱은 2+3+2개다.
        full, inner = cf.conv((1, 4, 3, 3), (8, 2, 3, 3), (1, 8, 3, 3), group=2, pads=(1,) * 4)
        self.assertEqual((full, inner), (8 * 2 * 9 * 9, 8 * 2 * 7 * 7))

    def test_dilated_strided_asymmetric_padding(self):
        for step in (1, 2, 3):
            for dilation in (1, 2):
                h = 1 + (7 + 1 + 2 - 1 - 2 * dilation) // step
                w = 1 + (6 + 0 + 1 - 1 - dilation) // 2
                full, valid = cf.conv((2, 4, 7, 6), (4, 1, 3, 2), (2, 4, h, w), group=4,
                                      pads=(1, 0, 2, 1), strides=(step, 2), dilations=(dilation,) * 2)
                brute = sum(0 <= r * step + i * dilation - 1 < 7 and 0 <= c * 2 + j * dilation < 6
                            for r in range(h) for c in range(w) for i in range(3) for j in range(2))
                self.assertEqual((full, valid), (2 * 4 * h * w * 6, 2 * 4 * brute))

    def test_vectors_batched_matmul_and_gemm_transposes(self):
        self.assertEqual(cf.matrix((13,), (13,), ()), 13)
        self.assertEqual(cf.matrix((7, 3, 5), (5,), (7, 3)), 7 * 3 * 5)
        self.assertEqual(cf.matrix((5,), (7, 5, 3), (7, 3)), 7 * 3 * 5)
        self.assertEqual(cf.matrix((2, 1, 5, 3), (7, 3, 4), (2, 7, 5, 4)), 2 * 7 * 5 * 3 * 4)
        self.assertEqual(cf.matrix((3, 2), (4, 3), (2, 4), gemm=True, trans_a=True, trans_b=True), 24)

    def test_unresolved_dimensions_cannot_silently_become_zero(self):
        with self.assertRaises(ValueError):
            cf.conv((1, 3, 4, 4), (4, 2, 3, 3), (1, 4, 2, 2))
        with self.assertRaises(ValueError):
            cf.conv((1, 2, 4, 4), (4, 2, 3, 3), (1, 4, 3, 3))
        for a, b, y in [((1, 0), (2, 3), (1, 3)), ((3,), (4,), ()),
                        ((1, 3), (3, 2), (1, 1)), ((3, 2, 4), (2, 4, 1), (3, 2, 1))]:
            with self.assertRaises(ValueError):
                cf.matrix(a, b, y)

    def test_nvidia_dense_and_target_units(self):
        self.assertEqual(cf.DENSE, dict(fp32=30.3, tf32=60., fp16=121., int8=242.5))
        result = cf.ceiling(1_000_000_000, .75)
        self.assertEqual(result["fps_at_peak"], 750)
        self.assertEqual(result["shortfall_pct"], 0)
        self.assertEqual(result["full_gpus_needed"], 8)
        self.assertEqual(result["fleet_fps_one_lost"], 5250)
        for bad in (0, -1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                cf.ceiling(1, bad)

    def test_invalid_varints(self):
        for raw in (b"", b"\x80", b"\xff" * 10):
            with self.assertRaises(ValueError):
                cf._varint(io.BytesIO(raw))


@unittest.skipUnless(importlib.util.find_spec("onnx"), "ONNX 전용 환경에서 검사한다.")
class GraphTests(unittest.TestCase):
    def test_metadata_skips_raw_weights_but_preserves_shape_constants(self):
        import onnx
        helper, tensor = onnx.helper, onnx.TensorProto
        weight = helper.make_tensor("w", tensor.FLOAT, [32, 128], bytes(16384), raw=True)
        dims = helper.make_tensor("size", tensor.INT64, [1], [128])
        source = helper.make_model(helper.make_graph([], "probe", [], [], [weight, dims]))
        data = source.SerializeToString()
        thin = onnx.ModelProto()
        skipped = cf._read(io.BytesIO(data), len(data), thin)
        self.assertEqual(skipped, 16384)
        self.assertEqual(cf.shapes(thin.graph)["w"], (32, 128))
        self.assertFalse(thin.graph.initializer[0].raw_data)
        self.assertEqual(thin.graph.initializer[1], dims)
        with self.assertRaises(ValueError):
            cf._read(io.BytesIO(data[:-3]), len(data) - 3, onnx.ModelProto())

    @unittest.skipUnless(all((cf.MODEL_DIR / f"{m}.onnx").exists() for m in ("det", "pose")),
                         "기존 축약 ONNX가 있을 때만 실파일과 대조한다.")
    def test_saved_models(self):
        data = cf.report()
        det, pose = data["models"]["det"], data["models"]["pose"]
        self.assertEqual((det["input"], pose["input"]), ((1, 640, 640, 3), (1, 384, 288, 3)))
        self.assertEqual(det["counted"]["Conv"], dict(count=182, mac=141_189_760_000))
        self.assertEqual(pose["counted"]["Conv"], dict(count=140, mac=29_115_381_760))
        # 133개 관절의 선형층과 두 어텐션 내적을 각 입력 크기로 독립 검산한다.
        expected = 133 * ((108 + 432) * 128 + 256 * 1152 + 133 * (128 + 512)
                          + 512 * 256 + 256 * (576 + 768 + 576))
        self.assertEqual(pose["counted"]["MatMul"], dict(count=9, mac=expected))
        self.assertEqual(data["direct"]["ops_per_image"], 340_895_367_424)
        self.assertEqual(data["skip_pad"]["ops_per_image"], 330_604_532_704)
        self.assertAlmostEqual(data["direct"]["modes"]["fp16"]["fps_at_peak"], 354.94762, places=4)
        self.assertEqual(data["skip_pad"]["modes"]["int8"]["full_gpus_needed"], 9)


if __name__ == "__main__":
    unittest.main()
