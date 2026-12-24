"""검출기의 고정 여백, 경계 의존성, 전역 평균 전파와 분할 경계를 검증한다."""
import io
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path


AVAILABLE = all(find_spec(n) is not None for n in ("onnx", "numpy"))
ROOT = Path(__file__).resolve().parent
if AVAILABLE:
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import detector_padding as dp


@unittest.skipUnless(AVAILABLE, "별도 ONNX 가상 환경에서 실행하세요.")
class PaddingTests(unittest.TestCase):
    def test_geometry_and_stride_match_explicit_windows(self):
        self.assertEqual(dp.resized(240, 320), (480, 640))
        self.assertEqual(dp.resized(640, 427), (640, 427))
        self.assertEqual(dp.resized(1, 2_000), (1, 640))
        for pad, stride in ((0, 1), (1, 1), (1, 2), (2, 1), (4, 1), (6, 1)):
            for length in range(17):
                expected = [any(0 <= i * stride + d < length for d in range(-pad, pad+1))
                            for i in range(16 // stride)]
                actual = dp.spread(length, 16 // stride, pad, stride)
                np.testing.assert_array_equal(np.arange(16 // stride) < actual, expected)

    def test_partial_kernel_and_implicit_padding_do_not_overlap(self):
        for pad, stride in ((0, 1), (1, 1), (1, 2), (2, 1)):
            for n in range(1, 9):
                src = dp.Support(8, np.array([n]), np.array([n]), 0)
                side = 8 // stride
                live = dp.spread(src.strict, side, pad, stride)
                dst = dp.Support(side, live, live, pad)
                partial = outside = active = 0
                for y in range(side):
                    for x in range(side):
                        for dy in range(-pad, pad+1):
                            for dx in range(-pad, pad+1):
                                i, j = y * stride + dy, x * stride + dx
                                if not (0 <= i < 8 and 0 <= j < 8):
                                    outside += 1
                                    active += int(y < live[0])
                                elif y < live[0] and i >= n:
                                    partial += 1
                k = 2 * pad + 1
                self.assertEqual(dp.overlap_taps(src, dst, k, stride, pad)[0], partial)
                total, dynamic = dp.outside_taps(src, dst, k, stride, pad)
                self.assertEqual((total, dynamic[0]), (outside, active))

    def test_gate_depends_on_picture_across_whole_map(self):
        a = dp.Support(160, np.array([95, 121]), np.array([95, 121]), 55)
        gate = dp.Support(1, np.ones(2, int), np.ones(2, int), None)
        result = dp.merge([a, gate], 160)
        np.testing.assert_array_equal(result.strict, [160, 160])
        np.testing.assert_array_equal(result.local, [95, 121])
        self.assertIsNone(result.radius)

    def test_three_stages_preserve_receptive_field_for_every_image_shape(self):
        lengths = np.arange(1, 641)
        end, live = dp.required_prefix(lengths, 55, 4, 640, 32)
        a, live_a = dp.required_prefix(lengths, 7, 4, 640, 32)
        b, live_b = dp.required_prefix(live_a, 6, 1, 160, 8)
        c, live_c = dp.required_prefix(live_b, 6, 1, 160, 8)
        np.testing.assert_array_equal(live_c, live)
        for limit, n, radius, step, cap, alignment in (
                (end, live, 55, 4, 640, 32), (a, live_a, 7, 4, 640, 32),
                (b, live_b, 6, 1, 160, 8), (c, live_c, 6, 1, 160, 8)):
            required = np.minimum(cap, (n - 1) * step + radius + 1)
            self.assertTrue(np.all((limit >= required) & (limit < required + alignment)))
            self.assertFalse(np.any(limit % alignment))

    def test_crop_shape_keeps_orientation_and_separate_sizes(self):
        self.assertEqual(dp.crop_shape(640, 640), (1, 640, 160, 160))
        for short in (1, 322, 427, 480, 626, 639):
            width = dp.crop_shape(640, short)
            height = dp.crop_shape(short, 640)
            self.assertNotEqual(height[0], width[0])
            self.assertEqual(height[1:], width[1:])
            self.assertLessEqual(width[1] // 4, width[2])
            self.assertLessEqual(width[2], width[3])

    def test_assembly_uses_exact_position_and_preserves_static_values(self):
        for axis in (2, 3):
            baseline = np.arange(2*8*8).reshape(1, 2, 8, 8)
            crop = dp.band(baseline, axis, 0, 6) + 200
            actual = dp.assemble(crop, baseline, axis, 5, 7)
            expected = dp.band(baseline, axis, 0, 7).copy()
            dp.band(expected, axis, 0, 5)[:] += 200
            np.testing.assert_array_equal(actual, expected)
            with self.assertRaises(ValueError):
                dp.assemble(crop, baseline, axis, 7, 8)

    def test_truncated_fields_are_rejected(self):
        for raw in (b"\x80", b"\x0a\x04a", b"\x0d\x01", b"\x0f"):
            with self.assertRaises(ValueError):
                list(dp._sections(io.BytesIO(raw), len(raw)))

    @unittest.skipUnless((ROOT / "results/onnx-graphs/det.onnx").is_file(), "원본 ONNX가 필요합니다.")
    def test_model_has_no_picture_independent_tail_after_first_gate(self):
        lengths = np.array([322, 427, 480, 640])
        layers, states = dp.profile(dp.read_graph(dp.DETECTOR), lengths)
        result = dp.bounds(layers, lengths)
        self.assertEqual(result["detector_flops"], 282_379_520_000)
        self.assertEqual(result["weights"], 102_107_320)
        self.assertEqual(len(result["fixed_layers"]), 18)
        self.assertTrue(all(not layer["fixed"][-1] for layer in layers))
        np.testing.assert_array_equal(states[dp.LATE].strict, [95, 121, 134, 160])
        np.testing.assert_array_equal(states["/Mul_18_output_0"].strict, [160] * 4)
        costs = result["segmentation_by_count"]
        self.assertEqual(costs[0]["mean_flops"], result["one_cut"]["mean_flops"])
        self.assertLessEqual(result["three_cuts"]["mean_flops"], costs[2]["mean_flops"])
        self.assertTrue(all(a["mean_flops"] <= b["mean_flops"] for a, b in zip(costs, costs[1:])))
        self.assertLessEqual(costs[-1]["mean_flops"], result["fixed"]["mean_flops"])


if __name__ == "__main__":
    unittest.main()
