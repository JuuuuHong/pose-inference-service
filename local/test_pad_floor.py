"""실제 추론을 쓰지 않고 두 축의 순서 있는 패치와 배경 의존성 축약식을 비교한다."""
from importlib.util import find_spec
import unittest

import pad_floor as pf


def symbolic_step(grid, active, pad, stride):
    """작은 2차원 격자를 전개한다. 입력 값을 계산하지 않고 기호의 동등성만 비교한다."""
    n = len(grid)
    seen, distinct_taps, distinct_patches = {}, set(), set()
    next_grid, next_active = [], []
    cells = valid = fixed_taps = 0
    for y in range(0, n, stride):
        row, live = [], []
        for x in range(0, n, stride):
            key = []
            dynamic, touched = False, 0
            for dy in range(-pad, pad + 1):
                for dx in range(-pad, pad + 1):
                    i, j = y + dy, x + dx
                    if not (0 <= i < n and 0 <= j < n):
                        key.append(0)
                        continue
                    touched += 1
                    key.append(grid[i][j])
                    if active[i][j]:
                        dynamic = True
                    else:
                        distinct_taps.add((dy, dx, grid[i][j]))
                        fixed_taps += 1
            value = seen.setdefault(tuple(key), len(seen) + 1)
            if not dynamic:
                if value in distinct_patches:
                    cells += 1
                    valid += touched
                distinct_patches.add(value)
            row.append(value)
            live.append(dynamic)
        next_grid.append(row)
        next_active.append(live)
    return next_grid, next_active, (cells, valid, fixed_taps - len(distinct_taps))


class GeometryTests(unittest.TestCase):
    def test_dimensions_match_original_rounding_and_buckets(self):
        self.assertEqual(pf.resized(320, 240), (640, 480))
        self.assertEqual(pf.resized(427, 640), (427, 640))
        self.assertEqual(pf.resized(300, 199), (640, 425))
        self.assertEqual((pf.align(427, 32), pf.align(450, 64)), (448, 512))
        with self.assertRaises(ValueError):
            pf.align(427, 16)

    def test_patch_classes_and_taps_equal_two_dimensional_enumeration(self):
        n = 16
        for right in (True, False):
            for length in (1, 5, 9, 15, 16):
                short = length * pf.SIDE // n
                frame = pf.Map((1,) * n)
                live = [[(x if right else y) < length for x in range(n)] for y in range(n)]
                grid = [[2 + y*n + x if live[y][x] else 1 for x in range(n)] for y in range(n)]
                for pad, stride in ((1, 1), (1, 2), (0, 1), (2, 1)):
                    grid, live, (copies, valid, taps) = symbolic_step(grid, live, pad, stride)
                    nxt = frame.window(pad, stride)
                    costs = pf.convolution(frame, nxt, pad, stride, 1, 1, 1, {short: 1})["mean_saved"]
                    self.assertEqual(costs["independent_saved"], 2 * copies * (2 * pad + 1) ** 2)
                    self.assertEqual(costs["independent_saved_valid"], 2 * valid)
                    self.assertEqual(costs["within_valid_upper"], 2 * taps)
                    self.assertEqual(nxt.live(short) * nxt.size, sum(sum(line) for line in live))
                    frame = nxt

    def test_shared_global_gate_preserves_within_request_equality_only(self):
        src = pf.Map((1,) * 8)
        shared = pf.merge([(3, src), (3, pf.Map((1,), None, True))], False)
        self.assertTrue(shared.global_gate)
        self.assertEqual(shared.live(240), 3)
        row = pf.convolution(shared, shared.window(0, 1), 0, 1, 3, 5, 1, {240: 1})["mean_saved"]
        self.assertNotIn("independent_saved", row)
        self.assertEqual(row["within_saved"], (5 * 8 - 1) * 2 * 3 * 5)

    def test_partial_taps_in_shorter_concat_branch(self):
        source = pf.Map((1,) * 8)
        full = pf.Map((1,) * 8, None, True)
        joined = pf.merge([(1, source), (2, full)], True)
        costs = pf.convolution(joined, joined.window(0, 1), 0, 1, 3, 2, 1, {240: 1})["mean_saved"]
        self.assertEqual(costs["within_saved"], 0)
        self.assertEqual(costs["within_valid_upper"], 39 * 2 * 2)

    def test_exact_first_pool_prefix_requires_receptive_field_on_both_sides(self):
        gate = pf.Map((1,) * 160, 55)
        for step in (32, 64):
            for short in range(1, 641):
                end, _, _ = pf.restore(short, step, gate, [])
                self.assertGreaterEqual(pf.stable(gate, end), gate.live(short))
                self.assertEqual(end % step, 0)
                if end > step:
                    self.assertLess(pf.stable(gate, end - step), gate.live(short))


@unittest.skipUnless(find_spec("onnx") and find_spec("PIL")
                     and all((pf.cf.MODEL_DIR / f"{name}.onnx").is_file() for name in ("det", "pose"))
                     and (pf.ROOT / "data/coco_practice_v1/images").is_dir(), "연습 JPEG 및 ONNX 환경이 필요합니다.")
class StoredMetadataTests(unittest.TestCase):
    def test_actual_headers_and_compact_graph(self):
        report = pf.report()
        images = report["images"]
        self.assertEqual((images["images"], images["original_shapes"], images["original_640"]), (1000, 263, 860))
        self.assertEqual(images["padding_axis"], {"bottom": 387, "right": 579, "square": 34})
        self.assertEqual(report["detector_ops"], 282_379_520_000)
        self.assertEqual(report["detector_valid_ops"], 276_026_409_200)
        self.assertEqual(report["first_gate_radius"], 55)
        metrics = report["metrics"]
        self.assertAlmostEqual(metrics["independent_free"]["mean_saved_ops"], 7_251_826_969.6, places=2)
        self.assertAlmostEqual(metrics["within_free"]["mean_saved_ops"], 10_482_565_913.6, places=2)
        self.assertLess(metrics["within_valid_upper"]["model_pct"], 3)
        peak = report["arithmetic"]
        self.assertAlmostEqual(peak["within_saved"]["int8_peak_fps"], 732.27086, places=4)
        self.assertAlmostEqual(peak["within_valid_upper"]["int8_peak_required_pct"], 99.106666, places=4)
        self.assertEqual(peak["within_valid_upper"]["ops_per_image"], 320_444_886_030)
        for result in report["restore_before_first_pool"]:
            self.assertGreater(result["mean_reconstruction_ops"], 0)
            self.assertLess(result["detector_cut_pct"], 1)
        rows = {(r["stride"], r["margin"]): r for r in report["crop_all_layers"]}
        for step, count in ((32, 945), (64, 929)):
            self.assertEqual(rows[step, 0]["live_receptive_field_at_risk"], count)
            self.assertEqual(rows[step, 128]["live_receptive_field_at_risk"], 0)
            self.assertGreater(rows[step, 128]["first_pool_divisor_changed"], 0)


if __name__ == "__main__":
    unittest.main()
