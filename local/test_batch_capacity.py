"""추론 없이 합성한 evaluate.py 출력으로 배치 처리량 계산을 검증한다."""
import io
import json
import unittest
from unittest.mock import Mock

from batch_capacity import analyze, read_rows, stage3, summarize


def record(batch=1, n=20, wrong=0):
    return dict(device="cpu", profile="filtered", precision="fp32", native="packed", threads=8,
                seed=233, folded=308, ms_per_image={}, batch=batch, n=n, wrong=wrong,
                accuracy=1 - wrong / n, partial_images=n % batch, images_over_model_deadline=0,
                images_per_second=18, full_batch_model=dict(samples=n // batch, images_per_second=22,
                                                            p50_ms=40 * batch, p95_ms=60 * batch))


class BatchCapacityTests(unittest.TestCase):
    def test_only_measured_batches_and_model_mean_determine_capacity(self):
        result = analyze([record(4), record(1)])
        self.assertEqual([r["batch"] for r in result["batches"]], [1, 4])
        row = result["batches"][1]
        self.assertEqual(row["p50"]["rps_if_repeated"], 25)
        self.assertAlmostEqual(row["p95"]["rps_if_repeated"], 16.667)
        self.assertEqual(row["model_rps_per_worker"], 22)
        self.assertEqual(row["stage3_max_mean_batch_ms"], {"8": 192, "7": 168})
        self.assertEqual(row["stage3_capacity_met"], {"8": True, "7": False})
        self.assertEqual(stage3(24), {"8": True, "7": True})
        self.assertEqual(stage3(20), {"8": False, "7": False})

    def test_rounded_rate_can_straddle_requirement(self):
        self.assertIsNone(stage3(20.833)["8"])
        self.assertIsNone(stage3(23.810)["7"])

    def test_partial_batch_counts_for_coordinates_only_in_rate_comparison(self):
        row = summarize(record(3, wrong=1))
        self.assertEqual((row["samples"], row["partial_images"]), (6, 2))
        self.assertTrue(row["coordinate_accuracy_ge_95"])
        self.assertFalse(summarize(record(3, wrong=2))["coordinate_accuracy_ge_95"])

    def test_deadline_applies_to_whole_batch_and_old_logs_can_lack_count(self):
        row = record(2)
        row["full_batch_model"].update(p50_ms=10000, p95_ms=10500, images_per_second=.2)
        row["images_over_model_deadline"] = 2
        result = summarize(row)
        self.assertEqual(result["p50"]["deadline_margin_ms"], 0)
        self.assertEqual(result["p95"]["deadline_margin_ms"], -500)
        self.assertEqual(result["images_over_model_deadline"], 2)
        self.assertTrue(result["coordinate_accuracy_ge_95"])
        del row["images_over_model_deadline"]
        self.assertIsNone(summarize(row)["images_over_model_deadline"])

    def test_mixed_conditions_and_duplicate_batches_rejected(self):
        for key, value in dict(device="cuda:0", threads=4, seed=12, precision="fp16", native=None,
                               profile="base", folded=0, ms_per_image={"det_forward": 1}, n=40,
                               runtime={"device_name": "cpu", "architecture": "arm64"}).items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "비교 조건"):
                analyze([record(1), {**record(2), key: value}])
        with self.assertRaisesRegex(ValueError, "중복"):
            analyze([record(), record()])

    def test_validate_counts_and_latency(self):
        for update in [dict(samples=0), dict(samples=20.0), dict(p50_ms=float("nan")),
                       dict(p95_ms=30), dict(images_per_second=0), dict(p95_ms=10001)]:
            row = record()
            row["full_batch_model"].update(update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                analyze([row])
        for key, value in dict(accuracy=.7, wrong=-1, full_batch_model=None, partial_images=1,
                               threads=None, images_over_model_deadline=21).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                analyze([{**record(), key: value}])
        with self.assertRaises(ValueError):
            analyze([record(4, n=3)])

    def test_mixed_output_and_invalid_input_file(self):
        path = Mock()
        path.open.return_value = io.StringIO('준비 중\n' + json.dumps(record()) + '\n{"http_smoke": {}}\n')
        self.assertEqual(list(read_rows([path])), [record()])
        for content in ('{"batch": ', '진행 중\n', '{"http_smoke": {}}'):
            path.open.return_value = io.StringIO(content)
            with self.subTest(content=content), self.assertRaises(ValueError):
                list(read_rows([path]))


if __name__ == "__main__":
    unittest.main()
