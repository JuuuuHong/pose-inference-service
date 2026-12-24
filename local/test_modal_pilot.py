"""실제 Modal 호출 없이 첫 L4 측정의 입력, 시간 제한, 로컬 채점을 검증한다."""
import tempfile
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import l4_worker as worker
import l4_report
import modal_pilot as pilot
import gcp_measure
import gcp_pilot


class PilotTests(unittest.TestCase):
    def test_peak_capacity_counts_wrong_answers_only_in_optimistic_limit(self):
        peak = l4_report.peak_capacity([dict(rate=30, correct_rate=30), dict(rate=36, correct_rate=29)])
        self.assertEqual((peak["sent"], peak["target"]), (1_800_000, 750))
        self.assertEqual(peak["required_factor"], 25)
        self.assertEqual(peak["completion_limit"], 36 * 8 * 310)
        self.assertEqual(peak["shortfall"], 1_800_000 - 36 * 8 * 310)
        fast = l4_report.peak_capacity([dict(rate=800, correct_rate=0)])
        self.assertEqual(fast["shortfall"], 0)
        self.assertIsNone(fast["required_factor"])

    def test_gcp_input_contains_only_code_and_numbered_jpegs(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "pilot"
            gcp_pilot.pack(p, [b"\xff\xd8"] * worker.COUNT)
            self.assertEqual({f.name for f in p.iterdir()}, {"sample", "make_answers.py", "model.py",
                             "simcc.py", "person.py", "gcp_measure.py", "l4_worker.py", "gcp_setup.sh"})
            self.assertEqual(sorted(f.name for f in (p / "sample").iterdir()),
                             [f"{i:02d}.jpg" for i in range(64)])

    def test_gcp_partial_result_recovered_without_summary(self):
        xy, xyz = [[0, 0]] * 133, [[0, 0, 0]] * 133
        answers = [dict(k2=xy, k3=xyz)] * 64
        tolerance = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25)
        row = dict(profile="direct", precision="fp32", batch=16, folded=308, peak_allocated_mib=1100,
                   predictions=[(xy, xyz)] * 64, model_ms=[80] * 4, decode_ms=[10] * 4)
        with tempfile.TemporaryDirectory() as td, patch("builtins.print"):
            with patch.object(gcp_measure, "Path", side_effect=lambda _, name: Path(td, name)):
                gcp_measure.checkpoint({"device_name": "NVIDIA L4"}, row)
            result = gcp_pilot.collect(Path(td), answers, tolerance)
            self.assertEqual(len(result["missing"]), 34)
            self.assertEqual(result["events"], [{"stopped": "partial"}])
            self.assertEqual(result["results"][0]["accuracy"], 1)
            self.assertEqual(result["results"][0]["max_mean_px"], 0.)
            self.assertEqual(result["results"][0]["max_mean_mm"], 0.)
            self.assertEqual(result["distinct_images_over_tolerance"], 0)
            self.assertNotIn("predictions", result["results"][0])

    def test_plan_does_not_open_app_or_send_input(self):
        app, func = Mock(), Mock()
        with (patch.object(pilot, "sample", return_value=([b"jpeg"], [], {})),
              patch.object(pilot, "application", return_value=(app, func)), patch("builtins.print")):
            pilot.main([])
        app.run.assert_not_called()
        func.remote.assert_not_called()
        self.assertEqual(pilot.RESOURCES["max_containers"], 1)
        self.assertEqual(pilot.RESOURCES["retries"], 0)
        self.assertEqual(pilot.RESOURCES["timeout"], 600)
        self.assertTrue(pilot.RESOURCES["block_network"])

    def test_isolated_context(self):
        with tempfile.TemporaryDirectory() as td:
            dockerfile = pilot.prepare(Path(td))
            self.assertEqual({p.name for p in Path(td).iterdir()},
                             {"Dockerfile", "l4_worker.py", "make_answers.py", "model.py", "simcc.py"})
            self.assertNotIn("practice_answers", dockerfile.read_text())
            self.assertIn("sha256sum -c -", dockerfile.read_text())
            self.assertNotIn("server.py", dockerfile.read_text())

    def test_warmup_excluded_and_deadline_stops_model(self):
        model = Mock(side_effect=lambda images: list(images))
        sync = Mock()
        row = worker.measure(model, int, ["1", "2", "3", "4"], 2, sync, float("inf"))
        self.assertEqual(row["predictions"], [1, 2, 3, 4])
        self.assertEqual(len(row["model_ms"]), 2)
        self.assertEqual(len(row["decode_ms"]), 2)
        self.assertEqual(sync.call_count, 3)
        with self.assertRaises(TimeoutError):
            worker.measure(model, int, ["1"], 1, sync, 0)
        self.assertEqual(model.call_count, 3)

    def test_local_scoring_has_no_predictions(self):
        xy, xyz = [[0, 0]] * 133, [[0, 0, 0]] * 133
        answers = [dict(k2=xy, k3=xyz)] * 2
        tolerance = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25)
        row = dict(profile="base", precision="fp32", batch=1, folded=0, peak_allocated_mib=123,
                   predictions=[(xy, xyz), ([[4, 0]] * 133, xyz)], model_ms=[9, 11], decode_ms=[2, 3])
        raw = dict(rows=[row], events=[], runtime={}, seconds=1)
        report = pilot.report(raw, answers, tolerance)
        result, = report["results"]
        self.assertEqual(result["accuracy"], .5)
        self.assertEqual(result["full_batch_model"]["images_per_second"], 100)
        self.assertEqual(result["images_per_second"], 80)
        self.assertNotIn("predictions", result)
        self.assertEqual(len(report["missing"]), 24)
        with self.assertRaises(ValueError):
            pilot.report({**raw, "rows": [row, row]}, answers, tolerance)
        with self.assertRaises(ValueError):
            pilot.score({**row, "predictions": []}, answers, tolerance, {})

    def test_remote_rejects_extra_images_and_non_jpeg(self):
        for data in ([b"\xff\xd8"] * 65, [b"bad"] * 64):
            with self.assertRaises(ValueError):
                worker.run(data)

    def test_single_worker_runs_all_pairs_and_scores_locally(self):
        cuda = Mock()
        cuda.device_count.return_value = 1
        cuda.get_device_name.return_value = "NVIDIA L4"
        cuda.max_memory_allocated.return_value = 765 * 2**20
        torch = SimpleNamespace(cuda=cuda, set_num_threads=Mock(), __version__="test",
                                version=SimpleNamespace(cuda="test"), backends=Mock(), OutOfMemoryError=MemoryError)
        xy, xyz = [[1, 2]] * 133, [[1, 2, 3]] * 133
        sample = [b"\xff\xd8" + bytes([i]) for i in range(worker.COUNT)]
        answers = [dict(k2=xy, k3=xyz)] * worker.COUNT
        tolerance = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25)

        class FakeModel:
            folded = 0

            def warmup(self):
                pass

            def __call__(self, images, mark=None):
                if mark:
                    mark("coordinates")
                return [(xy, xyz)] * len(images)

        modules = {"torch": torch, "cv2": SimpleNamespace(__version__="test"),
                   "model": SimpleNamespace(Model=Mock(side_effect=lambda *_: FakeModel()), decode_jpeg=bytes)}
        with (patch.dict(sys.modules, modules), patch.object(worker.gc, "collect"),
              patch.object(worker.time, "perf_counter", side_effect=range(3000))):
            raw = worker.run(sample)
            cuda.get_device_name.return_value = "NVIDIA L40S"
            with self.assertRaises(RuntimeError):
                worker.run(sample)
        report = pilot.report(raw, answers, tolerance)
        self.assertEqual(report["missing"], [])
        self.assertEqual(len(report["results"]), 25)
        self.assertEqual(len(report["events"]), 5)
        self.assertTrue(all(row["accuracy"] == 1 for row in report["results"]))
        self.assertEqual(modules["model"].Model.call_count, 5)
        self.assertIn("측정 완료 25개", l4_report.render(report))
        report["results"][0]["wrong"] = 4
        report["results"][0]["accuracy"] = 60 / 64
        self.assertFalse(l4_report.compare(report)[-1]["eligible"])
        report["results"][1]["seed"] = 3
        with self.assertRaises(ValueError):
            l4_report.compare(report)
