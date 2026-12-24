"""장치 측 관절 보간의 입력 경계와 동일 엔진 대조 검사를 GPU 없이 확인한다."""
import json
import unittest

import fleet_trials
import gpu_pose_evidence as evidence
import l4_warp as experiment
import l4_warp_report as report
import warp_runtime as runtime


def sample(mode="triton"):
    feed = {"maximum": 4}
    det = dict(images=4, batches={"4": 1}, input_bytes=evidence.DETECTOR * 4)
    pose = dict(det, input_bytes=evidence.POSE * 4)
    if mode != "opencv":
        feed["warp"] = dict(backend=mode, version="3.1.0" if mode == "triton" else "2.5.1+cu124",
                            opencv="4.10.0", fused_translation=True, fused_row=True)
        pose["warp"] = dict(batches=1, images=4, gpu=3, cpu=1, gpu_batches=1, mixed_batches=1,
                            general_images=0, snapshot_batches=1, snapshot_d2d_bytes=4 * evidence.DETECTOR,
                            table_h2d_bytes=3 * evidence.COMPACT, crop_h2d_bytes=evidence.POSE,
                            logical_pose_bytes=4 * evidence.POSE)
    return dict(placement=dict(input=feed), execution=dict(fast=dict(det=det, pose=pose)))


class WarpTests(unittest.TestCase):
    versions = dict(opencv="4.10.0", triton="3.1.0", torch="2.5.1+cu124")

    def test_protocol(self):
        self.assertEqual(fleet_trials.protocol("warp"), (experiment, report.check_evidence))
        self.assertEqual(len(experiment.tasks()), 6 * 15)
        self.assertEqual(len(experiment.LIMITS), 6)
        self.assertEqual(json.loads(json.dumps(experiment.tasks())), experiment.tasks())
        for name, c in experiment.configurations().items():
            models, _ = experiment.model_setup(c["group"], [], True, {})
            self.assertEqual(set(models), {name})
            self.assertNotIn("backend", c)
            self.assertEqual(c["maximum"], 4)
            self.assertEqual(c["rule"], "off")
            self.assertEqual({k for k, _ in runtime.policies(name)}, {"wait", "split"})
            for k, row in experiment.tests(name):
                self.assertIn(name, k)
                self.assertEqual(row["name"], name)
                if "policy" in row:
                    self.assertTrue(row["policy"]["two_stage"])
                    self.assertIn(row["policy"]["overload_wait_ms"], (8, 0))

    def test_identity(self):
        source = dict(suite="warp", onnx=True, count=1000, files={})
        a, b = (experiment.identity(source, flag) for flag in (True, False))
        self.assertEqual(a["plan"], b["plan"])
        self.assertNotEqual(a["mode"], b["mode"])
        for k, v in (("suite", "flow"), ("onnx", False), ("count", 1000.0)):
            with self.assertRaises(ValueError):
                experiment.identity(dict(source, **{k: v}), True)
        with self.assertRaises(ValueError):
            experiment.model_setup("trt-invalid", [], True, {})

    def test_measurement(self):
        for mode in runtime.MODES:
            report.check_warp(mode, sample(mode), self.versions)
            with self.assertRaises(ValueError):
                report.check_warp(mode, sample(mode), dict(self.versions, triton="3.2.0"))
        with self.assertRaises(ValueError):
            report.check_warp("opencv", sample(), self.versions)
        with self.assertRaises(ValueError):
            report.check_warp("triton", sample("torch"), self.versions)
        for field in evidence.FIELDS:
            bad = sample()
            bad["execution"]["fast"]["pose"]["warp"][field] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                report.check_warp("triton", bad, self.versions)

    def test_engine_coordinates_and_transfers(self):
        scores, placements = {}, {}
        for mode in runtime.MODES:
            engine = {k: dict(engine_sha256="e" * 64) for k in ("det", "pose")}
            placements[mode] = dict(fast=engine)
            scores[f"final-warp-fast-{mode}-b4"] = dict(observed=sample(mode), placement_id=mode,
                                                        coordinates_sha256="f" * 64)
        rows = report.compare(scores, placements)
        gpu = rows["warp-fast-triton"]
        self.assertTrue(gpu["same_coordinates"])
        self.assertEqual(gpu["pose_h2d"], evidence.POSE + 3 * evidence.COMPACT)
        self.assertEqual(gpu["additional_d2d"], evidence.DETECTOR * 4)
        self.assertEqual(rows["warp-fast-opencv"]["pose_h2d"], evidence.POSE * 4)
        scores["final-warp-fast-triton-b4"]["coordinates_sha256"] = "b" * 64
        self.assertIs(report.compare(scores, placements)["warp-fast-triton"]["same_coordinates"], False)
        placements["triton"]["fast"]["pose"]["engine_sha256"] = "d" * 64
        row = report.compare(scores, placements)["warp-fast-triton"]
        self.assertFalse(row["same_engine"])
        self.assertIsNone(row["same_coordinates"])
        scores["http-warp-fast-torch-split-low"] = dict(placement_id="opencv")
        with self.assertRaises(ValueError):
            report.compare(scores, placements)

    def test_no_engine_baseline(self):
        scores = {"final-warp-fast-triton-b4": dict(observed=sample(), placement_id="gpu",
                                                    coordinates_sha256="0" * 64)}
        stages = {k: dict(engine_sha256="a" * 64) for k in ("det", "pose")}
        comparison = report.compare(scores, {"gpu": dict(fast=stages)})["warp-fast-triton"]
        self.assertIsNone(comparison["same_engine"])
        self.assertIsNone(comparison["same_coordinates"])


if __name__ == "__main__":
    unittest.main()
