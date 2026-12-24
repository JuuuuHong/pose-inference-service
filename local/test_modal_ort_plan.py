"""실제 SDK나 GPU를 호출하지 않고 실행 계획, 격리, 중단 복구 및 판정만 검사한다."""
import ast
import hashlib
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import l4_bundle
import l4_plan as plan
import l4_sweep as sweep
import modal_ort_plan as pilot
import ort_context


PHOTOS = [b"\xff\xd8" + i.to_bytes(2, "big") for i in range(1000)]


def fixture(root):
    # Python 실행 코드는 그대로 두고 수백 MB 모델과 설정만 작은 데이터로 치환한다.
    for origin, names in (
        (pilot.HERE.parent / "inference", ["Dockerfile.ort", "batch_pixels.py", "pipeline.py", "server.py"]),
        (pilot.HERE, [*ort_context.FILES, "l4_http.py", "l4_ort.py", "l4_plan.py", "l4_sweep.py"]),
    ):
        for name in names:
            dest = root / origin.name / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"mock" if name.startswith("results/") else (origin / name).read_bytes())
    mock = hashlib.sha256(b"mock").hexdigest()
    values = {k: {"sha256": mock, "source_sha256": mock} for k in ("det", "pose")}
    for folder in ("onnx-graphs", "onnx-compact"):
        (root / "local/results" / folder / "manifest.json").write_text(json.dumps(dict(values, config_sha256=mock)))
    target = root / "isolated"
    target.mkdir()
    return target


class ModalOrtTests(unittest.TestCase):
    def test_no_cloud_cli(self):
        stdout = io.StringIO()
        items = [(Mock(read_bytes=Mock(return_value=photo)), {}) for photo in PHOTOS]
        with (patch.object(pilot, "declare", side_effect=AssertionError),
              patch.object(pilot, "prepare", return_value=("offline", [])),
              patch.object(l4_bundle, "_items", return_value=(items, {})), redirect_stdout(stdout)):
            pilot.main([])
        info = json.loads(stdout.getvalue())
        self.assertFalse(info["network_call"])
        self.assertEqual(info["policies"], {name: 3 for name in plan.ORT})
        self.assertEqual(info["planned"], {name: 26 for name in plan.ORT})
        self.assertEqual(info["http_s"], 504)
        self.assertIsNone(info["winner"])

    def test_context_and_one_declaration(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            directory = fixture(root)
            with patch.object(pilot, "HERE", root / "local"):
                _, names = pilot.prepare(directory)
                self.assertNotIn("ort_service.py", names)
                docker = (directory / "Dockerfile").read_text()
                self.assertEqual(docker.count("FROM "), 1)
                self.assertIn("tensorrt-cu12==", docker)
                self.assertIn("onnxruntime-gpu==", docker)
                self.assertNotIn("ORT_RUNTIME", docker)
                self.assertNotIn("ort-cuda", docker)
                self.assertNotIn("AS ort-base", docker)
                self.assertFalse(any("answer" in n or n.endswith(".jpg") for n in names))
                worker_text = (directory / "modal_ort_plan.py").read_text()
                ast.parse(worker_text, feature_version=(3, 10))
                self.assertNotIn("l4_bundle", worker_text)
                self.assertNotIn("l4_session", worker_text)
                self.assertNotIn("practice_answers", worker_text)
                sdk = Mock()
                volume = Mock()
                app, function = pilot.declare(sdk, directory, volume)
                sdk.App.assert_called_once_with("pose-ort-diagnostics", include_source=False)
                app.function.assert_called_once()
                options = app.function.call_args.kwargs
                self.assertEqual(options["volumes"], {pilot.MOUNT: volume})
                self.assertEqual(options["max_containers"], 1)
                self.assertEqual(options["cpu"], (2.0, 2.0))
                self.assertEqual(options["gpu"], "L4")
                self.assertEqual(options["retries"], 0)
                self.assertTrue(options["block_network"] and options["single_use_containers"])
                app.run.assert_not_called()
                app.deploy.assert_not_called()
                function.remote.assert_not_called()
                (directory / "extra.json").write_text("unexpected")
                with self.assertRaises(ValueError):
                    pilot.declare(sdk, directory, volume)
                sdk.Image.from_dockerfile.assert_called_once()

    def test_invalid_graph_blocked_before_build(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            directory = fixture(root)
            (root / "local/results/onnx-compact/det.onnx").write_bytes(b"stale")
            with patch.object(pilot, "HERE", root / "local"), self.assertRaises(ValueError):
                pilot.prepare(directory)
            self.assertEqual(list(directory.iterdir()), [])

    def test_packaged_direct_rehearsal_has_no_other_tasks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            directory = fixture(root)
            with patch.object(pilot, "HERE", root / "local"):
                pilot.prepare(directory)
            (root / "sample").mkdir()
            for i, raw in enumerate(PHOTOS):
                (root / "sample" / f"{i:04d}.jpg").write_bytes(raw)
            key = "screen-trt-fp16-fixed-b4"
            call = dict(keys=[key], name="trt-fp16-fixed", inputs=str(root), folder=str(root),
                        state=dict(mode="rehearsal", onnx=True), until=time.monotonic() + 20)
            subprocess.run([sys.executable, "-B", "-c", "from modal_ort_plan import _child; _child()"],
                           cwd=directory, input=json.dumps(call).encode(), check=True, timeout=20,
                           stdout=subprocess.DEVNULL)
            self.assertEqual([p.name for p in root.glob("*.json.gz")], [key + ".json.gz"])
            self.assertEqual(sweep.read(root / (key + ".json.gz"))["data"], dict(checked=24))

    def test_resume_and_input_order(self):
        key = "transition-cuda-q1-split"
        done = sorted(pilot.tasks().keys() - {key})
        self.assertEqual(pilot.pending(done, 90), {"cuda": [key]})
        for completed, seconds in (([key, key], 60), (["bad"], 60), ([], 0), ([], 1681), ([], True)):
            with self.assertRaises(ValueError):
                pilot.pending(completed, seconds)
        for blobs in (PHOTOS[:-1], [b"x"] + PHOTOS[1:]):
            with self.assertRaises(ValueError):
                pilot.state_for("image", blobs)
        expected = pilot.state_for("image", PHOTOS)
        self.assertNotEqual(expected, pilot.state_for("image", PHOTOS[::-1]))
        self.assertNotEqual(expected, pilot.state_for("new-image", PHOTOS))

    def test_worker_timeout_advance_and_duplicate_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "build-id").write_text("image")
            state = pilot.state_for("image", PHOTOS)
            checkpoint = Mock()
            outputs = [subprocess.TimeoutExpired("fake", 5), Mock(returncode=1), Mock(returncode=0), Mock(returncode=0)]
            with (patch.object(pilot, "HERE", root), patch.object(pilot, "MOUNT", folder),
                  patch.object(subprocess, "run", side_effect=outputs) as fake):
                summary = pilot.worker(PHOTOS, state, [], 30, checkpoint)
                self.assertEqual(fake.call_count, 4)
                self.assertEqual(checkpoint.commit.call_count, 6)
                self.assertEqual(summary["written"], 0)
                self.assertEqual(summary["events"], [{"name": "cuda", "stopped": "time"},
                                                     {"name": "trt-fp16", "exit_code": 1}])
                self.assertEqual(sweep.read(root / "results/state.gz"), state)
                with self.assertRaises(FileExistsError):
                    pilot.worker(PHOTOS, state, [], 30, checkpoint)
                self.assertEqual(fake.call_count, 4)

    def test_partial_local_scoring_checks_provider_and_binding(self):
        key = "screen-cuda-b4"
        state = pilot.state_for("image", PHOTOS)
        placement = dict(convolutions={"CUDAExecutionProvider": 1}, io_binding=True, use_tf32=False,
                         warmup_batches=[1, 2, 3, 4])
        xy = [[0, 0]] * 133
        xyz = [[0, 0, 0]] * 133
        answers = [dict(k2=xy, k3=xyz)] * plan.COUNT
        tol = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25)
        item = dict(config=dict(backend="cuda"), task=pilot.tasks()[key], key=key, state=state,
                    observed=dict(placement=dict(det=placement, pose=placement)),
                    runtime=dict(device="NVIDIA L4", onnxruntime="1.20.2"),
                    data=dict(predictions=[(xy, xyz)] * 24, model_ms=[100] * 6, decode_ms=[1] * 6))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sweep.save(root / "state.gz", state)
            sweep.save(root / (key + ".json.gz"), item)
            (root / "screen-cuda-b3.json.tmp").write_bytes(b"unfinished")
            (root / "screen-cuda-b2.invalid.gz").write_bytes(b"discarded")
            (root / "screen-cuda-b1.json.gz").write_bytes(b"\x1f\x8b")
            report = pilot.collect(root, state, answers, tol)
            self.assertFalse(report["complete"])
            self.assertEqual(report["checked"], 1)
            self.assertEqual(report["invalid"], ["screen-cuda-b1", "screen-cuda-b2"])
            self.assertEqual(report["events"], [dict(incomplete_file="screen-cuda-b1.json.gz")])
            self.assertEqual(report["scores"][key]["correct"], 24)
            self.assertNotIn("predictions", json.dumps(report))
            self.assertEqual(len(report["missing"]), 103)
            self.assertIsNone(report["winner"])
            placement["io_binding"] = False
            sweep.save(root / (key + ".json.gz"), item)
            with self.assertRaises(ValueError):
                pilot.collect(root, state, answers, tol)
