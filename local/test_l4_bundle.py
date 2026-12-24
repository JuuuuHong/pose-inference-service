"""작은 가짜 입력으로 원격 패키지의 파일 경계와 독립 검증을 확인한다."""
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import l4_bundle as bundle


class L4BundleTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.src = self.root / "local"
        self.src.mkdir()
        self.folder = self.root / "pilot"
        suites = bundle.ENDURANCE + bundle.RESERVE + bundle.TACTICS + bundle.WARP
        for name in bundle.RUNNER + bundle.ONNX + tuple(dict.fromkeys(suites)):
            location = self.src / name
            location.parent.mkdir(parents=True, exist_ok=True)
            location.write_bytes(b"fixture")
        digest = hashlib.sha256(b"fixture").hexdigest()
        source = {"config_sha256": digest, "pose": {"sha256": "a"}, "det": {"sha256": "b"}}
        packed = {n: dict(source_sha256=source[n]["sha256"], sha256=digest) for n in ("det", "pose")}
        self.original = self.src / "results/onnx-graphs/manifest.json"
        self.original.write_text(json.dumps(source))
        (self.src / "results/onnx-compact/manifest.json").write_text(json.dumps(packed))
        items = []
        for i in range(1000):
            path = self.src / f"private-{i}.jpg"
            path.write_bytes(b"\xff\xd8" + i.to_bytes(2, "big"))
            items.append((path, dict(secret=i)))
        for p in (patch.object(bundle.pilot, "HERE", self.src),
                  patch.object(bundle.pilot, "verify"),
                  patch.object(bundle.pilot.loadtool, "load_answers",
                               side_effect=lambda *_: (items.copy(), {"test": 1}))):
            p.start()
            self.addCleanup(p.stop)

    def test_finish_verifier_includes_only_service_and_benchmark_files(self):
        manifest = bundle.build(self.folder, onnx=True, suite="finish")
        self.assertEqual(manifest, bundle.verify(self.folder))
        names = set(manifest["files"])
        self.assertTrue(set(bundle.FINISH) <= names)
        self.assertFalse(names & {"practice_answers_v1.jsonl", "l4_finish_report.py", "tie_bench.py"})
        (self.folder / "trt_stream.py").write_text("altered")
        with self.assertRaises(ValueError):
            bundle.verify(self.folder)

    def test_peak_bundle_without_onnx(self):
        manifest = bundle.build(self.folder, onnx=False, suite="peaks")
        self.assertEqual(manifest, bundle.verify(self.folder))
        names = set(manifest["files"])
        self.assertTrue(set(bundle.PEAKS) <= names)
        self.assertFalse(set(bundle.ONNX) & names)
        subprocess.run([sys.executable, "-B", str(self.folder / "verify_bundle.py")], check=True)
        with self.assertRaises(ValueError):
            bundle.build(self.root / "different", onnx=True, suite="peaks")
        (self.folder / "peak_policy.py").write_text("changed")
        with self.assertRaises(ValueError):
            bundle.verify(self.folder)

    def test_kernel_and_endurance_files(self):
        for suite, expected in (("kernels", bundle.KERNELS), ("flow", bundle.FLOW),
                                ("routed", bundle.ROUTED), ("dual", bundle.DUAL), ("tensor", bundle.TENSOR),
                                ("branches", bundle.BRANCHES), ("surge", bundle.SURGE),
                                ("reserve", bundle.RESERVE), ("tactics", bundle.TACTICS),
                                ("warp", bundle.WARP), ("endurance", bundle.ENDURANCE)):
            folder = self.folder / suite
            manifest = bundle.build(folder, onnx=True, suite=suite)
            self.assertEqual(manifest, bundle.verify(folder))
            included = set(manifest["files"])
            self.assertTrue(set(expected) <= included)
            self.assertFalse(any("report" in f or "private" in f for f in included))
            self.assertEqual("l4_continuous.py" in included, suite == "endurance")
            subprocess.run([sys.executable, "-B", str(folder / "verify_bundle.py")], check=True)
            (folder / "l4_kernels.py").write_text("changed")
            with self.assertRaises(ValueError):
                bundle.verify(folder)

    def test_endurance_requires_all_new_modules_unless_original_runner_matches(self):
        manifest = bundle.build(self.folder, onnx=True, suite="endurance")
        for name in set(bundle.ENDURANCE) - set(bundle.ENDURANCE_V2):
            (self.folder / name).unlink()
            del manifest["files"][name]
        (self.folder / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "파일 목록"):
            bundle.verify(self.folder)
        with patch.object(bundle, "ENDURANCE_V2_SHA", manifest["files"]["l4_endurance.py"]):
            self.assertEqual(manifest, bundle.verify(self.folder))
        for name in set(bundle.ENDURANCE_V2) - set(bundle.ENDURANCE_V1):
            (self.folder / name).unlink()
            del manifest["files"][name]
        (self.folder / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "파일 목록"):
            bundle.verify(self.folder)
        with patch.object(bundle, "ENDURANCE_V1_SHA", manifest["files"]["l4_endurance.py"]):
            self.assertEqual(manifest, bundle.verify(self.folder))

    def test_suite_must_match_onnx_and_a_known_plan(self):
        with self.assertRaises(ValueError):
            bundle.build(self.folder, suite="fixed")
        metadata = bundle.build(self.folder, onnx=True, suite="dynamic")
        self.assertEqual(bundle.verify(self.folder)["suite"], "dynamic")
        for invalid in ("full", "resume", [], None):
            (self.folder / "manifest.json").write_text(json.dumps(dict(metadata, suite=invalid)))
            with self.assertRaises(ValueError):
                bundle.verify(self.folder)

    def test_refine_isolated(self):
        manifest = bundle.build(self.folder, onnx=True, suite="refine")
        self.assertEqual(bundle.verify(self.folder), manifest)
        self.assertFalse(set(bundle.REFINE) - manifest["files"].keys())
        subprocess.run([sys.executable, "-I", "-B", "-S", str(self.folder / "verify_bundle.py")], check=True)
        (self.folder / "manifest.json").write_text(json.dumps(dict(manifest, suite="focus")))
        with self.assertRaises(ValueError):
            bundle.verify(self.folder)

    def test_focus_isolated(self):
        manifest = bundle.build(self.folder, onnx=True, suite="focus")
        self.assertEqual(bundle.verify(self.folder), manifest)
        self.assertEqual(set(bundle.FOCUS) - manifest["files"].keys(), set())
        subprocess.run([sys.executable, "-I", "-B", str(self.folder / "verify_bundle.py")], check=True)
        (self.folder / "manifest.json").write_text(json.dumps(dict(manifest, suite="ranked")))
        with self.assertRaises(ValueError):
            bundle.verify(self.folder)

    def test_build_order_and_standalone_verifier(self):
        self.folder.mkdir()
        meta = bundle.build(self.folder)
        expected, tolerance = bundle.answers()
        self.assertEqual(tolerance, {"test": 1})
        order = list(range(1000))
        random.Random(233).shuffle(order)
        self.assertEqual([a["secret"] for a in expected], order)
        self.assertEqual(len(meta["files"]), 1016)
        self.assertFalse(meta["onnx"])
        self.assertFalse((self.folder / "results").exists())
        self.assertNotIn("private-", json.dumps(meta))
        self.assertNotIn("secret", json.dumps(meta))
        for i, number in enumerate(order):
            blob = (self.folder / "sample" / f"{i:04d}.jpg").read_bytes()
            self.assertEqual(blob[:6], b"\xff\xd8\xff\xfe\x00\x12")
            self.assertEqual(blob[22:], number.to_bytes(2, "big"))
        (self.folder / "out").mkdir()
        (self.folder / "out/test").write_text("result")
        cmd = [sys.executable, "-I", "-B", "-S", str(self.folder / "verify_bundle.py")]
        subprocess.run(cmd, check=True)
        (self.folder / "sample/0031.jpg").write_bytes(b"changed")
        self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
        with self.assertRaises(ValueError):
            bundle.verify(self.folder)
        with self.assertRaises(ValueError):
            bundle.build(self.folder)

    def test_unlisted_files_and_aliases(self):
        bundle.build(self.folder)
        target = self.folder / "unexpected"
        target.write_bytes(b"unlisted")
        with self.assertRaises(ValueError):
            bundle.verify(self.folder)
        target.unlink()
        (self.folder / "out").symlink_to(self.src, target_is_directory=True)
        with self.assertRaises(ValueError):
            bundle.verify(self.folder)

    def test_onnx_config_digest_and_source_chain(self):
        manifest = bundle.build(self.folder, onnx=True)
        self.assertTrue(manifest["onnx"])
        self.assertTrue(set(bundle.ONNX).issubset(manifest["files"]))
        self.assertEqual(bundle.verify(self.folder), manifest)
        source = json.loads(self.original.read_text())
        source["pose"]["sha256"] = "changed"
        self.original.write_text(json.dumps(source))
        second = self.root / "second"
        with self.assertRaisesRegex(ValueError, "축약"):
            bundle.build(second, onnx=True)
        self.assertFalse(second.exists())

    def test_bad_reference_or_missing_inputs(self):
        with patch.object(bundle.pilot, "REFERENCE_SHA", "wrong"):
            with self.assertRaisesRegex(ValueError, "압축"):
                bundle.build(self.folder)
        with patch.object(bundle.pilot.loadtool, "load_answers", return_value=([], {})):
            with self.assertRaisesRegex(ValueError, "정답 수"):
                bundle.build(self.folder)
        self.assertFalse(self.folder.exists())


if __name__ == "__main__":
    unittest.main()
