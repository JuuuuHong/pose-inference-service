"""실제 도커·모델·측정 원본 없이 후보별 로컬 확인 절차의 누락과 불일치를 검사한다."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import dual_release as gate
from test_dual_candidate import fixture as dual_fixture
from test_surge_candidate import fixture as surge_fixture


IMAGE = "sha256:" + "a" * 64


class LocalReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = gate.images.expected("trt-dual")
        cls.receipt = gate.images.dual_receipt(IMAGE, cls.data)

    def packet(self, profile="surge-fast", policy="trim", *, rejected=None):
        surge = profile.startswith("surge-")
        report = (surge_fixture if surge else dual_fixture)(rejected=rejected)
        suite = gate.dual.surge if surge else gate.dual.suite
        files = {**self.data["files"], **self.data["models"]}
        for key in ("dual_service.py", "ort_service.py"):
            del files[key]
        if not surge:
            for key in ("surge_runtime.py", "tensor_runtime.py", "branch_runtime.py", "trt_branches.py"):
                del files[key]
        manifest = dict(count=1000, suite=suite.SUITE, onnx=True, files=files)
        report["state"]["bundle"] = report["summary"]["state"]["bundle"] = gate.fingerprint(manifest)
        tag = f"{profile}-{policy}"
        trial = dict(config=suite.configurations()[profile], policy=dict(suite.runtime.policies(profile))[policy],
                     placement_id=report["scores"][f"final-{profile}-b4"]["placement_id"])
        checks = ({tag: dict(trial=trial, blocked_by=[])}, {}, report["checked"])
        return report, manifest, checks

    def run_gate(self, packet, profile="surge-fast", policy="trim", *, receipt=None, image_id=IMAGE):
        report, manifest, checks = packet
        with patch.object(gate.dual.fleet_trials, "inputs", return_value=checks), \
                patch.object(gate, "_read", return_value=manifest):
            return gate.check(report, profile, policy, raw="raw", bundle="bundle",
                              receipt=self.receipt if receipt is None else receipt, image_id=image_id)

    def test_explicit_candidates_only_and_no_deployment_output(self):
        self.assertEqual(len(self.data["cases"]), 31)
        for profile, policy in (("dual-head", "short"), ("surge-reg", "fill"), ("surge-head", "split")):
            packet = self.packet(profile, policy)
            with self.subTest(profile=profile, policy=policy):
                result = self.run_gate(packet, profile, policy)
                self.assertEqual(result["status"], "local_match")
                self.assertTrue(result["raw_verified"] and result["image_receipt_matched"])
                self.assertFalse(result["submission_authorized"] or result["startup_verified"])
                selection = result["selection"]
                self.assertEqual(selection["environment"], dict(DUAL_PROFILE=profile, DUAL_POLICY=policy))
                self.assertEqual(selection["image_id"], IMAGE)
                self.assertNotIn("registry", json.dumps(result))
                self.assertNotIn("Resources", json.dumps(result))

    def test_failure_incomplete_mixed_and_missing_fresh_start_block(self):
        issue = self.packet(rejected="http-surge-fast-trim-high")
        self.assertEqual(self.run_gate(issue)["status"], "failures")
        report, manifest, checks = self.packet()
        row = report["scores"]["http-surge-fast-trim-low"]
        row["observed"]["startup_s"] += 1
        self.assertEqual(self.run_gate((report, manifest, checks))["status"], "mixed")
        for item in report["scores"].values():
            item["observed"]["startup_s"] = 1000
        self.assertEqual(self.run_gate((report, manifest, checks))["status"], "fresh_setup_unconfirmed")
        report["summary"] = None
        report["complete"] = False
        self.assertEqual(self.run_gate((report, manifest, checks))["status"], "incomplete")

    def test_different_bundle_code_or_model_and_missing_dependencies(self):
        original = self.packet()
        for key in ("server.py", "dual_runtime.py", "request_rate.py", "native_cpu.py", "batch_pixels.py",
                    "results/native-graphs/config.json", "results/onnx-compact/det.onnx"):
            report, manifest, checks = deepcopy(original)
            self.assertIn(key, manifest["files"])
            manifest["files"].pop(key)
            report["state"]["bundle"] = report["summary"]["state"]["bundle"] = gate.fingerprint(manifest)
            with self.subTest(file=key):
                result = self.run_gate((report, manifest, checks))
                self.assertEqual(result["status"], "source_mismatch")
                self.assertEqual(result["changed"], [key])
                self.assertNotIn("selection", result)
        original[1]["files"]["server.py"] = "f" * 64
        self.assertEqual(self.run_gate(original)["status"], "bundle_mismatch")

    def test_stale_or_incomplete_receipt_and_other_policy(self):
        packet = self.packet()
        for receipt in (dict(self.receipt, checked_sha256="0" * 64), dict(self.receipt, cases=18),
                        dict(group="trt-dual", files=32, cases=19)):
            self.assertEqual(self.run_gate(packet, receipt=receipt)["status"], "image_mismatch")
        self.assertEqual(self.run_gate(packet, image_id="sha256:" + "b" * 64)["status"], "image_mismatch")
        self.assertEqual(self.run_gate(packet, image_id="mutable:local")["invalid"], ["image"])
        packet[2][0]["surge-fast-trim"]["trial"]["policy"]["busy_wait_ms"] = False
        self.assertEqual(self.run_gate(packet)["status"], "policy_mismatch")

    def test_no_raw_recheck_no_selection(self):
        report, manifest, checks = self.packet()
        for bad in (({}, {}, checks[2]), ({}, {"surge-fast-trim": []}, checks[2]), (*checks[:2], 1)):
            result = self.run_gate((report, manifest, bad))
            self.assertEqual(result["status"], "raw_mismatch")
            self.assertFalse(result["raw_verified"])
        with patch.object(gate.dual.fleet_trials, "inputs", side_effect=ValueError("다른 실험")):
            result = gate.check(report, "surge-fast", "trim", raw=None, bundle=None,
                                receipt=self.receipt, image_id=IMAGE)
            self.assertEqual(result["invalid"], ["raw"])

    def test_cli_recheck_uses_strict_exit_status_and_never_writes(self):
        report, manifest, checks = self.packet()
        inputs = {"local": report, "proof": self.receipt, "bundle/manifest.json": manifest}
        args = ["local", "--profile", "surge-fast", "--policy", "trim", "--raw", "raw", "--bundle", "bundle",
                "--receipt", "proof", "--image-id", IMAGE]

        def run(expected):
            stream = StringIO()
            with patch.object(gate, "_read", side_effect=lambda path: inputs[str(path)]), \
                    patch.object(gate.dual.fleet_trials, "inputs", return_value=checks), \
                    patch.object(Path, "write_text") as write, redirect_stdout(stream):
                self.assertEqual(gate.main(args), expected)
                write.assert_not_called()
            return json.loads(stream.getvalue())

        inputs["saved"] = run(0)
        args.extend(["--match", "saved"])
        self.assertEqual(run(0), inputs["saved"])
        inputs["saved"]["selection"]["policy"] = "fill"
        changed = run(2)
        self.assertEqual(changed["status"], "selection_changed")
        self.assertNotIn("selection", changed)

    def test_no_command_override_or_mutable_image_tag_in_receipt(self):
        meta = [IMAGE, "linux", "amd64", "10001:10001", "/app", None, ["python", "-B", "dual_service.py"]]
        proof = {k: v for k, v in self.receipt.items() if k != "image_id"}
        responses = [SimpleNamespace(stdout=json.dumps(x)) for x in (meta, proof)]
        stream = StringIO()
        # 모든 하위 프로세스를 대체한다. 이미지 조회와 실행은 일어나지 않는다.
        with patch.object(gate.images.subprocess, "run", side_effect=responses) as run, redirect_stdout(stream):
            gate.images.main(["--dual-receipt"])
        self.assertEqual(json.loads(stream.getvalue()), self.receipt)
        inspect = run.call_args_list[0].args[0]
        self.assertIn('(index .Config "Entrypoint")', inspect[inspect.index("--format") + 1])
        command = run.call_args_list[1].args[0]
        self.assertIn(IMAGE, command)
        self.assertNotIn("motiphysio-trt-dual:local", command)
        self.assertEqual(command[command.index("--network") + 1], "none")
        self.assertIn("--pull", command)
        compile(gate.images.COMMAND, "검사기", "exec")
        for index, value in ((2, "arm64"), (3, "0:0"), (4, "/"), (5, ["wrapper"]), (6, ["bad"])):
            wrong = meta.copy()
            wrong[index] = value
            with patch.object(gate.images.subprocess, "run", return_value=SimpleNamespace(stdout=json.dumps(wrong))):
                with self.subTest(index=index), self.assertRaises(ValueError):
                    gate.images.main(["--dual-receipt"])


if __name__ == "__main__":
    unittest.main()
