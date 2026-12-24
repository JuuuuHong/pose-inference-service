"""검출 분기와 관절 정밀도 설정이 실제 측정 계획 및 서비스에 일치하는지 검사한다."""
from copy import deepcopy
from pathlib import Path
from unittest import TestCase, main

import fleet_trials
import l4_branches as study
import l4_branches_report as judge
import l4_focus_report as collect
import l4_tensor
import tensor_candidate as candidate
import tensor_service as service
import trt_branches as paths
from test_l4_tensor_report import fixture
from test_tensor_candidate import _source


class BranchExperiments(TestCase):
    def test_profiles(self):
        self.assertEqual(len(study.tasks()), 84)
        self.assertEqual(len(study.configurations()), 7)
        self.assertEqual(study.TF32_GROUPS, ("trt-branch-pose",))
        self.assertEqual(fleet_trials.protocol(study.SUITE), (study, judge.check_evidence))
        with self.assertRaises(ValueError):
            study.identity(dict(suite="tensor", count=1000, onnx=True), False)
        for name, cfg in study.configurations().items():
            with self.subTest(name=name):
                self.assertEqual(study.model_setup(cfg["group"], [], True, {})[0].keys(), {name})
                self.assertIs(service.experiment(name), study.runtime)
                self.assertNotIn(name, l4_tensor.configurations())
                for suffix, option in study.runtime.policies(name):
                    env = dict(TENSOR_PROFILE=name, TENSOR_POLICY=suffix)
                    self.assertEqual(service.configure(env), (name, cfg, option))
                    self.assertEqual(env.get("NVIDIA_TF32_OVERRIDE"), None if name == "branch-pose" else "0")

    def test_complete_evidence_and_partial_comparison(self):
        with _source(experiment=study) as root:
            report = collect.collect(Path("mock-package"), root, suite=study, validator=judge.check_evidence)
            result = candidate.review(report, raw=root, bundle=Path("mock-package"))
        self.assertEqual((result["suite"], result["status"], result["planned"]), ("branches", "matched", 84))
        self.assertTrue(result["raw_verified"])
        self.assertEqual(len(result["candidates"]), 11)
        for row in result["candidates"]:
            self.assertEqual(row["matched"], 8)
            self.assertEqual(row["template"]["security_passed"], 15)
            self.assertEqual(row["template"]["operations_passed"], 5)
        with _source("branch-reg", rejected="http-branch-reg-split-peak", experiment=study) as root:
            report = collect.collect(Path("mock-package"), root, partial=True, suite=study,
                                     validator=judge.check_evidence)
        self.assertEqual(candidate.assess(report, "branch-reg", "split")["status"], "failures")
        self.assertEqual(candidate.assess(report, "branch-cls", "split")["status"], "incomplete")

    def test_changed_targets_and_receipt(self):
        for name in ("branch-reg", "branch-cls", "branch-reg-opt", "branch-cls-opt"):
            item = fixture(name, experiment=study)
            judge.check_evidence(item)
            for key in ("policy_sha256", "tag", "kind", "output"):
                with self.subTest(name=name, key=key), self.assertRaises(ValueError):
                    modified = deepcopy(item)
                    value = modified["observed"]["placement"]["fast"]["det"]["selective"]
                    if key == "policy_sha256":
                        value[key] = paths.policy_sha256("clshead" if name.startswith("branch-reg") else "reghead")
                    else:
                        value["receipt"]["targets"][12][("tag", "kind", "output").index(key)] = "changed"
                    judge.check_evidence(modified)
        with self.assertRaises(ValueError):
            judge.check_evidence(fixture("tensor-float"))


if __name__ == "__main__":
    main()
