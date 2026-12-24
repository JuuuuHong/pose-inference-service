"""직접 TensorRT 후보와 같은 패키지에서 측정한 PyTorch 서비스의 기동 근거를 분리한다."""
from copy import deepcopy
import unittest

import candidate
import l4_mixed as suite
from l4_projection import sections
from l4_sweep import fingerprint
import mixed_runtime
import startup_review as review
from test_startup_review import grouped_execution, refine_fixture, render
import trt_accuracy


IMAGE = "ghcr.io/example/pose:fixture"
RETRY = "direct-trt-stem-retry"


def fixture(backend=RETRY):
    """재현 가능한 합성 집계를 메모리에서만 만든다. 모델 실행이나 실측 파일은 필요 없다."""
    name = mixed_runtime.SERVICES[backend]
    config = suite.configurations()[name]
    state = suite.identity(dict(suite=suite.SUITE, onnx=True, count=1000), False)
    runtime = dict(device="NVIDIA L4", architecture="x86_64", torch="2.5.1+cu124", cuda="12.4",
                   onnxruntime="1.20.2", tensorrt="10.4.0", tf32_override="0")
    placement = refine_fixture(config, runtime)
    for stage, item in placement["fast"].items():
        item["runtime"] = dict(runtime, gpu=runtime["device"], onnx="1.17.0")
        item["selective"]["policy_sha256"] = trt_accuracy.policy_sha256(config[stage + "_scope"])
    tag = fingerprint(placement)
    scores = {}
    common = dict(wrong=0, timeouts=0, bad_format=0, accuracy=1.0)
    for key, task in suite.tests(name):
        row = dict(task, observed=dict(startup_s=55.), placement_id=tag)
        if "policy" not in task:
            n = task["n"]
            row.update(common, correct=n, judged=n)
        else:
            parts = []
            for part in sections(task):
                sent = part["seconds"] * part["rps"]
                parts.append(dict(part, **common, planned=sent, sent=sent, correct=sent, judged=sent, failed=0,
                                  schedule_ok=True, success_rate=1., max_send_lag_ms=4.,
                                  http_503=0, http_504=0, transport_errors=0, status_codes={"200": sent},
                                  p50_ms=65., p95_ms=87., p99_ms=110.))
            row.update(parts[0] if task["kind"] == "http" else dict(stages=parts))
            row["ready_s"] = 4. if task["policy"]["two_stage"] else 2.
            n = sum(p["sent"] for p in parts)
        grouped_execution(row, config, placement, n)
        scores[key] = deepcopy(row)
    return dict(state=state, scores=scores, runtimes={suite.TRT_GROUP: runtime},
                placements={tag: placement}, complete=True, winner=None)


def revise_placement(report, change):
    """기록 자체의 해시 검사와 실행 설정 검사를 구별하기 위해 변경 후 식별자를 갱신한다."""
    placement, = report["placements"].values()
    change(placement)
    tag = fingerprint(placement)
    report["placements"] = {tag: placement}
    for row in report["scores"].values():
        row["placement_id"] = tag


class MixedCandidateTests(unittest.TestCase):
    def test_template_uses_only_the_eight_runtime_policies(self):
        self.assertEqual(candidate.MIXED_NAMES, mixed_runtime.SERVICES)
        count = 0
        for backend, name in mixed_runtime.SERVICES.items():
            self.assertIs(candidate.experiment(backend), suite)
            expected = [dict(t["policy"], backend=backend) for _, t in suite.tests(name)
                        if t["kind"] == "transition"]
            self.assertEqual(list(candidate.ort_policies(backend)), expected)
            for p in expected:
                with self.subTest(policy=p):
                    count += 1
                    text, images, report = candidate.candidate_from_result(IMAGE, p, runtime="ort-runtime")
                    self.assertTrue(report.ok)
                    self.assertEqual((images, report.security_points, report.ops_points, report.gpu_max),
                                     ({"Pose": IMAGE}, 10, 5, 8))
                    document = candidate.kit.load_template(text)
                    result = review.assess(document, "ort-runtime", report=fixture(backend))
                    self.assertEqual((result["issues"], result["policy"]), ([], p))
                    self.assertFalse(result["startup_verified"])
                    proof = result["evidence"]
                    self.assertEqual((proof["status"], proof["matched"], proof["engine_build_status"]),
                                     ("matched", 8, "fresh"))
                    self.assertEqual(result["max_fresh_engine_and_worker_s"], 59. if p["two_stage"] else 57.)
                    self.assertEqual(result["recorded_model_build_s"], [55.])
            with self.assertRaisesRegex(ValueError, "runtime_without_tensorrt"):
                candidate.candidate_from_result(IMAGE, expected[0], runtime="ort-cuda")
        self.assertEqual(count, 8)

    def test_pytorch_and_unplanned_configurations_never_become_ort_candidates(self):
        mixed = fixture()
        for name in suite.PRIMARY:
            self.assertNotIn(name, candidate.EXPERIMENT_NAMES)
            self.assertEqual(list(candidate.ort_policies(name)), [])
            p = next(t["policy"] for _, t in suite.tests(name) if t["kind"] == "transition")
            with self.assertRaises(ValueError):
                candidate.candidate_from_result(IMAGE, dict(p, backend=name), runtime="ort-runtime")
            mixed["runtimes"][name] = {"device": "NVIDIA L4"}
            mixed["scores"][name] = dict(name=name, observed=dict(startup_s=10.))
            self.assertEqual(review.recorded_builds(mixed, name), [])
        p = next(candidate.ort_policies("direct-trt-stem-det"))
        for update in (dict(prefetch=True), dict(batch=3), dict(two_stage=True), dict(queue=True),
                       dict(admission_ms=500), dict(maximum=4), dict(tf32=False)):
            with self.subTest(update=update), self.assertRaises(ValueError):
                candidate.candidate_from_result(IMAGE, dict(p, **update))
        with self.assertRaises(ValueError):
            candidate.candidate_from_result(IMAGE, p, runtime="torch")
        document, _ = render(RETRY)
        task = document["Resources"]["Task"]["Properties"]["ContainerDefinitions"][0]
        task["Environment"].append({"Name": "MATH_PROFILE", "Value": suite.PRIMARY[0]})
        result = review.assess(document, "ort-runtime", report=mixed)
        self.assertIn("unmeasured_profile", result["issues"])
        self.assertEqual(result["recorded_model_build_s"], [])

    def test_stale_reports_and_foreign_policies_are_not_matched(self):
        policy = next(candidate.ort_policies(RETRY))
        for override in (dict(suite="finish"), dict(suite="refine"), dict(plan="a" * 64),
                         dict(mode="rehearsal"), dict(bundle=None)):
            report = fixture()
            report["state"].update(override)
            self.assertEqual(review.evidence(report, RETRY, policy)["status"], "incomplete")
            self.assertEqual(review.recorded_builds(report, RETRY), [])
        report = fixture()
        other = dict(policy, backend="direct-trt-stem-accurate")
        self.assertEqual(review.recorded_builds(report, RETRY, other), [])
        self.assertEqual(review.recorded_builds(report, "direct-trt-head"), [])
        self.assertEqual(review.recorded_builds(report, "ort-control"), [])
        self.assertEqual(review.recorded_builds(report, "cuda-ranked"), [])

    def test_corrupt_runtime_precision_or_placement_is_excluded(self):
        policy = next(candidate.ort_policies(RETRY))
        changes = [
            lambda p: p["fast"]["det"]["selective"].update(policy_sha256="a" * 64),
            lambda p: p["fast"]["pose"]["selective"]["receipt"].update(scope="dense"),
            lambda p: p["fast"]["pose"]["runtime"].update(tf32_override=None),
            lambda p: p["fast"]["det"]["options"].update(optimization_level=1),
            lambda p: p.update(reference=None),
        ]
        reports = []
        for change in changes:
            report = fixture()
            revise_placement(report, change)
            reports.append(report)
        for value in ({"tf32_override": None}, {"cuda": "12.1"}, {"torch": "2.1.2+cu121"},
                      {"architecture": "arm64"}, {"tensorrt": "10.4.1"}, {"onnxruntime": "1.20.1"}):
            report = fixture()
            report["runtimes"][suite.TRT_GROUP].update(value)
            reports.append(report)
        report = fixture()
        next(iter(report["placements"].values()))["fast"]["det"]["engine_bytes"] += 1
        reports.append(report)
        for i, bad in enumerate(reports):
            with self.subTest(case=i):
                proof = review.evidence(bad, RETRY, policy)
                self.assertEqual((proof["status"], proof["matched"], len(proof["invalid"])),
                                 ("incomplete", 0, 8))
                self.assertEqual(review.recorded_builds(bad, RETRY), [])

    def test_missing_failed_or_reused_tasks_are_reported_per_policy(self):
        main, split = candidate.ort_policies(RETRY)
        report = fixture()
        revise_placement(report, lambda p: p["fast"]["det"].update(engine_reused=True))
        report["scores"].pop("http-stem-retry-main-peak")
        report["complete"] = False
        proof = review.evidence(report, RETRY, main)
        self.assertEqual((proof["status"], proof["matched"]), ("incomplete", 7))
        proof = review.evidence(report, RETRY, split)
        self.assertEqual((proof["status"], proof["engine_build_status"]), ("matched", "reused_only"))
        self.assertEqual(proof["fresh_engine_startup_s"], [])
        row = report["scores"]["final-stem-retry-b4"]
        row.update(correct=999, wrong=1, accuracy=.999)
        proof = review.evidence(report, RETRY, split)
        self.assertEqual(proof["status"], "failures")
        self.assertEqual(proof["failures"]["final-stem-retry-b4"]["wrong"], 1)


if __name__ == "__main__":
    unittest.main()
