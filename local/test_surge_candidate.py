"""실제 추론 없이 평시·혼잡 시의 접수 정책과 두 엔진의 집계 기록을 대조한다."""
from copy import deepcopy
import unittest
from unittest.mock import Mock, patch

import dual_candidate as check
import l4_surge as surge
from test_dual_candidate import _finish, _replace, fixture as dual_fixture
import trt_branches


def fixture(only=None, *, rejected=None):
    report = dual_fixture(only, rejected=rejected, experiment=surge)
    placements = {}
    for old, placement in report["placements"].items():
        selection = placement["busy"]["fast"]["det"]["selective"]
        if selection["receipt"]["scope"] == "reghead":
            # 기존 모의 자료의 연산 한 개를 실제 회귀 경로의 태그 30개로 교체한다.
            targets = [list(row) for row in trt_branches.expected_targets("reghead")]
            selection["receipt"].update(targets=targets, fp32_targets=len(targets))
            selection["inspection"].update(confirmed_fp32_io=[v[2] for v in targets], fp32_targets=len(targets))
            selection["policy_sha256"] = trt_branches.policy_sha256("reghead")
        placements[old] = check.fingerprint(placement)
    report["placements"] = {placements[k]: v for k, v in report["placements"].items()}
    for row in report["scores"].values():
        row["placement_id"] = placements[row["placement_id"]]
        if "busy_wait_ms" not in row.get("policy", {}):
            continue
        execution = row["observed"]["execution"]
        routes = execution["routes"]
        # 요청 시점의 상태와 배치 실행 시점의 상태는 다르다. 거절도 도착으로 센다.
        normal = check.request_rate.ENTER_COUNT - 1 if routes["entered"] else routes["arrivals"]
        execution["admission"] = dict(normal=normal, busy=routes["arrivals"] - normal, normal_queue=2,
                                      busy_queue=1, busy_wait_ms=row["policy"]["busy_wait_ms"])
    return report


class SurgeCandidateTests(unittest.TestCase):
    def test_all_nine_policies_and_both_direct_paths(self):
        report = fixture()
        original = deepcopy(report)
        result = check.review(report)
        self.assertEqual(report, original)
        self.assertEqual((result["suite"], result["status"]), ("surge", "matched"))
        self.assertEqual((result["planned"], result["checked"], len(result["candidates"])), (69, 69, 9))
        self.assertFalse(result["raw_verified"] or result["image_verified"] or result["startup_verified"])
        for row in result["candidates"]:
            with self.subTest(profile=row["profile"], policy=row["policy"]):
                self.assertEqual((row["matched"], row["invalid"]), (9, []))
                self.assertEqual(row["template"], dict(group="trt-dual", security=10, operations=5, gpu_max=8))
                self.assertEqual(row["engine_build_status"], "fresh")
                self.assertEqual(row["max_fresh_model_and_worker_s"], 201.5)
                for kind, mode in (("validation", "normal"), ("screen", "busy")):
                    self.assertEqual((row[kind]["route"], row[kind]["n"]), (mode, 1000))
                for role, record in row["http"].items():
                    if row["policy"] == "split":
                        self.assertNotIn("admission", record)
                        continue
                    actual = record["admission"]
                    self.assertEqual(actual["busy_wait_ms"], 8 if row["policy"] == "fill" else 0)
                    self.assertEqual(actual["normal"] + actual["busy"], record["sent"])
                    self.assertEqual(actual["busy"] > 0, role in ("high", "peak"))

    def test_deployment_modules_and_actual_service_policy(self):
        for name in ("surge-fast", "surge-head", "surge-reg"):
            for suffix in ("split", "trim", "fill"):
                self.assertEqual(check.environment(name, suffix), dict(DUAL_PROFILE=name, DUAL_POLICY=suffix))
        for name, suffix in (("surge-head", "buffer"), ("surge-fast", "main"), ("dual-head", "trim")):
            with self.assertRaises(ValueError):
                check.environment(name, suffix)
        source = check.DOCKERFILE.read_text()
        with patch.object(check, "DOCKERFILE") as path:
            for module in ("surge_runtime", "branch_runtime", "tensor_runtime", "trt_branches"):
                path.read_text.return_value = source.replace(f"local/{module}.py", "wrong.py")
                with self.subTest(module=module), self.assertRaises(ValueError):
                    check.image()
        config = surge.configurations()["surge-fast"]
        option = dict(surge.runtime.policies("surge-fast"))["trim"]
        for invalid in (dict(option, busy_wait_ms=False), dict(option, busy_wait_ms=8), dict(option, queue=1)):
            with patch.object(check.service, "configure", return_value=("surge-fast", config, invalid)):
                with self.assertRaises(ValueError):
                    check.environment("surge-fast", "trim")
        with patch.object(check.common.server.PendingAdmission, "adjust", None):
            with self.assertRaises(ValueError):
                check.environment("surge-fast", "trim")
            check.environment("surge-fast", "split")

    def test_template_policy_reaches_service_before_inference(self):
        for suffix, wait in (("split", None), ("trim", 0), ("fill", 8)):
            env = {**check.image(), **check.environment("surge-reg", suffix)}
            model = Mock()
            with patch.object(check.service, "load", return_value=(model, object(), object(), {})), \
                    patch.object(check.service, "create_app") as app:
                check.service.build_app(env)
            settings = app.call_args.kwargs
            self.assertIs(settings["on_arrival"], model.on_arrival)
            self.assertEqual(settings["pending_batches"], 1 if wait is None else 2)
            self.assertEqual(settings["overload_wait_ms"], 0)
            if wait is None:
                model.set_admission.assert_not_called()
            else:
                model.set_admission.assert_called_once_with(wait)

    def test_admission_includes_rejections_separately_from_batch_routing(self):
        key = "http-surge-fast-fill-peak"
        report = fixture("surge-fast", rejected=key)
        with patch.object(check.evidence, "check_admission", wraps=check.evidence.check_admission) as verify:
            result = check.assess(report, "surge-fast", "fill")
        self.assertEqual(verify.call_count, 9)
        self.assertEqual([c.args[1] for c in verify.call_args_list[:2]], [{}, {}])
        self.assertEqual([c.args[2] for c in verify.call_args_list[:2]], [0, check.request_rate.ENTER_COUNT])
        self.assertEqual(result["status"], "failures")
        row = result["http"]["peak"]
        self.assertEqual((row["sent"], row["http_503"], row["correct"]), (7500, 1, 7499))
        self.assertEqual(row["admission"]["busy"], 7491)
        self.assertEqual(row["routes"]["modes"]["busy"]["images"], 7495)
        report["scores"][key]["observed"]["execution"]["admission"]["busy"] -= 1
        self.assertIn(key, check.assess(report, "surge-fast", "fill")["invalid"])

    def test_missing_extra_inconsistent_and_crossed_admission_records(self):
        report = fixture("surge-head")
        tasks, groups = check._plan(report)
        config = surge.configurations()["surge-head"]
        _, validation, (screen,) = groups["surge-head-split"]
        peak = "http-surge-head-fill-peak"
        normal = "http-surge-head-trim-normal"
        original = report["scores"]
        changes = [
            (validation, lambda e: e.update(admission={})),
            (screen, lambda e: e.update(admission={})),
            ("http-surge-head-split-peak", lambda e: e.update(admission={})),
            ("transition-surge-head-fill", lambda e: e.pop("admission")),
            (peak, lambda e: e["admission"].update(normal_queue=1)),
            (peak, lambda e: e["admission"].update(busy_queue=2)),
            (peak, lambda e: e["admission"].update(busy_wait_ms=0)),
            (peak, lambda e: e["admission"].update(normal=7500, busy=0)),
            (peak, lambda e: e["admission"].update(normal=8, busy=7492)),
            (normal, lambda e: e["admission"].update(busy_wait_ms=False)),
            (normal, lambda e: e["admission"].update(normal=e["routes"]["arrivals"] - 1, busy=1)),
        ]
        for key, change in changes:
            row = deepcopy(original[key])
            change(row["observed"]["execution"])
            with self.subTest(key=key), self.assertRaises(ValueError):
                check._measurement(dict(report, scores={**original, key: row}), key, tasks[key],
                                   config, (validation, screen))

    def test_regression_branch_receipt_warmup_and_independent_engines(self):
        def wrong_tag(placement):
            receipt = placement["busy"]["fast"]["det"]["selective"]["receipt"]
            receipt["targets"][12][0] = "bad"

        source = fixture("surge-reg")
        for change in (wrong_tag,
                       lambda p: p["busy"]["fast"]["det"]["selective"].update(policy_sha256="0" * 64),
                       lambda p: p["normal"]["fast"]["pose"].pop("warmup"),
                       lambda p: p["busy"]["fast"]["pose"]["warmup"].update(graph_replays={}),
                       lambda p: p["busy"]["fast"]["det"].update(engine_sha256="a" * 64)):
            report = deepcopy(source)
            _replace(report, change)
            result = check.assess(report, "surge-reg", "trim")
            self.assertEqual((result["status"], result["matched"]), ("invalid", 0))
        report = deepcopy(source)
        _replace(report, lambda p: p["busy"]["fast"]["det"].update(cache_hit=True),
                 only="http-surge-reg-fill-high")
        self.assertEqual(check.assess(report, "surge-reg", "fill")["status"], "mixed")

    def test_missing_row_wrong_experiment_and_false_busy_wait_are_distinct(self):
        report = fixture("surge-head")
        key = "http-surge-head-trim-return"
        del report["scores"][key]
        del report["estimates"]["surge-head-trim"]
        _finish(report, surge)
        partial = check.assess(report, "surge-head", "trim")
        self.assertEqual((partial["status"], partial["missing"]), ("incomplete", [key]))
        self.assertEqual(check.assess(report, "surge-head", "fill")["status"], "matched")
        transition = "transition-surge-head-fill"
        report["scores"][transition]["stages"][0]["policy"]["busy_wait_ms"] = 0
        self.assertIn(transition, check.assess(report, "surge-head", "fill")["invalid"])
        report["state"]["suite"] = "dual"
        self.assertEqual(check.review(report)["invalid"], ["report"])

    def test_raw_evidence_must_cover_exactly_one_group_per_policy(self):
        report = fixture("surge-reg")
        groups = check.fleet_trials.groups(surge.tasks())
        with patch.object(check.fleet_trials, "inputs", return_value=(report["estimates"], groups, report["checked"])):
            self.assertEqual(check.review(report, raw="raw", bundle="bundle")["invalid"], ["raw"])
        with patch.object(check.fleet_trials, "inputs", side_effect=ValueError("다른 묶음")):
            self.assertEqual(check.review(report, raw="raw", bundle="bundle")["invalid"], ["raw"])


if __name__ == "__main__":
    unittest.main()
