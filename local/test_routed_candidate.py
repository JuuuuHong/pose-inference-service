"""모의 집계와 메모리의 템플릿만으로 적응형 경로와 부하 기록의 연결을 검사한다."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import routed_candidate as check
from l4_projection import sections
from test_startup_review import grouped_execution, refine_fixture
from test_torch_candidate import _execution, _finish, peaks_placement


def _device(config):
    common = dict(device="NVIDIA L4", tf32_override="0", architecture="x86_64")
    if config["group"] == check.runtime.TORCH:
        return dict(common, cudnn=8902, torch="2.1.2+cu121", cuda="12.1"), peaks_placement()
    device = dict(common, torch="2.5.1+cu124", cuda="12.4", onnxruntime="1.20.2", tensorrt="10.4.0")
    placement = refine_fixture(config, device)
    for stage, info in placement["fast"].items():
        optimum, level = config["optimum"], config["optimization_level"]
        shape = check.kernels.trt_accuracy.base.INPUT[stage]
        info.update(inspected_batch=optimum, runtime=dict(device, gpu=device["device"], onnx="1.17.0"),
                    profile=[[n, *shape] for n in (1, optimum, config["maximum"])])
        selection = info["selective"]
        selection["policy_sha256"] = check.kernels.trt_accuracy.policy_sha256(config[stage + "_scope"])
        selection["receipt"]["optimization_level"] = level
        selection["inspection"].update(optimization_level=level, batch=optimum)
    placement["fast"]["pose"]["peak_bins"] = 6
    placement["fast"]["pose"]["summary_bytes"] += 24
    return device, placement


def _record(row, config, placement, n, arrivals, busy):
    rule = config["busy" if busy else "rule"]
    selected = int(rule != "off")
    row["observed"] = dict(startup_s=12., peak_allocated_mib=892.)
    if config["group"] == check.runtime.TORCH:
        execution = _execution(n, rule)
        execution["rule"] = config["rule"]
        row["observed"]["execution"] = execution
        counts = execution["batches"]
    else:
        grouped_execution(row, config, placement, n)
        execution = row["observed"]["execution"]
        fallback = execution["fallback"]
        counts = fallback["batches"]["det"]
        fallback["reasons"] = {rule: 1} if selected else {}
        if not selected:
            fallback["calls"].update(selected=0, repeated=0, replaced=0, retry_batches=0)
            fallback.update(selected_fraction=0., retry_fraction=0.)
            fallback["batches"]["retry"] = {}
            execution["reference"].update(images=0, batches={}, detector_bytes=0, pose_bytes=0)
    mode = "busy" if busy else "normal"
    modes = {k: dict(batches=0, images=0, repeated=0) for k in ("normal", "busy")}
    modes[mode].update(batches=sum(counts.values()), images=n, repeated=selected)
    execution["routes"] = dict(modes=modes, final=mode, arrivals=arrivals, entered=int(busy), left=0,
                               rules=dict(normal=config["rule"], busy=config["busy"]))
    if "policy" in row:
        row["batches"] = counts.copy()
        by_batch = {k: dict(both_correct=int(k) * v, both_wrong=0, recovered=0, new_wrong=0) for k, v in counts.items()}
        row["comparison"] = dict(judged_by_batch=by_batch, failed_by_status={"503": 1} if arrivals > n else {})
        row["busy_comparison"] = deepcopy(row["comparison"])


def fixture(only=None, *, reject=None):
    suite = check.suite
    state = suite.identity(dict(suite="routed", count=1000, onnx=True), False)
    result = dict(state=state, winner=None, placements={}, runtimes={}, estimates={}, scores={}, errors=dict(summary={}))
    common = dict(accuracy=1., wrong=0, bad_format=0, timeouts=0, p50_ms=20., p95_ms=25., p99_ms=35.)
    for name, config in suite.configurations().items():
        if only and only != name:
            continue
        device, placement = _device(config)
        signature = check.fingerprint(placement)
        result["placements"][signature] = placement
        result["runtimes"][config["group"]] = device
        for key, task in suite.tests(name):
            row = dict(task, placement_id=signature)
            busy = task["kind"] == "screen" or task.get("stage") in ("high", "peak")
            if "policy" not in task:
                row.update(common, correct=1000, judged=1000, partial_images=0, seconds=20., images_per_second=50.,
                           decode_ms_per_image=2., model_ms_per_image=18.)
                result["errors"]["summary"][key] = dict(n=1000, wrong=0, xy_only=0, xyz_only=0, both=0)
                arrivals, n = (check.request_rate.ENTER_COUNT if busy else 0), 1000
            else:
                parts = []
                for part in sections(task):
                    sent = part["rps"] * part["seconds"]
                    failed = int(key == reject)
                    codes = {"200": sent - failed}
                    if failed:
                        codes["503"] = failed
                    parts.append(dict(part, **common, correct=sent - failed, judged=sent - failed,
                                      failed=failed, http_503=failed, http_504=0, transport_errors=0,
                                      planned=sent, sent=sent, status_codes=codes, schedule_ok=True,
                                      max_send_lag_ms=3., success_rate=(sent - failed) / sent))
                arrivals = sum(s["sent"] for s in parts)
                n = sum(s["judged"] for s in parts)
                row.update(ready_s=.5, elapsed_s=sum(s["seconds"] for s in parts) + .05)
                if task["kind"] == "transition":
                    tag = key.removeprefix("transition-")
                    result["estimates"][tag] = dict(name=name, policy=task["policy"], blocked_by=[])
                    row.update(stages=parts)
                else:
                    row.update(parts[0])
            _record(row, config, placement, n, arrivals, busy)
            result["scores"][key] = deepcopy(row)
    if reject:
        tag, role = reject.removeprefix("http-").rsplit("-", 1)
        result["estimates"][tag]["blocked_by"].append(role)
    return _finish(result, suite)


class RoutedCandidateTests(unittest.TestCase):
    def test_all_profiles(self):
        report = fixture()
        result = check.review(report)
        self.assertFalse(result["raw_verified"] or result["image_verified"] or result["startup_verified"])
        self.assertEqual((report["checked"], len(result["candidates"])), (123, 15))
        for row in result["candidates"]:
            with self.subTest(profile=row["profile"], policy=row["policy"]):
                self.assertEqual(row["invalid"], [])
                self.assertEqual((row["status"], row["matched"]), ("matched", 9))
                self.assertEqual((row["validation"]["n"], row["screen"]["n"]), (1000, 1000))
                self.assertEqual(row["http"]["transition"]["sent"], 660)
                self.assertEqual(row["template"]["security"], 10)
                self.assertEqual(row["template"]["operations"], 5)
                self.assertEqual(row["max_model_and_worker_s"], 12.5)
        self.assertEqual(result["status"], "matched")

    def test_image_and_policy(self):
        with self.assertRaises(ValueError):
            check.render("blend-wide", "main")
        self.assertNotIn("ROUTED_BACKEND", check.environment("route-margin", "main"))
        with patch.object(check, "image", return_value=dict(ROUTED_BACKEND="trt-blend")), self.assertRaises(ValueError):
            check.environment("route-margin", "main")
        with patch.object(check, "image", return_value=dict(ROUTED_BACKEND="trt-blend", TWO_STAGE="0")):
            with self.assertRaises(ValueError):
                check.environment("blend-wide", "split")
        original = check.candidate._render

        def change(uri, minimum, reserve, env):
            return original(uri, minimum, reserve, dict(env, ROUTED_POLICY="main"))

        with patch.object(check.candidate, "_render", change), self.assertRaises(ValueError):
            check.render("blend-care", "buffer")

    def test_partial_and_invalid(self):
        report = fixture("route-margin")
        key = "http-route-margin-main-peak"
        report["scores"].pop(key)
        report["estimates"].pop("route-margin-main")
        _finish(report, check.suite)
        main = check.assess(report, "route-margin", "main")
        self.assertEqual((main["status"], main["missing"], main["matched"]), ("incomplete", [key], 8))
        self.assertEqual(check.assess(report, "route-margin", "buffer")["status"], "matched")
        for changes in (dict(mode="rehearsal"), dict(suite="peaks"), dict(plan="f" * 64)):
            bad = dict(report, state=dict(report["state"], **changes))
            self.assertEqual(check.review(bad)["status"], "invalid")

    def test_screen_and_placement_must_match(self):
        report = fixture("route-axis")
        key = "screen-route-axis-b4"
        row = report["scores"][key]
        stats = row["observed"]["execution"]["routes"]
        stats["arrivals"] = 0
        self.assertIn(key, check.assess(report, "route-axis", "buffer")["invalid"])
        stats["arrivals"] = check.request_rate.ENTER_COUNT
        changed = deepcopy(report["placements"][row["placement_id"]])
        changed["fp16"]["folded"] += 1
        row["placement_id"] = check.fingerprint(changed)
        report["placements"][row["placement_id"]] = changed
        self.assertIn("placement", check.assess(report, "route-axis", "buffer")["invalid"])

    def test_graph_retry_and_response_evidence(self):
        report = fixture("blend-strong")
        key = "http-blend-strong-split-high"
        for mutate in (lambda r: r["observed"]["execution"]["fallback"].update(reasons={"guard": 1}),
                       lambda r: r["observed"]["execution"]["fast"]["det"].update(read_bytes=0),
                       lambda r: r["observed"]["execution"]["routes"].update(arrivals=100),
                       lambda r: r["policy"].update(two_stage=1),
                       lambda r: r["comparison"].update(failed_by_status={"503": 1}),
                       lambda r: r.pop("busy_comparison")):
            bad = deepcopy(report)
            mutate(bad["scores"][key])
            self.assertIn(key, check.assess(bad, "blend-strong", "split")["invalid"])

    def test_unverified_engine_cannot_pass_with_a_new_hash(self):
        original = fixture("blend-search")
        for change in (lambda p: p.pop("engine_reused"), lambda p: p.update(peak_bins=0),
                       lambda p: p["options"].update(optimization_level=0)):
            report = deepcopy(original)
            placement, = report["placements"].values()
            change(placement["fast"]["pose"])
            new = check.fingerprint(placement)
            report["placements"] = {new: placement}
            for row in report["scores"].values():
                row["placement_id"] = new
            result = check.assess(report, "blend-search", "split")
            self.assertEqual(result["status"], "invalid")
            self.assertEqual(result["matched"], 0)

    def test_wrong_and_failed_are_measured_outcomes(self):
        report = fixture("blend-four", reject="http-blend-four-split-high")
        key = "screen-blend-four-b4"
        report["scores"][key].update(correct=999, wrong=1, accuracy=.999)
        report["errors"]["summary"][key].update(wrong=1, xy_only=1)
        for stage in ("high", "peak"):
            row = report["scores"]["http-blend-four-split-" + stage]
            seen = row["sent"] // 1000
            four = row["busy_comparison"]["judged_by_batch"]["4"]
            four.update(recovered=seen, both_correct=four["both_correct"] - seen)
        reason = report["estimates"]["blend-four-split"]["blocked_by"]
        reason.append(key)
        row = check.assess(report, "blend-four", "split")
        self.assertEqual(row["status"], "failures")
        self.assertEqual(row["failures"][key]["wrong"], 1)
        self.assertEqual(row["failures"]["high"]["http_503"], 1)
        reason.clear()
        self.assertIn("estimate", check.assess(report, "blend-four", "split")["invalid"])

    def test_raw_check_is_explicit_and_read_only(self):
        report = fixture("route-axis")
        self.assertEqual(check.review(report, raw=Path("raw"))["status"], "invalid")
        with patch.object(check.fleet_trials, "inputs", side_effect=ValueError("원본 불일치")) as verify:
            result = check.review(report, raw=Path("raw"), bundle=Path("bundle"))
            verify.assert_called_once_with(report, Path("raw"), Path("bundle"), None)
            self.assertEqual(result["status"], "invalid")
            self.assertFalse(result["raw_verified"])
        groups = check.fleet_trials.groups(check.suite.tasks())
        selected = {tag: {} for tag in report["estimates"]}
        excluded = {tag: [] for tag in groups.keys() - selected.keys()}
        with patch.object(check.fleet_trials, "inputs", return_value=(selected, excluded, report["checked"])):
            result = check.review(report, raw=Path("raw"), bundle=Path("bundle"))
            self.assertTrue(result["raw_verified"])
            self.assertEqual(result["status"], "incomplete")
        output = StringIO()
        with patch.object(Path, "read_text", return_value="{}"), patch.object(Path, "write_text") as write:
            with redirect_stdout(output):
                self.assertEqual(check.main(["report.json"]), 2)
            write.assert_not_called()
        self.assertEqual(json.loads(output.getvalue())["invalid"], ["report"])


if __name__ == "__main__":
    unittest.main()
