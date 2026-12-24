"""모의 전수 검사와 HTTP 집계로 독립 엔진·기동 근거 및 변조 거부를 확인한다."""
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import dual_candidate as check
from l4_projection import normalized, sections
from test_dual_evidence import RUNTIME, _engine
from test_torch_candidate import _finish


def _observed(config, sizes, arrivals, busy):
    # 고부하에서는 첫 배치를 일반 경로에서 실행하고 혼잡 경로로 넘어간다.
    pivot = (1 if arrivals > 1000 else 0) if busy else len(sizes)
    groups = dict(normal=sizes[:pivot], busy=sizes[pivot:])
    routes = dict(arrivals=arrivals, entered=int(busy), left=0, final="busy" if busy else "normal",
                  rules=dict(normal="normal", busy="busy"), modes={})
    execution = dict(batches={}, routes=routes, engines={})
    placement = {}
    for mode, group in groups.items():
        routes["modes"][mode] = dict(batches=len(group), images=sum(group), repeated=0)
        execution["batches"][mode] = dict(Counter(group))
        placement[mode], execution["engines"][mode] = _engine(config[mode], group)
    return normalized(placement), normalized(dict(execution=execution, startup_s=200., peak_allocated_mib=2000.))


def fixture(only=None, *, rejected=None, experiment=None):
    suite = experiment or check.suite
    state = suite.identity(dict(suite=suite.SUITE, onnx=True, count=1000), False)
    report = dict(state=state, winner=None, scores={}, estimates={}, errors=dict(summary={}), placements={},
                  runtimes={suite.runtime.TRT: RUNTIME.copy()})
    base = dict(bad_format=0, timeouts=0, accuracy=1., wrong=0, p50_ms=25., p95_ms=32., p99_ms=40.)
    for name, config in suite.configurations().items():
        if only and name != only:
            continue
        for key, task in suite.tests(name):
            row = dict(task)
            busy = task["kind"] == "screen" or task.get("stage") in ("high", "peak")
            if "policy" in task:
                stages = []
                for part in sections(task):
                    n = part["seconds"] * part["rps"]
                    failures = int(key == rejected)
                    ok = n - failures
                    codes = {"200": ok}
                    if failures:
                        codes["503"] = failures
                    stages.append(dict(part, **base, sent=n, planned=n, correct=ok, judged=ok, failed=failures,
                                       status_codes=codes, http_503=failures, http_504=0, transport_errors=0,
                                       schedule_ok=True, max_send_lag_ms=1., success_rate=ok / n))
                if task["kind"] == "transition":
                    tag = key.removeprefix("transition-")
                    report["estimates"][tag] = dict(name=name, policy=task["policy"], blocked_by=[])
                    row.update(stages=stages)
                else:
                    row.update(stages[0])
                arrivals, judged = (sum(s[k] for s in stages) for k in ("sent", "judged"))
                full, rest = divmod(judged, 4)
                sizes = [4] * full + ([rest] if rest else [])
                row.update(elapsed_s=sum(s["seconds"] for s in stages) + .2, ready_s=1.5,
                           batches=dict(Counter(map(str, sizes))))
                comparison = {k: dict(both_correct=int(k) * v, both_wrong=0, recovered=0, new_wrong=0)
                              for k, v in row["batches"].items()}
                row["comparison"] = dict(judged_by_batch=comparison, failed_by_status={"503": 1} if key == rejected else {})
                row["busy_comparison"] = deepcopy(row["comparison"])
            else:
                arrivals = check.request_rate.ENTER_COUNT if busy else 0
                sizes = [4] * 250
                row.update(base, correct=1000, judged=1000, partial_images=0, seconds=20.,
                           images_per_second=50., decode_ms_per_image=3., model_ms_per_image=17.)
                report["errors"]["summary"][key] = dict(n=1000, wrong=0, xy_only=0, xyz_only=0, both=0)
            placement, row["observed"] = _observed(config, sizes, arrivals, busy)
            row["placement_id"] = check.fingerprint(placement)
            report["placements"][row["placement_id"]] = placement
            report["scores"][key] = deepcopy(row)
    if rejected:
        tag, role = rejected.removeprefix("http-").rsplit("-", 1)
        report["estimates"][tag]["blocked_by"].append(role)
    return _finish(report, suite)


def _replace(report, change, only=None):
    placement = deepcopy(next(iter(report["placements"].values())))
    change(placement)
    label = check.fingerprint(placement)
    report["placements"][label] = placement
    for key, row in report["scores"].items():
        if only is None or only == key:
            row["placement_id"] = label


class DualCandidateTests(unittest.TestCase):
    def test_full_grid_and_single_build_cost(self):
        report = fixture()
        result = check.review(report)
        self.assertEqual((report["checked"], len(result["candidates"])), (76, 10))
        self.assertFalse(result["raw_verified"] or result["image_verified"] or result["startup_verified"])
        for row in result["candidates"]:
            with self.subTest(profile=row["profile"], policy=row["policy"]):
                self.assertEqual(row["invalid"], [])
                self.assertEqual((row["status"], row["matched"]), ("matched", 9))
                self.assertEqual((row["validation"]["route"], row["screen"]["route"]), ("normal", "busy"))
                self.assertEqual(row["http"]["transition"]["sent"], 660)
                self.assertEqual(row["http"]["peak"]["routes"]["modes"]["busy"]["images"], 7496)
                self.assertEqual(row["engine_build_status"], "fresh")
                self.assertEqual(row["max_fresh_model_and_worker_s"], 201.5)
                self.assertFalse(row["fresh_setup_exceeds_limit"])
                self.assertEqual((row["template"]["security"], row["template"]["operations"]), (10, 5))
        self.assertEqual(result["status"], "matched")

    def test_image_template_and_queue(self):
        env = check.environment("dual-head", "short")
        self.assertEqual(env, dict(DUAL_PROFILE="dual-head", DUAL_POLICY="short"))
        with self.assertRaises(ValueError):
            check.environment("dual-norm", "short")
        with patch.object(check, "image", return_value=dict(check.image(), OVERLOAD_WAIT_MS="0")):
            with self.assertRaises(ValueError):
                check.environment("dual-head", "short")
        original = check.DOCKERFILE.read_text()
        with patch.object(check, "DOCKERFILE") as source:
            for field in ("DUAL_BACKEND=trt-dual", "USER 10001:10001", "local/dual_engine.py", "dual_service.py"):
                source.read_text.return_value = original.replace(field, "changed")
                with self.subTest(field=field), self.assertRaises(ValueError):
                    check.image()

    def test_partial_and_mixed(self):
        report = fixture("dual-head")
        key = "http-dual-head-short-high"
        del report["scores"][key]
        del report["estimates"]["dual-head-short"]
        _finish(report, check.suite)
        partial = check.assess(report, "dual-head", "short")
        self.assertEqual((partial["status"], partial["missing"]), ("incomplete", [key]))
        self.assertEqual(check.assess(report, "dual-head", "split")["status"], "matched")
        _replace(report, lambda p: p["normal"]["fast"]["det"].update(cache_hit=True),
                 only="http-dual-head-split-peak")
        mixed = check.assess(report, "dual-head", "split")
        self.assertEqual(mixed["status"], "mixed")
        self.assertIsNone(mixed["max_fresh_model_and_worker_s"])
        self.assertIsNone(mixed["max_model_and_worker_s"])

    def test_any_cache_and_restarted_measurement(self):
        report = fixture("dual-norm")
        for row in report["scores"].values():
            row["observed"]["startup_s"] = 920.
        self.assertTrue(check.assess(report, "dual-norm", "split")["fresh_setup_exceeds_limit"])
        _replace(report, lambda p: p["busy"]["fast"]["pose"].update(cache_hit=True))
        cached = check.assess(report, "dual-norm", "split")
        self.assertEqual(cached["cached_engines"], ["busy-pose"])
        self.assertEqual(cached["engine_build_status"], "partial_cache")
        self.assertIsNone(cached["max_fresh_model_and_worker_s"])
        self.assertIsNone(cached["fresh_setup_exceeds_limit"])
        report["scores"]["screen-dual-norm-b4"]["observed"]["startup_s"] = 7.
        self.assertEqual(check.assess(report, "dual-norm", "split")["status"], "mixed")

    def test_unsupported_engine_or_wrong_execution(self):
        source = fixture("dual-scoped")
        for change in (lambda p: p["busy"]["fast"]["pose"].pop("engine_reused"),
                       lambda p: p["normal"]["fast"]["det"].pop("warmup"),
                       lambda p: p["normal"]["fast"]["pose"].update(engine_sha256="b" * 64),
                       lambda p: p["busy"]["fast"]["det"]["options"].update(optimum=1)):
            report = deepcopy(source)
            _replace(report, change)
            result = check.assess(report, "dual-scoped", "buffer")
            self.assertEqual(result["matched"], 0)
            self.assertEqual(result["engine_build_status"], "unverified")
        key = "http-dual-scoped-buffer-peak"
        for change in (lambda e: e["routes"].update(arrivals=1),
                       lambda e: e["batches"]["busy"].update({"4": 1}),
                       lambda e: e["engines"]["normal"]["fast"]["pose"].update(read_bytes=0)):
            report = deepcopy(source)
            change(report["scores"][key]["observed"]["execution"])
            self.assertIn(key, check.assess(report, "dual-scoped", "buffer")["invalid"])
        direct = "screen-dual-scoped-b4"
        source["scores"][direct]["observed"]["execution"]["engines"]["normal"]["fast"]["det"]["images"] = 1
        self.assertIn(direct, check.assess(source, "dual-scoped", "buffer")["invalid"])

    def test_missing_screen_is_not_replaced_by_reversed_routes(self):
        report = fixture("dual-head")
        screen = "screen-dual-head-b4"
        report["scores"].pop(screen)
        report["errors"]["summary"].pop(screen)
        report["estimates"].clear()
        for row in report["scores"].values():
            row.pop("busy_comparison", None)
        _finish(report, check.suite)
        partial = check.assess(report, "dual-head", "main")
        self.assertEqual((partial["missing"], partial["status"]), ([screen], "incomplete"))
        high = report["scores"]["http-dual-head-main-high"]
        high["observed"]["execution"]["routes"].update(entered=0, final="normal")
        invalid = check.assess(report, "dual-head", "main")
        self.assertIn("http-dual-head-main-high", invalid["invalid"])
        self.assertIsNone(invalid["max_fresh_model_and_worker_s"])

    def test_actual_failures_and_wrong_answers(self):
        report = fixture("dual-head", rejected="http-dual-head-split-high")
        row = report["scores"]["transition-dual-head-split"]
        row["stages"][1].update(correct=239, wrong=1, accuracy=239 / 240, success_rate=239 / 240)
        for field in ("comparison", "busy_comparison"):
            row[field]["judged_by_batch"]["4"].update(both_correct=659, new_wrong=1)
        reasons = report["estimates"]["dual-head-split"]["blocked_by"]
        reasons.append("t-loss")
        result = check.assess(report, "dual-head", "split")
        self.assertEqual(result["status"], "failures")
        self.assertEqual(result["http"]["high"]["accuracy"], 1.)
        self.assertLess(result["http"]["high"]["success_rate"], 1.)
        self.assertEqual(result["failures"]["high"]["http_503"], 1)
        self.assertEqual(result["failures"]["t-loss"]["wrong"], 1)
        reasons.clear()
        self.assertIn("estimate", check.assess(report, "dual-head", "split")["invalid"])

    def test_raw_recheck_and_wrong_suite(self):
        report = fixture("dual-norm")
        with patch.object(check.fleet_trials, "inputs", side_effect=ValueError("원본 불일치")) as recheck:
            self.assertEqual(check.review(report, raw="raw", bundle="package")["invalid"], ["raw"])
            recheck.assert_called_once_with(report, "raw", "package", None)
        groups = check.fleet_trials.groups(check.suite.tasks())
        selected = report["estimates"]
        excluded = {key: [] for key in groups.keys() - selected.keys()}
        with patch.object(check.fleet_trials, "inputs", return_value=(selected, excluded, report["checked"])):
            result = check.review(report, raw="raw", bundle="package")
            self.assertTrue(result["raw_verified"])
            self.assertFalse(result["startup_verified"])
            self.assertEqual(result["status"], "incomplete")
        report["state"]["suite"] = "routed"
        output = StringIO()
        with patch.object(Path, "read_text", return_value=json.dumps(report)), patch.object(Path, "write_text") as write:
            with redirect_stdout(output):
                self.assertEqual(check.main(["report.json"]), 2)
            write.assert_not_called()
        self.assertEqual(json.loads(output.getvalue())["invalid"], ["report"])


if __name__ == "__main__":
    unittest.main()
