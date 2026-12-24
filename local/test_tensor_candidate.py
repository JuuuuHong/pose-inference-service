"""GPU·파일 생성 없이 TF32 전수 검사와 실제 수집기·후보 검사기의 연결을 확인한다."""
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import zlib

import l4_focus_report as collect
from l4_projection import normalized, sections
import tensor_candidate as check
from test_dual_evidence import _engine
from test_l4_tensor_report import fixture as record
from test_torch_candidate import _finish


@contextmanager
def _source(only=None, *, rejected=None, damage=None, experiment=None):
    """파일과 사진 판정만 모의한다. 일정, 배치 및 실제 엔진 검증과 집계는 수집기가 맡는다."""
    suite = experiment or check.suite
    manifest = dict(suite=suite.SUITE, count=1000, onnx=True)
    state = suite.identity(manifest, False)
    tasks = {k: t for k, t in suite.tasks().items() if not only or t["name"] == only}
    expected = sorted(suite.tasks().keys() - tasks.keys())
    summary = dict(state=state, missing=expected, events=[])
    raw = Path("mock-raw")

    def read(path):
        if path.name == "state.gz":
            return state
        if path.name == "summary.gz":
            return summary
        key = path.name.removesuffix(".json.gz")
        task = tasks[key]
        item = record(task["name"], scheduled=task, experiment=suite)
        item.update(key=key, state=state)
        if task["kind"] != "validation":
            config = item["config"]
            parts = list(sections(task))
            total = sum(s["seconds"] * s["rps"] for s in parts)
            failures = int(key == rejected)
            sizes = [min(task["batch"], total - failures - i) for i in range(0, total - failures, task["batch"])]
            trace = [n for n in sizes for _ in range(n)] + [0] * failures
            rows = [[(task["offset"] + i) % 1000, 200 if n else 503, 12., None, None] for i, n in enumerate(trace)]
            item["data"] = dict(planned=total, sent=total, records=rows, request_batches=trace, admission_ms=0,
                                status_codes=dict(Counter(str(row[1]) for row in rows)), ready_s=.5, expired=False,
                                elapsed_s=sum(s["seconds"] for s in parts) + .1, schedule_ok=True,
                                max_send_lag_ms=2., batches=dict(Counter(map(str, sizes))))
            item["observed"]["execution"] = normalized(_engine(config, sizes)[1])
        if key == damage:
            item["observed"]["placement"]["fast"]["pose"]["warmup"]["graph_replays"] = {}
        return item

    tolerance = dict(keypoints_2d_px=1., keypoints_3d_mm=1.)
    with (patch.object(collect.bundle, "verify", return_value=manifest),
          patch.object(collect.bundle, "answers", return_value=([None] * 1000, tolerance)),
          patch.object(collect.scorer, "_judge", lambda *args: "ok"),
          patch.object(collect.l4_errors, "distances", lambda *args: [(0., 0.)] * 1000),
          patch.object(collect.projection, "project_one", lambda *args, **kwargs: {}),
          patch.object(collect.sweep, "read", read),
          patch.object(Path, "glob", lambda p, pattern: [raw / (key + ".json.gz") for key in tasks]),
          patch.object(Path, "is_symlink", lambda p: False),
          patch.object(Path, "is_file", lambda p: True)):
        yield raw


def fixture(only=None, *, rejected=None):
    with _source(only, rejected=rejected) as raw:
        return normalized(collect.collect(Path("mock-package"), raw, partial=True, suite=check.suite,
                                          validator=check.judge.check_evidence))


def _replace(report, change, only=None):
    original, = report["placements"].values()
    placement = deepcopy(original)
    change(placement["fast"])
    label = check.fingerprint(placement)
    if only is None:
        report["placements"].clear()
    report["placements"][label] = placement
    for key, row in report["scores"].items():
        if only is None or key == only:
            row["placement_id"] = label


class TensorCandidateTests(unittest.TestCase):
    def test_complete_grid_and_template(self):
        report = fixture()
        self.assertEqual(set(report["scores"]), set(check.suite.tasks()))
        result = check.review(report)
        self.assertEqual((result["planned"], result["checked"], len(result["candidates"])), (84, 84, 11))
        self.assertFalse(result["image_verified"] or result["startup_verified"] or result["raw_verified"])
        self.assertTrue(result["report_complete"])
        for row in result["candidates"]:
            with self.subTest(profile=row["profile"], policy=row["policy"]):
                self.assertEqual(row["invalid"], [])
                self.assertEqual((row["matched"], row["status"]), (8, "matched"))
                self.assertEqual(row["validation"]["correct"], 1000)
                self.assertEqual(row["http"]["transition"]["sent"], 660)
                self.assertEqual(row["http"]["peak"]["correct"], 7500)
                template = row["template"]
                self.assertEqual((template["security_passed"], template["operations_passed"]), (15, 5))
                self.assertEqual((template["security"], template["operations"], template["gpu_max"]), (10, 5, 8))
                self.assertEqual(template["environment"], dict(TENSOR_PROFILE=row["profile"], TENSOR_POLICY=row["policy"]))
                self.assertEqual(row["engine_build_status"], "fresh")
                self.assertEqual(row["max_fresh_model_and_worker_s"], 52.5)
                self.assertFalse(row["tf32_execution_verified"] or row["fresh_setup_exceeds_limit"])
                self.assertEqual(row["precision"]["tf32_override"], "0" if row["profile"] == "tensor-float" else None)
        self.assertEqual(result["status"], "matched")

    def test_image_and_environment_conflicts(self):
        with self.assertRaises(ValueError):
            check.environment("tensor-pair", "main")
        with self.assertRaises(ValueError):
            check.environment("tensor-head", "buffer")
        source = check.DOCKERFILE.read_text()
        with patch.object(check, "DOCKERFILE") as path:
            for key in ("FROM motiphysio-ort:local", "local/tensor_runtime.py", "tensor_service.py",
                        "USER 10001:10001", "EXPOSE 8080", 'ORT_BACKEND=""'):
                path.read_text.return_value = source.replace(key, "changed")
                with self.subTest(key=key), self.assertRaises(ValueError):
                    check.image()
        env = check.image()
        for override in (dict(NVIDIA_TF32_OVERRIDE="0"), dict(TWO_STAGE="0"), dict(BATCH_SIZE="2")):
            with patch.object(check, "image", return_value=dict(env, **override)), self.assertRaises(ValueError):
                check.environment("tensor-both", "split")
        for category in ("security", "ops"):
            rendered = check.render("tensor-both", "split")
            getattr(rendered[2], category).pop()
            with patch.object(check.candidate, "_render", return_value=rendered), self.assertRaises(ValueError):
                check.render("tensor-both", "split")

    def test_missing_different_from_mixed(self):
        report = fixture("tensor-det")
        name = "http-tensor-det-split-high"
        del report["scores"][name]
        del report["estimates"]["tensor-det-split"]
        _finish(report, check.suite)
        row = check.assess(report, "tensor-det", "split")
        self.assertEqual((row["status"], row["missing"], row["matched"]), ("incomplete", [name], 7))
        self.assertEqual(check.assess(report, "tensor-det", "main")["status"], "matched")
        _replace(report, lambda p: p["pose"].update(cache_hit=True), only="http-tensor-det-main-normal")
        row = check.assess(report, "tensor-det", "main")
        self.assertEqual(row["status"], "mixed")
        self.assertIsNone(row["max_model_and_worker_s"])
        self.assertIsNone(row["max_fresh_model_and_worker_s"])

    def test_cached_engines_and_startup(self):
        report = fixture("tensor-pair")
        for row in report["scores"].values():
            row["observed"]["startup_s"] = 920.
        self.assertTrue(check.assess(report, "tensor-pair", "split")["fresh_setup_exceeds_limit"])
        _replace(report, lambda p: p["det"].update(cache_hit=True))
        row = check.assess(report, "tensor-pair", "split")
        self.assertEqual(row["cached_engines"], ["det"])
        self.assertEqual(row["engine_build_status"], "partial_cache")
        self.assertIsNone(row["fresh_setup_exceeds_limit"])
        _replace(report, lambda p: p["pose"].update(cache_hit=True))
        row = check.assess(report, "tensor-pair", "split")
        self.assertEqual(row["engine_build_status"], "cached")
        self.assertEqual(row["max_model_and_worker_s"], 920.5)
        self.assertIsNone(row["max_fresh_model_and_worker_s"])
        report["scores"]["final-tensor-pair-b2"]["observed"]["startup_s"] = 5.
        self.assertEqual(check.assess(report, "tensor-pair", "split")["status"], "mixed")

    def test_http_rejections_and_wrong_answers(self):
        report = fixture("tensor-head", rejected="http-tensor-head-split-high")
        row = report["scores"]["transition-tensor-head-split"]
        row["stages"][1].update(correct=239, wrong=1, accuracy=239 / 240, success_rate=239 / 240)
        row["comparison"]["judged_by_batch"]["4"].update(both_correct=659, new_wrong=1)
        reasons = report["estimates"]["tensor-head-split"]["blocked_by"]
        reasons.append("t-loss")
        result = check.assess(report, "tensor-head", "split")
        self.assertEqual(result["status"], "failures")
        self.assertEqual(result["http"]["high"]["accuracy"], 1.)
        self.assertLess(result["http"]["high"]["success_rate"], 1.)
        self.assertEqual(result["failures"]["high"]["http_503"], 1)
        self.assertEqual(result["failures"]["t-loss"]["wrong"], 1)
        reasons.clear()
        self.assertEqual(check.assess(report, "tensor-head", "split")["invalid"], ["estimate"])

    def test_invalid_engine_settings_and_math_flags(self):
        base = fixture("tensor-logits")
        for change in (lambda p: p["pose"].pop("warmup"), lambda p: p["det"].pop("engine_reused"),
                       lambda p: p["pose"].update(tf32=False), lambda p: p["pose"].pop("cache_key"),
                       lambda p: p["pose"].update(cache_key="a" * 64),
                       lambda p: p["pose"]["runtime"].pop("tf32_override"),
                       lambda p: p["pose"]["formats"].update(fp16_conv_io=1),
                       lambda p: p["det"]["selective"]["receipt"].update(scope="head"),
                       lambda p: p["det"]["options"].update(optimization_level=True),
                       lambda p: p["pose"]["warmup"].update(graph_replays={})):
            report = deepcopy(base)
            _replace(report, change)
            result = check.assess(report, "tensor-logits", "split")
            self.assertEqual((result["status"], result["matched"]), ("invalid", 0))
            self.assertEqual(result["engine_build_status"], "unverified")
        next(iter(base["runtimes"].values())).pop("tf32_override")
        self.assertEqual(check.assess(base, "tensor-logits", "split")["matched"], 0)

    def test_invalid_batch_and_accuracy_records(self):
        base = fixture("tensor-pair")
        key = "http-tensor-pair-split-peak"
        for change in (lambda r: r["observed"]["execution"]["fast"]["pose"].update(graph_replays={}),
                       lambda r: r["observed"]["execution"]["fallback"]["calls"].update(completed=1),
                       lambda r: r["observed"].update(startup_s=float("nan")),
                       lambda r: r["policy"].update(queue=True), lambda r: r.update(batch=4),
                       lambda r: r.update(accuracy=.9), lambda r: r.update(accuracy=True),
                       lambda r: r.update(success_rate=True), lambda r: r.update(elapsed_s=0),
                       lambda r: r.update(batches={"2": 1}), lambda r: r.pop("comparison"),
                       lambda r: r["comparison"]["judged_by_batch"]["2"].update(both_correct=1)):
            report = deepcopy(base)
            change(report["scores"][key])
            result = check.assess(report, "tensor-pair", "split")
            self.assertEqual((result["invalid"], result["matched"]), ([key], 7))
            self.assertIsNone(result["max_fresh_model_and_worker_s"])
        validation = "final-tensor-pair-b2"
        base["errors"]["summary"][validation].update(xy_only=1, xyz_only=-1)
        self.assertEqual(check.assess(base, "tensor-pair", "split")["invalid"], [validation])

    def test_direct_error_and_absent_validation(self):
        report = fixture("tensor-pair")
        validation, tag = "final-tensor-pair-b2", "tensor-pair-split"
        report["scores"][validation].update(correct=999, wrong=1, accuracy=.999)
        report["errors"]["summary"][validation].update(wrong=1, xy_only=1)
        report["estimates"][tag]["blocked_by"].append("validation")
        # 같은 오답 사진이 순환 발송에 포함된 횟수만큼 HTTP에서 회복했다.
        for key, recovered in (("http-" + tag + "-high", 2), ("http-" + tag + "-peak", 8),
                               ("transition-" + tag, 1)):
            batch = report["scores"][key]["comparison"]["judged_by_batch"]["2"]
            batch["both_correct"] -= recovered
            batch["recovered"] = recovered
        row = check.assess(report, "tensor-pair", "split")
        self.assertEqual((row["status"], row["blocked_by"]), ("failures", ["validation"]))
        self.assertEqual(row["failures"]["validation"]["wrong"], 1)
        del report["scores"][validation]
        report["errors"].clear()
        report["estimates"].clear()
        for row in report["scores"].values():
            del row["comparison"]
        _finish(report, check.suite)
        row = check.assess(report, "tensor-pair", "split")
        self.assertEqual((row["status"], row["missing"]), ("incomplete", [validation]))

    def test_raw_recheck_and_invalid_report_are_separate(self):
        report = fixture("tensor-pair")
        with _source("tensor-pair") as raw:
            result = check.review(report, raw=raw, bundle="mock-package")
            self.assertTrue(result["raw_verified"])
            self.assertEqual(result["status"], "incomplete")
            changed = deepcopy(report)
            changed["scores"]["http-tensor-pair-split-high"]["ready_s"] = .6
            self.assertEqual(check.review(changed, raw=raw, bundle="mock-package")["invalid"], ["raw"])
        with _source("tensor-pair", damage="final-tensor-pair-b2") as raw:
            self.assertEqual(check.review(report, raw=raw, bundle="mock-package")["invalid"], ["raw"])
        self.assertEqual(check.review(report, raw="mock-raw")["invalid"], ["raw"])
        with patch.object(check.fleet_trials, "inputs", side_effect=zlib.error("손상된 압축 기록")) as recheck:
            self.assertEqual(check.review(report, raw="mock-raw", bundle="mock-package")["invalid"], ["raw"])
            recheck.assert_called_once_with(report, "mock-raw", "mock-package", None)
            report["state"]["suite"] = "dual"
            self.assertEqual(check.review(report, raw="mock-raw", bundle="mock-package")["invalid"], ["report"])
            self.assertEqual(recheck.call_count, 1)

    def test_cli_summarizes_without_writing_template_or_raw_data(self):
        report = fixture("tensor-pair")
        original = Path.read_text
        output = StringIO()

        def read(path, *args, **kwargs):
            return json.dumps(report) if path.name == "mock.json" else original(path, *args, **kwargs)

        with (patch.object(Path, "read_text", read), patch.object(Path, "write_text") as write,
              redirect_stdout(output)):
            self.assertEqual(check.main(["mock.json"]), 0)
            write.assert_not_called()
        result = json.loads(output.getvalue())
        self.assertEqual((result["checked"], result["planned"], result["mode"]), (8, 84, "offline"))
        for field in ("predictions", "registry.invalid", "records", "winner", "ImagePose", "engine_sha256"):
            self.assertNotIn(field, output.getvalue())


if __name__ == "__main__":
    unittest.main()

