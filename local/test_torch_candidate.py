"""파일을 제출하거나 모델을 불러오지 않고 두 실험의 수집 보고서를 대조한다."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import l4_mixed
import l4_peaks
from l4_projection import sections
from l4_sweep import fingerprint
from test_peak_service import _placement as peaks_placement
from test_torch_math_service import placement as math_placement
import torch_candidate as review


def _execution(n, rule):
    full, rest = divmod(n, 4)
    counts = {str(i): (full if i == 4 else int(i == rest)) for i in range(1, 5)}
    result = dict(images=n, batches={k: v for k, v in counts.items() if v})
    if rule is None:
        result["graph_replays"] = dict(det=counts.copy(), pose=counts.copy())
    else:
        selected = int(rule != "off")
        result.update(rule=rule, completed=n, failures=0, selected=selected, recomputed=selected,
                      graph_replays={p + "-" + s: counts.copy() if p == "fp16" else {"1": selected}
                                     for p in ("fp16", "fp32") for s in ("det", "pose")})
    return result


def _finish(report, suite):
    report["checked"] = len(report["scores"])
    report["missing"] = sorted(suite.tasks().keys() - report["scores"].keys())
    report["complete"] = not report["missing"]
    report["summary"] = dict(state=deepcopy(report["state"]), missing=[], events=[]) if report["complete"] else None
    return report


def fixture(suite, only=None):
    """직접 검사, 고정 부하와 전환 구간의 수치 집계만 구성한다."""
    math = suite is l4_mixed
    state = suite.identity(dict(count=1000, onnx=math, suite=suite.SUITE), False)
    report = dict(state=state, scores={}, placements={}, runtimes={}, winner=None)
    common = dict(wrong=0, bad_format=0, timeouts=0, accuracy=1.)
    for name, config in suite.configurations().items():
        if (math and name not in suite.PRIMARY) or (only and name != only):
            continue
        override = None if config.get("tf32") else "0"
        runtime = dict(device="NVIDIA L4", architecture="x86_64", cudnn=8902, torch="2.1.2+cu121",
                       cuda="12.1", tf32_override=override)
        report["runtimes"][config["group"]] = runtime
        placement = dict(math_placement(name), tf32_override=override) if math else peaks_placement()
        key = fingerprint(placement)
        report["placements"][key] = placement
        for label, task in suite.tests(name):
            row = dict(task, placement_id=key)
            if task["kind"] == "validation":
                n = task["n"]
                row.update(common, judged=n, correct=n)
            else:
                parts = []
                for part in sections(task):
                    total = part["rps"] * part["seconds"]
                    parts.append(dict(part, **common, judged=total, correct=total, planned=total, sent=total,
                                      http_503=0, http_504=0, transport_errors=0, failed=0, success_rate=1.,
                                      schedule_ok=True, max_send_lag_ms=7., status_codes={"200": total},
                                      p50_ms=10., p95_ms=20., p99_ms=25.))
                n = sum(s["sent"] for s in parts)
                row.update(parts[0] if task["kind"] == "http" else dict(stages=parts))
                row.update(ready_s=.75, elapsed_s=sum(s["seconds"] for s in parts) + .1)
            execution = _execution(n, config.get("rule"))
            row["observed"] = dict(execution=execution, startup_s=21., peak_allocated_mib=935.)
            if "policy" in task:
                row["batches"] = execution["batches"].copy()
            report["scores"][label] = deepcopy(row)
    return _finish(report, suite)


class TorchCandidateTests(unittest.TestCase):
    def test_all_profiles_use_correct_fixed_policy_and_template(self):
        for suite, count in ((l4_mixed, 4), (l4_peaks, 14)):
            report = fixture(suite)
            rows = review.review(report)["candidates"]
            self.assertEqual(len(rows), count)
            for row in rows:
                with self.subTest(profile=row["profile"], policy=row["policy"]):
                    self.assertEqual(row["status"], "matched")
                    self.assertEqual(row["matched"], 8)
                    self.assertEqual(row["failures"], {})
                    self.assertFalse(row["startup_verified"])
                    self.assertEqual(row["template"], dict(security=10, operations=5, gpu_max=8))
                    self.assertAlmostEqual(row["max_model_and_worker_s"], 21.75)
                    env = review.environment(row["profile"], row["policy"])
                    if suite is l4_mixed:
                        self.assertEqual(env["MATH_PROFILE"], row["profile"])
                        self.assertEqual(env.get("NVIDIA_TF32_OVERRIDE"), "0" if row["profile"] == "math-tuned" else None)
                    else:
                        self.assertEqual((env["PEAK_PROFILE"], env["PEAK_POLICY"]), (row["profile"], row["policy"]))
                        queue, wait = {"main": (1, 0), "buffer": (3, 0), "short": (0, 8)}[row["policy"]]
                        self.assertEqual((env["MAX_PENDING_BATCHES"], env["OVERLOAD_WAIT_MS"]), (str(queue), str(wait)))

    def test_unsupported_profiles_and_setting_changes(self):
        for args in (("stem-det",), ("math-late", "short"), ("peak-near", "short"), ("peak-off", "buffer")):
            with self.assertRaises(ValueError):
                review.render(*args)
        with patch.dict(review.peak_service.POLICIES, buffer=(1, 0)), self.assertRaises(ValueError):
            review.render("peak-guard", "buffer")
        with patch.dict(review.torch_math_service.FIXED, PRECISION="fp16"), self.assertRaises(ValueError):
            review.render("math-tuned")
        actual = review.candidate._render

        def wrong(image, minimum, reserve, env):
            return actual(image, minimum, reserve, dict(env, PEAK_POLICY="short"))

        with patch.object(review.candidate, "_render", side_effect=wrong), self.assertRaises(ValueError):
            review.render("peak-margin", "buffer")

    def test_partial_does_not_borrow_other_profiles_or_policies(self):
        report = fixture(l4_peaks, "peak-margin")
        key = "http-peak-margin-short-peak"
        report["scores"].pop(key)
        _finish(report, l4_peaks)
        short = review.assess(report, "peak-margin", "short")
        self.assertEqual((short["status"], short["missing"], short["matched"]), ("incomplete", [key], 7))
        self.assertEqual(review.assess(report, "peak-margin", "main")["status"], "matched")
        guard = review.assess(report, "peak-guard")
        self.assertEqual((guard["status"], len(guard["missing"])), ("incomplete", 8))
        self.assertEqual(review.assess(report, "math-spatial")["status"], "invalid")

    def test_wrong_metadata_or_rehearsal(self):
        source = fixture(l4_mixed, "math-tuned")
        for change in (dict(plan="f" * 64), dict(mode="rehearsal"), dict(suite="peaks"), dict(bundle="bad")):
            other = deepcopy(source)
            other["state"].update(change)
            self.assertEqual(review.review(other)["status"], "invalid")
        for change in (dict(complete=True), dict(checked=0), dict(missing=[]), dict(summary={"state": {}})):
            self.assertEqual(review.review(dict(source, **change))["status"], "invalid")

    def test_incompatible_or_absent_execution_invalidates_only_affected_records(self):
        for suite, profile, graph in ((l4_mixed, "math-features", "det"), (l4_peaks, "peak-off", "fp16-det")):
            source = fixture(suite, profile)
            key = f"http-{profile}-main-peak"
            for change in (lambda r: r["policy"].update(queue=True), lambda r: r.pop("ready_s"),
                           lambda r: r["observed"].pop("execution"), lambda r: r.update(placement_id="b" * 64),
                           lambda r: r["observed"]["execution"]["graph_replays"][graph].update({"4": 0}),
                           lambda r: r.update(correct=0), lambda r: r.update(elapsed_s=1)):
                other = deepcopy(source)
                change(other["scores"][key])
                row = review.assess(other, profile)
                self.assertEqual((row["status"], row["invalid"], row["matched"]), ("invalid", [key], 7))
            other = deepcopy(source)
            next(iter(other["runtimes"].values())).pop("tf32_override")
            self.assertEqual(review.assess(other, profile)["matched"], 0)
            next(iter(source["placements"].values()))["extra"] = 1
            self.assertEqual(review.assess(source, profile)["matched"], 0)

    def test_failed_measurements_and_changed_rules_are_distinct(self):
        source = fixture(l4_peaks, "peak-guard")
        key = "final-peak-guard-b4"
        row = source["scores"][key]
        row.update(wrong=1, correct=999, accuracy=.999)
        outcome = review.assess(source, "peak-guard")
        self.assertEqual(outcome["status"], "failures")
        self.assertEqual(outcome["failures"][key]["wrong"], 1)
        row["observed"]["execution"]["rule"] = "margin"
        self.assertEqual(review.assess(source, "peak-guard")["invalid"], [key])

    def test_cli_only_returns_json_and_never_writes_files(self):
        read_text = Path.read_text
        report = fixture(l4_mixed, "math-spatial")

        def read(path, *args, **kwargs):
            if path.name == "fixture.json":
                return json.dumps(report)
            return read_text(path, *args, **kwargs)

        for invalid in (False, True):
            if invalid:
                report["state"]["suite"] = "unknown"
            with (patch.object(Path, "read_text", read), patch.object(Path, "write_text") as write,
                  redirect_stdout(StringIO()) as output):
                self.assertEqual(review.main(["fixture.json"]), 2 if invalid else 0)
                write.assert_not_called()
            text = output.getvalue()
            self.assertEqual(json.loads(text)["status"], "invalid" if invalid else "incomplete")
            for forbidden in ("registry.invalid", "ImagePose", "Resources", "winner"):
                self.assertNotIn(forbidden, text)


if __name__ == "__main__":
    unittest.main()
