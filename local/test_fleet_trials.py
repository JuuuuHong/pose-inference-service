"""실제 측정의 계획과 수집기를 사용하고 좌표 판정·장치 증거만 모의한다."""
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import fleet_frontier as fleet
import fleet_trials as trials
import l4_focus_report as judge
import l4_sweep as sweep
import test_l4_projection as synthetic


GUARD = next(f for f in fleet.default_fleets() if f.name == "guard8")


@contextmanager
def example(mode, tag, *, omitted=(), altered_engine=None):
    """한 정책의 검사만 회수된 상황을 합성 gzip 파일로 재현한다."""
    suite, validator = trials.protocol(mode)
    tasks = suite.tasks()
    manifest = dict(suite=mode, onnx=True, count=1000)
    state = suite.identity(manifest, False)
    name = tag.replace("ranked-", trials.focus.RECOVERED + "-", 1) if mode == "focus" else tag
    transition = tasks["transition-" + name]
    config = suite.configurations()[transition["name"]]
    with tempfile.TemporaryDirectory() as directory, \
            patch.object(judge.bundle, "verify", return_value=manifest), \
            patch.object(judge.bundle, "answers", return_value=(synthetic.ANSWERS, {})), \
            patch.object(judge.scorer, "_judge", synthetic.synthetic_judge), \
            patch.object(judge.l4_errors, "distances", return_value=[]), \
            patch.object(judge.l4_errors, "analyze", return_value={}), \
            patch(validator.__module__ + ".check_evidence") as check:
        folder = Path(directory)
        sweep.save(folder / "state.gz", state)
        for key, task in suite.tests(transition["name"]):
            if key in omitted or task.get("policy", transition["policy"]) != transition["policy"]:
                continue
            record = synthetic.fake_record(task, config, key)
            record.update(state=state, observed={"placement": {"engine": int(key == altered_engine)}})
            if "policy" in task:
                # 고부하에는 10초 초과 응답이 있으므로 마지막 응답까지 합친 측정 시간을 쓴다.
                tail = 10.2 if task.get("stage") == "high" else .25
                record["data"].update(ready_s=.1, elapsed_s=task.get("seconds", 30) + tail)
            sweep.save(folder / (key + ".json.gz"), record)
        result = judge.collect(folder, folder, partial=True, suite=suite, validator=check)
        check.reset_mock()
        yield json.loads(json.dumps(result)), folder, check


class FleetTrialsTest(unittest.TestCase):
    def test_plans_keep_hold_short_split_and_recovered_distinct(self):
        for mode, count in (("focus", 20), ("refine", 24), ("finish", 14), ("mixed", 12)):
            suite, _ = trials.protocol(mode)
            tasks = suite.tasks()
            groups = trials.groups(tasks)
            self.assertEqual(len(groups), count)
            for tag, (http, validation, screens) in groups.items():
                with self.subTest(mode=mode, tag=tag):
                    self.assertEqual(len(http), 7)
                    self.assertEqual(tasks[validation]["n"], 1000)
                    policy = tasks[http["transition"]]["policy"]
                    for key in http.values():
                        self.assertEqual(tasks[key]["policy"], policy)
                        self.assertEqual(tasks[key]["name"], tasks[validation]["name"])
                    self.assertEqual(len(screens), 4 if mode == "focus" and tag.startswith("ranked-") else 0)
            if mode == "focus":
                self.assertIn("ranked-q1-split", groups)
                self.assertIn("half-hold", groups)
            elif mode == "refine":
                self.assertIn("graphs-short", groups)

    def test_guard_matches_every_original_fault_with_distinct_durations(self):
        for mode, tag in (("focus", "half-hold"), ("focus", "ranked-q1-split"),
                          ("refine", "graphs-short"), ("finish", "float-split"),
                          ("mixed", "stem-retry-split"), ("mixed", "math-tuned-main")):
            with self.subTest(mode=mode, tag=tag), example(mode, tag) as (report, raw, check):
                out = fleet.compare(report, package=raw, raw=raw, detail=True, candidates=tag,
                                    fleets=[GUARD], scenarios=[fleet.Scenario()])
                self.assertEqual(check.call_count, report["checked"])
                self.assertEqual(out["raw_rechecked"], report["checked"])
                self.assertFalse(out["source_complete"])
                self.assertTrue(out["package_verified"])
                self.assertNotIn("winner", out)
                self.assertEqual(out["excluded"], {})
                source, original = out["evidence"][tag], report["estimates"][tag]
                self.assertEqual(source["trial"]["policy"], original["policy"])
                self.assertEqual(source["blocked_by"], original["blocked_by"])
                seconds = 10 if mode in ("finish", "mixed") else 2
                self.assertEqual(source["trial"]["samples"]["peak"]["sent"], 750 * seconds)
                self.assertEqual(source["elapsed"], dict(high=seconds + 10.2, peak=seconds + .25))
                self.assertEqual(len(source["trial"]["ok_ms_sha256"]), 64)
                for trial in out["rows"][0]["by_case"]["기준"]["faults"]:
                    reference = original["by_fault"][trial["fault"]]["reference"]
                    for field in ("correct", "failed", "wrong", "accuracy", "eligible", "low", "high"):
                        self.assertEqual(trial[field], reference[field])
                    self.assertEqual(trial["censored"], reference["recovery_censored"])
                    self.assertEqual(trial["last_bad_s"], reference["last_bad_window_end_s"])
                    self.assertEqual(trial["stage_correct"], {k: s["correct"] for k, s in reference["stages"].items()})
                json.dumps(out, allow_nan=False)

    def test_every_correct_delay_survives_without_percentile_substitution(self):
        with example("focus", "half-main") as (report, folder, _):
            selected, _, _ = fleet.inputs(report, folder, folder, ["half-main"])
            evidence = selected["half-main"]
            for role, (lo, hi) in evidence["hists"].items():
                self.assertIs(lo, hi)
                self.assertEqual(sum(lo.values()), evidence["samples"][role]["correct"])
            # 503, 504, 오답은 고유한 지연 표본을 추가하지 않는다.
            peak = evidence["hists"]["peak"][0]
            self.assertEqual(set(peak), set(range(11000, 50000, 2000)))
            self.assertEqual(sum(peak.values()), 750)
            self.assertEqual(sum(evidence["hists"]["t-loss"][0].values()), 239)
            self.assertEqual(sum(evidence["hists"]["high"][0].values()), 376)

    def test_missing_or_changed_engine_never_borrows_another_record(self):
        key = "http-half-main-normal"
        for options in (dict(omitted=[key]), dict(altered_engine=key)):
            with self.subTest(options=options), example("focus", "half-main", **options) as (report, raw, _):
                out = fleet.compare(report, raw=raw, package=raw, fleets=[GUARD], candidates="half-main")
                self.assertEqual(out["failure_ranking"], [])
                self.assertEqual(out["rows"], [])
                self.assertIn("half-main", out["excluded"])

    def test_report_gzip_and_package_must_agree(self):
        with example("focus", "half-main") as (report, folder, _):
            for raw, package in ((None, folder), (folder, None)):
                with self.assertRaises(ValueError):
                    fleet.inputs(report, raw, package, None)
            with self.assertRaises(ValueError):
                fleet.inputs(report, folder, folder, ["graphs-main"])
            with self.assertRaises(ValueError):
                fleet.inputs(dict(report, state=dict(report["state"], plan="0" * 64)), folder, folder, None)
            with self.assertRaises(ValueError):
                fleet.inputs(dict(report, state=dict(report["state"], mode="rehearsal")), folder, folder, None)
            with patch.object(judge.bundle, "verify", return_value=dict(suite="focus", onnx=True, count=1000, other=1)):
                with self.assertRaises(ValueError):
                    fleet.inputs(report, folder, folder, None)
            changed = deepcopy(report)
            changed["scores"]["http-half-main-low"]["correct"] -= 1
            with self.assertRaisesRegex(ValueError, "재채점"):
                fleet.inputs(changed, folder, folder, None)
            changed = deepcopy(report)
            changed["estimates"]["half-main"]["blocked_by"] = []
            with self.assertRaisesRegex(ValueError, "재채점"):
                fleet.inputs(changed, folder, folder, None)
            path = folder / "http-half-main-low.json.gz"
            data = sweep.read(path)
            data["task"]["policy"]["queue"] = True
            sweep.save(path, data)
            with self.assertRaisesRegex(ValueError, "정책"):
                fleet.inputs(report, folder, folder, None)


if __name__ == "__main__":
    unittest.main()
