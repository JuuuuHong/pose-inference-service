"""실제 장치나 파일 없이 정책 완비 조건과 독립 실행 가설의 경계를 검증한다."""
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import Mock, patch
import unittest

import hybrid_review as h


CASES = {k: h.CASES[k] for k in ("observed", "guarded")}


def sample(label, *, wrong_pct=0, drop_pct=0, direct_correct=1000, ms=30):
    direct = dict(batch=4, n=1000, correct=direct_correct, wrong=1000-direct_correct,
                  accuracy=direct_correct/1000, timeouts=0)
    samples, hists = {}, {}
    for role in h.CALM + h.BUSY:
        rate = {"low": 1, "loss": 24, "t-loss": 24, "high": 209, "peak": 750}.get(role, 21)
        n = rate * 10
        failed = n*drop_pct//100
        judged = n-failed
        wrong = judged*wrong_pct//100
        row = dict(rps=rate, sent=n, seconds=10, elapsed_s=10.2, failed=failed, http_503=failed,
                   wrong=wrong, judged=judged, correct=judged-wrong, timeouts=0,
                   p95_ms=ms, accuracy=(judged-wrong)/judged)
        samples[role] = row
        hists[role] = h.lp.histograms(row, [ms]*row["correct"])
    rates = {g: h.lp.rates(samples, {4: direct}, label, g) for g in (False, True)}
    config = dict(optimization_level=1, det_precision="fp32", pose_precision="fp32", maximum=4)
    return h.Profile(label, config, dict(batch=4, queue=1), direct, samples, hists, rates)


def normal():
    return sample("T6/search-float-main")


class HybridTests(unittest.TestCase):
    def test_five_faults_correct_sources_and_conservation(self):
        calm = normal()
        busy = sample("T8/mock", drop_pct=60, wrong_pct=4, ms=94)
        # 이 두 구간은 다른 경로를 써야 한다. 잘못 참조하면 없는 표본으로 실패한다.
        del calm.samples["peak"], busy.samples["low"]
        result = h.project(calm, busy, CASES)
        observed = result["observed"]
        self.assertEqual(set(observed["faults"]), set("12345"))
        self.assertEqual(observed["eligible_cases"], 5)
        self.assertEqual(observed["worst_score"], min(p["conservative"] for p in observed["faults"].values()))
        for fault, p in observed["faults"].items():
            self.assertEqual(p["correct"]+p["failed"]+p["wrong"], 2359500)
            self.assertEqual(p["wrong"], p["high"]["wrong"]+p["peak"]["wrong"])
            self.assertEqual(p["p95_ms"], 94)
            self.assertEqual(p["peak"]["failed"], p["peak"]["sent"]-p["peak"]["correct"]-p["peak"]["wrong"])
            self.assertGreater(p["high"]["failed"], p["high"]["wrong"])
            if fault == "5":
                self.assertGreater(p["peak"]["lost"], 0)
        self.assertLess(observed["faults"]["3"]["failed"], result["guarded"]["faults"]["3"]["failed"])

    def test_validation_guard_cannot_borrow_fp32_accuracy(self):
        cases = h.project(normal(), sample("T8/mock", direct_correct=900), CASES)
        self.assertEqual(cases["observed"]["eligible_cases"], 5)
        self.assertEqual(cases["guarded"]["eligible_cases"], 0)
        self.assertIsNone(cases["guarded"]["mean_score"])
        self.assertIsNone(cases["guarded"]["worst_score"])
        self.assertLess(cases["guarded"]["min_accuracy"], .95)

    def test_threshold_and_recovery_use_exact_traffic(self):
        busy = sample("T8/mock", wrong_pct=5)
        obs = h.project(normal(), busy, CASES)["observed"]
        self.assertEqual(obs["eligible_cases"], 5)
        self.assertTrue(obs["faults"]["4"]["censored"])
        self.assertFalse(obs["faults"]["2"]["censored"])

    def test_no_selection_or_individual_requests(self):
        result = h.compare(normal(), [sample("T8/mock")], cases=CASES)
        self.assertFalse(result["selection_allowed"])
        self.assertFalse(result["deployable"])
        text = json.dumps(result, allow_nan=False)
        for key in ("winner", "predictions", "records", "ok_ms", "hists"):
            self.assertNotIn(key, text)
        self.assertIn("T8/mock", "\n".join(h.brief(dict(result, verified={}))))
        with self.assertRaises(ValueError):
            h.compare(sample("T6/other"), [normal()])

    def test_t9_minus_hypothesis_requires_comparable_engines(self):
        calm, busy = normal(), sample("T8/mock", ms=55)
        dual = sample("T9/mock", ms=67)
        dual.config = dict(normal=calm.config, busy=dict(busy.config, optimization_level=0))
        dual.policy["queue"] = 2
        result = h.compare(calm, [busy], [dual], CASES)
        delta, = result["dual_deltas"]
        self.assertEqual(delta["builder_differences"], ["optimization_level"])
        self.assertEqual(delta["policy_differences"]["normal"], ["queue"])
        self.assertEqual(delta["stage_deltas"]["peak"]["p95_ms"], 12)
        self.assertEqual(delta["stage_deltas"]["t-before"]["p95_ms"], 37)
        dual.config["busy"]["maximum"] = 16
        self.assertIsNone(h.compare_dual(calm, busy, dual, {}, {}))


class ReadingTests(unittest.TestCase):
    def test_partial_snapshot_and_changed_placement(self):
        suite, _ = h.trials.protocol("flow")
        manifest = dict(suite="flow", onnx=True, count=1000)
        state = suite.identity(manifest, False)
        first, second = "flow-four-main", "flow-four-split"
        groups = h.trials.groups(suite.tasks())
        http, validation, _ = groups[first]
        raw = [Path(k + ".json.gz") for k in (*http.values(), validation)]
        source = normal()

        def read(folder, key, task, *rest):
            if task["kind"] == "validation":
                return "one", source.checks, {}
            part = task.get("stage")
            roles = [part] if part else ["t-before", "t-loss", "t-return"]
            rows = [dict(source.samples[r], stage=r.removeprefix("t-"), kind="http") for r in roles]
            delays = {r["stage"]: [r["p95_ms"]] * r["correct"] for r in rows}
            row = rows[0] if part else dict(kind="transition", stages=rows)
            return ("other" if changed and not part else "one"), row, delays

        with (patch.object(h.trials.judge.bundle, "verify", return_value=manifest),
              patch.object(h.trials.judge.bundle, "answers", return_value=()),
              patch.object(h.lp, "read_record", return_value=state),
              patch.object(Path, "glob", return_value=raw),
              patch.object(h, "_read", side_effect=read)):
            for changed in (False, True):
                profiles, evidence = h.collect(Path("."), Path("."), 8, tags=[first, second])
                self.assertEqual(set(profiles), set() if changed else {first})
                self.assertIn(second, evidence["excluded"])
                self.assertEqual(evidence["rechecked"], 8)

    def test_modified_policy_rejected_before_scoring(self):
        suite, _ = h.trials.protocol("kernels")
        key = "http-search-float-main-high"
        task = suite.tasks()[key]
        state = dict(mode="L4")
        item = dict(key=key, task=deepcopy(task), state=state, config=suite.configurations()[task["name"]],
                    runtime={"device": "NVIDIA L4"}, data=dict(schedule_ok=True))
        item["task"]["policy"]["two_stage"] = 0
        validator = Mock()
        with patch.object(h.lp, "read_record", return_value=item), self.assertRaisesRegex(ValueError, "자료형"):
            h._read(Path("."), key, task, state, suite, validator, ())
        validator.assert_not_called()


if __name__ == "__main__":
    unittest.main()
