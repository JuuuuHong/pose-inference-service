"""37분 합성 원본을 검증하고 단일 장애의 경계와 채점 가정을 확인한다."""
from collections import Counter
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import endurance_projection as estimate
import l4_endurance as protocol
import l4_sweep as sweep
import score_frontier as sf
import sustained_http as bench
import test_l4_endurance_full as synthetic


def _make_raw(folder):
    # 기존 전체 일정 검사와 같은 합성 응답을 쓴다. 모델이나 서버는 실행하지 않는다.
    state = protocol.identity(synthetic.MANIFEST, "focus", "half-main", False)
    _, task, config, _ = protocol.selection("focus", "half-main")
    totals, status = synthetic._write_windows(folder, state)
    summary = dict(ready_s=.5, elapsed_s=2220.25, batches=synthetic.BATCHES, planned=sum(totals),
                   sent=sum(totals), expired=False, schedule_ok=True, status_codes=status,
                   max_send_lag_ms=1000, parts=222, peak_inflight=24, max_inflight=256)
    base = dict(state=state, config=config, startup_s=1., runtime=dict(device="synthetic L4"),
                placement={"fp16": {"converted": {"saved_bytes": 8}}})
    direct = dict(predictions=[[a["k2"], a["k3"]] for a in synthetic.ANSWERS],
                  model_ms=[10.] * 250, decode_ms=[1.] * 250)
    sweep.save(folder / "state.gz", state)
    sweep.save(folder / "initial.gz", dict(base, task=task, data=direct,
                                            observed=synthetic._observation(config, {"4": 250})))
    sweep.save(folder / "summary.gz", dict(base, data=summary,
                                            observed=synthetic._observation(config, synthetic.BATCHES)))


def _perfect():
    windows = {}
    for part in bench.segments(0):
        if part.included:
            windows[part.name] = []
            for t in range(0, part.seconds, 10):
                n = part.before(t + 10) - part.before(t)
                windows[part.name].append(sf.Window(n, Counter({1000: n})))
    return windows


class ProjectionTests(unittest.TestCase):
    def test_scaling_preserves_each_window_and_latency_ranks(self):
        full, down, excluded = estimate._fleet(_perfect())
        expected = {"1": 500, "2": 9000, "3": 50000, "4": 500000, "5": 1800000}
        for schedule in (full, down, excluded):
            self.assertEqual({k: sum(w.sent for w in v) for k, v in schedule.items()}, expected)
            for name, (rate, seconds) in sf.LOAD.items():
                sent = 0
                for i, row in enumerate(schedule[name], 1):
                    sent += row.sent
                    self.assertEqual(sent, (i * 10 * rate + 59) // 60)
                    self.assertEqual(row.correct[1000], row.checked_count())
        self.assertEqual([w.sent for w in full["1"][:3]], [17, 17, 16])
        sample = sf.Window(7, Counter({1234: 1, 5000: 2}), wrong=1, rejected=1, lost=1, timeout=1)
        scaled = estimate._expand(sample, 56)
        self.assertEqual(scaled.correct, Counter({1234: 8, 5000: 16}))
        self.assertEqual((scaled.wrong, scaled.rejected, scaled.lost, scaled.timeout), (8, 8, 8, 8))
        self.assertEqual(estimate._expand(sample, 53).checked_count(), 23)
        with self.assertRaises(ValueError):
            estimate._expand(sample, 10, lost=9, rejected=2)

    def test_exclusion_replacement_and_stage_transition(self):
        fleet = estimate._fleet(_perfect())
        main = fleet[0]
        optimistic, active = estimate._case(fleet, "4", 290, "best")
        self.assertEqual(active, {"4": 10, "5": 110})
        self.assertEqual(optimistic, main)
        case, active = estimate._case(fleet, "4", 290, "conservative")
        self.assertEqual(active, {"4": 10, "5": 290})
        self.assertEqual(case["4"][:-1], main["4"][:-1])
        self.assertGreater(case["4"][-1].lost, 0)
        self.assertEqual(case["4"][-1].rejected, 0)
        self.assertTrue(all(w.lost == 0 and w.rejected == 7500 for w in case["5"][:29]))
        self.assertEqual(case["5"][-1], main["5"][-1])
        _, active = estimate._case(fleet, "5", 290, "conservative")
        self.assertEqual(active, {"5": 10})
        for stage, at in (("warmup", 0), ("idle", 0), ("1", 300), ("2", 540), ("4", -10),
                          ("5", 1), ("5", False)):
            with self.subTest(stage=stage, at=at), self.assertRaises(ValueError):
                estimate._case(fleet, stage, at, "best")

    def test_recovery_at_99_percent_uses_grade_and_excludes_fault_latency(self):
        windows = _perfect()
        windows["5"][-1] = sf.Window(7500, Counter({9000000: 7425}), wrong=75)
        result = estimate.project(windows, fixed_idle=True, security=14, operations=4)
        best = next(r for r in result["scenarios"] if r["profile"] == "best" and
                    (r["fault_stage"], r["fault_at_s"]) == ("5", 290))
        self.assertFalse(best["recovery_censored"])
        self.assertEqual(best["last_bad_window_end_s"], 0)
        self.assertEqual(best["p99_ms"], 1.)
        self.assertEqual(best["points"]["recovery"], 8.)
        self.assertEqual(best["points"]["operations"], 4.)
        self.assertEqual(best["points"]["security"], 9.33)
        self.assertAlmostEqual(best["idle_usd_per_min"], (8 * sf.GPU_HOURLY + sf.ALB_HOURLY) / 60)
        last = result["scenarios"][-1]
        self.assertTrue(last["recovery_censored"])
        self.assertEqual(last["last_bad_window_end_s"], 10)
        self.assertAlmostEqual(last["stage_end_total"] - last["conservative_total"], 7.73)

    def test_ineligible_accuracy_and_invalid_window_denominators(self):
        windows = _perfect()
        for group in windows.values():
            for w in group:
                w.correct.clear()
                w.wrong = w.sent
        result = estimate.project(windows)
        self.assertEqual(result["summary"]["eligible"], 0)
        self.assertEqual(result["summary"]["gradable"], 0)
        self.assertIsNone(result["summary"]["min_conservative"])
        self.assertIsNone(result["summary"]["max_stage_end"])
        windows["1"][0].sent += 1
        with self.assertRaises(ValueError):
            estimate.project(windows)
        windows["1"].pop()
        with self.assertRaises(ValueError):
            estimate.project(windows)


class EnduranceSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(prefix="projection-synthetic-")
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        _make_raw(cls.folder)
        extract = estimate._extract

        def capture(folder, source):
            cls.checked = source
            cls.windows = extract(folder, source)
            return cls.windows

        # 파일 검증과 로컬 연습 정답은 합성 자료만 제공한다. 채점기와 실행 근거 대조는 그대로 실행한다.
        with (patch.object(estimate.judge.bundle, "verify", return_value=synthetic.MANIFEST),
              patch.object(estimate.judge.bundle, "answers", return_value=(synthetic.ANSWERS, synthetic.TOLERANCE)),
              patch.object(estimate, "_extract", side_effect=capture)):
            cls.result = estimate.collect(cls.folder, cls.folder)

    def test_verified_full_source_and_scenarios(self):
        result = self.result
        self.assertLess(sum(path.stat().st_size for path in self.folder.iterdir()), 50_000_000)
        self.assertIsNone(result["official_score"])
        source = result["source"]
        self.assertEqual((source["sent"], source["windows"], source["scored_windows"]), (295038, 222, 174))
        self.assertEqual(source["measured"]["sent"], 294938)
        self.assertFalse(source["transport_ok"])
        rows = [w for group in self.windows.values() for w in group]
        self.assertEqual(sum(w.checked_count() for w in rows), 1934)
        self.assertEqual(sum(w.wrong for w in rows), 4)
        self.assertEqual((sum(w.timeout for w in rows), sum(w.lost for w in rows)), (2, 1))
        self.assertEqual(sum(w.rejected for w in rows), 292997)
        # 워밍업·한가의 800ms와 오답의 777~779ms가 정답 지연에 섞이지 않아야 한다.
        self.assertEqual({us for w in rows for us in w.correct}, {12000, 16000, 21000, 35000, 47000})
        self.assertEqual(sum(s["sent"] for s in result["no_fault"].values()), 2359500)
        self.assertEqual(result["summary"]["cases"], 348)
        self.assertEqual(len({(s["profile"], s["fault_stage"], s["fault_at_s"]) for s in result["scenarios"]}), 348)
        for scenario in result["scenarios"]:
            self.assertEqual(sum(scenario[k] for k in ("correct", "wrong", "failed")), 2359500)
        self.assertNotIn('"records"', json.dumps(result, allow_nan=False))
        self.assertNotIn('"predictions"', json.dumps(result, allow_nan=False))

    def test_exact_comparison_to_score_frontier(self):
        fleet = estimate._fleet(self.windows)
        for profile, stage, at in (("best", "1", 0), ("conservative", "2", 530),
                                   ("conservative", "3", 290), ("best", "5", 100)):
            rows, _ = estimate._case(fleet, stage, at, profile)
            prices = estimate.scaling.schedule(estimate.scaling.GUARD_RULE, estimate.scaling.Clock()).prices()
            expected = sf.grade(rows, stage, at, *prices)
            got = next(r for r in self.result["scenarios"]
                       if (r["profile"], r["fault_stage"], r["fault_at_s"]) == (profile, stage, at))
            for k in ("points", "accuracy", "stage_end_total", "conservative_total", "last_bad_window_end_s",
                      "correct", "wrong", "failed", "p50_ms", "p95_ms", "p99_ms"):
                self.assertEqual(got[k], expected[k])

    def test_reject_changed_source_hash_window_numbers_and_forged_latency(self):
        path = self.folder / "part-0000.json.gz"
        raw = path.read_bytes()
        with patch.object(estimate.judge.bundle, "answers", return_value=(synthetic.ANSWERS, synthetic.TOLERANCE)):
            for change in (lambda r: r["windows"][0].update(sha256="0" * 64),
                           lambda r: r["windows"][0].update(part=False),
                           lambda r: r["windows"][0].update(start_s=10),
                           lambda r: r["measured"].update(correct=1935)):
                altered = deepcopy(self.checked)
                change(altered["report"])
                with self.assertRaises(ValueError):
                    estimate._extract(self.folder, altered)
            try:
                for mutate in (lambda r: r["records"][0].__setitem__(2, 801.),
                               lambda r: r["records"][0].__setitem__(2, 800.0001),
                               lambda r: r["records"][0].__setitem__(0, 7),
                               lambda r: r.update(start_s=10)):
                    changed = json.loads(gzip.decompress(raw))
                    mutate(changed)
                    content = gzip.compress(json.dumps(changed).encode(), mtime=0)
                    path.write_bytes(content)
                    fake = deepcopy(self.checked)
                    fake["report"]["windows"][0]["sha256"] = hashlib.sha256(content).hexdigest()
                    with self.assertRaises(ValueError):
                        estimate._extract(self.folder, fake)
            finally:
                path.write_bytes(raw)


if __name__ == "__main__":
    unittest.main()
