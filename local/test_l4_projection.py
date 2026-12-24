"""사진·실측 파일·GPU 없이 합성 기록만으로 환산 근거와 채점 경계를 검사한다."""
import json
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import l4_plan as plan
import l4_projection as projection
import l4_score
import l4_session as session
import score_frontier as sf


STATE = dict(mode="L4", onnx=False, bundle="1" * 64)
RUNTIME = dict(device="NVIDIA L4")
ANSWERS = [{}] * plan.COUNT
FINALISTS = [["pixels", 4], ["direct", 3], ["direct", 8]]
PID = "pixels-b4-p1-q0"


def synthetic_judge(pair, *_):
    return pair[0]


def fake_record(t, config, key):
    if t["kind"] in ("validation", "screen"):
        samples = t["n"]
        n = (samples + t["batch"] - 1) // t["batch"]
        data = dict(predictions=[["ok", None]] * samples, model_ms=[90] * n, decode_ms=[10] * n)
    else:
        records = []
        for part in projection.sections(t):
            for i in range(part["rps"] * part["seconds"]):
                code, delay = 200, 10 + i % 40
                if part["stage"] == "peak" and i % 2 == 0:
                    code = 503
                if part["stage"] == "high" and i % 10 == 0:
                    code, delay = 504, 10_005
                verdict = "wrong" if part["stage"] == "loss" and i == 0 else "ok"
                records.append([(i + part["offset"]) % plan.COUNT, code, delay, verdict, None])
        done = sum(r[1] == 200 for r in records)
        data = dict(records=records, sent=len(records), planned=len(records), batches={"1": done},
                    schedule_ok=True, expired=False, max_send_lag_ms=1)
    return dict(state=STATE, key=key, task=t, config=config, runtime=RUNTIME, observed={}, data=data)


def fixture():
    """한 개 정책의 필수 검사만 두어 미완성 보고서의 분석 경로도 확인한다."""
    configs, tasks, _ = session.expected_tasks(Path("."), STATE, skip_selection=True,
                                               fallback=dict(state=STATE, finalists=FINALISTS))
    raw, scores = {"state.gz": STATE}, {}
    policy = list(plan.policies("pixels", 4))[-1]
    with patch.object(l4_score, "_judge", synthetic_judge):
        for key, t in tasks.items():
            if t["name"] != "pixels" or t.get("policy", policy) != policy:
                continue
            item = fake_record(t, configs["pixels"], key)
            data = item["data"]
            fn = session.transition if t["kind"] == "transition" else l4_score.score
            row = fn(t, data, ANSWERS, {})
            row["observed"] = {}
            if "batches" in data:
                row["batches"] = data["batches"]
            scores[key] = row
            raw[key + ".json.gz"] = item
    ranking = l4_score.rank(scores)
    for row in scores.values():
        row.pop("ok_ms", None)
    return projection.normalized(dict(
        state=STATE, runtimes={"torch": RUNTIME}, complete=False, checked=len(scores), finalists=FINALISTS,
        events=[], invalid=[], missing=sorted(tasks.keys()-scores.keys()), ranking=ranking,
        scores=scores, winner=None)), raw


def with_raw(report, raw, **options):
    with patch.object(projection, "read_record", side_effect=lambda _, key: raw[key]), \
            patch.object(projection.l4_bundle, "answers", return_value=(ANSWERS, {})), \
            patch.object(l4_score, "_judge", synthetic_judge):
        return projection.project(report, raw=Path("합성-기록"), **options)


def add_ranked(report):
    """합성 CUDA와 기존 합성 PyTorch가 섞여도 서로의 정책 정보에 영향을 주지 않게 한다."""
    state = report["state"] = dict(STATE, onnx=True, suite="ranked")
    name = "cuda-ranked"
    report["runtimes"][name] = dict(RUNTIME, onnxruntime="합성")
    configs, tasks, _ = session.expected_tasks(Path("."), state, skip_selection=True,
                                               fallback=dict(state=state, finalists=FINALISTS))
    with patch.object(l4_score, "_judge", synthetic_judge):
        for key, t in tasks.items():
            if t["name"] != name:
                continue
            if t["kind"] == "transition" and not t["policy"].get("two_stage"):
                continue
            item = fake_record(t, configs[name], key)
            data = item["data"]
            for record in data.get("records", []):
                if record[1] == 200:
                    record[2] *= .1
            fn = session.transition if t["kind"] == "transition" else l4_score.score
            row = fn(t, data, ANSWERS, {})
            row["observed"] = {}
            if "batches" in data:
                row["batches"] = data["batches"]
            row.pop("ok_ms", None)
            report["scores"][key] = projection.normalized(row)
    report["missing"] = sorted(tasks.keys() - report["scores"].keys())
    report["checked"] = len(report["scores"])


class ProjectionTests(unittest.TestCase):
    def test_adaptive_lanes_and_separate_1000_image_checks(self):
        report, raw = fixture()
        with patch.object(l4_score, "_judge", synthetic_judge):
            for key, t in plan.isolated_tasks(plan.ADAPTIVE):
                item = fake_record(t, dict(rate_switch=True), key)
                data = item["data"]
                item["observed"] = dict(rate_switch=True)
                if "batches" in data:
                    lane = "fp32" if t.get("stage") == "low" else "fp16"
                    data["lanes"] = {lane: data["batches"]["1"]}
                else:
                    item["observed"]["precision"] = "fp32" if t.get("low_load") else "fp16"
                fn = session.transition if t["kind"] == "transition" else l4_score.score
                row = fn(t, data, ANSWERS, {})
                row["observed"] = item["observed"]
                if "batches" in data:
                    row["batches"] = data["batches"]
                row.pop("ok_ms", None)
                report["scores"][key] = projection.normalized(row)
                report["missing"].remove(key)
                raw[key + ".json.gz"] = item
        report["checked"] = len(report["scores"])
        out = with_raw(report, raw, replacements=(300,))
        candidate = out["candidates"]["adaptive8-b8-p0-q0"]
        checks = [out["validations"][k] for k in candidate["validation_keys"]]
        self.assertEqual([x["precision"] for x in checks], ["fp32", "fp32", "fp16", "fp16", "fp16"])
        self.assertEqual([x["batch"] for x in checks], [1, 2, 3, 4, 8])
        self.assertTrue(all(c["n"] == 1000 for c in checks))
        report["scores"]["final-adaptive8-b2"]["observed"]["precision"] = "fp16"
        with self.assertRaises(ValueError):
            projection.project(report)

    def test_engine_policy_and_split_isolation(self):
        report, _ = fixture()
        add_ranked(report)
        out = projection.project(report)
        split = "cuda-ranked-b4-p0-q1-split"
        plain = "cuda-ranked-b4-p0-q1"
        self.assertEqual(out["ranking"], [split, PID])
        self.assertIn("일치하는 연속 전환 없음", out["excluded"][plain])
        self.assertEqual(out["candidates"][split]["validation_keys"], ["final-cuda-ranked-b4"])
        self.assertEqual(out["validations"]["final-cuda-ranked-b4"]["precision"], "CUDA TF32 비활성")
        self.assertEqual(out["validations"]["final-pixels-b4"]["precision"], "fp16")
        self.assertTrue(all(ids == [split, PID] for ids in out["ranking_by_fault"].values()))

    def test_recovery_threshold_and_fault_midway(self):
        report, _ = fixture()
        early = projection.project(report, onset=0, exclude=10, replacements=(120,))
        late = projection.project(report, onset=270, exclude=10, replacements=(120,))
        first = early["candidates"][PID]["by_fault"]["3"]["reference"]
        last = late["candidates"][PID]["by_fault"]["3"]["reference"]
        self.assertEqual(first["last_bad_window_end_s"], 10)
        self.assertFalse(first["recovery_censored"])
        self.assertLess(last["stages"]["4"]["correct"], first["stages"]["4"]["correct"])
        self.assertEqual(last["stages"]["4"]["lost"], 0)
        self.assertEqual(first["points_excluding_latency"]["recovery"], 7.73)

    def test_ineligible_even_with_good_overall_http(self):
        report, _ = fixture()
        # 2초 표본의 HTTP 정확도는 95% 이상이지만 5단계의 비중이 커지면 자격을 잃는다.
        row = report["scores"]["http-pixels-b4-p1-q0-peak"]
        row.update(correct=689, wrong=61, accuracy=689/750, success_rate=689/1500)
        out = projection.project(report)
        self.assertIn(PID, out["candidates"])
        self.assertFalse(out["candidates"][PID]["all_gradable"])
        self.assertEqual(out["ranking"], [])

    def test_full_load_and_guard8(self):
        report, _ = fixture()
        out = projection.project(report)
        self.assertEqual(out["ranking"], [PID])
        self.assertFalse(out["source_complete"])
        self.assertEqual(out["raw_rechecked"], 0)
        self.assertEqual(out["scored_requests"], 2359500)
        self.assertEqual(out["guard8"]["workers"], 8)
        self.assertAlmostEqual(out["guard8"]["scored_usd"], (8*sf.GPU_HOURLY + sf.ALB_HOURLY)*29/60)
        self.assertAlmostEqual(out["guard8"]["idle_usd_per_min"], (2*sf.GPU_HOURLY + sf.ALB_HOURLY)/60)
        candidate = out["candidates"][PID]
        self.assertIn("peak", candidate["blocked_by"])
        self.assertEqual(candidate["observed"]["peak"]["http_503"], 750)
        self.assertEqual(candidate["observed"]["t-loss"]["sent"], 240)
        for stage, item in candidate["by_fault"].items():
            ref = item["reference"]
            self.assertEqual(item["gradable_cases"], 8)
            self.assertEqual(out["ranking_by_fault"][stage], [PID])
            self.assertEqual([r["sent"] for r in ref["stages"].values()], [500, 9000, 50000, 500000, 1800000])
            self.assertEqual(ref["correct"]+ref["wrong"]+ref["failed"], 2359500)
            self.assertLessEqual(item["bounds"]["low"], item["bounds"]["high"])
            self.assertGreater(ref["stages"][stage]["lost"], 0)
        self.assertEqual(candidate["by_fault"]["1"]["reference"]["stages"]["5"]["correct"], 900000)
        self.assertEqual(candidate["by_fault"]["5"]["reference"]["stages"]["5"]["correct"], 787500)
        self.assertGreater(candidate["by_fault"]["3"]["reference"]["stages"]["3"]["wrong"], 0)
        self.assertTrue(candidate["by_fault"]["5"]["reference"]["recovery_censored"])
        self.assertNotIn("winner", out)
        json.dumps(out, allow_nan=False)

    def test_raw_rejudgment_within_summary_bounds(self):
        report, raw = fixture()
        summary = projection.project(report)
        full = with_raw(report, raw)
        self.assertGreater(full["raw_rechecked"], 7)
        for stage in sf.LOAD:
            wide = summary["candidates"][PID]["by_fault"][stage]["reference"]
            exact = full["candidates"][PID]["by_fault"][stage]["reference"]
            self.assertEqual(exact["correct"], wide["correct"])
            self.assertLessEqual(wide["low"], exact["low"])
            self.assertGreaterEqual(wide["high"], exact["high"])
            for q in projection.PCTS:
                value, other = exact["latency_ms"][q]
                self.assertEqual(value, other)
                self.assertLessEqual(wide["latency_ms"][q][0], value)
                self.assertGreaterEqual(wide["latency_ms"][q][1], value)

    def test_drain_only_affects_sensitivity(self):
        report, raw = fixture()
        high = raw["http-pixels-b4-p1-q0-high.json.gz"]["data"]
        peak = raw["http-pixels-b4-p1-q0-peak.json.gz"]["data"]
        high["elapsed_s"], peak["elapsed_s"] = 12.1, 2.5
        data = with_raw(report, raw)["candidates"][PID]
        self.assertEqual(data["measured_elapsed_s"], {"high": 12.1, "peak": 2.5})
        first = data["by_fault"]["1"]
        self.assertEqual(first["cases"], 16)
        base = first["reference"]
        delayed = next(r for r in first["sensitivity"] if r["include_drain"] and r["continuous"]
                       and r["replace_s"] == 300 and not r["validation_guard"])
        self.assertFalse(base["include_drain"])
        self.assertLess(delayed["correct"], base["correct"])
        self.assertGreater(delayed["failed"], base["failed"])
        peak["elapsed_s"] = 2
        with self.assertRaises(ValueError):
            with_raw(report, raw)

    def test_raw_mismatch_rejected(self):
        for field in ("state", "runtime", "order", "latency", "count", "transition"):
            report, raw = fixture()
            item = raw["http-pixels-b4-p1-q0-low.json.gz"]
            if field == "state":
                raw["state.gz"] = dict(STATE, bundle="2"*64)
            elif field == "runtime":
                item["runtime"] = dict(device="다른 장치")
            elif field == "order":
                item["data"]["records"].reverse()
            elif field == "latency":
                item["data"]["records"][1][2] = 999
            elif field == "count":
                item["data"]["planned"] -= 1
            else:
                raw["transition-pixels.json.gz"]["data"]["records"][210][3] = "ok"
            with self.subTest(field=field), self.assertRaises(ValueError):
                with_raw(report, raw)

    def test_no_transition_borrowing_and_invalid_schedules(self):
        report, _ = fixture()
        k = "transition-pixels"
        report["scores"].pop(k)
        report["checked"] -= 1
        report["missing"] = sorted([k, *report["missing"]])
        out = projection.project(report)
        self.assertEqual(out["ranking"], [])
        self.assertIn("일치하는 연속 전환 없음", out["excluded"][PID])
        report, _ = fixture()
        report["scores"][k]["stages"][1]["policy"]["queue"] = 1
        with self.assertRaises(ValueError):
            projection.project(report)
        report, _ = fixture()
        report["scores"][k]["stages"][0]["offset"] = 0
        with self.assertRaises(ValueError):
            projection.project(report)
        report, _ = fixture()
        report["scores"][k]["stages"][0]["max_send_lag_ms"] = 1001
        with self.assertRaises(ValueError):
            projection.project(report)

    def test_latency_histogram_bounds(self):
        for count in (1, 2, 3, 17, 40, 210, 750):
            samples = [i*i/100 + 1 for i in range(count)]
            row = dict(correct=count, **l4_score._percentiles(samples))
            low, high = projection.histograms(row)
            exact, _ = projection.histograms(row, samples)
            for n in (0, 1, 17, 1667, 60000):
                for q in projection.PCTS:
                    values = [sf.percentiles_ms(projection.scaled(h, n)).get(q, 0) for h in (low, exact, high)]
                    self.assertEqual(values, sorted(values))
            self.assertEqual(sum(low.values()), count)
            self.assertEqual(sum(high.values()), count)
        self.assertEqual(projection.histograms({"correct": 0}), (Counter(), Counter()))
        with self.assertRaises(ValueError):
            projection.histograms(dict(correct=2, p50_ms=1, p95_ms=2, p99_ms=3))

    def test_direct_validation_guard_and_fp32_lanes(self):
        report, _ = fixture()
        validation = report["scores"]["final-pixels-b4"]
        validation.update(correct=970, wrong=30, accuracy=.97)
        row = projection.project(report)["candidates"][PID]["by_fault"]["1"]
        ref = row["reference"]
        guarded = next(r for r in row["sensitivity"] if r["validation_guard"] and r["continuous"]
                       and r["replace_s"] == 300)
        self.assertEqual(guarded["failed"], ref["failed"])
        self.assertLess(guarded["accuracy"], ref["accuracy"])
        self.assertAlmostEqual(guarded["accuracy"], .97, places=4)
        checks = {b: dict(correct=1000-b) for b in (1, 2, 3, 4, 8)}
        for role, expected in (("low", .998), ("t-loss", .996), ("high", .992)):
            p = projection.target(plan.ADAPTIVE, role, checks, dict(correct=5, judged=5), True)
            self.assertEqual(float(p), expected)

    def test_reject_foreign_or_inconsistent_report(self):
        for field in ("state", "complete", "count", "missing", "planned"):
            r, _ = fixture()
            if field == "state":
                r["state"]["mode"] = "rehearsal"
            elif field == "complete":
                r["complete"] = True
            elif field == "count":
                r["scores"]["final-pixels-b4"]["wrong"] += 1
            elif field == "missing":
                r["missing"].pop()
            else:
                r["scores"]["http-pixels-b4-p1-q0-peak"]["planned"] -= 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                projection.project(r)
        for opts in (dict(onset=300), dict(exclude=15), dict(replacements=(0,))):
            with self.assertRaises(ValueError):
                projection.project({}, **opts)


if __name__ == "__main__":
    unittest.main()
