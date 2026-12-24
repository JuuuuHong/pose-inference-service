"""디스크와 GPU 없이 T8 계측 형식과 로컬 채점기를 통과하는 합성 부하를 대조한다."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import flow_review as review


MANIFEST = dict(suite="flow", onnx=True, count=1000)
STATE = review.suite.identity(MANIFEST, False)
TASKS = review.suite.tasks()
XY = [[0, 0]] * 133
XYZ = [[0, 0, 0]] * 133
ANSWERS = [dict(k2=XY, k3=XYZ)] * 1000
TOL = dict(keypoints_2d_px=1, keypoints_3d_mm=1)
MAIN = "http-flow-four-main-high"
SPLIT = "http-flow-four-split-high"


def stat(count, ms):
    return dict(count=count, sum_ms=count * ms, mean_ms=ms, p50_ms=ms, p95_ms=ms, p99_ms=ms, max_ms=ms)


def record(key, data, engine):
    task = TASKS[key]
    return dict(key=key, task=task, state=STATE, config=review.suite.configurations()[task["name"]],
                runtime=dict(device="NVIDIA L4"), observed=dict(placement=dict(fast=engine)), data=data)


def http(key=SPLIT, sizes=(1, 2), *, wrong=0, lost=0, engine="mock"):
    task = TASKS[key]
    split = task["policy"]["two_stage"]
    trace = [n for n in sizes for _ in range(n)]
    records, arrivals, t = [], [], 0
    for section in review.report.projection.sections(task):
        for i in range(section["seconds"] * section["rps"]):
            index = len(records)
            status = 503 if index >= len(trace) else 0 if index < lost else 200
            latency = 1 if status != 200 else 70 if index < wrong + lost else 50
            xy = XY if latency == 50 else [[5, 0]] * 133
            points = (xy, XYZ) if status == 200 else (None, None)
            records.append([(task["offset"] + index) % 1000, status, latency, *points])
            arrivals.append(round(1e6 * (t + i / section["rps"]) + latency * 1000))
        t += section["seconds"]
    count, ok = len(records), len(trace) - lost
    timing = dict(read=1, decode=2, queue=3, inference_wait=35, response=1)
    if split:
        timing.update(detector_wait=15)
    responses = {"200": dict(count=ok, operations={k: stat(ok, ms) for k, ms in timing.items()})} if ok else {}
    batches = {str(n): c for n, c in Counter(sizes).items()}
    models = {}
    for worker in (("det", "pose") if split else ("model",)):
        models[worker] = {}
        for n, c in Counter(sizes).items():
            ms = dict(tail=1)
            if worker != "pose":
                ms.update(det_prepare=0, det_forward=2*n, pick_boxes=0)
            if worker != "det":
                ms.update(pose_prepare=0, pose_forward=4*n, coordinates=0)
            ms["total"] = sum(ms.values())
            ops = {op: stat(c, v) for op, v in ms.items()}
            models[worker][str(n)] = dict(count=c, images=n*c, failed=0, operations=ops)
    data = dict(elapsed_s=max(t, max(arrivals)/1e6), sent=count, planned=count, ready_s=.001, records=records,
                max_send_lag_ms=0, schedule_ok=True, expired=False, arrival_us=arrivals, batches=batches,
                request_batches=trace + [0] * (count-len(trace)), step_times=dict(http=responses, model=models))
    return record(key, data, engine)


def collect(*records, partial=True):
    # 모의 파일을 실제 수집기에서 검사한다. 장치 및 엔진 빌드 증빙만 스텁으로 대체한다.
    raw = {"state.gz": STATE, **{r["key"] + ".json.gz": r for r in records}}
    folder = Path("memory")
    files = [folder / name for name in raw if name.endswith(".json.gz")]
    with (patch.object(review.report.bundle, "verify", return_value=MANIFEST),
          patch.object(review.report.bundle, "answers", return_value=(ANSWERS, TOL)),
          patch.object(review.report.sweep, "read", side_effect=lambda p: deepcopy(raw[p.name])),
          patch.object(Path, "glob", return_value=files),
          patch.object(Path, "is_file", lambda p: p.name in raw),
          patch.object(Path, "is_symlink", return_value=False),
          patch.object(review.evidence.kernels, "check_builder"),
          patch.object(review.evidence.refine, "check_evidence")):
        return review.collect(Path("pilot"), folder, partial=partial)


class FlowTests(unittest.TestCase):
    def test_weighted_work_and_latency_are_distinct(self):
        result = collect(http(wrong=1))
        self.assertEqual(result["verified"]["checked"], 1)
        self.assertFalse(result["verified"]["complete"])
        self.assertEqual(len(result["verified"]["missing"]), len(TASKS)-1)
        flow = result["flows"][SPLIT]
        self.assertEqual(flow["counts"]["correct"], 2)
        self.assertEqual(flow["counts"]["wrong"], 1)
        self.assertEqual(flow["counts"]["http_503"], 2087)
        self.assertEqual(flow["batches"]["fill"], 3/8)
        w, lat = flow["workers"], flow["latency"]
        self.assertEqual(w["stage_ms"], dict(det=8, pose=14))
        self.assertEqual(w["work_ms"], 22)
        self.assertEqual(w["stage_share"]["det"], 8/22)
        self.assertEqual(w["op_ms"]["pose_forward"], 12)
        self.assertEqual(w["stage_ms_per_image_by_size"]["2"], dict(det=2.5, pose=4.5))
        self.assertEqual(w["overlap_ms"], dict(lower=0, upper=8, all_matched=True))
        self.assertEqual(w["ceiling"]["without_det"]["vs_ideal_x"], 1)
        self.assertEqual(w["ceiling"]["without_pose"]["images_per_s"], 375)
        self.assertTrue(w["ceiling"]["ideal"]["covers_offered"])
        self.assertEqual(lat["worker_wait_mean_ms"], dict(det=13/3, pose=23/3))
        self.assertEqual(lat["server_mean_ms"], 42)
        self.assertEqual(lat["client_200"]["mean_ms"], 170/3)
        self.assertAlmostEqual(lat["unobserved_mean_ms"], 170/3-42)
        self.assertEqual(lat["inference_gap_mean_ms"], 23)
        self.assertAlmostEqual(lat["det_gap_mean_ms"], 15-13/3)
        self.assertEqual(flow["sections"][0]["p95_ms"], 50)
        self.assertNotIn("records", json.dumps(result, allow_nan=False))
        self.assertIn("검출/관절", "\n".join(review.brief(result)))

    def test_serial_tail_and_effects(self):
        result = collect(http(MAIN, (1, 1)), http(wrong=1))
        w = result["flows"][MAIN]["workers"]
        self.assertEqual(w["stage_ms"], dict(det=4, pose=8, tail=2))
        self.assertEqual(w["overlap_ms"]["upper"], 0)
        self.assertEqual(w["ceiling"]["without_pose"]["images_per_s"], 2000/6)
        self.assertEqual(w["ceiling"]["without_det"]["vs_ideal_x"], 14/10)
        delta = result["effects"][SPLIT]
        self.assertEqual(delta["before"], MAIN)
        self.assertEqual(delta["delta_fill"], 1/8)
        self.assertEqual([delta["delta_counts"][k] for k in ("judged", "wrong", "correct", "failed")], [1, 1, 0, -1])
        changed = collect(http(MAIN), http(engine="other"))
        self.assertIn("skipped", changed["effects"][SPLIT])

    def test_direct_and_transition(self):
        key = "transition-flow-four-split"
        direct = record("final-flow-four-b4", dict(predictions=[(XY, XYZ)] * 1000,
                                                   model_ms=[20] * 250, decode_ms=[4] * 250), "mock")
        result = collect(direct, http(key, (4,) * 165))
        d = result["direct"][direct["key"]]
        self.assertEqual((d["correct"], d["model_ms_per_image"], d["decode_ms_per_image"]), (1000, 5, 1))
        flow = result["flows"][key]
        self.assertEqual(flow["offered_rps"], 22)
        self.assertEqual([p["correct"] for p in flow["sections"]], [210, 240, 210])
        self.assertEqual(flow["batches"]["full_image_fraction"], 1)
        self.assertEqual(flow["work_minus_direct_ms_per_image"], 1.5)
        self.assertIn("before", "\n".join(review.brief(result)))

    def test_overlap_and_missing_responses(self):
        key = "http-flow-four-split-peak"
        flow = collect(http(key, (4,) * 500))["flows"][key]
        w = flow["workers"]
        self.assertAlmostEqual(w["overlap_ms"]["lower"], 2999.999)
        self.assertEqual(w["overlap_ms"]["upper"], 4500)
        self.assertFalse(w["ceiling"]["without_pose"]["covers_offered"])
        one = collect(http(sizes=(4,)))["flows"][SPLIT]
        self.assertEqual(one["workers"]["overlap_ms"]["upper"], 0)
        lost = collect(http(lost=1))["flows"][SPLIT]
        self.assertFalse(lost["workers"]["overlap_ms"]["all_matched"])
        self.assertNotIn("worker_wait_mean_ms", lost["latency"])
        self.assertEqual(lost["counts"]["transport_errors"], 1)
        self.assertIsNone(collect(http(lost=3))["flows"][SPLIT]["latency"])

    def test_every_profile_and_policy(self):
        keys = [k for k, t in TASKS.items() if t.get("stage") == "low"]
        result = collect(*(http(k, sizes=(1, 1, 1, 1)) for k in keys))
        self.assertEqual(len(result["flows"]), 18)
        self.assertEqual(len(result["effects"]), 13)
        for k, change in result["effects"].items():
            before = "main" if "-split-" in k else "split"
            self.assertEqual(result["flows"][change["before"]]["policy"], before)
            self.assertEqual(change["delta_correct_rps"], 0)
        self.assertEqual(result["flows"]["http-flow-large-buffer-low"]["batches"]["fill"], 1/16)

    def test_timing_hierarchy(self):
        for op, ms in (("read", 100), ("detector_wait", 36), ("detector_wait", 1)):
            with self.subTest(op=op, ms=ms):
                bad = http()
                bad["data"]["step_times"]["http"]["200"]["operations"][op] = stat(3, ms)
                with self.assertRaisesRegex(ValueError, "깁니다"):
                    collect(bad)

    def test_invalid_evidence_never_reported(self):
        with self.assertRaises(ValueError):
            collect(http(), partial=False)
        bad = http()
        bad["data"]["step_times"]["model"]["det"]["1"]["operations"]["total"]["mean_ms"] += 1
        with self.assertRaises(ValueError):
            collect(bad)
        bad = http()
        bad["data"]["records"][0][0] += 1
        with self.assertRaises(ValueError):
            collect(bad)
        with self.assertRaisesRegex(ValueError, "워커 실행"):
            collect(http("http-flow-four-split-peak", (4,) * 650))


if __name__ == "__main__":
    unittest.main()
