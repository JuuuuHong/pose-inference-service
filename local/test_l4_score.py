"""L4 집계와 후보 정렬을 연습 사진이나 GPU 없이 검사한다."""
import json
import math
import sys
import unittest
from pathlib import Path

if __package__:
    from . import l4_plan as plan
    from .l4_score import rank, score
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import l4_plan as plan
    from l4_score import rank, score


XY = [[0., 0.]] * 133
XYZ = [[0., 0., 0.]] * 133
ANSWERS = [dict(k2=XY, k3=XYZ)] * plan.COUNT
TOL = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25.)
TASKS = dict(plan.tasks("pixels", 3))
VALIDATION = TASKS["final-pixels-b3"]
LOW = TASKS["http-pixels-b3-p0-q1-low"]


def direct(task):
    count = task["n"]
    batches = math.ceil(count / task["batch"])
    return dict(predictions=[[XY, XYZ]] * count, model_ms=[12.] * batches, decode_ms=[2.] * batches)


def http(task, records):
    data = dict(records=records, planned=int(task["rps"] * task["seconds"]), sent=len(records),
                schedule_ok=True, batches={}, ignored=float("nan"))
    return score(task, data, ANSWERS, TOL)


class ScoreTests(unittest.TestCase):
    def test_http_and_transition_have_disjoint_initial_samples(self):
        expected = dict(low=0, normal=2, loss=44, **{"return": 92}, high=134, peak=237, transition=340)
        self.assertEqual(plan.offsets(), expected)
        for name, size in (("pixels", 4), (plan.ADAPTIVE, 8), *((key, 4) for key in plan.ORT)):
            selected = next(plan.policies(name, size))
            covered = []
            for key, task in plan.tasks(name, size):
                if task["kind"] == "http" and task["policy"] == selected:
                    count = min(task["rps"] * task["seconds"], 103)
                elif task["kind"] == "transition" and (name == "pixels" or task["policy"] == selected):
                    count = sum(rate * sec for rate, sec in plan.TRANSITION)
                else:
                    continue
                self.assertEqual(task["offset"], expected[task.get("stage", "transition")])
                covered.extend(range(task["offset"], task["offset"] + count))
            self.assertEqual(sorted(covered), list(range(plan.COUNT)))

    def test_trt_uses_its_own_transition_and_requires_perfect_http(self):
        results = {}
        policy = next(plan.policies("trt-fp16", 4))
        for key, task in plan.tasks("trt-fp16", 4):
            if task["kind"] == "validation":
                results[key] = score(task, direct(task), ANSWERS, TOL)
            if task.get("policy") != policy or task["kind"] != "http":
                continue
            n = task["rps"] * task["seconds"]
            results[key] = http(task, [[(task["offset"] + i) % plan.COUNT, 200, 5, XY, XYZ] for i in range(n)])
        self.assertEqual(rank(results)[0]["blocked_by"], ["transition-missing"])
        stages = [dict(stage=k, planned=n, correct=n, schedule_ok=True)
                  for k, n in (("before", 210), ("loss", 240), ("return", 210))]
        results["extra"] = dict(kind="transition", name="trt-fp16", batch=4, policy=policy, stages=stages)
        self.assertEqual(rank(results)[0]["blocked_by"], [])
        stages[1]["correct"] -= 1
        self.assertEqual(rank(results)[0]["blocked_by"], ["transition-loss"])
        results["extra"]["policy"] = dict(policy, backend="cuda")
        self.assertEqual(rank(results)[0]["blocked_by"], ["transition-missing"])

    def test_partial_validation_and_deadline(self):
        data = direct(VALIDATION)
        data["model_ms"][-1] = 9999
        data["predictions"][0] = [XY, [[0., 0., .026]] * 133]
        data["predictions"][1] = [[[4., 0.]] * 133, XYZ]
        data["predictions"][2] = [[[float("nan"), 0.]] * 133, XYZ]
        result = score(VALIDATION, data, ANSWERS, TOL)
        self.assertEqual((result["correct"], result["wrong"], result["bad_format"]), (997, 3, 1))
        self.assertEqual(result["accuracy"], .997)
        self.assertEqual((result["partial_images"], result["timeouts"]), (1, 1))
        self.assertNotIn("predictions", result)
        json.dumps(result, allow_nan=False)

    def test_screen_rejects_invalid_counts_and_time(self):
        _, task = next(plan.screening("direct"))
        data = direct(task)
        self.assertEqual(score(task, data, ANSWERS, TOL)["correct"], 24)
        for key in ("predictions", "model_ms", "decode_ms"):
            with self.assertRaises(ValueError):
                score(task, {**data, key: data[key][:-1]}, ANSWERS, TOL)
        data["model_ms"][0] = float("inf")
        with self.assertRaises(ValueError):
            score(task, data, ANSWERS, TOL)

    def test_http_errors_do_not_inflate_accuracy_or_latency(self):
        result = http(dict(LOW, seconds=7, offset=999), [
            [999, 200, 10000, XY, XYZ], [0, 200, 1, None, None],
            [1, 200, 10000.01, XY, XYZ], [2, 503, 1, None, None],
            [3, 504, 9500, None, None], [4, 0, 5, None, None],
            [5, 200, 30, XY, [[0., 0., float("inf")]] * 133]])
        self.assertEqual((result["correct"], result["wrong"], result["failed"]), (1, 2, 4))
        self.assertEqual((result["http_503"], result["http_504"], result["timeouts"]), (1, 1, 2))
        self.assertEqual(result["accuracy"], 1 / 3)
        self.assertEqual(result["success_rate"], 1 / 7)
        self.assertEqual([result[f"p{p}_ms"] for p in (50, 95, 99)], [10000] * 3)
        self.assertNotIn("records", result)
        json.dumps(result, allow_nan=False)

    def test_http_schedule_and_indices(self):
        task = dict(LOW, seconds=3)
        records = [[i, 503, 1, None, None] for i in range(3)]
        self.assertIsNone(http(task, records)["accuracy"])
        self.assertFalse(http(task, records[:-1])["schedule_ok"])
        for changed in (dict(schedule_ok=False), dict(sent=2), dict(planned=4),
                        dict(max_send_lag_ms=1000.1), dict(expired=True)):
            data = dict(records=records, schedule_ok=True, sent=3, planned=3)
            self.assertFalse(score(task, {**data, **changed}, ANSWERS, TOL)["schedule_ok"])
        with self.assertRaises(ValueError):
            http(LOW, records[::-1])
        with self.assertRaises(ValueError):
            http(LOW, [[0, 200, -1, XY, XYZ]])

    def test_rank_requires_matching_validation_and_all_stages(self):
        validation = score(VALIDATION, direct(VALIDATION), ANSWERS, TOL)
        scores = {"validation": validation}
        for key, task in TASKS.items():
            if task["kind"] != "http" or task["policy"]["prefetch"]:
                continue
            n = int(task["rps"] * task["seconds"])
            records = [[(task["offset"] + i) % plan.COUNT, 503, 1, None, None] for i in range(n)]
            # 두 후보의 평상시 성공률이 같으면 정답 지연으로 정렬한다.
            if task["stage"] != "loss" or task["policy"]["queue"]:
                records[0] = [task["offset"], 200, 50 + task["policy"]["queue"], XY, XYZ]
            scores[key] = http(task, records)
        rows = rank(scores)
        self.assertEqual([r["policy"]["queue"] for r in rows], [0, 1])
        self.assertEqual(rows[0]["loss_success_rate"], 0)
        self.assertEqual(rows[0]["success_rate"], rows[1]["success_rate"])
        json.dumps(rows, allow_nan=False)
        for changed in (dict(batch=4), dict(name="direct"), dict(n=999),
                        dict(accuracy=.94999), dict(timeouts=1)):
            self.assertEqual(rank({**scores, "validation": dict(validation, **changed)}), [])
        key = "http-pixels-b3-p0-q0-low"
        stage = scores.pop(key)
        self.assertEqual(len(rank(scores)), 1)
        for changed in (dict(schedule_ok=False), dict(judged=2), dict(offset=7)):
            self.assertEqual(len(rank({**scores, key: dict(stage, **changed)})), 1)
        scores[key] = http(TASKS[key], [[i, 200, 200, XY, XYZ] for i in range(plan.SECONDS)])
        self.assertEqual(rank(scores)[0]["policy"]["queue"], 0)

    def test_peak_rejections_block_even_perfect_judged_accuracy(self):
        scores = {"validation": score(VALIDATION, direct(VALIDATION), ANSWERS, TOL)}
        for key, task in TASKS.items():
            if task.get("policy") != LOW["policy"]:
                continue
            n = int(task["rps"] * task["seconds"])
            # 응답한 61건을 모두 맞혔다고 가정해도 1,439건의 실패가 남는다.
            records = [[(task["offset"] + i) % plan.COUNT, 503, 1, None, None]
                       if task["stage"] == "peak" and i >= 61
                       else [(task["offset"] + i) % plan.COUNT, 200, 10, XY, XYZ] for i in range(n)]
            scores[key] = http(task, records)
        row, = rank(scores)
        peak = row["stages"]["peak"]
        self.assertEqual(row["accuracy"], 1.)
        self.assertEqual((peak["sent"], peak["correct"], peak["failed"], peak["http_503"]),
                         (1500, 61, 1439, 1439))
        self.assertEqual(peak["success_rate"], 61 / 1500)
        self.assertEqual(row["blocked_by"], ["peak", "transition-missing"])

    def test_wrong_timeout_and_transition_only_block_affected_settings(self):
        scores = {"validation": score(VALIDATION, direct(VALIDATION), ANSWERS, TOL)}
        for key, task in TASKS.items():
            if task.get("policy") != LOW["policy"]:
                continue
            n = int(task["rps"] * task["seconds"])
            records = [[(task["offset"] + i) % plan.COUNT, 200, 10, XY, XYZ] for i in range(n)]
            if task["stage"] == "low":
                records[0][3] = None
            if task["stage"] == "loss":
                records[0][2] = 10001
            scores[key] = http(task, records)
        scores["validation"].update(accuracy=.999, correct=999, wrong=1)
        scores["small"] = dict(kind="screen", name="pixels", batch=1, wrong=1, timeouts=0)
        scores["large"] = dict(kind="screen", name="pixels", batch=8, wrong=0, timeouts=1)
        transition = dict(LOW, kind="transition", stages=[dict(
            stage="return", schedule_ok=True, correct=209, planned=210)])
        scores["transition"] = transition
        row, = rank(scores)
        self.assertCountEqual(row["blocked_by"], ["validation", "screen-b1", "low", "loss",
                                                  "transition-missing", "transition-return"])
        transition["policy"] = dict(LOW["policy"], queue=0)
        self.assertNotIn("transition-return", rank(scores)[0]["blocked_by"])


if __name__ == "__main__":
    unittest.main()
