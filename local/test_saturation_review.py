"""합성 HTTP 원본으로 구간 경계, 요청 순서, 실행 증거와 포화 처리량을 확인한다."""
from collections import Counter
from copy import deepcopy
import gzip
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import l4_peaks
import peak_policy
import saturation_review as review


XY = [[0, 0]] * 133
XYZ = [[0, 0, 0]] * 133
ANSWERS = [dict(k2=XY, k3=XYZ)] * 1000
TOLERANCE = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25.)


def _sample(stage="high", *, suffix="main", arrivals=False):
    task = l4_peaks.tasks()[f"http-peak-off-{suffix}-{stage}"]
    rate = task["rps"]
    n = rate * task["seconds"]
    records = [[(task["offset"] + i) % len(ANSWERS), 503, 1.234, None, None] for i in range(n)]
    trace = [0] * n
    for i, ms in ((0, 25), (1, 20), (2, 2), (3, 2), (n - 2, 20), (n - 1, 3)):
        records[i][1:] = [200, ms, XY, XYZ]
        trace[i] = 4 if i < 4 else 2
    records[1][3] = [[3.51, 0]] * 133
    records[2][3:] = [None, None]
    data = dict(sent=n, planned=n, records=records, status_codes={"200": 6, "503": n - 6},
                schedule_ok=True, expired=False, max_send_lag_ms=4., request_batches=trace,
                elapsed_s=10.03, batches={"2": 1, "4": 1}, ready_s=.2, admission_ms=0)
    if arrivals:
        data["arrival_us"] = [round(i * review.SECOND / rate + row[2] * 1000) for i, row in enumerate(records)]
        data["arrival_us"][-1] += 4000
    return task, data


def _summary(task, data):
    return review.summarize(task, data, ANSWERS, TOLERANCE)


def _evidence(state, suffix):
    task, data = _sample(suffix=suffix)
    placement, replays = {}, {}
    for precision, sizes in (("fp16", [1, 2, 3, 4]), ("fp32", [1])):
        fast = precision == "fp16"
        placement[precision] = dict(direct=True, batch_pixels=True, half=fast, folded=2,
                                    converted_bytes=32 if fast else 0,
                                    signals=list(peak_policy.SIGNALS) if fast else [],
                                    captured_batches=dict(det=sizes, pose=sizes))
        for stage in ("det", "pose"):
            replays[precision + "-" + stage] = {str(n): data["batches"].get(str(n), 0) for n in sizes}
    execution = dict(rule="off", images=6, completed=6, failures=0, selected=0, recomputed=0,
                     graph_replays=replays, batches=data["batches"])
    runtime = dict(device="NVIDIA L4", torch="2.1.2+cu121", cuda="12.1", tf32_override="0",
                   architecture="x86_64", cudnn=8902)
    return dict(state=state, task=task, key=f"http-peak-off-{suffix}-high",
                config=l4_peaks.configurations()["peak-off"], data=data, runtime=runtime,
                observed=dict(execution=execution, placement=placement, startup_s=1., peak_allocated_mib=128.))


class SaturationTests(unittest.TestCase):
    def test_legacy_bounds_and_official_judgement(self):
        task, data = _sample()
        row = _summary(task, data)
        original = review.scorer.score(task, data, ANSWERS, TOLERANCE)
        for key in ("correct", "wrong", "bad_format", "failed", "judged", "http_503", "p50_ms", "p95_ms",
                    "p99_ms", "success_rate", "accuracy"):
            self.assertEqual(row[key], original[key])
        self.assertEqual((row["http_200"], row["wrong"], row["bad_format"], row["failed"]), (6, 2, 1, 2084))
        self.assertEqual((row["p50_ms"], row["p95_ms"], row["p99_ms"], row["http_503_p95_ms"]),
                         (3, 25, 25, 1.234))
        self.assertEqual((row["batch_count"], row["mean_batch"], row["batch_fill"]), (2, 3, .75))
        self.assertEqual(row["full_batch_fraction"], .5)
        self.assertEqual(row["by_batch"]["2"], dict(traced=2, correct=2, wrong=0))
        self.assertEqual(row["correct_per_send_s"], .4)
        self.assertAlmostEqual(row["correct_per_elapsed_s"], 4 / 10.03)
        self.assertAlmostEqual(row["http_200_per_elapsed_s"], 6 / 10.03)
        self.assertEqual(row["timing"], "scheduled_bounds")
        self.assertEqual(row["correct_in_window"], dict(min=2, max=3))
        self.assertEqual(row["correct_after_window"], dict(min=1, max=2))
        self.assertEqual(row["correct_in_window_per_s"], dict(min=.2, max=.3))

    def test_actual_arrivals_out_of_order_and_conservative_microsecond_boundary(self):
        task, data = _sample(arrivals=True)
        self.assertGreater(data["arrival_us"][0], data["arrival_us"][3])
        row = _summary(task, data)
        self.assertEqual(row["timing"], "arrival_us")
        self.assertEqual(row["correct_in_window"], dict(min=2, max=2))
        self.assertEqual(row["correct_after_window"], dict(min=2, max=2))
        self.assertEqual(row["http_200_in_window_per_s"], dict(min=.4, max=.4))
        for delta, expected in ((-2, (3, 3)), (-1, (2, 3)), (0, (2, 3)), (1, (2, 3)), (2, (2, 2))):
            with self.subTest(delta=delta):
                target = round((data["sent"] - 1) * review.SECOND / task["rps"])
                data["arrival_us"][-1] = 10 * review.SECOND + delta
                data["records"][-1][2] = (data["arrival_us"][-1] - target - 4000) / 1000
                result = _summary(task, data)
                self.assertEqual(result["correct_in_window"], dict(min=expected[0], max=expected[1]))

    def test_flow_stage_timings_agree_with_arrival_trace(self):
        from flow_stats import Observer
        import l4_flow_report as flow

        task = flow.suite.tasks()["http-flow-four-split-high"]
        _, data = _sample(arrivals=True)
        observer = Observer()
        for stage, steps in flow.STEPS.items():
            def execute(batch, mark):
                for step in steps:
                    mark(step)
                return batch

            forward = observer.wrap(execute, stage)
            for n in (4, 2):
                forward([None] * n)
        for _ in range(6):
            observer.on_timing(200, dict(read=.1, decode=.2, queue=.5, detector_wait=.1,
                                         inference_wait=.3, response=.2))
        data["step_times"] = observer.summary()
        flow.check_times(task, data)
        self.assertEqual(_summary(task, data)["correct_after_window"], dict(min=2, max=2))
        data["arrival_us"][-1] -= 500
        with self.assertRaises(ValueError):
            flow.check_times(task, data)
        with self.assertRaises(ValueError):
            _summary(task, data)

    def test_peak_without_request_trace_timeout_and_empty_quantiles(self):
        task, data = _sample("peak")
        del data["request_batches"]
        data["records"][4][1:3] = [0, 10000.25]
        data["records"][5][1:3] = [504, .5]
        data["status_codes"] = dict(Counter(row[1] for row in data["records"]))
        row = _summary(task, data)
        self.assertEqual((row["sent"], row["timeouts"], row["transport_errors"], row["http_504"]),
                         (7500, 2, 1, 1))
        self.assertIsNone(row["by_batch"])
        self.assertEqual(row["correct_after_window"], dict(min=2, max=2))
        for record in data["records"]:
            record[1:] = [503, 1., None, None]
        data.update(batches={}, status_codes={"503": data["sent"]})
        rejected = _summary(task, data)
        self.assertIsNone(rejected["p95_ms"])
        self.assertIsNone(rejected["accuracy"])
        self.assertIsNone(rejected["batch_fill"])
        self.assertEqual(rejected["correct_in_window"], dict(min=0, max=0))

    def test_bounds_cover_unrounded_client_finish_times(self):
        rng = random.Random(733)
        for stage in ("high", "peak"):
            task, data = _sample(stage)
            rate = task["rps"]
            sent, finished = [], []
            for i, row in enumerate(data["records"]):
                target = i / rate
                actual = max(target + rng.uniform(0., .005), sent[-1] if sent else 0.)
                sent.append(actual)
                # 긴 지연과 10초 경계를 오가는 응답을 섞고 실제 측정기처럼 반올림한다.
                done = actual + rng.uniform(.001, .35)
                if i % 23 == 0:
                    done = max(actual, 10. + rng.uniform(-.000003, .000003))
                finished.append(done)
                row[2] = round((done - actual) * 1000, 3)
            data["max_send_lag_ms"] = round(max(t - i / rate for i, t in enumerate(sent)) * 1000, 3)
            data["elapsed_s"] = round(max(10., max(finished)), 6)
            for traced in (False, True):
                if traced:
                    data["arrival_us"] = [round(t * 1e6) for t in finished]
                intervals = list(review._arrivals(data, rate, 10))
                self.assertEqual(len(intervals), len(finished))
                self.assertTrue(all(low <= (t <= 10.) <= high
                                    for (low, high), t in zip(intervals, finished, strict=True)))

    def test_tampered_counts_timing_order_and_trace_are_rejected(self):
        task, base = _sample(arrivals=True)
        for *path, value in [
                ("records", 0, 0, 42), ("records", 2, 2, float("nan")), ("records", 1, 2, 10001.),
                ("records", 10, 3, XY), ("records", 1, 4, None), ("records", 2, 1, False),
                ("sent", 2000), ("planned", 2090.), ("status_codes", "200", 7), ("status_codes", "503", False),
                ("schedule_ok", False), ("expired", True), ("elapsed_s", 10.), ("max_send_lag_ms", 5.),
                ("arrival_us", 3, 0), ("arrival_us", 2, True), ("arrival_us", -1, 10001100),
                ("arrival_us", [1]), ("arrival_us", None), ("request_batches", 0, 0),
                ("request_batches", 6, 4), ("request_batches", 0, 2), ("batches", "2", True)]:
            with self.subTest(path=path):
                data = deepcopy(base)
                node = data
                for item in path[:-1]:
                    node = node[item]
                node[path[-1]] = value
                with self.assertRaises(ValueError):
                    _summary(task, data)
        del base["arrival_us"]
        base["elapsed_s"] = 10.
        with self.assertRaises(ValueError):
            _summary(task, base)

    def test_collect_validates_peak_graphs_pairs_main_and_drops_request_data(self):
        manifest = dict(suite="peaks", count=1000, onnx=False, seed=233, files={})
        state = l4_peaks.identity(manifest, False)
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(review.bundle, "verify", return_value=manifest),
              patch.object(review.bundle, "answers", return_value=(ANSWERS, TOLERANCE))):
            folder = Path(tmp)
            review.sweep.save(folder / "state.gz", state)
            for suffix in ("main", "short"):
                packet = _evidence(state, suffix)
                if suffix == "short":
                    packet["data"]["records"][1][3] = XY
                path = folder / (packet["key"] + ".json.gz")
                review.sweep.save(path, packet)
            with self.assertRaises(ValueError):
                review.collect(folder, folder)
            result = review.collect(folder, folder, partial=True)
            self.assertEqual((result["complete"], result["checked"]), (False, 2))
            comparison, = result["comparisons"]
            self.assertEqual(comparison["suffix"], "short")
            self.assertEqual((comparison["delta"]["correct"], comparison["delta"]["wrong"]), (1, -1))
            difference = comparison["delta"]["correct_in_window_per_s"]
            self.assertEqual(difference, dict(min=0., max=.2))
            encoded = json.dumps(result, allow_nan=False)
            for key in ("records", "request_batches", "keypoints", "offset", "3.51"):
                self.assertNotIn(key, encoded)
            packet["observed"]["placement"]["fp16"]["converted_bytes"] = 33
            review.sweep.save(path, packet)
            with self.assertRaises(ValueError):
                review.collect(folder, folder, partial=True)
            isolated = review.collect(folder, folder, partial=True, by_engine=True)
            self.assertEqual(isolated["comparisons"], [])
            self.assertEqual(len(isolated["placements"]["peak-off"]), 2)
            self.assertEqual(len(isolated["rows"]), 2)
            packet["observed"]["execution"]["graph_replays"]["fp16-pose"]["4"] = 2
            review.sweep.save(path, packet)
            with self.assertRaises(ValueError):
                review.collect(folder, folder, partial=True, by_engine=True)
            with self.assertRaises(ValueError):
                review.collect(folder, folder, partial=True)
            for content in (b"corrupt", gzip.compress(b'{"key":"a","key":"b"}')):
                path.write_bytes(content)
                with self.assertRaises(ValueError):
                    review.collect(folder, folder, partial=True)


if __name__ == "__main__":
    unittest.main()
