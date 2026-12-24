"""짧은 합성 기록으로 발송 순서, 무효와 실패의 구분, 실제 판정기와의 연동을 확인한다."""
import asyncio
from collections import Counter
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

if __package__:
    from . import l4_continuous_report as judge, sustained_http as bench, sustained_review as review
else:
    import l4_continuous_report as judge
    import sustained_http as bench
    import sustained_review as review


TOLERANCE = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25.)
ANSWERS = [dict(k2=[[n * 10, -10]] * 133, k3=[[0, 1, -2]] * 133) for n in range(3)]
POLICY = dict(batch=4, queue=1, prefetch=False, two_stage=False, overload_wait_ms=0, admission_ms=0)
STATE = dict(mode="mock", policy=POLICY, seed=233)
STAGES = (("warmup", 10, 8, False), ("1", 10, 16, True), ("2", 10, 24, True), ("3", 10, 8, True),
          ("4", 10, 16, True), ("5", 10, 8, True), ("idle", 20, 16, False))


def fixture(folder, stages=STAGES, *, interval=10, worker=0, changes=None):
    plan = bench.describe(worker, stages)
    count, number = 0, 0
    codes = Counter()
    for stage in bench.segments(worker, stages):
        targets = list(stage.targets())
        for t in range(0, stage.seconds, interval):
            stop = min(t + interval, stage.seconds)
            records = []
            for _, _, second in targets:
                if not t <= second < stop:
                    continue
                i = count % len(ANSWERS)
                expected = ANSWERS[i]
                status, ms, xy, xyz = 200, count + 10., expected["k2"], expected["k3"]
                if changes and count in changes:
                    status, ms, xy, xyz = changes[count]
                codes[str(status)] += 1
                records.append([i, status, ms, xy, xyz, count / 100])
                count += 1
            save(folder / f"part-{number:04d}.json.gz",
                 dict(state=STATE, part=number, stage=stage.name, start_s=stage.start + t, seconds=stop - t,
                      records=records))
            number += 1
    return dict(ready_s=1, elapsed_s=plan["seconds"], batches={"1": count} if count else {},
                planned=plan["planned"], sent=count, expired=False, schedule_ok=True, status_codes=dict(codes),
                max_send_lag_ms=max(0, count - 1) / 100, parts=number, peak_inflight=1, max_inflight=256)


def save(path, obj):
    path.write_bytes(gzip.compress(json.dumps(obj).encode(), mtime=0))


class ContinuousReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.summary = fixture(self.folder)

    def collect(self, **kwargs):
        kwargs.setdefault("stages", STAGES)
        return judge.collect(self.folder, STATE, self.summary, ANSWERS, TOLERANCE, **kwargs)

    def test_reconcile_review_and_callback(self):
        indices = []
        report = self.collect(on_chunk=lambda rows: indices.append([r[0] for r in rows]))
        self.assertTrue(report["all_correct"])
        self.assertTrue(report["transport_ok"])
        self.assertEqual(report["five_stage_success_mean"], 1)
        self.assertEqual(indices, [[0], [1, 2], [0, 1, 2], [0], [1, 2], [0], [1], [2]])
        self.assertEqual(report["measured"]["correct"], 9)
        self.assertEqual(report["overall"]["correct"], 12)
        self.assertEqual([w["seconds"] for w in report["windows"]], [10] * 8)
        self.assertEqual(report["idle_return"]["stable_99_after_s"], 0)
        self.assertEqual(report["stages"][1]["correct_per_second"], .2)
        self.assertEqual(len(report["windows"][1]["sha256"]), 64)
        encoded = json.dumps(report, allow_nan=False)
        self.assertNotIn("records", encoded)
        self.assertNotIn("keypoints", encoded)
        plan, segments = bench.describe(0, STAGES), bench.segments(0, STAGES)
        with patch.object(bench, "describe", return_value=plan), patch.object(bench, "segments", return_value=segments):
            metrics = review.review(json.loads(encoded))
        self.assertEqual(metrics["stages"][2]["correct_rps"], .3)
        self.assertEqual(metrics["measured"], report["measured"])

    def test_official_judgment_success_accuracy_and_idle_recovery(self):
        changes = {
            0: (503, 2, None, None),
            1: (200, 10000, [[13.5, -10]] * 133, ANSWERS[1]["k3"]),
            2: (200, 1, [[23.51, -10]] * 133, ANSWERS[2]["k3"]),
            3: (200, 2, ANSWERS[0]["k2"], [[.026, 1, -2]] * 133),
            4: (200, 10001, ANSWERS[1]["k2"], ANSWERS[1]["k3"]),
            5: (200, 3, None, None), 6: (0, 12, None, None), 7: (0, 10000, None, None),
            8: (503, 3, None, None), 9: (504, 9500, None, None), 10: (0, 10, None, None),
        }
        self.summary = fixture(self.folder, changes=changes)
        data = self.collect()
        stage = data["measured"]
        self.assertTrue(data["schedule_ok"])
        self.assertFalse(data["all_correct"])
        self.assertFalse(data["transport_ok"])
        self.assertEqual((stage["correct"], stage["wrong"], stage["failed"]), (1, 3, 5))
        self.assertEqual((stage["accuracy"], stage["success_rate"]), (1 / 4, 1 / 9))
        self.assertEqual((stage["http_503"], stage["http_504"], stage["transport_errors"]), (1, 1, 2))
        self.assertEqual(stage["counts"]["timeout"], 2)
        self.assertEqual(stage["counts"]["bad_format"], 1)
        self.assertEqual(stage["p50_ms"], 10000)
        self.assertEqual(data["overall"]["status_codes"], self.summary["status_codes"])
        self.assertEqual(data["five_stage_success_mean"], .1)
        self.assertEqual(data["idle_return"]["stable_99_after_s"], 10)
        self.summary = fixture(self.folder, changes={11: (0, 5, None, None)})
        second = self.collect()
        self.assertIsNone(second["idle_return"]["stable_99_after_s"])
        self.assertEqual(second["measured"]["success_rate"], 1)
        self.assertFalse(second["transport_ok"])
        self.assertFalse(second["all_correct"])

    def test_empty_and_short_windows_other_worker(self):
        stages = (("a", 12, 9, True), ("b", 3, 1, False))
        with tempfile.TemporaryDirectory() as tmp:
            self.folder = Path(tmp)
            self.summary = fixture(self.folder, stages, worker=2)
            report = self.collect(worker_index=2, stages=stages)
            self.assertEqual([w["planned"] for w in report["windows"]], [1, 0, 0])
            self.assertEqual([w["seconds"] for w in report["windows"]], [10, 2, 3])
            self.assertIsNone(report["windows"][-1]["accuracy"])
            self.assertIsNone(report["idle_return"])
            self.assertIsNone(report["five_stage_success_mean"])

    def test_invalid_summary(self):
        for key, val in (("sent", 11), ("planned", 13), ("ready_s", float("nan")), ("elapsed_s", 79.9),
                         ("schedule_ok", 1), ("expired", True), ("max_send_lag_ms", 1001),
                         ("max_send_lag_ms", .1), ("parts", 7), ("status_codes", {"200": 11, "0": 1}),
                         ("status_codes", {"200": 11, 200: 1}), ("batches", {"4": 2}), ("batches", {"1": 13}),
                         ("batches", {"5": 2, "2": 1}), ("batches", {"04": 3}), ("batches", {1: True}),
                         ("peak_inflight", 257), ("peak_inflight", 0)):
            with self.subTest(key=key, val=val), patch.dict(self.summary, {key: val}), self.assertRaises(ValueError):
                self.collect()
        for target, table in (("status_codes", {200: 12}), ("batches", {1: 12})):
            with patch.dict(self.summary, {target: table}):
                self.assertTrue(self.collect()["all_correct"])
        for wrong in ([None] * 3, [], [dict(k2=[], k3=[])], [dict(k2=[[1, 2]] * 133, k3=[[0, 1, True]] * 133)]):
            with self.assertRaises(ValueError):
                judge.collect(self.folder, STATE, self.summary, wrong, TOLERANCE, stages=STAGES)

    def test_invalid_policy_or_worker(self):
        for update in ({"worker_index": 1}, {"interval": 2}, {"policy": dict(POLICY, queue=4)},
                       {"policy": dict(POLICY, queue=3, two_stage=True)},
                       {"policy": dict(POLICY, queue=2, two_stage=True, overload_wait_ms=8)},
                       {"policy": dict(POLICY, overload_wait_ms=10)}, {"policy": dict(POLICY, queue=0, two_stage=True)},
                       {"policy": dict(POLICY, two_stage=True, prefetch=True)}):
            with patch.dict(STATE, update):
                self.summary = fixture(self.folder)
                with self.assertRaises(ValueError):
                    self.collect()

    def test_extended_queue_limits(self):
        for changes in (dict(queue=3, prefetch=True), dict(queue=2, two_stage=True),
                        dict(queue=1, two_stage=True, overload_wait_ms=8)):
            with self.subTest(changes=changes), patch.dict(STATE, policy=dict(POLICY, **changes)):
                self.summary = fixture(self.folder)
                self.assertTrue(self.collect()["all_correct"])

    def test_bad_chunk_metadata_or_record(self):
        path = self.folder / "part-0001.json.gz"
        original = json.loads(gzip.decompress(path.read_bytes()))
        for mutate in (lambda p: p.update(part=True), lambda p: p.update(seconds=9),
                       lambda p: p.update(stage="2"), lambda p: p.update(start_s=30),
                       lambda p: p["state"]["policy"].update(two_stage=0), lambda p: p["records"].pop(),
                       lambda p: p["records"].reverse(), lambda p: p["records"][0].pop(),
                       lambda p: p["records"][0].__setitem__(0, True),
                       lambda p: p["records"][0].__setitem__(1, 503),
                       lambda p: p["records"][0].__setitem__(2, float("nan")),
                       lambda p: p["records"][0].__setitem__(3, None),
                       lambda p: p["records"][0][4][0].__setitem__(1, float("inf")),
                       lambda p: p["records"][0].__setitem__(5, 1000.001)):
            data = deepcopy(original)
            mutate(data)
            save(path, data)
            calls = []
            with self.assertRaises(ValueError):
                self.collect(on_chunk=lambda rows: calls.append(len(rows)))
            self.assertEqual(calls, [1])

    def test_missing_extra_broken_and_symlink(self):
        path = self.folder / "part-0000.json.gz"
        copy = self.folder / "copy.gz"
        path.rename(copy)
        with self.assertRaises(ValueError):
            self.collect()
        path.symlink_to(copy)
        with self.assertRaises(ValueError):
            self.collect()
        path.unlink()
        copy.rename(path)
        (self.folder / "part-0008.json.gz").write_bytes(path.read_bytes())
        with self.assertRaises(ValueError):
            self.collect()
        (self.folder / "part-0008.json.gz").unlink()
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            self.collect()

    def test_short_real_http_client(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
        self.addCleanup(sys.path.pop, 0)
        if __package__:
            from . import l4_continuous
        else:
            import l4_continuous
        stages = (("3", 1, 32, True),)
        blobs = [b"\xff\xd8" + bytes([i]) for i in range(3)]

        def model(images):
            return [(ANSWERS[n]["k2"], ANSWERS[n]["k3"]) for n in images]

        with tempfile.TemporaryDirectory() as tmp:
            self.folder = Path(tmp)
            self.summary = asyncio.run(l4_continuous.run(
                model, lambda data: data[-1], blobs, folder=self.folder, state=STATE, deadline=time.monotonic() + 8,
                stages=stages, **POLICY))
            self.assertTrue(self.collect(stages=stages)["all_correct"])


if __name__ == "__main__":
    unittest.main()
