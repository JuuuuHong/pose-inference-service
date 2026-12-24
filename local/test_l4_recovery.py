"""가짜 장치와 시계로 L4 이어하기, 원본 보존, 진단별 시간 상한을 검사한다."""
from contextlib import redirect_stdout
import gzip
import io
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import l4_plan as plan
import l4_session as session
import l4_sweep as sweep


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "out"
        self.folder.mkdir()
        self.manifest = dict(onnx=True)
        self.state = dict(mode="rehearsal", bundle=sweep.fingerprint(self.manifest), onnx=True)
        self.lock = SimpleNamespace(fileno=lambda: 0)

    def test_damaged_bytes_and_old_snapshots_are_preserved(self):
        path = self.folder / "state.gz"
        path.write_bytes(b"\x1f\x8b")
        old = self.folder / "state.gz.broken.1"
        old.write_bytes(b"first")
        stage = self.folder / "state.tmp"
        stage.write_bytes(b"unfinished")
        blobs = [b"not gzip", gzip.compress(b"{"), gzip.compress(b"\xff"), gzip.compress(b"{}")[:-1]]
        for (key, _), blob in zip(plan.screening("cuda"), blobs, strict=True):
            (self.folder / (key + ".json.gz")).write_bytes(blob)
        saved = sweep.recover(self.folder, self.state)
        self.assertCountEqual([(self.folder / name).read_bytes() for name in saved], [b"\x1f\x8b", *blobs])
        self.assertEqual(old.read_bytes(), b"first")
        self.assertEqual(stage.read_bytes(), b"unfinished")
        self.assertEqual(sweep.read(path), self.state)
        self.assertFalse(list(self.folder.glob("*.json.gz")))
        self.assertEqual(sweep.recover(self.folder, self.state), [])

    def test_foreign_record_aborts_before_any_change(self):
        bad = self.folder / "screen-cuda-b2.json.gz"
        bad.write_bytes(b"truncated")
        key, task = next(plan.screening("cuda"))
        item = dict(state=dict(self.state, bundle="foreign"), key=key, task=task, data={})
        sweep.save(self.folder / (key + ".json.gz"), item)
        with self.assertRaises(ValueError):
            sweep.recover(self.folder, self.state)
        self.assertEqual(bad.read_bytes(), b"truncated")
        self.assertFalse((self.folder / "state.gz").exists())

    def test_invalid_schedule_is_due_again(self):
        key, task = next((k, t) for k, t in plan.isolated_tasks("cuda") if t["kind"] == "http")
        path = self.folder / (key + ".json.gz")
        item = dict(key=key, task=task, state=self.state, data=dict(schedule_ok=False))
        sweep.save(path, item)
        self.assertNotIn(task, sweep.pending_groups(self.folder, self.state)["cuda"])
        saved, = sweep.recover(self.folder, self.state)
        self.assertEqual(sweep.read(self.folder / saved), item)
        self.assertIn(task, sweep.pending_groups(self.folder, self.state)["cuda"])

    def test_ambiguous_selection_does_not_replace_anything(self):
        key, task = next(plan.tasks("pixels", 4))
        item = dict(key=key, task=task, state=self.state, data=dict(checked=plan.COUNT))
        sweep.save(self.folder / (key + ".json.gz"), item)
        path = self.folder / "selection.gz"
        path.write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "결선 후보"):
            sweep.recover(self.folder, self.state)
        self.assertEqual(path.read_bytes(), b"truncated")

    def test_rehearsal_resumes_only_missing_groups_and_records(self):
        async def stage(*args, **options):
            return dict(expired=False, batches={}, records=[0] * (3 if "rate_schedule" in options else 1))

        started = []

        def child(cmd, **kwargs):
            name = cmd[cmd.index("--child") + 1]
            started.append(name)
            self.assertIn("--rehearse", cmd)
            deadline = float(cmd[cmd.index("--deadline") + 1])
            self.assertLessEqual(deadline - time.monotonic(), 119)
            sweep.execute(self.folder, self.state, deadline, None if name == "core" else name)
            return SimpleNamespace(poll=lambda: 0, wait=lambda timeout: 0)

        sample = self.root / "sample"
        sample.mkdir()
        for i in range(plan.SCREEN_N):
            (sample / f"{i:04d}.jpg").write_bytes(b"\xff\xd8")
        args = SimpleNamespace(run=False, resume=True)
        with (patch.object(plan, "COUNT", plan.SCREEN_N), patch.object(sweep, "ROOT", self.root),
              patch.object(sweep.subprocess, "Popen", side_effect=child), redirect_stdout(io.StringIO()),
              patch.dict(sys.modules, l4_http=SimpleNamespace(run_stage=stage))):
            self.assertEqual(sweep.launch(self.folder, self.state, args, self.lock), 0)
            self.assertEqual(started, ["core", *plan.experiments(True)])
            records = {p.name: p.stat().st_mtime_ns for p in self.folder.glob("*.json.gz")}
            damaged = ["screen-direct-b3.json.gz", "final-adaptive8-b2.json.gz",
                       "transition-trt-fp16-fixed-q1-split.json.gz"]
            metadata = ["selection.gz", "summary.gz", "core.gz"]
            for name in [*damaged, *metadata]:
                (self.folder / name).write_bytes(b"\x1f\x8b")
            started.clear()
            self.assertEqual(sweep.launch(self.folder, self.state, args, self.lock), 0)
            self.assertCountEqual(started, ["core", "trt-fp16-fixed", plan.ADAPTIVE])
            changed = [p.name for p in self.folder.glob("*.json.gz") if p.stat().st_mtime_ns != records[p.name]]
            self.assertCountEqual(changed, damaged)
            for name in [*damaged, *metadata]:
                self.assertEqual((self.folder / (name + ".broken.1")).read_bytes(), b"\x1f\x8b")
            started.clear()
            self.assertEqual(sweep.launch(self.folder, self.state, args, self.lock), 0)
            self.assertEqual(started, [])
            report = session.collect(self.folder, self.manifest, rehearsal=True)
            self.assertTrue(report["complete"])
            self.assertIsNone(report["winner"])
            self.assertEqual(report["checked"], len(records))

    def simulate(self, seconds, override=None, cannot_start=None):
        # 실제 외부 환경을 읽지 않고 각 자식이 할당된 시간을 전부 소진한 상황을 만든다.
        env = self.root / "ort-env"
        (env / "bin").mkdir(parents=True, exist_ok=True)
        for name in ("ort-ready", "trt-ready", "bin/ort-python"):
            (env / name).touch()
        clock = SimpleNamespace(now=0)
        deadlines = {}

        def child(cmd, **kwargs):
            name = cmd[cmd.index("--child") + 1]
            if name == cannot_start:
                raise PermissionError("가짜 실행 파일 권한 오류")
            deadline = float(cmd[cmd.index("--deadline") + 1])
            self.assertLessEqual(deadline, seconds - 1)
            deadlines[name] = deadline - clock.now

            def wait(timeout):
                clock.now += (override or {}).get(name, timeout)
                return 0

            return SimpleNamespace(poll=lambda: 0, wait=wait)

        with (patch.object(Path, "home", return_value=self.root),
              patch.object(sweep.subprocess, "Popen", side_effect=child),
              patch.object(sweep.time, "monotonic", lambda: clock.now)):
            summary = sweep.supervise(self.folder, dict(self.state, mode="L4"), seconds, self.lock)
        self.assertLessEqual(clock.now, seconds + 1e-6)
        return deadlines, summary

    def test_http_time_and_diagnostic_caps(self):
        deadlines, summary = self.simulate(1800, {"core": 900})
        minimum = sum(sweep.last_send(t) for _, t in plan.isolated_tasks("cuda"))
        self.assertGreater(deadlines["cuda"], minimum)
        self.assertLess(deadlines["core"], 1800 - 4 * minimum)
        self.assertEqual(list(deadlines), ["core", *plan.experiments(True)])
        for name, cap in summary["budgets_s"].items():
            if name != "core":
                self.assertLessEqual(cap, 600 if name in plan.ORT or name == plan.ADAPTIVE else 240)

    def test_short_attempt_rotates_deferred_work(self):
        first, summary = self.simulate(5)
        self.assertEqual(list(first), ["core"])
        self.assertEqual(summary["retry_order"][0], "cuda")
        again, summary = self.simulate(5)
        self.assertEqual(list(again), ["cuda"])
        self.assertEqual(summary["retry_order"][0], "trt-fp16")
        self.assertTrue((self.folder / "summary.gz.previous.1").is_file())

    def test_repeated_warmup_timeout_gets_more_time_within_cap(self):
        _, first = self.simulate(1800)
        deadlines, second = self.simulate(1800)
        self.assertEqual(next(iter(deadlines)), "cuda")
        self.assertGreater(second["budgets_s"]["cuda"], first["budgets_s"]["cuda"])
        self.assertLessEqual(second["budgets_s"]["cuda"], 600)
        self.assertLessEqual(second["elapsed_s"], 1800)

    def test_one_unstartable_backend_does_not_discard_other_groups(self):
        started, summary = self.simulate(1800, cannot_start="cuda")
        self.assertNotIn("cuda", started)
        self.assertIn("trt-fp16", started)
        self.assertIn("compile-half", started)
        self.assertEqual(summary["events"][0]["error"], "PermissionError")
        self.assertIn("cuda", summary["retry_order"])

    def test_integrity_scan_uses_the_same_time_limit(self):
        clock = SimpleNamespace(now=0)
        original = sweep.recover

        def slow_scan(folder, state):
            clock.now += 9
            return original(folder, state)

        state = dict(self.state, mode="L4", onnx=False)
        with (patch.object(sweep, "recover", side_effect=slow_scan), redirect_stdout(io.StringIO()),
              patch.object(sweep.time, "monotonic", lambda: clock.now),
              patch.object(sweep.subprocess, "Popen", side_effect=AssertionError)):
            args = SimpleNamespace(seconds=10, resume=True, run=True)
            self.assertEqual(sweep.launch(self.folder, state, args, self.lock), 2)
            summary = sweep.read(self.folder / "summary.gz")
            self.assertEqual(summary["budgets_s"], {})
            self.assertEqual(summary["retry_order"][0], "core")

    def test_impossible_transition_is_deferred_for_a_shorter_task(self):
        transition = next(t for _, t in plan.isolated_tasks("cuda") if t["kind"] == "transition")
        groups = {"cuda": [transition], plan.ADAPTIVE: [next(plan.screening(plan.ADAPTIVE))[1]]}
        with patch.object(sweep, "pending_groups", return_value=groups):
            started, summary = self.simulate(20)
        self.assertEqual(list(started), [plan.ADAPTIVE])
        self.assertEqual(summary["retry_order"][0], "cuda")

    def test_workload_counts_only_pending_intervals(self):
        transition = next(t for _, t in plan.isolated_tasks("cuda") if t["kind"] == "transition")
        fixed, weight = sweep.workload("cuda", [transition], False)
        self.assertEqual(fixed, 3 + sum(n for _, n in plan.TRANSITION))
        full, full_weight = sweep.workload("cuda", [t for _, t in plan.isolated_tasks("cuda")], False)
        self.assertGreater(full, fixed)
        self.assertGreater(full_weight, weight)


if __name__ == "__main__":
    unittest.main()
