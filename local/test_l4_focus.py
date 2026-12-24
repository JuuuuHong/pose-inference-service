"""실제 GPU와 정답 파일 없이 선별 실험의 기록·실행 근거·부하 비교를 확인한다."""
from copy import deepcopy
from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import l4_focus as focus
import l4_focus_report as judge
import l4_sweep as sweep


class FocusTests(unittest.TestCase):
    def test_protocol_is_distinct_and_complete(self):
        cases = focus.configurations()
        self.assertEqual(set(focus.LIMITS), {c["group"] for c in cases.values()})
        self.assertEqual(len(focus.tasks()), sum(len(list(focus.tests(k))) for k in cases))
        for name in cases:
            rows = list(focus.tests(name))
            self.assertEqual([t["n"] for _, t in rows if t["kind"] == "validation"], [1000])
            for _, t in rows:
                if t["kind"] == "transition":
                    self.assertEqual([(r["stage"], r["rps"]) for _, r in rows
                                      if r["kind"] == "http" and r["policy"] == t["policy"]], list(focus.plan.RATES))
        manifest = dict(suite="focus", onnx=True, count=1000)
        self.assertNotEqual(focus.identity(manifest, True), focus.identity(manifest, False))
        with self.assertRaises(ValueError):
            focus.identity(dict(manifest, suite="ranked"), False)
        with patch.object(sys, "argv", ["l4_focus.py", "--run"]), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                focus.main()

    def test_rehearsal_no_model_no_coordinates(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
        self.addCleanup(sys.path.pop, 0)
        blobs = [b"\xff\xd8x"] * 1000
        for group in ("levels", "trt", "precision", focus.RECOVERED):
            models, decode = focus.model_setup(group, blobs, True, {})
            name = next(iter(models))
            model, graphs, _ = models[name]
            for key, task in focus.tests(name):
                if task.get("stage") not in (None, "low"):
                    continue
                config = focus.configurations()[name]
                data, observed = focus.measure(model, config, graphs, decode, blobs, task, None, time.monotonic() + 5)
                state = dict(mode="rehearsal")
                record = dict(state=state, task=task, config=config, key=key, data=data,
                              observed=observed, runtime={"device": "mock"})
                focus.validate_record(record, key, task, state)
                record["data"]["predictions"] = []
                with self.assertRaises(ValueError):
                    focus.validate_record(record, key, task, state)

    def test_real_rehearsal_separation_and_missing(self):
        manifest = dict(suite="focus", onnx=True, count=1000)
        with tempfile.TemporaryDirectory() as directory, patch.object(judge.bundle, "verify", return_value=manifest):
            folder = Path(directory)
            state = focus.identity(manifest, True)
            sweep.save(folder / "state.gz", state)
            with self.assertRaises(ValueError):
                judge.collect(folder, folder, rehearsal=True)
            with self.assertRaises(ValueError):
                judge.collect(folder, folder, partial=True)
            self.assertTrue(focus.pending(folder, "precision"))

    def test_repeat_incomplete_isolates_profiles(self):
        import l4_dual as dual

        tasks = dual.tasks()
        names = list(dual.configurations())
        groups = [[key for key, v in tasks.items() if v["name"] == name] for name in names]
        self.assertEqual(len(groups), 3)
        state = dict(mode="rehearsal")
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "run"
            folder.mkdir()
            sweep.save(folder / "state.gz", state)
            for key, task in tasks.items():
                if key == groups[1][-1]:
                    continue
                path = folder / (key + ".json.gz")
                if key == groups[2][0]:
                    path.write_bytes(b"truncated")
                    continue
                size = task.get("n", 3 if task["kind"] == "transition" else 1)
                sweep.save(path, dict(key=key, task=task, state=state, config=dual.configurations()[task["name"]],
                                      data=dict(checked=size), observed={}, runtime=dict(device="mock")))
            with self.assertRaises(ValueError):
                focus.restart_incomplete(folder, dict(mode="L4"), dual)
            self.assertEqual(len(list(folder.glob("*.json.gz"))), len(tasks) - 1)
            self.assertEqual(focus.restart_incomplete(folder, state, dual), set(names[1:]))
            self.assertEqual({p.name.removesuffix(".json.gz") for p in folder.glob("*.json.gz")}, set(groups[0]))
            archive, = Path(directory).glob("run-previous-*")
            self.assertEqual(sweep.read(archive / "state.gz"), state)
            self.assertEqual((archive / (groups[2][0] + ".json.gz")).read_bytes(), b"truncated")
            self.assertEqual(len(list(archive.glob("*.json.gz"))), len(tasks) - len(groups[0]) - 1)
            self.assertEqual(focus.restart_incomplete(folder, state, dual), set(names[1:]))
            self.assertEqual(list(Path(directory).glob("run-previous-*")), [archive])

    def test_repeat_requires_resume(self):
        for args in ([], ["--run"], ["--resume"], ["--resume", "--rehearse", "--child", "precision"]):
            with patch.object(sys, "argv", ["l4_focus.py", "--repeat-incomplete", *args]):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    focus.main()

    def test_bad_counts_and_missing_batches(self):
        task = dict(kind="http", batch=4)
        raw = dict(batches={"2": 1}, sent=3, records=[[0, 200], [1, 200], [2, 503]])
        self.assertEqual(focus.sizes_for(task, raw), [2])
        for invalid in ({"1": 1}, {"2": 2}, {"2": False}, {"0": 1}, {"5": 1}, {"02": 1}, {}):
            with self.assertRaises(ValueError):
                focus.sizes_for(task, dict(raw, batches=invalid))
        self.assertEqual(focus.sizes_for(dict(kind="validation", batch=4, n=6), {}), [4, 2])

    def test_same_request_precision_retry_and_graph_evidence(self):
        config = focus.configurations()["cautious"]
        calls = dict(first=6, received=6, completed=6, selected=2, repeated=2, replaced=2, batches=2,
                     retry_batches=2, redetected=2, reused_current_boxes=0, failed_batches=0)
        meta = dict(**config, calls=calls, reasons={"pose_weak": 2}, retry_fraction=1/3, selected_fraction=1/3)
        replays = {precision + "-" + stage: ({"1": 2} if precision == "fp32" else {"4": 1, "2": 1})
                   for stage in ("det", "pose") for precision in ("fp16", "fp32")}
        obs = dict(fallback=meta, replays=replays, placement={"fp16": {"converted": {"saved_bytes": 8}}})
        judge.check_precision(obs, config, [4, 2])
        for value in ("fp32-det", "fp32-pose", "fp16-det", "fp16-pose", "reasons", "replaced", "redetected"):
            bad = deepcopy(obs)
            if value in replays:
                bad["replays"][value] = {}
            elif value == "reasons":
                bad["fallback"]["reasons"] = {}
            else:
                bad["fallback"]["calls"][value] -= 1
            with self.assertRaises(ValueError):
                judge.check_precision(bad, config, [4, 2])

    def test_engine_execution_and_host_transfer(self):
        runtime = {"tensorrt": "10.4.0", "onnxruntime": "1.20.2"}
        ordinary = dict(tf32=False, int8=False, dedicated_stream=True, engine_sha256="a"*64, engine_bytes=300,
                        runtime=runtime, raw_bytes_per_image=4096, options=dict(maximum=4, optimum=4, precision="fp16"))
        actual = dict(batches={"4": 1}, graph_replays={"4": 1}, images=4, dense_images=0)
        placement, execution = {}, {}
        for step, width in (("det", 36), ("pose", 133*3*4)):
            placement[step] = dict(ordinary, summary_bytes=width)
            execution[step] = dict(actual, read_bytes=4*width)
        config = focus.configurations()["trt-graph"]
        obs = dict(placement=placement, execution=execution)
        judge.check_engine(obs, config, [4], runtime)
        with self.assertRaises(ValueError):
            judge.check_engine(obs, focus.configurations()["trt"], [4], runtime)
        execution["pose"]["read_bytes"] += 1
        with self.assertRaises(ValueError):
            judge.check_engine(obs, config, [4], runtime)

    def test_ort_summary_capture_and_recheck(self):
        runtime = {"onnxruntime": "1.20.2"}
        p = dict(io_binding=True, use_tf32=False, dedicated_stream=True, warmup_batches=[1,2,3,4],
                 convolutions={"CUDAExecutionProvider": 10})
        det = dict(p, captured_batches=[1,2,3,4], raw_outputs=["a"] * 6, summary_bytes=36, raw_bytes_per_image=1024)
        stats = dict(summary_calls={"2": 2}, summary_replays={"2": 2}, dense_images=1, detector_bytes=144+1024)
        obs = dict(levels=stats, output_bytes={"pose": 4*133*3*4}, placement={"det": det, "pose": p})
        config = focus.configurations()["levels"]
        judge.check_engine(obs, config, [2,2], runtime)
        stats["summary_replays"] = {}
        with self.assertRaises(ValueError):
            judge.check_engine(obs, config, [2,2], runtime)

    def test_all_failed_does_not_become_a_prediction(self):
        _, task = next((k,t) for k,t in focus.tests("trt") if t["kind"] == "transition")
        answers = [{}] * 1000
        records = [[(task["offset"]+n) % 1000, 503, 10, None, None] for n in range(660)]
        row, delays = judge.score(task, dict(records=records, sent=660, planned=660, schedule_ok=True), answers, {})
        self.assertEqual([s["failed"] for s in row["stages"]], [210,240,210])
        self.assertEqual(delays, dict(before=[], loss=[], **{"return": []}))
        self.assertFalse(judge.estimate({"transition-trt-main": row}, {}))


if __name__ == "__main__":
    unittest.main()
