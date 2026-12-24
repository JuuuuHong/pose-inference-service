"""호출 금지, 배치 경계, 실행 근거와 결과 복구를 GPU 없이 검사한다."""
import json
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import l4_plan as plan
import l4_session as session
import l4_sweep as sweep
from candidate import graph_sizes


class SessionTests(unittest.TestCase):
    def test_archive_can_never_produce_a_winner_or_mix_plans(self):
        with (patch.object(session, "source_changes", return_value=["model.py"]) as changes,
              patch.object(session, "collect", return_value={"winner": {"batch": 4}}) as collect):
            with self.assertRaises(ValueError):
                session.check_sources({})
            report = session.archive_results(Path("."), {})
            self.assertTrue(report["archive_only"])
            self.assertEqual(report["changed_since_run"], ["model.py"])
            self.assertIsNone(report["winner"])
            for path in ("l4_plan.py", "l4_sweep.py"):
                changes.return_value = [path]
                with self.assertRaises(ValueError):
                    session.archive_results(Path("."), {})
            self.assertEqual(collect.call_count, 1)

    def test_adaptive_all_batch_sizes_and_precision_evidence(self):
        checks = dict(plan.isolated_tasks(plan.ADAPTIVE))
        self.assertEqual(len(checks), 20)
        self.assertEqual({t["batch"] for t in checks.values() if t["kind"] == "screen"}, set(range(1, 9)))
        for size in (1, 2, 3, 4, 8):
            task = checks[f"final-adaptive8-b{size}"]
            self.assertEqual(task["n"], 1000)
            item = dict(observed=dict(rate_switch=True, precision="fp32" if size <= 2 else "fp16"), data={})
            session.check_evidence(task, dict(rate_switch=True), item)
            item["observed"]["precision"] = "other"
            with self.assertRaises(ValueError):
                session.check_evidence(task, dict(rate_switch=True), item)
        item = dict(observed=dict(rate_switch=True), data=dict(batches={"2": 1}, sent=2,
                    records=[[i, 200, 1, None, None] for i in range(2)], lanes={"fp32": 2}))
        session.check_evidence(checks["http-adaptive8-b8-p0-q0-low"], dict(rate_switch=True), item)
        with self.assertRaises(ValueError):
            session.check_evidence(checks["http-adaptive8-b8-p0-q0-peak"], dict(rate_switch=True), item)

    def test_http_evidence_matches_batch_counts_and_served_requests(self):
        checks = dict(plan.isolated_tasks(plan.ADAPTIVE))
        task = checks["http-adaptive8-b8-p0-q0-low"]
        records = [[i, 200, 1, None, None] for i in range(4)]
        data = dict(records=records, sent=4, lanes={"fp32": 4}, batches={"2": 2})
        item = dict(observed=dict(rate_switch=True), data=data)
        config = dict(rate_switch=True)
        session.check_evidence(task, config, item)
        for changes in (dict(lanes={}, batches={}), dict(lanes={"fp32": 2}, batches={"2": 1}),
                        dict(batches={"4": 1}), dict(batches={"0": 1, "2": 2}), dict(batches={"9": 1}),
                        dict(batches={"2": True}), dict(batches={"2": 3}), dict(sent=5)):
            with self.subTest(changes=changes), patch.dict(data, changes), self.assertRaises(ValueError):
                session.check_evidence(task, config, item)
        with patch.dict(data, dict(batches={})), self.assertRaises(ValueError):
            session.check_evidence(task, {}, item)
        item["data"]["lanes"] = {"fp16": 3}
        with self.assertRaises(ValueError):
            session.check_evidence(checks["http-adaptive8-b8-p0-q0-peak"], dict(rate_switch=True), item)

    def test_external_engines_use_full_validation_and_each_http_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, tasks, _ = session.expected_tasks(Path(tmp), dict(onnx=True))
            _, basic, _ = session.expected_tasks(Path(tmp), dict(onnx=False))
        # 공급자마다 예비 4건, 전체 좌표 1건, 3개 정책별 HTTP 6건과 전환 1건이다.
        self.assertEqual(len(tasks) - len(basic), 104)
        for backend in plan.ORT:
            checks = dict(plan.isolated_tasks(backend))
            self.assertEqual(len(checks), 26)
            self.assertEqual(sum(p.get("two_stage", False) for p in plan.policies(backend, 4)), 1)
            self.assertEqual(checks[f"final-{backend}-b4"]["n"], 1000)
            self.assertTrue(checks.keys().isdisjoint(basic))
            for policy in plan.policies(backend, 4):
                cases = [t for t in checks.values() if t.get("policy") == policy]
                self.assertEqual([t["stage"] for t in cases if t["kind"] == "http"],
                                 [n for n, _ in plan.RATES])
                self.assertEqual(sum(t["kind"] == "transition" for t in cases), 1)
                self.assertFalse(policy["prefetch"])
            with self.assertRaises(ValueError):
                list(plan.policies(backend, 8))

    def test_ort_rejects_cpu_fallback_and_unmeasured_binding(self):
        for backend in plan.ALL_ORT:
            task = dict(plan.tasks(backend, 4))[f"final-{backend}-b4"]
            placement = {}
            for kind, shape in (("det", "640x640x3"), ("pose", "384x288x3")):
                fixed = backend.endswith("-fixed")
                profile = {key: f"pixels:{4 if fixed else n}x{shape}"
                           for key, n in (("min", 1), ("opt", 3), ("max", 4))}
                placement[kind] = dict(warmup_batches=[1, 2, 3, 4], io_binding=True, trt_profile=profile,
                                       trt_fp16_enable=backend.startswith("trt-"), use_tf32=False,
                                       trt_kernels=int(backend.startswith("trt-")),
                                       convolutions={"CUDAExecutionProvider": 1} if backend.startswith("cuda") else {})
                if fixed:
                    placement[kind].update(fixed_batch=4, dedicated_stream=True)
                    if kind == "det":
                        placement[kind].update(slots=256, channels=5, fixed_sha256="e"*64)
            item = dict(observed=dict(placement=placement), data={})
            if backend in plan.RANKED:
                for kind in ("det", "pose"):
                    placement[kind]["dedicated_stream"] = True
                placement["det"].update(per_image=True, ranked_sha256="c"*64, summary_bytes=36)
                item["observed"].update(detector_bytes=36000, dense_images=0)
                for wrong in (dict(summary_bytes=32), dict(ranked_sha256=None), dict(per_image=False),
                              dict(dedicated_stream=False)):
                    with patch.dict(placement["det"], wrong), self.assertRaises(ValueError):
                        session.check_evidence(task, dict(backend=backend), item)
                for wrong in (dict(detector_bytes=36001), dict(dense_images=2)):
                    with patch.dict(item["observed"], wrong), self.assertRaises(ValueError):
                        session.check_evidence(task, dict(backend=backend), item)
                short = next(t for _, t in plan.tasks(backend, 4) if t["kind"] == "http")
                with (patch.dict(item["data"], dict(batches={"1": 1}, sent=2, records=[[0, 200], [1, 503]])),
                      patch.dict(item["observed"], dict(dense_images=1, detector_bytes=36+84*8400*4))):
                    session.check_evidence(short, dict(backend=backend), item)
            session.check_evidence(task, dict(backend=backend), item)
            for update in (dict(convolutions={"CPUExecutionProvider": 1}), dict(warmup_batches=[1, 4]),
                           dict(io_binding=False), dict(use_tf32=True)):
                with patch.dict(placement["pose"], update), self.assertRaises(ValueError):
                    session.check_evidence(task, dict(backend=backend), item)
            if fixed:
                for change in (dict(fixed_batch=2), dict(slots=128), dict(channels=84),
                               dict(fixed_sha256=""), dict(dedicated_stream=False)):
                    with patch.dict(placement["det"], change), self.assertRaises(ValueError):
                        session.check_evidence(task, dict(backend=backend), item)
            if backend.startswith("trt-"):
                with patch.dict(placement["pose"], trt_fp16_enable=False), self.assertRaises(ValueError):
                    session.check_evidence(task, dict(backend=backend), item)
                placement["det"]["trt_profile"]["opt"] = "pixels:1x640x640x3"
                with self.assertRaises(ValueError):
                    session.check_evidence(task, dict(backend=backend), item)

    def test_default_plan_does_not_start_any_process(self):
        with patch.object(sys, "argv", ["l4_sweep.py"]), redirect_stdout(StringIO()) as out, \
                patch.object(sweep, "supervise", side_effect=AssertionError):
            self.assertEqual(sweep.main(), 0)
        spec = json.loads(out.getvalue())
        self.assertEqual(len(spec["screening"]), 13)
        self.assertIn(3, spec["sizes"])
        self.assertEqual(spec["http_conditions_per_batch"], 4)

    def test_all_supported_graph_flags_and_deploy_sizes(self):
        base = plan.variants()
        self.assertEqual(sum(v["precision"] == "fp16" for v in base.values()), 12)
        self.assertTrue(all(not v["pose_graph"] or v["batch_pixels"] for v in base.values()))
        for size in (3, 4, 8):
            self.assertEqual(plan.graph_sizes(size), graph_sizes(True, size))
        times = {key: 1 if name == "direct" else 2 for name in base for key, _ in plan.screening(name)}
        finalists = plan.shortlist(times)
        self.assertNotEqual(finalists[0][0], "direct")
        self.assertEqual(finalists[1:], [("direct", 3), ("direct", 8)])

    def test_incomplete_last_batch_and_graph_replay_guards(self):
        task = dict(n=4, batch=3, kind="validation")
        model = lambda group: list(group)
        data = sweep.direct(model, int, list("1234"), task, lambda: None, time.monotonic() + 5)
        self.assertEqual(data["predictions"], [1, 2, 3, 4])
        self.assertEqual(len(data["model_ms"]), 2)
        graph = SimpleNamespace(replays={1: 4, 2: 2, 3: 5}, failed_batches=())
        initial = {"pose": {1: 3, 2: 2, 3: 4}}
        counts = sweep.evidence({"pose": graph}, initial, task, data)
        self.assertEqual(counts["pose"], {1: 1, 2: 0, 3: 1})
        graph.replays[1] -= 1
        with self.assertRaises(RuntimeError):
            sweep.evidence({"pose": graph}, initial, task, data)
        with self.assertRaises(TimeoutError):
            sweep.direct(model, int, list("1234"), task, lambda: None, 0)

    def test_partial_and_simulated_results_cannot_produce_winners(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manifest = dict(onnx=False)
            state = dict(mode="rehearsal", bundle=sweep.fingerprint(manifest), onnx=False)
            sweep.save(folder / "state.gz", state)
            with self.assertRaises(ValueError):
                session.collect(folder, manifest)
            report = session.collect(folder, manifest, rehearsal=True)
            self.assertFalse(report["complete"])
            self.assertTrue(report["missing"])
            self.assertIsNone(report["winner"])
            session.save_report(folder / "report", report)
            self.assertFalse((folder / "report/winner.json").exists())
            sweep.save(folder / "wrong.json.gz", dict(key="wrong", state=state))
            with self.assertRaises(ValueError):
                session.collect(folder, manifest, rehearsal=True)

    def test_corruption_keeps_unrelated_results_but_blocks_winners(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manifest = dict(onnx=False)
            state = dict(mode="rehearsal", bundle=sweep.fingerprint(manifest), onnx=False)
            sweep.save(folder / "state.gz", state)
            for name in ("selection.gz", "core.gz", "screen-direct-b2.json.gz"):
                (folder / name).write_bytes(b"\x1f\x8b")
            key, task = next(plan.screening("direct"))
            sweep.save(folder / (key + ".json.gz"), dict(key=key, task=task, state=state,
                       config=plan.variants()["direct"], runtime=dict(device="mock"), data=dict(checked=task["n"])))
            report = session.collect(folder, manifest, rehearsal=True)
            self.assertEqual(report["checked"], 1)
            self.assertFalse(report["complete"])
            self.assertIsNone(report["winner"])
            self.assertIn("screen-direct-b2", report["missing"])
            self.assertEqual(sum("corrupt" in entry for entry in report["events"]), 3)
            self.assertEqual((folder / "screen-direct-b2.json.gz").read_bytes(), b"\x1f\x8b")
            (folder / "state.gz").write_bytes(b"\x1f\x8b")
            with self.assertRaisesRegex(ValueError, "식별"):
                session.collect(folder, manifest, rehearsal=True)

    def test_ranking_requires_complete_matching_measurements(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manifest = dict(onnx=False)
            state = dict(mode="L4", bundle=sweep.fingerprint(manifest), onnx=False)
            sweep.save(folder / "state.gz", state)
            for name in ("core", "summary"):
                sweep.save(folder / f"{name}.gz", dict(state=state, events=[]))
            sweep.save(folder / "selection.gz", dict(state=state, finalists=[["pixels", n] for n in (4, 3, 8)]))
            key, task = next(plan.screening("direct"))
            item = dict(state=state, key=key, task=task, config=plan.variants()["direct"],
                        observed={}, runtime=dict(device="NVIDIA L4"), data={})
            sweep.save(folder / (key + ".json.gz"), item)
            with patch.object(session.bundle, "answers", return_value=([], {})), \
                    patch.object(session.l4_score, "score", return_value=dict(kind="screen")), \
                    patch.object(session.l4_score, "rank", return_value=[dict(policy={"invalid": True})]):
                result = session.collect(folder, manifest)
                self.assertIsNone(result["winner"])
                self.assertFalse(result["complete"])
                self.assertEqual(result["checked"], 1)
                self.assertIn("final-pixels-b4", result["missing"])
                item["runtime"]["device"] = "cpu"
                sweep.save(folder / (key + ".json.gz"), item)
                with self.assertRaises(ValueError):
                    session.collect(folder, manifest)

    def test_transition_preserves_offsets_across_capacity_changes(self):
        answers = [dict(k2=[[0, 0]] * 133, k3=[[0, 0, 0]] * 133)] * 1000
        tol = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25.)
        task = dict(plan.tasks("pixels", 4))["transition-pixels"]
        data = dict(schedule_ok=True, planned=660, sent=660, records=[
            [340+i, 503, 1, None, None] if 210 <= i < 450 else [340+i, 200, 1, answers[0]["k2"], answers[0]["k3"]]
            for i in range(660)])
        report = session.transition(task, data, answers, tol)
        self.assertTrue(report["return_ge_99"])
        self.assertEqual([s["correct"] for s in report["stages"]], [210, 0, 210])
        self.assertEqual([s["offset"] for s in report["stages"]], [340, 550, 790])
        data["records"][210][0] = 0
        with self.assertRaises(ValueError):
            session.transition(task, data, answers, tol)

    def test_complete_fixture_to_local_candidate_with_partial_and_slow_stage(self):
        xy, xyz = [[0, 0]] * 133, [[0, 0, 0]] * 133
        answers = [dict(k2=xy, k3=xyz)] * 8
        tolerance = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25.)
        compact = {k: plan.variants()[k] for k in ("direct", "pixels")}
        with (tempfile.TemporaryDirectory() as tmp, patch.object(plan, "COUNT", 8),
              patch.object(plan, "SCREEN_N", 8), patch.object(plan, "SECONDS", 1),
              patch.object(plan, "RATES", (("low", 1), ("loss", 3))),
              patch.object(plan, "TRANSITION", ((1, 1), (2, 1), (1, 1))),
              patch.object(plan, "variants", return_value=compact),
              patch.object(plan, "experiments", return_value={}),
              patch.object(session.bundle, "answers", return_value=(answers, tolerance))):
            folder = Path(tmp)
            manifest = dict(onnx=False)
            state = dict(mode="L4", bundle=sweep.fingerprint(manifest), onnx=False)
            sweep.save(folder / "state.gz", state)
            for name in ("core", "summary"):
                sweep.save(folder / f"{name}.gz", dict(state=state, events=[]))
            sweep.save(folder / "selection.gz", dict(state=state, finalists=[["pixels", n] for n in (4, 3, 8)]))
            cases, tasks, _ = session.expected_tasks(folder, state)
            for key, task in tasks.items():
                if "n" in task:
                    size = task["batch"]
                    times = [1] * ((8 + size - 1) // size)
                    data = dict(predictions=[[xy, xyz]] * 8, model_ms=times, decode_ms=times)
                else:
                    n = task.get("rps", 4)
                    ms = 5 if task["name"] == "pixels" else 20
                    data = dict(records=[[(task["offset"] + i) % plan.COUNT, 200, ms, xy, xyz] for i in range(n)],
                                sent=n, planned=n, schedule_ok=True, batches={"1": n})
                sweep.save(folder / (key + ".json.gz"), dict(key=key, state=state, task=task, data=data,
                           config=cases[task["name"]], observed={}, runtime=dict(device="test L4")))
            report = session.collect(folder, manifest)
            self.assertTrue(report["complete"])
            self.assertTrue(report["winner"]["batch_pixels"])
            self.assertNotIn('"predictions"', json.dumps(report))
            session.save_report(folder / "chosen", report)
            settings = json.loads((folder / "chosen/winner.json").read_text())
            text, _, result = session.candidate_from_result("ghcr.io/example/pose:fixture", settings)
            self.assertTrue(result.ok)
            self.assertIn("BATCH_PIXELS", text)
            # 1위더라도 한 대 이탈 구간에서 실패한 설정은 내보내지 않는다.
            for key, task in tasks.items():
                if task.get("stage") == "loss":
                    path = folder / (key + ".json.gz")
                    row = sweep.read(path)
                    row["data"]["records"][0] = [task["offset"], 503, 1, None, None]
                    sweep.save(path, row)
            failed = session.collect(folder, manifest)
            self.assertTrue(failed["complete"])
            self.assertTrue(failed["ranking"])
            self.assertTrue(all("loss" in row["blocked_by"] for row in failed["ranking"]))
            self.assertEqual(sum(row["blocked_by"] == ["loss"] for row in failed["ranking"]), 1)
            self.assertIsNone(failed["winner"])
            session.save_report(folder / "failed", failed)
            self.assertTrue((folder / "failed/report.json").is_file())
            self.assertFalse((folder / "failed/winner.json").exists())
            path = folder / "http-direct-b4-p0-q1-low.json.gz"
            row = sweep.read(path)
            row["data"]["schedule_ok"] = False
            sweep.save(path, row)
            self.assertIsNone(session.collect(folder, manifest)["winner"])
