"""GPU·SDK·네트워크 없이 L4와 Modal의 실행 계약 및 체크포인트 회수를 검사한다."""
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import l4_plan as plan
import l4_session as session
import l4_sweep as sweep
import modal_ort_plan as pilot


HERE = Path(__file__).resolve().parent
PHOTOS = [b"\xff\xd8" + i.to_bytes(2, "big") for i in range(plan.COUNT)]


@contextmanager
def fake_providers():
    """실물 엔진의 성공을 가정하지 않고 공급자 설정과 판정기 사이의 필드만 대조한다."""
    trt, cuda = "TensorrtExecutionProvider", "CUDAExecutionProvider"
    models = {"det": ((640, 640, 3), ()), "pose": ((384, 288, 3), ())}

    def start(path, options, providers):
        active = {p: {k: str(v) for k, v in settings.items()} for p, settings in providers}
        primary = providers[0][0]
        trace = Path(options.profile_file_prefix + ".json")
        node = dict(provider=primary, op_name="TRTKernel" if primary == trt else "Conv")
        trace.write_text(json.dumps([dict(cat="Node", args=node)]))
        return SimpleNamespace(disable_fallback=lambda: None, get_providers=lambda: list(active),
                               get_provider_options=lambda: active, end_profiling=lambda: str(trace))

    class Model:
        def __init__(self, threads, factory, **settings):
            self.settings = settings
            self.fixed_detector = SimpleNamespace(slots=256, channels=5)
            self.fixed_sha256 = "c" * 64
            self.sessions = {n: factory(n, n, SimpleNamespace()) for n in models}
            self.calls = []

        def enable_cuda_io(self, maximum):
            self.bound = maximum

        def __call__(self, images):
            self.calls.append(len(images))

    def module(name):
        spec = importlib.util.spec_from_file_location(name, HERE / (name + ".py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    fake = dict(torch=SimpleNamespace(cuda=SimpleNamespace(Stream=lambda device: SimpleNamespace(cuda_stream=1234))),
                onnxruntime=SimpleNamespace(get_available_providers=lambda: [trt, cuda], InferenceSession=start),
                onnx=SimpleNamespace(load=lambda path: SimpleNamespace(graph=path),
                                     save=lambda graph, path: Path(path).write_text(str(graph.graph)),
                                     checker=SimpleNamespace(check_model=lambda path: Path(path).read_text())),
                onnx_cpu=SimpleNamespace(OnnxModel=Model),
                onnx_export=SimpleNamespace(MODELS=models, digest=lambda path: "a"*64,
                                            cast_first=lambda graph, name: None),
                native_cpu=SimpleNamespace(decode_jpeg=len))
    with patch.dict(sys.modules, fake):
        sys.modules["onnx_bench"] = module("onnx_bench")
        yield module("l4_ort")


class PlanTests(unittest.TestCase):
    def test_short_suites_are_chosen_before_running_and_keep_all_selected_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            hashes = set()
            for suite in ("dynamic", "fixed", "ranked"):
                folder = Path(tmp)/suite
                folder.mkdir()
                state = sweep.state_for(dict(onnx=True, suite=suite), False)
                hashes.add(state["bundle"])
                finalists = [["pixels", 4], [plan.CONTROL, 3], [plan.CONTROL, 8]]
                sweep.save(folder / "selection.gz", dict(state=state, finalists=finalists))
                _, tasks, _ = session.expected_tasks(folder, state)
                groups = sweep.pending_groups(folder, state)
                servers = (list(plan.RANKED) if suite == "ranked" else
                           [n for n in plan.ORT if n.endswith("-fixed") == (suite == "fixed")])
                self.assertEqual(list(groups), [plan.ADAPTIVE, "core", *servers])
                self.assertEqual(sum(map(len, groups.values())), 238)
                self.assertEqual(len(tasks), 238)
                self.assertEqual(list(plan.describe(True, suite)["ort_servers"]), servers)
                self.assertEqual({k:t for k,t in tasks.items() if t["name"] in plan.ALL_ORT},
                                 {k:t for n in servers for k,t in plan.isolated_tasks(n)})
                self.assertEqual(groups[plan.ADAPTIVE], [t for _, t in plan.isolated_tasks(plan.ADAPTIVE)])
                key = next(iter(dict(plan.isolated_tasks(servers[0]))))
                (folder / (key + ".json.gz")).touch()
                self.assertEqual(sum(map(len, sweep.pending_groups(folder, state).values())), 237)
                with self.assertRaises(ValueError):
                    session.expected_tasks(folder, sweep.state_for(dict(onnx=True), False))
            self.assertEqual(len(hashes), 3)
        for onnx, suite in ((False, "dynamic"), (True, "partial")):
            with self.assertRaises(ValueError):
                plan.experiments(onnx, suite)
            with self.assertRaises(ValueError):
                sweep.state_for(dict(onnx=onnx, suite=suite), True)

    def test_full_tasks_share_ort_contract_and_fit_low_load_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            state = dict(mode="L4", onnx=True, bundle="fixture")
            finalists = [["pixels", 4], [plan.CONTROL, 3], [plan.CONTROL, 8]]
            sweep.save(folder / "selection.gz", dict(state=state, finalists=finalists))
            _, tasks, _ = session.expected_tasks(folder, state)
            groups = sweep.pending_groups(folder, state)
        self.assertEqual(len(tasks), 306)
        self.assertEqual(sum(map(len, groups.values())), 306)
        self.assertEqual({k: t for k, t in tasks.items() if t["name"] in plan.ORT}, pilot.tasks())
        self.assertEqual(len(pilot.tasks()), 104)
        self.assertEqual(sum(sweep.last_send(t) for t in tasks.values()) // 1, 734)
        loads = {n: sweep.workload(n, pending, False) for n, pending in groups.items()}
        budgets = {n: sweep.time_share(n, loads, 1800) for n in groups}
        self.assertAlmostEqual(sum(budgets.values()), 1800)
        measured = json.loads((HERE / "measurements/l4-gcp-20261222.json").read_text())
        rates = {(r["precision"], r["batch"]): r["images_per_second"]
                 for r in measured["results"] if r["profile"] == "direct"}
        # 새로 추가한 FP16 3장 배치는 측정값이 없어 이전 2장 처리량을 보수적으로 대입한다.
        rates.setdefault(("fp16", 3), rates["fp16", 2])
        # 이전 64장 실측을 이용한 시간 배분 점검이다. 새 모델의 속도나 성공률을 판정하지 않는다.
        checks = groups[plan.ADAPTIVE]
        estimate = sum(row["n"] / rates["fp32" if row.get("low_load") else "fp16", row["batch"]]
                       for row in checks if row["kind"] == "validation")
        self.assertGreater(budgets[plan.ADAPTIVE] - 1, estimate + sum(map(sweep.last_send, checks)))
        for name, value in budgets.items():
            if name != "core":
                self.assertLessEqual(value, 240 if name.startswith("compile-") else 600)

    def test_modal_partial_budget_uses_actual_missing_tasks(self):
        small = "screen-cuda-b1"
        groups = {"cuda": [small], "cuda-fixed": [k for k, _ in plan.isolated_tasks("cuda-fixed")]}
        clock = SimpleNamespace(now=0)
        budgets = {}

        def fake_run(cmd, **opts):
            request = json.loads(opts["input"])
            name = request["name"]
            self.assertEqual(request["keys"], groups[name])
            self.assertLessEqual(request["until"], 299)
            self.assertLessEqual(opts["timeout"], 600)
            budgets[name] = opts["timeout"]
            clock.now += opts["timeout"]
            return SimpleNamespace(returncode=0)

        checkpoint = Mock()
        with (patch.object(pilot.time, "monotonic", lambda: clock.now),
              patch.object(pilot.subprocess, "run", side_effect=fake_run)):
            self.assertEqual(pilot.supervise("in", "out", {}, groups, 300, checkpoint), [])
        self.assertEqual(checkpoint.commit.call_count, 2)
        self.assertEqual(list(budgets), list(groups))
        self.assertLess(budgets["cuda"], budgets["cuda-fixed"])
        self.assertAlmostEqual(clock.now, 300)

    def test_standalone_worker_preserves_all_limits(self):
        # 실제 생성하는 워커 소스 자체를 불러와 로컬 코드의 암묵적인 의존성도 확인한다.
        standalone = {"__file__": str(HERE / "modal_ort_plan.py")}
        exec(pilot._worker_source(), standalone)
        clock = SimpleNamespace(now=0)
        groups = standalone["pending"]([], pilot.SOFT_LIMIT)
        budgets = {}

        def fake_run(cmd, **opts):
            request = json.loads(opts["input"])
            budgets[request["name"]] = opts["timeout"]
            self.assertEqual(len(request["keys"]), 26)
            self.assertLessEqual(request["until"], pilot.SOFT_LIMIT - 1)
            self.assertLessEqual(opts["timeout"], 600)
            clock.now += opts["timeout"]
            return SimpleNamespace(returncode=0)

        with (patch.object(pilot.time, "monotonic", lambda: clock.now),
              patch.object(pilot.subprocess, "run", side_effect=fake_run)):
            self.assertEqual(standalone["supervise"]("in", "out", {}, groups, pilot.SOFT_LIMIT, Mock()), [])
        self.assertEqual(tuple(budgets), plan.ORT)
        self.assertAlmostEqual(clock.now, 1680)
        self.assertEqual(pilot.RESOURCES["timeout"], 1800)
        self.assertEqual(pilot.RESOURCES["retries"], 0)

    def test_provider_settings_survive_loader_and_local_evidence_checks(self):
        with fake_providers() as ort:
            for backend in plan.ORT:
                model, _, placement = ort.load(backend, PHOTOS)
                self.assertEqual(model.calls, [1, 2, 3, 4])
                self.assertEqual(model.bound, 4)
                self.assertTrue(model.settings["packaged"] and model.settings["compact"])
                _, task = next(plan.isolated_tasks(backend))
                item = dict(observed=dict(placement=placement), data={})
                session.check_evidence(task, dict(backend=backend), item)
                placement["det"]["use_tf32"] = True
                with self.assertRaises(ValueError):
                    session.check_evidence(task, dict(backend=backend), item)


class MissingSelectionTests(unittest.TestCase):
    def test_core_fallback_keeps_every_known_record_but_cannot_choose_winner(self):
        manifest = dict(onnx=False)
        state = dict(mode="L4", onnx=False, bundle=sweep.fingerprint(manifest))
        finalists = [["pixels", n] for n in (4, 3, 8)]
        core = dict(state=state, finalists=finalists, events=[])
        ranking = [dict(policy={"batch": 4}, blocked_by=[])]
        # 다른 차단 요인을 모두 빼고 결선 파일 누락만으로 승자가 억제되는지 확인한다.
        with (tempfile.TemporaryDirectory() as tmp, patch.object(session.bundle, "answers", return_value=([], {})),
              patch.object(session, "check_evidence"), patch.object(session.l4_score, "score", side_effect=lambda *a: {}),
              patch.object(session, "transition", side_effect=lambda *a: {}),
              patch.object(session.l4_score, "rank", return_value=ranking)):
            folder = Path(tmp)
            sweep.save(folder / "state.gz", state)
            sweep.save(folder / "core.gz", core)
            sweep.save(folder / "summary.gz", dict(state=state, events=[]))
            cases, tasks, _ = session.expected_tasks(folder, state, fallback=core)
            self.assertIn("final-pixels-b4", tasks)
            for key, task in tasks.items():
                sweep.save(folder / (key + ".json.gz"), dict(state=state, key=key, task=task,
                           config=cases[task["name"]], runtime=dict(device="fixture L4"), data={}, observed={}))
            result = session.collect(folder, manifest)
            self.assertEqual(result["events"], [{"missing": "selection.gz"}])
            self.assertEqual(result["finalists"], finalists)
            self.assertEqual(result["missing"], [])
            self.assertEqual(result["checked"], len(tasks))
            self.assertFalse(result["complete"])
            self.assertIsNone(result["winner"])
            self.assertFalse((folder / "selection.gz").exists())
            (folder / "selection.gz").write_bytes(b"\x1f\x8b")
            result = session.collect(folder, manifest)
            self.assertEqual(result["events"], [{"corrupt": "selection.gz"}])
            self.assertEqual(result["missing"], [])
            self.assertIsNone(result["winner"])
            self.assertEqual((folder / "selection.gz").read_bytes(), b"\x1f\x8b")

    def test_no_selection_or_core_ignores_only_known_finalists(self):
        manifest = dict(onnx=False)
        state = dict(mode="rehearsal", onnx=False, bundle=sweep.fingerprint(manifest))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            sweep.save(folder / "state.gz", state)
            for key, task in (next(plan.screening("direct")), next(plan.tasks("pixels", 4))):
                sweep.save(folder / (key + ".json.gz"), dict(state=state, key=key, task=task,
                           config=plan.variants()[task["name"]], runtime=dict(device="mock"),
                           data=dict(checked=task["n"])))
            report = session.collect(folder, manifest, rehearsal=True)
            self.assertEqual(report["checked"], 1)
            self.assertIn({"unverified": "final-pixels-b4.json.gz"}, report["events"])
            self.assertIsNone(report["winner"])
            for broken in (False, True):
                if broken:
                    (folder / "selection.gz").write_bytes(b"\x1f\x8b")
                (folder / "unknown.json.gz").write_bytes(b"\x1f\x8b")
                with self.assertRaisesRegex(ValueError, "예정한 실행"):
                    session.collect(folder, manifest, rehearsal=True)

    def test_invalid_core_finalists_are_not_used(self):
        manifest = dict(onnx=False)
        state = dict(mode="rehearsal", onnx=False, bundle=sweep.fingerprint(manifest))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            sweep.save(folder / "state.gz", state)
            sweep.save(folder / "core.gz", dict(state=state, events=[], finalists=[["fp32", n] for n in (4, 3, 8)]))
            with self.assertRaisesRegex(ValueError, "결선 후보"):
                session.collect(folder, manifest, rehearsal=True)


class CollectionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.state = pilot.state_for("fixture", PHOTOS)
        self.answers = [dict(k2=[], k3=[])] * plan.COUNT
        self.tasks = pilot.tasks()
        with fake_providers() as ort:
            self.placements = {name: ort.load(name, PHOTOS)[2] for name in plan.ORT}

    def score(self, folder, *previous):
        return pilot.collect(folder, self.state, self.answers, {}, previous=previous)

    def simulate_worker(self, name, completed=()):
        mount = self.root / name
        mount.mkdir()
        (mount / "build-id").write_text("fixture")

        def fake_children(inputs, folder, state, groups, deadline, checkpoint):
            for backend, keys in groups.items():
                runtime = dict(device="NVIDIA L4", onnxruntime="fixture")
                if backend.startswith("trt-"):
                    runtime["tensorrt"] = "fixture"
                for key in keys:
                    task = self.tasks[key]
                    # 503과 형식 오류만 넣어 모든 파일을 회수해도 합격이나 승자가 나오지 않게 한다.
                    if task["kind"] in ("screen", "validation"):
                        n, batch = task["n"], task["batch"]
                        times = [1] * ((n + batch - 1) // batch)
                        data = dict(predictions=[None] * n, model_ms=times, decode_ms=times)
                    else:
                        n = (task["rps"] * task["seconds"] if task["kind"] == "http"
                             else sum(rate * seconds for rate, seconds in plan.TRANSITION))
                        data = dict(batches={}, schedule_ok=True, planned=n, sent=n,
                                    records=[[(task["offset"] + i) % plan.COUNT, 503, 1, None, None] for i in range(n)])
                    item = dict(state=state, task=task, key=key, config=dict(backend=backend), runtime=runtime,
                                data=data, observed=dict(placement=self.placements[backend]))
                    sweep.save(folder / (key + ".json.gz"), item)
            return []

        with (patch.object(pilot, "HERE", mount), patch.object(pilot, "MOUNT", str(mount)),
              patch.object(pilot, "supervise", side_effect=fake_children)):
            pilot.worker(PHOTOS, self.state, completed, 30, Mock())
        return mount / "results"

    def test_all_results_need_a_matching_terminal_summary(self):
        folder = self.simulate_worker("full")
        report = self.score(folder)
        self.assertTrue(report["complete"])
        self.assertEqual(report["checked"], 104)
        self.assertIsNone(report["winner"])
        self.assertEqual(report["ranking"], [])
        path = folder / "summary.gz"
        summary = sweep.read(path)
        path.rename(folder / "summary.interrupted")
        incomplete = self.score(folder)
        self.assertFalse(incomplete["complete"])
        self.assertEqual(incomplete["events"], [{"missing": "summary.gz"}])
        sweep.save(path, dict(summary, written=103))
        self.assertFalse(self.score(folder)["complete"])

    def test_resume_validates_old_keys_but_counts_only_new_volume_writes(self):
        original = self.simulate_worker("original")
        key = "transition-trt-fp16-fixed-q1-split"
        path = original / (key + ".json.gz")
        path.rename(original / "lost.interrupted")
        partial = self.score(original)
        self.assertFalse(partial["complete"])
        self.assertEqual(partial["missing"], [key])
        self.assertTrue(partial["events"][0]["written_mismatch"])
        latest = self.simulate_worker("latest", partial["completed"])
        summary = sweep.read(latest / "summary.gz")
        self.assertEqual(summary["written"], 1)
        self.assertEqual(len(summary["completed_before"]), 103)
        self.assertFalse(self.score(latest)["complete"])
        recovered = self.score(latest, original)
        self.assertTrue(recovered["complete"])
        self.assertEqual(recovered["checked"], 104)
        self.assertEqual([a["checked"] for a in recovered["attempts"]], [103, 1])
        self.assertTrue(recovered["attempts"][0]["events"])
        self.assertEqual(recovered["events"], [])
        sweep.save(latest / "summary.gz", dict(summary, written=104))
        self.assertFalse(self.score(latest, original)["complete"])
        sweep.save(latest / "summary.gz", dict(summary, completed_before=[]))
        self.assertFalse(self.score(latest, original)["complete"])
        with self.assertRaises(ValueError):
            self.score(original, original)


if __name__ == "__main__":
    unittest.main()
