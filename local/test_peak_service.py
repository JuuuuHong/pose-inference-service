"""모델 파일, CUDA와 통신 없이 재검사 서비스의 설정과 시작 조건을 확인한다."""
import builtins
from collections import Counter
import os
from pathlib import Path
import sys
from threading import get_ident
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import peak_service as service
else:
    import peak_service as service


def _deps():
    pixels = NS(prepare_pixels=lambda img: NS(source=img, used=False))
    return {"numpy": NS(full=lambda shape, val, dtype: object(), uint8=object()),
            "inference.batch_pixels": pixels, "batch_pixels": pixels}


def _output(size):
    return [([[1., 2.]] * 133, [[1., 2., 3.]] * 133) for _ in range(size)]


def _placement():
    return {name: dict(direct=True, batch_pixels=True, half=half, folded=1,
                       converted_bytes=32 if half else 0, signals=list(service.peak_policy.SIGNALS) if half else [],
                       captured_batches={s: list(service.BATCHES) if half else [1] for s in ("det", "pose")})
            for name, half in (("fp16", True), ("fp32", False))}


class _Reference:
    def __init__(self):
        self.det_graph = NS(replays={1: 3})
        self.pose_graph = NS(replays={1: 5})
        self.broken = False

    def __call__(self, batch):
        self.thread = get_ident()
        self.det_graph.replays[1] += 1
        if not self.broken:
            self.pose_graph.replays[1] += 1
        return _output(len(batch))


class _Engine:
    batch_pixels = True

    def __init__(self, rule):
        self.rule = rule
        self.calls = []
        self.sizes = []
        self.change = None

    def __call__(self, images, *, prepared):
        for image, row in zip(images, prepared, strict=True):
            if row.source is not image or row.used:
                raise AssertionError("잘못된 입력 또는 재사용된 버퍼입니다.")
            row.used = True
        self.calls.append((len(images), get_ident()))
        self.sizes.append(len(images))
        results = _output(len(images))
        if self.change and len(images) == 3:
            self.change(results)
        return results

    def reset_counters(self):
        self.sizes.clear()

    def execution(self, sizes):
        counts = Counter(self.sizes)
        batches = {str(n): counts[n] for n in sizes}
        return dict(rule=self.rule, images=sum(self.sizes), completed=sum(self.sizes), selected=0, recomputed=0,
                    failures=0, batches=batches, graph_replays={
                        "fp16-det": batches, "fp16-pose": batches, "fp32-det": {"1": 0}, "fp32-pose": {"1": 0}})


class ConfigurationTests(unittest.TestCase):
    def test_server_matches_every_planned_policy(self):
        with patch.object(sys, "path", [str(Path(__file__).resolve().parent), *sys.path]):
            import l4_peaks
        seen = set()
        for key, task in l4_peaks.tasks().items():
            if task["kind"] != "transition":
                continue
            profile = task["name"]
            policy = key.rsplit("-", 1)[1]
            seen.add((profile, policy))
            cfg = task["policy"]
            env = dict(PEAK_PROFILE=profile, PEAK_POLICY=policy, MAX_PENDING_BATCHES=str(cfg["queue"]),
                       OVERLOAD_WAIT_MS=str(cfg["overload_wait_ms"]))
            model = _Engine(service.PROFILES[profile])
            with (self.subTest(profile=profile, policy=policy), patch.dict(sys.modules, _deps()),
                  patch.dict(os.environ, env, clear=True), patch.object(service, "create_app") as create,
                  patch.object(service, "load_model", return_value=(model, _Reference(), len, _placement())) as load):
                service.build_app()
                load.assert_called_once_with(profile)
                args, options = create.call_args
                self.assertIs(args[0], options.pop("pipeline"))
                self.assertIs(args[0].model, model)
                self.assertTrue(callable(options.pop("warmup")))
                self.assertEqual(options, dict(batch_size=cfg["batch"], wait_ms=2, adaptive_wait=True,
                                               pending_batches=cfg["queue"], admission_ms=cfg["admission_ms"],
                                               overload_wait_ms=cfg["overload_wait_ms"], overload_window_ms=100))
        self.assertEqual(len(seen), 14)
        self.assertEqual(service.SUPPORTED, seen)

    def test_unsupported_or_conflicting_settings_before_model_load(self):
        env = dict(PEAK_PROFILE="peak-margin", PEAK_POLICY="short")
        bad = [{}, {"PEAK_PROFILE": "peak-margin"}, dict(env, PEAK_PROFILE="margin"),
               dict(env, PEAK_POLICY="unknown"), dict(env, ORT_BACKEND="cpu"), dict(env, MATH_PROFILE="math-late")]
        for key in (*service.FIXED, "MAX_PENDING_BATCHES", "OVERLOAD_WAIT_MS"):
            bad.append(dict(env, **{key: "wrong"}))
        bad.extend(dict(PEAK_PROFILE=p, PEAK_POLICY=q) for p in service.PROFILES for q in service.POLICIES
                   if (p, q) not in service.SUPPORTED)
        with patch.object(service, "load_model") as load:
            for values in bad:
                with self.subTest(values=values), patch.dict(os.environ, values, clear=True), self.assertRaises(ValueError):
                    service.build_app()
        load.assert_not_called()

    def test_tf32_disabled_before_import_and_single_listener(self):
        torch = NS(cuda=NS(is_available=lambda: True, device_count=lambda: 1), set_num_threads=Mock())
        original = builtins.__import__
        observed = []

        def fake_import(name, *args, **kwargs):
            if name == "torch":
                observed.append(os.environ.get("NVIDIA_TF32_OVERRIDE"))
                return torch
            if name == "model":
                return NS(decode_jpeg=len)
            return original(name, *args, **kwargs)

        fast, reference = object(), _Reference()
        with (patch.dict(os.environ, PEAK_PROFILE="peak-margin", PEAK_POLICY="main", clear=True),
              patch.dict(sys.modules, _deps()), patch("builtins.__import__", side_effect=fake_import),
              patch.object(service.peak_runtime, "prepare", return_value=(fast, reference, _placement())),
              patch.object(service.peak_runtime, "Engine", return_value=_Engine("margin")) as make,
              patch.object(service.web, "run_app") as run, patch.object(service.logging, "basicConfig")):
            sys.modules.pop("torch", None)
            service.main()
        self.assertEqual(observed, ["0"])
        torch.set_num_threads.assert_called_once_with(2)
        make.assert_called_once_with(fast, reference, "margin")
        self.assertEqual(run.call_args.kwargs, dict(host="0.0.0.0", port=8080, access_log=None))

    def test_no_cpu_fallback_or_preloaded_torch(self):
        with patch.dict(sys.modules, torch=NS()), self.assertRaises(RuntimeError):
            service.load_model("peak-off")
        for n in (0, 2):
            torch = NS(cuda=NS(is_available=lambda: bool(n), device_count=lambda: n))
            with (patch.dict(os.environ, NVIDIA_TF32_OVERRIDE="0", clear=True), patch.dict(sys.modules),
                  patch("builtins.__import__", return_value=torch), self.assertRaisesRegex(RuntimeError, "CUDA")):
                sys.modules.pop("torch", None)
                service.load_model("peak-guard")


class WorkerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.model, self.reference, self.placement = _Engine("off"), _Reference(), _placement()
        for ctx in (patch.dict(sys.modules, _deps()), patch.dict(os.environ, PEAK_PROFILE="peak-off",
                                                               PEAK_POLICY="short", clear=True),
                    patch.object(service, "load_model", return_value=(self.model, self.reference, len, self.placement))):
            ctx.start()
            self.addCleanup(ctx.stop)

    async def test_worker_replays_both_precisions_even_when_off(self):
        app = service.build_app()
        self.assertEqual(self.model.calls, [])
        # 앱의 준비와 종료만 호출한다. 소켓을 열거나 요청을 송신하지 않는다.
        runner = service.web.AppRunner(app)
        try:
            await runner.setup()
            self.assertNotEqual(self.reference.thread, get_ident())
            self.assertEqual(self.model.calls, [(n, self.reference.thread) for n in service.BATCHES])
            self.assertEqual(self.model.sizes, [])
            self.assertEqual(self.reference.det_graph.replays[1], 4)
            self.assertEqual(self.reference.pose_graph.replays[1], 6)
        finally:
            await runner.cleanup()

    async def test_warmup_failure_aborts_startup(self):
        self.reference.broken = True
        app = service.build_app()
        app.freeze()
        try:
            with self.assertRaisesRegex(RuntimeError, "FP32"):
                await app.startup()
            self.assertEqual(self.model.calls, [])
        finally:
            await app.cleanup()

    async def test_incorrect_outputs_or_evidence_rejected(self):
        pipeline = service.DetectionPipeline(self.model)
        warmup = service.worker_warmup("peak-off", self.model, self.reference, pipeline, self.placement)
        for change in (lambda rows: rows.pop(), lambda rows: rows[0][1].pop(), lambda rows: rows[0][0][0].pop(),
                       lambda rows: rows[0][0][0].__setitem__(1, float("nan")), lambda rows: self.model.sizes.pop()):
            self.model.change = change
            with self.assertRaises((RuntimeError, ValueError)):
                warmup()
        self.model.change = None
        self.placement["fp32"]["captured_batches"]["det"] = []
        with self.assertRaises(ValueError):
            warmup()


if __name__ == "__main__":
    unittest.main()
