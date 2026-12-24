"""가중치와 네트워크 없이 두 엔진의 구성, 작업자 예열 및 초기화를 검증한다."""
import builtins
import sys
from threading import current_thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import dual_service as service
    from .test_dual_engine import Image, Model
    from inference.server import Batcher
else:
    import dual_service as service
    from test_dual_engine import Image, Model
    from server import Batcher


def _env(profile="dual-head", policy="split"):
    return dict(DUAL_PROFILE=profile, DUAL_POLICY=policy, DUAL_BACKEND="trt-dual", ORT_BACKEND="")


def _numpy():
    return SimpleNamespace(full=lambda *args, **kwargs: Image(1), uint8=object())


class DualServiceTests(unittest.TestCase):
    def test_all_profile_and_queue_bindings(self):
        with patch.object(service, "load") as load, patch.object(service, "create_app") as create:
            model, forward = Mock(), Mock()
            load.return_value = model, forward, len, {"warmup": len}
            for name, config in service.runtime.profiles().items():
                for suffix, option in service.runtime.policies(name):
                    with self.subTest(name=name, suffix=suffix):
                        env = _env(name, suffix)
                        self.assertIs(service.build_app(env), create.return_value)
                        self.assertEqual(env["NVIDIA_TF32_OVERRIDE"], "0")
                        load.assert_called_with(name, config, option["two_stage"])
                        create.assert_called_with(forward, len, on_arrival=model.on_arrival,
                            broken=model.broken, batch_size=option["batch"], pending_batches=option["queue"],
                            admission_ms=option["admission_ms"], adaptive_wait=True, wait_ms=2,
                            overload_wait_ms=option["overload_wait_ms"], overload_window_ms=100, warmup=len)
            self.assertEqual(create.call_count, 10)

    def test_unmeasured_overrides_and_changed_model(self):
        with patch.object(service, "load") as load:
            for key, value in (("DUAL_BACKEND", "trt-blend"), ("DUAL_PROFILE", "blend-head"),
                               ("DUAL_POLICY", "wait"), ("MAX_PENDING_BATCHES", "0"), ("BATCH_SIZE", "8"),
                               ("OVERLOAD_WAIT_MS", "8"), ("ORT_BACKEND", "cuda"), ("ROUTED_PROFILE", "blend-head"),
                               ("TWO_STAGE", "0"), ("ORT_PIPELINE", "0"), ("NVIDIA_TF32_OVERRIDE", "1"),
                               ("DETECTION_PREFETCH", "1"), ("PORT", "80"), ("ORT_THREADS", "3")):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    service.build_app(dict(_env(), **{key: value}))
            with self.assertRaises(ValueError):
                service.build_app(_env("dual-norm", "short"))
            actual = service.runtime.profiles()
            actual["dual-head"]["normal"]["optimization_level"] = True
            with patch.object(service.runtime, "profiles", return_value=actual), self.assertRaises(ValueError):
                service.build_app(_env())
            load.assert_not_called()

    def test_load_validates_both_builders(self):
        torch = Mock()
        torch.cuda.is_available.return_value = True
        torch.cuda.device_count.return_value = 1
        original = builtins.__import__

        def import_module(name, *args, **kwargs):
            return torch if name == "torch" else original(name, *args, **kwargs)

        decoder = SimpleNamespace(decode_jpeg=len)
        modules = {"fast_jpeg": decoder, "local.fast_jpeg": decoder, "numpy": _numpy()}
        with patch.dict(sys.modules, modules), patch.object(service.os, "environ", {"NVIDIA_TF32_OVERRIDE": "0"}):
            sys.modules.pop("torch", None)
            for name, config in service.runtime.profiles().items():
                models = [Model("normal"), Model("busy")]
                separate = name != "dual-head"
                with patch.object(service.ort_service, "_load_kernel", side_effect=models) as build, \
                        patch.object(builtins, "__import__", import_module):
                    model, forward, decode, options = service.load(name, config, separate)
                self.assertIsInstance(model, service.dual_engine.Engine)
                self.assertEqual(forward, model.estimate_poses if separate else model)
                self.assertIs(decode, len)
                self.assertEqual("detect" in options, separate)
                self.assertEqual("pose_warmup" in options, separate)
                self.assertEqual(build.call_count, 2)
                parts = service.runtime.parts(name)
                for mode, call in zip(("normal", "busy"), build.call_args_list, strict=True):
                    module, profile = parts[mode]
                    key, sample, threads = call.args
                    source = call.kwargs["runtime"]
                    factory = module.Engines if module is service.ort_service.trt_pipeline else module.Factory
                    self.assertEqual((key, len(sample), threads), (profile, 4, 2))
                    self.assertIs(source.Factory, factory)
                    self.assertEqual(source.profiles()[key], config[mode])
            torch.set_num_threads.assert_called_with(2)

    def test_import_or_tf32_before_load_rejected(self):
        args = "dual-head", service.runtime.profiles()["dual-head"], True
        with patch.dict(sys.modules, {"torch": object()}), self.assertRaises(RuntimeError):
            service.load(*args)
        with patch.object(service.os, "environ", {"NVIDIA_TF32_OVERRIDE": "1"}), self.assertRaises(RuntimeError):
            service.load(*args)


class _Trace(Model):
    def __init__(self, name):
        self.events = []
        super().__init__(name)

    def detect_people(self, images, mark=None):
        self.events.append(("det", len(images), current_thread().name))
        return super().detect_people(images, mark)

    def estimate_poses(self, rows, mark=None):
        self.events.append(("pose", len(rows), current_thread().name))
        return super().estimate_poses(rows, mark)


class WorkerTests(unittest.IsolatedAsyncioTestCase):
    async def test_warm_both_paths_on_server_threads_and_reset(self):
        for separate in (False, True):
            normal, busy = _Trace("normal"), _Trace("busy")
            engine = service.dual_engine.Engine(normal, busy)
            forward = engine.estimate_poses if separate else engine
            batcher = Batcher(forward, **service.worker_warmup(engine, 4, separate))
            with patch.dict(sys.modules, {"numpy": _numpy()}):
                lifecycle = batcher.lifespan(None)
                try:
                    await anext(lifecycle)
                    for model in (normal, busy):
                        for stage in ("det", "pose"):
                            events = [(n, thread) for op, n, thread in model.events if op == stage]
                            source = "pose" if separate and stage == "pose" else "inference"
                            self.assertEqual(events, [(n, source + "_0") for n in range(1, 5)])
                    evidence = engine.execution([])
                    self.assertEqual(evidence["batches"], dict(normal={}, busy={}))
                    self.assertEqual(evidence["routes"]["arrivals"], 0)
                    self.assertEqual(evidence["routes"]["final"], "normal")
                finally:
                    await lifecycle.aclose()

    async def test_warmup_must_reach_busy_engine(self):
        model = service.dual_engine.Engine(Model("normal"), Model("busy"))
        batcher = Batcher(model.estimate_poses, **service.worker_warmup(model, 4, True))
        with patch.dict(sys.modules, {"numpy": _numpy()}), patch.object(model, "on_arrival"):
            with self.assertRaisesRegex(RuntimeError, "예열 기록"):
                await anext(batcher.lifespan(None))
        self.assertFalse(hasattr(batcher, "worker"))

    async def test_warmup_failure_blocks_startup(self):
        busy = Model("busy")
        model = service.dual_engine.Engine(Model("normal"), busy)
        batcher = Batcher(model, **service.worker_warmup(model, 4, False))
        with patch.dict(sys.modules, {"numpy": _numpy()}), patch.object(busy, "estimate_poses", return_value=[]):
            with self.assertRaises(ValueError):
                await anext(batcher.lifespan(None))
        self.assertFalse(hasattr(batcher, "worker"))


if __name__ == "__main__":
    unittest.main()
