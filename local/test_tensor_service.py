"""별도 환경 사전과 모의 엔진으로 TF32 프로세스 설정 및 서버 작업자 예열을 확인한다."""
import builtins
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import sys
from threading import current_thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import tensor_service as service
else:
    import tensor_service as service


def _env(profile="tensor-both", policy="split"):
    return dict(TENSOR_PROFILE=profile, TENSOR_POLICY=policy, ORT_BACKEND="", NVIDIA_TF32_OVERRIDE="")


class _Model:
    rule = "off"
    reference = None

    def __init__(self):
        self.events = []
        self.checked = []
        self.reset_counters()

    def reset_counters(self):
        self.calls = {"det": Counter(), "pose": Counter()}

    def detect_people(self, images):
        self.events.append(("det", len(images), current_thread().name))
        self.calls["det"][len(images)] += 1
        return list(images)

    def estimate_poses(self, rows):
        self.events.append(("pose", len(rows), current_thread().name))
        self.calls["pose"][len(rows)] += 1
        return list(rows)

    def __call__(self, images):
        return self.estimate_poses(self.detect_people(images))

    def execution(self, sizes):
        self.checked.append(tuple(sizes))
        return dict(reference=None, fallback=dict(rule="off"), fast={
            stage: dict(batches=dict(counts), graph_replays=dict(counts)) for stage, counts in self.calls.items()})


@contextmanager
def _device(env, model, *, devices=1):
    """실제 환경 변수나 GPU를 건드리지 않고 torch를 읽는 바로 그 순간의 설정만 기록한다."""
    torch = Mock()
    torch.cuda.is_available.return_value = devices > 0
    torch.cuda.device_count.return_value = devices
    seen = []
    original = builtins.__import__

    def importing(name, *args, **kwargs):
        if name == "torch":
            seen.append((service.OVERRIDE in env, env.get(service.OVERRIDE)))
            return torch
        return original(name, *args, **kwargs)

    decoder = SimpleNamespace(decode_jpeg=len)
    numpy = SimpleNamespace(full=lambda *args, **kwargs: object(), uint8=object())
    modules = {"numpy": numpy, "fast_jpeg": decoder, "local.fast_jpeg": decoder}
    with patch.dict(sys.modules, modules), patch.object(service, "os", SimpleNamespace(environ=env)), \
            patch.object(service.ort_service, "_load_kernel", return_value=model) as build, \
            patch.object(builtins, "__import__", importing):
        sys.modules.pop("torch", None)
        yield build, seen, torch


class ConfigurationTests(unittest.TestCase):
    def test_profiles_and_policy_match_l4_tasks(self):
        with patch.object(sys, "path", [*sys.path, str(Path(__file__).resolve().parent)]):
            import l4_tensor
        tasks = {k: v for k, v in l4_tensor.tasks().items() if v["kind"] == "transition"}
        self.assertEqual(len(tasks), 11)
        for name, config in service.runtime.profiles().items():
            for suffix, policy in service.runtime.policies(name):
                expected = tasks.pop(f"transition-{name}-{suffix}")
                self.assertEqual(expected["policy"], policy)
                env = dict(TENSOR_PROFILE=name, TENSOR_POLICY=suffix)
                self.assertEqual(service.configure(env), (name, l4_tensor.configurations()[name], policy))
                if config["group"] in l4_tensor.TF32_GROUPS:
                    self.assertNotIn(service.OVERRIDE, env)
                else:
                    self.assertEqual(env[service.OVERRIDE], "0")
        self.assertFalse(tasks)

    def test_explicit_override_is_never_removed(self):
        for name, config in service.runtime.profiles().items():
            for override in ("0", "1", None, False):
                env = dict(_env(name), NVIDIA_TF32_OVERRIDE=override)
                before = env.copy()
                if not service.runtime.tf32(config) and override == "0":
                    service.configure(env)
                else:
                    with self.assertRaises(ValueError):
                        service.configure(env)
                self.assertEqual(env, before)

    def test_invalid_environment_before_load(self):
        with patch.object(service, "load") as load:
            for k, v in (("TENSOR_PROFILE", "missing"), ("TENSOR_POLICY", "buffer"), ("ORT_BACKEND", "cuda"),
                         ("TWO_STAGE", "0"), ("ORT_PIPELINE", "0"), ("MAX_PENDING_BATCHES", "0"),
                         ("ORT_THREADS", "4"), ("BATCH_SIZE", "2"), ("DETECTION_PREFETCH", "1"),
                         ("MATH_PROFILE", "math-tuned"), ("DUAL_PROFILE", "dual-head"), ("PORT", "80"),
                         ("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "1")):
                env = dict(_env(), **{k: v})
                with self.subTest(k=k), self.assertRaises(ValueError):
                    service.build_app(env)
                self.assertEqual(env[service.OVERRIDE], "")
            with self.assertRaises(ValueError):
                service.build_app(_env("tensor-pair", "main"))
            load.assert_not_called()

    def test_preloaded_torch_or_mismatched_process(self):
        for name in ("tensor-det", "tensor-float"):
            env = _env(name)
            with _device(env, _Model()) as (build, seen, _):
                # 검사 사전의 값만 바꿔 실제 프로세스의 잘못된 설정을 덮을 수 없다.
                with self.assertRaises(RuntimeError):
                    service.build_app(env.copy())
                with patch.dict(sys.modules, {"torch": object()}), self.assertRaises(RuntimeError):
                    service.build_app()
                self.assertEqual(env[service.OVERRIDE], "")
                self.assertFalse(seen)
                build.assert_not_called()

    def test_exactly_one_device_and_no_reference(self):
        for n in (0, 2):
            with _device(_env(), _Model(), devices=n) as (build, _, _):
                with self.assertRaises(RuntimeError):
                    service.build_app()
                build.assert_not_called()
        model = _Model()
        model.reference = object()
        with _device(_env("tensor-float"), model), self.assertRaises(RuntimeError):
            service.build_app()

    def test_shared_kernel_verifies_each_stage(self):
        with patch.object(sys, "path", [*sys.path, str(Path(__file__).resolve().parent)]):
            from test_l4_tensor_report import fixture

        # 보고서용 모의 기록의 튜플을 복원하여 서비스의 실제 엔진 검사에 통과시킨다.
        for name in service.runtime.profiles():
            env = _env(name)
            _, config, _ = service.configure(env)
            sample = [object()] * config["maximum"]
            placement = fixture(name)["observed"]["placement"]
            for info in placement["fast"].values():
                info["profile"] = tuple(map(tuple, info["profile"]))
            model, direct = _Model(), Mock()
            with (self.subTest(profile=name),
                  patch.dict(sys.modules, {"direct_trt": direct, "local.direct_trt": direct}),
                  patch.object(service.ort_service, "os", SimpleNamespace(environ=env)),
                  patch.object(service.runtime.Factory, "prepare", return_value=(model, placement))):
                def load():
                    return service.ort_service._load_kernel(name, sample, 2, runtime=service.runtime)

                self.assertIs(load(), model)
                direct.EnginePool.assert_called_once_with(max_engines=2)
                with patch.dict(env, {service.OVERRIDE: "1"}), self.assertRaises(RuntimeError):
                    load()
                for stage, info in placement["fast"].items():
                    with patch.dict(info, tf32=not info["tf32"]), self.assertRaisesRegex(RuntimeError, stage):
                        load()
                    with patch.dict(info["runtime"]), self.assertRaisesRegex(RuntimeError, stage):
                        del info["runtime"]["tf32_override"]
                        load()
                    if config[stage + "_scope"]:
                        receipt = info["selective"]["receipt"]
                        with patch.dict(receipt, scope="invalid"), self.assertRaisesRegex(RuntimeError, stage):
                            load()


class WorkerTests(unittest.IsolatedAsyncioTestCase):
    async def test_each_profile_on_real_server_threads(self):
        for name, config in service.runtime.profiles().items():
            for suffix, policy in service.runtime.policies(name):
                model = _Model()
                with self.subTest(name=name, policy=suffix), _device(_env(name, suffix), model) as (build, seen, torch):
                    app = service.build_app()
                    self.assertEqual(seen, [(False, None)] if service.runtime.tf32(config) else [(True, "0")])
                    torch.set_num_threads.assert_called_once_with(2)
                    build.assert_called_once()
                    key, images, threads = build.call_args.args
                    self.assertEqual((key, len(images), threads), (name, policy["batch"], 2))
                    self.assertIs(build.call_args.kwargs["runtime"], service.runtime)
                    app.freeze()
                    try:
                        await app.startup()
                        sizes = tuple(range(1, policy["batch"] + 1))
                        self.assertEqual(model.checked, [sizes])
                        self.assertFalse(any(model.calls.values()))
                        for stage in ("det", "pose"):
                            prefix = "pose" if policy["two_stage"] and stage == "pose" else "inference"
                            calls = [(n, thread) for op, n, thread in model.events if op == stage]
                            self.assertEqual(calls, [(n, prefix + "_0") for n in sizes])
                    finally:
                        await app.cleanup()

    async def test_missing_replay_prevents_startup(self):
        for suffix in ("main", "split"):
            model = _Model()
            execution = model.execution

            def broken(sizes):
                stats = execution(sizes)
                stats["fast"]["pose"]["graph_replays"].pop(1)
                return stats

            model.execution = broken
            with _device(_env("tensor-both", suffix), model):
                app = service.build_app()
                app.freeze()
                try:
                    with self.assertRaisesRegex(RuntimeError, "그래프"):
                        await app.startup()
                finally:
                    await app.cleanup()


if __name__ == "__main__":
    unittest.main()
