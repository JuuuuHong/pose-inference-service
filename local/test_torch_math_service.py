"""CUDA, 모델 파일, 실제 네트워크 없이 서비스의 설정과 준비 시점을 확인한다."""
import builtins
from collections import Counter
import os
import sys
from threading import get_ident
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from aiohttp.test_utils import TestClient, TestServer

if __package__:
    from . import torch_math_service as service
else:
    import torch_math_service as service


class Predictor:
    batch_pixels = True

    def __init__(self):
        self.calls = []
        self.threads = []
        self.sizes = []
        self.invalid = None

    def reset_counters(self):
        self.sizes.clear()

    def __call__(self, images, *, prepared):
        for image, value in zip(images, prepared, strict=True):
            if value.source is not image or value.used:
                raise AssertionError("다른 요청의 버퍼이거나 중복 소비된 입력")
            value.used = True
        self.threads.append(get_ident())
        self.calls.append(len(images))
        self.sizes.append(len(images))
        outputs = [([[v, 1]] * 133, [[v, 2, 3]] * 133) for v in images]
        if self.invalid and len(images) == 3:
            self.invalid(outputs)
        return outputs

    def execution(self, sizes):
        counts = Counter(self.sizes)
        return dict(images=sum(self.sizes), batches={str(k): v for k, v in counts.items()},
                    graph_replays={stage: {str(k): counts[k] for k in sizes} for stage in ("det", "pose")})


def placement(name):
    # 실제 CUDA 측정과 분리된 최소 모형이다. 과제 정답이나 사진을 쓰지 않는다.
    cfg = service.torch_math.profiles()[name]

    def row(enabled):
        return dict(calls=1, mac_per_image=10, tf32_allowed=enabled)

    return dict(profile=name, **cfg, tf32_override=os.environ.get("NVIDIA_TF32_OVERRIDE"),
                matmul_tf32=False, channels_last=True, dtype="float32", folded=2,
                captured_batches=list(service.BATCHES), conv={
                    "det": {"backbone/3x3": row(name in ("math-features", "math-spatial")),
                            "neck/3x3": row(cfg["tf32"]),
                            "hidden/3x3": row(name in ("math-spatial", "math-late")),
                            "output/other": row(False)},
                    "pose": {"backbone/other": row(cfg["tf32"]), "output/other": row(False)}})


def fake_dependencies():
    pixels = NS(prepare_pixels=lambda v: NS(source=v, used=False))
    return {"numpy": NS(full=lambda shape, val, dtype: val, uint8=object()),
            "inference.batch_pixels": pixels, "batch_pixels": pixels}


class StartTests(unittest.TestCase):
    def test_profiles_and_empty_docker_override(self):
        for name, config in service.torch_math.profiles().items():
            for value in ("", None):
                env = dict(MATH_PROFILE=name, **service.FIXED)
                if value is not None:
                    env["NVIDIA_TF32_OVERRIDE"] = value
                self.assertEqual(service.configure_math(env), name)
                if config["tf32"]:
                    self.assertNotIn("NVIDIA_TF32_OVERRIDE", env)
                else:
                    self.assertEqual(env["NVIDIA_TF32_OVERRIDE"], "0")
                self.assertEqual(service.configure_math(env), name)

    def test_conflicts_rejected_before_model_load(self):
        bad = [dict(MATH_PROFILE="unknown"), {}, dict(MATH_PROFILE="math-late", NVIDIA_TF32_OVERRIDE="0"),
               dict(MATH_PROFILE="math-tuned", NVIDIA_TF32_OVERRIDE="1"),
               dict(MATH_PROFILE="math-features", TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="1")]
        bad.extend(dict(MATH_PROFILE="math-tuned", **{key: "wrong"}) for key in service.FIXED)
        with patch.object(service, "load_model") as load:
            for env in bad:
                with self.subTest(env=env), patch.dict(os.environ, env, clear=True), self.assertRaises(ValueError):
                    service.build_app()
            load.assert_not_called()

    def test_override_applied_before_torch_import_and_fixed_bind(self):
        real_import = builtins.__import__
        observed = []
        torch = NS(cuda=NS(is_available=lambda: True, device_count=lambda: 1), set_num_threads=Mock())

        def fake_import(name, *args, **kwargs):
            if name == "torch":
                observed.append(os.environ.get("NVIDIA_TF32_OVERRIDE"))
                return torch
            if name == "model":
                return NS(decode_jpeg=lambda b: b[-1])
            return real_import(name, *args, **kwargs)

        for profile, expected in (("math-features", None), ("math-tuned", "0")):
            with (patch.dict(sys.modules, fake_dependencies()),
                  patch.dict(os.environ, MATH_PROFILE=profile, NVIDIA_TF32_OVERRIDE="", clear=True),
                  patch.object(service.torch_math, "prepare",
                               side_effect=lambda name, batches: (Predictor(), placement(name))) as prepare,
                  patch.object(service.web, "run_app") as run, patch.object(service.logging, "basicConfig"),
                  patch("builtins.__import__", side_effect=fake_import)):
                sys.modules.pop("torch", None)
                service.main()
                self.assertEqual(observed[-1], expected)
                prepare.assert_called_once_with(profile, batches=(1, 2, 3, 4))
                torch.set_num_threads.assert_called_with(2)
                self.assertEqual(run.call_args.kwargs, dict(host="0.0.0.0", port=8080, access_log=None))

    def test_preloaded_torch_or_missing_gpu_never_uses_cpu(self):
        with patch.dict(sys.modules, torch=NS()), self.assertRaises(RuntimeError):
            service.load_model("math-tuned")
        for n in (0, 2):
            torch = NS(cuda=NS(is_available=lambda: bool(n), device_count=lambda: n))
            with (patch.dict(sys.modules), patch.object(service.torch_math, "prepare") as prepare,
                  patch("builtins.__import__", return_value=torch), self.assertRaisesRegex(RuntimeError, "CUDA")):
                sys.modules.pop("torch", None)
                service.load_model("math-tuned")
            prepare.assert_not_called()

    def test_model_error_prevents_listener(self):
        with (patch.dict(os.environ, MATH_PROFILE="math-tuned", clear=True),
              patch.object(service, "load_model", side_effect=RuntimeError("기동 실패")) as load,
              patch.object(service.logging, "basicConfig"), patch.object(service.web, "run_app") as run,
              self.assertRaisesRegex(RuntimeError, "기동 실패")):
            service.main()
        run.assert_not_called()
        load.assert_called_once_with("math-tuned")

    def test_exact_settings_reach_existing_server(self):
        model = Predictor()

        def load(name):
            return model, len, placement(name)

        with (patch.dict(os.environ, MATH_PROFILE="math-spatial", clear=True),
              patch.dict(sys.modules, fake_dependencies()), patch.object(service, "load_model", side_effect=load),
              patch.object(service, "create_app") as create):
            service.build_app()
            args, options = create.call_args
            self.assertIs(args[0], options.pop("pipeline"))
            self.assertIs(args[0].model, model)
            self.assertTrue(callable(options.pop("warmup")))
            self.assertEqual(options, dict(batch_size=4, pending_batches=1, wait_ms=2, adaptive_wait=True,
                                           admission_ms=0, overload_wait_ms=0, overload_window_ms=100))


class HttpTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.model = Predictor()
        for context in (patch.dict(os.environ, MATH_PROFILE="math-late", clear=True),
                        patch.dict(sys.modules, fake_dependencies()),
                        patch.object(service, "load_model", side_effect=self.load)):
            context.start()
            self.addCleanup(context.stop)

    def load(self, name):
        return self.model, lambda b: b[-1], placement(name)

    async def test_health_only_after_worker_verified_all_batches(self):
        app = service.build_app()
        self.assertEqual(self.model.calls, [])
        async with TestClient(TestServer(app, host="127.0.0.1")) as client:
            self.assertEqual((await client.get("/health")).status, 200)
            self.assertEqual(self.model.calls, [1, 2, 3, 4])
            self.assertEqual(self.model.sizes, [])
            for value in (19, 38):
                request_id = str(value)
                response = await client.post("/infer", data=b"\xff\xd8" + bytes([value]),
                                             headers={"X-Request-Id": request_id})
                self.assertEqual(response.status, 200)
                result = await response.json()
                self.assertEqual(result["request_id"], request_id)
                self.assertEqual(result["keypoints_2d"][0], [value, 1])
                self.assertEqual(result["keypoints_3d"][0], [value, 2, 3])
            self.assertEqual(self.model.sizes, [1, 1])
            self.assertEqual(len(set(self.model.threads)), 1)
            self.assertNotIn(get_ident(), self.model.threads)
            self.assertEqual((await client.post("/infer", data=b"\xff\xd8")).status, 400)

    async def test_warmup_mismatch_never_opens_socket(self):
        for failure in (lambda out: out.pop(), lambda out: out[0][0].pop(),
                        lambda out: out[0][1][0].pop(), lambda out: out[1][0][0].append(0),
                        lambda out: out[1][1][1].__setitem__(0, float("nan")),
                        lambda out: self.model.sizes.pop()):
            self.model = Predictor()
            self.model.invalid = failure
            app = service.build_app()
            socket_factory = Mock()
            server = TestServer(app, host="127.0.0.1", socket_factory=socket_factory)
            try:
                with self.assertRaises((RuntimeError, ValueError)):
                    await server.start_server()
                socket_factory.assert_not_called()
            finally:
                await server.close()
                await app.cleanup()


if __name__ == "__main__":
    unittest.main()
