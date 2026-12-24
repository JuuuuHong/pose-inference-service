"""가중치와 GPU 없이 ONNX 서버 기동 조건 및 HTTP 동작을 확인한다."""
import os
import tempfile
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

from aiohttp.test_utils import TestClient, TestServer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ort_service
import ort_context
import check_service


class ServiceTests(unittest.TestCase):
    def test_split_configuration_delivers_the_two_matching_models(self):
        model, decode = Mock(), Mock()
        with (patch.object(ort_service, "load_model", return_value=(model, decode)) as load,
              patch.object(ort_service, "create_app") as create):
            for env in (dict(ORT_PIPELINE="2"), dict(ORT_PIPELINE="1", MAX_PENDING_BATCHES="0")):
                with self.assertRaises(ValueError):
                    ort_service.build_app(env)
            load.assert_not_called()
            ort_service.build_app(dict(ORT_PIPELINE="1"))
            self.assertEqual(create.call_args.args, (model.estimate_poses, decode))
            self.assertIs(create.call_args.kwargs["detect"], model.detect_people)

    def test_interrupted_docker_create_only_recovers_its_own_probe(self):
        with tempfile.TemporaryDirectory() as td, patch.object(check_service, "docker") as docker:
            path = Path(td) / "missing.cid"
            cid = "a" * 64
            label = "motiphysio.probe=abcd"
            docker.return_value = cid
            self.assertEqual(check_service.probe_container(path, label), cid)
            docker.assert_called_once_with("ps", "-aq", "--no-trunc", "--filter", "label=" + label, timeout=12)
            docker.return_value = cid + "\n" + "b"*64
            with self.assertRaises(RuntimeError):
                check_service.probe_container(path, label)
            docker.side_effect = ["", *([cid] * 5), "", ""]
            with patch.object(check_service.time, "sleep"):
                check_service.stop(cid)
            self.assertEqual(docker.call_args_list[-2].args, ("rm", "-f", cid))

    def test_docker_auto_removal_race_checks_actual_disappearance(self):
        cid = "c" * 64
        with patch.object(check_service, "docker") as docker, patch.object(check_service.time, "sleep"):
            docker.side_effect = ["", *([cid] * 5), RuntimeError("removal already in progress"), cid, ""]
            check_service.stop(cid)
            docker.side_effect = ["", *([cid] * 5), RuntimeError("removal already in progress"), *([cid] * 20)]
            with self.assertRaisesRegex(RuntimeError, "남아"):
                check_service.stop(cid)

    def test_build_files_exclude_photos_answers_and_unrelated_sources(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td).resolve()
            app = base / "container"
            app.mkdir()
            for name in (*ort_context.FILES, "batch_pixels.py", "server.py", "Dockerfile.ort",
                         "data/example.jpg", "data/practice_answers_v1.jsonl", "credentials.env"):
                path = base / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("test")
            with patch.object(ort_context, "HERE", base), patch.object(ort_context, "INFERENCE", base):
                files = ort_context.stage(app)
                self.assertEqual(set(files), set(ort_context.FILES) | {"Dockerfile", "batch_pixels.py", "server.py"})
                self.assertEqual(len(files), 30)
                self.assertTrue({"trt_accuracy.py", "mixed_runtime.py", "kernel_runtime.py", "flow_runtime.py"}
                                .issubset(files))
                self.assertNotIn("flow_stats.py", files)
                self.assertTrue({"trt_stream.py", "finish_runtime.py"}.issubset(files))
                self.assertTrue({"trt_pipeline.py", "trt_selective.py", "trt_precision.py",
                                 "fast_jpeg.py", "confidence_rules.py"}.issubset(files))
                self.assertFalse(any(name.startswith(("l4_", "test_")) for name in files))
                self.assertIn("ort_fastpath.py", files)
                self.assertIn("direct_trt.py", files)
                self.assertIn("tie_order.py", files)
                self.assertIn("onnx_fixed.py", files)
                self.assertIn("onnx_best.py", files)
                self.assertIn("results/onnx-compact/det.onnx", files)
                self.assertIn("results/onnx-compact/pose.onnx", files)
                self.assertFalse((app / "data").exists())
                self.assertFalse((app / "credentials.env").exists())
                with self.assertRaises(ValueError):
                    ort_context.stage(app)

    def test_invalid_options_rejected_before_model_creation(self):
        with patch.object(ort_service, "load_model") as load:
            for key, value in (("BATCH_SIZE", "0"), ("BATCH_SIZE", "33"), ("ORT_BACKEND", "trt"),
                               ("ORT_THREADS", "65"), ("ORT_THREADS", "0"), ("ADAPTIVE_WAIT", "yes"),
                               ("DETECTION_PREFETCH", "1"), ("WAIT_MS", "abc"), ("ADMISSION_MS", "-1"),
                               ("ADMISSION_MS", "2001")):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    ort_service.build_app({key: value})
            load.assert_not_called()

    def test_runtime_settings_are_forwarded(self):
        env = dict(ORT_BACKEND="trt-fp16", BATCH_SIZE="8", ORT_THREADS="4", MAX_PENDING_BATCHES="0",
                   ADAPTIVE_WAIT="1", OVERLOAD_WAIT_MS="35", OVERLOAD_WINDOW_MS="90", WAIT_MS="0.5")
        model, decode = Mock(), Mock()
        with (patch.object(ort_service, "load_model", return_value=(model, decode)) as load,
              patch.object(ort_service, "create_app") as create):
            self.assertIs(ort_service.build_app(env), create.return_value)
            load.assert_called_once_with("trt-fp16", 8, 4)
            warmup = create.call_args.kwargs["warmup"]
            self.assertTrue(callable(warmup))
            create.assert_called_once_with(model, decode, batch_size=8, pending_batches=0, wait_ms=.5,
                                           adaptive_wait=True, overload_wait_ms=35, overload_window_ms=90,
                                           warmup=warmup, pose_warmup=None)

    def test_worker_warmup_uses_all_partial_batches_and_second_thread(self):
        model = Mock()
        model.detect_people.side_effect = lambda items: list(range(len(items)))
        model.estimate_poses.side_effect = lambda boxes: list(boxes)
        callbacks = ort_service.worker_warmup(model, 4, True)
        with patch.dict(sys.modules, numpy=Mock()):
            boxes = callbacks["warmup"]()
        model.estimate_poses.assert_not_called()
        callbacks["pose_warmup"](boxes)
        self.assertEqual([len(c.args[0]) for c in model.estimate_poses.call_args_list], [1, 2, 3, 4])
        with self.assertRaises(RuntimeError):
            callbacks["pose_warmup"]([[]])

    def test_direct_engine_is_explicit_and_capture_is_separate(self):
        direct, model, native = Mock(), Mock(), Mock()
        direct.prepare.return_value = (model, dict(det={}, pose={}))
        modules = dict(direct_trt=direct, onnx_bench=Mock(), native_cpu=native, numpy=Mock(), torch=Mock())
        with patch.dict(sys.modules, modules):
            for backend, batches in zip(ort_service.DIRECT, ((), (1,2,3,4)), strict=True):
                self.assertEqual(ort_service.load_model(backend, 4, 2), (model, native.decode_jpeg))
                self.assertEqual(direct.prepare.call_args.kwargs["capture_batches"], batches)
                self.assertEqual(direct.prepare.call_args.kwargs["optimum"], 4)
                with self.assertRaises(ValueError):
                    ort_service.build_app(dict(ORT_BACKEND=backend, BATCH_SIZE="8"))
            modules["onnx_bench"].prepare.assert_not_called()

    def test_kernel_service_dispatches_to_the_shared_builder_and_checks_maximum(self):
        for runtime in ort_service.BUILDERS:
            self.check_shared_builder(runtime)

    def check_shared_builder(self, runtime):
        from test_startup_review import synthetic

        model, decoder = Mock(), Mock()
        modules = dict(onnx_bench=Mock(), native_cpu=Mock(), fast_jpeg=Mock(decode_jpeg=decoder),
                       direct_trt=Mock(), numpy=Mock(), torch=Mock())
        with (patch.dict(sys.modules, modules), patch.object(runtime.Factory, "prepare_parts") as prepare,
              patch.object(ort_service, "create_app") as create):
            for backend, name in runtime.SERVICES.items():
                with self.subTest(backend=backend):
                    profile = runtime.profiles()[name]
                    placement, = synthetic(backend)["placements"].values()
                    fast = placement["fast"]
                    for info in fast.values():
                        # 메모리에 있는 프로파일은 JSON 변환 전의 튜플이다.
                        info["profile"] = tuple(map(tuple, info["profile"]))
                    prepare.return_value = model, dict(fast=fast)
                    env = dict(ORT_BACKEND=backend, BATCH_SIZE=str(profile["maximum"]))
                    ort_service.configure_math(env)
                    self.assertEqual(env["NVIDIA_TF32_OVERRIDE"], "0")
                    prepare.reset_mock()
                    with self.assertRaises(ValueError):
                        ort_service.build_app(dict(env, BATCH_SIZE="3"))
                    prepare.assert_not_called()
                    ort_service.build_app(env)
                    prepare.assert_called_once_with(profile)
                    self.assertEqual(create.call_args.args, (model, decoder))
                    self.assertEqual(create.call_args.kwargs["batch_size"], profile["maximum"])
                    modules["direct_trt"].EnginePool.assert_called_with(max_engines=2)
                    create.reset_mock()
                    for change in ({"optimization_level": True}, {"optimum": 0}, {"precision": "fp8"}):
                        with patch.dict(fast["pose"]["options"], change), self.assertRaises(RuntimeError):
                            ort_service.build_app(env)
                    for field in ("engine_reused", "inspected_batch", "captured_batches", "profile", "options"):
                        with patch.dict(fast["det"]), self.assertRaisesRegex(RuntimeError, "det"):
                            del fast["det"][field]
                            ort_service.build_app(env)
                    if profile["pose_scope"] is not None:
                        with patch.dict(fast["pose"]), self.assertRaisesRegex(RuntimeError, "pose"):
                            del fast["pose"]["selective"]
                            ort_service.build_app(env)
                    create.assert_not_called()
            modules["onnx_bench"].prepare.assert_not_called()

    def test_flow_service_only_starts_with_planned_policy(self):
        runtime = ort_service.flow_runtime
        model, decoder = Mock(), Mock()
        checked = 0
        with (patch.object(ort_service, "load_model", return_value=(model, decoder)) as load,
              patch.object(ort_service, "create_app") as create):
            for backend, name in runtime.SERVICES.items():
                for label, policy in runtime.policies(name):
                    with self.subTest(backend=backend, policy=label):
                        checked += 1
                        env = dict(ORT_BACKEND=backend, BATCH_SIZE=str(policy["batch"]),
                                   ORT_PIPELINE=str(int(policy["two_stage"])), MAX_PENDING_BATCHES=str(policy["queue"]),
                                   OVERLOAD_WAIT_MS=str(policy["overload_wait_ms"]))
                        ort_service.build_app(env)
                        options = create.call_args.kwargs
                        self.assertEqual(options["pending_batches"], policy["queue"])
                        self.assertEqual(options["overload_wait_ms"], policy["overload_wait_ms"])
                        self.assertEqual("detect" in options, policy["two_stage"])
                        self.assertEqual(callable(options["pose_warmup"]), policy["two_stage"])
                        load.reset_mock()
                        for change in (dict(ORT_THREADS="3"), dict(ADMISSION_MS="1"), dict(WAIT_MS="3"),
                                       dict(OVERLOAD_WAIT_MS="10"), dict(OVERLOAD_WINDOW_MS="75"),
                                       dict(ADAPTIVE_WAIT="0"), dict(MAX_PENDING_BATCHES="3")):
                            with self.assertRaises(ValueError):
                                ort_service.build_app(dict(env, **change))
                        if name not in runtime.BUFFERED:
                            with self.assertRaises(ValueError):
                                ort_service.build_app(dict(env, MAX_PENDING_BATCHES="2", ORT_PIPELINE="1",
                                                           OVERLOAD_WAIT_MS="0"))
                        load.assert_not_called()
        self.assertEqual(checked, 18)

    def test_same_engine_profiles_as_measurement(self):
        model, native, builder = Mock(), Mock(), Mock()
        receipt = dict(fast={name: dict(engine_sha256="a" * 64) for name in ("det", "pose")})
        builder.return_value.prepare.return_value = (model, receipt)
        modules = dict(onnx_bench=Mock(), native_cpu=native, numpy=Mock(), torch=Mock())
        with (patch.dict(sys.modules, modules), patch.object(ort_service.trt_pipeline, "Engines", builder),
              patch.object(ort_service, "create_app") as create):
            for backend, profile in ort_service.TUNED.items():
                size = ort_service.trt_pipeline.profiles()[profile]["maximum"]
                with self.assertRaises(ValueError):
                    ort_service.build_app(dict(ORT_BACKEND=backend, BATCH_SIZE=str(size+1)))
                ort_service.build_app(dict(ORT_BACKEND=backend, BATCH_SIZE=str(size), ORT_PIPELINE="1"))
                builder.return_value.prepare.assert_called_with(profile)
                self.assertEqual(create.call_args.args, (model.estimate_poses, native.decode_jpeg))
                self.assertEqual(create.call_args.kwargs["batch_size"], size)
                self.assertIs(create.call_args.kwargs["detect"], model.detect_people)
            modules["onnx_bench"].prepare.assert_not_called()

    def test_warmup_includes_partial_batches_and_checks_packaged_graphs(self):
        bench, native, torch, np = Mock(), Mock(), Mock(), Mock()
        model = Mock()
        bench.prepare.return_value = (model, dict(det={}, pose={}))
        with patch.dict(sys.modules, dict(onnx_bench=bench, native_cpu=native, torch=torch, numpy=np)):
            for backend, size, optimum in (("cpu", 1, None), ("cuda", 3, None),
                                           ("trt-fp16", 2, 2), ("trt-fp16", 8, 3),
                                           ("cuda-ranked", 4, None), ("trt-fp16-ranked", 4, 3)):
                with self.subTest(backend=backend, size=size):
                    self.assertEqual(ort_service.load_model(backend, size, 4), (model, native.decode_jpeg))
                    torch.set_num_threads.assert_called_with(4)
                    np.full.assert_called_with((480, 640, 3), 114, dtype=np.uint8)
                    bench.prepare.assert_called_with(backend, 4, tuple(range(1, size + 1)),
                                                     [np.full.return_value] * size, compact=True,
                                                     packaged=True, trt_opt_batch=optimum)
                    self.assertEqual(model.output_bytes, dict(det=0, pose=0))

    def test_verification_failure_does_not_start_server_or_retry_on_cpu(self):
        with (patch.dict(os.environ, {}, clear=True), patch.object(ort_service.web, "run_app") as run,
              patch.object(ort_service, "load_model", side_effect=RuntimeError("공급자 검증 실패")) as load,
              patch.object(ort_service.logging, "basicConfig")):
            with self.assertRaisesRegex(RuntimeError, "공급자 검증 실패"):
                ort_service.main()
            load.assert_called_once_with("cuda", 4, 2)
            run.assert_not_called()

    def test_cli_can_bind_local_port(self):
        with (patch.dict(os.environ, dict(PORT="8888"), clear=True),
              patch.object(ort_service.web, "run_app") as run, patch.object(ort_service, "build_app") as build,
              patch.object(ort_service.logging, "basicConfig")):
            ort_service.main()
            run.assert_called_once_with(build.return_value, host="127.0.0.1", port=8888, access_log=None)


class ServiceHttpTests(unittest.IsolatedAsyncioTestCase):
    async def test_partial_batch_and_jpeg_error(self):
        def predict(images):
            return [([[v, 2]] * 133, [[3, 4, v]] * 133) for v in images]

        with patch.object(ort_service, "load_model", return_value=(predict, lambda b: b[-1])):
            app = ort_service.build_app(dict(ORT_BACKEND="cpu", BATCH_SIZE="4"))
        async with TestClient(TestServer(app, host="127.0.0.1")) as client:
            self.assertEqual((await client.get("/health")).status, 200)
            headers = {"X-Request-Id": "test-17"}
            response = await client.post("/infer", data=b"\xff\xd8\x07", headers=headers)
            self.assertEqual(response.status, 200)
            self.assertEqual(await response.json(), dict(request_id="test-17",
                             keypoints_2d=[[7, 2]] * 133, keypoints_3d=[[3, 4, 7]] * 133))
            invalid = await client.post("/infer", data=b"bad", headers=headers)
            self.assertEqual(invalid.status, 400)


if __name__ == "__main__":
    unittest.main()
