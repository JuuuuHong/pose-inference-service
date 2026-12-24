"""가짜 CUDA 그래프와 실제 루프백 서버에서 합성곱 선택, 복구와 스레드 경계를 검사한다."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
from threading import Event, get_ident
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch


if __package__:
    from . import torch_math as tm
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
    import torch_math as tm


class Conv:
    def __init__(self, torch, size, stride=1):
        self.torch = torch
        self.kernel_size, self.stride = (size, size), (stride, stride)
        self.weight = NS(is_cuda=True, dtype=torch.float32, numel=lambda: size * size * 8,
                         is_contiguous=lambda memory_format: memory_format == torch.channels_last)
        self.training = False
        self.calls = []

    def forward(self, batch):
        backend = self.torch.backends.cudnn
        self.calls.append((backend.allow_tf32, backend.benchmark, backend.benchmark_limit))
        return NS(is_cuda=True, ndim=4, dtype=self.torch.float32, shape=(batch, 4, 5, 6))


class Graph:
    def __init__(self, batches):
        self.captured_batches = self.failed_batches = ()
        self.replays = dict.fromkeys(batches, 0)


class Model:
    def __init__(self, torch, batches):
        self.torch = torch
        self.half, self.direct, self.batch_pixels, self.folded = False, True, True, 3
        self.det_graph, self.pose_graph = Graph(batches), Graph(batches)
        self.threads = []
        self.enter = self.release = None
        self.prepared = []
        self.det_layers = {
            "backbone.stem.conv": Conv(torch, 3), "backbone.first": Conv(torch, 3),
            "backbone.down": Conv(torch, 3, 2), "neck.out_convs.0.conv": Conv(torch, 1),
            "bbox_head.cls_convs.0.0.conv": Conv(torch, 3), "bbox_head.rtm_cls.0": Conv(torch, 3)}
        self.det_layers["bbox_head.cls_convs.1.0.conv"] = self.det_layers["bbox_head.cls_convs.0.0.conv"]
        self.pose_layers = {"backbone.conv": Conv(torch, 3), "head.last": Conv(torch, 7)}
        self.det = NS(named_modules=lambda remove_duplicate: self.det_layers.items())
        self.pose = NS(named_modules=lambda remove_duplicate: self.pose_layers.items())

    def warmup(self, sizes):
        try:
            for graph, layers in ((self.det_graph, self.det_layers), (self.pose_graph, self.pose_layers)):
                for n in sizes:
                    for capture in (False, False, False, True):
                        self.torch.cuda.recording = capture
                        for layer in layers.values():
                            layer.forward(n)
                    graph.replays[n] += 1
                graph.captured_batches = sizes
        finally:
            self.torch.cuda.recording = False

    def __call__(self, images, mark=None, *, prepared=None):
        self.threads.append(get_ident())
        self.det_graph.replays[len(images)] += 1
        if self.enter is not None:
            self.enter.set()
            if not self.release.wait(3):
                raise TimeoutError("비교 작업자가 응답하지 않습니다.")
        if prepared is not None:
            assert len(images) == len(prepared)
            for item, image in zip(prepared, images, strict=True):
                assert item.source is image
                self.prepared.append(image)
        if mark:
            mark("pose")
        self.pose_graph.replays[len(images)] += 1
        return [([[v, 0]] * 133, [[1, 2, v]] * 133) for v in images]


class MathTests(unittest.TestCase):
    batches = (1, 2)

    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.backend = NS(benchmark=True, benchmark_limit=10, allow_tf32=True, enabled=True,
                          is_available=lambda: True)
        self.matmul = NS(allow_tf32=True)
        cuda = NS(is_available=lambda: True, synchronize=lambda: None, get_device_capability=lambda device: (8, 9),
                  is_current_stream_capturing=lambda: cuda.recording)
        self.torch = NS(cuda=cuda, backends=NS(cudnn=self.backend, cuda=NS(matmul=self.matmul)),
                        is_autocast_enabled=lambda: False, float32="fp32", channels_last="nhwc", nn=NS(Conv2d=Conv))
        self.base = Model(self.torch, self.batches)

    def factory(self, device, precision, profile, **kwargs):
        self.assertEqual((device, precision, profile), ("cuda:0", "fp32", "direct"))
        self.assertEqual(kwargs, dict(batch_pixels=True, graph_batches=self.batches,
                                      pose_graph_batches=self.batches))
        self.backend.benchmark = self.backend.allow_tf32 = self.matmul.allow_tf32 = False
        return self.base

    def build(self, name="math-spatial"):
        return tm._build(self.torch, self.factory, name, self.batches)

    def restored(self):
        self.assertEqual((self.backend.allow_tf32, self.backend.benchmark, self.backend.benchmark_limit,
                          self.matmul.allow_tf32), (True, True, 10, True))
        for layer in [*self.base.det_layers.values(), *self.base.pose_layers.values()]:
            self.assertNotIn("forward", vars(layer))

    def test_profiles_are_portable(self):
        profiles = tm.profiles()
        self.assertEqual(profiles, json.loads(json.dumps(profiles)))
        self.assertEqual(set(profiles), {"math-late", "math-features", "math-spatial", "math-tuned"})
        profiles["math-late"]["tf32"] = False
        self.assertIs(tm.profiles()["math-late"]["tf32"], True)

    def test_public_prepare_and_cuda_warmup_match(self):
        with patch.dict(sys.modules, torch=self.torch, model=NS(Model=self.factory)):
            predictor, metadata = tm.prepare("math-features", self.batches)
        self.assertEqual(metadata["captured_batches"], list(self.batches))
        self.assertTrue(predictor.batch_pixels)
        self.restored()

    def test_selects_only_planned_layers_and_records_actual_graph(self):
        targets = {"math-spatial": {1, 4, 6}, "math-features": {0, 1, 2, 3}, "math-late": {3, 4, 6},
                   "math-tuned": set()}
        for name, allowed in targets.items():
            with self.subTest(name=name):
                self.base = Model(self.torch, self.batches)
                _, metadata = self.build(name)
                for i, layer in enumerate(self.base.det_layers.values()):
                    self.assertEqual(set(layer.calls), {(i in allowed, name == "math-tuned",
                                                         3 if name == "math-tuned" else 10)})
                self.assertTrue(all(row[0] == (name != "math-tuned")
                                    for row in self.base.pose_layers["backbone.conv"].calls))
                self.assertFalse(any(r[0] for r in self.base.pose_layers["head.last"].calls))
                hidden = metadata["conv"]["det"]["hidden/3x3"]
                self.assertEqual((hidden["calls"], hidden["mac_per_image"]), (2, 2 * 5 * 6 * 3 * 3 * 8))
                self.restored()

    def test_environment_checked_before_loading_model(self):
        for bad in ((), (0,), (2,), (1, 1), (True, 2), range(1, 8)):
            with self.assertRaises(ValueError):
                tm.prepare("math-spatial", bad)
        with self.assertRaises(ValueError):
            tm.prepare("other")
        for key, val, name in (("NVIDIA_TF32_OVERRIDE", "0", "math-features"),
                               ("NVIDIA_TF32_OVERRIDE", "1", "math-tuned"),
                               ("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "1", "math-spatial"),
                               ("TORCH_CUDNN_V8_API_DISABLED", "1", "math-tuned")):
            with patch.dict(os.environ, {key: val}), self.assertRaises(ValueError):
                tm.prepare(name)
        with patch.dict(os.environ, NVIDIA_TF32_OVERRIDE="0"):
            _, metadata = self.build("math-tuned")
            self.assertEqual(metadata["tf32_override"], "0")

    def test_bad_layer_or_shared_output_restores_every_prior_hook(self):
        for bad in ("weight", "layout", "sharing", "extra"):
            self.base = Model(self.torch, self.batches)
            layers = self.base.det_layers
            if bad == "weight":
                layers["backbone.first"].weight.dtype = "fp16"
            if bad == "layout":
                layers["backbone.first"].weight.is_contiguous = lambda memory_format: False
            if bad == "sharing":
                layers["bbox_head.rtm_cls.0"] = layers["backbone.first"]
            if bad == "extra":
                layers["unknown"] = Conv(self.torch, 1)
            with self.assertRaises(ValueError):
                self.build()
            self.restored()

    def test_capture_error_restores_instance_forward_and_flags(self):
        layer = self.base.det_layers["backbone.first"]

        def broken(n):
            self.assertTrue(self.backend.allow_tf32)
            raise RuntimeError("합성 오류")

        layer.forward = broken
        with self.assertRaisesRegex(RuntimeError, "합성 오류"):
            self.build()
        self.assertIs(layer.forward, broken)
        del layer.forward
        self.restored()

    def test_invalid_capture_rejected_even_if_warmup_runs(self):
        self.torch.cuda.is_current_stream_capturing = lambda: False
        with self.assertRaises(RuntimeError):
            self.build()
        self.restored()

    def test_disabled_tuning_rejects_instead_of_running_unbounded(self):
        self.backend.benchmark_limit = None
        with self.assertRaises(RuntimeError):
            self.build("math-tuned")
        self.assertIs(self.backend.allow_tf32, True)
        self.assertIs(self.backend.benchmark_limit, None)

    def test_no_batch_fallback_and_every_response_uses_its_input(self):
        model, placement = self.build()
        mark = []
        with self.assertRaises(RuntimeError):
            self.base.det_graph.forward(1)
        with self.assertRaises(ValueError):
            model([1, 2, 3])
        for images in ([3], [9], [8, 4]):
            out = model(images, mark.append)
            self.assertEqual([v[0][0][0] for v in out], images)
        self.assertEqual(mark, ["pose"] * 3)
        data = model.execution([1, 1, 2])
        self.assertEqual(data["graph_replays"], {"det": {"1": 2, "2": 1}, "pose": {"1": 2, "2": 1}})
        tm.check_evidence("math-spatial", json.loads(json.dumps(placement)), json.loads(json.dumps(data)),
                          [1, 2, 1], batches=self.batches)
        model.reset_counters()
        model([4])
        self.assertEqual(model.execution([1])["images"], 1)
        self.base.pose_graph.replays[1] -= 1
        with self.assertRaises(ValueError):
            model.execution([1])

    def test_no_concurrent_gpu_work_and_lock_released_after_error(self):
        model, _ = self.build()
        self.base.enter, self.base.release = Event(), Event()
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(model, [0])
            try:
                self.assertTrue(self.base.enter.wait(1))
                with self.assertRaisesRegex(RuntimeError, "동시에"):
                    model([2])
            finally:
                self.base.release.set()
            future.result(timeout=2)
        self.assertEqual(model.execution([1])["images"], 1)
        with self.assertRaises(ZeroDivisionError):
            model([3], lambda _: 1 / 0)
        with self.assertRaises(ValueError):
            model.execution([1])
        model.reset_counters()
        model([4])
        self.assertEqual(model.execution([1])["images"], 1)

    def test_rejects_modified_metadata_and_replay_counts(self):
        model, placement = self.build()
        model([1])
        execution = model.execution([1])
        for path, value in ((("profile",), "math-late"), (("tf32",), False), (("matmul_tf32",), True),
                            (("tf32_override",), "0"), (("benchmark_limit",), 3),
                            (("captured_batches",), [1, 3]), (("conv", "pose", "output/other", "tf32_allowed"), True),
                            (("conv", "det", "hidden/3x3", "calls"), 0)):
            item = deepcopy(placement)
            row = item
            for field in path[:-1]:
                row = row[field]
            row[path[-1]] = value
            with self.assertRaises(ValueError):
                tm.check_evidence("math-spatial", item, execution, [1], batches=self.batches)
        for bad in (True, 0, -1, 1.0):
            modified = deepcopy(execution)
            modified["graph_replays"]["det"]["1"] = bad
            with self.assertRaises(ValueError):
                tm.check_evidence("math-spatial", placement, modified, [1], batches=self.batches)

    @unittest.skipUnless(find_spec("aiohttp"), "루프백 HTTP 클라이언트가 필요합니다.")
    def test_actual_loopback_warmup_and_detection_prefetch_use_one_worker(self):
        if __package__:
            from . import l4_http
        else:
            import l4_http
        model, placement = self.build()
        raw = [b"\xff\xd8" + bytes([k]) for k in range(3)]
        preprocessor = NS(prepare_pixels=lambda v: NS(source=v))
        with patch.dict(sys.modules, {"batch_pixels": preprocessor, "inference.batch_pixels": preprocessor}):
            stage = asyncio.run(l4_http.run_stage(
                model, lambda b: b[-1], raw, batch=2, queue=1, overload_wait_ms=0, prefetch=True,
                two_stage=False, rps=15, seconds=.2, deadline=time.monotonic() + 10,
                warmup=lambda: model([5, 6]), on_ready=model.reset_counters))
        self.assertTrue(stage["schedule_ok"])
        self.assertEqual(stage["status_codes"], {200: 3})
        self.assertEqual([r[3][0][0] for r in stage["records"]], [0, 1, 2])
        self.assertEqual(self.base.prepared, [0, 1, 2])
        self.assertEqual(len(set(self.base.threads)), 1)
        self.assertNotIn(get_ident(), self.base.threads)
        sizes = [k for k, v in stage["batches"].items() for _ in range(v)]
        tm.check_evidence("math-spatial", placement, model.execution(sizes), sizes, batches=self.batches)


if __name__ == "__main__":
    unittest.main()
