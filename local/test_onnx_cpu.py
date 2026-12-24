"""과제 모델 실행 없이 ONNX 출력 계약, 실행 공급자와 좌표 대조 기준을 검사한다."""
import json
import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch


AVAILABLE = all(find_spec(name) is not None for name in ("onnx", "onnxruntime", "torch", "cv2"))
if AVAILABLE:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    import l4_ort
    import onnx_bench
    import onnx_cpu
    from onnx_compact import compact_graph
    from onnx_export import MODELS, OPSET, digest
    from onnx_bench import CPU, CUDA, TRT, engine_cache_path, prepare, provider_plan, verify_execution
    from onnx_cpu import OnnxCPU
    from onnx_validate import compare_coordinates, compare_outputs


@unittest.skipUnless(AVAILABLE, "별도 ONNX 가상 환경에서 실행하세요.")
class MetalScalarTest(unittest.TestCase):
    def test_precision_ranges_respect_frozen_heads(self):
        from metal_layers import bounds
        self.assertEqual(bounds("det", "features"), (1, 164))
        self.assertEqual(bounds("pose", "head"), (138, 140))
        self.assertEqual(bounds("pose", "79-140"), (79, 140))
        self.assertEqual(bounds("det", "182-182"), (182, 182))
        for scope in ("0-3", "4-2", "1-141", "3", "1 - 3", "foo", "1-3-4", "1-014", ""):
            with self.assertRaises(ValueError):
                bounds("pose", scope)

    def test_direct_box_border_matches_all_class_selection(self):
        import person
        from native_cpu import person_box
        random = np.random.default_rng(19)
        cfg = dict(threshold=.3, nms_pre=30000, max_per_img=300, iou=.65)
        grids = [(80, 80, (8, 8)), (40, 40, (16, 16)), (20, 20, (32, 32))]
        for step, (h, w, (stride, _)) in enumerate(grids):
            for centre in (0, w-1, h*w-w, h*w-1, h*w//2+w//2):
                for _ in range(12):
                    height, width = random.integers(40, 641, size=2)
                    factor = (640. / width, 640. / height)
                    inv = np.asarray([width/640, height/640]*2, np.float32)
                    meta = dict(ori_shape=(height, width), img_shape=(640, 640), scale_factor=factor)
                    reg = random.uniform(.01, 800, size=4).astype(np.float32)
                    index = sum(s[0]*s[1] for s in grids[:step]) + centre
                    row = np.array([.9, .1, index, 1, *reg], dtype=np.float32)
                    actual = person.decode(row, grids, meta, 300)
                    expected = person_box([np.array([[.9]], np.float32)], [reg[None]], [stride], inv,
                                          (height, width), cfg, cell_ids=[np.array([centre])])
                    np.testing.assert_array_equal(actual, expected)
        for row in ([.9, .89, 0, 1, 0, 0, 0, 4], [.9, .9, 0, 1, 6, 4, 8, 3],
                    [.9, .1, 0, 301, 4, 4, 4, 4], [.9, .1, 0, 1, 4, 4, np.nan, 4]):
            self.assertIsNone(person.decode(np.array(row, np.float32), grids, meta, 300))

    def test_convolution_scope_keeps_other_operations_in_float32(self):
        from metal_layers import half_layers
        x = torch.full((1, 3, 8, 8), .25)
        network = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.SiLU(), torch.nn.Conv2d(4, 5, 3)).eval()
        with torch.no_grad():
            for value in network.parameters():
                value.fill_(.0625)
        for index, dtype in [(1, torch.float32), (2, torch.float16)]:
            module = torch.jit.freeze(torch.jit.trace(network, x, check_trace=False))
            self.assertGreater(half_layers(module.graph, index, index), 0)
            result = module(x)
            self.assertEqual(result.dtype, dtype)
            torch.testing.assert_close(result.float(), network(x), atol=.002, rtol=.002)
        with self.assertRaises(ValueError):
            half_layers(module.graph, 1, 3)

    def test_lower_only_scalar_constants_in_second_operand(self):
        from metal_bench import lower_scalars
        x = torch.tensor([1., 3., 5.])
        scale = torch.tensor(11.31370849, dtype=torch.float64)
        graph = torch.jit.trace(lambda data: data / scale, x).graph
        self.assertEqual(lower_scalars(graph), 1)
        self.assertEqual(lower_scalars(graph), 0)
        unsafe = torch.jit.trace(lambda data: data + scale, x).graph
        with self.assertRaises(ValueError):
            lower_scalars(unsafe)


@unittest.skipUnless(AVAILABLE, "별도 ONNX 가상 환경에서 실행하세요.")
class OnnxChecks(unittest.TestCase):
    def test_trimmed_grid_preserves_resized_pixels_and_scale(self):
        from onnx_scale import resize
        from batch_pixels import resize_batch
        for height, width in ((640, 420), (420, 640), (18, 41), (29, 29)):
            photo = np.random.default_rng(233).integers(0, 256, (height, width, 3), np.uint8)
            square, _ = resize_batch([photo])
            expected, scale = resize(photo, 640)
            np.testing.assert_array_equal(square, expected)
            for margin in (0, 64, 128):
                cropped, inverse = resize(photo, 640, margin)
                h, w = cropped.shape[1:3]
                self.assertEqual((h % 32, w % 32), (0, 0))
                np.testing.assert_array_equal(cropped, expected[:, :h, :w])
                np.testing.assert_array_equal(inverse, scale)

    def test_grid_stride_and_box_clipping_for_rectangular_detector(self):
        self.model.compact = True
        self.model.cfg = dict(strides=[8, 16, 32], threshold=.3, nms_pre=30000, max_per_img=300, iou=.65)
        for h, w in ((480, 640), (640, 480), (320, 320)):
            last = sum(h // s * (w // s) for s in (8, 16, 32)) - 1
            cells = torch.tensor([[0, last, 2] + [-20] * 79 + [4, 2, 50, 60]], dtype=torch.float32)
            inputs = [np.zeros((h, w, 3), dtype=np.uint8)], [np.ones(4, dtype=np.float32)]
            box, = self.model.boxes(cells, *inputs, grid=(h, w))
            np.testing.assert_array_equal(box, [w - 36, h - 34, w, h])
            cells[0, 1] += 1
            with self.assertRaises(ValueError):
                self.model.boxes(cells, *inputs, grid=(h, w))

    def test_grouped_convolution_work_count_excludes_bias(self):
        from onnx_scale import conv_ops, detector_ops
        x = onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, ["batch", 4, 8, 8])
        w = onnx.numpy_helper.from_array(np.zeros((8, 2, 3, 3), np.float32), "w")
        conv = onnx.helper.make_node("Conv", ["x", "w"], ["z"], group=2)
        relu = onnx.helper.make_node("Relu", ["z"], ["y"])
        y = onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, ["batch", 8, 6, 6])
        graph = onnx.helper.make_graph([conv, relu], "conv", [x], [y], [w])
        self.assertEqual(conv_ops(onnx.helper.make_model(graph)),
                         dict(convolutions=1, operations=2 * 8 * 6 * 6 * 2 * 3 * 3, after_pool=0))
        self.assertEqual(detector_ops(dict(operations=110, after_pool=10), 640, [320*640, 640*640]), 85)

    def setUp(self):
        self.model = OnnxCPU.__new__(OnnxCPU)
        self.model.compact = False
        self.model.output_bytes = dict.fromkeys(MODELS, 0)
        self.session = Mock()
        self.model.sessions = {"det": self.session, "pose": self.session}

    def test_detector_preserves_score_and_distance_order(self):
        self.session.run.return_value = [np.full((2, 1), i, np.float32) for i in range(6)]
        scores, distances = self.model.det(torch.zeros((2, 2), dtype=torch.uint8))
        self.assertEqual([v[0].item() for v in scores], [0, 1, 2])
        self.assertEqual([v[1].item() for v in distances], [3, 4, 5])

    @staticmethod
    def compact_session(name, arrays):
        # 가중치 없이 실제 모델의 원시 출력 자리에 합성 텐서를 넣는다.
        keys = MODELS[name][1]
        fields = [onnx.helper.make_tensor_value_info(k, onnx.TensorProto.FLOAT, ["batch", *a.shape[1:]])
                  for k, a in zip(keys, arrays, strict=True)]
        graph = onnx.helper.make_graph([], name, fields, fields)
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", OPSET)], ir_version=8)
        compact_graph(model, name)
        onnx.checker.check_model(model)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])

    def test_sparse_detector_matches_dense_all_levels_and_empty_rows(self):
        scores = [np.full((3, 80, w, w), -20., np.float32) for w in (80, 40, 20)]
        edges = [np.full((3, 4, w, w), 3., np.float32) for w in (80, 40, 20)]
        feed = dict(zip(MODELS["det"][1], scores + edges, strict=True))
        session = self.compact_session("det", scores + edges)
        empty, = session.run(None, feed)
        self.assertEqual(empty.shape, (0, 86))
        scores[0][0, 0, 1, 1:3] = 5
        scores[1][0, 0, 1, 2] = 5
        scores[1][0, 2, 1, 2] = 6
        scores[1][2, 0, 1, 2] = -1
        scores[2][2, 0, 19, 19] = 1
        cells, = session.run(None, feed)
        self.assertEqual(cells.shape, (5, 86))
        self.model.cfg = dict(strides=[8, 16, 32], threshold=.3, nms_pre=30000, max_per_img=3, iou=.65)
        images = [np.empty((240, 320, 3), np.uint8)] * 3
        inverse = [np.full(4, .5, np.float32)] * 3
        raw = tuple([torch.from_numpy(v) for v in group] for group in (scores, edges))
        dense = self.model.boxes(raw, images, inverse)
        self.model.compact = True
        sparse = self.model.boxes(torch.from_numpy(cells), images, inverse)
        np.testing.assert_array_equal(sparse, dense)
        np.testing.assert_array_equal(sparse[1], [0, 0, 320, 240])
        for invalid in (cells[::-1].copy(), np.vstack([cells, cells[-1]]), cells + .5):
            with self.assertRaises(ValueError):
                self.model.boxes(torch.from_numpy(invalid), images, inverse)

    def test_compact_argmax_ties_mask_and_coordinate_reconstruction(self):
        axes = [np.zeros((3, 133, width), np.float32) for width in (576, 768, 576)]
        for axis in axes:
            axis[:, :, 5:8] = 2
        axes[0][0, 0] = 0
        axes[1][1, 1] = -1
        axes[2][2, 2] = 0
        session = self.compact_session("pose", axes)
        values, = session.run(None, dict(zip("xyz", axes, strict=True)))
        self.assertEqual(values.shape, (3, 133, 3))
        self.assertEqual(values.nbytes, 3 * 1596)
        np.testing.assert_array_equal(values[[0, 1, 2], [0, 1, 2]], [[-1]*3, [-1]*3, [5, 5, 0]])
        self.model.cfg = dict(split=2., input_size=[288, 384, 288], z_range=2.1744869, root_z=5.14388)
        inputs = ([np.float32([120, 140])] * 3, [np.float32([192, 256])] * 3,
                  [np.empty((220, 440, 3), np.uint8)] * 3)
        dense = self.model.coordinates([torch.from_numpy(v) for v in axes], *inputs)
        self.model.compact = True
        self.assertEqual(self.model.coordinates([torch.from_numpy(values)], *inputs), dense)

    def test_compact_rejects_nonfinite_or_malformed_results(self):
        self.model.compact = True
        for name, outputs in (("det", np.zeros((0, 85), np.float32)),
                              ("pose", np.full((3, 133, 3), np.nan, np.float32)),
                              ("pose", np.zeros((3, 133, 2), np.float32))):
            self.session.run.return_value = [outputs]
            with self.assertRaises(ValueError):
                self.model._run(name, torch.zeros((3, 2), dtype=torch.uint8))

    def bound_model(self):
        # 실제 ORT로 입력 갱신과 출력 생명주기를 검사한다. 장치 메모리만 CPU에 할당한다.
        allocate = ort.OrtValue.ortvalue_from_shape_and_type
        bind = ort.IOBinding.bind_output

        def cpu_allocate(shape, dtype, device, device_id):
            self.assertEqual((device, device_id), ("cuda", 0))
            return allocate(shape, dtype, "cpu", 0)

        def cpu_bind(binding, name, device, device_id):
            self.assertEqual((name, device, device_id), ("cells", "cuda", 0))
            return bind(binding, name, "cpu", 0)

        overrides = ExitStack()
        self.addCleanup(overrides.close)
        allocations = overrides.enter_context(patch.object(ort.OrtValue, "ortvalue_from_shape_and_type",
                                                          side_effect=cpu_allocate))
        overrides.enter_context(patch.object(ort.IOBinding, "bind_output", cpu_bind))
        shapes = {"pose": (1, 133, 3), "det": (1, 86, 1)}
        overrides.enter_context(patch.dict(MODELS, {k: (shape, MODELS[k][1]) for k, shape in shapes.items()}))
        helper, tp = onnx.helper, onnx.TensorProto
        for name, shape in shapes.items():
            inp = helper.make_tensor_value_info("pixels", tp.UINT8, ["batch", *shape])
            nodes = [helper.make_node("Cast", ["pixels"], ["values"], to=tp.FLOAT)]
            if name == "pose":
                nodes.append(helper.make_node("Squeeze", ["values", "axes"], ["indices"]))
                output = helper.make_tensor_value_info("indices", tp.FLOAT, ["batch", 133, 3])
            else:
                nodes.extend([helper.make_node("Flatten", ["values"], ["rows"], axis=1),
                              helper.make_node("ReduceMax", ["rows"], ["scores"], axes=[1], keepdims=0),
                              helper.make_node("Cast", ["scores"], ["keep"], to=tp.BOOL),
                              helper.make_node("Compress", ["rows", "keep"], ["cells"], axis=0)])
                output = helper.make_tensor_value_info("cells", tp.FLOAT, ["candidates", 86])
            init = [helper.make_tensor("axes", tp.INT64, [1], [1])] if name == "pose" else []
            graph = helper.make_graph(nodes, name, [inp], [output], init)
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=8)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            self.model.sessions[name] = ort.InferenceSession(model.SerializeToString(), options, providers=[CPU])
        self.model.compact = True
        self.model.enable_cuda_io(2)
        return allocations

    def test_bound_inputs_reuse_buffers_and_allow_variable_output_rows(self):
        allocations = self.bound_model()
        previous = []
        for values in ([4, 5], [0, 0], [9], [0, 7], [1, 2]):
            data = torch.tensor(values, dtype=torch.uint8).reshape(-1, 1, 1, 1)
            # 확장 뷰도 바인딩 직전에 연속된 배열로 만든다.
            cells = self.model.det(data.expand(-1, 1, 86, 1))
            indices, = self.model.pose(data.expand(-1, 1, 133, 3))
            previous.append((cells, indices, values))
        self.assertEqual(allocations.call_count, 6)  # 배치 2종 × 입력 2개와 고정 출력 1개
        for cells, indices, values in previous:
            self.assertEqual(cells[:, 0].tolist(), [v for v in values if v])
            self.assertEqual(indices[:, 0, 0].tolist(), values)
        self.assertEqual(self.model.output_bytes, dict(det=6 * 86 * 4, pose=9 * 133 * 3 * 4))

    def test_bound_failure_does_not_reuse_output_or_mix_requests(self):
        allocations = self.bound_model()
        pixels = torch.zeros((1, 1, 133, 3), dtype=torch.uint8)
        self.model.pose(pixels)
        with patch.object(self.model.sessions["pose"], "run_with_iobinding", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                self.model.pose(pixels)
        self.assertFalse(self.model.bindings["pose"].slots)
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda i: self.model.pose(pixels + i)[0], range(40)))
        self.assertEqual([r[0, 0, 0].item() for r in results], list(range(40)))
        self.assertEqual(allocations.call_count, 4)

    def test_bound_inputs_check_size_type_and_exact_shape_before_copy(self):
        allocations = self.bound_model()
        pixels = torch.zeros((1, 1, 133, 3), dtype=torch.uint8)
        for invalid in (pixels[:0], pixels.expand(3, -1, -1, -1), pixels.transpose(2, 3), pixels.float()):
            with self.assertRaises(ValueError):
                self.model.pose(invalid)
        allocations.assert_not_called()
        self.model.compact = False
        with self.assertRaises(ValueError):
            self.model.enable_cuda_io(1)

    def test_binding_enabled_only_for_compact_gpu_warmup(self):
        with (patch.object(ort, "get_available_providers", return_value=[TRT, CUDA, CPU]),
              patch.object(onnx_bench, "OnnxModel") as model_class):
            for backend, compact, use, expected in (("cuda", True, True, True), ("trt-fp16", True, True, True),
                                                    ("cuda", True, False, False), ("trt", False, True, False),
                                                    ("cpu", True, True, False)):
                model_class.return_value = Mock(sessions={})
                model, _ = prepare(backend, 1, [1, 4], [0] * 4, compact=compact, io_binding=use)
                if expected:
                    model.enable_cuda_io.assert_called_once_with(4)
                    self.assertEqual(model.mock_calls[0].args, (4,))
                else:
                    model.enable_cuda_io.assert_not_called()

    def test_reject_wrong_batch_and_dtype(self):
        for output in (np.zeros((1, 133), np.float32), np.zeros((2, 133), np.float64)):
            self.session.run.return_value = [output] * 3
            with self.assertRaises(ValueError):
                self.model.pose(torch.zeros((2, 2), dtype=torch.uint8))

    def test_reject_stale_export(self):
        with patch.object(onnx_cpu, "digest", return_value="current"), \
                patch.object(Path, "read_text", return_value='{"config_sha256":"stale"}'):
            with self.assertRaisesRegex(ValueError, "다시 변환"):
                onnx_cpu.verify_manifest()

    def test_packaged_verification_needs_both_links_config_and_compact_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target, packed = [Path(tmp) / name for name in ("native", "original", "compact")]
            for folder in (source, target, packed):
                folder.mkdir()
            config = source / "config.json"
            config.write_bytes(b"{}")
            raw, compact = {"config_sha256": digest(config)}, {}
            for i, name in enumerate(MODELS):
                model = packed / f"{name}.onnx"
                model.write_bytes(name.encode())
                raw[name] = dict(sha256=str(i) * 64, source_sha256="a" * 64)
                compact[name] = dict(source_sha256=raw[name]["sha256"], sha256=digest(model))
            (target / "manifest.json").write_text(json.dumps(raw))
            (packed / "manifest.json").write_text(json.dumps(compact))
            with patch.multiple(onnx_cpu, SOURCE=source, TARGET=target, COMPACT=packed):
                onnx_cpu.verify_manifest(compact=True, packaged=True)
                with self.assertRaises(FileNotFoundError):
                    onnx_cpu.verify_manifest(compact=True)
                with self.assertRaises(ValueError):
                    onnx_cpu.verify_manifest(packaged=True)
                mismatches = [config, packed / "det.onnx", packed / "pose.onnx"]
                for path in mismatches:
                    original = path.read_bytes()
                    path.write_bytes(original + b" ")
                    with self.assertRaises(ValueError):
                        onnx_cpu.verify_manifest(compact=True, packaged=True)
                    path.write_bytes(original)
                compact["pose"]["source_sha256"] = "0" * 64
                (packed / "manifest.json").write_text(json.dumps(compact))
                with self.assertRaisesRegex(ValueError, "pose"):
                    onnx_cpu.verify_manifest(compact=True, packaged=True)

    def test_l4_adapter_uses_packaged_models_and_opt_three_without_cache(self):
        for backend in ("cpu", "cuda", "trt-fp16"):
            model = Mock()
            placement = dict(det={}, pose={})
            with (patch.object(l4_ort, "decode_jpeg", side_effect=lambda x: x) as decoder,
                  patch.object(l4_ort, "prepare", return_value=(model, placement)) as prepare_model):
                result = l4_ort.load(backend, list(range(6)))
                self.assertEqual(result, (model, decoder, placement))
                self.assertEqual(model.output_bytes, {"det": 0, "pose": 0})
                prepare_model.assert_called_once_with(backend, 2, (1, 2, 3, 4), [0, 1, 2, 3],
                                                      compact=True, packaged=True,
                                                      trt_opt_batch=3 if backend == "trt-fp16" else None)

    def test_l4_adapter_rejects_invalid_plan_before_session_creation(self):
        with patch.object(l4_ort, "prepare") as setup, patch.object(l4_ort, "decode_jpeg", return_value=None):
            for backend, sizes in (("trt", (1,)), ("cpu", ()), ("cuda", (5,)),
                                   ("cpu", (1, 1)), ("cpu", (True,)), ("cpu", (1, 2, 3))):
                with self.assertRaises(ValueError):
                    l4_ort.load(backend, [b"invalid"] * 4, sizes)
            setup.assert_not_called()

    def test_provider_plan_uses_model_dimensions_and_all_batch_sizes(self):
        plan = provider_plan("trt-fp16", (384, 288, 3), [8, 2, 4])
        self.assertEqual([p for p, _ in plan], [TRT, CUDA])
        self.assertTrue(plan[0][1]["trt_fp16_enable"])
        for key, size in (("min", 1), ("opt", 4), ("max", 8)):
            self.assertEqual(plan[0][1][f"trt_profile_{key}_shapes"], f"pixels:{size}x384x288x3")
        self.assertEqual(provider_plan("cuda", (640, 640, 3), [1]), [(CUDA, {"device_id": 0, "use_tf32": 0})])
        self.assertEqual(provider_plan("cpu", (640, 640, 3), [3]), [(CPU, {})])
        shape = MODELS["det"][0]
        trt = provider_plan("trt", shape, [4], trt_opt_batch=3)[0][1]
        self.assertEqual(trt["trt_profile_opt_shapes"], "pixels:3x640x640x3")
        self.assertNotIn("trt_engine_cache_enable", trt)
        for backend, opt in (("cpu", 3), ("cuda", 3), ("trt", 0), ("trt", 5)):
            with self.assertRaises(ValueError):
                provider_plan(backend, shape, [4], trt_opt_batch=opt)

    def test_engine_cache_separates_graph_device_versions_and_build_options(self):
        options = provider_plan("trt", MODELS["pose"][0], [1, 3, 4])[0][1]
        env = dict(gpu="L4", tensorrt="10", cuda="12", onnxruntime="1.32")
        with tempfile.TemporaryDirectory() as root:
            model = Path(root) / "pose.onnx"
            model.write_bytes(b"graph")
            expected = engine_cache_path(root, model, options, env)
            self.assertEqual(expected, engine_cache_path(root, model, dict(reversed(options.items())), env))
            for key in env:
                self.assertNotEqual(expected, engine_cache_path(root, model, options, {**env, key: "other"}))
            for backend, name, sizes in (("trt-fp16", "pose", [1, 3, 4]), ("trt", "det", [1, 3, 4]),
                                         ("trt", "pose", [1, 2, 4]), ("trt", "pose", [1, 3, 8])):
                changed = provider_plan(backend, MODELS[name][0], sizes)[0][1]
                self.assertNotEqual(expected, engine_cache_path(root, model, changed, env))
            model.write_bytes(b"compact")
            self.assertNotEqual(expected, engine_cache_path(root, model, options, env))

    def test_builder_optimization_level_is_a_trt_only_integer_and_verified_per_session(self):
        key = "trt_builder_optimization_level"
        shape = MODELS["det"][0]
        for backend in ("trt", "trt-fp16"):
            base = provider_plan(backend, shape, [1, 4])
            self.assertNotIn(key, base[0][1])
            self.assertEqual(base, provider_plan(backend, shape, [1, 4], trt_builder_optimization_level=None))
            for level in range(6):
                plan = provider_plan(backend, shape, [1, 4], trt_builder_optimization_level=level)
                self.assertEqual(plan[0][1][key], level)
                self.assertEqual(plan[1], base[1])
                observed = {k: {p: str(v) for p, v in options.items()} for k, options in plan}
                self.session.get_provider_options.return_value = observed
                verified = onnx_bench.check_provider_options(self.session, plan)
                self.assertEqual(verified[key], level)
                self.assertIs(type(verified[key]), int)
                self.assertNotIn(key, onnx_bench.check_provider_options(self.session, base))
                for bad in (str((level + 1) % 6), str(float(level)), False, None):
                    with patch.dict(observed[TRT], {key: bad}), self.assertRaisesRegex(RuntimeError, key):
                        onnx_bench.check_provider_options(self.session, plan)
                del observed[TRT][key]
                with self.assertRaisesRegex(RuntimeError, key):
                    onnx_bench.check_provider_options(self.session, plan)
        for invalid in (True, False, 0.0, "3", -1, 6):
            with self.assertRaises(ValueError):
                provider_plan("trt-fp16", shape, [4], trt_builder_optimization_level=invalid)
        for backend in ("cpu", "cuda", "cuda-fixed", "cpu-ranked", "cuda-levels"):
            with self.assertRaisesRegex(ValueError, "TensorRT 빌더"):
                prepare(backend, 1, [4], [], compact=True, trt_builder_optimization_level=0)

    def test_tf32_is_explicit_only_for_cuda_and_respects_the_driver_override(self):
        shape = MODELS["det"][0]
        with patch.dict(os.environ):
            os.environ.pop("NVIDIA_TF32_OVERRIDE", None)
            for backend in ("cuda", "cuda-fixed", "cuda-ranked", "cuda-levels"):
                self.assertEqual(provider_plan(backend, shape, [4], use_tf32=True),
                                 [(CUDA, {"device_id": 0, "use_tf32": 1})])
            for bad in (0, 1, "0", "1", None, 1.0):
                with self.assertRaisesRegex(ValueError, "use_tf32"):
                    provider_plan("cuda", shape, [4], use_tf32=bad)
            for backend in ("cpu", "trt", "trt-fp16", "trt-fp16-fixed", "trt-fp16-ranked", "trt-fp16-levels"):
                with self.assertRaisesRegex(ValueError, "CUDA 단독"):
                    prepare(backend, 1, [4], [], compact=True, use_tf32=True)
            os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
            with patch.object(ort, "get_available_providers") as lookup:
                for backend in ("cuda", "cuda-fixed", "cuda-ranked", "cuda-levels"):
                    with self.assertRaisesRegex(ValueError, "NVIDIA_TF32_OVERRIDE=0"):
                        prepare(backend, 1, [4], [], compact=True, use_tf32=True)
                lookup.assert_not_called()
            for backend in ("cuda", "trt", "trt-fp16"):
                self.assertEqual(provider_plan(backend, shape, [4])[-1], (CUDA, {"device_id": 0, "use_tf32": 0}))
            self.assertEqual(os.environ["NVIDIA_TF32_OVERRIDE"], "0")

    def test_tf32_requires_both_live_session_options_to_match_the_request(self):
        # 세션과 실행 내역만 모의한다. 장치 초기화와 실제 프로파일 파일 생성은 하지 않는다.
        event = dict(cat="Node", args=dict(provider=CUDA, op_name="Conv"))
        active = {"det": "1", "pose": "true"}

        def session_factory(name, options, providers):
            self.assertEqual(providers, [(CUDA, {"device_id": 0, "use_tf32": 1})])
            session = Mock()
            session.get_providers.return_value = [CUDA, CPU]
            values = dict(device_id="0")
            if active[name] is not None:
                values["use_tf32"] = active[name]
            session.get_provider_options.return_value = {CUDA: values}
            session.end_profiling.return_value = name
            return session

        def model_factory(threads, factory, compact, packaged):
            return Mock(sessions={name: factory(name, name, Mock()) for name in active})

        with (patch.dict(os.environ, {"NVIDIA_TF32_OVERRIDE": "1"}),
              patch.object(ort, "get_available_providers", return_value=[CUDA, CPU]),
              patch.object(ort, "InferenceSession", side_effect=session_factory),
              patch.object(onnx_bench, "OnnxModel", side_effect=model_factory),
              patch.object(Path, "read_text", return_value=json.dumps([event]))):
            model, placement = prepare("cuda", 1, [1], [0], use_tf32=True)
            for name in ("det", "pose"):
                self.assertIs(placement[name]["use_tf32"], True)
                model.sessions[name].get_provider_options.assert_called_once()
                for bad in (None, "0", "false", "unknown"):
                    with patch.dict(active, {name: bad}), self.assertRaisesRegex(RuntimeError, "use_tf32"):
                        prepare("cuda", 1, [1], [0], use_tf32=True)
                with patch.dict(active), self.assertRaisesRegex(RuntimeError, "TF32"):
                    del active[name]
                    prepare("cuda", 1, [1], [0], use_tf32=True)

    def test_session_must_enable_precision_and_bind_requested_shapes_and_streams(self):
        for backend in ("cuda", "trt", "trt-fp16"):
            request = provider_plan(backend, MODELS["det"][0], [1, 3, 4])
            for _, settings in request:
                settings["user_compute_stream"] = "12345"
            observed = {k: {p: str(v) for p, v in values.items()} for k, values in request}
            session = Mock()
            session.get_provider_options.return_value = observed
            verified = onnx_bench.check_provider_options(session, request)
            self.assertIs(verified["use_tf32"], False)
            self.assertIs(verified["dedicated_stream"], True)
            self.assertNotIn("12345", json.dumps(verified))
            if backend != "cuda":
                self.assertIs(verified["trt_fp16_enable"], backend == "trt-fp16")
                self.assertEqual(verified["trt_profile"]["opt"], "pixels:3x640x640x3")
            for provider, settings in request:
                for flag in settings:
                    with self.subTest(backend=backend, provider=provider, option=flag):
                        bad = "0" if settings[flag] else "1"
                        with patch.dict(observed[provider], {flag: bad}), self.assertRaises(RuntimeError):
                            onnx_bench.check_provider_options(session, request)
                        with patch.dict(observed[provider]):
                            del observed[provider][flag]
                            with self.assertRaises(RuntimeError):
                                onnx_bench.check_provider_options(session, request)

    def test_trt_sessions_reuse_separate_engine_directories(self):
        with tempfile.TemporaryDirectory() as root:
            def model_factory(threads, factory, compact, packaged):
                self.assertFalse(packaged)
                sessions = {}
                for name in MODELS:
                    path = Path(root) / f"{name}.onnx"
                    path.write_bytes(name.encode())
                    sessions[name] = factory(name, path, ort.SessionOptions())
                return Mock(sessions=sessions)

            def session_factory(path, options, providers):
                trt = providers[0][1]
                self.assertTrue(trt["trt_engine_cache_enable"])
                (Path(trt["trt_engine_cache_path"]) / "mock.engine").touch()
                trace = Path(options.profile_file_prefix + ".json")
                event = dict(cat="Node", args=dict(provider=TRT, op_name="TensorrtExecutionProvider_TRTKernel_graph"))
                trace.write_text(json.dumps([event]))
                session = Mock()
                session.get_providers.return_value = [TRT, CUDA, CPU]
                session.get_provider_options.return_value = dict(providers)
                session.end_profiling.return_value = str(trace)
                return session

            with patch.object(ort, "get_available_providers", return_value=[TRT, CUDA, CPU]), \
                    patch.object(ort, "InferenceSession", side_effect=session_factory), \
                    patch.object(onnx_bench, "OnnxModel", side_effect=model_factory), \
                    patch.object(onnx_bench, "trt_environment", return_value={"gpu": "L4"}):
                known = {}
                for level in (None, 0, 3, 5, 0, None):
                    model, report = prepare("trt", 1, [4], list(range(4)), trt_opt_batch=3, trt_cache_dir=root,
                                            trt_builder_optimization_level=level)
                    self.assertEqual([len(call.args[0]) for call in model.call_args_list], [1, 3, 4])
                    keys = set()
                    for name, session in model.sessions.items():
                        session.disable_fallback.assert_called_once()
                        self.assertEqual(report[name].get("trt_builder_optimization_level"), level)
                        cache = report[name]["engine_cache"]
                        self.assertEqual(cache["engines_before"], int(level in known))
                        self.assertEqual(cache["engines_after"], 1)
                        keys.add(cache["key"])
                    self.assertEqual(len(keys), 2)
                    if level in known:
                        self.assertEqual(known[level], keys)
                    else:
                        self.assertTrue(all(keys.isdisjoint(old) for old in known.values()))
                        known[level] = keys

    def test_batch_three_accepts_remainder_and_http_without_batch_one(self):
        files = [(Mock(), {}) for _ in range(5)]
        with patch("practice_loadtool_v1.loadtool.load_answers", return_value=(files, {})), \
                patch("native_cpu.decode_jpeg"), patch.object(torch, "set_num_threads"), \
                patch.object(onnx_bench, "prepare", return_value=(Mock(folded=True), {})) as setup, \
                patch("evaluate.evaluate", return_value=dict(accuracy=1, images_over_model_deadline=0)), \
                patch("bench_model.benchmark", return_value=[]), patch("builtins.print"):
            for flags, expected in (([], {2}), (["--http-rps", "1"], {1, 2, 3})):
                argv = ["onnx_bench.py", "--backend", "cpu", "--batch", "3", "--limit", "5", *flags]
                with patch.object(sys, "argv", argv):
                    self.assertEqual(onnx_bench.main(), 0)
                self.assertEqual(set(setup.call_args.kwargs["warmup_batches"]), expected)

    def test_builder_optimization_cli_preserves_zero_and_rejects_invalid_inputs_before_loading(self):
        files = [(Mock(), {}) for _ in range(4)]
        option = "--trt-builder-optimization-level"
        args = ["onnx_bench.py", "--compact", "--batch", "4", "--limit", "4", "--backend"]
        with (patch("practice_loadtool_v1.loadtool.load_answers", return_value=(files, {})) as load,
              patch("native_cpu.decode_jpeg"), patch.object(torch, "set_num_threads"),
              patch.object(onnx_bench, "prepare", return_value=(Mock(folded=True), {})) as setup,
              patch("evaluate.evaluate", return_value=dict(accuracy=1, images_over_model_deadline=0)),
              patch("bench_model.benchmark", return_value=[]),
              patch("builtins.print") as output, patch.object(sys, "stderr")):
            for backend, value in (("cpu", "0"), ("cuda-levels", "0"), ("trt", "-1"), ("trt", "6"), ("trt", "3.2")):
                with patch.object(sys, "argv", [*args, backend, option, value]), self.assertRaises(SystemExit) as error:
                    onnx_bench.main()
                self.assertEqual(error.exception.code, 2)
            load.assert_not_called()
            setup.assert_not_called()
            for level in (None, 0, 5):
                flags = [] if level is None else [option, str(level)]
                with patch.object(sys, "argv", [*args, "trt-fp16", "--http-rps", "1", *flags]):
                    self.assertEqual(onnx_bench.main(), 0)
                self.assertEqual(setup.call_args.kwargs["trt_builder_optimization_level"], level)
                settings = json.loads(output.call_args.args[0])["settings"]
                if level is None:
                    self.assertNotIn("trt_builder_optimization_level", settings)
                else:
                    self.assertEqual(settings["trt_builder_optimization_level"], level)

    def test_unavailable_provider_is_rejected_before_loading_models(self):
        with patch.object(onnx_cpu.ort, "get_available_providers", return_value=[CPU]):
            with self.assertRaisesRegex(RuntimeError, "CUDAExecutionProvider"):
                prepare("cuda", 1, [1], [])

    def test_tf32_cli_rejects_conflicts_before_loading_and_preserves_default_report(self):
        files = [(Mock(), {}) for _ in range(4)]
        args = ["onnx_bench.py", "--compact", "--batch", "4", "--limit", "4", "--http-rps", "1", "--backend"]
        with (patch.dict(os.environ),
              patch("practice_loadtool_v1.loadtool.load_answers", return_value=(files, {})) as load,
              patch("native_cpu.decode_jpeg"), patch.object(torch, "set_num_threads"),
              patch.object(onnx_bench, "prepare", return_value=(Mock(folded=True), {})) as setup,
              patch("evaluate.evaluate", return_value=dict(accuracy=1, images_over_model_deadline=0)),
              patch("bench_model.benchmark", return_value=[]),
              patch("builtins.print") as output, patch.object(sys, "stderr")):
            for backend in ("cuda", "cpu", "trt-fp16", "trt-fp16-ranked"):
                override = "0" if backend == "cuda" else "1"
                with (patch.dict(os.environ, {"NVIDIA_TF32_OVERRIDE": override}),
                      patch.object(sys, "argv", [*args, backend, "--use-tf32"]), self.assertRaises(SystemExit) as error):
                    onnx_bench.main()
                self.assertEqual(error.exception.code, 2)
            os.environ.pop("NVIDIA_TF32_OVERRIDE", None)
            load.assert_not_called()
            setup.assert_not_called()
            for enabled in (False, True):
                flags = ["--use-tf32"] if enabled else []
                with patch.object(sys, "argv", [*args, "cuda", *flags]):
                    self.assertEqual(onnx_bench.main(), 0)
                self.assertIs(setup.call_args.kwargs["use_tf32"], enabled)
                settings = json.loads(output.call_args.args[0])["settings"]
                if enabled:
                    self.assertIs(settings["use_tf32"], True)
                else:
                    self.assertNotIn("use_tf32", settings)

    def test_provider_registration_without_model_execution_is_rejected(self):
        copied = {"cat": "Node", "args": dict(provider=CUDA, op_name="MemcpyFromHost")}
        conv = {"cat": "Node", "args": dict(provider=CUDA, op_name="FusedConv")}
        cpu = {"cat": "Node", "args": dict(provider=CPU, op_name="Conv")}
        tensorrt = {"cat": "Node", "args": dict(provider=TRT, op_name="TRTKernel")}
        auxiliary = {"cat": "Node", "args": dict(provider=TRT, op_name="MemcpyToHost")}
        for events, backend in (([copied], "cuda"), ([conv, cpu], "cuda"), ([conv], "trt"),
                                ([tensorrt, cpu], "trt-fp16"), ([auxiliary], "trt"),
                                ([conv, tensorrt], "trt"), ([auxiliary, conv], "trt-fp16")):
            with self.assertRaises(RuntimeError):
                verify_execution(events, backend)
        self.assertEqual(verify_execution([conv, copied], "cuda")["convolutions"], {CUDA: 1})
        self.assertEqual(verify_execution([copied, tensorrt], "trt")["nodes"], {CUDA: 1, TRT: 1})
        self.assertEqual(verify_execution([auxiliary, tensorrt], "trt")["trt_kernels"], 1)

    def test_raw_comparison_rejects_incompatible_shapes(self):
        reference = tuple(torch.zeros((1, 133, bins)) for bins in (576, 768, 576))
        with self.assertRaises(ValueError):
            compare_outputs("pose", reference, (reference[1], reference[0], reference[2]), {})

    def test_compare_axes_and_reject_nonfinite_output(self):
        reference = tuple(torch.zeros((1, 133, 2)) for _ in range(3))
        changed = tuple(v.clone() for v in reference)
        changed[1][:] = .25
        report = {}
        compare_outputs("pose", reference, changed, report)
        self.assertEqual(report["y"]["max_abs"], .25)
        self.assertEqual(report["x"]["max_batch_mae"], 0.)
        changed[0][0, 0, 0] = torch.nan
        with self.assertRaises(ValueError):
            compare_outputs("pose", reference, changed, {})

    def test_image_level_tolerance_uses_millimetres(self):
        expected = dict(k2=[[0., 0.]] * 133, k3=[[0., 0., 0.]] * 133)
        tol = dict(keypoints_2d_px=3.5, keypoints_3d_mm=25.)
        values = [(expected["k2"], [[0., 0., z]] * 133) for z in (.024, .026)]
        report = compare_coordinates(values, [expected] * 2, tol)
        self.assertEqual(report, dict(passed=1, max_mean_px=0., max_mean_mm=26.))


if __name__ == "__main__":
    unittest.main()
