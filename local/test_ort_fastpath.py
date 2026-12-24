"""실제 가중치 없이 ORT 바인딩·축약 해제·동일 추론 복구를 기존 순위 판정과 대조한다."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import contextmanager, nullcontext, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch


AVAILABLE = all(find_spec(key) is not None for key in ("numpy", "torch", "onnx", "onnxruntime", "cv2"))
if AVAILABLE:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from onnx import TensorProto, helper, numpy_helper
    import onnx_best as best
    import onnx_bench as bench
    import onnx_cpu
    import ort_fastpath as fast
    from onnx_compact import compact_graph
    from onnx_export import digest


def session(model):
    onnx.checker.check_model(model, full_check=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def detector():
    """첫 픽셀에 따라 박스 거리가 변하며 7이면 동점, 255이면 비정상 거리를 출력한다."""
    model = best.raw_head()
    graph = model.graph
    del graph.input[:]
    graph.input.append(helper.make_tensor_value_info("pixels", TensorProto.UINT8, ["batch", *fast.PIXELS]))

    def const(name, data, dtype=np.float32):
        graph.initializer.append(numpy_helper.from_array(np.asarray(data, dtype=dtype), name))
        return name

    def op(kind, key, *args, **kwargs):
        graph.node.append(helper.make_node(kind, args, [key], **kwargs))
        return key

    flat = op("Reshape", "flat", "pixels", const("shape", [0, -1], np.int64))
    first = op("Gather", "first", flat, const("index", 0, np.int64), axis=1)
    cast = op("Cast", "as_float", first, to=TensorProto.FLOAT)
    point = op("Reshape", "point", cast, const("scalar", [0, 1, 1, 1], np.int64))
    value = op("Conv", "value", point, const("weight", np.ones((1, 1, 1, 1))))
    zero = op("Mul", "null", value, const("zero", 0))
    tie = op("Equal", "tie", value, const("seven", 7))
    bad = op("Equal", "bad", value, const("max_byte", 255))
    reg = op("Where", "distance", bad, const("nan", np.nan), value)
    for name, array in best.synthetic("normal").items():
        if name == "cls8":
            op("Where", name, tie, const("extra", best.synthetic("tie")[name]), const("base", array))
        elif name.startswith("cls"):
            op("Add", name, const("base_" + name, array), zero)
        else:
            op("Add", name, const("base_" + name, np.zeros_like(array)), reg if name == "reg8" else value)
    return model


def pixels(*levels):
    image = np.zeros((len(levels), *fast.PIXELS), np.uint8)
    image[:, 0, 0, 0] = levels
    return image


def pose():
    """관절 입력 가운데 화소를 세 축의 최고점으로 삼아 요청마다 좌표가 바뀌는지 확인한다."""
    shape = fast.MODELS["pose"][0]
    pixels_in = helper.make_tensor_value_info("pixels", TensorProto.UINT8, ["batch", *shape])
    center = (shape[0] // 2 * shape[1] + shape[1] // 2) * 3
    constants = [numpy_helper.from_array(np.array(data, dtype=dtype), name) for name, data, dtype in (
        ("flat_shape", [0, -1], np.int64), ("index", center, np.int64), ("scalar", [0, 1, 1, 1], np.int64),
        ("weight", np.ones((1, 1, 1, 1)), np.float32), ("row", [0, 1, 1], np.int64),
        ("joints", np.ones((1, 133, 1)), np.float32))]
    nodes = [helper.make_node("Reshape", ["pixels", "flat_shape"], ["flat"]),
             helper.make_node("Gather", ["flat", "index"], ["first"], axis=1),
             helper.make_node("Cast", ["first"], ["fp"], to=TensorProto.FLOAT),
             helper.make_node("Reshape", ["fp", "scalar"], ["point"]),
             helper.make_node("Conv", ["point", "weight"], ["out"]),
             helper.make_node("Reshape", ["out", "row"], ["bin"])]
    outputs = []
    for key, width in zip("xyz", (576, 768, 576), strict=True):
        constants.append(numpy_helper.from_array(np.arange(width, dtype=np.float32), key + "_axis"))
        nodes.extend([helper.make_node("Sub", ["bin", key + "_axis"], [key + "_dist"]),
                      helper.make_node("Abs", [key + "_dist"], [key + "_abs"]),
                      helper.make_node("Sub", ["joints", key + "_abs"], [key])])
        outputs.append(helper.make_tensor_value_info(key, TensorProto.FLOAT, ["batch", 133, width]))
    graph = helper.make_graph(nodes, "pose", [pixels_in], outputs, constants)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", fast.OPSET)], ir_version=8)


@contextmanager
def paired_graphs():
    """합성 모델만 격리된 임시 폴더에 두고 검출·관절 그래프의 실제 해시 연결도 검증한다."""
    with tempfile.TemporaryDirectory() as temp:
        source, target, packed = [Path(temp) / name for name in ("source", "raw", "compact")]
        for folder in (source, target, packed):
            folder.mkdir()
        cfg = dict(folded=0, strides=[8, 16, 32], threshold=.3, nms_pre=30000, max_per_img=300, iou=.65,
                   split=2., input_size=[288, 384, 288], z_range=2.1744869, root_z=5.14388)
        (source / "config.json").write_text(json.dumps(cfg))
        raw_manifest = dict(config_sha256=digest(source / "config.json"))
        compact_manifest = {}
        for name, model in (("det", detector()), ("pose", pose())):
            # 테스트 모델은 텐서를 직접 만들므로 내보내기 스크립트의 식별값만 둔다.
            origin = source / f"{name}.pt"
            origin.write_text(name)
            raw, compact = [folder / f"{name}.onnx" for folder in (target, packed)]
            onnx.save(model, raw)
            onnx.save(compact_graph(model, name), compact)
            raw_manifest[name] = dict(sha256=digest(raw), source_sha256=digest(origin))
            compact_manifest[name] = dict(sha256=digest(compact), source_sha256=raw_manifest[name]["sha256"])
        (target / "manifest.json").write_text(json.dumps(raw_manifest))
        (packed / "manifest.json").write_text(json.dumps(compact_manifest))
        with patch.multiple(onnx_cpu, SOURCE=source, TARGET=target, COMPACT=packed):
            yield raw_manifest["det"]["sha256"]


@unittest.skipUnless(AVAILABLE, "별도 ONNX 환경이 필요합니다.")
class FastPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.raw = session(fast.from_compact(compact_graph(detector(), "det")))
        cls.combined = session(best.best_graph(detector(), ranked=True))
        cls.reference = session(best.best_graph(best.raw_head(), ranked=True))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_only_validated_tail_is_removed(self):
        model = detector()
        expected = model.SerializeToString()
        restored = fast.from_compact(compact_graph(model, "det"))
        self.assertEqual(expected, restored.SerializeToString())
        with self.assertRaises(ValueError):
            fast.from_compact(restored)
        corrupt = compact_graph(detector(), "det")
        corrupt.graph.node[-1].name = "unexpected"
        with self.assertRaises(ValueError):
            fast.from_compact(corrupt)
        with self.assertRaises(ValueError):
            fast.BestBinding(self.combined, 2, "cpu")

    def compare(self, data):
        meta, values, dense = self.reference.run(None, data)
        tensors = tuple(torch.from_numpy(data[name]) for name in fast.OUTPUTS)
        packed = fast.summary(tensors).numpy()
        self.assertEqual(packed.nbytes, len(meta) * 36)
        np.testing.assert_array_equal(packed[:, 2], meta[:, 2])
        np.testing.assert_array_equal(packed[:, 3:5], values[:, :2])
        # TopK는 동점의 인덱스 순서를 다르게 반환해도 전체 출력을 복구해야 한다.
        old = Mock(side_effect=lambda i: dense[i:i+1])
        new = Mock(side_effect=lambda i: fast._one_image(tensors, i)[None])
        expected = best.restore_images(meta, values, old)
        actual = best.restore_images(packed[:, :3].astype(np.int32), packed[:, 3:], new)
        self.assertEqual(old.call_args_list, new.call_args_list)
        np.testing.assert_array_equal(actual, expected)
        for call in new.call_args_list:
            i, = call.args
            np.testing.assert_array_equal(dense[i], fast._one_image(tensors, i))

    def test_ranked_differential(self):
        cases = [best.synthetic(name) for name in ("normal", "tie", "invalid", "empty", "saturated")]
        self.compare({k: np.concatenate([row[k] for row in cases]) for k in cases[0]})
        rng = np.random.default_rng(442)
        for top in (-1.1, -.84729785, 0., 2., 8., 12., 20., 30.):
            data = best.synthetic("empty")
            for name in fast.OUTPUTS[:3]:
                cells = data[name].reshape(80, -1)
                cells[1, :350] = rng.uniform(-2, 8, size=350)
            data["cls16"][0, 0, 1, 3] = top
            data["cls8"][0, 0, 2, 5] = top - 2.
            self.compare(data)
        data = best.synthetic("empty")
        for name in fast.OUTPUTS[:3]:
            data[name].fill(1)
        self.compare(data)

    def test_nonfinite_values_on_unselected_cells(self):
        data = best.synthetic("normal")
        fields = tuple(torch.from_numpy(data[name]) for name in fast.OUTPUTS)
        for field in fields:
            saved = field[0, -1, -1, -1].item()
            for value in (np.nan, np.inf, -np.inf):
                field[0, -1, -1, -1] = value
                self.assertEqual(fast.summary(fields)[0, 2].item(), -1)
            field[0, -1, -1, -1] = saved

    def test_storage_covers_every_output_and_detects_nonfinite_in_any_image(self):
        binding = fast.BestBinding(self.raw, 2, "cpu")
        binding.run(pixels(2, 3))
        slot = binding.buffers[2]
        self.assertEqual(slot.storage.numel(), 2 * 84 * 8400)
        offset = 0
        with torch.inference_mode():
            for field in slot.fields:
                self.assertTrue(field.is_contiguous())
                self.assertEqual(field.data_ptr() - slot.storage.data_ptr(), offset)
                self.assertEqual(offset % 256, 0)
                offset += field.numel() * field.element_size()
                for value in (np.nan, np.inf, -np.inf):
                    before = field[1, -1, -1, -1].item()
                    field[1, -1, -1, -1] = value
                    np.testing.assert_array_equal(slot.reduce()[:, 2], [-1, -1])
                    field[1, -1, -1, -1] = before
            self.assertEqual(offset, slot.storage.numel() * 4)

    def test_binding_reuse_and_independent_fallback(self):
        reference = best.BestBinding(self.combined, 4, "cpu", per_image=True)
        candidate = fast.BestBinding(self.raw, 4, "cpu")
        raw = {}
        for data in (pixels(2, 7, 0, 3), pixels(3), pixels(7, 5), pixels(1, 6, 8, 9)):
            expected, actual = {}, {}
            rows, = reference.run(data, on_dense=expected.__setitem__)
            result, = candidate.run(data, on_dense=actual.__setitem__)
            self.assertEqual(list(actual), list(expected))
            np.testing.assert_array_equal(result, rows)
            for i in actual:
                np.testing.assert_array_equal(actual[i], expected[i])
            if not raw:
                raw, owner = actual, candidate.buffers[4]
                saved = {i: x.copy() for i, x in raw.items()}
        self.assertIs(candidate.buffers[4], owner)
        for i, value in raw.items():
            np.testing.assert_array_equal(value, saved[i])
        self.assertEqual(candidate.dense_reads, 3)
        self.assertEqual(candidate.read_bytes, 11 * 36 + 3 * 84 * 8400 * 4)
        self.assertEqual(candidate.read_bytes, reference.read_bytes)

    def test_no_raw_copy_in_common_case_and_failed_run(self):
        binding = fast.BestBinding(self.raw, 2, "cpu")
        with patch.object(fast, "_one_image", side_effect=AssertionError("전체 출력 읽기")):
            rows, = binding.run(np.broadcast_to(np.uint8(4), (2, *fast.PIXELS)))
        np.testing.assert_array_equal(rows[:, 82:], np.full((2, 4), 4))
        self.assertEqual(binding.read_bytes, 72)
        with self.assertRaises(ValueError):
            binding.run(pixels(3, 255))
        self.assertEqual(binding.dense_reads, 0)
        self.assertNotIn(2, binding.buffers)
        with patch.object(self.raw, "run_with_iobinding", side_effect=RuntimeError("실행 실패")):
            with self.assertRaises(RuntimeError):
                binding.run(pixels(5))
        self.assertNotIn(1, binding.buffers)
        rows, = binding.run(pixels(6))
        np.testing.assert_array_equal(rows[0, 82:], [6] * 4)
        with self.assertRaises(RuntimeError):
            binding.capture_warmed()

    def test_capture_replay_reads_current_slot(self):
        # 실제 CUDA 속도·지원 여부는 이 CPU 모의 검사로 판단하지 않는다.
        binding = fast.BestBinding(self.raw, 1, "cpu")
        binding.run(pixels(2))
        slot = binding.buffers[1]
        slot.graph, slot.packed = Mock(), slot.reduce()
        slot.graph.replay.side_effect = lambda: slot.packed.copy_(fast.summary(slot.fields, slot.storage))
        rows, = binding.run(pixels(11))
        slot.graph.replay.assert_called_once_with()
        np.testing.assert_array_equal(rows[0, 82:], [11] * 4)

    def test_capture_failure_cannot_reuse_or_silently_replace_the_failed_slot(self):
        binding = fast.BestBinding(self.raw, 2, "cpu")
        binding.run(pixels(4))
        binding.reset_counters()
        slot = binding.buffers[1]
        slot.graph, slot.packed = Mock(), slot.reduce()
        binding.captured = True
        slot.graph.replay.side_effect = RuntimeError("재실행 실패")
        with self.assertRaisesRegex(RuntimeError, "재실행 실패"):
            binding.run(pixels(2))
        self.assertFalse(binding.buffers)
        with self.assertRaisesRegex(RuntimeError, "캡처"):
            binding.run(pixels(7))
        with self.assertRaisesRegex(RuntimeError, "실행 횟수"):
            binding.execution([1])

    def test_levels_requires_its_own_options(self):
        self.assertEqual(bench.LEVELS, ("cpu-levels", "cuda-levels", "trt-fp16-levels"))
        with patch.object(bench, "OnnxModel") as make:
            for name in bench.LEVELS:
                for options in (dict(compact=False), dict(compact=True, io_binding=False)):
                    with self.assertRaises(ValueError):
                        bench.prepare(name, 1, [1], [0], **options)
            for name in ("cpu-levels", "cuda-ranked", "cpu"):
                with self.assertRaises(ValueError):
                    bench.prepare(name, 1, [1], [0], compact=True, capture_levels=True)
            with patch.object(ort, "get_available_providers", return_value=[bench.TRT, bench.CUDA]), \
                    patch.object(torch.cuda, "Stream", return_value=Mock(cuda_stream=123)):
                for name in ("cuda-levels", "trt-fp16-levels"):
                    with self.assertRaisesRegex(RuntimeError, "분리"):
                        bench.prepare(name, 1, [1], [0], compact=True)
            make.assert_not_called()
        for options in (dict(fixed_batch=4), dict(ranked_batch=2), dict(compact=False)):
            with self.assertRaises(ValueError):
                onnx_cpu.OnnxCPU(threads=1, levels_batch=2, **{"compact": True, **options})

    def test_both_sessions_warmup_ranked_parity_and_recovery(self):
        images = [np.full((180, 240, 3), value, np.uint8) for value in (3, 7, 0)]
        with paired_graphs() as raw_digest:
            model, where = bench.prepare("cpu-levels", 1, [2], images, compact=True, warmup_batches=(1,))
            # 신규 실험 모듈이 없는 패키지에서도 이전 경로는 실행한다.
            with patch.dict(sys.modules, {"ort_fastpath": None}):
                baseline, old = bench.prepare("cpu-ranked", 1, [1, 2], images, compact=True, packaged=True)
            self.assertTrue(model.levels and model.ranked)
            self.assertFalse(baseline.levels)
            self.assertNotIn("levels_sha256", old["det"])
            self.assertNotIn("ranked_sha256", where["det"])
            self.assertEqual(where["det"]["levels_sha256"], raw_digest)
            self.assertEqual(where["det"]["raw_outputs"], list(fast.OUTPUTS))
            self.assertEqual(where["det"]["raw_bytes_per_image"], 2822400)
            self.assertEqual(where["det"]["summary_bytes"], 36)
            self.assertEqual(where["det"]["summary_device"], "cpu")
            self.assertEqual(where["det"]["summary_precision"], "fp32")
            self.assertEqual(where["det"]["captured_batches"], [])
            self.assertTrue(where["det"]["io_binding"])
            self.assertEqual(where["det"]["warmup"], dict(summary_calls={1: 1, 2: 1}, summary_replays={},
                                                           detector_bytes=3 * 36 + 2822400, dense_images=1))
            self.assertEqual(where["pose"]["warmup_indices_bytes"], 3 * 133 * 3 * 4)
            for stage in where.values():
                self.assertGreater(stage["convolutions"][bench.CPU], 0)
            for group in (images[:2], images[1:], images[:1]):
                actual = model(group)
                self.assertEqual(actual, baseline(group))
                for xy, xyz in actual:
                    self.assertEqual(np.asarray(xy).shape, (133, 2))
                    self.assertEqual(np.asarray(xyz).shape, (133, 3))
            usage = model.fixed_detector.execution([2, 2, 1])
            self.assertEqual(usage["dense_images"], 3)
            self.assertEqual(usage["detector_bytes"], 5 * 36 + 3 * 2822400)
            with self.assertRaises(RuntimeError):
                model.fixed_detector.execution([1, 1, 1, 1, 1])
            with patch.object(model.sessions["pose"], "run", side_effect=RuntimeError("관절 실행 실패")):
                with self.assertRaisesRegex(RuntimeError, "관절 실행 실패"):
                    model(images[:2])
            self.assertEqual(model(images[1:]), baseline(images[1:]))

    def test_cpu_levels_cli_partial_batch_and_accounting(self):
        samples = [(Mock(), None) for _ in range(3)]
        for i, (source, _) in enumerate(samples):
            source.read_bytes.return_value = 2 + i

        def run_samples(model, items, _, size, *, decode_jpeg):
            for start in range(0, len(items), size):
                images = [decode_jpeg(p.read_bytes()) for p, _ in items[start:start + size]]
                self.assertEqual(len(model(images)), len(images))
            # 합성 입력으로 계측과 실패 판정만 확인한다. 실제 정답 파일은 읽지 않는다.
            return dict(accuracy=0., images_over_model_deadline=0)

        deps = {"evaluate": Mock(evaluate=run_samples), "bench_model": Mock(),
                "practice_loadtool_v1.loadtool": Mock(load_answers=Mock(return_value=(samples, None)))}
        argv = ["onnx_bench.py", "--backend", "cpu-levels", "--compact", "--threads", "1",
                "--batch", "2", "--limit", "3"]
        stream = io.StringIO()
        with paired_graphs(), patch.dict(sys.modules, deps), patch.object(sys, "argv", argv), \
                patch("native_cpu.decode_jpeg", side_effect=lambda v: np.full((90, 180, 3), v, np.uint8)), \
                redirect_stdout(stream):
            self.assertEqual(bench.main(), 1)
        record = json.loads(stream.getvalue())
        self.assertEqual(record["profile"], "onnx-compact-cpu-levels")
        self.assertEqual(record["summary_calls"], {"1": 1, "2": 1})
        self.assertEqual(record["summary_replays"], {})
        self.assertEqual(record["detector_bytes"], 3 * 36)
        self.assertEqual(record["output_bytes"]["pose"], 3 * 133 * 3 * 4)

    def test_stream_registration_must_agree_before_warmup(self):
        binding = fast.BestBinding(self.raw, 1, "cpu")
        stream = Mock(device=torch.device("cuda:0"), cuda_stream=51)
        with self.assertRaises(ValueError):
            binding.bind_compute_stream(stream)
        binding.device = "cuda"
        providers = ["TensorrtExecutionProvider", "CUDAExecutionProvider"]
        options = {p: {"user_compute_stream": "51"} for p in providers}
        with patch.object(self.raw, "get_provider_options", return_value=options), \
                patch.object(self.raw, "get_providers", return_value=providers):
            binding.bind_compute_stream(stream)
            self.assertIs(binding.stream, stream)
            options[providers[1]]["user_compute_stream"] = "52"
            with self.assertRaises(ValueError):
                binding.bind_compute_stream(stream)

    def test_gpu_provider_wiring_without_device_execution(self):
        # 공급자의 설정과 프로파일 형식만 모의한다. 실제 GPU 실행이나 속도 검증은 아니다.
        def session_factory(path, options, providers):
            result = Mock()
            result.get_providers.return_value = [name for name, _ in providers] + [bench.CPU]
            result.get_provider_options.return_value = dict(providers)
            result.get_inputs.return_value = self.raw.get_inputs()
            result.get_outputs.return_value = self.raw.get_outputs()
            provider = providers[0][0]
            op = "TRTKernel" if provider == bench.TRT else "Conv"
            trace = Path(options.profile_file_prefix + ".json")
            trace.write_text(json.dumps([dict(cat="Node", args=dict(provider=provider, op_name=op))]))
            result.end_profiling.return_value = str(trace)
            return result

        def model_factory(threads, factory, *, compact, packaged, levels_batch):
            self.assertTrue(compact and packaged)
            self.assertEqual(levels_batch, 2)
            sessions = {name: factory(name, name, ort.SessionOptions()) for name in ("det", "pose")}
            binding = fast.BestBinding(sessions["det"], levels_batch, "cuda")
            model = Mock(sessions=sessions, levels=True, fixed_detector=binding, fixed_sha256="a" * 64,
                         output_bytes=dict(det=0, pose=0))

            def warmup(images):
                self.assertIs(binding.stream, model.compute_streams["det"])
                model.output_bytes["pose"] += len(images) * 133 * 3 * 4
                binding.read_bytes += len(images) * 36
                binding.calls[len(images)] += 1
            model.side_effect = warmup
            return model

        for backend in ("cuda-levels", "trt-fp16-levels"):
            streams = [Mock(device=torch.device("cuda:0"), cuda_stream=i) for i in (123467, 234578)]
            with patch.object(ort, "get_available_providers", return_value=[bench.TRT, bench.CUDA]), \
                    patch.object(ort, "InferenceSession", side_effect=session_factory), \
                    patch.object(torch.cuda, "Stream", side_effect=streams), \
                    patch.object(bench, "OnnxModel", side_effect=model_factory), \
                    patch.object(bench, "trt_input_graph", return_value="b"*64) as rewrite, \
                    patch.object(fast.BestBinding, "capture_warmed", return_value=(1, 2)) as capture:
                model, placement = bench.prepare(backend, 1, [1, 2], [0, 1], compact=True, packaged=True,
                                                 capture_levels=True)
            model.enable_cuda_io.assert_called_once_with(2)
            capture.assert_called_once()
            self.assertEqual(rewrite.call_count, 2 if backend == "trt-fp16-levels" else 0)
            self.assertNotIn("123467", json.dumps(placement))
            self.assertNotIn("234578", json.dumps(placement))
            self.assertEqual(placement["det"]["captured_batches"], [1, 2])
            for stage in placement.values():
                self.assertTrue(stage["dedicated_stream"])
                self.assertFalse(stage["use_tf32"])
                if backend == "trt-fp16-levels":
                    self.assertTrue(stage["trt_fp16_enable"])

    def test_unsafe_slot_is_not_released_after_sync_failure(self):
        binding = fast.BestBinding(self.raw, 1, "cpu")
        binding.run(pixels(6))
        slot = binding.buffers[1]
        # 메모리는 CPU에 둔 채 외부 버퍼를 쓰는 장치에서 동기화가 중단된 상황만 재현한다.
        binding.stream = Mock()
        with patch.object(binding, "_context", side_effect=nullcontext), \
                patch.object(self.raw, "run_with_iobinding", side_effect=RuntimeError("추론 실패")), \
                patch.object(torch.cuda, "synchronize", side_effect=RuntimeError("장치 종료")):
            with self.assertRaisesRegex(RuntimeError, "사용 종료"):
                binding.run(pixels(1))
            self.assertIs(binding.unsafe_buffer, slot)
            self.assertFalse(binding.buffers)
            with self.assertRaisesRegex(RuntimeError, "새 검출"):
                binding.run(pixels(2))


if __name__ == "__main__":
    unittest.main()
