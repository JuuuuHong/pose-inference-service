"""TensorRT가 없는 환경에서 합성 그래프와 CPU 모의 엔진만으로 직접 실행 경로를 검사한다."""
import json
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from contextvars import copy_context
from importlib.util import find_spec
from math import prod
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch


AVAILABLE = all(find_spec(name) is not None for name in ("numpy", "onnx", "onnxruntime", "torch", "cv2"))
if AVAILABLE:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from onnx import TensorProto, helper
    import direct_trt as direct
    import onnx_bench


def fake_trt():
    return SimpleNamespace(
        uint8="uint8", float32="float32", Logger=Mock(), Runtime=Mock(), __version__="10.4.0",
        TensorIOMode=SimpleNamespace(INPUT="input", OUTPUT="output"),
        TensorLocation=SimpleNamespace(DEVICE="device"), TensorFormat=SimpleNamespace(LINEAR="linear"),
        ProfilingVerbosity=SimpleNamespace(DETAILED="detailed"), LayerInformationFormat=SimpleNamespace(JSON="json"),
        MemoryPoolType=SimpleNamespace(WORKSPACE="workspace"),
        BuilderFlag=SimpleNamespace(FP16="fp16", TF32="tf32", INT8="int8"))


def fake_builder(opts, name):
    builder = Mock(platform_has_fast_fp16=True)
    config = builder.create_builder_config.return_value
    profile = builder.create_optimization_profile.return_value
    # 실제 10.4 Python 바인딩은 성공 후 None을 반환하고 별도 메서드로 크기를 읽는다.
    profile.set_shape.return_value = None
    profile.get_shape.return_value = [list(row) for row in opts.profile(name)]
    config.add_optimization_profile.return_value = 0
    flags = {"tf32", "int8"}
    config.get_flag.side_effect = flags.__contains__
    config.set_flag.side_effect = flags.add
    config.clear_flag.side_effect = flags.discard
    config.get_memory_pool_limit.return_value = opts.workspace_mib << 20
    return builder, config, profile, flags


def inspection(fmt, layer="CaskConvolution"):
    tensor = {"Format/Datatype": f"Row major linear {fmt} format"}
    return json.dumps(dict(Layers=[dict(LayerType=layer, Inputs=[tensor], Outputs=[tensor])]))


def fake_engine(name, options):
    keys = direct.MODELS[name][1]
    tails = {"pixels": direct.MODELS[name][0], **dict(zip(keys, direct.SHAPES[name], strict=True))}
    engine = Mock(num_io_tensors=len(tails), num_optimization_profiles=1, profiling_verbosity="detailed",
                  device_memory_size=1024)
    engine.get_tensor_name.side_effect = list(tails).__getitem__
    engine.get_tensor_shape.side_effect = lambda key: (-1, *tails[key])
    engine.get_tensor_dtype.side_effect = lambda key: "uint8" if key == "pixels" else "float32"
    engine.get_tensor_mode.side_effect = lambda key: "input" if key == "pixels" else "output"
    engine.get_tensor_location.return_value = "device"
    engine.get_tensor_format.return_value = "linear"
    engine.get_tensor_profile_shape.return_value = options.profile(name)
    inspector = engine.create_engine_inspector.return_value
    inspector.get_engine_information.return_value = inspection(options.precision)
    ctx = engine.create_execution_context.return_value
    ctx.infer_shapes.return_value = []
    ctx.addresses = {}

    def set_shape(key, shape):
        ctx.size = shape[0]
        return key == "pixels" and shape[1:] == tails[key]

    def strides(key):
        shape = ctx.get_tensor_shape(key)
        return tuple(prod(shape[i + 1:]) for i in range(len(shape)))

    def register(key, pointer):
        ctx.addresses[key] = pointer
        return True

    ctx.set_input_shape.side_effect = set_shape
    ctx.get_tensor_shape.side_effect = lambda key: (ctx.size, *tails[key])
    ctx.get_tensor_strides.side_effect = strides
    ctx.set_tensor_address.side_effect = register
    ctx.get_tensor_address.side_effect = ctx.addresses.__getitem__
    return engine


def fake_buffers(stage):
    """실제 장치 할당만 대체한다. 크기·주소 변경과 요약 및 좌표 복원은 어댑터를 그대로 쓴다."""
    stage.input = torch.empty((stage.options.maximum, *direct.MODELS[stage.name][0]), dtype=torch.uint8)
    stage.storage = torch.empty(stage.options.maximum * sum(stage.lengths), dtype=torch.float32)

    def launch(ctx, stream):
        if stream != stage.stream.cuda_stream:
            raise AssertionError("현재 모델의 스트림이 아닙니다.")
        fields = dict(zip(direct.MODELS[stage.name][1], stage.fields, strict=True))
        for key, value in {"pixels": stage.source, **fields}.items():
            if ctx.addresses[key] != value.data_ptr():
                raise AssertionError("이전 배치의 주소가 남았습니다.")
        for i, image in enumerate(stage.source):
            if stage.name == "det":
                level = int(image[0, 0, 0])
                for name, tensor in fields.items():
                    tensor[i].fill_(-20 if name.startswith("cls") else level)
                fields["cls16"][i, 0, 3, 5] = 3
                if level == 7:
                    fields["cls8"][i, 0, 5, 17] = 3
            else:
                level = int(image[192, 144, 0])
                for tensor in fields.values():
                    tensor[i].zero_()
                    # 5는 수치 좌표가 그대로인 낮은 관절 신뢰도 사례다.
                    tensor[i, :, level:level+2] = .4 if level == 5 else 1
        return True

    def fresh():
        ctx = fake_engine(stage.name, stage.options).create_execution_context()
        ctx.execute_async_v3.side_effect = lambda stream: launch(ctx, stream)
        return ctx
    stage.context.execute_async_v3.side_effect = lambda stream: launch(stage.context, stream)
    stage.engine.create_execution_context.side_effect = fresh


@contextmanager
def mock_graphs(*, skip=None):
    """CPU에서 새 입력으로 엔진과 요약을 다시 실행해 그래프의 제어 흐름만 점검한다."""
    recording = []
    original = direct._Stage._forward

    @contextmanager
    def capture(graph, stream):
        recording.append((graph, stream))
        try:
            yield
        finally:
            recording.pop()

    def forward(stage, ctx):
        out = original(stage, ctx)
        if recording:
            graph, stream = recording[-1]
            if stream is not stage.stream:
                raise AssertionError("캡처 스트림이 실행 스트림과 다릅니다.")

            def replay():
                if skip != "all":
                    result = original(stage, ctx)
                    if skip != "summary":
                        out.copy_(result)
            graph.replay.side_effect = replay
        return out

    with patch.object(direct._Stage, "_forward", forward), \
            patch.object(torch.cuda, "graph", side_effect=capture), \
            patch.object(torch.cuda, "CUDAGraph", side_effect=Mock):
        yield


@contextmanager
def paired(maximum=2, optimum=None):
    trt = fake_trt()

    def deserialize(plan):
        name, _, precision = plan.decode().partition("/")
        options = direct.Options(maximum, min(3, maximum) if optimum is None else optimum, precision or "fp16")
        return fake_engine(name, options)

    def serialize(t, log, n, p, opts):
        return (n if opts.precision == "fp16" else n + "/fp32").encode()

    trt.Runtime.return_value.deserialize_cuda_engine.side_effect = deserialize
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        cfg = dict(strides=[8, 16, 32], threshold=.3, nms_pre=30000, max_per_img=300, iou=.65,
                   input_size=[288, 384, 288], split=2., folded=0, z_range=2.1744869, root_z=5.14388)
        (folder / "config.json").write_text(json.dumps(cfg))
        for name in direct.MODELS:
            (folder / f"{name}.onnx").write_bytes(name.encode())
        streams = [Mock(cuda_stream=i) for i in range(1, 25)]
        with (patch.object(direct, "_runtime", return_value=(trt, {"tensorrt": trt.__version__})),
              patch.multiple(direct.onnx_cpu, SOURCE=folder, COMPACT=folder, verify_manifest=Mock()),
              patch.object(direct, "_build", side_effect=serialize) as build,
              patch.object(direct._Stage, "_allocate", fake_buffers),
              patch.object(torch.cuda, "Stream", side_effect=streams),
              patch.object(torch.cuda, "stream", side_effect=lambda _: nullcontext()),
              patch.object(torch.cuda, "device", side_effect=lambda _: nullcontext())):
            yield folder / "cache", build


@contextmanager
def selective_pair(*, issue=None):
    """파싱 결과만 합성 네트워크로 교체한다. 선택·설정·실제 형식 검사는 같은 함수를 쓴다."""
    import test_trt_selective as fixture
    policy = direct._selective()
    with paired() as (folder, build):
        trt = direct._runtime.return_value[0]
        for key in ("LayerType", "BuilderFlag", "NetworkDefinitionCreationFlag"):
            setattr(trt, key, getattr(fixture.TRT, key))
        from_plan = trt.Runtime.return_value.deserialize_cuda_engine.side_effect
        sources = {name: direct.digest(direct.onnx_cpu.COMPACT / f"{name}.onnx") for name in direct.MODELS}
        built = []

        @contextmanager
        def parsed(t, logger, name, source, options):
            network = fixture.detector() if name == "det" else fixture.pose()
            for value in network.tensors.values():
                value.dtype = t.float32
            config = fixture.config()
            config.profiling_verbosity = t.ProfilingVerbosity.DETAILED
            config.builder_optimization_level = options.optimization_level

            def serialize(graph, cfg):
                if cfg.flags != {"FP16", "OBEY_PRECISION_CONSTRAINTS"}:
                    raise AssertionError("빌드 전에 FP32 필수 제약을 확인하지 못했습니다.")
                layers = [fixture.entry("backbone", "CaskConvolution", "Linear Half format")]
                for layer in graph.layers:
                    if not layer.precision_is_set:
                        continue
                    if layer.precision != t.float32 or layer.get_output_type(0) != t.float32:
                        raise AssertionError("FP32 계산과 출력 조건이 일치하지 않습니다.")
                    op = "CublasGemm" if layer.type == "MATRIX_MULTIPLY" else layer.type
                    layers.append(fixture.entry(layer.name, op, "FP32"))
                if issue == "missing":
                    layers.pop()
                if issue == "conflict":
                    layers[1]["Inputs"][0]["Format/Datatype"] = "Half"
                built.append(name)
                return json.dumps(dict(name=name, Layers=layers)).encode()

            yield SimpleNamespace(build_serialized_network=serialize), network, config

        def deserialize(plan):
            if not plan.startswith(b"{"):
                return from_plan(plan)
            engine = from_plan(json.loads(plan)["name"].encode())
            engine.create_engine_inspector.return_value.get_engine_information.return_value = plan.decode()
            return engine

        trt.Runtime.return_value.deserialize_cuda_engine.side_effect = deserialize
        with (patch.dict(policy.SOURCE, sources), patch.object(direct, "_network", parsed),
              patch.object(policy, "configure", wraps=policy.configure) as configure,
              patch.object(policy, "inspect", wraps=policy.inspect) as inspect):
            yield SimpleNamespace(cache=folder, build=build, built=built, configure=configure, inspect=inspect,
                                  deserialize=trt.Runtime.return_value.deserialize_cuda_engine)


def prefix(name):
    pixels = helper.make_tensor_value_info("pixels", TensorProto.UINT8, ["batch", *direct.MODELS[name][0]])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, ["batch", 3, *direct.MODELS[name][0][:2]])
    nodes = [helper.make_node("Transpose", ["pixels"], ["transposed"], perm=[0, 3, 1, 2]),
             helper.make_node("Cast", ["transposed"], ["out"], to=TensorProto.FLOAT)]
    return helper.make_model(helper.make_graph(nodes, name, [pixels], [out]), ir_version=8,
                             opset_imports=[helper.make_opsetid("", direct.OPSET)])


@unittest.skipUnless(AVAILABLE, "ONNX 검사 환경이 필요합니다.")
class DirectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.sample = [np.full((240, 320, 3), value, np.uint8) for value in (3, 7)]

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_uint8_cast_before_transpose_preserves_every_value(self):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        for name, (shape, _) in direct.MODELS.items():
            model = prefix(name)
            data = np.arange(prod(shape), dtype=np.uint8).reshape(1, *shape)

            def run():
                onnx.checker.check_model(model, full_check=True)
                session = ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])
                return session.run(None, {"pixels": data})[0]
            expected = run()
            direct._cast_first(model.graph, name)
            self.assertEqual([op.op_type for op in model.graph.node], ["Cast", "Transpose"])
            np.testing.assert_array_equal(run(), expected)
            bad = prefix(name)
            bad.graph.node.append(helper.make_node("Identity", ["transposed"], ["also"]))
            with self.assertRaises(ValueError):
                direct._cast_first(bad.graph, name)

    def test_ort_trt_temp_graph_casts_first_without_mutating_input(self):
        with tempfile.TemporaryDirectory() as work:
            source, target = (Path(work) / name for name in ("original.onnx", "cast.onnx"))
            for name in direct.MODELS:
                original = prefix(name)
                onnx.save(original, source)
                previous = source.read_bytes()
                checksum = onnx_bench.trt_input_graph(source, target, name)
                self.assertEqual(previous, source.read_bytes())
                self.assertEqual(checksum, direct.digest(target))
                graph = onnx.load(target).graph
                self.assertEqual(graph.node[0].op_type, "Cast")
                self.assertEqual(list(graph.node[0].input), ["pixels"])
                self.assertEqual(graph.node[1].op_type, "Transpose")
                self.assertEqual(graph.node[1].output, original.graph.node[1].output)

    def test_exact_compact_tail_required(self):
        for name in direct.MODELS:
            model = prefix(name)
            del model.graph.output[:]
            outputs = [helper.make_tensor_value_info(k, TensorProto.FLOAT, ["batch", *s])
                       for k, s in zip(direct.MODELS[name][1], direct.SHAPES[name], strict=True)]
            model.graph.output.extend(outputs)
            direct.compact_graph(model, name)
            end = model.graph.node[-1]
            before, end.name = end.name, "unexpected"
            with self.assertRaises(ValueError):
                direct.raw_graph(model, name)
            end.name = before
            direct.raw_graph(model, name)
            self.assertEqual(tuple(v.name for v in model.graph.output), direct.MODELS[name][1])

    def test_options_profile_and_builder_readback(self):
        trt = fake_trt()
        for name in ("det", "pose"):
            for precision in ("fp16", "fp32"):
                for maximum in (4, 8, 16):
                    opts = direct.Options(maximum, maximum, precision)
                    builder, config, profile, flags = fake_builder(opts, name)
                    self.assertIs(direct._builder_config(trt, builder, name, opts), config)
                    self.assertEqual(flags, {"fp16"} if precision == "fp16" else set())
                    profile.set_shape.assert_called_once_with("pixels", *opts.profile(name))
                    profile.get_shape.assert_called_once_with("pixels")
                    config.add_optimization_profile.assert_called_once_with(profile)
        for bad in ({"maximum": 0}, {"optimum": True}, {"precision": "int8"}, {"optimization_level": 6}):
            with self.assertRaises(ValueError):
                direct.Options(**bad)

    def test_tf32_opt_in_flag_and_reject_override(self):
        trt = fake_trt()
        for stage in ("det", "pose"):
            opts = direct.Options(4, 4, "tf32")
            with patch.dict(os.environ):
                os.environ.pop("NVIDIA_TF32_OVERRIDE", None)
                builder, config, profile, flags = fake_builder(opts, stage)
                flags.clear()
                direct._builder_config(trt, builder, stage, opts)
                self.assertEqual(flags, {"tf32"})
                self.assertNotEqual(direct._key(stage, "x", opts, {}),
                                    direct._key(stage, "x", direct.Options(4, 4, "fp32"), {}))
                builder, config, profile, flags = fake_builder(opts, stage)
                config.get_flag.side_effect = lambda key: False if key == "tf32" else key in flags
                with self.assertRaisesRegex(RuntimeError, "TF32"):
                    direct._builder_config(trt, builder, stage, opts)
                for value in ("", "0", "1"):
                    os.environ["NVIDIA_TF32_OVERRIDE"] = value
                    with self.assertRaisesRegex(RuntimeError, "TF32"):
                        direct._builder_config(trt, builder, stage, opts)

    def test_profile_false_invalid_or_inconsistent_readback_never_registers(self):
        trt, opts = fake_trt(), direct.Options()
        for bad in (False, RuntimeError("형상 거부")):
            builder, config, profile, _ = fake_builder(opts, "det")
            profile.set_shape.side_effect = [bad]
            message = "반환값=False" if bad is False else "오류=형상 거부"
            with self.assertRaisesRegex(RuntimeError, "det TensorRT set_shape.*" + message):
                direct._builder_config(trt, builder, "det", opts)
            profile.get_shape.assert_not_called()
            config.add_optimization_profile.assert_not_called()
        for bad in (None, [], opts.profile("pose"), opts.profile("det")[::-1], RuntimeError("형상 없음")):
            builder, config, profile, _ = fake_builder(opts, "det")
            profile.get_shape.side_effect = [bad]
            with self.assertRaisesRegex(RuntimeError, r"det TensorRT .*get_shape.*기대값=.*(실측값=|오류=)"):
                direct._builder_config(trt, builder, "det", opts)
            config.add_optimization_profile.assert_not_called()
        builder, config, profile, _ = fake_builder(opts, "det")
        profile.set_shape.return_value = True
        self.assertIs(direct._builder_config(trt, builder, "det", opts), config)

    def test_builder_reports_failed_setting_and_its_actual_value(self):
        trt, opts = fake_trt(), direct.Options()
        for key, bad in (("FP16", False), ("TF32", True), ("INT8", True), ("WORKSPACE", 4096),
                         ("add_optimization_profile", -1), ("add_optimization_profile", False),
                         ("platform_has_fast_fp16", False)):
            builder, config, _, flags = fake_builder(opts, "pose")
            if key == "WORKSPACE":
                config.get_memory_pool_limit.return_value = bad
            elif key == "add_optimization_profile":
                config.add_optimization_profile.return_value = bad
            elif key == "platform_has_fast_fp16":
                builder.platform_has_fast_fp16 = bad
            else:
                config.get_flag.side_effect = lambda flag: bad if flag == key.lower() else flag in flags
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, f"pose .*{key}.*기대값=.*실측값={bad}"):
                direct._builder_config(trt, builder, "pose", opts)
        for key, bad in (("profiling_verbosity", "none"), ("builder_optimization_level", 1)):
            builder, config, _, _ = fake_builder(opts, "pose")
            with patch.object(type(config), key, PropertyMock(return_value=bad), create=True), \
                    self.assertRaisesRegex(RuntimeError, f"pose .*{key}.*기대값=.*실측값={bad!r}"):
                direct._builder_config(trt, builder, "pose", opts)

    def test_parser_and_serialization_errors_are_fatal(self):
        trt = fake_trt()
        trt.Builder, trt.OnnxParser = Mock(), Mock()
        parser = trt.OnnxParser.return_value
        builder = trt.Builder.return_value

        def parse(path):
            graph = onnx.load(path).graph
            self.assertEqual([n.op_type for n in graph.node], ["Cast", "Transpose"])
            return True

        model = prefix("det")
        direct._cast_first(model.graph, "det")
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(direct, "raw_graph", side_effect=lambda m, name: m), \
                patch.object(direct, "_builder_config", return_value="config"):
            path = Path(tmp) / "raw.onnx"
            onnx.save(model, path)
            parser.parse_from_file.side_effect = parse
            builder.build_serialized_network.return_value = b"plan"
            self.assertEqual(direct._build(trt, "logger", "det", path, direct.Options()), b"plan")
            builder.build_serialized_network.return_value = None
            with self.assertRaisesRegex(RuntimeError, "빌드"):
                direct._build(trt, "logger", "det", path, direct.Options())
            parser.parse_from_file.side_effect = None
            parser.parse_from_file.return_value = False
            parser.num_errors = 1
            parser.get_error.return_value = "테스트 파싱 실패"
            with self.assertRaisesRegex(RuntimeError, "파싱 실패"):
                direct._build(trt, "logger", "det", path, direct.Options())
            self.assertEqual(builder.build_serialized_network.call_count, 2)

    def test_engine_contract_and_fp16_layer_evidence(self):
        trt, options = fake_trt(), direct.Options()
        engine = fake_engine("det", options)
        direct._engine_contract(trt, engine, "det", options)
        ctx = engine.create_execution_context()
        inspector = engine.create_engine_inspector()
        self.assertEqual(direct._layer_formats(trt, engine, ctx, "fp16")["fp16_conv_io"], 1)
        self.assertIs(inspector.execution_context, ctx)
        for record in (inspection("FP32"), inspection("Half", "Reformat"), inspection("BF16"), "{}"):
            inspector.get_engine_information.return_value = record
            with self.assertRaises(RuntimeError):
                direct._layer_formats(trt, engine, ctx, "fp16")
        for key, value in (("get_tensor_dtype", "float32"), ("get_tensor_location", "host"),
                           ("get_tensor_format", "CHW4"), ("get_tensor_profile_shape", [(2, 640, 640, 3)] * 3)):
            with patch.object(engine, key, return_value=value), self.assertRaises(RuntimeError):
                direct._engine_contract(trt, engine, "det", options)

    def test_device_summary_ties_validity_and_nonfinite(self):
        axes = [torch.zeros((2, *shape)) for shape in direct.SHAPES["pose"]]
        for axis in axes:
            axis[:, :, 11:13] = 2
        axes[0][0, 5].zero_()
        axes[2][1, 7].zero_()
        data = torch.cat([t.flatten() for t in axes])
        result = direct._pose_summary(axes, data)
        self.assertEqual(result[0, 5].tolist(), [-1] * 3)
        self.assertEqual(result[1, 7].tolist(), [11, 11, 0])
        self.assertEqual(result[1, 3].tolist(), [11] * 3)
        data[-1] = torch.nan
        self.assertTrue(torch.isnan(direct._pose_summary(axes, data)).all())

    def test_observed_summary_matches_simcc_before_any_host_restoration(self):
        from simcc import compact
        rng = torch.Generator().manual_seed(541)
        axes = [torch.rand((2, *shape), generator=rng) for shape in direct.SHAPES["pose"]]
        axes[0][0, 0].fill_(-.2)
        axes[1][0, 1].zero_()
        axes[2][1, 2].zero_()
        axes[0][1, 3, 10:12] = 1.5
        raw = torch.cat([v.flatten() for v in axes])
        packed = direct._pose_summary(axes, raw, confidence=True)
        self.assertTrue(torch.equal(packed, compact(axes)))
        self.assertTrue(torch.equal(packed[..., :3], direct._pose_summary(axes, raw)))
        raw[-1] = torch.inf
        self.assertTrue(torch.isnan(direct._pose_summary(axes, raw, confidence=True)).all())

    def test_optional_confidence_and_precision_are_separate_from_the_engine_cache(self):
        for invalid in (dict(det_precision="half"), dict(pose_precision="int8"), dict(confidence=1)):
            with self.assertRaises(ValueError):
                direct.prepare(self.sample, (1, 2), **invalid)
        with paired() as (folder, build):
            def prepare(**options):
                return direct.prepare(self.sample, (1, 2), cache_dir=folder, **options)

            plain, old = prepare()
            self.assertNotIn("confidence", old["pose"])
            self.assertEqual(old["pose"]["summary_bytes"], 1596)
            with self.assertRaisesRegex(RuntimeError, "confidence"):
                with plain.collect_scores():
                    pass
            scored, info = prepare(confidence=True)
            self.assertEqual(build.call_count, 2)
            self.assertEqual(scored(self.sample), plain(self.sample))
            for name, size in (("det", 36), ("pose", 2128)):
                self.assertTrue(info[name]["cache_hit"])
                self.assertTrue(info[name]["confidence"])
                self.assertEqual(info[name]["summary_bytes"], size)
                self.assertEqual(info[name]["cache_key"], old[name]["cache_key"])
            for precise, other in (("det", "pose"), ("pose", "det")):
                _, mixed = prepare(**{precise + "_precision": "fp32"})
                self.assertFalse(mixed[precise]["cache_hit"])
                self.assertTrue(mixed[other]["cache_hit"])
                self.assertEqual(mixed[precise]["options"]["precision"], "fp32")
                self.assertEqual(mixed[other]["options"]["precision"], "fp16")
                self.assertEqual(mixed[precise]["formats"]["fp32_conv_io"], 1)
            _, full = prepare(precision="fp32")
            self.assertTrue(all(v["cache_hit"] for v in full.values()))
            self.assertEqual(build.call_count, 4)

    def test_scores_are_scoped_before_replay_and_not_kept_after_exceptions(self):
        from person import candidate_tensor
        from simcc import compact
        with paired(), mock_graphs():
            model, _ = direct.prepare(self.sample, (1, 2), confidence=True, capture_batches=(2,))
            weak = np.full_like(self.sample[0], 5)
            with model.collect_scores() as values:
                copied = copy_context()
                model([weak, self.sample[1]])
                scores, top = values["pose"], values["det"]
                fields = model.stages["det"].fields
                expected = candidate_tensor((fields[:3], fields[3:]), ranked=True)
                np.testing.assert_array_equal(top, expected[:, :2].numpy())
                axes = model.stages["pose"].fields
                np.testing.assert_array_equal(scores, compact(axes)[:, :, 3].numpy())
                with model.collect_scores() as nested:
                    model(self.sample)
                    self.assertTrue((nested["pose"] == 1).all())
                self.assertFalse(nested)
                self.assertTrue((scores[0] == np.float32(.4)).all())
                self.assertEqual(top[1, 0], top[1, 1])
                with self.assertRaisesRegex(RuntimeError, "두 번"):
                    model(self.sample)
            self.assertFalse(values)
            copied.run(model, self.sample[:1])
            self.assertFalse(values)
            self.assertFalse(copied.get(direct._SCORES))
            with self.assertRaisesRegex(RuntimeError, "호출 중단"):
                with model.collect_scores() as dropped:
                    model.detect_people(self.sample[:1])
                    raise RuntimeError("호출 중단")
            self.assertFalse(dropped)
            with model.collect_scores() as fresh:
                self.assertFalse(fresh)
                model(self.sample[:1])
                self.assertEqual(fresh["det"].shape, (1, 2))
                self.assertEqual(fresh["pose"].shape, (1, 133))
            self.assertIsNone(direct._SCORES.get())

    def test_two_contexts_reuse_addresses_and_only_read_ambiguous_images(self):
        with paired() as (cache, build):
            model, report = direct.prepare(self.sample, batches=(1, 2))
            self.assertFalse(cache.exists())
            self.assertEqual(build.call_count, 2)
            self.assertEqual(report["det"]["warmup"]["read_bytes"], 36 * 3 + 2822400)
            self.assertEqual(report["pose"]["warmup"]["read_bytes"], 1596 * 3)
            self.assertEqual(report["det"]["warmup"]["dense_images"], 1)
            self.assertEqual(model.execution()["pose"]["images"], 0)
            slots = {k: (v.input.data_ptr(), v.storage.data_ptr()) for k, v in model.stages.items()}
            first = model(self.sample)
            self.assertEqual((len(first), len(first[0][0]), len(first[0][1])), (2, 133, 133))
            self.assertNotEqual(first[0], first[1])
            self.assertEqual(model(self.sample[:1]), first[:1])
            self.assertEqual(model(self.sample[::-1]), first[::-1])
            detected = model.detect_people(self.sample)
            np.testing.assert_array_equal(detected[0][1], [38.5, 22.5, 41.5, 25.5])
            self.assertEqual(model.estimate_poses(detected), first)
            total = model.execution([2, 1, 2, 2])
            self.assertEqual(total["det"]["read_bytes"], 7 * 36 + 3 * 2822400)
            self.assertEqual(total["pose"]["read_bytes"], 7 * 1596)
            for key, stage in model.stages.items():
                self.assertEqual(slots[key], (stage.input.data_ptr(), stage.storage.data_ptr()))
                self.assertEqual(total[key]["input_bytes"], 7 * prod(direct.MODELS[key][0]))
                self.assertEqual(stage.context.execute_async_v3.call_count, 6)
            with self.assertRaises(RuntimeError):
                model.execution([1, 2])

    def test_cache_contains_only_engine_and_checks_integrity(self):
        with paired() as (folder, build):
            _, first = direct.prepare(self.sample, (1, 2), cache_dir=folder)
            _, second = direct.prepare(self.sample, (1, 2), cache_dir=folder)
            self.assertEqual(build.call_count, 2)
            self.assertEqual({p.read_bytes() for p in folder.iterdir()}, {b"det", b"pose"})
            for name in direct.MODELS:
                self.assertFalse(first[name]["cache_hit"])
                self.assertTrue(second[name]["cache_hit"])
                self.assertEqual(first[name]["engine_sha256"], second[name]["engine_sha256"])
            next(folder.iterdir()).write_bytes(b"corrupt")
            with self.assertRaisesRegex(RuntimeError, "해시"):
                direct.prepare(self.sample, (1, 2), cache_dir=folder)
            self.assertEqual(build.call_count, 2)
        key = direct._key("det", "a", direct.Options(), {"gpu": "A"})
        for model, graph, opts, gpu in (("pose", "a", {}, "A"), ("det", "b", {}, "A"),
                                        ("det", "a", {"precision": "fp32"}, "A"),
                                        ("det", "a", {"optimum": 2}, "A"), ("det", "a", {}, "B")):
            self.assertNotEqual(key, direct._key(model, graph, direct.Options(**opts), {"gpu": gpu}))

    def test_empty_scope_has_no_new_dependency_or_report_fields(self):
        with paired() as (folder, build), patch.object(direct, "_selective", side_effect=AssertionError):
            for scope in (None, ""):
                _, report = direct.prepare(self.sample, (1, 2), cache_dir=folder, det_scope=scope, pose_scope=scope)
                for record in report.values():
                    self.assertNotIn("selective", record)
                    self.assertNotIn("engine_reused", record)
            self.assertEqual(build.call_count, 2)
        for args in (dict(det_scope="bins"), dict(pose_scope="logits"), dict(selective_strict=1),
                     dict(pose_scope="dense", pose_precision="fp32"), dict(det_scope="head", precision="fp32"),
                     dict(engine_pool=True)):
            with self.assertRaises(ValueError):
                direct.prepare(self.sample, (1, 2), **args)

    def test_selective_evidence_and_disk_readback_reparse_without_rebuilding(self):
        with selective_pair() as fixture:
            args = dict(det_scope="logits", pose_scope="dense", cache_dir=fixture.cache, selective_strict=True)
            model, first = direct.prepare(self.sample, (1, 2), **args)
            cached, second = direct.prepare(self.sample, (1, 2), **args)
            self.assertEqual(fixture.built, ["det", "pose"])
            self.assertEqual((fixture.configure.call_count, fixture.inspect.call_count), (4, 4))
            self.assertEqual([p.suffix for p in fixture.cache.iterdir()], [".plan"] * 2)
            self.assertEqual(model(self.sample), cached(self.sample))
            for name, mac in (("det", 6), ("pose", 9)):
                self.assertFalse(first[name]["cache_hit"])
                self.assertTrue(second[name]["cache_hit"])
                self.assertEqual(first[name]["selective"], second[name]["selective"])
                record = first[name]["selective"]
                self.assertTrue(record["strict"])
                receipt = record["receipt"]
                self.assertEqual(receipt["scope"], args[name + "_scope"])
                self.assertEqual(receipt["source_sha256"], first[name]["graph_sha256"])
                self.assertEqual(receipt["precision_constraints"], "obey")
                self.assertEqual(receipt["fp32_targets"], len(receipt["targets"]))
                check = record["inspection"]
                self.assertEqual(check["confirmed_mac_fp32_io"], mac)
                self.assertTrue(check["complete_io_evidence"])
                self.assertFalse(check["accumulation_verified"])
                self.assertEqual(check["batch"], 2)
            json.dumps(first, allow_nan=False)
            _, heads = direct.prepare(self.sample, (1, 2), cache_dir=fixture.cache, det_scope="head", pose_scope="head")
            _, plain = direct.prepare(self.sample, (1, 2), cache_dir=fixture.cache)
            for name in direct.MODELS:
                self.assertEqual(len({p[name]["cache_key"] for p in (first, heads, plain)}), 3)
            self.assertEqual((fixture.build.call_count, len(fixture.built)), (2, 4))
        base = ("det", "graph", direct.Options(), {"gpu": "L4"})
        self.assertNotEqual(direct._key(*base, scope="logits", policy_sha256="a"),
                            direct._key(*base, scope="logits", policy_sha256="b"))

    def test_conflicting_unknown_and_wrong_source_are_distinct(self):
        with selective_pair(issue="missing"):
            pool = direct.EnginePool()
            args = dict(engine_pool=pool, pose_scope="bins")
            _, report = direct.prepare(self.sample, (1, 2), **args)
            check = report["pose"]["selective"]["inspection"]
            self.assertFalse(check["complete_io_evidence"])
            self.assertEqual(check["inconclusive"], {"z": "missing"})
            self.assertFalse(check["conflicting_io"])
            with self.assertRaisesRegex(RuntimeError, "전체 FP32"):
                direct.prepare(self.sample, (1, 2), selective_strict=True, **args)
        with selective_pair(issue="conflict") as fixture:
            pool = direct.EnginePool()
            with self.assertRaisesRegex(RuntimeError, "충돌"):
                direct.prepare(self.sample, (1, 2), engine_pool=pool, det_scope="head", cache_dir=fixture.cache)
            self.assertFalse(pool._engines)
            self.assertFalse(fixture.cache.exists())
        with selective_pair() as fixture, patch.dict(direct._selective().SOURCE, det="bad"):
            with self.assertRaises(ValueError):
                direct.prepare(self.sample, (1, 2), det_scope="logits")
            self.assertFalse(fixture.built)

    def test_pool_reuses_verified_engines_but_never_contexts_inputs_or_results(self):
        with selective_pair() as fixture, mock_graphs():
            pool = direct.EnginePool()
            args = dict(engine_pool=pool, det_scope="logits", pose_scope="dense")
            first, info = direct.prepare(self.sample, (1, 2), **args)
            second, shared = direct.prepare(self.sample, (1, 2), capture_batches=(2,), confidence=True, **args)
            self.assertEqual((fixture.configure.call_count, fixture.inspect.call_count), (2, 4))
            self.assertEqual(fixture.deserialize.call_count, 2)
            for name, a in first.stages.items():
                b = second.stages[name]
                self.assertFalse(info[name]["engine_reused"])
                self.assertTrue(shared[name]["engine_reused"])
                self.assertIs(a.engine, b.engine)
                self.assertIsNot(a.context, b.context)
                self.assertIsNot(a.stream, b.stream)
                self.assertIsNot(a.lock, b.lock)
                self.assertNotEqual(a.input.data_ptr(), b.input.data_ptr())
                self.assertNotEqual(a.storage.data_ptr(), b.storage.data_ptr())
                self.assertNotIn("confidence", info[name])
                self.assertTrue(shared[name]["confidence"])
            original = first(self.sample)
            self.assertEqual(second(self.sample[::-1]), original[::-1])
            self.assertEqual(first(self.sample[:1]), original[:1])
            self.assertEqual(first.execution([2, 1])["pose"]["graph_replays"], {})
            self.assertEqual(second.execution([2])["pose"]["graph_replays"], {2: 1})
            _, alternate = direct.prepare(self.sample, (1, 2), **dict(args, pose_scope="gau"))
            self.assertTrue(alternate["det"]["engine_reused"])
            self.assertFalse(alternate["pose"]["engine_reused"])
            self.assertEqual(fixture.built, ["det", "pose", "pose"])
            pool.clear()
            self.assertFalse(pool._engines)
            self.assertEqual(second(self.sample), original)

    def test_pool_rejects_failed_or_unwarmed_engines_and_fork(self):
        for bad in (True, 1, -1):
            with self.assertRaises(ValueError):
                direct.EnginePool(bad)
        pool = direct.EnginePool(max_engines=2)
        with patch.object(pool, "_pid", -1), self.assertRaisesRegex(RuntimeError, "프로세스"):
            direct.prepare(self.sample, (1, 2), engine_pool=pool)
        with paired() as (_, build):
            def prepare(**kwargs):
                return direct.prepare(self.sample, (1, 2), engine_pool=pool, **kwargs)

            with patch.object(direct.DirectModel, "__call__", side_effect=RuntimeError("예열 중단")):
                with self.assertRaisesRegex(RuntimeError, "예열 중단"):
                    prepare()
            self.assertFalse(pool._engines)
            broken, _ = prepare()
            with patch.object(broken.stages["det"].context, "execute_async_v3", return_value=False):
                with self.assertRaises(RuntimeError):
                    broken(self.sample)
            model, report = prepare()
            self.assertFalse(report["det"]["engine_reused"])
            self.assertTrue(report["pose"]["engine_reused"])
            self.assertEqual(build.call_count, 5)
            self.assertEqual(len(model(self.sample)), 2)
            _, fp32 = prepare(precision="fp32")
            self.assertFalse(any(v["engine_reused"] for v in fp32.values()))
            self.assertEqual(len(pool._engines), 2)
            self.assertEqual(len(model(self.sample)), 2)

    def test_dynamic_profiles_and_graphs_at_four_eight_sixteen(self):
        for maximum in (4, 8, 16):
            for name in direct.MODELS:
                profile = direct.Options(maximum=maximum, optimum=maximum).profile(name)
                self.assertEqual(tuple(shape[0] for shape in profile), (1, maximum, maximum))
        with paired(maximum=16, optimum=8), mock_graphs():
            sample = [self.sample[0]] * 16
            sizes = (4, 8, 16)
            model, info = direct.prepare(sample, sizes, optimum=8, capture_batches=sizes)
            for n in sizes:
                self.assertEqual(len(model(sample[:n])), n)
            totals = model.execution(sizes)
            for name, report in info.items():
                self.assertEqual(report["captured_batches"], list(sizes))
                self.assertEqual(report["context_count"], 4)
                self.assertEqual(report["profile"][1][0], 8)
                self.assertEqual(totals[name]["graph_replays"], dict.fromkeys(sizes, 1))
                self.assertEqual(totals[name]["images"], 28)
                self.assertEqual(totals[name]["input_bytes"], 28 * prod(direct.MODELS[name][0]))

    def test_failed_execution_and_address_cannot_reuse_previous_result(self):
        for method, value in (("execute_async_v3", False), ("set_tensor_address", False),
                              ("get_tensor_address", 0), ("get_tensor_strides", (1,)),
                              ("infer_shapes", ["pixels"])):
            with self.subTest(method=method), paired():
                model, _ = direct.prepare(self.sample, (1, 2))
                stage = model.stages["det"]
                with patch.object(stage.context, method, return_value=value), self.assertRaises(RuntimeError):
                    model(self.sample[:1])
                stage.stream.synchronize.assert_called_once()
                self.assertTrue(model.broken())
                with self.assertRaisesRegex(RuntimeError, "재사용"):
                    model(self.sample)
                with self.assertRaises(RuntimeError):
                    model.execution()

    def test_nonfinite_output_rejects_only_that_batch(self):
        for name in direct.MODELS:
            with self.subTest(stage=name), paired(), mock_graphs():
                model, _ = direct.prepare(self.sample, (1, 2), capture_batches=(2,))
                stage = model.stages[name]
                # 일반 문맥(1장)과 그래프 재생 문맥(2장) 모두 같은 규칙을 따른다.
                for size, context in ((1, stage.context), (2, stage.captures[2].context)):
                    images = self.sample[:size]
                    expected = model(images)
                    model.reset_counters()
                    launch = context.execute_async_v3.side_effect

                    def poisoned(stream, launch=launch):
                        done = launch(stream)
                        stage.fields[0].view(-1)[0] = torch.nan
                        return done

                    context.execute_async_v3.side_effect = poisoned
                    with self.assertRaisesRegex(direct.OutputRejected, "비유한"):
                        model(images)
                    context.execute_async_v3.side_effect = launch
                    self.assertFalse(stage.failed or stage.resource.failed or model.broken())
                    self.assertEqual(stage.rejected, 1)
                    # 거부한 배치가 있으면 실행 기록 검증은 통과하지 않는다.
                    with self.assertRaises(RuntimeError):
                        model.execution()
                    model.reset_counters()
                    self.assertEqual(model(images), expected)
                    model.execution((size,))

    def test_service_chain_reports_broken_only_after_real_failure(self):
        """서비스와 같은 순서로 감싼 두 경로에서 값 거부와 실행 실패가 서버까지 다르게 전달되는지 본다."""
        import dual_engine
        import fast_jpeg
        import trt_precision
        with paired(), mock_graphs():
            def side():
                model, _ = direct.prepare(self.sample, (1, 2), capture_batches=(1, 2))
                pinned = fast_jpeg.PinnedInputs(model, 2, pin_memory=False)
                return trt_precision.PrecisionFallback(pinned, rule="off"), model

            (normal, raw), (busy, _) = side(), side()
            engine = dual_engine.Engine(normal, busy)
            images = self.sample[:1]
            expected = engine(images)
            for name in direct.MODELS:
                stage = raw.stages[name]
                context = stage.captures[1].context
                launch = context.execute_async_v3.side_effect

                def poisoned(stream, launch=launch, stage=stage):
                    done = launch(stream)
                    stage.fields[0].view(-1)[0] = torch.nan
                    return done

                context.execute_async_v3.side_effect = poisoned
                with self.assertRaises(direct.OutputRejected):
                    engine(images)
                context.execute_async_v3.side_effect = launch
                self.assertFalse(engine.broken())
                self.assertEqual(engine(images), expected)
            # 실행 실패는 문맥과 전송 버퍼를 잠근다. 서버가 보는 함수에도 그대로 드러나야 한다.
            with patch.object(context, "execute_async_v3", return_value=False), self.assertRaises(RuntimeError):
                engine(images)
            self.assertTrue(stage.failed and normal.fast._pose.failed)
            self.assertTrue(engine.broken())
            with self.assertRaisesRegex(RuntimeError, "재사용"):
                engine(images)

    def test_every_route_and_stage_failure_reaches_engine_broken(self):
        """부하가 몰릴 때 쓰는 혼잡 경로를 포함해 네 단계 어느 것이 잠겨도 서버가 보는 함수가 참이 되어야 한다."""
        import dual_engine
        import fast_jpeg
        import trt_precision
        for route in ("normal", "busy"):
            for name in direct.MODELS:
                with self.subTest(route=route, stage=name), paired(), mock_graphs():
                    def side():
                        model, _ = direct.prepare(self.sample, (1, 2), capture_batches=(1, 2))
                        pinned = fast_jpeg.PinnedInputs(model, 2, pin_memory=False)
                        return trt_precision.PrecisionFallback(pinned, rule="off"), model

                    paths = dict(normal=side(), busy=side())
                    engine = dual_engine.Engine(paths["normal"][0], paths["busy"][0])
                    path, raw = paths[route]
                    images = self.sample[:1]
                    path(images)
                    self.assertFalse(engine.broken())
                    context = raw.stages[name].captures[1].context
                    with patch.object(context, "execute_async_v3", return_value=False), \
                            self.assertRaises(RuntimeError):
                        path(images)
                    self.assertTrue(raw.stages[name].failed)
                    self.assertTrue(engine.broken())

    def test_input_and_runtime_reject_cpu_inference(self):
        with patch.dict(sys.modules, {"tensorrt": fake_trt()}), \
                patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                direct.prepare(self.sample, (1, 2))
        with paired():
            model, _ = direct.prepare(self.sample, (1, 2))
            inputs = torch.zeros((1, 640, 640, 3), dtype=torch.uint8)
            for bad in (inputs.float(), inputs[:, 1:], inputs.expand(3, -1, -1, -1), inputs[:0]):
                with self.assertRaises(ValueError):
                    model.det(bad)
            self.assertFalse(model.stages["det"].failed)

    def test_selected_graphs_use_fresh_data_across_dynamic_batches(self):
        with paired() as (folder, build), mock_graphs():
            eager, _ = direct.prepare(self.sample, (1, 2), cache_dir=folder)
            model, info = direct.prepare(self.sample, (1, 2), cache_dir=folder, capture_batches=(2,))
            self.assertEqual(build.call_count, 2)
            for key, report in info.items():
                self.assertTrue(report["cache_hit"])
                self.assertEqual(report["captured_batches"], [2])
                self.assertEqual(report["context_count"], 2)
                self.assertEqual(report["context_device_memory_bytes"], 1024)
                self.assertEqual(report["warmup"]["graph_replays"], {2: 1})
                self.assertEqual(model.execution()[key]["graph_replays"], {})
            groups = (self.sample[::-1], self.sample[:1], [self.sample[0]] * 2, self.sample[1:], self.sample)
            for images in groups:
                self.assertEqual(model(images), eager(images))
            totals = model.execution(map(len, groups))
            for name, stage in model.stages.items():
                entry = stage.captures[2]
                self.assertIsNot(entry.context, stage.context)
                self.assertEqual(entry.context.set_input_shape.call_count, 1)
                self.assertEqual(entry.context.set_tensor_address.call_count, 1 + len(direct.SHAPES[name]))
                self.assertEqual(entry.graph.replay.call_count, 4)
                self.assertEqual(totals[name]["graph_replays"], {2: 3})
                self.assertEqual(totals[name]["batches"], {1: 2, 2: 3})
            self.assertEqual(totals["det"]["dense_images"], 3)

    def test_immutable_context_for_each_capture_and_address_mismatch(self):
        with paired(), mock_graphs():
            model, _ = direct.prepare(self.sample, (2,), capture_batches=(1, 2))
            stage = model.stages["det"]
            self.assertIsNot(stage.captures[1].context, stage.captures[2].context)
            stage.source = stage.source.clone()
            with self.assertRaisesRegex(RuntimeError, "주소"):
                model(self.sample)
            self.assertTrue(stage.failed)
            self.assertEqual(stage.captures[2].graph.replay.call_count, 1)

    def test_bad_capture_or_replay_is_never_silently_replaced(self):
        for skipped in ("all", "summary"):
            with self.subTest(skipped=skipped), paired(), mock_graphs(skip=skipped):
                with self.assertRaisesRegex(RuntimeError, "det 배치 1의 CUDA 그래프"):
                    direct.prepare(self.sample, (1, 2), capture_batches=(1,))
        with paired(), mock_graphs():
            model, _ = direct.prepare(self.sample, (1, 2), capture_batches=(1,))
            stage = model.stages["pose"]
            stage.captures[1].graph.replay.side_effect = RuntimeError("재생 실패")
            with self.assertRaisesRegex(RuntimeError, "재생 실패"):
                model(self.sample[:1])
            with self.assertRaisesRegex(RuntimeError, "재사용"):
                model(self.sample)
        for group in ((True,), (0,), (1, 1), (3,)):
            with self.assertRaises(ValueError):
                direct.prepare(self.sample, (1, 2), capture_batches=group)


if __name__ == "__main__":
    unittest.main()
