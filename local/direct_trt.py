"""TensorRT 10.4 전용 두 엔진 실험. ORT 세션이나 CPU 추론으로 전환하지 않는다.

prepare(sample, batches=(1, 2, 3, 4))는 예열한 모델과 엔진별 실행 내역을 돌려준다.
capture_batches=(2, 4)를 추가하면 두 모델 모두 2·4장만 CUDA 그래프로 실행한다.
det_precision과 pose_precision으로 단계별 정밀도를 지정한다. confidence=True일 때만
with model.collect_scores() as values 안에서 현재 호출의 검출·관절 신뢰도를 읽을 수 있다.
det_scope="logits", pose_scope="dense"처럼 FP16 모델 일부만 FP32로 지정할 수 있다.
engine_pool=EnginePool()을 여러 준비 호출에 전달하면 같은 조건의 엔진만 공유한다.
cache_dir에는 직접 생성한 엔진만 있는 신뢰할 수 있는 로컬 폴더를 지정한다.
"""
import hashlib
import json
import os
import platform
import re
import tempfile
from collections import Counter, OrderedDict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from math import prod
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import onnx
import torch
from onnx import TensorProto, helper

if __package__:
    from . import onnx_cpu, ort_fastpath
    from .onnx_compact import compact_graph
    from .onnx_export import MODELS, OPSET, digest, cast_first as _cast_first
else:
    import onnx_cpu
    import ort_fastpath
    from onnx_compact import compact_graph
    from onnx_export import MODELS, OPSET, digest, cast_first as _cast_first


SHAPES = {"det": ort_fastpath.SHAPES, "pose": ((133, 576), (133, 768), (133, 576))}
SUMMARY_BYTES = {"det": ort_fastpath.SUMMARY_BYTES, "pose": 133 * 3 * 4}
_SCORES = ContextVar("direct_trt_scores", default=None)


class OutputRejected(ValueError):
    """실행과 호스트 복사는 끝났고 출력값만 쓸 수 없다. 문맥과 전송 버퍼는 다음 배치에 그대로 쓴다."""
    transfer_complete = True


@dataclass(frozen=True)
class Options:
    maximum: int = 4
    optimum: int = 3
    precision: str = "fp16"
    workspace_mib: int = 1024
    optimization_level: int = 3

    def __post_init__(self):
        if (any(type(v) is not int for v in (self.maximum, self.optimum, self.workspace_mib, self.optimization_level))
                or not 1 <= self.optimum <= self.maximum <= 32 or self.precision not in ("fp16", "fp32", "tf32")
                or not 1 <= self.workspace_mib <= 65536 or not 0 <= self.optimization_level <= 5):
            raise ValueError("배치·정밀도·작업 공간·최적화 수준을 확인하세요.")

    def profile(self, name):
        return tuple((n, *MODELS[name][0]) for n in (1, self.optimum, self.maximum))


def raw_graph(model, name):
    """동일한 축약 그래프에서 출력 요약만 분리한다. 모든 클래스와 세 축을 그대로 계산한다."""
    if name == "det":
        ort_fastpath.from_compact(model)
    elif name == "pose":
        graph = model.graph
        outputs = [helper.make_tensor_value_info(key, TensorProto.FLOAT, ["batch", *shape])
                   for key, shape in zip(MODELS[name][1], SHAPES[name], strict=True)]
        spec = helper.make_model(helper.make_graph([], name, [], outputs),
                                 opset_imports=[helper.make_opsetid("", OPSET)])
        tail = compact_graph(spec, name).graph
        if (not any(op.domain == "" and op.version == OPSET for op in model.opset_import)
                or list(graph.node[-len(tail.node):]) != list(tail.node)
                or list(graph.initializer[-len(tail.initializer):]) != list(tail.initializer)
                or list(graph.output) != list(tail.output)):
            raise ValueError("기준 관절 모델의 축약 연산과 다릅니다.")
        del graph.node[-len(tail.node):]
        del graph.initializer[-len(tail.initializer):]
        del graph.output[:]
        graph.output.extend(outputs)
    else:
        raise ValueError("알 수 없는 모델입니다.")
    _cast_first(model.graph, name)
    return model


def _builder_config(trt, builder, name, options):
    def verify(field, expected, actual):
        # 프로필 번호 0과 False를 서로 다른 값으로 취급한다.
        if actual != expected or (type(expected) in (int, bool) and type(actual) is not type(expected)):
            raise RuntimeError(f"{name} TensorRT 빌드 설정 불일치 {field} 기대값={expected!r} 실측값={actual!r}")

    config = builder.create_builder_config()
    if config is None:
        raise RuntimeError(f"{name} TensorRT create_builder_config 반환값=None")
    fp16 = options.precision == "fp16"
    allow_tf32 = options.precision == "tf32"
    if fp16:
        verify("platform_has_fast_fp16", True, builder.platform_has_fast_fp16)
    if allow_tf32 and os.environ.get("NVIDIA_TF32_OVERRIDE") is not None:
        raise RuntimeError("TensorRT TF32 허용 실험에는 외부 정밀도 강제가 없어야 합니다.")
    (config.set_flag if allow_tf32 else config.clear_flag)(trt.BuilderFlag.TF32)
    config.clear_flag(trt.BuilderFlag.INT8)
    (config.set_flag if fp16 else config.clear_flag)(trt.BuilderFlag.FP16)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.builder_optimization_level = options.optimization_level
    limit = options.workspace_mib << 20
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, limit)
    profile = builder.create_optimization_profile()
    if profile is None:
        raise RuntimeError(f"{name} TensorRT create_optimization_profile 반환값=None")
    shapes = options.profile(name)
    # 10.4 Python 바인딩의 성공 반환값은 None이다. 실제 등록된 최소·최적·최대 크기를 읽는다.
    # https://github.com/NVIDIA/TensorRT/blob/release/10.4/python/src/infer/pyCore.cpp#L31-L52
    try:
        result = profile.set_shape("pixels", *shapes)
    except Exception as exc:
        raise RuntimeError(f"{name} TensorRT set_shape(pixels) 입력값={shapes!r} 오류={exc}") from exc
    if result is False:
        raise RuntimeError(f"{name} TensorRT set_shape(pixels) 입력값={shapes!r} 반환값=False")
    try:
        stored = profile.get_shape("pixels")
    except Exception as exc:
        raise RuntimeError(f"{name} TensorRT get_shape(pixels) 기대값={shapes!r} 오류={exc}") from exc
    try:
        actual = tuple(map(tuple, stored))
    except TypeError as exc:
        raise RuntimeError(f"{name} TensorRT get_shape(pixels) 기대값={shapes!r} 실측값={stored!r}") from exc
    verify("get_shape(pixels)", shapes, actual)
    verify("add_optimization_profile", 0, config.add_optimization_profile(profile))
    verify("FP16", fp16, config.get_flag(trt.BuilderFlag.FP16))
    verify("TF32", allow_tf32, config.get_flag(trt.BuilderFlag.TF32))
    verify("INT8", False, config.get_flag(trt.BuilderFlag.INT8))
    verify("WORKSPACE(bytes)", limit, config.get_memory_pool_limit(trt.MemoryPoolType.WORKSPACE))
    verify("profiling_verbosity", trt.ProfilingVerbosity.DETAILED, config.profiling_verbosity)
    verify("builder_optimization_level", options.optimization_level, config.builder_optimization_level)
    return config


@contextmanager
def _network(trt, logger, name, source, options):
    # 직렬화가 끝날 때까지 파서와 임시 그래프의 수명을 유지한다.
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"{name}.onnx"
        onnx.save(raw_graph(onnx.load(source), name), path)
        onnx.checker.check_model(str(path))
        if not parser.parse_from_file(str(path)):
            detail = [str(parser.get_error(i))[:500] for i in range(min(3, parser.num_errors))]
            raise RuntimeError(f"{name} ONNX 파싱 실패 {detail}")
        yield builder, network, _builder_config(trt, builder, name, options)


def _serialize(name, builder, network, config):
    plan = builder.build_serialized_network(network, config)
    serialized = bytes(plan) if plan is not None else b""
    if not serialized:
        raise RuntimeError(f"{name} TensorRT 엔진을 빌드하지 못했습니다.")
    return serialized


def _build(trt, logger, name, source, options):
    with _network(trt, logger, name, source, options) as parsed:
        return _serialize(name, *parsed)


def _selective(scope=None):
    # 기존 측정 패키지는 선택 모듈 없이도 실행할 수 있어야 한다.
    if scope in ("reghead", "clshead"):
        if __package__:
            from . import trt_branches
        else:
            import trt_branches
        return trt_branches
    if isinstance(scope, str) and scope.startswith(("norm", "stem")):
        if __package__:
            from . import trt_accuracy
        else:
            import trt_accuracy
        return trt_accuracy
    if __package__:
        from . import trt_selective
    else:
        import trt_selective
    return trt_selective


def _selective_plan(trt, logger, name, source, options, scope, graph_hash, plan):
    # 디스크에는 엔진만 둔다. 캐시 적중 시에도 동일한 원본을 파싱해 검사 대상 목록을 재구성한다.
    with _network(trt, logger, name, source, options) as (builder, network, config):
        receipt = _selective(scope).configure(trt, network, config, name, scope, source_sha256=graph_hash)
        if plan is None:
            plan = _serialize(name, builder, network, config)
        return plan, receipt


def _engine_contract(trt, engine, name, options):
    shape, keys = MODELS[name]
    expected = {"pixels": shape, **dict(zip(keys, SHAPES[name], strict=True))}
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    if (len(names) != len(expected) or set(names) != set(expected) or engine.num_optimization_profiles != 1
            or engine.profiling_verbosity != trt.ProfilingVerbosity.DETAILED
            or tuple(map(tuple, engine.get_tensor_profile_shape("pixels", 0))) != options.profile(name)):
        raise RuntimeError(f"{name} 입출력 이름·배치 프로필 또는 검사 설정이 다릅니다.")
    for key, tail in expected.items():
        source = key == "pixels"
        if (engine.get_tensor_mode(key) != (trt.TensorIOMode.INPUT if source else trt.TensorIOMode.OUTPUT)
                or engine.get_tensor_dtype(key) != (trt.uint8 if source else trt.float32)
                or engine.get_tensor_location(key) != trt.TensorLocation.DEVICE
                or engine.get_tensor_format(key) != trt.TensorFormat.LINEAR
                or tuple(engine.get_tensor_shape(key)) != (-1, *tail)):
            raise RuntimeError(f"{name} 엔진 입출력 계약 위반 {key}")


def _layer_formats(trt, engine, context, precision):
    """빌드 플래그와 실제 계층 입출력 형식을 구분한다. 내부 누산 정밀도는 추정하지 않는다."""
    inspector = engine.create_engine_inspector()
    inspector.execution_context = context
    info = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
    layers = info.get("Layers", []) if isinstance(info, dict) else info
    counts = Counter()
    for layer in layers:
        if not isinstance(layer, dict) or "convolution" not in str(layer.get("LayerType", "")).lower():
            continue
        counts["convolutions"] += 1
        for fmt, pattern in (("fp16", r"\b(?:FP16|FLOAT16|HALF)\b"), ("fp32", r"\b(?:FP32|FLOAT32|FLOAT)\b")):
            if all(any(re.search(pattern, str(t.get("Format/Datatype", "")), re.I) for t in layer.get(side, []))
                   for side in ("Inputs", "Outputs")):
                counts[fmt] += 1
    if not counts[precision] or (precision == "fp32" and counts["fp16"]):
        raise RuntimeError(f"엔진에서 {precision} 합성곱의 입출력 형식을 확인하지 못했습니다.")
    return dict(layers=len(layers), convolutions=counts["convolutions"],
                fp16_conv_io=counts["fp16"], fp32_conv_io=counts["fp32"])


def _key(name, source_sha256, options, environment, *, scope=None, policy_sha256=None):
    identity = dict(schema=1, name=name, graph=source_sha256, options=asdict(options), runtime=environment)
    if scope is not None:
        identity["selective"] = dict(scope=scope, policy_sha256=policy_sha256)
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _read_plan(folder, key):
    if folder is None:
        return None
    matches = list(folder.glob(f"{key}.*.plan"))
    if not matches:
        return None
    if len(matches) != 1 or matches[0].is_symlink() or not matches[0].is_file():
        raise RuntimeError("캐시 엔진을 하나로 식별할 수 없습니다.")
    plan = matches[0].read_bytes()
    if not plan or matches[0].name != f"{key}.{hashlib.sha256(plan).hexdigest()}.plan":
        raise RuntimeError("캐시 엔진 내용과 해시가 다릅니다.")
    return plan


def _save_plan(folder, key, plan):
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = folder / f"{key}.{hashlib.sha256(plan).hexdigest()}.plan"
    # 읽는 쪽에는 온전한 엔진만 보인다. 사진·특징·판정 결과는 저장하지 않는다.
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        staging = Path(temp) / "engine.plan"
        staging.write_bytes(plan)
        os.replace(staging, target)


@dataclass(eq=False)
class _Engine:
    # 실행 문맥·스트림·활성값·카운터는 이 객체의 소유가 아니다.
    engine: object
    runtime: object
    logger: object
    receipt: object
    sha256: str
    size: int
    failed: bool = False


class EnginePool:
    """같은 프로세스의 CUDA 0에서 예열을 마친 엔진을 보관한다. 모델당 두 개씩 사용한다."""

    def __init__(self, max_engines=4):
        if type(max_engines) is not int or max_engines < 2:
            raise ValueError("엔진 공유 한도는 2 이상이어야 합니다.")
        self._pid = os.getpid()
        self._lock = Lock()
        self._maximum = max_engines
        self._engines = OrderedDict()
        self._logger = None

    def _guard(self):
        if os.getpid() != self._pid:
            raise RuntimeError("프로세스를 복제한 뒤에는 새 엔진 풀을 만드세요.")
        return self._lock

    def _get(self, key):
        item = self._engines.get(key)
        if item is not None and item.failed:
            self._engines.pop(key)
            return None
        return item

    def _publish(self, stages):
        for stage in stages.values():
            key = stage.report["cache_key"]
            self._engines[key] = stage.resource
            self._engines.move_to_end(key)
        while len(self._engines) > self._maximum:
            self._engines.popitem(last=False)

    def clear(self):
        """풀의 참조만 해제한다. 사용 중인 모델의 문맥·엔진·런타임은 유지한다."""
        with self._guard():
            self._engines.clear()


def _pose_summary(fields, storage, *, confidence=False, peak_features=False):
    # 각 축 첫 최댓값의 인덱스를 사용한다. 유효성은 기존 축약 그래프와 같이 x·y 두 축만 본다.
    peaks = [axis.max(dim=2) for axis in fields]
    indices = torch.stack([p.indices for p in peaks], dim=2).float()
    valid = (peaks[0].values > 0) & (peaks[1].values > 0)
    low, high = torch.aminmax(storage)
    finite = (low > -torch.inf) & (high < torch.inf)
    result = torch.where(valid[..., None], indices, -1.)
    if confidence:
        # simcc.compact와 동일하다. z축 최고점은 신뢰도에 영향을 주지 않는다.
        vx, vy = peaks[0].values, peaks[1].values
        scores = torch.where(vx > vy, vy, vx)
        result = torch.cat((result, scores[..., None]), dim=-1)
    if peak_features:
        if not confidence:
            raise ValueError("후보 이동량에는 관절별 신뢰도가 필요합니다.")
        if __package__:
            from .peak_graph import signals
        else:
            from peak_graph import signals
        # x, y축은 사진의 종횡비를 동일하게 맞춘 뒤 각각 576, 768칸을 쓴다.
        # 그래프는 이동 칸 수만 집계한다. 호출자가 해당 배치의 실제 검출 크기로 환산한다.
        unit = torch.ones((len(result), 3), device=result.device, dtype=torch.float32)
        bins = signals(fields, unit)
        result = torch.cat((result.flatten(1), bins), dim=1)
    return torch.where(finite, result, torch.nan)


@dataclass(frozen=True)
class _Capture:
    context: object
    graph: object
    packed: torch.Tensor
    addresses: tuple


class _Stage:
    """모델마다 전용 스트림과 동적 실행 문맥을 두고 캡처 크기마다 문맥을 추가한다."""
    def __init__(self, trt, logger, name, options, environment, cache, capture_batches=(), *, confidence=False,
                 scope=None, selective_strict=False, engine_pool=None, peak_features=False):
        self.name, self.options = name, options
        self.confidence = confidence
        self.peak_features = name == "pose" and peak_features
        self.summary_bytes = SUMMARY_BYTES[name] + (133 * 4 if confidence and name == "pose" else 0)
        if self.peak_features:
            self.summary_bytes += 6 * 4
        self.lock, self.failed, self.rejected = Lock(), False, 0
        self.capture_batches = frozenset()
        self.captures, self.ready = {}, False
        self.bound_size = None
        self.reset_counters()
        source = onnx_cpu.COMPACT / f"{name}.onnx"
        graph_hash = digest(source)
        policy_hash = None
        if scope is not None:
            policy = _selective(scope)
            policy_hash = (policy.policy_sha256(scope) if hasattr(policy, "policy_sha256")
                           else digest(Path(policy.__file__)))
        cache_key = _key(name, graph_hash, options, environment, scope=scope, policy_sha256=policy_hash)
        resource = engine_pool._get(cache_key) if engine_pool is not None else None
        reused, hit = resource is not None, False
        if not reused:
            plan = _read_plan(cache, cache_key)
            hit = plan is not None
            receipt = None
            if scope is not None:
                plan, receipt = _selective_plan(trt, logger, name, source, options, scope, graph_hash, plan)
            elif not hit:
                plan = _build(trt, logger, name, source, options)
            runtime = trt.Runtime(logger)
            engine = runtime.deserialize_cuda_engine(plan)
            if engine is None:
                raise RuntimeError(f"{name} TensorRT 엔진을 불러오지 못했습니다.")
            resource = _Engine(engine, runtime, logger, receipt, hashlib.sha256(plan).hexdigest(), len(plan))
        self.resource = resource
        self.engine, self.runtime, self.logger = resource.engine, resource.runtime, resource.logger
        _engine_contract(trt, self.engine, name, options)
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(f"{name} TensorRT 실행 문맥을 만들지 못했습니다.")
        self.stream = torch.cuda.Stream(device=0)
        if not self.stream.cuda_stream:
            raise RuntimeError("전용 CUDA 스트림이 필요합니다.")
        self.lengths = [prod(shape) for shape in SHAPES[name]]
        self._allocate()
        self._bind(options.optimum)
        allow_tf32 = options.precision == "tf32"
        # 실제 선택된 전술이 TF32를 쓰는지는 빌더 플래그만으로 알 수 없다.
        formats = _layer_formats(trt, self.engine, self.context, "fp32" if allow_tf32 else options.precision)
        self.capture_batches = frozenset(capture_batches)
        self.report = dict(runtime=environment, options=asdict(options), tf32=allow_tf32, int8=False, input_dtype="uint8",
                           output_dtype="float32", output_names=list(MODELS[name][1]),
                           profile=options.profile(name), dedicated_stream=True, formats=formats,
                           inspected_batch=options.optimum, device="cuda:0",
                           graph_sha256=graph_hash, engine_sha256=resource.sha256,
                           engine_bytes=resource.size, cache_key=cache_key, cache_hit=hit,
                           raw_bytes_per_image=sum(self.lengths) * 4, summary_bytes=self.summary_bytes)
        if confidence:
            self.report.update(confidence=True, confidence_values=2 if name == "det" else 133)
        if self.peak_features:
            self.report["peak_bins"] = 6
        if engine_pool is not None:
            self.report["engine_reused"] = reused
        if scope is not None:
            receipt = resource.receipt
            if (receipt.name != name or receipt.scope != scope or receipt.source_sha256 != graph_hash
                    or receipt.optimization_level != options.optimization_level):
                raise RuntimeError(f"{name}의 FP32 설정 기록이 요청한 빌드 조건과 다릅니다.")
            # 엔진을 공유해도 실행 문맥은 새로 만든다. 현재 문맥의 실제 형식을 다시 검사한다.
            check = _selective(scope).inspect(trt, self.engine, self.context, receipt, strict=selective_strict)
            if check["conflicting_io"]:
                raise RuntimeError(f"{name}의 FP32 지정과 실제 입출력 형식이 충돌합니다. {check['conflicting_io']}")
            self.report["selective"] = dict(receipt=dict(**receipt.summary(), targets=receipt.targets),
                                             inspection=check, strict=selective_strict, policy_sha256=policy_hash)
        if cache is not None and not reused and not hit:
            _save_plan(cache, cache_key, plan)

    def _allocate(self):
        with torch.cuda.stream(self.stream):
            self.input = torch.empty((self.options.maximum, *MODELS[self.name][0]), device="cuda:0", dtype=torch.uint8)
            self.storage = torch.empty(self.options.maximum * sum(self.lengths), device="cuda:0", dtype=torch.float32)
        if (self.input.data_ptr() % 256 or self.storage.data_ptr() % 256
                or any(n * self.storage.element_size() % 256 for n in self.lengths)):
            raise RuntimeError("엔진 텐서 주소가 256바이트 경계에 맞지 않습니다.")

    def _bind(self, size):
        if self.bound_size == size:
            return
        # 직전 호출의 호스트 복사가 끝난 상태에서 같은 저장 공간의 해석과 주소만 바꾼다.
        self.source = self.input[:size]
        self.active = self.storage[:size * sum(self.lengths)]
        parts = self.active.split([size * n for n in self.lengths])
        self.fields = tuple(part.view(size, *shape) for part, shape in zip(parts, SHAPES[self.name], strict=True))
        if size not in self.capture_batches:
            self._register(self.context)
        self.bound_size = size

    def _register(self, context):
        if not context.set_input_shape("pixels", tuple(self.source.shape)) or context.infer_shapes():
            raise RuntimeError(f"{self.name}의 요청 배치에서 크기를 확정하지 못했습니다.")
        tensors = {"pixels": self.source, **dict(zip(MODELS[self.name][1], self.fields, strict=True))}
        for key, tensor in tensors.items():
            pointer = tensor.data_ptr()
            if (tuple(context.get_tensor_shape(key)) != tuple(tensor.shape)
                    or tuple(context.get_tensor_strides(key)) != tuple(tensor.stride())
                    or not context.set_tensor_address(key, pointer)
                    or context.get_tensor_address(key) != pointer):
                raise RuntimeError(f"{self.name}의 {key} 버퍼 형식 또는 주소 등록이 잘못됐습니다.")

    def _forward(self, context):
        if not context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError(f"{self.name} TensorRT 실행에 실패했습니다.")
        if self.name == "det":
            return ort_fastpath.summary(self.fields, self.active)
        return _pose_summary(self.fields, self.active, confidence=self.confidence, peak_features=self.peak_features)

    def _addresses(self):
        return tuple(x.data_ptr() for x in (self.source, *self.fields))

    def _capture(self, size):
        # NVIDIA 권장 순서대로 새 문맥에서 크기와 주소를 한 번 정하고 지연된 갱신을 먼저 끝낸다.
        # 다른 배치를 실행할 때도 이 문맥의 크기나 메모리 주소는 다시 설정하지 않는다.
        try:
            context = self.engine.create_execution_context()
            if context is None or context is self.context or any(context is c.context for c in self.captures.values()):
                raise RuntimeError("크기별 전용 실행 문맥이 필요합니다.")
            self._register(context)
            expected = self._forward(context)
            raw = self.active.clone()
            self.stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream):
                packed = self._forward(context)
            # 이전 출력이 남아도 대조를 통과하지 않도록 예열 검사 때만 두 출력을 비운다.
            self.active.fill_(torch.nan)
            packed.fill_(torch.nan)
            graph.replay()
            if not torch.equal(self.active, raw) or not torch.equal(packed, expected):
                raise RuntimeError("일반 실행과 그래프 재실행의 원시 출력 또는 요약이 다릅니다.")
            self.captures[size] = _Capture(context, graph, packed, self._addresses())
            return packed
        except Exception as exc:
            raise RuntimeError(f"{self.name} 배치 {size}의 CUDA 그래프 캡처 또는 검증 실패") from exc

    def _infer(self, size):
        if size not in self.capture_batches:
            return self._forward(self.context)
        captured = self.captures.get(size)
        if captured is None:
            if self.ready:
                raise RuntimeError("예열한 CUDA 그래프가 사라졌습니다.")
            return self._capture(size)
        if captured.addresses != self._addresses():
            raise RuntimeError("캡처한 CUDA 그래프의 버퍼 주소가 바뀌었습니다.")
        captured.graph.replay()
        return captured.packed

    def reset_counters(self):
        with self.lock:
            self.calls, self.replays = Counter(), Counter()
            self.in_bytes = self.read_bytes = self.dense_reads = self.rejected = 0

    def execution(self, batches=None):
        with self.lock:
            count = sum(n * calls for n, calls in self.calls.items())
            expected = count * self.summary_bytes + self.dense_reads * ort_fastpath.RAW_BYTES
            if (self.failed or self.resource.failed or self.rejected
                    or batches is not None and self.calls != Counter(batches)
                    or self.captures.keys() != self.capture_batches
                    or self.replays != Counter({n: self.calls[n] for n in self.capture_batches})
                    or self.in_bytes != count * prod(MODELS[self.name][0]) or self.read_bytes != expected
                    or not 0 <= self.dense_reads <= (count if self.name == "det" else 0)):
                raise RuntimeError(f"{self.name} 호출과 입출력량을 검증할 수 없습니다.")
            return dict(batches=dict(self.calls), graph_replays=dict(self.replays),
                        images=count, input_bytes=self.in_bytes,
                        read_bytes=self.read_bytes, dense_images=self.dense_reads)

    def _result(self, packed, on_dense):
        data = packed.cpu().numpy()
        shape = (len(self.source), 9) if self.name == "det" else (len(self.source), 133, 4 if self.confidence else 3)
        if getattr(self, "peak_features", False):
            shape = (len(self.source), 133 * 4 + 6)
        if data.shape != shape or data.dtype != np.float32:
            raise ValueError(f"{self.name} 장치 요약의 형식이 다릅니다.")
        self.read_bytes += data.nbytes
        if self.name == "pose":
            if not np.isfinite(data).all():
                raise OutputRejected("관절 출력에 비유한 값이 있습니다.")
            if getattr(self, "peak_features", False):
                joints = data[:, :133 * 4].reshape(-1, 133, 4)
                scores = np.concatenate((joints[:, :, 3], data[:, 133 * 4:]), axis=1)
                return np.ascontiguousarray(joints[:, :, :3]), scores
            if self.confidence:
                # 그래프 재생 버퍼와 분리해 다음 호출이 신뢰도를 덮어쓰지 못하게 한다.
                return np.ascontiguousarray(data[:, :, :3]), data[:, :, 3].copy()
            return data
        if (data[:, 2] < 0).any() or not np.isfinite(data).all():
            raise OutputRejected("검출 출력에 비유한 값이 있습니다.")

        def read(index):
            raw = ort_fastpath._one_image(self.fields, index)
            self.read_bytes += raw.nbytes
            self.dense_reads += 1
            on_dense(index, raw)
            return raw[None]

        rows = ort_fastpath.restore_images(data[:, :3].astype(np.int32), data[:, 3:], read)
        if self.confidence:
            # 원래 36바이트 요약에 두 로짓이 들어 있다. 동점 복구 뒤에도 같은 두 후보를 쓴다.
            return rows, torch.from_numpy(data[:, 3:5]).sigmoid().numpy()
        return rows

    @torch.inference_mode()
    def run(self, pixels, on_dense=None):
        if (not isinstance(pixels, torch.Tensor) or pixels.device.type != "cpu" or pixels.dtype != torch.uint8
                or pixels.ndim != 4 or tuple(pixels.shape[1:]) != MODELS[self.name][0]
                or not 1 <= len(pixels) <= self.options.maximum or self.name == "det" and not callable(on_dense)):
            raise ValueError(f"{self.name} 입력 텐서 또는 복원 함수를 확인하세요.")
        with self.lock, torch.cuda.stream(self.stream):
            if self.failed or self.resource.failed:
                raise RuntimeError("실패한 TensorRT 문맥은 재사용할 수 없습니다.")
            try:
                self._bind(len(pixels))
                self.source.copy_(pixels, non_blocking=True)
                # 같은 스트림에서 장치 요약과 동기 호스트 복사까지 끝낸 후에만 다음 요청에 넘긴다.
                result = self._result(self._infer(len(pixels)), on_dense)
                self.in_bytes += pixels.numel()
                self.calls[len(pixels)] += 1
                if len(pixels) in self.capture_batches:
                    self.replays[len(pixels)] += 1
                return result
            except OutputRejected:
                # 실행과 동기 호스트 복사가 끝난 뒤의 값 검사다. 출력 버퍼는 다음 실행이 전부 덮어쓴다.
                # 이 배치만 버리고 문맥은 계속 쓴다. 집계에는 남겨 execution()이 통과하지 않게 한다.
                self.rejected += 1
                raise
            except Exception:
                self.failed = True
                self.resource.failed = True
                self.stream.synchronize()
                raise


class DirectModel(onnx_cpu.OnnxModel):
    """기존 배치 전처리·박스 복구·좌표 복원을 공유하고 실제 실행은 TensorRT로만 한다."""
    compact = ranked = True

    def __init__(self, stages, cfg):
        self.cfg, self.folded = cfg, cfg["folded"]
        self.stages = stages
        self.output_bytes = dict.fromkeys(MODELS, 0)
        self.confidence = stages["det"].confidence
        self.peak_features = getattr(stages["pose"], "peak_features", False)
        if self.confidence != stages["pose"].confidence:
            raise ValueError("검출·관절의 신뢰도 수집 설정이 다릅니다.")
        if stages["det"].stream.cuda_stream == stages["pose"].stream.cuda_stream:
            raise RuntimeError("검출과 관절에 독립적인 실행 스트림이 필요합니다.")

    @contextmanager
    def collect_scores(self):
        """호출자의 실행 범위에만 점수를 전달한다. 모델·스레드에 마지막 요청을 남기지 않는다."""
        if not self.confidence:
            raise RuntimeError("신뢰도를 수집하려면 confidence=True로 엔진을 예열하세요.")
        values = {}
        scope = {self: values}
        token = _SCORES.set(scope)
        try:
            yield values
        finally:
            # 작업 실행 중 복제된 문맥에서도 종료 후에는 모델이나 점수를 참조할 수 없게 한다.
            scope.clear()
            _SCORES.reset(token)
            values.clear()

    def _run(self, name, pixels, *, on_dense=None):
        current = _SCORES.get() if self.confidence else None
        observed = current.get(self) if current is not None else None
        if observed is not None and name in observed:
            raise RuntimeError("한 번의 신뢰도 수집 범위에서 같은 단계를 두 번 실행할 수 없습니다.")
        output = self.stages[name].run(pixels, on_dense)
        if self.confidence:
            output, scores = output
            if observed is not None:
                observed[name] = scores
        self.output_bytes[name] += output.nbytes
        return (torch.from_numpy(output),)

    def broken(self):
        """실행 오류로 다시 쓸 수 없게 된 단계가 있으면 참이다. 값만 거부한 배치는 해당하지 않는다."""
        return any(stage.failed or stage.resource.failed for stage in self.stages.values())

    def reset_counters(self):
        for stage in self.stages.values():
            stage.reset_counters()
        self.output_bytes = dict.fromkeys(MODELS, 0)

    def execution(self, batches=None):
        sizes = None if batches is None else tuple(batches)
        return {key: stage.execution(sizes) for key, stage in self.stages.items()}


def _runtime():
    try:
        import tensorrt as trt
    except ImportError as exc:
        raise RuntimeError("TensorRT 10.4 Python 런타임을 불러올 수 없습니다.") from exc
    if tuple(trt.__version__.split(".")[:2]) != ("10", "4"):
        raise RuntimeError("TensorRT 10.4 Python 런타임이 필요합니다.")
    if not torch.cuda.is_available() or os.environ.get("NVIDIA_TF32_OVERRIDE") not in (None, "0"):
        raise RuntimeError("CUDA 장치와 TF32 비활성 설정을 확인하세요.")
    gpu = torch.cuda.get_device_properties(0)
    environment = dict(tensorrt=trt.__version__, cuda=torch.version.cuda, torch=str(torch.__version__),
                       onnx=onnx.__version__, adapter_sha256=digest(Path(__file__)),
                       gpu=gpu.name, capability=[gpu.major, gpu.minor], architecture=platform.machine(),
                       tf32_override=os.environ.get("NVIDIA_TF32_OVERRIDE"))
    return trt, environment


def prepare(sample, batches=(1, 2, 3, 4), *, precision="fp16", optimum=None, workspace_mib=1024,
            optimization_level=3, cache_dir=None, capture_batches=(), confidence=False,
            det_precision=None, pose_precision=None, det_scope=None, pose_scope=None,
            selective_strict=False, engine_pool=None, peak_features=False):
    """원본 BGR 사진으로 예열한다. selective_strict=True는 융합 등으로 입증할 수 없는 엔진도 거부한다.

    엔진 풀을 지정하면 같은 프로세스에서 먼저 찾는다. 미보유 시에만 cache_dir을 조회하거나 저장한다.
    """
    batches = tuple(batches)
    if (not batches or any(type(n) is not int or n < 1 for n in batches)
            or len(set(batches)) != len(batches) or len(sample) < max(batches)):
        raise ValueError("예열 배치와 표본 수를 확인하세요.")
    maximum = max(batches)
    capture_batches = tuple(capture_batches)
    if (any(type(n) is not int or not 1 <= n <= maximum for n in capture_batches)
            or len(capture_batches) != len(set(capture_batches))):
        raise ValueError("캡처할 배치는 지원 범위 내의 서로 다른 정수여야 합니다.")
    options = Options(maximum, min(3, maximum) if optimum is None else optimum,
                      precision, workspace_mib, optimization_level)
    if type(confidence) is not bool or type(peak_features) is not bool or peak_features and not confidence:
        raise ValueError("신뢰도 수집 여부는 참·거짓으로 지정하세요.")
    precisions = {"det": det_precision, "pose": pose_precision}
    settings = {k: options if value is None else replace(options, precision=value) for k, value in precisions.items()}
    if type(selective_strict) is not bool or engine_pool is not None and not isinstance(engine_pool, EnginePool):
        raise ValueError("FP32 필수 검사 여부와 엔진 풀을 확인하세요.")
    scopes = {k: None if s == "" else s for k, s in (("det", det_scope), ("pose", pose_scope))}
    for name, scope in scopes.items():
        if scope is not None and (settings[name].precision != "fp16" or scope not in _selective(scope).SCOPES[name]):
            raise ValueError(f"{name} 단계의 FP16 설정과 선택 가능한 FP32 범위를 확인하세요.")
    guard = engine_pool._guard() if engine_pool is not None else nullcontext()
    if cache_dir is not None and not str(cache_dir).strip():
        raise ValueError("엔진 캐시를 사용할 경우 폴더를 명시하세요.")
    trt, environment = _runtime()
    if any(opt.precision == "tf32" for opt in settings.values()) and (
            os.environ.get("NVIDIA_TF32_OVERRIDE") is not None or environment["tf32_override"] is not None):
        raise RuntimeError("TF32 허용 실험의 프로세스 환경이 다릅니다.")
    onnx_cpu.verify_manifest(True, packaged=True)
    cfg = json.loads((onnx_cpu.SOURCE / "config.json").read_text())
    if (cfg["strides"], cfg["threshold"], cfg["nms_pre"], cfg["max_per_img"], cfg["iou"],
            cfg["input_size"], cfg["split"]) != ([8, 16, 32], .3, 30000, 300, .65, [288, 384, 288], 2.):
        raise ValueError("기준 검출·관절 설정과 다릅니다.")
    cache = None if cache_dir is None else Path(cache_dir).expanduser().resolve()
    cv2.setNumThreads(1)
    with guard, torch.cuda.device(0):
        if engine_pool is None:
            logger = trt.Logger(trt.Logger.WARNING)
        else:
            if engine_pool._logger is None:
                engine_pool._logger = trt.Logger(trt.Logger.WARNING)
            logger = engine_pool._logger
        stages = {k: _Stage(trt, logger, k, settings[k], environment, cache, capture_batches,
                            confidence=confidence, scope=scopes[k], selective_strict=selective_strict,
                            engine_pool=engine_pool, peak_features=peak_features) for k in MODELS}
        model = DirectModel(stages, cfg)
        warmup = sorted(set(batches) | set(capture_batches) | {1, options.optimum})
        for n in warmup:
            if len(model(sample[:n])) != n:
                raise RuntimeError("예열 입력 수와 최종 좌표 수가 다릅니다.")
        actual = model.execution(warmup)
        report = {}
        for name, stage in stages.items():
            stage.ready = True
            report[name] = dict(stage.report, warmup=actual[name], captured_batches=sorted(stage.captures),
                                context_count=1 + len(stage.captures),
                                context_device_memory_bytes=stage.engine.device_memory_size)
        model.reset_counters()
        if engine_pool is not None:
            engine_pool._publish(stages)
        return model, report
