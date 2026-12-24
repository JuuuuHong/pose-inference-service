"""직접 불러온 TensorRT 10.4 모델의 일부 연산을 FP32로 제한하는 로컬 실험.

compact 원본의 해시를 전달하고, raw_graph 파싱과 기본 빌드 설정 후 configure를
호출한다. 새 엔진에 실행 배치 크기를 지정한 뒤 같은 빌드 기록으로 inspect를 호출한다.
모델 계수, 사진, 예측값에 접근하지 않는다. 빌드 기록에는 텐서와 엔진을 보관하지 않는다.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import re


# onnx-compact/manifest.json의 두 원본만 대상이다. raw_graph 임시 파일의 해시와 다르다.
SOURCE = {
    "det": "87d92062fb730d6e4d8a1b2e68a727bf3cd82326103a11a44b8727b8855f7c14",
    "pose": "dfc320ddb098b65b8a1b62e307af933b7e3104025fc22b16b0fa1fd1cc314f33",
}
SCOPES = {"det": ("logits", "head"), "pose": ("bins", "gau", "dense", "head")}
INPUT = {"det": (640, 640, 3), "pose": (384, 288, 3)}
OUTPUT = {
    "det": {f"{key}{stride}": (channels, 640 // stride, 640 // stride)
            for key, channels in (("cls", 80), ("reg", 4)) for stride in (8, 16, 32)},
    "pose": {"x": (133, 576), "y": (133, 768), "z": (133, 576)},
}
_MATH = ("CONVOLUTION", "MATRIX_MULTIPLY", "ELEMENTWISE", "ACTIVATION",
         "UNARY", "REDUCE", "SCALE", "NORMALIZATION")
_MOVE = ("SHUFFLE", "SLICE", "CONCATENATION", "IDENTITY")
_TAG = re.compile(r"__ts1_(?:det|pose)_[a-z]+_[0-9]{4}__")


@dataclass(frozen=True)
class Receipt:
    name: str
    scope: str
    source_sha256: str
    optimization_level: int
    # 각 항목은 엔진 추적용 이름표, 연산 종류, 원래 출력 텐서 이름이다.
    targets: tuple

    def summary(self):
        return dict(model=self.name, scope=self.scope, source_sha256=self.source_sha256,
                    optimization_level=self.optimization_level, tf32=False, fp16=True,
                    precision_constraints="obey", fp32_targets=len(self.targets),
                    fp32_by_kind=dict(Counter(t[1] for t in self.targets)))


def _region(name, scope):
    """동결 그래프에서 확인한 출력 경계와 필수 연산을 반환한다. 층 번호만으로 선택하지 않는다."""
    required = {}
    if name == "det":
        for i, stride in enumerate((8, 16, 32)):
            side = 640 // stride
            for branch in range(2):
                start = 164 + 6 * i + 3 * branch
                if scope == "head":
                    for j in (start, start + 1):
                        required[f"/Conv_{j}_output_0"] = "CONVOLUTION", (320, side, side)
                tensor = f"/Conv_{start + 2}_output_0" if branch else f"cls{stride}"
                required[tensor] = "CONVOLUTION", (4 if branch else 80, side, side)
            # 회귀 거리의 지수와 보폭 곱도 포함한다. 분류 sigmoid는 엔진 밖의 FP32 연산이다.
            required["/Exp" + (f"_{i}" if i else "") + "_output_0"] = "UNARY", (4, side, side)
            required[f"reg{stride}"] = "ELEMENTWISE", (4, side, side)
        stops = (161, 162, 163) if scope == "head" else (165, 167, 170, 172, 175, 177)
        return {f"/Mul_{i}_output_0" for i in stops}, required

    stops = {"bins": {"/Add_21_output_0"}, "gau": {"/Concat_16_output_0"},
             "dense": {"/Reshape_output_0", "/Reshape_1_output_0"},
             "head": {"/Mul_126_output_0", "/Mul_136_output_0"}}
    first = {"bins": 6, "gau": 2, "dense": 0, "head": 0}[scope]
    widths = (128, 128, 1152, 133, 512, 256, 576, 768, 576)
    for i in range(first, 9):
        tensor = "xyz"[i - 6] if i >= 6 else "/MatMul" + (f"_{i}" if i else "") + "_output_0"
        required[tensor] = "MATRIX_MULTIPLY", (133, widths[i])
    if scope == "head":
        for i, shape in enumerate(((133, 12, 9), (320, 24, 18), (133, 24, 18)), 137):
            required[f"/Conv_{i}_output_0"] = "CONVOLUTION", shape
    return stops[scope], required


def _select(trt, network, name, scope):
    if (network.num_inputs != 1 or network.num_outputs != len(OUTPUT[name])
            or network.get_flag(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)):
        raise ValueError("기본 형식의 단일 입력 FP16 빌드용 네트워크가 필요합니다.")
    entry = network.get_input(0)
    outputs = [network.get_output(i) for i in range(network.num_outputs)]
    if (entry.name != "pixels" or entry.dtype != trt.uint8 or tuple(entry.shape) != (-1, *INPUT[name])
            or {t.name for t in outputs} != set(OUTPUT[name])
            or any(t.dtype != trt.float32 or tuple(t.shape) != (-1, *OUTPUT[name][t.name]) for t in outputs)):
        raise ValueError(f"{name}의 원본 출력 및 동적 배치 입력 형식을 확인하세요.")
    layers = [network.get_layer(i) for i in range(network.num_layers)]
    kinds = {getattr(trt.LayerType, k): k for k in (*_MATH, *_MOVE, "CONSTANT")}
    totals = Counter(kinds.get(layer.type) for layer in layers)
    if (totals["CONVOLUTION"], totals["MATRIX_MULTIPLY"]) != ((182, 0) if name == "det" else (140, 9)):
        raise ValueError(f"{name}의 합성곱·행렬곱 수가 원본과 다릅니다.")
    producers, duplicates = {}, set()
    for index, layer in enumerate(layers):
        if _TAG.search(layer.name):
            raise ValueError("이미 설정한 네트워크입니다.")
        for j in range(layer.num_outputs):
            t = layer.get_output(j)
            if t is not None and t.dtype == trt.float32:
                if t.name in producers:
                    duplicates.add(t.name)
                producers[t.name] = index, t

    stops, required = _region(name, scope)
    visited, pending, chosen = set(), list(OUTPUT[name]), {}
    while pending:
        tensor = pending.pop()
        if tensor in visited:
            continue
        visited.add(tensor)
        if not tensor or tensor not in producers or tensor in duplicates:
            raise ValueError(f"선택 영역에 출처가 불명확한 텐서가 있습니다. {tensor}")
        if tensor in stops:
            continue
        i, t = producers[tensor]
        layer = layers[i]
        kind = kinds.get(layer.type)
        if tensor in required:
            expected, shape = required[tensor]
            if kind != expected or tuple(t.shape) != (-1, *shape):
                raise ValueError(f"필수 연산의 종류 또는 차원이 다릅니다. {tensor}")
        if kind == "CONSTANT":
            continue
        if kind in _MATH:
            if (layer.num_outputs != 1 or t.is_shape_tensor
                    or kind in ("CONVOLUTION", "MATRIX_MULTIPLY") and tensor not in required):
                raise ValueError(f"검증하지 않은 연산입니다. {tensor}")
            chosen[i] = layer, kind, tensor
        # 데이터 이동과 모양 변경 연산은 그대로 통과한다. FP32 수치 연산으로 집계하지 않는다.
        elif kind not in _MOVE:
            raise ValueError(f"정밀도를 지정할 수 없는 연산입니다. {tensor} {layer.type}")
        # 동적 모양 계산용 정수 입력과 상수는 바꾸지 않는다.
        for j in range(layer.num_inputs):
            src = layer.get_input(j)
            if src is None:
                continue
            if src.dtype == trt.float32:
                pending.append(src.name)
            elif not src.is_shape_tensor:
                raise ValueError(f"예상하지 않은 자료형의 입력입니다. {src.name}")
    missing = (stops | set(required)) - visited
    if missing:
        raise ValueError(f"필수 연산이나 경계를 확인하지 못했습니다. {sorted(missing)}")
    return [chosen[i] for i in sorted(chosen)]


def configure(trt, network, config, name, scope, *, source_sha256):
    """파싱 직후에 한 번 호출한다. 예외가 발생하면 이 네트워크와 빌드 설정을 폐기한다."""
    if scope not in SCOPES.get(name, ()) or source_sha256 != SOURCE[name]:
        raise ValueError("지원하는 compact 원본 해시와 모델별 FP32 범위를 확인하세요.")
    flags = trt.BuilderFlag
    if (not str(trt.__version__).startswith("10.4.") or not config.get_flag(flags.FP16)
            or any(config.get_flag(f) for f in (flags.TF32, flags.INT8, flags.BF16, flags.FP8, flags.SPARSE_WEIGHTS))
            or config.profiling_verbosity != trt.ProfilingVerbosity.DETAILED
            or config.builder_optimization_level not in range(6)):
        raise ValueError("TensorRT 10.4의 FP16 전용 허용 설정과 DETAILED 검사가 필요합니다.")
    chosen = _select(trt, network, name, scope)
    config.clear_flag(flags.PREFER_PRECISION_CONSTRAINTS)
    config.set_flag(flags.OBEY_PRECISION_CONSTRAINTS)
    if config.get_flag(flags.PREFER_PRECISION_CONSTRAINTS) or not config.get_flag(flags.OBEY_PRECISION_CONSTRAINTS):
        raise RuntimeError("FP32 필수 제약을 활성화하지 못했습니다.")
    targets = []
    for i, (layer, kind, tensor) in enumerate(chosen):
        tag = f"__ts1_{name}_{scope}_{i:04d}__"
        layer.name = tag + layer.name
        layer.precision = trt.float32
        layer.set_output_type(0, trt.float32)
        if (not layer.name.startswith(tag) or not layer.precision_is_set or layer.precision != trt.float32
                or not layer.output_type_is_set(0) or layer.get_output_type(0) != trt.float32):
            raise RuntimeError(f"층의 FP32 계산 및 출력 제약이 반영되지 않았습니다. {tensor}")
        targets.append((tag, kind, tensor))
    return Receipt(name, scope, source_sha256, config.builder_optimization_level, tuple(targets))


def _formats(layer):
    """실제 수치 연산의 입력과 출력이 모두 같은 명시적 형식일 때만 인정한다."""
    kinds = set()
    for side in ("Inputs", "Outputs"):
        if not isinstance(layer.get(side), list) or not layer[side]:
            return "unknown"
        for t in layer[side]:
            if not isinstance(t, dict):
                return "unknown"
            dims = t.get("Dimensions", [])
            if not isinstance(dims, list) or any(type(d) is not int or d < 0 for d in dims):
                return "unknown"
            fmt = str(t.get("Format/Datatype", ""))
            words = re.findall(r"\b(?:FLOAT32|FP32|FLOAT|FP16|FLOAT16|HALF|BF16|INT8|FP8|TF32)\b", fmt.upper())
            if len(words) != 1:
                return "unknown"
            kinds.add("fp32" if words[0] in ("FLOAT32", "FP32", "FLOAT")
                      else "fp16" if words[0] in ("HALF", "FLOAT16", "FP16") else "other")
    return next(iter(kinds)) if len(kinds) == 1 else "mixed"


def inspect(trt, engine, context, receipt, *, strict=True):
    """검사한 배치의 입출력 형식만 보고한다. 누산기 내부 정밀도는 검증할 수 없다."""
    if (type(strict) is not bool or not isinstance(receipt, Receipt) or not receipt.targets
            or receipt.scope not in SCOPES.get(receipt.name, ())
            or receipt.source_sha256 != SOURCE[receipt.name]):
        raise ValueError("configure로 생성한 빌드 기록과 검사 모드를 확인하세요.")
    name = receipt.name
    shape = tuple(context.get_tensor_shape("pixels"))
    if (engine.profiling_verbosity != trt.ProfilingVerbosity.DETAILED
            or not shape or shape[0] <= 0 or shape[1:] != INPUT[name] or context.infer_shapes()
            or engine.num_io_tensors != len(OUTPUT[name]) + 1 or engine.get_tensor_dtype("pixels") != trt.uint8
            or any(tuple(context.get_tensor_shape(k)) != (shape[0], *tail)
                   or engine.get_tensor_dtype(k) != trt.float32 for k, tail in OUTPUT[name].items())):
        raise ValueError("출력과 배치 크기가 확정된 DETAILED 실행 문맥이 필요합니다.")
    inspector = engine.create_engine_inspector()
    inspector.execution_context = context
    info = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
    layers = info.get("Layers") if isinstance(info, dict) else info
    if not isinstance(layers, list) or not layers or not all(isinstance(l, dict) for l in layers):
        raise RuntimeError("엔진의 층별 JSON 검사 결과가 비어 있거나 잘못됐습니다.")
    matched = defaultdict(list)
    half_conv = 0
    for layer in layers:
        operation = str(layer.get("LayerType", "")).lower()
        if re.search("reformat|copy|shuffle|constant|identity", operation):
            continue
        label = str(layer.get("Name", ""))
        tags = _TAG.findall(label)
        fmt = _formats(layer)
        if not tags and "convolution" in operation and fmt == "fp16":
            half_conv += 1
        fused = len(tags) > 1 or " + " in label or "..." in label or "foreignnode" in label.lower()
        for tag in tags:
            matched[tag].append((operation, fmt, fused))
    targets = {tag for tag, _, _ in receipt.targets}
    if set(matched) - targets:
        raise RuntimeError("요청한 모델이나 정밀도 범위와 다른 엔진입니다.")
    confirmed, uncertain, conflict = [], {}, {}
    for tag, kind, tensor in receipt.targets:
        hits = matched.get(tag, [])
        if len(hits) != 1:
            uncertain[tensor] = "missing" if not hits else "ambiguous"
            continue
        operation, fmt, fused = hits[0]
        pattern = {"CONVOLUTION": "convolution|conv2d", "MATRIX_MULTIPLY": "gemm|matmul|matrixmultiply"}.get(
            kind, "activation|pointwise|elementwise|unary|scale|reduce|normalization")
        if fused or not re.search(pattern, operation):
            uncertain[tensor] = "fused_or_unknown"
        elif fmt == "unknown":
            uncertain[tensor] = "no_format"
        elif fmt != "fp32":
            conflict[tensor] = fmt
        else:
            confirmed.append(tensor)
    mac = {tensor for _, kind, tensor in receipt.targets if kind in ("CONVOLUTION", "MATRIX_MULTIPLY")}
    report = dict(**receipt.summary(), batch=shape[0], fp16_conv_io=half_conv,
                  mac_targets=len(mac), confirmed_mac_fp32_io=len(mac.intersection(confirmed)),
                  confirmed_fp32_io=confirmed, inconclusive=uncertain, conflicting_io=conflict,
                  complete_io_evidence=bool(half_conv and confirmed and not uncertain and not conflict),
                  accumulation_verified=False)
    if strict and not report["complete_io_evidence"]:
        raise RuntimeError(f"전체 FP32 구간 및 별도 FP16 합성곱의 형식을 확인하지 못했습니다. {report}")
    return report
