"""FP16 TensorRT 실험에서 기존 출력부와 함께 입력 정규화 또는 초기 합성곱도 FP32로 지정한다.

trt_selective와 같은 configure·inspect API를 쓴다. 원본 모델, 입력 화소와 가중치는 그대로 둔다.
norm은 평균 빼기와 표준편차 나누기, stem은 그 둘과 첫 세 합성곱·SiLU까지 포함한다.
"""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

if __package__:
    from . import trt_selective as base
else:
    import trt_selective as base


SOURCE = base.SOURCE
_EXTRA = {"det": {"normhead": "head", "stemhead": "head", "stemlogits": "logits"},
          "pose": {"normdense": "dense", "stemdense": "dense", "stemhead": "head"}}
SCOPES = {k: (*v, *_EXTRA[k]) for k, v in base.SCOPES.items()}


def policy_sha256(scope):
    """기존 설정의 식별자는 유지한다. 추가 실험은 입력부와 출력부 정책이 모두 같아야 한다."""
    original = sha256(Path(base.__file__).read_bytes()).digest()
    if not any(scope in scopes for scopes in _EXTRA.values()):
        return original.hex()
    return sha256(original + sha256(Path(__file__).read_bytes()).digest()).hexdigest()


def _front(name, scope):
    h, w, _ = base.INPUT[name]
    pixels = (-1, 3, h, w)
    # raw_graph는 Cast를 Transpose보다 앞으로 이동한다. NCHW 변환 후의 텐서 이름은 유지된다.
    yield "/Sub_output_0", "ELEMENTWISE", pixels, ("/Cast_output_0",)
    yield "/Div_output_0", "ELEMENTWISE", pixels, ("/Sub_output_0",)
    if scope.startswith("stem"):
        before = "/Div_output_0"
        for i, channels in enumerate((40, 40, 80)):
            suffix = (f"_{i}" if i else "") + "_output_0"
            shape = (-1, channels, h // 2, w // 2)
            conv, act, out = (prefix + suffix for prefix in ("/Conv", "/Sigmoid", "/Mul"))
            yield conv, "CONVOLUTION", shape, (before,)
            yield act, "ACTIVATION", shape, (conv,)
            yield out, "ELEMENTWISE", shape, (conv, act)
            before = out


def _layers(trt, network, name, scope):
    requested = list(_front(name, scope))
    wanted = {key for key, *_ in requested}
    found = {}
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        for j in range(layer.num_outputs):
            output = layer.get_output(j)
            if output is not None and output.name in wanted:
                if output.name in found:
                    raise ValueError(f"입력부 텐서 이름이 중복됩니다. {output.name}")
                found[output.name] = layer, output
    for key, kind, shape, parents in requested:
        if key not in found:
            raise ValueError(f"입력부 필수 연산을 찾을 수 없습니다. {key}")
        layer, output = found[key]
        inputs = [layer.get_input(i) for i in range(layer.num_inputs)]
        edges = [src.name for src in inputs if src is not None and src.dtype == trt.float32]
        if (layer.type != getattr(trt.LayerType, kind) or layer.num_outputs != 1 or output.is_shape_tensor
                or output.dtype != trt.float32 or tuple(output.shape) != shape
                or not all(p in edges for p in parents)):
            raise ValueError(f"입력부의 연산·차원·연결이 원본과 다릅니다. {key}")
        yield layer, kind, key


def configure(trt, network, config, name, scope, *, source_sha256):
    if scope not in SCOPES.get(name, ()) or source_sha256 != SOURCE[name]:
        raise ValueError("모델별 FP32 선택 범위와 compact 원본 해시를 확인하세요.")
    tail = _EXTRA[name].get(scope)
    if not tail:
        return base.configure(trt, network, config, name, scope, source_sha256=source_sha256)
    # 먼저 양쪽 그래프를 검증한다. 제약 적용 중 예외가 나면 기존 규약대로 빌드 문맥을 폐기한다.
    front = list(_layers(trt, network, name, scope))
    receipt = base.configure(trt, network, config, name, tail, source_sha256=source_sha256)
    extra = []
    for i, (layer, kind, key) in enumerate(front):
        tag = f"__ts1_{name}_{scope}_{i:04d}__"
        layer.name = tag + layer.name
        layer.precision = trt.float32
        layer.set_output_type(0, trt.float32)
        if (not layer.name.startswith(tag) or not layer.precision_is_set or layer.precision != trt.float32
                or not layer.output_type_is_set(0) or layer.get_output_type(0) != trt.float32):
            raise RuntimeError(f"입력부 FP32 제약이 반영되지 않았습니다. {key}")
        extra.append((tag, kind, key))
    return replace(receipt, scope=scope, targets=tuple(extra) + receipt.targets)


def inspect(trt, engine, context, receipt, *, strict=True):
    if not isinstance(receipt, base.Receipt) or receipt.scope not in SCOPES.get(receipt.name, ()):
        raise ValueError("유효한 FP32 빌드 기록이 필요합니다.")
    tail = _EXTRA[receipt.name].get(receipt.scope)
    if not tail:
        return base.inspect(trt, engine, context, receipt, strict=strict)
    expected = tuple((f"__ts1_{receipt.name}_{receipt.scope}_{i:04d}__", kind, key)
                     for i, (key, kind, *_) in enumerate(_front(receipt.name, receipt.scope)))
    if receipt.targets[:len(expected)] != expected or len(receipt.targets) <= len(expected):
        raise ValueError("입력부 또는 출력부 제약 기록이 누락됐습니다.")
    # 전체 태그를 한 번에 검사해야 다른 영역의 제약을 누락하거나 외부 레이어로 오인하지 않는다.
    audit = base.inspect(trt, engine, context, replace(receipt, scope=tail), strict=strict)
    return dict(audit, scope=receipt.scope)
