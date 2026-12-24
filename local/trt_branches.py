"""검출기 FP16 빌드에서 출력층과 분류 또는 회귀 경로 한쪽만 FP32로 제한한다."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

if __package__:
    from . import trt_selective as base
else:
    import trt_selective as base


SOURCE = base.SOURCE
BRANCHES = ("clshead", "reghead")
SCOPES = {**base.SCOPES, "det": (*base.SCOPES["det"], *BRANCHES)}


def policy_sha256(scope):
    """기존 범위는 원본 식별자를 유지하고 두 새 범위는 소스 두 개와 경로명에 묶는다."""
    original = sha256(Path(base.__file__).read_bytes()).digest()
    if scope not in BRANCHES:
        return original.hex()
    extension = sha256(Path(__file__).read_bytes()).digest()
    return sha256(original + extension + scope.encode("ascii")).hexdigest()


def _path(scope, level):
    """한 해상도의 공통 특징맵부터 두 합성곱과 SiLU까지 원본의 연결을 명시한다."""
    branch = BRANCHES.index(scope)
    parent = f"/Mul_{161 + level}_output_0"
    for depth in (0, 1):
        conv = f"/Conv_{164 + level * 6 + branch * 3 + depth}_output_0"
        act = f"/Sigmoid_{160 + level * 4 + branch * 2 + depth}_output_0"
        mul = f"/Mul_{164 + level * 5 + branch * 2 + depth}_output_0"
        yield conv, "CONVOLUTION", (parent,)
        yield act, "ACTIVATION", (conv,)
        yield mul, "ELEMENTWISE", (conv, act)
        parent = mul


def _layers(trt, network, scope):
    # 원본의 형식·배치·출력·합성곱 수·필수 경계 검사를 두 범위 모두 그대로 거친다.
    head = {key: (layer, kind) for layer, kind, key in base._select(trt, network, "det", "head")}
    logits = {key for _, _, key in base._select(trt, network, "det", "logits")}
    stops, _ = base._region("det", "head")
    if logits != set(base._region("det", "logits")[1]) or len(head) != 48:
        raise ValueError("기존 검출 헤드의 출력부 또는 중간 연산이 달라졌습니다.")
    chosen = []
    for level, stride in enumerate((8, 16, 32)):
        side = 640 // stride
        for branch in BRANCHES:
            hidden = list(_path(branch, level))
            parents = {key: inputs for key, _, inputs in hidden}
            # 실제 여섯 출력에서 공통 특징맵까지 역추적한다. 계수와 보폭 상수는 제외한다.
            if branch == "clshead":
                output = f"cls{stride}"
                parents[output] = (hidden[-1][0],)
            else:
                output = f"reg{stride}"
                exp = "/Exp" + (f"_{level}" if level else "") + "_output_0"
                conv = f"/Conv_{169 + level * 6}_output_0"
                parents.update({output: (exp,), exp: (conv,), conv: (hidden[-1][0],)})
            pending = [output]
            visited = set()
            while pending:
                key = pending.pop()
                if key in stops or key in visited:
                    continue
                if key not in head or key not in parents:
                    raise ValueError(f"확인하지 않은 검출 헤드 연산입니다. {key}")
                visited.add(key)
                layer, _ = head[key]
                inputs = (layer.get_input(i) for i in range(layer.num_inputs))
                edges = [t.name for t in inputs if t is not None and (t.name in head or t.name in stops)]
                if sorted(edges) != sorted(parents[key]):
                    raise ValueError(f"검출 헤드의 경로 연결이 원본과 다릅니다. {key}")
                pending.extend(edges)
            for key, kind, _ in hidden:
                layer, actual = head[key]
                if (key not in visited or key in logits or actual != kind
                        or tuple(layer.get_output(0).shape) != (-1, 320, side, side)):
                    raise ValueError(f"검출 헤드의 연산이나 차원이 원본과 다릅니다. {key}")
                if branch == scope:
                    chosen.append((layer, kind, key))
    return chosen


def configure(trt, network, config, name, scope, *, source_sha256):
    if scope not in BRANCHES:
        return base.configure(trt, network, config, name, scope, source_sha256=source_sha256)
    if name != "det" or source_sha256 != SOURCE["det"]:
        raise ValueError("검출기 compact 원본에만 분류·회귀 경로를 선택할 수 있습니다.")
    chosen = _layers(trt, network, scope)
    # 양쪽 연결을 먼저 확인한 뒤 원본 빌더가 공통 출력층과 정밀도 제약을 설정한다.
    receipt = base.configure(trt, network, config, name, "logits", source_sha256=source_sha256)
    extra = []
    for i, (layer, kind, key) in enumerate(chosen):
        tag = f"__ts1_det_{scope}_{i:04d}__"
        layer.name = tag + layer.name
        layer.precision = trt.float32
        layer.set_output_type(0, trt.float32)
        if (not layer.name.startswith(tag) or not layer.precision_is_set or layer.precision != trt.float32
                or not layer.output_type_is_set(0) or layer.get_output_type(0) != trt.float32):
            raise RuntimeError(f"검출 헤드 FP32 계산과 출력 제약을 적용하지 못했습니다. {key}")
        extra.append((tag, kind, key))
    return replace(receipt, scope=scope, targets=receipt.targets + tuple(extra))


def expected_targets(scope):
    """장치에서 제약을 설정한 12개 출력 연산과 18개 은닉 연산을 회수한 기록에서도 대조한다."""
    if scope not in BRANCHES:
        raise ValueError("회귀 또는 분류 경로가 필요합니다.")
    logits = base._region("det", "logits")[1]
    expected = [(f"__ts1_det_logits_{i:04d}__", kind, key)
                for i, (key, (kind, _)) in enumerate(logits.items())]
    hidden = ((key, kind) for level in range(3) for key, kind, _ in _path(scope, level))
    expected.extend((f"__ts1_det_{scope}_{i:04d}__", kind, key)
                    for i, (key, kind) in enumerate(hidden))
    return tuple(expected)


def inspect(trt, engine, context, receipt, *, strict=True):
    if not isinstance(receipt, base.Receipt) or receipt.scope not in SCOPES.get(receipt.name, ()):
        raise ValueError("유효한 FP32 빌드 기록이 필요합니다.")
    if receipt.scope not in BRANCHES:
        return base.inspect(trt, engine, context, receipt, strict=strict)
    # 융합으로 판독이 어려운 층이 있어도 빌드 기록에서 태그와 전체 범위는 검증해야 한다.
    if receipt.targets != expected_targets(receipt.scope):
        raise ValueError("검출 헤드의 출력부 또는 선택 경로 기록이 올바르지 않습니다.")
    audit = base.inspect(trt, engine, context, replace(receipt, scope="logits"), strict=strict)
    return dict(audit, scope=receipt.scope)
