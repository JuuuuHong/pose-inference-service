"""direct FP16 모델의 선택한 층만 처음부터 FP32로 계산하는 직렬 측정용 도구.

모델 생성 직후 install(model, pose="bins")를 호출하고 같은 모델로 예열·측정한다.
stats()는 실제 실행을 확인하며 restore()는 원래 forward를 복원한다.
"""
from itertools import chain

import torch
from torch import nn


POSE_SCOPES = ("off", "bins", "gau", "dense", "head")
DET_SCOPES = ("off", "outputs", "neck")


def _pose_targets(head, mode):
    if (type(head).__name__ != "RTMW3DHead" or head.out_channels != 133
            or tuple(head.input_size) != (288, 384, 288) or head.simcc_split_ratio != 2):
        raise ValueError("공식 RTMW3D-x 헤드가 필요합니다.")
    if mode == "head":
        return {"pose.head": head}
    # 축 이름 대신 실제 투영 차원으로 고른다. 헤드의 다른 선형층은 차원이 다르다.
    targets = {f"pose.head.{path}": layer for path, layer in head.named_modules(remove_duplicate=False)
               if isinstance(layer, nn.Linear) and layer.in_features == 256
               and layer.out_features in (576, 768)}
    if sorted(layer.out_features for layer in targets.values()) != [576, 576, 768]:
        raise ValueError("SimCC 세 축의 투영층을 찾지 못했습니다.")
    if mode in ("gau", "dense"):
        blocks = {f"pose.head.{path}": layer for path, layer in head.named_modules(remove_duplicate=False)
                  if type(layer).__name__ == "RTMCCBlock"}
        if len(blocks) != 1:
            raise ValueError("관절 헤드에 RTMCCBlock 한 개가 필요합니다.")
        targets.update(blocks)
    if mode == "dense":
        # 7×7 합성곱은 그대로 둔다. 두 해상도의 특징을 결합하기 직전의 투영도 포함한다.
        earlier = {f"pose.head.{path}": layer for path, layer in head.named_modules(remove_duplicate=False)
                   if isinstance(layer, nn.Linear) and layer.out_features == 128
                   and layer.in_features in (108, 432)}
        if sorted(layer.in_features for layer in earlier.values()) != [108, 432]:
            raise ValueError("관절 특징을 결합하는 두 투영층을 찾지 못했습니다.")
        targets.update(earlier)
    return targets


def _det_targets(neck, mode):
    # 검출의 분류·회귀 헤드, sigmoid, 상자 복원은 원래부터 FP32다.
    if mode == "neck":
        return {"det.neck": neck}
    outputs = getattr(neck, "out_convs", None)
    if not isinstance(outputs, (nn.ModuleList, nn.Sequential)) or len(outputs) != 3:
        raise ValueError("검출 neck의 출력 합성곱 세 개를 찾지 못했습니다.")
    return {f"det.neck.out_convs.{i}": layer for i, layer in enumerate(outputs)}


def _half_enabled(device):
    # 공식 이미지의 PyTorch 2.1은 CUDA autocast 조회 때 장치 인자를 받지 않는다.
    if device == "cuda":
        dtype = (torch.get_autocast_dtype(device) if hasattr(torch, "get_autocast_dtype")
                 else torch.get_autocast_gpu_dtype())
        return torch.is_autocast_enabled() and dtype == torch.float16
    if hasattr(torch, "get_autocast_dtype"):
        return torch.is_autocast_enabled(device) and torch.get_autocast_dtype(device) == torch.float16
    return torch.is_autocast_cpu_enabled() and torch.get_autocast_cpu_dtype() == torch.float16


def _visit(value, transform):
    if isinstance(value, torch.Tensor) and value.is_floating_point():
        return transform(value)
    if isinstance(value, tuple):
        return tuple(_visit(v, transform) for v in value)
    if isinstance(value, list):
        return [_visit(v, transform) for v in value]
    if isinstance(value, dict):
        return {k: _visit(v, transform) for k, v in value.items()}
    return value


class _Forward:
    def __init__(self, name, layer):
        if not isinstance(layer, nn.Module) or layer.training or isinstance(layer.forward, _Forward):
            raise ValueError(f"{name}은 변경되지 않은 eval 모듈이어야 합니다.")
        values = [v for v in chain(layer.parameters(), layer.buffers()) if v.is_floating_point()]
        if (not values or any(v.dtype != torch.float32 or v.device != values[0].device for v in values)
                or values[0].device.type not in ("cpu", "cuda")):
            raise ValueError(f"{name}의 원본 FP32 계수가 필요합니다. preconvert_half=False를 사용하세요.")
        self.device = values[0].device
        self.name, self.layer, self.original = name, layer, layer.forward
        self.instance_forward = "forward" in vars(layer)
        self.calls = self.half_inputs = 0
        self.failed = False

    def __call__(self, *args, **kwargs):
        # 요청 텐서는 이 호출 동안만 참조한다. 장치 데이터를 읽거나 동기화하지 않는다.
        dtypes = set()

        def convert(t):
            if t.device != self.device or t.dtype not in (torch.float16, torch.float32):
                raise ValueError(f"{self.name}의 입력 장치와 자료형을 확인하세요.")
            dtypes.add(t.dtype)
            return t.float()

        def check(t):
            if t.device != self.device or t.dtype != torch.float32:
                raise RuntimeError(f"{self.name}의 출력이 FP32가 아닙니다.")
            dtypes.add(t.dtype)
            return t

        try:
            if self.layer.training or not _half_enabled(self.device.type):
                raise RuntimeError(f"{self.name}이 eval FP16 autocast 안에서 실행되지 않았습니다.")
            with torch.autocast(self.device.type, enabled=False):
                args, kwargs = _visit((args, kwargs), convert)
                if not dtypes:
                    raise ValueError(f"{self.name}의 부동소수점 입력이 없습니다.")
                half = torch.float16 in dtypes
                dtypes.clear()
                result = self.original(*args, **kwargs)
                _visit(result, check)
                if not dtypes:
                    raise RuntimeError(f"{self.name}의 부동소수점 출력이 없습니다.")
        except Exception:
            self.failed = True
            raise
        self.calls += 1
        self.half_inputs += int(half)
        return result


class _Scope:
    def __init__(self, model, pose, detector, targets):
        self.model, self.pose, self.detector = model, pose, detector
        self.guards = [_Forward(name, layer) for name, layer in targets.items()]
        self.active = False

    def _apply(self):
        # predict()가 self.forward()를 직접 호출하므로 모듈의 호출 훅만으로는 부족하다.
        self.model._precision_scope = self
        self.active = True
        try:
            for guard in self.guards:
                guard.layer.forward = guard
        except BaseException:
            self.guards = [g for g in self.guards if g.layer.forward is g]
            self.restore()
            raise

    def __enter__(self):
        if not self.active:
            raise RuntimeError("이미 해제한 정밀도 설정입니다.")
        return self

    def __exit__(self, *exc):
        self.restore()

    def restore(self):
        """측정 도중 다른 곳에서 바꾼 forward는 덮어쓰지 않는다."""
        if not self.active:
            return
        changed = []
        for guard in self.guards:
            if guard.layer.forward is not guard:
                changed.append(guard.name)
                guard.failed = True
            elif guard.instance_forward:
                guard.layer.forward = guard.original
            else:
                del guard.layer.forward
            # 보고서 집계 객체가 GPU 계수를 계속 붙잡지 않도록 참조를 해제한다.
            guard.layer = guard.original = None
        self.active = False
        if getattr(self.model, "_precision_scope", None) is self:
            del self.model._precision_scope
        self.model = None
        if changed:
            raise RuntimeError(f"측정 중 forward가 변경됐습니다. {changed}")

    def stats(self, *, reset=False):
        """실행 누락은 오류로 간주한다. 예열 후 reset=True로 측정 구간을 분리한다."""
        layers = {}
        for guard in self.guards:
            if (guard.failed or not guard.calls
                    or self.active and guard.layer.forward is not guard):
                raise RuntimeError(f"{guard.name}의 FP32 실행을 확인하지 못했습니다.")
            layers[guard.name] = dict(calls=guard.calls, half_inputs=guard.half_inputs)
        for prefix in ("det.", "pose."):
            if len({v["calls"] for k, v in layers.items() if k.startswith(prefix)}) > 1:
                raise RuntimeError(f"{prefix} 내부의 선택한 층별 실행 횟수가 다릅니다.")
        if reset:
            for guard in self.guards:
                guard.calls = guard.half_inputs = 0
        return dict(pose=self.pose, detector=self.detector, layers=layers)


def install(model, *, pose="bins", detector="off"):
    """모델 하나에 선택 구간을 한 번 설치한다. 해당 경로의 그래프 캡처는 끈다.

    관절은 세 출력축(bins), RTMCCBlock까지(gau), 두 입력 투영까지(dense),
    7×7 합성곱을 포함한 전체 헤드(head) 순으로 범위를 넓힌다. 검출은 마지막
    세 합성곱(outputs) 또는 neck 전체를 선택한다. off는 기존 범위를 유지한다.
    """
    if (pose not in POSE_SCOPES or detector not in DET_SCOPES
            or pose == detector == "off"):
        raise ValueError("관절 또는 검출의 FP32 계산 범위를 지정하세요.")
    if not model.direct or not model.half or hasattr(model, "_precision_scope"):
        raise ValueError("direct FP16 모델에 한 번만 설치할 수 있습니다.")
    targets = {}
    if pose != "off":
        if model.pose.training or model.pose_graph is not None:
            raise ValueError("관절 eval 상태에서 pose_graph_batches=()를 사용하세요.")
        targets.update(_pose_targets(model.pose.head, pose))
    if detector != "off":
        if model.det.training or model.det_graph is not None or model.compiled is not None:
            raise ValueError("검출 eval 상태에서 graph_batches=(), compile_features=False를 사용하세요.")
        targets.update(_det_targets(model.det.neck, detector))
    scope = _Scope(model, pose, detector, targets)
    layers = set(targets.values())
    if (len(layers) != len(targets)
            or any(len(layers.intersection(layer.modules())) != 1 for layer in layers)):
        raise ValueError("공유되거나 중첩된 층은 동시에 선택할 수 없습니다.")
    scope._apply()
    return scope
