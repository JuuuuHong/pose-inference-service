"""추론 전용 FP16 autocast에서 확인된 합성곱과 선형층의 파라미터만 미리 변환한다."""
from collections import Counter, defaultdict
from itertools import chain

import torch
from torch import nn


_AREAS = ("det.backbone", "det.neck", "pose.backbone", "pose.neck", "pose.head")
_KINDS = {nn.Conv2d: "conv2d", nn.Linear: "linear"}


def _fp16_enabled(device):
    # 공식 이미지의 PyTorch 2.1은 장치 인자를 받지 않는 CUDA 전용 조회 함수를 쓴다.
    if device == "cuda":
        dtype = (torch.get_autocast_dtype(device) if hasattr(torch, "get_autocast_dtype")
                 else torch.get_autocast_gpu_dtype())
        return torch.is_autocast_enabled() and dtype == torch.float16
    if hasattr(torch, "get_autocast_dtype"):
        return torch.is_autocast_enabled(device) and torch.get_autocast_dtype(device) == torch.float16
    return torch.is_autocast_cpu_enabled() and torch.get_autocast_cpu_dtype() == torch.float16


def _storage(tensor):
    if (not nn.parameter.is_lazy(tensor) and tensor.layout == torch.strided
            and tensor.device.type in ("cpu", "cuda")):
        return tensor.device, tensor.untyped_storage().data_ptr()
    return None


def _candidates(det, pose):
    # 이름이 다른 모듈, 파라미터, 뷰, 버퍼와 저장소를 공유하면 해당 층 전체를 보존한다.
    # 변환하지 않을 검출 헤드와 전처리 경로도 공유 여부를 검사해야 한다.
    roots = {"det": det, "pose": pose}
    storage_count = Counter()
    for model in roots.values():
        if any(layer.training for layer in model.modules()):
            raise ValueError("가중치 변환 전 두 모델의 모든 층에 eval()을 적용하세요.")
        values = chain(model.named_parameters(remove_duplicate=False),
                       model.named_buffers(remove_duplicate=False))
        storage_count.update(_storage(value) for _, value in values)
    for root, model in roots.items():
        for path, layer in model.named_modules():
            area = f"{root}.{path.split('.', 1)[0]}"
            if area not in _AREAS or type(layer) not in _KINDS:
                continue
            if (layer._forward_hooks or layer._forward_pre_hooks or "forward" in vars(layer)
                    or "_conv_forward" in vars(layer) or layer._modules or layer._buffers):
                continue
            params = dict(layer.named_parameters(recurse=False))
            if "weight" not in params or params.keys() - {"weight", "bias"}:
                continue
            if any(type(p) is not nn.Parameter or p.dtype != torch.float32 or p.grad is not None
                   or _storage(p) is None or storage_count[_storage(p)] != 1
                   or p.untyped_storage().nbytes() != p.numel() * p.element_size()
                   for p in params.values()):
                continue
            yield layer, area


@torch.no_grad()
def prepare(det, pose, probe):
    """eval과 층 결합 후, 그래프 캡처 전에 대표 입력을 한 번 실행한다.

    probe는 실제 추론과 같은 autocast 범위를 사용해야 한다. 이후에도 같은 경로로만
    추론해야 하며, 훈련이나 FP32 추론에는 새 모델을 사용한다.
    """
    candidates = dict(_candidates(det, pose))
    observed = {}

    def record(layer, args, output):
        # 한 층이 여러 번 호출되면 모든 실행이 FP16 autocast여야 한다.
        eligible = (len(args) == 1 and isinstance(args[0], torch.Tensor)
                    and args[0].dtype in (torch.float16, torch.float32)
                    and isinstance(output, torch.Tensor) and output.dtype == torch.float16
                    and args[0].device == output.device == layer.weight.device
                    and _fp16_enabled(output.device.type))
        observed[layer] = observed.get(layer, True) and eligible

    handles = []
    try:
        for layer in candidates:
            handles.append(layer.register_forward_hook(record))
        probe()
    finally:
        for handle in handles:
            handle.remove()

    # 워밍업 중 훈련 상태로 바꾸거나 새 공유 경로를 만든 모델은 변경하지 않는다.
    if dict(_candidates(det, pose)) != candidates:
        raise ValueError("워밍업 도중 변환 대상 층이 변경됐습니다.")
    result = dict(conv2d=0, linear=0, saved_bytes=0, by_module={})
    staged = []
    checks = defaultdict(list)
    for layer, area in candidates.items():
        if not observed.get(layer):
            continue
        saved = 0
        for name, param in layer.named_parameters(recurse=False):
            half = param.detach().half(memory_format=torch.preserve_format)
            checks[half.device].append(torch.isfinite(half).all())
            staged.append((layer, name, nn.Parameter(half, requires_grad=False)))
            saved += param.numel() * (param.element_size() - half.element_size())
        counts = result["by_module"].setdefault(area, dict(conv2d=0, linear=0, saved_bytes=0))
        for summary in (result, counts):
            summary[_KINDS[type(layer)]] += 1
            summary["saved_bytes"] += saved
    # 하나라도 범위를 벗어나면 원본을 유지한다. 장치별로 한 번만 동기화한다.
    for flags in checks.values():
        if not torch.stack(flags).all().item():
            raise ValueError("FP16 변환 후 유한하지 않은 가중치가 있습니다.")
    for layer, name, value in staged:
        setattr(layer, name, value)
    return result
