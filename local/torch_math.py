"""L4 전용 PyTorch FP32 모델에서 합성곱별로 TF32 허용 범위를 선택해 그래프에 담는다.

서버 기동 중 다른 추론을 시작하기 전에 전용 프로세스에서 prepare를 한 번 호출한다.
TF32 후보는 torch를 가져오기 전에 NVIDIA_TF32_OVERRIDE를 제거해야 한다.
그래프가 기억하는 것은 선택된 커널이다. TF32 허용 자체는 실제 커널 정밀도의 증명이 아니다.
"""
from collections import Counter, defaultdict
from contextlib import ExitStack
import os
from threading import Lock


_STAGES = ("det", "pose")
_BUILD = Lock()


def profiles():
    """엄격한 FP32 대조군은 헤드뿐 아니라 모든 합성곱에서 TF32를 금지한다."""
    return {name: dict(tf32=name != "math-tuned", benchmark_limit=3 if name == "math-tuned" else None)
            for name in ("math-spatial", "math-features", "math-late", "math-tuned")}


def _sizes(batches):
    sizes = tuple(batches)
    if (not 1 <= len(sizes) <= 6 or any(type(k) is not int for k in sizes)
            or sizes != tuple(range(1, len(sizes) + 1))):
        raise ValueError("최대 6장까지 1부터 모든 배치의 그래프가 필요합니다.")
    return sizes


def _environment(name):
    if name not in profiles():
        raise ValueError("알 수 없는 합성곱 정밀도 설정입니다.")
    config = profiles()[name]
    override = os.environ.get("NVIDIA_TF32_OVERRIDE")
    if (override not in ((None,) if config["tf32"] else (None, "0"))
            or os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") not in (None, "0")):
        raise ValueError("프로세스 기동 시 TF32 강제 설정을 확인하세요.")
    if config["benchmark_limit"] and os.environ.get("TORCH_CUDNN_V8_API_DISABLED") == "1":
        raise ValueError("후보 수 제한에는 cuDNN v8 탐색이 필요합니다.")
    return config, override


def _area(stage, path):
    root, _, tail = path.partition(".")
    if root in ("backbone", "neck"):
        if root == "backbone" and tail.partition(".")[0] == "stem":
            return "stem"
        return root
    if stage == "det" and root == "bbox_head":
        return "hidden" if tail.partition(".")[0] in ("cls_convs", "reg_convs") else "output"
    if stage == "pose" and root == "head":
        return "output"
    raise ValueError(f"범위를 판정할 수 없는 합성곱입니다. {stage}.{path}")


def _enabled(name, stage, area, spatial):
    # 최종 분류·회귀층과 관절 헤드의 값은 세 후보에서 모두 엄격한 FP32로 계산한다.
    if name == "math-tuned" or area == "output":
        return False
    if stage == "pose" or name == "math-features":
        return area in ("stem", "backbone", "neck")
    if name == "math-late":
        return area in ("neck", "hidden")
    return spatial and area != "stem"


def _track(forward, torch, stats, area, spatial, allow, coefficients):
    def checked(*args, **kwargs):
        backend = torch.backends.cudnn
        if backend.allow_tf32 or torch.backends.cuda.matmul.allow_tf32 or torch.is_autocast_enabled():
            raise RuntimeError("캡처 중 외부 정밀도 설정이 바뀌었습니다.")
        try:
            if allow:
                backend.allow_tf32 = True
            if backend.allow_tf32 is not allow:
                raise RuntimeError("합성곱의 TF32 허용 설정을 확인하지 못했습니다.")
            result = forward(*args, **kwargs)
            # 세 차례의 예열은 제외하고 그래프에 실제 등록되는 연산만 센다.
            if torch.cuda.is_current_stream_capturing():
                if result.dtype != torch.float32 or not result.is_cuda or result.ndim != 4:
                    raise RuntimeError("캡처한 합성곱 출력이 CUDA FP32 4차원 텐서가 아닙니다.")
                n, _, h, w = result.shape
                row = stats[n].setdefault(f"{area}/{'3x3' if spatial else 'other'}",
                                          dict(calls=0, mac_per_image=0, tf32_allowed=allow))
                row["calls"] += 1
                row["mac_per_image"] += h * w * coefficients
            return result
        finally:
            if allow:
                backend.allow_tf32 = False
    return checked


def _restore_forward(module, original):
    if original is None:
        del module.forward
    else:
        module.forward = original


def _instrument(stack, name, torch, model):
    stats = {stage: defaultdict(dict) for stage in _STAGES}
    seen = {}
    for stage in _STAGES:
        network = getattr(model, stage)
        for path, layer in network.named_modules(remove_duplicate=False):
            if not isinstance(layer, torch.nn.Conv2d):
                continue
            weight = layer.weight
            if (layer.training or not weight.is_cuda or weight.dtype != torch.float32
                    or not weight.is_contiguous(memory_format=torch.channels_last)):
                raise ValueError("평가 모드의 CUDA channels_last FP32 가중치가 필요합니다.")
            area = _area(stage, path)
            spatial = layer.kernel_size == (3, 3) and layer.stride == (1, 1)
            # RTMDet 헤드에서 같은 층을 여러 해상도에 호출하면 한 번만 감싼다.
            if id(layer) in seen:
                if seen[id(layer)] != (stage, area):
                    raise ValueError("정밀도 범위를 넘어서 합성곱을 공유할 수 없습니다.")
                continue
            seen[id(layer)] = stage, area
            stack.callback(_restore_forward, layer, vars(layer).get("forward"))
            layer.forward = _track(layer.forward, torch, stats[stage], area, spatial,
                                   _enabled(name, stage, area, spatial), weight.numel())
    return stats


def _check_stats(name, stages):
    if set(stages) != set(_STAGES):
        raise ValueError("검출·관절 합성곱 기록 누락")
    for stage, rows in stages.items():
        areas = set()
        for key, row in rows.items():
            area, _, kind = key.partition("/")
            areas.add(area)
            if (area not in ("stem", "backbone", "neck", "hidden", "output")
                    or stage == "pose" and area == "hidden" or kind not in ("3x3", "other")
                    or row["tf32_allowed"] is not _enabled(name, stage, area, kind == "3x3")
                    or any(type(row[k]) is not int or row[k] <= 0 for k in ("calls", "mac_per_image"))):
                raise ValueError("합성곱별 정밀도 또는 호출 기록이 다릅니다.")
        required = {"backbone", "output"}
        if stage == "det":
            required.update(("neck", "hidden"))
        if not required <= areas or any(r["tf32_allowed"] for r in rows.values()) != profiles()[name]["tf32"]:
            raise ValueError("캡처한 합성곱 범위가 불완전합니다.")


def _require_graph(*args, **kwargs):
    raise RuntimeError("캡처된 배치와 같은 장치·스트림·입력 형식이 필요합니다.")


def _check_graph(graph, batches):
    if (graph.captured_batches != batches or graph.failed_batches or set(graph.replays) != set(batches)
            or any(type(n) is not int or n < 1 for n in graph.replays.values())):
        raise RuntimeError("모든 크기의 CUDA 그래프 캡처와 재실행을 확인하세요.")


class Captured:
    """요청 간에는 모델과 고정 그래프, 집계만 유지한다. 실행은 단일 GPU 작업자에 한정한다."""

    batch_pixels = True

    def __init__(self, model, batches):
        self._model, self._batches = model, batches
        self._graphs = dict(det=model.det_graph, pose=model.pose_graph)
        self._lock = Lock()
        for graph in self._graphs.values():
            # 뜻하지 않게 다른 스트림이나 배치로 일반 추론하게 되면 기록을 폐기한다.
            graph.forward = _require_graph
        self.reset_counters()

    def __call__(self, images, mark=None, *, prepared=None):
        if len(images) not in self._batches:
            raise ValueError("캡처되지 않은 배치 크기입니다.")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("동시에 그래프를 재실행할 수 없습니다.")
        try:
            results = self._model(images, mark, prepared=prepared)
            if len(results) != len(images):
                raise RuntimeError("관절 결과 개수를 확인하세요.")
            self._counts[len(images)] += 1
            return results
        finally:
            self._lock.release()

    def reset_counters(self):
        with self._lock:
            for graph in self._graphs.values():
                _check_graph(graph, self._batches)
            self._initial = {stage: dict(g.replays) for stage, g in self._graphs.items()}
            self._counts = Counter()

    def execution(self, sizes):
        with self._lock:
            sizes = tuple(sizes)
            if not sizes or self._counts != Counter(sizes):
                raise ValueError("요청한 배치와 완료한 배치가 다릅니다.")
            replay = {}
            for stage, graph in self._graphs.items():
                _check_graph(graph, self._batches)
                replay[stage] = {str(k): v - self._initial[stage][k] for k, v in graph.replays.items()}
            data = dict(images=sum(sizes), batches={str(k): v for k, v in self._counts.items()},
                        graph_replays=replay)
            _check_execution(data, sizes, self._batches)
            return data


def _check_execution(data, sizes, batches):
    if (not sizes or any(type(n) is not int or n not in batches for n in sizes)
            or type(data["images"]) is not int or data["images"] != sum(sizes)):
        raise ValueError("측정 배치 또는 처리 사진 수가 다릅니다.")
    counts = Counter(sizes)
    expected = {str(k): counts[k] for k in batches}
    groups = data["graph_replays"]
    if (data["batches"] != {k: v for k, v in expected.items() if v}
            or set(groups) != set(_STAGES) or any(g != expected for g in groups.values())
            or any(type(v) is not int for r in (data["batches"], *groups.values()) for v in r.values())):
        raise ValueError("검출·관절 그래프 재생 수와 배치 수가 다릅니다.")


def check_evidence(name, placement, execution, sizes, *, batches=(1, 2, 3, 4)):
    """GPU 없는 로컬에서도 계획과 헤드 정밀도, 두 그래프의 실제 재생 횟수를 대조한다."""
    batches = _sizes(batches)
    cfg = profiles()[name]
    if (placement["profile"] != name or placement["tf32"] is not cfg["tf32"]
            or placement["tf32_override"] not in ((None,) if cfg["tf32"] else (None, "0"))
            or placement["matmul_tf32"] is not False or placement["dtype"] != "float32"
            or placement["channels_last"] is not True or placement["benchmark_limit"] != cfg["benchmark_limit"]
            or placement["captured_batches"] != list(batches)
            or any(type(n) is not int for n in placement["captured_batches"])
            or type(placement["folded"]) is not int or placement["folded"] <= 0):
        raise ValueError("PyTorch 모델의 캡처 조건을 확인하세요.")
    _check_stats(name, placement["conv"])
    _check_execution(execution, tuple(sizes), batches)


def _build(torch, factory, name, batches):
    cfg, override = _environment(name)
    backend, matmul = torch.backends.cudnn, torch.backends.cuda.matmul
    if (not torch.cuda.is_available() or not backend.is_available() or not backend.enabled
            or torch.cuda.get_device_capability(0)[0] < 8 or torch.is_autocast_enabled()):
        raise RuntimeError("자동 형 변환을 끈 CUDA·cuDNN 환경이 필요합니다.")
    with ExitStack() as stack:
        # 모델 생성자가 바꾸는 전역 값까지 보존한다. 추론 스레드가 뜨기 전에만 실행한다.
        for obj, key in ((backend, "benchmark"), (backend, "allow_tf32"), (matmul, "allow_tf32")):
            stack.callback(setattr, obj, key, getattr(obj, key))
        model = factory("cuda:0", "fp32", "direct", batch_pixels=True,
                        graph_batches=batches, pose_graph_batches=batches)
        if (model.half or not model.direct or not model.batch_pixels or model.folded <= 0
                or backend.allow_tf32 or matmul.allow_tf32 or backend.benchmark):
            raise ValueError("기준 direct FP32 모델 설정이 다릅니다.")
        if cfg["benchmark_limit"]:
            if getattr(backend, "benchmark_limit", None) is None:
                raise RuntimeError("현재 cuDNN 빌드에서 탐색 횟수를 제한할 수 없습니다.")
            stack.callback(setattr, backend, "benchmark_limit", backend.benchmark_limit)
            backend.benchmark_limit = cfg["benchmark_limit"]
            backend.benchmark = True
            if not backend.benchmark or backend.benchmark_limit != cfg["benchmark_limit"]:
                raise RuntimeError("cuDNN 탐색 제한이 적용되지 않았습니다.")
        stats = _instrument(stack, name, torch, model)
        model.warmup(batches)
        torch.cuda.synchronize()
        conv = {}
        for stage, recorded in stats.items():
            _check_graph(getattr(model, stage + "_graph"), batches)
            if set(recorded) != set(batches) or any(r != recorded[1] for r in recorded.values()):
                raise RuntimeError("배치 크기에 따라 캡처된 합성곱 경로가 다릅니다.")
            conv[stage] = recorded[1]
        _check_stats(name, conv)
    placement = dict(profile=name, **cfg, tf32_override=override, matmul_tf32=False,
                     folded=model.folded, dtype="float32", channels_last=True, captured_batches=list(batches),
                     conv=conv)
    return Captured(model, batches), placement


def prepare(name, batches=(1, 2, 3, 4)):
    """기동 전 별도 프로세스에서 호출한다. 모델 두 개의 예열 및 그래프 검사가 끝나야 반환한다."""
    batches = _sizes(batches)
    _environment(name)
    from model import Model
    import torch
    with _BUILD:
        return _build(torch, Model, name, batches)
