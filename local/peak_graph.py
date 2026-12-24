"""기존 관절 CUDA 그래프에서 멀리 떨어진 SimCC 후보의 영향도도 측정한다."""
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

_source = Path(__file__).resolve().parents[1] / "inference"
if _source.is_dir() and str(_source) not in sys.path:
    sys.path.insert(0, str(_source))
import simcc
from pose_graph import PoseGraph


KEYS = ("near_xy", "near_z", "mid_xy", "mid_z", "wide_xy", "wide_z")


def _competing(axis):
    # 음수 점수의 좌표는 compact에서 -1로 대체되므로 원래 축에서 최댓값을 찾는다.
    peak, primary = axis.max(dim=-1)
    bins = torch.arange(axis.shape[-1], dtype=torch.int32, device=axis.device)
    close = (bins - primary.int().unsqueeze(-1)).abs() < 12
    second, other = axis.masked_fill(close, -torch.inf).max(dim=-1)
    width = peak - axis.amin(dim=-1)
    contrast = (peak - second) / width.clamp_min(1e-6)
    contrast.masked_fill_(~torch.isfinite(width), torch.nan)
    return contrast, (primary - other).abs()


def signals(axes, impact):
    """각 사진의 축별 한 칸 거리를 적용해 (배치, 6) 순서의 px와 mm를 반환한다."""
    with torch.autocast("cuda", enabled=False):
        pairs = [_competing(axis) for axis in axes]
        contrast = torch.stack([pair[0] for pair in pairs], dim=-1)
        separation = torch.stack([pair[1] for pair in pairs], dim=-1) * impact[:, None, :]
        selected = torch.stack([contrast <= span for span in (.0025, .01, .04)], dim=1)
        x, y, z = (selected * separation[:, None]).unbind(dim=-1)
        result = torch.stack((torch.hypot(x, y).mean(-1), z.mean(-1)), dim=-1)
        # 그래프 안에서 호스트로 동기화하지 않고 비정상 분포를 표시한다.
        invalid = ~torch.isfinite(contrast).flatten(1).all(dim=1)
        return result.reshape(-1, len(KEYS)).masked_fill_(invalid[:, None], torch.nan)


class PeakGraph(PoseGraph):
    """기존 단일 스레드 관절 그래프에 배치별 환산 계수 입력을 추가한다."""

    def __init__(self, pose, allowed_batches, half):
        super().__init__(pose, allowed_batches, half)
        if not self.half or not self.compact_simcc:
            raise ValueError("FP16 및 SimCC 축약이 활성화된 관절 모델이 필요합니다.")
        self.forward = self._forward
        self._scales = {}
        self._values = None

    @contextmanager
    def collect(self):
        """관절 추론 한 배치의 측정값만 호출자에게 전달한다."""
        if self._values is not None:
            raise RuntimeError("측정 구간은 중첩할 수 없습니다.")
        values = {}
        self._values = values
        try:
            yield values
        except BaseException:
            values.clear()
            raise
        finally:
            self._values = None

    def _forward(self, pixels):
        axes = self.pose.head(self.pose.extract_feat(pixels))
        packed = simcc.compact(axes)
        stats = signals(axes, self._impact)
        # 좌표와 통계를 원래 자료형 그대로 한 번만 전송한다. 사진당 좌표 바이트 수는 8의 배수다.
        combined = torch.cat((packed.flatten().view(torch.uint8), stats.flatten().view(torch.uint8)))
        return packed, combined

    def _run(self, pixels):
        packed, combined = super()._run(pixels)
        if self._values is None:
            return (packed,)
        raw = combined.cpu()
        offset = packed.numel() * packed.element_size()
        stats = raw[offset:].view(torch.float64).reshape(-1, len(KEYS)).numpy()
        if not np.isfinite(stats).all():
            raise ValueError("관절 점수 분포가 유한하지 않습니다.")
        self._values.update({key: stats[:, i].copy() for i, key in enumerate(KEYS)})
        return (raw[:offset].view(packed.dtype).reshape(packed.shape),)

    @torch.no_grad()
    def __call__(self, pixels, data_samples):
        if self._values:
            raise RuntimeError("한 측정 구간에서는 관절 추론을 한 번만 호출하세요.")
        scales = np.stack([sample.input_scale for sample in data_samples])
        if scales.shape != (pixels.shape[0], 2) or not np.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError("각 사진의 관절 입력 폭과 높이가 필요합니다.")
        impact = torch.from_numpy(np.asarray(
            [[x / 576, y / 768, 2174.4869 / 288] for x, y in scales], dtype=np.float64))
        # 캡처에서 사용한 주소를 유지하되 재생할 때마다 현재 사진의 실제 환산 계수를 쓴다.
        key = (pixels.device, pixels.shape[0])
        target = self._scales.get(key)
        if target is None:
            target = torch.empty_like(impact, device=pixels.device)
            if pixels.is_cuda and pixels.shape[0] in self.allowed_batches:
                self._scales[key] = target
        self._impact = target.copy_(impact, non_blocking=True)
        try:
            return super().__call__(pixels, data_samples)
        finally:
            self._impact = None


def install(model):
    """direct FP16의 가중치 사전 변환이 끝나고 워밍업을 시작하기 전에 호출한다."""
    graph = model.pose_graph
    if (not model.direct or not model.half or not model.batch_pixels
            or not model.half_stats or not model.half_stats.get("saved_bytes")
            or not isinstance(graph, PoseGraph) or graph.pose is not model.pose):
        raise ValueError("가중치를 사전 변환한 direct FP16 관절 그래프가 필요합니다.")
    if graph.captured_batches or graph.failed_batches or any(graph.replays.values()):
        raise RuntimeError("워밍업 전에만 측정 그래프를 설치할 수 있습니다.")
    model.pose_graph = PeakGraph(model.pose, graph.allowed_batches, graph.half)
    return model.pose_graph
