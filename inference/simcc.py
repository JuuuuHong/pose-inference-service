"""RTMW3D-x 추론용 SimCC 축약. 사진별 좌표계 복원은 기존 모델에 맡긴다."""
from types import MethodType

import numpy as np
import torch


_SIZE = (288, 384, 288)
_SPLIT = 2
_JOINTS = 133


@torch.no_grad()
def compact(batch_outputs):
    """입력 장치에서 관절마다 x, y, z 인덱스와 신뢰도만 남긴다."""
    x, y, z = batch_outputs
    if x.ndim != 3 or x.shape[0] == 0 or x.dtype not in (torch.float16, torch.float32):
        raise ValueError("비어 있지 않은 FP16 또는 FP32 SimCC 배치가 필요합니다.")
    for axis, size in zip(batch_outputs, _SIZE, strict=True):
        if (axis.shape != (x.shape[0], _JOINTS, size * _SPLIT)
                or axis.device != x.device or axis.dtype != x.dtype):
            raise ValueError("SimCC 축의 모양, 자료형 또는 장치가 다릅니다.")

    # max와 argmax 모두 동점일 때 첫 칸을 고른다. z 점수는 공식 신뢰도에 쓰이지 않는다.
    vx, ix = x.max(dim=-1)
    vy, iy = y.max(dim=-1)
    iz = z.argmax(dim=-1)
    scores = torch.where(vx > vy, vy, vx)
    # 최대 인덱스 767까지는 FP16으로도 정수 손실이 없다.
    packed = torch.stack((ix, iy, iz, scores), dim=-1)
    packed[..., :3].masked_fill_((scores <= 0).unsqueeze(-1), -1)
    return packed


def decode_compact(head, packed):
    """GPU 그래프 밖에서 축약된 한 배치를 전송하고 원래 좌표 단위를 복원한다."""
    from mmengine.structures import InstanceData

    # 배치 전체를 한 번만 전송한다. 이후 연산 순서와 좌표 자료형은 SimCC3DLabel과 맞춘다.
    packed = packed.cpu().numpy()
    simcc = packed[..., :3].astype(np.float32)
    simcc /= head.decoder.simcc_split_ratio
    points = simcc.copy()
    points[..., 2] = (simcc[..., 2] / (head.decoder.input_size[2] / 2) - 1) * head.decoder.z_range
    scores = packed[..., 3].copy()
    # 각 사진에는 인스턴스 하나가 있으므로 첫 차원을 남긴다.
    return [InstanceData(keypoints=points[i:i + 1], keypoints_simcc=simcc[i:i + 1],
                         keypoint_scores=scores[i:i + 1]) for i in range(len(points))]


def _decode(head, batch_outputs):
    return decode_compact(head, compact(batch_outputs))


def is_installed(head):
    """현재 헤드에 직접 설치한 디코더만 축약 전후의 연산으로 분리할 수 있다."""
    decode = getattr(head, "decode", None)
    return isinstance(decode, MethodType) and decode.__func__ is _decode and decode.__self__ is head


def install(head):
    """공식 추론 설정과 호환될 때에만 해당 헤드의 디코더를 교체한다."""
    decoder = getattr(head, "decoder", None)
    if (type(head).__name__ != "RTMW3DHead" or type(decoder).__name__ != "SimCC3DLabel"
            or decoder.use_dark or head.out_channels != _JOINTS
            or tuple(head.input_size) != _SIZE or tuple(decoder.input_size) != _SIZE
            or head.simcc_split_ratio != _SPLIT or decoder.simcc_split_ratio != _SPLIT):
        raise ValueError("공식 RTMW3D-x의 DARK 비활성 SimCC 설정을 확인하세요.")
    head.decode = MethodType(_decode, head)
