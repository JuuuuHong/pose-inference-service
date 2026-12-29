"""FP16으로 구한 관절 좌표가 FP32 결과와 허용 오차 넘게 달라질 확률을 사진마다 추정한다.

가려지거나 잘린 관절은 SimCC 축에 점수가 거의 같은 후보가 멀리 떨어져 둘 이상 생긴다. 정밀도에서 오는 작은
수치 차이로 최고 후보가 바뀌면 그 관절이 수백 px 옮겨 가고, 그런 관절이 몇 개 겹치면 133개 평균 거리가
허용 오차(2D 3.5px, 3D 25mm)를 넘는다. 여기서는 「먼 둘째 후보와의 점수 차」별 뒤집힘 확률을 실측으로
보정해 두고, 사진별 평균 이동량의 기대값과 분산에서 허용 오차를 넘을 확률을 구한다.

보정값은 FP16 답을 COCO 사람 사진 5,500장에서 FP32 답과 대조해 구했다. FP16 계산에서 반올림하는 곳을 바꾸면 다시
구해 봐야 한다. cuDNN 합성곱에서 구한 값인데, 합성곱을 직접 만든 커널로 바꾼 뒤 다시 구해도 구간마다 거의 같아(0.45·
0.38·0.32·0.20·0.11·0.042·0.016·0.0075·0.0034·0.0025·0.0021·0.0003) 그대로 쓴다. 사진 이름, 순서, 정답은 쓰지 않는다.
"""
from math import erf, sqrt

import numpy as np

FAR = 20                      # 최고점에서 이 칸 수보다 멀리 떨어진 봉우리만 후보로 본다
BINS = (576, 768, 576)        # x, y, z 축의 칸 수
# 「먼 둘째 후보와의 점수 차」 구간과 그 구간에서 실측한 뒤집힘 확률
EDGES = np.array([0, .0001, .0002, .0005, .001, .002, .005, .01, .02, .05, .1, .2])
FLIP = np.array([.45, .42, .34, .20, .12, .048, .019, .0071, .0031, .0025, .0023, .0003])
TOLERANCE = (3.5, 25.)        # 2D px, 3D mm
# 뒤집힘이 없어도 생기는 평소 차이와 그 흔들림(px, mm)
BASE = (.05, .5)
SPREAD = (.3, 2.)
FOCAL = (1145.04940459, 1143.78109572)


def candidates(torch, fields):
    """관절·축마다 [먼 둘째 후보와의 점수 차, 그 후보까지의 칸 수, 최고점 칸]을 (배치, 133, 3, 3)으로 돌려준다.

    fields는 관절 모델의 원시 출력 x·y·z다. 먼 후보가 없으면 점수 차는 무한대, 칸 수는 0이다. 세 축을 한 텐서에
    나란히 놓고 한 번에 구한다. 짧은 축의 남는 칸은 음의 무한대로 채운다. 그 칸은 왼쪽 값보다 클 수 없어 후보가
    되지 않고, 축의 마지막 칸은 오른쪽이 음의 무한대라 봉우리의 오른쪽 조건을 항상 만족한다.
    """
    if len(fields) != 3 or any(a.ndim != 3 or a.shape[1] != 133 or a.shape[2] != size
                               for a, size in zip(fields, BINS, strict=True)):
        raise ValueError("관절 모델의 x·y·z 출력이 필요합니다.")
    wide = max(BINS)
    grid = fields[0].new_full((len(fields[0]), 133, 3, wide), -torch.inf)
    for index, axis in enumerate(fields):
        grid[:, :, index, :axis.shape[-1]] = axis
    best, first = grid.max(dim=-1)
    left = torch.cat((grid[..., :1] - 1, grid[..., :-1]), dim=-1)
    right = torch.cat((grid[..., 1:], grid[..., -1:] - 1), dim=-1)
    offset = (torch.arange(wide, device=grid.device) - first[..., None]).abs()
    rival = (grid > left) & (grid >= right) & (offset > FAR)
    other, second = grid.masked_fill(~rival, -torch.inf).max(dim=-1)
    found = torch.isfinite(other)
    gap = torch.where(found, best - other, torch.inf)
    distance = torch.where(found, (first - second).abs(), 0)
    return torch.stack((gap.float(), distance.float(), first.float()), dim=-1)


def crop_sizes(boxes):
    """사람 상자에서 관절 입력으로 잘라 낸 영역의 너비와 높이(원본 px). 입력 준비와 같은 식이다."""
    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.ndim != 2 or boxes.shape[1] != 4 or not np.isfinite(boxes).all() or (boxes[:, 2:] <= boxes[:, :2]).any():
        raise ValueError("유효한 사람 상자가 필요합니다.")
    wide = (boxes[:, 2:] - boxes[:, :2]) * 1.25
    flat = wide[:, 0] > wide[:, 1] * .75
    return np.where(flat, wide[:, 0], wide[:, 1] * .75), np.where(flat, wide[:, 0] / .75, wide[:, 1])


def _moments(values, weights):
    mean = sum(v * w for v, w in zip(values, weights))
    return mean, sum(v * v * w for v, w in zip(values, weights)) - mean * mean


def _exceeds(limit, mean, variance, spread):
    z = (limit - mean) / np.sqrt(variance + spread * spread)
    return np.array([.5 * (1 - erf(v / sqrt(2))) for v in z])


def wrong_probability(found, boxes, cfg):
    """candidates의 결과와 그 배치의 사람 상자로 사진별 확률을 돌려준다. cfg는 모델 설정(z_range, root_z)이다."""
    found = np.asarray(found, dtype=np.float64)
    if found.ndim != 4 or found.shape[1:] != (133, 3, 3) or np.isnan(found).any() or (found[..., :2] < 0).any():
        raise ValueError("관절 후보 요약의 형식이 다릅니다.")
    width, height = crop_sizes(boxes)
    if len(width) != len(found):
        raise ValueError("사진 수와 상자 수가 다릅니다.")
    gap, distance, first = found[..., 0], found[..., 1], found[..., 2]
    chance = np.where(np.isfinite(gap), FLIP[np.clip(np.digitize(gap, EDGES) - 1, 0, len(FLIP) - 1)], 0.)
    px, py, pz = chance[..., 0], chance[..., 1], chance[..., 2]
    dx = distance[..., 0] * width[:, None] / BINS[0]
    dy = distance[..., 1] * height[:, None] / BINS[1]
    dz = distance[..., 2] * cfg["z_range"] / (BINS[2] / 2)
    # 2D: 한 관절의 이동 거리는 x·y가 각각 뒤집히는 네 경우로 나뉜다.
    mean, variance = _moments((0 * dx, dx, dy, np.hypot(dx, dy)),
                              ((1 - px) * (1 - py), px * (1 - py), (1 - px) * py, px * py))
    flat = _exceeds(TOLERANCE[0] - BASE[0], mean.sum(axis=1) / 133, variance.sum(axis=1) / 133 ** 2, SPREAD[0])
    # 3D: 평면 이동은 그 관절의 깊이와 초점 거리로 환산하고 깊이 이동을 더한다.
    depth = (first[..., 2] / (BINS[2] / 2) - 1) * cfg["z_range"] + cfg["root_z"]
    ax, ay = dx * depth / FOCAL[0], dy * depth / FOCAL[1]
    values, weights = [], []
    for bx in (0, 1):
        for by in (0, 1):
            for bz in (0, 1):
                values.append(np.sqrt((bx * ax) ** 2 + (by * ay) ** 2 + (bz * dz) ** 2))
                weights.append((px if bx else 1 - px) * (py if by else 1 - py) * (pz if bz else 1 - pz))
    mean, variance = _moments(values, weights)
    solid = _exceeds(TOLERANCE[1] - BASE[1], mean.sum(axis=1) / 133 * 1000, variance.sum(axis=1) / 133 ** 2 * 1e6,
                     SPREAD[1])
    return np.maximum(flat, solid)
