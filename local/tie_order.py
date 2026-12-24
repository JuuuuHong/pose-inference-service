"""RTMDet-x 동점 검증용 CPU 후처리다. 세 레벨 모두 축약 전의 로짓·거리가 필요하다.

MMDetection 3.3.0, MMCV 2.1.0의 기준 설정을 전제로 한다. 동일 입력에서도 PyTorch
정렬 구현에 따라 순서가 바뀔 수 있다. 비교와 복원은 같은 CPU 빌드에서 수행한다.
"""
import numpy as np
import torch


STRIDES = (8, 16, 32)
SIDES = tuple(640 // stride for stride in STRIDES)


def unpack_dense(raw):
    """사진 한 장의 ONNX 원시 출력 [84, 8400]을 복사하지 않고 여섯 텐서로 해석한다."""
    if isinstance(raw, np.ndarray):
        raw = torch.from_numpy(raw)
    if raw.shape != (84, 8400) or raw.dtype != torch.float32 or raw.device.type != "cpu":
        raise ValueError("CPU의 FP32 전체 검출 출력 한 장이 필요합니다.")
    levels = raw.split([side * side for side in SIDES], dim=1)
    return tuple([level[c].reshape(1, -1, side, side) for level, side in zip(levels, SIDES, strict=True)]
                 for c in (slice(0, 80), slice(80, 84)))


def _level(logits, distances, side, stride):
    for values, channels in ((logits, 80), (distances, 4)):
        if (values.shape != (1, channels, side, side) or values.dtype != torch.float32
                or values.device.type != "cpu" or not np.isfinite(values.detach().numpy()).all()):
            raise ValueError("유한한 CPU FP32 검출 출력 한 장이 필요합니다.")
    scores = logits[0].permute(1, 2, 0).reshape(-1, 80).sigmoid()
    mask = scores > .001
    # 사람 점수가 낮더라도 같은 정렬에 들어온 타 클래스 후보 전부가 동점 순서에 영향을 준다.
    ordered, indices = scores[mask].sort(descending=True)
    cells, labels = mask.nonzero()[indices[:30000]].unbind(1)
    x = (cells % side).float() * stride
    y = (cells // side).float() * stride
    points = torch.stack((x, y), dim=1)
    d = distances[0].permute(1, 2, 0).reshape(-1, 4)[cells]
    boxes = torch.cat((points - d[:, :2], points + d[:, 2:]), dim=1).clamp_(0, 640)
    return ordered[:30000], labels, boxes


def _nms(scores, boxes, limit=None):
    # MMCV CPU는 점수를 다시 정렬한다. 동점 때문에 안정 정렬이나 먼저 정렬된 인덱스로 바꿀 수 없다.
    order = scores.sort(descending=True).indices.numpy()
    b = boxes.numpy()[order]
    areas = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    remaining = np.ones(len(order), dtype=bool)
    accepted = []
    for i in range(len(order)):
        if not remaining[i]:
            continue
        accepted.append(order[i])
        if limit is not None and len(accepted) == limit:
            break
        tail = b[i + 1:]
        w = np.minimum(b[i, 2], tail[:, 2]) - np.maximum(b[i, 0], tail[:, 0])
        h = np.minimum(b[i, 3], tail[:, 3]) - np.maximum(b[i, 1], tail[:, 1])
        # 겹치지 않는 상자는 면적 계산을 건너뛴다. 오프셋 반올림으로 면적이 0이면 억제하지 않는다.
        later = remaining[i + 1:]
        overlap = (w > 0) & (h > 0) & later
        if overlap.any():
            inter = w[overlap] * h[overlap]
            ratio = inter / (areas[i] + areas[i + 1:][overlap] - inter)
            later[overlap] = ~(ratio > np.float32(.65))
    return torch.tensor(accepted, dtype=torch.int64)


def _batched_nms(scores, labels, boxes):
    if not len(scores):
        return labels
    # 같은 클래스의 박스도 FP32 오프셋으로 IoU가 바뀔 수 있어 같은 좌표를 만든다.
    shifted = boxes + (labels.to(boxes) * (boxes.max() + 1))[:, None]
    if len(scores) < 10000:
        return _nms(scores, shifted, 300)
    # 1만 개 이상은 클래스별로 NMS하고 원래 순서에서 살아남은 후보를 다시 정렬한다.
    alive = torch.zeros_like(scores, dtype=torch.bool)
    for label in labels.unique():
        sample = (labels == label).nonzero().flatten()
        alive[sample[_nms(scores[sample], shifted[sample])]] = True
    survivors = alive.nonzero().flatten()
    return survivors[scores[survivors].sort(descending=True).indices[:300]]


def _candidates(logits, distances, scale_factor):
    """레벨별 정렬과 유효성 필터까지는 전체 복원과 사람 한 명의 복원이 같다."""
    factors = np.asarray(scale_factor, np.float64)
    if (len(logits) != 3 or len(distances) != 3 or factors.shape != (2,)
            or not np.isfinite(factors).all() or min(factors) <= 0):
        raise ValueError("검출기 3개 레벨과 양의 배율 두 개가 필요합니다.")
    levels = [_level(*args) for args in zip(logits, distances, SIDES, STRIDES, strict=True)]
    scores, labels, boxes = (torch.cat(group) for group in zip(*levels, strict=True))
    boxes *= boxes.new_tensor([1 / s for s in factors] * 2)
    valid = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
    return scores[valid], labels[valid], boxes[valid]


@torch.inference_mode()
def detections(logits, distances, scale_factor=(1., 1.)):
    """640 정사각 패딩과 원본 대비 가로·세로 배율을 사용해 정렬된 점수·라벨·상자를 반환한다."""
    scores, labels, boxes = _candidates(logits, distances, scale_factor)
    keep = _batched_nms(scores, labels, boxes)
    return scores[keep], labels[keep], boxes[keep]


def _first_alive(scores, labels, boxes):
    """전체 NMS를 해도 최고점 사람의 순위가 변하지 않을 때만 인덱스를 돌려준다."""
    people = (labels == 0).nonzero().flatten()
    if not len(people):
        return -1
    top = scores[people].max()
    if top < .3:
        return -1
    # 클래스 오프셋에서 1픽셀 경계를 표현할 수 없는 비정상적인 배율은 전체 연산에 맡긴다.
    if not torch.isfinite(boxes).all() or boxes.max() >= 2**23:
        return None
    if len(scores) < 10000:
        # MMCV가 재정렬한 순서 그대로다. 다른 클래스는 첫 사람을 억제할 수 없다.
        order = scores.sort(descending=True).indices[:300]
        first = order[labels[order] == 0]
        return int(first[0]) if len(first) else None
    # 분할된 NMS는 각 클래스의 동점 순서를 먼저 결정한 뒤 생존자만 다시 정렬한다.
    # 첫 사람보다 점수가 높거나 같은 후보가 300개 이하면 생존한 최고점은 잘리지 않는다.
    if int((scores >= top).sum()) > 300:
        return None
    values = scores[people]
    ties = people[values == top]
    if len(ties) == 1:
        return int(ties[0])
    first = int(people[values.sort(descending=True).indices[0]])
    # 0번 클래스는 좌표 오프셋이 없다. 원래의 FP32 연산 순서와 엄격한 임계치를 유지한다.
    b = boxes[ties[ties != first]].numpy()
    a = boxes[first].numpy()
    wh = np.minimum(a[2:], b[:, 2:]) - np.maximum(a[:2], b[:, :2])
    if not (wh > 0).all():
        return None
    area = (a[2] - a[0]) * (a[3] - a[1])
    others = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    intersection = wh[:, 0] * wh[:, 1]
    if (intersection / (area + others - intersection) > np.float32(.65)).all():
        return first
    # 서로 다른 최고점 상자가 둘 이상 살아남으면 전체 정렬에서 순서가 바뀔 수 있다.
    return None


@torch.inference_mode()
def person_box(logits, distances, shape=(640, 640), scale_factor=(1., 1.)):
    """공식 CPU의 같은 PyTorch 정렬 구현을 전제로 한다. GPU의 동점 순서는 다를 수 있다."""
    scores, labels, boxes = _candidates(logits, distances, scale_factor)
    index = _first_alive(scores, labels, boxes)
    if index is None:
        keep = _batched_nms(scores, labels, boxes)
        people = keep[(labels[keep] == 0) & (scores[keep] >= .3)]
        index = int(people[0]) if len(people) else -1
    if index < 0:
        h, w = shape[:2]
        return np.array([0, 0, w, h], np.float32)
    return boxes[index].numpy().copy()
