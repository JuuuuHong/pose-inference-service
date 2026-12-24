"""클래스별 NMS에서 반드시 남는 사람 박스만 한 번에 선택한다."""
from types import SimpleNamespace

import numpy as np
import torch


def check_head(head, threshold):
    cfg = head.test_cfg
    if (type(head).__name__ != "RTMDetSepBNHead" or not head.use_sigmoid_cls
            or getattr(head.loss_cls, "custom_cls_channels", False)
            or type(head.bbox_coder).__name__ != "DistancePointBBoxCoder"
            or not head.bbox_coder.clip_border or head.prior_generator.offset != 0
            or cfg.nms.type != "nms" or cfg.nms.get("class_agnostic", False)
            or cfg.min_bbox_size != 0 or threshold != .3
            or np.float32(cfg.score_thr) != np.float32(.001)
            or min(cfg.nms_pre, cfg.max_per_img) <= 0):
        raise ValueError("직접 선택은 기준 RTMDet-x 필터 설정에서만 지원합니다.")


def candidate_tensor(outputs, *, ranked=False):
    """장치 안에서만 실행한다. 정적 형상의 결과는 CUDA 그래프에 함께 담을 수 있다."""
    scores, distances = outputs
    people = torch.cat([s[:, 0].flatten(1) for s in scores], dim=1)
    top, indices = people.topk(2, dim=1)
    # sigmoid(-1)은 약 0.269다. 순위 상계를 좁힐 때도 최고 사람과 로짓 차 1 안의
    # 다른 클래스 및 FP32 sigmoid가 포화될 수 있는 영역을 넉넉히 포함한다.
    cutoff = (top[:, 0]-1).clamp(-1., 8.).reshape(-1, 1, 1, 1) if ranked else -1
    counts = sum((s >= cutoff).sum((1, 2, 3), dtype=torch.int32) for s in scores)
    winner = indices[:, :1]
    offsets = torch.cat([d.flatten(2) for d in distances], dim=2)
    edges = offsets.gather(2, winner[:, None].expand(-1, 4, -1)).squeeze(2)
    return torch.cat((top.sigmoid(), winner.float(), counts[:, None].float(), edges), dim=1)


def candidates(outputs, *, ranked=False):
    return candidate_tensor(outputs, ranked=ranked).cpu().numpy()


def decode(row, grids, meta, limit):
    first, second, index, count = row[:4]
    if not np.isfinite(row).all() or abs(float(first) - .3) < 1e-5:
        return None
    if first < .3:
        h, w = meta["ori_shape"][:2]
        return np.array([0, 0, w, h], np.float32)
    # 거의 같은 점수의 후보, 결과 수 제한, 가장자리에서 사라진 박스는 원래 후처리에 맡긴다.
    if first - second < 1e-5 or count > limit:
        return None
    index = int(index)
    for h, w, (sx, sy) in grids:
        if index < h * w:
            break
        index -= h * w
    else:
        raise ValueError("검출 격자 범위를 벗어났습니다.")
    y, x = divmod(index, w)
    point = np.array([x * sx, y * sy], np.float32)
    box = np.concatenate((point - row[4:6], point + row[6:8]))
    height, width = meta["img_shape"][:2]
    # check_head가 clip_border를 확인했다. 점수가 단독 1위이고 잘라도 넓이가 남으면
    # 같은 클래스의 낮은 점수 상자가 이 후보를 지울 수 없다.
    np.clip(box, 0, np.asarray([width, height, width, height], np.float32), out=box)
    box *= np.array([1 / s for s in meta["scale_factor"]] * 2, np.float32)
    return box if (box[2:] > box[:2]).all() else None


def predict(head, outputs, metas, pick_boxes, *, summary=None, return_scores=False):
    scores, distances = outputs
    if any(s.dtype != torch.float32 or d.dtype != torch.float32 or d.shape[1] != 4
           or s.shape[1] != head.cls_out_channels for s, d in zip(scores, distances, strict=True)):
        raise ValueError("기준 FP32 검출 출력이 필요합니다.")
    grids = [(s.shape[2], s.shape[3], stride)
             for s, stride in zip(scores, head.prior_generator.strides, strict=True)]
    limit = min(head.test_cfg.nms_pre, head.test_cfg.max_per_img)
    # 재생 전에 CPU 전송을 넣지 않는다. 같은 배치의 원시 출력은 복구가 끝날 때까지 살아 있다.
    if summary is not None and (summary.shape != (len(metas), 8) or summary.dtype != torch.float32
                                or summary.device != scores[0].device):
        raise ValueError("검출 그래프의 요약 크기, 자료형 또는 장치가 다릅니다.")
    rows = candidates(outputs) if summary is None else summary.cpu().numpy()
    boxes = [decode(row, grids, meta, limit) for row, meta in zip(rows, metas, strict=True)]
    for i, box in enumerate(boxes):
        if box is not None:
            continue
        # 이미 계산한 특징으로 불확실한 사진에만 원본 검출 후처리를 적용한다.
        sub = [[t[i:i + 1] for t in tensors] for tensors in outputs]
        pred, = head.predict_by_feat(*sub, batch_img_metas=[metas[i]], rescale=True)
        boxes[i], = pick_boxes([SimpleNamespace(pred_instances=pred)], [metas[i]["ori_shape"][:2]])
    # 현재 요청의 검출 신뢰도만 분리한다. 다음 그래프 재생이 원본 출력을 덮어쓸 수 있다.
    return (boxes, rows[:, :2].copy()) if return_scores else boxes
