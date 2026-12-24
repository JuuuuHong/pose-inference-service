"""맥 CPU에서 추론 경로와 좌표를 빠르게 검사한다. 제출 이미지도 이 파일의 JPEG 디코딩과 상자·좌표 복원을 쓴다."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.mobile_optimizer import optimize_for_mobile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
from batch_pixels import resize_batch


def decode_jpeg(raw):
    try:
        return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None


def detector_input(image):
    height, width = image.shape[:2]
    ratio = 640 / max(height, width)
    w, h = (max(1, int(v * ratio + .5)) for v in (width, height))
    resized = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(resized, 0, 640 - h, 0, 640 - w, cv2.BORDER_CONSTANT, value=(114,) * 3)
    return padded, np.array([width / w, height / h] * 2, dtype=np.float32)


def person_box(scores, distances, strides, inverse, shape, cfg, cell_ids=None, *, grid=(640, 640)):
    """클래스별 일반 NMS에서 최고 점수의 유효한 사람 박스만 필요하다."""
    height, width = shape[:2]
    fallback = np.array([0, 0, width, height], np.float32)
    candidates = []
    for level, (score, dist, stride) in enumerate(zip(scores, distances, strides, strict=True)):
        cells, labels = np.nonzero(score >= np.float32(cfg["threshold"]))
        if len(cells) == 0:
            continue
        values = score[cells, labels]
        limit = cfg["nms_pre"]
        if limit > 0 and len(cells) > limit:
            order = np.argsort(-values, kind="stable")[:limit]
            cells, labels, values = cells[order], labels[order], values[order]
        locations = cells if cell_ids is None else cell_ids[level][cells]
        y, x = np.divmod(locations, grid[1] // stride)
        points = np.column_stack((x, y)).astype(np.float32) * stride
        reg = dist[cells]
        boxes = np.concatenate((points - reg[:, :2], points + reg[:, 2:]), axis=1)
        boxes = np.clip(boxes, 0, np.array([grid[1], grid[0]] * 2, np.float32)) * inverse
        valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
        candidates.extend(zip(values[valid], labels[valid], boxes[valid]))

    # 더 높은 점수의 타 클래스가 전체 출력 상한을 채울 때만 중복 박스 수를 계산한다.
    candidates.sort(key=lambda item: -item[0])
    previous = []
    for _, label, box in candidates:
        if label == 0:
            return box
        if len(candidates) <= cfg["max_per_img"]:
            continue
        for other_label, other in previous:
            if label != other_label:
                continue
            wh = np.minimum(box[2:], other[2:]) - np.maximum(box[:2], other[:2])
            area = np.maximum(wh, 0).prod()
            union = (box[2:] - box[:2]).prod() + (other[2:] - other[:2]).prod() - area
            if area > cfg["iou"] * union:
                break
        else:
            previous.append((label, box))
            if len(previous) >= cfg["max_per_img"]:
                return fallback
    return fallback


def pose_input(image, box):
    center = (box[:2] + box[2:]) * .5
    w, h = (box[2:] - box[:2]) * 1.25
    scale = np.array([w, w / .75] if w > h * .75 else [h * .75, h], dtype=np.float32)
    # 회전 0도, 고정 종횡비인 TopdownAffine과 같은 세 기준점을 사용한다.
    left = center - np.array([scale[0] / 2, 0], np.float32)
    src = np.array([center, left, left + [0, center[0] - left[0]]], np.float32)
    dst = np.array([[144, 192], [0, 192], [0, 336]], np.float32)
    warped = cv2.warpAffine(image, cv2.getAffineTransform(src, dst), (288, 384))
    return cv2.cvtColor(warped, cv2.COLOR_BGR2RGB), center, scale


def decode_pose(axes, center, scale, shape, cfg):
    xyz = np.stack([a.argmax(axis=-1) for a in axes], axis=-1).astype(np.float32)
    xyz[np.minimum(axes[0].max(-1), axes[1].max(-1)) <= 0] = -1
    return restore_pose(xyz, center, scale, shape, cfg)


def restore_pose(indices, center, scale, shape, cfg):
    xyz = indices / cfg["split"]
    size = cfg["input_size"]
    xy = xyz[:, :2] / size[:2] * scale + center - .5 * scale
    depth = (xyz[:, 2:] / (size[2] / 2) - 1) * cfg["z_range"]
    depth = depth.astype(np.float64) + cfg["root_z"]
    # 공식 추정기가 카메라 중심에 쓰는 원본 배열의 높이, 너비 순서를 유지한다.
    camera = (xy - np.array(shape[:2]) / 2) / [1145.04940459, 1143.78109572] * depth
    coordinates = np.concatenate((camera, depth), axis=1)
    if xy.shape != (133, 2) or not np.isfinite(coordinates).all():
        raise ValueError("관절 좌표를 확인하세요.")
    return xy.round(2).tolist(), coordinates.round(5).tolist()


class NativeCPU:
    def __init__(self, packed=True):
        root = Path(__file__).parent / "results/native-graphs"
        self.cfg = json.loads((root / "config.json").read_text())
        if self.cfg["input_size"] != [288, 384, 288] or self.cfg["strides"] != [8, 16, 32]:
            raise ValueError("로컬 변환 설정과 모델 입력 크기가 다릅니다.")
        self.folded = self.cfg["folded"]
        cv2.setNumThreads(1)

        def load(name):
            net = torch.jit.load(str(root / f"{name}.pt"), map_location="cpu").eval()
            return optimize_for_mobile(net, backend="CPU") if packed else net

        self.det, self.pose = load("det"), load("pose")

    def warmup(self):
        self([np.zeros((480, 640, 3), dtype=np.uint8)])

    def boxes(self, outputs, images, inverse):
        scores, distances = outputs
        scores = [s.sigmoid().flatten(2).transpose(1, 2).numpy() for s in scores]
        distances = [d.flatten(2).transpose(1, 2).numpy() for d in distances]
        return [person_box(s, d, self.cfg["strides"], inv, image.shape, self.cfg)
                for image, s, d, inv in zip(images, zip(*scores), zip(*distances), inverse, strict=True)]

    def coordinates(self, axes, centers, scales, images):
        return [decode_pose(a, center, scale, im.shape, self.cfg)
                for a, center, scale, im in zip(zip(*(v.numpy() for v in axes)), centers, scales, images, strict=True)]

    @torch.inference_mode()
    def detect_people(self, images, mark=None):
        crops, shapes = resize_batch(images)
        inverse = np.asarray([[width / w, height / h] * 2 for height, width, h, w in shapes], np.float32)
        if mark:
            mark("det_prepare")
        outputs = self.det(torch.from_numpy(crops))
        del crops
        if mark:
            mark("det_forward")
        boxes = self.boxes(outputs, images, inverse)
        if mark:
            mark("pick_boxes")
        return list(zip(images, boxes, strict=True))

    @torch.inference_mode()
    def estimate_poses(self, detections, mark=None):
        images, boxes = zip(*detections, strict=True)
        inputs, centers, scales = zip(*(pose_input(im, box) for im, box in zip(images, boxes, strict=True)))
        if mark:
            mark("pose_prepare")
        axes = self.pose(torch.from_numpy(np.stack(inputs)))
        if mark:
            mark("pose_forward")
        predictions = self.coordinates(axes, centers, scales, images)
        if mark:
            mark("coordinates")
        return predictions

    def __call__(self, images, mark=None):
        return self.estimate_poses(self.detect_people(images, mark), mark)
