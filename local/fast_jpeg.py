"""OpenCV 디코딩은 그대로 두고 검출·관절 입력을 전송용 호스트 메모리에 직접 쓴다.

direct_trt.prepare 또는 onnx_bench.prepare로 생성한 동적 모델에만 선택적으로 적용한다.
기존 decode_jpeg와 함께 model = PinnedInputs(model, maximum=4)로 사용한다.
"""
from threading import Lock

import cv2
import numpy as np
import torch

if __package__:
    from .native_cpu import decode_jpeg
else:
    from native_cpu import decode_jpeg


DETECTOR = (640, 640, 3)
POSE = (384, 288, 3)
TARGET = np.float32([[144, 192], [0, 192], [0, 336]])


def _check_image(image):
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8 or not image.size):
        raise ValueError("비어 있지 않은 BGR 사진이 필요합니다.")


def _detector(images, pixels):
    inverse = np.empty((len(images), 4), np.float32)
    for image, out, inv in zip(images, pixels, inverse, strict=True):
        _check_image(image)
        height, width = image.shape[:2]
        ratio = 640 / max(height, width)
        w, h = max(1, int(width * ratio + .5)), max(1, int(height * ratio + .5))
        if (h, w) == (height, width):
            np.copyto(out[:h, :w], image)
        else:
            cv2.resize(image, (w, h), dst=out[:h, :w], interpolation=cv2.INTER_LINEAR)
        # 가로·세로 순서가 바뀌어도 앞선 배치의 픽셀이 남지 않도록 전부 채운다.
        if h < 640:
            out[h:] = 114
        if w < 640:
            out[:h, w:] = 114
        inv[:] = (width / w, height / h) * 2
    return inverse


def frame(box):
    """사람 상자를 1.25배로 넓혀 입력 비율에 맞춘 중심과 크기, 사진을 그 틀로 옮기는 아핀 변환."""
    box = np.asarray(box)
    if box.shape != (4,) or not np.isfinite(box).all() or (box[2:] <= box[:2]).any():
        raise ValueError("각 사진에 유효한 사람 상자가 한 개씩 필요합니다.")
    # native_cpu.pose_input과 같은 순서로 FP32 기준점 세 개를 만든다.
    center = (box[:2] + box[2:]) * .5
    w, h = (box[2:] - box[:2]) * 1.25
    scale = np.array([w, w / .75] if w > h * .75 else [h * .75, h], np.float32)
    left = center - np.array([scale[0] / 2, 0], np.float32)
    source = np.array([center, left, left + [0, center[0] - left[0]]], np.float32)
    return center, scale, cv2.getAffineTransform(source, TARGET)


def _pose(detections, pixels, scratch):
    images, centers, scales = [], [], []
    for (image, box), out in zip(detections, pixels, strict=True):
        _check_image(image)
        center, scale, matrix = frame(box)
        # BGR 임시 공간 한 장만 쓰고 RGB는 최종 배치에 쓴다. np.stack 복사를 생략한다.
        cv2.warpAffine(image, matrix, (288, 384), dst=scratch, flags=cv2.INTER_LINEAR)
        cv2.cvtColor(scratch, cv2.COLOR_BGR2RGB, dst=out)
        images.append(image)
        centers.append(center)
        scales.append(scale)
    return images, centers, scales


class _Feed:
    def __init__(self, maximum, shape, pin_memory):
        self.lock = Lock()
        self.failed = False
        self.tensor = torch.empty((maximum, *shape), dtype=torch.uint8, device="cpu", pin_memory=pin_memory)
        if pin_memory and not self.tensor.is_pinned():
            raise RuntimeError("페이지 고정 호스트 메모리를 확보하지 못했습니다.")
        self.pixels = self.tensor.numpy()

    def view(self, size):
        if self.failed:
            raise RuntimeError("실행에 실패한 전송 버퍼는 재사용하지 않습니다.")
        if not 1 <= size <= len(self.tensor):
            raise ValueError("입력 배치 크기를 확인하세요.")
        return self.pixels[:size]

    def run(self, forward, size):
        # 두 경로 모두 호스트에서 결과를 읽은 뒤 반환한다. 그때까지 쓰기 잠금을 보유한다.
        try:
            return forward(self.tensor[:size])
        except BaseException as exc:
            # 복사 완료가 확인되지 않은 메모리는 다음 요청으로 덮어쓰지 않는다.
            # 엔진이 결과를 호스트로 읽은 뒤 값만 거부했다면 복사는 끝났으므로 버퍼를 계속 쓴다.
            if not getattr(exc, "transfer_complete", False):
                self.failed = True
            raise


def _check_engine(model, maximum):
    if getattr(model, "fixed_batch", None):
        raise ValueError("추가 배치 패딩이 없는 동적 모델이 필요합니다.")
    stages = getattr(model, "stages", None)
    if stages is not None:
        if all(name in stages and stages[name].options.maximum >= maximum for name in ("det", "pose")):
            return
    else:
        bindings = getattr(model, "bindings", None) or {}
        det = getattr(model, "fixed_detector", None) or bindings.get("det")
        pose = bindings.get("pose")
        if (getattr(det, "device", "cuda") == "cuda"
                and all(getattr(b, "maximum", 0) >= maximum for b in (det, pose))):
            return
    raise ValueError("지정한 최대 배치를 지원하는 TensorRT 또는 ORT CUDA 입출력 바인딩이 필요합니다.")


class PinnedInputs:
    """단계마다 독립적인 호스트 버퍼를 사용한다. pin_memory=False는 CPU 대조 실험용이다."""

    def __init__(self, model, maximum=4, *, pin_memory=True):
        if type(maximum) is not int or not 1 <= maximum <= 32 or type(pin_memory) is not bool:
            raise ValueError("최대 배치 1~32와 메모리 고정 여부를 확인하세요.")
        if pin_memory:
            _check_engine(model, maximum)
        self.model = model
        self._det = _Feed(maximum, DETECTOR, pin_memory)
        self._pose = _Feed(maximum, POSE, pin_memory)
        self._scratch = np.empty(POSE, np.uint8)

    def __getattr__(self, name):
        return getattr(self.model, name)

    @property
    def output_bytes(self):
        return self.model.output_bytes

    @output_bytes.setter
    def output_bytes(self, value):
        self.model.output_bytes = value

    def broken(self):
        """전송 버퍼나 엔진을 다시 쓸 수 없으면 참이다."""
        check = getattr(self.model, "broken", None)
        return self._det.failed or self._pose.failed or bool(callable(check) and check())

    def feed_info(self):
        return dict(maximum=len(self._det.tensor),
                    pinned=all(feed.tensor.is_pinned() for feed in (self._det, self._pose)),
                    detector_bytes=self._det.pixels.nbytes, pose_bytes=self._pose.pixels.nbytes,
                    scratch_bytes=self._scratch.nbytes)

    @torch.inference_mode()
    def detect_people(self, images, mark=None):
        size = len(images)
        with self._det.lock:
            inverse = _detector(images, self._det.view(size))
            if mark:
                mark("det_prepare")
            outputs = self._det.run(self.model.det, size)
        if mark:
            mark("det_forward")
        boxes = self.model.boxes(outputs, images, inverse)
        if mark:
            mark("pick_boxes")
        return list(zip(images, boxes, strict=True))

    @torch.inference_mode()
    def estimate_poses(self, detections, mark=None):
        size = len(detections)
        with self._pose.lock:
            images, centers, scales = _pose(detections, self._pose.view(size), self._scratch)
            if mark:
                mark("pose_prepare")
            axes = self._pose.run(self.model.pose, size)
        if mark:
            mark("pose_forward")
        result = self.model.coordinates(axes, centers, scales, images)
        if mark:
            mark("coordinates")
        return result

    def __call__(self, images, mark=None):
        return self.estimate_poses(self.detect_people(images, mark), mark)
