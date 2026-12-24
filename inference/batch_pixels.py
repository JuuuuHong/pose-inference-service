"""검출과 관절 입력을 배치 단위로 준비한다. 픽셀과 메타데이터는 호출마다 새로 만든다."""
from dataclasses import dataclass

import cv2
import numpy as np
import torch


def resize_batch(images):
    """공식 KeepRatioResize의 크기 반올림과 오른쪽·아래쪽 패딩을 유지한다."""
    if not len(images):
        raise ValueError("적어도 한 장의 사진이 필요합니다.")
    pixels = np.empty((len(images), 640, 640, 3), dtype=np.uint8)
    shapes = []
    for image, out in zip(images, pixels, strict=True):
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError("비어 있지 않은 BGR 이미지가 필요합니다.")
        height, width = image.shape[:2]
        ratio = 640 / max(height, width)
        w, h = max(1, int(width * ratio + .5)), max(1, int(height * ratio + .5))
        # 중간 크기의 배열과 패딩 후 복사를 피한다. 행 사이 여백이 있어도 OpenCV가 직접 쓴다.
        cv2.resize(image, (w, h), dst=out[:h, :w], interpolation=cv2.INTER_LINEAR)
        if h < 640:
            out[h:] = 114
        if w < 640:
            out[:h, w:] = 114
        shapes.append((height, width, h, w))
    return pixels, shapes


@dataclass(eq=False)
class PreparedPixels:
    image: np.ndarray
    pixels: np.ndarray | None
    shape: tuple


def prepare_pixels(image):
    """CPU 워커에서는 크기와 패딩만 맞추고 GPU 전송은 최종 배치까지 미룬다."""
    pixels, shapes = resize_batch([image])
    return PreparedPixels(image, pixels, shapes[0])


def _collect_pixels(images, prepared):
    if not len(images) or len(images) != len(prepared):
        raise ValueError("사진 수와 미리 준비한 검출 입력 수를 확인하세요.")
    rows, shapes = [], []
    for image, item in zip(images, prepared, strict=True):
        # 값이나 크기가 같은 다른 요청도 구분한다. 꺼낸 버퍼는 다시 사용할 수 없다.
        if not isinstance(item, PreparedPixels) or item.image is not image or item.pixels is None:
            raise ValueError("사진과 검출 입력이 다르거나 이미 사용한 입력입니다.")
        rows.append(item.pixels)
        shapes.append(item.shape)
        item.pixels = None
    return (rows[0] if len(rows) == 1 else np.concatenate(rows)), shapes


def normalize(pixels, preprocessor):
    """한 번에 uint8 배치를 전달하고 기준 모델과 같은 순서로 FP32 정규화를 수행한다."""
    data = torch.from_numpy(pixels).to(device=preprocessor.mean.device)
    if preprocessor._channel_conversion:
        data = data.flip(-1)
    data = data.permute(0, 3, 1, 2).to(dtype=torch.float32, memory_format=torch.contiguous_format)
    return data.sub_(preprocessor.mean).div_(preprocessor.std)


def detector_batch(images, preprocessor, *, prepared=None):
    pixels, shapes = resize_batch(images) if prepared is None else _collect_pixels(images, prepared)
    meta = [dict(img_id=i, img_path=None, ori_shape=(height, width), img_shape=(640, 640),
                 pad_shape=(640, 640), batch_input_shape=(640, 640), scale_factor=(w / width, h / height))
            for i, (height, width, h, w) in enumerate(shapes)]
    return normalize(pixels, preprocessor), meta


def check_detector(pipeline):
    """입력 크기, 종횡비 보존과 패딩 색이 다른 설정에는 일괄 변환을 적용하지 않는다."""
    transforms = {str(step.type).split(".")[-1]: step for step in pipeline}
    resize, pad = transforms.get("Resize", {}), transforms.get("Pad", {})
    if (tuple(resize.get("scale", ())) != (640, 640) or not resize.get("keep_ratio", False)
            or resize.get("interpolation", "bilinear") != "bilinear"
            or tuple(pad.get("size", ())) != (640, 640)
            or tuple(pad.get("pad_val", {}).get("img", ())) != (114, 114, 114)):
        raise ValueError("기준 RTMDet-x 입력 크기와 패딩 설정을 확인하세요.")


def check_pose(pose):
    """기준 모델의 고정 크기, 단일 상자, 기본 카메라 설정에 한정한다."""
    pipeline = pose.cfg.test_dataloader.dataset.pipeline
    if (type(pose).__name__ != "TopdownPoseEstimator3D"
            or [v.type for v in pipeline] != ["LoadImage", "GetBBoxCenterScale", "TopdownAffine",
                                              "GenerateTarget", "PackPoseInputs"]
            or pipeline[1].get("padding", 1.25) != 1.25
            or tuple(pipeline[2].input_size) != (288, 384) or pipeline[2].get("use_udp", False)
            or pose.test_cfg.get("flip_test", False) or pose.test_cfg.get("mode", "3d") != "3d"
            or pose.test_cfg.get("output_keypoint_indices") is not None
            or len(pose.head.decoder.root_z) != 1):
        raise ValueError("기준 RTMW3D-x 관절 입력 설정을 확인하세요.")


def pose_batch(images, boxes, pose):
    from mmengine.structures import InstanceData
    from mmpose.datasets.transforms.topdown_transforms import TopdownAffine
    from mmpose.structures import PoseDataSample
    from mmpose.structures.bbox import bbox_xyxy2cs, get_warp_matrix

    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.shape != (len(images), 4) or not np.isfinite(boxes).all() or np.any(boxes[:, 2:] <= boxes[:, :2]):
        raise ValueError("각 사진에 대해 유효한 사람 상자 한 개가 필요합니다.")
    centers, scales = bbox_xyxy2cs(boxes, padding=1.25)
    scales = TopdownAffine._fix_aspect_ratio(scales, 288 / 384)
    pixels = np.empty((len(images), 384, 288, 3), dtype=np.uint8)
    samples = []
    for i, (image, center, scale) in enumerate(zip(images, centers, scales, strict=True)):
        matrix = get_warp_matrix(center, scale, 0, output_size=(288, 384))
        cv2.warpAffine(image, matrix, (288, 384), dst=pixels[i], flags=cv2.INTER_LINEAR)
        # 정답 생성용 레이블은 추론에 쓰이지 않는다. 공식 좌표 복원에 필요한 필드를 유지한다.
        sample = PoseDataSample(metainfo=dict(input_center=center, input_scale=scale, input_size=(288, 384),
                                              ori_shape=image.shape[:2]))
        sample.gt_instances = InstanceData(bboxes=boxes[i:i + 1], bbox_scores=np.ones(1, np.float32),
                                           root_z=list(pose.head.decoder.root_z))
        samples.append(sample)
    return normalize(pixels, pose.data_preprocessor), samples
