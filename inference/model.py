"""공식 기준 코드의 박스 선택과 좌표계를 유지하는 RTMDet-x, RTMW3D-x 배치 추론."""
from collections import defaultdict
import logging

import cv2
import numpy as np
import torch
from mmcv.cnn import ConvModule
from mmcv.transforms import Compose
from mmdet.utils import get_test_pipeline_cfg
from mmengine.dataset import pseudo_collate
from mmengine.model.utils import _BatchNormXd

import make_answers as reference


def decode_jpeg(raw):
    try:
        return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None


def filtered_config(head):
    """비교 실험용 필터다. 점수 동점 시 후보 수에 따라 NMS 정렬이 달라질 수 있다."""
    cfg = head.test_cfg.copy()
    if (type(head).__name__ != "RTMDetSepBNHead" or cfg.nms.type != "nms"
            or cfg.nms.get("class_agnostic", False) or not head.use_sigmoid_cls):
        raise ValueError("일반 클래스별 NMS를 쓰는 RTMDet에서만 필터링할 수 있습니다.")
    # MMDetection의 비교는 >, 기준 코드의 비교는 >= 이므로 FP32 한 칸 아래를 쓴다.
    cutoff = np.nextafter(np.float32(reference.DET_SCORE_THR), np.float32(0))
    cfg.score_thr = max(float(cutoff), cfg.score_thr)
    return cfg


def compact_boxes(results, shapes):
    """사람 후보 중 최고점의 상자와 점수만 모아 배치 전체를 한 번에 CPU로 읽는다."""
    boxes = [np.array([0, 0, w, h], np.float32) for h, w in shapes]
    selected = []
    indices = []
    for i, result in enumerate(results):
        p = result.pred_instances
        if p.scores.numel() == 0:
            continue
        valid = (p.labels == 0) & (p.scores >= reference.DET_SCORE_THR)
        score, index = torch.where(valid, p.scores, -1.).max(dim=0, keepdim=True)
        # 정수 인덱스를 호스트로 꺼내지 않는다. 동점이면 공식 argmax처럼 앞 항목을 택한다.
        box = p.bboxes.index_select(0, index)
        selected.append(torch.cat((box, score[:, None]), dim=1))
        indices.append(i)
    if selected:
        packed = torch.cat(selected).float().cpu().numpy()
        for i, row in zip(indices, packed, strict=True):
            if row[4] >= 0:
                boxes[i] = row[:4].copy()
    return boxes


def fold_norms(model, include_converted=False):
    """바로 이어지는 합성곱과 정규화만 합친다. 공유 가중치 자체는 변경하지 않는다."""
    # MMEngine은 추론 준비 시 SyncBatchNorm을 차원 검사 없는 BatchNorm으로 바꾼다.
    norms = (torch.nn.BatchNorm2d, _BatchNormXd) if include_converted else (torch.nn.BatchNorm2d,)
    count = 0
    for layer in model.modules():
        if not isinstance(layer, ConvModule) or not layer.with_norm or tuple(layer.order[:2]) != ("conv", "norm"):
            continue
        if type(layer.conv) is not torch.nn.Conv2d or type(layer.norm) not in norms:
            continue
        if layer.conv.training or layer.norm.training or not layer.norm.track_running_stats:
            continue
        layer.conv = torch.nn.utils.fusion.fuse_conv_bn_eval(layer.conv, layer.norm)
        setattr(layer, layer.norm_name, torch.nn.Identity())
        count += 1
    return count


class Model:
    profiles = ("base", "fold", "layout", "both", "fused", "filtered", "compact", "postprocess", "direct")

    def __init__(self, device, precision, profile="base", *, graph_batches=(), batch_pixels=False,
                 pose_graph_batches=(), preconvert_half=False, compile_features=False):
        if precision not in ("fp32", "fp16") or (precision == "fp16" and not device.startswith("cuda")):
            raise ValueError("FP16은 CUDA 장치에서만 지원합니다.")
        if profile not in self.profiles:
            raise ValueError("알 수 없는 추론 설정")
        if graph_batches and (profile != "direct" or not device.startswith("cuda")):
            raise ValueError("검출 그래프는 CUDA의 direct 설정에서만 지원합니다.")
        if pose_graph_batches and (profile != "direct" or not device.startswith("cuda") or not batch_pixels):
            raise ValueError("관절 그래프는 CUDA direct 설정에서 일괄 전처리가 필요합니다.")
        if preconvert_half and (profile != "direct" or precision != "fp16"):
            raise ValueError("가중치 사전 변환은 CUDA direct FP16에서만 지원합니다.")
        if compile_features and (profile != "direct" or not device.startswith("cuda")
                                 or graph_batches or pose_graph_batches):
            raise ValueError("torch.compile 실험은 CUDA direct에서 수동 그래프를 끄고 실행하세요.")
        if batch_pixels and profile != "direct":
            raise ValueError("검출과 관절 일괄 전처리는 direct 설정에서만 지원합니다.")
        self.batch_pixels = batch_pixels
        cv2.setNumThreads(1)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.det, self.pose = reference.load_models(device)
        self.pick_boxes = reference.pick_boxes
        # postprocess는 박스 좌표의 반올림에 영향을 주는 층 결합과 메모리 배치 변경을 생략한다.
        self.direct = profile == "direct"
        if profile in ("compact", "postprocess", "direct"):
            from simcc import install
            install(self.pose.head)
            self.pick_boxes = compact_boxes
        # 직접 선택에서 동점 등으로 전체 후처리가 필요할 때는 원본의 후보 수와 순서를 보존한다.
        if profile in ("filtered", "compact", "postprocess"):
            self.det.bbox_head.test_cfg = filtered_config(self.det.bbox_head)
        if self.direct:
            from person import check_head
            check_head(self.det.bbox_head, reference.DET_SCORE_THR)
        self.folded = 0
        full_fold = profile in ("fused", "filtered", "compact", "direct")
        for network in (self.det, self.pose):
            network.eval()
            if full_fold or profile in ("fold", "both"):
                self.folded += fold_norms(network, include_converted=full_fold)
            if full_fold or profile in ("layout", "both"):
                network.to(memory_format=torch.channels_last)
        self.half = precision == "fp16"
        if self.half:
            reference.half_features(self.det)
        self.det_graph = None
        self.pose_graph = None
        self.half_stats = None
        self.compiled = None
        det_cfg = get_test_pipeline_cfg(self.det.cfg.copy())
        det_cfg[0].type = "mmdet.LoadImageFromNDArray"
        self.det_input = Compose(det_cfg)
        self.pose_input = Compose(self.pose.cfg.test_dataloader.dataset.pipeline)
        if self.batch_pixels:
            from batch_pixels import check_detector, check_pose
            check_detector(det_cfg)
            check_pose(self.pose)
        if preconvert_half:
            from half_weights import prepare
            # 층 결합이 새 모듈을 만들 수 있다. 그래프에 주소를 고정하기 전에 변환을 마친다.
            self.det.eval()
            self.pose.eval()
            image = np.zeros((480, 640, 3), dtype=np.uint8)
            self.half_stats = prepare(self.det, self.pose, lambda: self([image]))
            if not self.half_stats["saved_bytes"]:
                raise RuntimeError("FP16 사전 변환 대상 층을 확인하지 못했습니다.")
            logging.info("FP16 가중치 사전 변환 %s", self.half_stats)
        if compile_features:
            from compile_features import install
            self.compiled = install(self.det, self.pose)
        if graph_batches:
            from detector_graph import DetectorGraph
            self.det_graph = DetectorGraph(self._summarized_detector, graph_batches)
        if pose_graph_batches:
            from pose_graph import PoseGraph
            self.pose_graph = PoseGraph(self.pose, pose_graph_batches, self.half)

    def _raw_detector(self, inputs):
        return self.det.bbox_head(self.det.extract_feat(inputs))

    def _summarized_detector(self, inputs):
        from person import candidate_tensor
        outputs = self._raw_detector(inputs)
        return outputs, candidate_tensor(outputs, ranked=True)

    def _direct_boxes(self, inputs, meta, *, return_scores=False):
        from person import predict
        summary = None
        if self.det_graph is not None:
            outputs, summary = self.det_graph(inputs)
        else:
            outputs = self._raw_detector(inputs)
        return predict(self.det.bbox_head, outputs, meta, self.pick_boxes, summary=summary,
                       return_scores=return_scores)

    @torch.no_grad()
    def warmup(self, batches=()):
        # 요청 수신 전에 두 모델의 첫 실행과 좌표 검증을 마친다.
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        full = {1, *batches}
        if any(type(size) is not int or not 1 <= size <= 32 for size in full):
            raise ValueError("예열 배치는 1~32장으로 지정하세요.")
        if self.pose_graph is not None:
            full.update(self.pose_graph.allowed_batches)
        for size in sorted(full):
            self([image] * size)
        if self.det_graph is not None:
            for size in self.det_graph.allowed_batches:
                if size not in full:
                    self.detect([image] * size)
        for label, graph in (("검출", self.det_graph), ("관절", self.pose_graph)):
            if graph is not None:
                logging.info("%s 그래프 요청 %s, 준비 %s, 캡처 실패 %s", label, graph.allowed_batches,
                             graph.captured_batches, graph.failed_batches)

    @torch.no_grad()
    def detect(self, images, mark=None, *, prepared=None, return_scores=False):
        if return_scores and not self.direct:
            raise ValueError("검출 점수 두 개는 직접 검출 경로에서만 제공합니다.")
        if prepared is not None and len(prepared) != len(images):
            raise ValueError("검출 입력 수와 사진 수가 다릅니다.")
        if self.batch_pixels:
            from batch_pixels import detector_batch
            pixels, meta = detector_batch(images, self.det.data_preprocessor, prepared=prepared)
            if mark:
                mark("det_prepare")
            boxes = self._direct_boxes(pixels, meta, return_scores=return_scores)
            if mark:
                mark("det_forward")
                mark("pick_boxes")
            return boxes
        groups = defaultdict(list)
        for i, image in enumerate(images):
            data = self.det_input(dict(img=image, img_id=i)) if prepared is None else prepared[i]
            # 패딩 양이 달라져 검출 결과가 바뀌지 않도록 같은 입력 크기끼리 묶는다.
            groups[tuple(data["inputs"].shape)].append((i, data))
        results = [None] * len(images)
        if return_scores:
            confidence = np.empty((len(images), 2), dtype=np.float32)
        if mark:
            mark("det_prepare")
        for group in groups.values():
            indices, data = zip(*group)
            batch = pseudo_collate(list(data))
            if self.direct:
                tensors = self.det.data_preprocessor(batch, training=False)
                meta = [sample.metainfo for sample in tensors["data_samples"]]
                detected = self._direct_boxes(tensors["inputs"], meta, return_scores=return_scores)
                if return_scores:
                    detected, peaks = detected
                    confidence[list(indices)] = peaks
            else:
                detected = self.det.test_step(batch)
            for i, sample in zip(indices, detected, strict=True):
                results[i] = sample
        if mark:
            mark("det_forward")
        boxes = results if self.direct else self.pick_boxes(results, [im.shape[:2] for im in images])
        if mark:
            mark("pick_boxes")
        return (boxes, confidence) if return_scores else boxes

    @torch.no_grad()
    def __call__(self, images, mark=None, *, prepared=None):
        boxes = self.detect(images, mark, prepared=prepared)
        return self.estimate_poses(images, boxes, mark)

    @torch.no_grad()
    def estimate_poses(self, images, boxes, mark=None, *, return_scores=False):
        """같은 요청의 상자를 받아 관절을 계산한다. 신뢰도는 검증용으로만 요청한다."""
        if len(boxes) != len(images) or not len(images):
            raise ValueError("사진과 검출 상자 수를 확인하세요.")
        if self.batch_pixels:
            from batch_pixels import pose_batch
            pixels, data_samples = pose_batch(images, boxes, self.pose)
        else:
            inputs = []
            for image, box in zip(images, boxes, strict=True):
                sample = dict(img=image, bbox=box[None], bbox_score=np.ones(1, dtype=np.float32))
                sample.update(self.pose.dataset_meta)
                inputs.append(self.pose_input(sample))
        if mark:
            mark("pose_prepare")
        if self.pose_graph is not None:
            samples = self.pose_graph(pixels, data_samples)
        else:
            with torch.autocast("cuda", enabled=self.half, dtype=torch.float16):
                if self.batch_pixels:
                    samples = self.pose.predict(pixels, data_samples)
                else:
                    samples = self.pose.test_step(pseudo_collate(inputs))
        if mark:
            mark("pose_forward")
        output = []
        if return_scores:
            confidence = []
        for sample in samples:
            joints = sample.pred_instances
            xy = np.asarray(joints.transformed_keypoints, dtype=np.float64).reshape(133, 2)
            xyz = np.asarray(joints.keypoints, dtype=np.float64).reshape(133, 3)
            if not np.isfinite(xy).all() or not np.isfinite(xyz).all():
                raise ValueError("비정상 관절 좌표")
            output.append((xy.round(2).tolist(), xyz.round(5).tolist()))
            if return_scores:
                confidence.append(np.asarray(joints.keypoint_scores, dtype=np.float32).reshape(133))
        if len(output) != len(images):
            raise ValueError("관절 결과 수와 사진 수가 다릅니다.")
        if mark:
            mark("coordinates")
        return (output, np.stack(confidence)) if return_scores else output
