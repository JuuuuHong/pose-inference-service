"""검출과 관절의 정밀도를 독립 비교하고 현재 배치에서만 불확실한 사진을 다시 추론한다."""
from collections import Counter
from threading import Lock

import numpy as np

if __package__:
    from .confidence_rules import RULES, select
else:
    from confidence_rules import RULES, select


# 앞쪽은 검출기, 뒤쪽은 관절 모델의 FP32 사용 여부다. 빠른 경로는 기존 direct FP16 설정이다.
MODES = {"both_fast": (False, False), "det_fp32_pose_fast": (True, False),
         "det_fast_pose_fp32": (False, True), "both_fp32": (True, True)}


def _check_models(fast, reference):
    if (fast.half is not True or reference.half is not False
            or any(not m.direct or not m.batch_pixels for m in (fast, reference))):
        raise ValueError("일괄 전처리를 사용하는 direct FP16·FP32 모델이 순서대로 필요합니다.")


def _check_batch(images, prepared=None):
    if (not len(images) or prepared is not None and len(prepared) != len(images)
            or any(not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[-1] != 3
                   or img.dtype != np.uint8 or not img.size for img in images)):
        raise ValueError("현재 요청의 BGR 이미지와 검출 준비 개수를 확인하세요.")


def _detect(model, images, mark=None, *, prepared=None, observe=False):
    result = model.detect(images, mark, prepared=prepared, return_scores=observe)
    boxes, scores = result if observe else (result, None)
    if len(boxes) != len(images) or observe and np.shape(scores) != (len(images), 2):
        raise ValueError("검출 상자와 상위 두 점수의 개수가 입력과 다릅니다.")
    return boxes, scores


def _pose(model, images, boxes, mark=None, *, observe=False):
    result = model.estimate_poses(images, boxes, mark, return_scores=observe)
    output, scores = result if observe else (result, None)
    if len(output) != len(images) or observe and np.shape(scores) != (len(images), 133):
        raise ValueError("관절 결과와 133개 신뢰도의 개수가 입력과 다릅니다.")
    return list(output), scores


def compare_batch(fast, reference, images):
    """진단 전용이다. 검출 두 번과 관절 네 번을 수행하므로 선택적 재추론 시간과 분리한다."""
    _check_models(fast, reference)
    _check_batch(images)
    models = fast, reference
    boxes = [_detect(m, images)[0] for m in models]
    return {mode: _pose(models[pose], images, boxes[det])[0] for mode, (det, pose) in MODES.items()}


class PrecisionFallback:
    """첫 추론과 재추론에 같은 요청의 사진만 사용한다. 요청 간에는 모델과 집계 수치만 보관한다."""

    batch_pixels = True

    def __init__(self, fast, reference, rule="cautious", *, mode="both_fast", retry_batch=1):
        _check_models(fast, reference)
        if (rule not in RULES or mode not in MODES or mode == "both_fp32" and rule != "off"
                or type(retry_batch) is not int or retry_batch < 1):
            raise ValueError("첫 추론의 정밀도 조합과 재추론 규칙·배치 크기를 확인하세요.")
        det, pose = MODES[mode]
        self.detector = reference if det else fast
        self.pose = reference if pose else fast
        self.reference = reference
        self.mode, self.rule, self.retry_batch = mode, rule, retry_batch
        self.calls = Counter()
        self.reasons = Counter()
        self._lock = Lock()

    def report(self, *, reset=False):
        """사유별 건수의 합은 선택 건수다. 재추론 시도와 전체 성공은 구분한다."""
        with self._lock:
            counts, reasons = self.calls.copy(), self.reasons.copy()
            if reset:
                self.calls.clear()
                self.reasons.clear()
        first = counts["first"]
        return dict(mode=self.mode, rule=self.rule, retry_batch=self.retry_batch, calls=dict(counts),
                    reasons=dict(reasons), retry_fraction=counts["repeated"] / first if first else None,
                    selected_fraction=counts["selected"] / first if first else None)

    def __call__(self, images, mark=None, *, prepared=None):
        _check_batch(images, prepared)
        observe = self.rule != "off"
        calls = Counter(batches=1, received=len(images), first=0, selected=0, repeated=0,
                        replaced=0, completed=0, failed_batches=0, retry_batches=0,
                        redetected=0, reused_current_boxes=0)
        reasons = {}
        try:
            boxes, detections = _detect(self.detector, images, mark, prepared=prepared, observe=observe)
            output, scores = _pose(self.pose, images, boxes, mark, observe=observe)
            calls["first"] = len(images)
            if observe:
                mask, reasons = select(scores, detections, self.rule, return_reasons=True)
                selected = np.flatnonzero(mask).tolist()
                calls["selected"] = len(selected)
                if mark:
                    mark("confidence_select")
                retry_mark = (lambda name: mark("retry_" + name)) if mark else None
                for start in range(0, len(selected), self.retry_batch):
                    subset = selected[start:start + self.retry_batch]
                    current = [images[i] for i in subset]
                    calls["retry_batches"] += 1
                    calls["repeated"] += len(subset)
                    if self.detector is self.reference:
                        # 같은 요청의 FP32 검출 결과만 유지한다. 첫 배치 크기에 따른 차이는 남는다.
                        precise = [boxes[i] for i in subset]
                        calls["reused_current_boxes"] += len(subset)
                    else:
                        # 일괄 전처리 버퍼는 첫 실행에서 소비되었다. 원본 이미지를 새로 전처리한다.
                        precise, _ = _detect(self.reference, current, retry_mark)
                        calls["redetected"] += len(subset)
                    replacements, _ = _pose(self.reference, current, precise, retry_mark)
                    for i, result in zip(subset, replacements, strict=True):
                        output[i] = result
                    calls["replaced"] += len(subset)
            calls["completed"] = len(output)
            return output
        finally:
            # 일부 재추론이 실패했을 때 첫 경로의 결과를 몰래 반환하지 않고 원래 예외를 전달한다.
            if not calls["completed"]:
                calls["failed_batches"] = 1
            with self._lock:
                self.calls.update(calls)
                self.reasons.update(reasons)
