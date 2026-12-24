"""직접 TensorRT 모델에서 현재 배치의 신뢰도만 보고 일부 사진을 FP32로 다시 추론한다.

fast, info = direct_trt.prepare(sample, confidence=True, det_precision="fp16", pose_precision="fp32")
model = PrecisionFallback(fast, reference, rule="cautious", retry_batch=1)

reference는 원본 BGR 사진 목록을 받아 기준 좌표 목록을 반환하는 FP32 모델이다.
단순 함수가 전달되면 내부 정밀도와 장치 전송량은 호출자가 별도로 확인해야 한다.
"""
from collections import Counter
from dataclasses import dataclass
from threading import Lock

import numpy as np

if __package__:
    from .confidence_rules import RULES, select
else:
    from confidence_rules import RULES, select


@dataclass(eq=False, frozen=True)
class _Detection:
    image: np.ndarray
    box: np.ndarray
    scores: np.ndarray | None


def _scores(values, name, size, *, peak_features=False):
    width = 2 if name == "det" else (139 if peak_features else 133)
    data = values.get(name)
    if (set(values) != {name} or not isinstance(data, np.ndarray) or data.dtype != np.float32
            or data.shape != (size, width)):
        raise ValueError(f"{name} 신뢰도 개수와 형식을 확인하세요.")
    if name == "det":
        finite = data[np.isfinite(data).all(axis=1)]
        if np.any((finite < 0) | (finite > 1)) or np.any(finite[:, 0] < finite[:, 1]):
            raise ValueError("확률로 변환한 높은 순서의 검출 신뢰도가 필요합니다.")
    return data


def _check_reference(fast, reference, retry_batch):
    if not callable(reference) and not all(callable(getattr(reference, key, None))
                                           for key in ("detect_people", "estimate_poses")):
        raise ValueError("재추론에 사용할 FP32 모델이 필요합니다.")
    precision = getattr(reference, "precision", None)
    if (getattr(reference, "half", None) is True
            or isinstance(precision, str) and precision.lower() not in ("fp32", "float32", "torch.float32")
            or getattr(fast, "model", fast) is getattr(reference, "model", reference)):
        raise ValueError("독립된 FP32 모델을 지정하세요.")
    stages = getattr(reference, "stages", None)
    if stages is not None and any(k not in stages or stages[k].options.precision != "fp32"
                                  or stages[k].options.maximum < retry_batch for k in ("det", "pose")):
        raise ValueError("재추론 두 단계의 FP32 설정과 최대 배치를 확인하세요.")
    feed_info = getattr(reference, "feed_info", None)
    if callable(feed_info) and feed_info()["maximum"] < retry_batch:
        raise ValueError("재추론 배치가 준비한 전송 버퍼보다 큽니다.")


def _retry(reference, images):
    if callable(reference):
        results = reference(images)
    else:
        detections = reference.detect_people(images)
        if len(detections) != len(images):
            raise ValueError("재추론 검출 수가 다릅니다.")
        results = reference.estimate_poses(detections)
    output = list(results)
    if len(output) != len(images):
        raise ValueError("재추론 응답 수가 다릅니다.")
    # 별도 함수도 허용하므로 교체 전에 133개 2D·3D 좌표의 유효성을 검사한다.
    for prediction in output:
        if not isinstance(prediction, (tuple, list)) or len(prediction) != 2:
            raise ValueError("재추론 결과에 2D·3D 관절 좌표가 필요합니다.")
        xy, xyz = prediction
        for points, width in ((xy, 2), (xyz, 3)):
            a = np.asarray(points)
            if a.shape != (133, width) or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
                raise ValueError("재추론의 관절 좌표를 확인하세요.")
    return output


class PrecisionFallback:
    """각 워커 사이에서는 원본 사진·박스·검출 점수만 이동하며, 클래스에는 집계만 남는다."""
    rules = RULES
    peak_features = False

    def __init__(self, fast, reference=None, *, rule="cautious", retry_batch=1):
        if rule not in self.rules or type(retry_batch) is not int or not 1 <= retry_batch <= 32:
            raise ValueError("재추론 규칙과 1~32 사이의 재추론 배치를 지정하세요.")
        if rule != "off":
            if getattr(fast, "confidence", None) is not True or not callable(getattr(fast, "collect_scores", None)):
                raise ValueError("첫 모델에 confidence=True가 필요합니다.")
            _check_reference(fast, reference, retry_batch)
        self.fast = fast
        self.reference = reference if rule != "off" else None
        self.rule, self.retry_batch = rule, retry_batch
        self._lock = Lock()
        self._calls, self._reasons = Counter(), Counter()
        self._batches = {key: Counter() for key in ("det", "pose", "retry")}

    def report(self, *, reset=False):
        """재추론 시도와 성공을 분리한다. reset=True는 실행 중인 요청이 없을 때만 쓴다."""
        with self._lock:
            calls = {k: self._calls[k] for k in (
                "batches", "received", "detected", "first", "selected", "repeated", "retry_batches",
                "replaced", "completed", "failed_batches")}
            reasons = dict(self._reasons)
            batches = {k: dict(v) for k, v in self._batches.items()}
            if reset:
                for model in (self.fast, self.reference):
                    clear = getattr(model, "reset_counters", None)
                    if callable(clear):
                        clear()
                self._calls.clear()
                self._reasons.clear()
                for counts in self._batches.values():
                    counts.clear()
        n = calls["first"]
        return dict(rule=self.rule, retry_batch=self.retry_batch, calls=calls, reasons=reasons, batches=batches,
                    selected_fraction=calls["selected"] / n if n else None,
                    retry_fraction=calls["repeated"] / n if n else None)

    def broken(self):
        """첫 모델이나 재추론 모델을 실행 오류로 다시 쓸 수 없으면 참이다."""
        checks = (getattr(model, "broken", None) for model in (self.fast, self.reference))
        return any(callable(check) and check() for check in checks)

    def reset_counters(self):
        """예열과 진행 중인 요청이 모두 끝난 후에만 초기화한다."""
        self.report(reset=True)

    def execution(self, batches=None):
        """완료한 두 단계와 재추론 배치를 각 엔진의 실제 실행·전송 기록과 대조한다."""
        stats = self.report()
        counts, calls = stats["batches"], stats["calls"]
        sizes = Counter(counts["det"])
        retry = Counter(counts["retry"])
        total = sum(n * k for n, k in sizes.items())
        repeated = sum(n * k for n, k in retry.items())
        if (calls["failed_batches"] or (batches is not None and sizes != Counter(batches))
                or counts["pose"] != sizes or calls["batches"] != sum(sizes.values())
                or any(calls[k] != total for k in ("received", "detected", "first", "completed"))
                or calls["retry_batches"] != sum(retry.values()) or sum(stats["reasons"].values()) != repeated
                or any(calls[k] != repeated for k in ("selected", "repeated", "replaced"))):
            raise RuntimeError("완료한 배치와 재추론 집계가 일치하지 않습니다.")
        fast = self.fast.execution(sizes.elements())
        verify = getattr(self.reference, "execution", None)
        reference = verify(retry.elements()) if callable(verify) else None
        return dict(fast=fast, reference=reference, fallback=stats)

    def _forward(self, name, fn, items, mark):
        if self.rule == "off":
            return fn(items, mark), None
        with self.fast.collect_scores() as values:
            result = fn(items, mark)
            return result, _scores(values, name, len(items), peak_features=self.peak_features)

    def _pick(self, scores, top, detections):
        return select(scores, top, self.rule, return_reasons=True)

    def detect_people(self, images, mark=None):
        n = len(images)
        if not n:
            raise ValueError("사진이 한 장 이상 필요합니다.")
        calls = Counter(batches=1, received=n)
        try:
            rows, top = self._forward("det", self.fast.detect_people, images, mark)
            if len(rows) != n or any(row[0] is not im for row, im in zip(rows, images, strict=True)):
                raise ValueError("검출 결과의 원본 사진 순서와 개수가 다릅니다.")
            output = [_Detection(image, box, top[i].copy() if top is not None else None)
                      for i, (image, box) in enumerate(rows)]
            calls["detected"] = n
            return output
        finally:
            with self._lock:
                self._calls.update(calls)
                self._batches["det"][n] += 1
                if not calls["detected"]:
                    self._calls["failed_batches"] += 1

    def estimate_poses(self, detections, mark=None):
        n = len(detections)
        if not n or not all(isinstance(d, _Detection) for d in detections):
            raise ValueError("해당 배치의 검출 결과가 필요합니다.")
        calls, retries, reasons = Counter(), Counter(), {}
        try:
            pairs = [(d.image, d.box) for d in detections]
            result, scores = self._forward("pose", self.fast.estimate_poses, pairs, mark)
            output = list(result)
            if len(output) != n:
                raise ValueError("첫 추론의 관절 결과 수가 다릅니다.")
            calls["first"] = n
            if self.rule != "off":
                top = np.stack([d.scores for d in detections])
                mask, reasons = self._pick(scores, top, detections)
                selected = np.flatnonzero(mask).tolist()
                calls["selected"] = len(selected)
                if mark:
                    mark("confidence_select")
                for start in range(0, len(selected), self.retry_batch):
                    subset = selected[start:start + self.retry_batch]
                    calls["retry_batches"] += 1
                    calls["repeated"] += len(subset)
                    retries[len(subset)] += 1
                    current = [detections[i].image for i in subset]
                    replacements = _retry(self.reference, current)
                    for i, prediction in zip(subset, replacements, strict=True):
                        output[i] = prediction
                    calls["replaced"] += len(subset)
                    if mark:
                        mark("retry_forward")
            calls["completed"] = n
            return output
        finally:
            with self._lock:
                self._calls.update(calls)
                self._reasons.update(reasons)
                self._batches["pose"][n] += 1
                self._batches["retry"].update(retries)
                if not calls["completed"]:
                    self._calls["failed_batches"] += 1

    def __call__(self, images, mark=None):
        return self.estimate_poses(self.detect_people(images, mark), mark)
