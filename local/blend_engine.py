"""TensorRT로 추론한 각 요청에서 먼 관절 후보와 신뢰도를 함께 보고 필요한 사진을 재검사한다."""
import numpy as np

if __package__:
    from . import peak_policy, request_rate, trt_precision
else:
    import peak_policy
    import request_rate
    import trt_precision


def impact(detections, bins):
    """fast_jpeg가 해당 배치에서 사용한 박스와 관절 입력 비율을 적용한다."""
    if (not detections or bins.shape != (len(detections), 6) or bins.dtype != np.float32
            or not np.isfinite(bins).all() or np.any(bins < 0)):
        raise ValueError("현재 입력별 6개 후보 이동량이 필요합니다.")
    step = np.empty(len(detections), dtype=np.float64)
    for i, d in enumerate(detections):
        box = np.asarray(d.box)
        if box.shape != (4,) or not np.isfinite(box).all() or (box[2:] <= box[:2]).any():
            raise ValueError("현재 입력의 유효한 검출 상자가 필요합니다.")
        w, h = (box[2:] - box[:2]) * 1.25
        # 종횡비를 3:4로 맞추므로 x·y 한 칸은 같은 길이에 해당한다.
        step[i] = float(np.float32(w if w > h * .75 else h * .75)) / 576
    return {key: (bins[:, j].astype(np.float64) * (step if j % 2 == 0 else 2174.4869 / 288))
            for j, key in enumerate(peak_policy.SIGNALS)}


class Engine(trt_precision.PrecisionFallback):
    """검출과 관절 스레드는 분리할 수 있지만 한 관절 배치 안의 규칙은 고정한다."""
    rules = tuple(x for x in peak_policy.RULES if x != "off")
    peak_features = True

    def __init__(self, fast, reference, normal, busy, retry):
        if getattr(fast, "peak_features", False) is not True or busy not in ("off", "low", normal):
            raise ValueError("후보 이동량을 제공하는 엔진과 올바른 포화 시 규칙이 필요합니다.")
        super().__init__(fast, reference, rule=normal, retry_batch=retry)
        self.routes = request_rate.Routes(normal, busy)
        self._choice = None

    def reset_counters(self):
        self.routes.reset()
        super().reset_counters()

    def on_arrival(self, now):
        self.routes.arrival(now)

    def estimate_poses(self, detections, mark=None):
        n = len(detections)
        self._choice = self.routes.choose(n)
        self._retry_count = None
        try:
            out = super().estimate_poses(detections, mark)
            self.routes.complete(n, self._retry_count)
            return out
        except BaseException:
            self.routes.abort()
            raise
        finally:
            self._choice = None
            self._retry_count = None

    def _pick(self, scores, top, detections):
        if self._choice == "off":
            mask = np.zeros(len(detections), dtype=bool)
        else:
            signals = impact(detections, scores[:, 133:])
            mask = peak_policy.select(self._choice, scores[:, :133], top, signals)
        self._retry_count = int(mask.sum())
        return mask, ({self._choice: self._retry_count} if self._retry_count else {})

    def execution(self, batches=None):
        result = super().execution(batches)
        result["routes"] = self.routes.report()
        return result
