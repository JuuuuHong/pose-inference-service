"""현재 요청의 검출 상위 2개 점수와 관절 133개 점수로 재추론 대상을 고른다."""
import numpy as np


RULES = ("off", "weak", "cautious", "strict")


def select(scores, detections, rule, *, return_reasons=False):
    """여러 사유가 겹치면 아래 순서에서 처음 해당한 사유에 한 번만 센다."""
    if (scores.ndim != 2 or scores.shape[1:] != (133,) or detections.shape != (len(scores), 2)
            or not len(scores) or rule not in RULES):
        raise ValueError("검출 상위 두 점수와 관절 133개의 신뢰도, 재추론 규칙을 확인하세요.")
    selected = np.zeros(len(scores), dtype=bool)
    reasons = {}

    def include(name, matches):
        if return_reasons:
            count = int(np.count_nonzero(matches & ~selected))
            if count:
                reasons[name] = count
        np.logical_or(selected, matches, out=selected)

    if rule != "off":
        include("nonfinite", ~(np.isfinite(scores).all(1) & np.isfinite(detections).all(1)))
        # 133개 관절의 하위 10% 지점은 오름차순 14번째와 15번째 값 사이의 20% 지점이다.
        tails = np.partition(scores, (13, 14), axis=1)[:, 13:15].astype(np.float64)
        with np.errstate(invalid="ignore"):
            low = tails[:, 0] * .8 + tails[:, 1] * .2
            include("pose_weak", low <= .5)
            if rule in ("cautious", "strict"):
                first, second = detections.T
                include("det_threshold", np.abs(first - .3) < .002)
                include("det_close", (first >= .3) & (first - second <= .001))
                if rule == "strict":
                    include("pose_strict", low <= .6)
                    include("det_strict", first <= .5)
    return (selected, reasons) if return_reasons else selected
