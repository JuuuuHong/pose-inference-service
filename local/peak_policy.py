"""현재 사진의 관절 신뢰도와 떨어진 후보 위치에 따라 정밀도 재검사를 결정한다."""
from contextlib import contextmanager
from contextvars import ContextVar
import math


RULES = ("off", "low", "near", "balanced", "margin", "motion", "guard", "broad")
# 기존 독립 비교의 8개 규칙은 고정한다. 새 가설은 별도 실험에서만 검증한다.
ADAPTIVE_RULES = RULES + ("axis",)
SIGNALS = ("near_xy", "near_z", "mid_xy", "mid_z", "wide_xy", "wide_z")
FEATURES = ("tenth", "first", "second", *SIGNALS)
_OBSERVER = ContextVar("peak_observer", default=None)


@contextmanager
def observe():
    """별도 직접 검사에서만 수치 근거를 수집한다. 일반 서버에서 요청끼리 공유하지 않는다."""
    rows = []
    token = _OBSERVER.set(rows)
    try:
        yield rows
    finally:
        _OBSERVER.reset(token)


def decision(rule, values):
    if rule not in ADAPTIVE_RULES or len(values) != len(FEATURES):
        raise ValueError("지원하지 않는 재검사 규칙이나 신호 개수입니다.")
    if not all(type(x) in (int, float) and math.isfinite(x) for x in values):
        raise ValueError("유한한 신뢰도와 위치 변화량이 필요합니다.")
    tenth, first, second, xy, z, mid_xy, mid_z, wide_xy, wide_z = values
    if not 0 <= second <= first <= 1 or min(xy, z, mid_xy, mid_z, wide_xy, wide_z) < 0:
        raise ValueError("두 검출 점수나 위치 변화량의 범위가 다릅니다.")
    if rule == "off":
        return False
    if rule == "axis":
        # 개발 표본 600장으로 고정한 단일 기준이다. 이동량은 원본 사진의 픽셀 단위다.
        return mid_xy >= .4375
    if rule == "low":
        return xy >= 1.75 or (tenth <= .35 and (mid_xy >= .875 or mid_z >= 12.5))
    # 관절 133개의 위치가 다른 봉우리로 이동할 때 평균 허용 거리의 절반을 넘는지 확인한다.
    if rule in ("near", "balanced"):
        return tenth <= (.30 if rule == "near" else .35) or xy >= 1.75
    if rule == "margin":
        return tenth <= .35 or xy >= 1.75 or (tenth <= .50 and mid_xy >= .21875)
    if rule == "motion":
        return tenth <= .35 or xy >= 1.75 or z >= 12.5 or abs(first - .3) < .001
    if rule == "guard":
        return tenth <= .50 or xy >= 1.75
    return (tenth <= .50 or mid_xy >= 1.75 or mid_z >= 12.5 or abs(first - .3) < .002
            or first >= .3 and first - second <= .001)


def select(rule, scores, detections, signals):
    import numpy as np
    size = len(scores)
    if (not size or scores.shape != (size, 133) or detections.shape != (size, 2)
            or set(signals) != set(SIGNALS) or any(a.shape != (size,) for a in signals.values())
            or not np.isfinite(scores).all()):
        raise ValueError("관절 신뢰도, 검출 점수 또는 후보 위치 통계가 올바르지 않습니다.")
    tails = np.partition(scores, (13, 14), axis=1)[:, 13:15].astype(np.float64)
    tenth = tails[:, 0] * .8 + tails[:, 1] * .2
    vector = np.column_stack((tenth, detections, *(signals[k] for k in SIGNALS))).tolist()
    selected = np.asarray([decision(rule, values) for values in vector], dtype=bool)
    if (trace := _OBSERVER.get()) is not None:
        trace.extend(vector)
    return selected
