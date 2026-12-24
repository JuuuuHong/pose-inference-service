"""원본 이미지·좌표·정답을 저장하지 않고 검출·관절 신뢰도만 요약한다."""
import numpy as np


def features(scores, detections):
    if (scores.ndim != 2 or scores.shape[1] != 133 or not len(scores)
            or detections.shape != (len(scores), 2) or not np.isfinite(scores).all()
            or not np.isfinite(detections).all() or np.any(detections > 1) or np.any(detections < 0)
            or np.any(detections[:, 0] < detections[:, 1])):
        raise ValueError("검출과 관절의 신뢰도 크기·순서·유한성을 확인하세요.")
    first, second = detections.astype(np.float64).T
    diff = first - second
    # 사람 상자를 선택하는 구간에서만 두 검출 후보 간 순위 역전이 의미가 있다.
    gap = np.where(first >= .3, diff, 1.)
    odds = gap / np.maximum(first * (1. - first), 1e-6)
    p = np.sort(scores, axis=1).astype(np.float64)
    # 2D·3D 평균 오차에 따로 영향을 줄 수 있는 낮은 수치와 전체적인 저신뢰를 구분한다.
    return dict(border=np.abs(first - .3), gap=gap, odds=odds, peak=first, minimum=p[:, 0],
                closest=np.abs(p).min(axis=1), tenth=.8 * p[:, 13] + .2 * p[:, 14],
                quartile=p[:, 33], median=p[:, 66], mean=p.mean(axis=1),
                face_mean=scores[:, 23:91].mean(axis=1, dtype=np.float64),
                body_mean=scores[:, :23].mean(axis=1, dtype=np.float64),
                hands_mean=scores[:, 91:].mean(axis=1, dtype=np.float64))


def apply(observed, cutoffs):
    n = len(observed["gap"])
    result = np.zeros(n, dtype=bool)
    for field, bound in cutoffs:
        x = observed[field]
        if x.shape != (n,) or not np.isfinite(x).all() or not np.isfinite(bound):
            raise ValueError("재추론 신호가 올바르지 않습니다.")
        result |= x <= bound
    return result
