"""검출 점수와 관절 분포만으로 정밀도를 다시 높일 입력을 고른다."""
import numpy as np


def box_signals(levels):
    """클래스 번호 0의 상위 두 점수와 임계값 사이의 거리를 측정한다."""
    people = np.concatenate([level[:, 0].reshape(len(level), -1) for level in levels], axis=1)
    if not len(people) or people.shape[1] < 2 or not np.isfinite(people).all():
        raise ValueError("두 개 이상의 유한한 사람 후보 점수가 필요합니다.")
    best = np.partition(people, -2, axis=1)[:, -2:]
    return [dict(gap=float(first - second), peak=float(first),
                 border=abs(float(first) - np.log(.3 / .7))) for second, first in best]


def competing_peaks(axis):
    """국소 최댓값을 둘러싼 폭과 떨어져 있는 두 번째 봉우리의 위치를 구한다."""
    if axis.ndim != 2 or axis.shape[0] != 133 or axis.shape[1] < 32 or not np.isfinite(axis).all():
        raise ValueError("관절별 유한한 점수 분포를 확인하세요.")
    primary = axis.argmax(axis=1)
    indices = np.arange(len(axis))
    peaks = axis[indices, primary]
    distance = np.abs(np.arange(axis.shape[1])[None, :] - primary[:, None])
    # 근처의 한두 칸은 2D·3D 허용 오차 안에 들어온다. 멀리 떨어진 모드로의 이동을 구분한다.
    other = np.where(distance >= 12, axis, -np.inf).argmax(axis=1)
    gap = peaks - axis[indices, other]
    width = peaks - axis.min(axis=1)
    return peaks, gap, gap / np.maximum(1e-6, width), np.abs(primary - other)


def pose_signals(axes, scale):
    """2D는 원본 픽셀, 깊이는 밀리미터로 환산한다. 재추론 여부를 위한 휴리스틱이다."""
    x, y, z = [competing_peaks(axis) for axis in axes]
    impact = np.array([scale[0] / 576, scale[1] / 768, 2174.4869 / 288])
    contrast = np.stack([a[2] for a in (x, y, z)])
    separation = np.stack([a[3] for a in (x, y, z)]) * impact[:, None]
    score = np.minimum(x[0], y[0])
    result = dict(mean_score=float(score.mean()), low_score=float(np.percentile(score, 10)),
                  min_abs_score=float(np.abs(score).min()), mean_depth_peak=float(z[0].mean()))
    for name, span in (("near", .0025), ("mid", .01), ("wide", .04)):
        dx, dy, dz = np.where(contrast <= span, separation, 0)
        result[name + "_xy"] = float(np.hypot(dx, dy).mean())
        result[name + "_z"] = float(dz.mean())
    return result


def needs_retry(features, rule, *, det_half=True):
    """입력 사진 이름, 순서, 연습 정답은 참조하지 않는다."""
    if rule == "off":
        return False
    if rule not in ("near", "mid", "wide"):
        raise ValueError("정밀도 복구 규칙이 올바르지 않습니다.")
    gap = {"near": .002, "mid": .005, "wide": .02}[rule]
    if det_half and (features["border"] <= gap or
                     features["peak"] > np.log(.3 / .7) and features["gap"] <= gap):
        return True
    return (features[rule + "_xy"] >= 1.75 or features[rule + "_z"] >= 12.5
            or features["min_abs_score"] < gap)
