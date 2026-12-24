"""반복 요청을 원본 사진별로 모아 응답 편중과 판정 불확실성을 집계한다."""
from collections import Counter
from dataclasses import dataclass
import math
from statistics import NormalDist


NOTE = (
    "명세 5장에 따라 10초 이내 200의 오답도 정확도 분모에 포함했다. 실패는 성공률 분모에만 포함했다. "
    "단계별 95% 표시는 해당 표본의 진단이며 자격 판정을 대체하지 않는다. "
    "사진 균등 정확도는 한 번이라도 판정된 원본별 정확도의 평균이다. "
    "미판정 원본을 전부 오답 또는 정답으로 놓은 범위는 관측된 원본 평균을 고정한 민감도 분석이다. "
    "95% 구간은 원본을 하나씩 통째로 뺀 잭나이프 표준오차와 정규근사를 사용했다. "
    "분산이 0이거나 원본이 2장 미만이면 구간을 표시하지 않는다. "
    "사진 간 독립을 가정하며 시간대·고정 순서·엔진 재빌드·다중 비교·비공개 표본의 차이는 반영하지 못한다. "
    "과대·과소 표집은 전체 발송에서 차지하는 비율과 판정에서 차지하는 비율을 비교했다. "
    "균일 무작위 기대치는 판정 건수를 고정하고 전체 발송 요청 중 무작위 비복원 추출을 가정했다. "
    "혼잡 전수와의 차이는 같은 사진에 대한 기술 통계다. 거절한 요청의 실제 정답 여부와 인과관계는 알 수 없다."
)


def ratio(n, d):
    return n / d if d else None


def cluster_interval(pairs, bounds=(0., 1.)):
    """원본별 분자와 분모의 쌍에서 전체 비율과 원본 삭제 95% 구간을 계산한다."""
    sample = [(a, b) for a, b in pairs if b]
    k = len(sample)
    numerator = math.fsum(a for a, _ in sample)
    denominator = sum(b for _, b in sample)
    point = ratio(numerator, denominator)
    info = dict(rate=point, photos=k, ci95=None)
    if k < 2:
        return info
    deleted = [(numerator - a) / (denominator - b) for a, b in sample]
    center = math.fsum(deleted) / k
    se = math.sqrt((k - 1) / k * math.fsum((value - center) ** 2 for value in deleted))
    # 수치 반올림으로 생긴 극소 분산까지 구간으로 표시하지 않는다.
    if se > 1e-14:
        half_width = NormalDist().inv_cdf(.975) * se
        info["ci95"] = [max(bounds[0], point - half_width), min(bounds[1], point + half_width)]
    return info


@dataclass(slots=True)
class Photo:
    sent: int = 0
    judged: int = 0
    correct: int = 0
    rejected_503: int = 0

    @property
    def wrong(self):
        return self.judged - self.correct


def totals(photos):
    n = sum(p.sent for p in photos)
    j = sum(p.judged for p in photos)
    c = sum(p.correct for p in photos)
    return dict(photos_offered=sum(p.sent > 0 for p in photos),
                photos_judged=sum(p.judged > 0 for p in photos),
                photos_with_wrong=sum(p.wrong > 0 for p in photos),
                sent=n, judged=j, correct=c, wrong=j - c, failed=n - j,
                http_503=sum(p.rejected_503 for p in photos),
                judged_rate=ratio(j, n), accuracy=ratio(c, j), success_rate=ratio(c, n))


def _expected_covered(sent, judged, frequency):
    # 발송 기회가 서로 다를 때도 적용되는 초기하분포의 0건 확률이다.
    if frequency > sent - judged:
        return 1.
    return 1. - math.prod((sent - judged - i) / (sent - i) for i in range(frequency))


def _dispersion(photos, row):
    sent, judged = row["sent"], row["judged"]
    freq = Counter(p.sent for p in photos)
    expected = sum(n * _expected_covered(sent, judged, f) for f, n in freq.items())
    result = dict(never_judged=len(photos) - row["photos_judged"],
                  coverage=ratio(row["photos_judged"], len(photos)),
                  expected_covered_uniform=expected,
                  repeated_judgments=judged - row["photos_judged"],
                  repeated_photos=sum(p.judged > 1 for p in photos),
                  photos_with_correct=sum(p.correct > 0 for p in photos),
                  photos_mixed=sum(bool(p.correct and p.wrong) for p in photos),
                  photos_only_wrong=sum(p.wrong > 0 and not p.correct for p in photos),
                  photos_wrong_repeated=sum(p.wrong > 1 for p in photos),
                  photos_with_failure=sum(p.sent > p.judged for p in photos),
                  photos_only_503=sum(p.sent == p.rejected_503 for p in photos),
                  sent_range=[min(freq), max(freq)] if freq else None,
                  judged_range=[min(p.judged for p in photos), max(p.judged for p in photos)] if photos else None,
                  sampling=None)
    if judged:
        # 정수 교차곱으로 기대 판정 몫과 실제 몫의 대소를 정확히 비교한다.
        delta = [p.judged * sent - p.sent * judged for p in photos]
        result["sampling"] = dict(under=sum(d < 0 for d in delta), over=sum(d > 0 for d in delta),
                                  equal=delta.count(0),
                                  total_variation=sum(abs(d) for d in delta) / (2 * sent * judged),
                                  kish_effective_photos=judged ** 2 / sum(p.judged ** 2 for p in photos))
    return result


def compare(photos, direct):
    """직접 추론 정확도 변화 중 발송 구성·판정 구성·응답 결과 차이를 분리한다."""
    if len(photos) != len(direct) or any(type(v) is not bool for v in direct):
        raise ValueError("동일 순서로 전수 판정한 원본별 결과가 필요합니다.")
    by_label = {flag: totals([p for p, ok in zip(photos, direct) if ok is flag]) for flag in (True, False)}
    ok = by_label[True]
    all_rows = totals(photos)
    direct_all = sum(direct) / len(direct)
    sent = ratio(ok["sent"], all_rows["sent"])
    judged = ratio(ok["judged"], all_rows["judged"])
    missed = ratio(ok["failed"], all_rows["failed"])
    # 서로 대응하는 두 판정을 같은 사진에서 함께 제외한다.
    changed = cluster_interval(((p.correct - p.judged * good, p.judged)
                                for p, good in zip(photos, direct)), (-1., 1.))
    return dict(direct_accuracy=direct_all, direct_if_sent_mix=sent, direct_if_judged_mix=judged,
                direct_if_failed_mix=missed,
                offered_delta=sent - direct_all if sent is not None else None,
                selection_delta=judged - sent if judged is not None else None,
                paired_http_delta=changed, direct_correct=ok, direct_wrong=by_label[False])


class Traffic:
    """원본별 건수만 누적한다. 좌표와 요청 식별자는 저장하지 않는다."""
    def __init__(self, count):
        if type(count) is not int or count < 1:
            raise ValueError("원본 수를 확인하세요.")
        self.photos = [Photo() for _ in range(count)]
        self.status = Counter()
        self.outcomes = Counter()

    def add(self, index, status, outcome):
        if type(index) is not int or not 0 <= index < len(self.photos):
            raise ValueError("원본 범위를 벗어난 측정입니다.")
        if outcome not in ("ok", "wrong", "bad_format", "id_mismatch", "timeout", "conn_error", "http_error"):
            raise ValueError("알 수 없는 판정입니다.")
        judged = outcome in ("ok", "wrong", "bad_format", "id_mismatch")
        if judged != (status == 200 and outcome != "timeout"):
            raise ValueError("HTTP 상태와 판정이 맞지 않습니다.")
        p = self.photos[index]
        p.sent += 1
        p.judged += judged
        p.correct += outcome == "ok"
        p.rejected_503 += status == 503
        self.status[str(status)] += 1
        self.outcomes[outcome] += 1

    def check(self, expected):
        row = totals(self.photos)
        if (any(row[k] != expected[k] for k in ("sent", "correct", "judged", "wrong", "failed", "http_503",
                                                "accuracy", "success_rate"))
                or self.status != Counter({str(k): v for k, v in expected["status_codes"].items()})
                or "counts" in expected and self.outcomes != Counter(expected["counts"])):
            raise ValueError("원본별 집계와 기존 연습 판정 합계가 다릅니다.")

    def report(self, *, direct=None, quartiles=None):
        offered = [p for p in self.photos if p.sent]
        row = totals(offered)
        judged, correct = row["judged"], row["correct"]
        request = cluster_interval((p.correct, p.judged) for p in offered)
        equal = cluster_interval((p.correct / p.judged, 1) for p in offered if p.judged)
        success = cluster_interval((p.correct, p.sent) for p in offered)
        if offered:
            observed = math.fsum(p.correct / p.judged for p in offered if p.judged)
            missing = len(offered) - row["photos_judged"]
            equal["unjudged_bounds"] = [observed / len(offered), (observed + missing) / len(offered)]
        lower = request["ci95"][0] if request["ci95"] else None
        risk = dict(at_least_95=100 * correct >= 95 * judged if judged else None,
                    fixed_judged_headroom=judged // 20 - row["wrong"] if judged else None,
                    ci_lower_at_least_95=lower >= .95 if lower is not None else None)
        row.update(pool=len(self.photos), status_codes=dict(self.status), counts=dict(self.outcomes),
                   dispersion=_dispersion(offered, row), request_accuracy=request, equal_photo_accuracy=equal,
                   request_success=success, diagnostic=risk)
        if direct:
            row["comparisons"] = {name: compare(self.photos, values) for name, values in direct.items()}
        if quartiles is not None:
            if len(quartiles) != len(self.photos) or set(quartiles) != set(range(4)):
                raise ValueError("전수 사진의 크기 구간이 올바르지 않습니다.")
            row["jpeg_quartiles_ascending"] = [totals([p for p, q in zip(self.photos, quartiles) if q == i])
                                               for i in range(4)]
        return row
