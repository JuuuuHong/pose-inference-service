"""직접 실행 정답이 실제 HTTP에서 바뀌는 빈도를 요청별 배치 크기에 따라 센다."""
from collections import Counter
import l4_score as scorer


def summarize(data, direct, answers, tolerance):
    """좌표 및 사진 식별자를 보존하지 않는다. 단순 포함 관계로 원인을 단정하지 않는다."""
    if len(direct) != len(answers):
        raise ValueError("전수 검사와 정답의 사진 수가 다릅니다.")
    metrics = {}
    failures = Counter()
    for size, (idx, status, ms, xy, xyz) in zip(data["request_batches"], data["records"], strict=True):
        if ms > scorer.LIMIT_MS or status != 200:
            failures[str(status)] += 1
            continue
        if not 1 <= size <= 32 or not 0 <= idx < len(direct):
            raise ValueError("정답 판정에 필요한 사진 순서나 배치 크기가 다릅니다.")
        before = (direct[idx][0] <= tolerance["keypoints_2d_px"] and
                  direct[idx][1] <= tolerance["keypoints_3d_mm"])
        outcome = scorer._judge((xy, xyz), answers[idx], tolerance)
        tag = ("both_correct" if before else "recovered") if outcome == "ok" else (
            "new_wrong" if before else "both_wrong")
        row = metrics.setdefault(str(size), Counter(both_correct=0, recovered=0, new_wrong=0, both_wrong=0))
        row[tag] += 1
    if sum(sum(r.values()) for r in metrics.values()) + sum(failures.values()) != data["planned"]:
        raise ValueError("전체 발송 수가 배치별 집계와 다릅니다.")
    return dict(judged_by_batch={k: dict(v) for k, v in metrics.items()}, failed_by_status=dict(failures))
