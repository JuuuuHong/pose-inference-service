"""한 워커의 실제 37분 기록을 구간별 발송, 판정, 10초 창 합계와 대조한다."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean

if __package__:
    from . import sustained_http as bench
else:
    import sustained_http as bench


TOTALS = ("planned", "sent", "finished", "correct", "wrong", "failed", "judged", "http_503", "http_504")


def validate(row, expected):
    """클라이언트에서 완전히 발송한 구간만 처리량 비교에 사용한다. 503은 실패로 남긴다."""
    if any(type(row[k]) is not int or row[k] < 0 for k in TOTALS):
        raise ValueError("집계 건수가 올바르지 않습니다.")
    if (not row["schedule_ok"] or row["pending"] or row["late_over_1s"] or row["unsent"]
            or row["dropped_capacity"] or not 0 <= row["max_send_lag_ms"] <= 1000
            or not row["sent"] == row["finished"] == row["planned"] == expected):
        raise ValueError("전송 일정 미달 또는 미완료 요청이 있습니다.")
    counts = row["counts"]
    if (set(counts) != set(bench.reference().OUTCOMES)
            or any(type(n) is not int or n < 0 for n in counts.values())
            or sum(counts.values()) != expected or counts["ok"] != row["correct"]
            or counts["wrong"] + counts["bad_format"] + counts["id_mismatch"] != row["wrong"]
            or row["correct"] + row["wrong"] != row["judged"] or row["judged"] + row["failed"] != expected):
        raise ValueError("정답·오답·실패 내역의 합계가 다릅니다.")
    codes = {str(k): n for k, n in row["status_codes"].items()}
    if (any(type(n) is not int or n < 0 for n in codes.values()) or sum(codes.values()) > expected
            or row["judged"] > codes.get("200", 0) or row["http_503"] != codes.get("503", 0)
            or row["http_504"] != codes.get("504", 0)):
        raise ValueError("HTTP 상태 집계가 판정과 일치하지 않습니다.")
    if (row["accuracy"] != (row["correct"] / row["judged"] if row["judged"] else None)
            or row["success_rate"] != (row["correct"] / expected if expected else None)):
        raise ValueError("정확도 또는 성공률의 분모가 잘못됐습니다.")
    values = [row[f"p{q}_ms"] for q in (50, 95, 99)]
    if row["correct"]:
        if (not all(type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 10000 for v in values)
                or values != sorted(values)):
            raise ValueError("정답의 지연 백분위가 올바르지 않습니다.")
    elif any(v is not None for v in values):
        raise ValueError("정답이 없는 구간입니다.")


def reconcile(total, parts):
    for field in TOTALS:
        if total[field] != sum(r[field] for r in parts):
            raise ValueError(f"전체 합계와 세부 구간 합계가 다릅니다. {field}")
    for key in ("counts", "status_codes"):
        merged = Counter()
        for part in parts:
            merged.update({str(k): count for k, count in part[key].items()})
        if merged != Counter({str(k): count for k, count in total[key].items()}):
            raise ValueError(f"세부 판정 결과가 합계와 다릅니다. {key}")


def review(report):
    plan = report["plan"]
    if (report["state"] != "finished" or not report["schedule_ok"] or report["interval_s"] != 10
            or report["elapsed_s"] < plan["seconds"] or plan != bench.describe(plan["worker_index"])):
        raise ValueError("유효한 37분 전체 일정과 10초 단위 최종 결과가 필요합니다.")
    windows = iter(report["windows"])
    summaries = []
    for part, row, config in zip(bench.segments(plan["worker_index"]), report["stages"], plan["stages"], strict=True):
        if any(row[key] != val for key, val in config.items()):
            raise ValueError("구간 정보와 계획이 다릅니다.")
        validate(row, part.before(part.seconds))
        blocks = []
        for t in range(0, part.seconds, 10):
            window = next(windows, None)
            if window is None or (window["stage"], window["start_s"], window["seconds"]) != (part.name, part.start + t, 10):
                raise ValueError("10초 창 누락 또는 시간 순서 오류입니다.")
            validate(window, part.before(t + 10) - part.before(t))
            blocks.append(window)
        reconcile(row, blocks)
        missed = [w for w in blocks if w["correct"] * 100 < w["planned"] * 99]
        throughput = [w["correct"] / w["seconds"] for w in blocks]
        summaries.append(dict(**row, correct_rps=row["correct"] / part.seconds,
                              below_99_windows=len(missed), windows=len(blocks),
                              first_miss_s=missed[0]["start_s"] - part.start if missed else None,
                              last_miss_end_s=missed[-1]["start_s"] + 10 - part.start if missed else None,
                              first_10s_rps=throughput[0], last_10s_rps=throughput[-1],
                              min_10s_rps=min(throughput), max_10s_rps=max(throughput)))
    if next(windows, None) is not None:
        raise ValueError("일정을 벗어난 추가 기록입니다.")
    measured = report["measured"]
    validate(measured, plan["measured_planned"])
    included = [r for r in summaries if r["included"]]
    reconcile(measured, included)
    if report["all_correct"] != all(r["correct"] == r["planned"] for r in summaries):
        raise ValueError("전건 정답 여부와 세부 결과가 다릅니다.")
    processed = sum(int(batch) * n for batch, n in report["batches"].items())
    if not sum(r["judged"] for r in summaries) <= processed <= plan["planned"]:
        raise ValueError("실제 추론 배치 수가 응답 건수와 맞지 않습니다.")
    policy = report.get("policy", "static")
    bench.check_policy(policy, report["batch"], report["queue"])
    admission_ms = report.get("admission_ms", 0)
    if type(admission_ms) is not int or not 0 <= admission_ms <= 2000:
        raise ValueError("접수 대기 값이 범위를 벗어났습니다.")
    lanes = report.get("lanes", {"main": processed})
    if (sum(lanes.values()) != processed or not lanes.keys() <= {"main", "low"}
            or any(type(v) is not int or v < 0 for v in lanes.values())
            or (policy != "adaptive8" and lanes.get("low"))
            or (policy == "adaptive8" and not all(lanes.get(k) for k in ("main", "low")))):
        raise ValueError("실제 실행한 경로와 입력 건수를 대조할 수 없습니다.")
    # 인스턴스 강제 종료가 없으므로 5개 구간을 모두 사용하며 공식 점수는 만들지 않는다.
    return dict(mode="single_worker_loopback", settings=report["settings"], worker_index=plan["worker_index"],
                seconds=report["elapsed_s"], schedule_ok=True, all_correct=report["all_correct"],
                policy=policy, lanes=lanes, retries=report.get("retries", {}), admission_ms=admission_ms,
                batch=report["batch"], queue=report["queue"], batches=report["batches"],
                peak_inflight=report["peak_inflight"], measured=measured, stages=summaries,
                five_stage_success_mean=mean(r["success_rate"] for r in included),
                note="8대 균등 배분을 가정해 한 대만 실측했다. 실제 AWS 장애·복구·비용과 공식 점수는 미측정이다.")


def compare(reports):
    if not reports:
        raise ValueError("최소 하나의 완료 기록이 필요합니다.")
    summaries = [review(r) for r in reports]
    if len({(s["worker_index"], s["settings"].get("seed"), s["settings"].get("photos"),
             s["settings"].get("device")) for s in summaries}) != 1:
        raise ValueError("동일한 워커와 사진, 장치에서 측정한 기록으로만 비교하세요.")
    return dict(runs=summaries, exact_runs=[i for i, s in enumerate(summaries) if s["all_correct"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(compare([json.loads(p.read_text()) for p in args.reports]), ensure_ascii=False,
                     indent=2, allow_nan=False))
