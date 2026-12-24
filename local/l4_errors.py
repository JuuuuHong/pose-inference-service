"""원격 검증 결과를 공식 연습 정답과 비교한다. 사진 식별자·개별 좌표를 저장하지 않는다."""
import argparse
from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path

import l4_bundle
import l4_session
import l4_sweep
from practice_loadtool_v1.loadtool import mean_dist, pct


def distances(predictions, answers):
    result = []
    for pair, reference in zip(predictions, answers, strict=True):
        xy, xyz = pair
        if any(len(a) != 133 or any(len(p) != width or any(
                type(value) not in (float, int) or not math.isfinite(value) for value in p) for p in a)
               for a, width in ((xy, 2), (xyz, 3))):
            raise ValueError("평균 오차 집계에는 유효한 관절 좌표가 필요합니다.")
        result.append((mean_dist(xy, reference["k2"]), 1000 * mean_dist(xyz, reference["k3"])))
    return result


def quantiles(values):
    ordered = sorted(values)
    if not ordered or not all(math.isfinite(value) and value >= 0 for value in ordered):
        raise ValueError("유효한 오차나 지연 표본이 없습니다.")
    return {**{f"p{i}": round(pct(ordered, i), 6) for i in (50, 95, 99)},
            "max": round(ordered[-1], 6)}


def analyze(metrics, tol):
    xt, zt = tol["keypoints_2d_px"], tol["keypoints_3d_mm"]
    if min(xt, zt) <= 0 or not all(math.isfinite(v) for v in (xt, zt)):
        raise ValueError("정답 허용 범위가 잘못되었습니다.")
    summary = {}
    wrong = {}
    for key, data in metrics.items():
        x, z = zip(*data, strict=True)
        ratio = [max(a / xt, b / zt) for a, b in data]
        bad = {i for i, v in enumerate(ratio) if v > 1}
        wrong[key] = bad
        # 기준값은 등호 포함이다. 반올림한 요약으로 재판정하지 않는다.
        summary[key] = dict(n=len(ratio), wrong=len(bad),
                            xy_only=sum(a > xt and b <= zt for a, b in data),
                            xyz_only=sum(a <= xt and b > zt for a, b in data),
                            both=sum(a > xt and b > zt for a, b in data),
                            within_last_tenth=sum(.9 <= v <= 1. for v in ratio),
                            mean_px=quantiles(x), mean_mm=quantiles(z), worst_fraction=quantiles(ratio))
    if not summary or len({v["n"] for v in summary.values()}) != 1:
        raise ValueError("같은 사진 수의 검증 기록이 필요합니다.")
    overlap = [dict(a=a, b=b, same_failures=len(wrong[a] & wrong[b]),
                    a_only=len(wrong[a] - wrong[b]), b_only=len(wrong[b] - wrong[a]))
               for a, b in combinations(sorted(wrong), 2)]
    counts = Counter(i for bad in wrong.values() for i in bad)
    return dict(summary=summary, overlap=overlap, distinct_wrong=len(counts),
                wrong_run_histogram=dict(sorted(Counter(counts.values()).items())))


def collect(folder, bundle):
    manifest = l4_bundle.verify(bundle)
    report = l4_session.collect(folder, manifest)
    answers, tol = l4_bundle.answers()
    metrics = {}
    for key, row in report["scores"].items():
        if row["kind"] != "validation":
            continue
        raw = l4_sweep.read(folder / (key + ".json.gz"))
        if (raw["state"] != report["state"] or raw["key"] != key or row["bad_format"]
                or row["n"] != len(answers) or raw["task"]["kind"] != "validation"):
            raise ValueError("완전한 동일 순서의 좌표 검증 기록을 확인하세요.")
        metrics[key] = distances(raw["data"]["predictions"], answers)
    if not metrics:
        raise ValueError("전체 사진을 처리한 기록이 없습니다.")
    results = analyze(metrics, tol)
    for key, row in results["summary"].items():
        score = report["scores"][key]
        if score["wrong"] != row["wrong"]:
            raise ValueError("집계와 공식 판정이 일치하지 않습니다.")
        row.update(correct=score["correct"], images_per_second=round(score["images_per_second"], 5),
                   timeouts=score["timeouts"], p95_batch_ms=round(score["p95_ms"], 4),
                   batch=score["batch"], partial_images=score["partial_images"])
    return dict(state=report["state"], complete=report["complete"], checked=report["checked"],
                tolerance=tol, **results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    print(json.dumps(collect(args.results, args.bundle), ensure_ascii=False, allow_nan=False, indent=2))
