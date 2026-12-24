"""원본 대조를 끝낸 L4 정책만 모아 동일한 시험 길이 안에서 비교한다."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path


RATES = dict(low=1, normal=21, loss=24, **{"return": 21, "high": 209, "peak": 750,
                                       "t-before": 21, "t-loss": 24, "t-return": 21})
FIELDS = ("sent", "correct", "wrong", "failed")
CONTINUOUS = ("t-before", "t-loss", "t-return")


def counts(rows):
    return {k: sum(r[k] for r in rows) for k in FIELDS}


def observed(evidence):
    checks = list(evidence["validations"].values())
    trial = evidence["trial"]
    samples = trial["samples"]
    if len(checks) != 1 or set(samples) != set(RATES):
        raise ValueError("직접 비교 하나와 전체 HTTP 구간이 필요합니다.")
    v = checks[0]
    busy = v.get("busy")
    if busy is not None and (not isinstance(busy, dict) or busy["n"] != 1000
            or busy["batch"] != v["batch"] or busy["correct"] + busy["wrong"] != busy["n"]
            or min(busy["correct"], busy["wrong"], busy["timeouts"]) < 0
            or busy["accuracy"] != busy["correct"] / busy["n"]
            or not math.isfinite(busy["images_per_second"]) or busy["images_per_second"] <= 0):
        raise ValueError("혼잡 경로 전수 검사의 정답과 배치가 다릅니다.")
    if (v["n"] != 1000 or v["n"] != v["correct"] + v["wrong"] or v["wrong"] < 0 or v["correct"] < 0
            or v["accuracy"] != v["correct"] / 1000 or v["batch"] != trial["policy"]["batch"]
            or not math.isfinite(v["images_per_second"]) or v["images_per_second"] <= 0):
        raise ValueError("직접 실행의 정답 또는 배치가 다릅니다.")
    length = samples["peak"]["seconds"]
    if length not in (2, 10):
        raise ValueError("비교할 수 없는 최고 부하 측정 길이입니다.")
    for k, sample in samples.items():
        duration = (10 if k in CONTINUOUS else
                    2 if length == 2 else 4 if k == "low" else 10 if k in ("high", "peak") else 8)
        if (sample["rps"] != RATES[k] or sample["seconds"] != duration
                or any(type(sample[f]) is not int or sample[f] < 0 for f in FIELDS)
                or sample["sent"] != duration * RATES[k]
                or sample["correct"] + sample["wrong"] + sample["failed"] != sample["sent"]):
            raise ValueError("요청 수 또는 시간표가 다릅니다. " + k)
    transition = counts([samples[k] for k in CONTINUOUS])
    independent = counts([r for k, r in samples.items() if k not in CONTINUOUS])
    judged = sum(r["correct"] + r["wrong"] for r in samples.values())
    wrong = transition["wrong"] + independent["wrong"]
    failures = independent["failed"] + transition["failed"]
    extra = (dict(busy_correct=busy["correct"], busy_rate=round(busy["images_per_second"], 4),
                  busy_timeouts=busy["timeouts"]) if busy else {})
    return dict(batch=v["batch"], validation_correct=v["correct"], **extra,
                direct_rate=round(v["images_per_second"], 4), timeouts=v["timeouts"],
                transition=transition, peak=samples["peak"], high=samples["high"], independent=independent,
                http_accuracy=(judged - wrong) / judged if judged else None, http_failed=failures, http_wrong=wrong,
                perfect=not (failures or wrong or v["wrong"] or v["timeouts"] or evidence["blocked_by"]
                             or busy and (busy["wrong"] or busy["timeouts"])))


def assess(report):
    state = report["source_state"]
    if (report["mode"] != "local_fleet_projection_only" or state["mode"] != "L4"
            or report["package_verified"] is not True or report["raw_rechecked"] <= 0
            or report["scored_requests"] != 2359500):
        raise ValueError("검증된 L4 원본을 이용한 모의 계산만 지원합니다.")
    guard = [x for x in report["rows"] if x["fleet"] == "guard8"]
    if Counter(x["candidate"] for x in guard) != Counter(report["evidence"].keys()):
        raise ValueError("8대 시작 정책과 실측 기록이 일치하지 않습니다.")
    for x in guard:
        candidate = x["candidate"]
        source = report["evidence"][candidate]
        info = observed(source)
        if state["suite"] in ("routed", "dual", "surge", "reserve") and "busy_correct" not in info:
            raise ValueError("혼잡 경로의 직접 전수 검사가 없습니다.")
        if x["cases"] != 20 or x["all_gradable"] is not (x["eligible"] == x["cases"]):
            raise ValueError("비교한 시나리오가 다릅니다.")
        ok = (x["all_gradable"] and info["validation_correct"] >= 950 and info["timeouts"] == 0
              and info.get("busy_correct", 1000) >= 950 and info.get("busy_timeouts", 0) == 0
              and (info["http_accuracy"] or 0) >= .95)
        yield dict(id=state["suite"] + "/" + candidate, name=source["name"],
                   simulated_mean=x["mean_score_range"] if ok else None,
                   simulated_worst=x["worst_score"] if ok else None,
                   cases=x["cases"], eligible=x["eligible"], comparable=ok,
                   peak_correct_per_s=round(info["peak"]["correct"] / info["peak"]["seconds"], 2), **info)


def compare(reports):
    rows, sources = [], {}
    for report in reports:
        key = report["source_state"]["suite"]
        if key in sources:
            raise ValueError("같은 계열의 측정이 중복됐습니다.")
        sources[key] = dict(bundle=report["source_state"]["bundle"], records=report["raw_rechecked"],
                            complete=report["source_complete"], included=len(report["evidence"]),
                            excluded=sorted(report["excluded"]))
        rows.extend(assess(report))
    results = {}
    for length in sorted({r["peak"]["seconds"] for r in rows}):
        group = [r for r in rows if r["peak"]["seconds"] == length]
        valid = [r for r in group if r["comparable"]]

        def best(key, subset=valid):
            return min(subset, key=lambda r: (-key(r), r["http_wrong"], r["id"]))["id"] if subset else None

        results[str(length)] = dict(policies=len(group), comparable=len(valid),
                                    most_peak_correct=best(lambda r: r["peak"]["correct"]),
                                    most_transition_correct=best(lambda r: r["transition"]["correct"]),
                                    highest_worst_case=best(lambda r: r["simulated_worst"]),
                                    fastest_fully_correct_direct=best(
                                        lambda r: r["direct_rate"], [r for r in valid if r["validation_correct"] == 1000]),
                                    perfect=[r["id"] for r in valid if r["perfect"]])
    return dict(mode="local_comparison", sources=sources, by_peak_seconds=results, rows=rows,
                notes=["같은 연습 사진이 여러 번 나타날 수 있어 서로 다른 표본으로 합산하지 않는다.",
                       "직접·HTTP 정확도 각 95%와 모의 20조건을 모두 통과한 정책끼리만 비교한다.",
                       "독립 최고 부하의 시간별로 구분한다. 서버는 8대로 시작한다. 추정 점수는 공식 채점이 아니다.",
                       "한 건이라도 오답 또는 실패가 있으면 전수 통과 목록에 포함하지 않는다."])


def load(paths):
    reports, hashes = [], {}
    for path in paths:
        content = path.read_bytes()
        reports.append(json.loads(content))
        hashes[reports[-1]["source_state"]["suite"]] = sha256(content).hexdigest()
    return dict(compare(reports), sha256=hashes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path, nargs="+")
    print(json.dumps(load(p.parse_args().reports), ensure_ascii=False, allow_nan=False))
