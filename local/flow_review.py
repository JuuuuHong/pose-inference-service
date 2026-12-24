"""T8의 검증된 루프백 부하에서 모델 작업량과 응답 대기를 분리한다."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import l4_flow as suite
import l4_flow_report as evidence
import l4_focus_report as report


NOTES = (
    "l4_focus_report.collect와 l4_flow_report.check_evidence로 묶음·실행·배치·시간·로컬 판정을 검증한다. "
    "부분 결과의 누락 항목은 0점으로 대체하지 않는다.",
    "직접 측정은 디코딩과 모델 전체만 기록한다. 전환의 모델·서버 시간은 전체 30초 합산이며 구간별 판정은 별개다.",
    "작업 시간은 호스트 호출 경과 시간이다. 검출 D와 관절 P는 분리 시 각 tail 포함, 직렬 시 공통 tail은 별도다. "
    "비중은 작업 시간 합계 기준이다. CUDA 연산이나 GPU 사용률은 확인할 수 없다.",
    "분리 워커의 동시 실행 시간은 모든 모델 호출이 HTTP 200으로 끝나면 max(0,D+P-경과시간-0.001ms) 이상, "
    "min(D,P) 이하다. 구간 포함 여부가 불확실하면 하한은 0이다. 직렬 또는 한 배치면 중첩은 없다.",
    "모델 처리량 상한은 같은 배치 구성과 단계별 시간이 유지되고 대기·입출력 비용이 없을 때의 값이다. "
    "초당 장수는 1000×모델 처리 장수÷(직렬 작업 시간 합 또는 분리 워커 시간 최댓값)이다. "
    "한 단계 제거 시 남은 비용으로 재계산한다. 배수는 이론 상한끼리의 비율이다. "
    "covers_offered는 이 상한이 발송률(전환은 평균) 이상인지 표시한다. 실제 수락·정답을 보장하지 않는다.",
    "장당 작업 시간은 배치 시간 합계를 처리 장수로 나눈다. 동일 엔진 직접 측정과의 차이에는 배치 구성과 "
    "동시 실행, 계측 비용이 포함된다. 채움률은 실제 장수÷(배치 수×최대 크기)다.",
    "수락 지표는 오답을 포함하는 HTTP 200이다. 503은 즉시 거절 외의 오류도 포함할 수 있다. "
    "judged는 기한 안에 판정한 건수, failed는 나머지다. "
    "모델 실행 장수와 200 응답을 별도 표시한다. 정책 간 정답 차이는 판정 건수 차이에서 오답 차이를 뺀 값이다.",
    "HTTP 200 평균 분해에서 detector_wait는 inference_wait에 포함된다. decode는 디코딩 대기도 포함하고 "
    "response는 응답 생성까지다. 잔차에는 미계측 서버 작업, 루프백 전송, 클라이언트 수신과 파싱이 섞인다. "
    "서버 p95는 히스토그램 상한이다. 서로 다른 단계의 분위수는 합하지 않는다.",
    "모든 모델 처리 장수가 200 응답에 대응할 때 요청당 워커 시간은 Σ(배치 크기×해당 호출 시간)÷응답 수다. "
    "추론 대기에서 이 시간을 뺀 값에는 워커 스케줄링과 이벤트 루프 재개 지연 등이 들어간다.",
)


def _client(data):
    # 검증과 같은 원본을 한 번만 읽고 응답 좌표는 보관하지 않는다.
    values = [ms for _, status, ms, _, _ in data["records"] if status == 200]
    if not values:
        return None
    return dict(count=len(values), mean_ms=math.fsum(values) / len(values), **report.scorer._percentiles(values))


def _workers(row, http_200, offered):
    split = row["policy"]["two_stage"]
    sizes = row["batches"]
    calls = sum(sizes.values())
    images = sum(int(n) * k for n, k in sizes.items())
    matched = images == http_200
    maximum = row["batch"]
    if not images or images > calls * maximum:
        raise ValueError("모델에 전달한 장수와 배치 한도가 맞지 않습니다.")
    batches = dict(count=calls, images=images, mean_size=images / calls, fill=images / (calls * maximum),
                   full_image_fraction=maximum * sizes.get(str(maximum), 0) / images, by_size=sizes)

    # 한 배치의 지연은 그 배치의 각 요청이 경험한다. 실행 비용에는 한 번만 합산한다.
    ops, times, weighted = Counter(), Counter(), Counter()
    by_size = {n: Counter() for n in sizes}
    for worker, buckets in row["step_times"]["model"].items():
        for n, bucket in buckets.items():
            for op, stats in bucket["operations"].items():
                if op == "total":
                    continue
                stage = worker
                if not split:
                    stage = next((s for s, names in evidence.STEPS.items() if op in names), "tail")
                ms = stats["sum_ms"]
                times[stage] += ms
                weighted[stage] += int(n) * ms
                by_size[n][stage] += ms / bucket["images"]
                ops[worker + "_tail" if op == "tail" else op] += ms
    det, pose, tail = (times[s] for s in ("det", "pose", "tail"))
    work = det + pose + tail
    base = max(det, pose) if split else work
    wall = row["elapsed_s"] * 1000
    # 전체 경과 시간은 마이크로초 단위로 반올림되어 있다.
    if not work or (matched and base > wall + .001):
        raise ValueError("워커 실행 시간이 유효한 경과 시간 범위를 벗어났습니다.")
    lower = max(0., work - wall - .001) if split and matched else 0.
    upper = min(det, pose) if split and calls > 1 else 0.
    if lower > upper + 1e-7:
        raise ValueError("호스트 실행 중첩 범위가 모순됩니다.")

    def ceiling(ms):
        if not ms:
            return None
        rps = 1000 * images / ms
        return dict(images_per_s=rps, vs_ideal_x=base / ms, covers_offered=rps >= offered)

    bounds = dict(ideal=ceiling(base), without_det=ceiling(pose + tail), without_pose=ceiling(det + tail))
    workers = dict(work_ms=work, stage_ms=dict(times), stage_share={s: t / work for s, t in times.items()},
                   op_ms=dict(ops), work_ms_per_image=work / images, stage_ms_per_image_by_size=by_size,
                   overlap_ms=dict(lower=min(lower, upper), upper=upper, all_matched=matched),
                   ceiling=bounds)
    waits = {s: total / images for s, total in weighted.items()} if matched else None
    return batches, workers, waits


def _latency(row, client, waits):
    if client is None:
        return None
    stats = row["step_times"]["http"]["200"]
    if client["count"] != stats["count"]:
        raise ValueError("서버와 클라이언트의 HTTP 200 수가 다릅니다.")
    ops = stats["operations"]
    means = {key: value["mean_ms"] for key, value in ops.items()}
    total = sum(v for k, v in means.items() if k != "detector_wait")
    if (means.get("detector_wait", 0) > means["inference_wait"] + .001
            or total > client["mean_ms"] + .001):
        raise ValueError("응답 생성 또는 검출 대기가 해당 상위 시간보다 깁니다.")
    result = dict(client_200=client, server_mean_ms=total, unobserved_mean_ms=client["mean_ms"] - total,
                  server_step_mean_ms=means, server_step_p95_ms={k: v["p95_ms"] for k, v in ops.items()})
    if waits is not None:
        result["worker_wait_mean_ms"] = waits
        result["inference_gap_mean_ms"] = means["inference_wait"] - sum(waits.values())
        if "detector_wait" in means:
            d = means["detector_wait"] - waits["det"]
            result["det_gap_mean_ms"] = d
            result["post_det_gap_mean_ms"] = result["inference_gap_mean_ms"] - d
        if min(result["inference_gap_mean_ms"], result.get("det_gap_mean_ms", 0),
               result.get("post_det_gap_mean_ms", 0)) < -.001:
            raise ValueError("워커 실행 시간이 해당 요청의 추론 대기보다 깁니다.")
    return result


COUNTS = ("sent", "judged", "correct", "wrong", "bad_format", "failed", "http_503", "http_504",
          "timeouts", "transport_errors")


def _flow(row, client):
    parts = row.get("stages", [row])
    counts = {k: sum(part[k] for part in parts) for k in COUNTS}
    counts["http_200"] = client["count"] if client else 0
    seconds = sum(part["seconds"] for part in parts)
    elapsed = row["elapsed_s"]
    if not math.isfinite(elapsed) or elapsed < seconds:
        raise ValueError("전환 또는 HTTP 경과 시간이 계획 시간보다 짧습니다.")
    offered = counts["sent"] / seconds
    batches, workers, waits = _workers(row, counts["http_200"], offered)
    policy, = (k for k, p in suite.flow_runtime.policies(row["name"]) if p == row["policy"])
    sections = [{k: part[k] for k in ("stage", "rps", "seconds", *COUNTS, "p50_ms", "p95_ms", "p99_ms")}
                for part in parts]
    return dict(name=row["name"], placement_id=row["placement_id"], policy=policy, batch=row["batch"],
                stage=row.get("stage", "transition"), sections=sections, counts=counts,
                elapsed_s=elapsed, drain_ms=1000 * (elapsed - seconds), offered_rps=offered,
                max_send_lag_ms=max(p["max_send_lag_ms"] for p in parts),
                judged_rps=counts["judged"] / elapsed, correct_rps=counts["correct"] / elapsed,
                batches=batches, workers=workers, latency=_latency(row, client, waits))


def _effects(flows):
    # 같은 엔진·부하에서 한 설정만 바뀐 쌍을 대조한다. 개별 사진 판정 변화는 policy_pairs가 담당한다.
    index = {(r["name"], r["stage"], r["policy"]): k for k, r in flows.items()}
    baseline = {"split": "main", "wait": "split", "buffer": "split"}
    effects = {}
    for key, row in flows.items():
        before = index.get((row["name"], row["stage"], baseline.get(row["policy"])))
        if before is None:
            continue
        old = flows[before]
        if old["placement_id"] != row["placement_id"]:
            effects[key] = dict(before=before, skipped="엔진 실행 정보가 다름")
            continue
        delta = {k: value - old["counts"][k] for k, value in row["counts"].items()}
        change = dict(before=before, delta_counts=delta, delta_correct_rps=row["correct_rps"] - old["correct_rps"],
                      delta_fill=row["batches"]["fill"] - old["batches"]["fill"],
                      delta_work_ms_per_image=row["workers"]["work_ms_per_image"] -
                                              old["workers"]["work_ms_per_image"])
        if old["latency"] and row["latency"]:
            change["delta_client_200_ms"] = (row["latency"]["client_200"]["mean_ms"]
                                             - old["latency"]["client_200"]["mean_ms"])
        effects[key] = change
    return effects


def collect(package, folder, *, partial=False):
    clients = {}

    def checked(record):
        evidence.check_evidence(record)
        if "policy" in record["task"]:
            clients[record["key"]] = _client(record["data"])

    result = report.collect(package, folder, partial=partial, suite=suite, validator=checked)
    direct, flows = {}, {}
    for key, row in result["scores"].items():
        if row["kind"] == "validation":
            direct[key] = {k: row[k] for k in ("name", "placement_id", "batch", "n", "correct", "wrong", "timeouts",
                                               "images_per_second", "model_ms_per_image", "decode_ms_per_image")}
        else:
            flows[key] = _flow(row, clients[key])
    for row in flows.values():
        ref = direct.get(f"final-{row['name']}-b{row['batch']}")
        if ref and ref["placement_id"] == row["placement_id"]:
            row["work_minus_direct_ms_per_image"] = row["workers"]["work_ms_per_image"] - ref["model_ms_per_image"]
    verified = {k: result[k] for k in ("state", "checked", "missing", "complete")}
    verified["summary_present"] = result["summary"] is not None
    verified["event_count"] = len(result["summary"]["events"]) if result["summary"] else None
    return dict(verified=verified, notes=NOTES, direct=direct, flows=flows, effects=_effects(flows))


def brief(result):
    """혼잡 구간과 전환의 핵심 수치를 바로 비교한다. 전체 비교와 세부 단계는 JSON에 있다."""
    v = result["verified"]
    yield (f"검증 {v['checked']}건, 누락 {len(v['missing'])}건, 종료 기록 {v['summary_present']}, "
           f"이벤트 {v['event_count']}, 전체 완료 {v['complete']}")
    yield from result["notes"]
    for key, direct in sorted(result["direct"].items()):
        yield (f"{key} 정답 {direct['correct']}/{direct['n']}  {direct['images_per_second']:.1f}장/s  "
               f"장당 모델 {direct['model_ms_per_image']:.2f}ms  디코딩 {direct['decode_ms_per_image']:.2f}ms")
    for key, row in sorted(result["flows"].items(), key=lambda pair: (pair[1]["stage"], pair[0])):
        if row["stage"] not in ("high", "peak", "transition"):
            continue
        c, b, w, lat = (row[k] for k in ("counts", "batches", "workers", "latency"))
        overlap, share = w["overlap_ms"], w["stage_share"]
        caps = [f"{v['images_per_s']:.1f}" if v else "?" for v in w["ceiling"].values()]
        dominant = max(w["op_ms"], key=w["op_ms"].get)
        yield (f"{key}  200 {c['http_200']}  정답/오답/실패 {c['correct']}/{c['wrong']}/{c['failed']}  "
               f"정답 {row['correct_rps']:.1f}장/s  채움 {b['fill']:.1%}  "
               f"검출/관절 {share['det']:.1%}/{share['pose']:.1%}  최대 {dominant} {w['op_ms'][dominant]/w['work_ms']:.1%}  "
               f"중첩 {overlap['lower']:.1f}~{overlap['upper']:.1f}ms  "
               f"상한(기본/검출제거/관절제거) {'/'.join(caps)}장/s")
        if lat:
            ms = lat["server_step_mean_ms"]
            yield (f"  200 평균(ms) 클라이언트 {lat['client_200']['mean_ms']:.2f} (p95 {lat['client_200']['p95_ms']:.2f}) "
                   f"서버 {lat['server_mean_ms']:.2f} "
                   f"디코딩 {ms['decode']:.2f} 큐 {ms['queue']:.2f} 추론 {ms['inference_wait']:.2f} "
                   f"응답 생성 {ms['response']:.2f} 잔차 {lat['unobserved_mean_ms']:.2f}")
        change = result["effects"].get(key, {})
        if "delta_counts" in change:
            diff = change["delta_counts"]
            yield (f"  {change['before']} 대비 200 {diff['http_200']:+} 정답 {diff['correct']:+} "
                   f"오답 {diff['wrong']:+} 실패 {diff['failed']:+} 채움 {change['delta_fill']*100:+.1f}%p")
        if row["stage"] == "transition":
            yield "  " + "  ".join(f"{p['stage']} 정답 {p['correct']}/{p['sent']} p95 {p['p95_ms']}ms"
                                     for p in row["sections"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="예시 local/results/goal/bundles/flow2/pilot")
    parser.add_argument("folder", type=Path, help="회수한 T8 out 폴더")
    parser.add_argument("--partial", action="store_true", help="검증을 마친 파일만으로 중간 집계")
    parser.add_argument("--brief", action="store_true", help="직접·209·750·전환 표만 출력")
    args = parser.parse_args()
    result = collect(args.package, args.folder, partial=args.partial)
    if args.brief:
        print("\n".join(brief(result)))
    else:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
