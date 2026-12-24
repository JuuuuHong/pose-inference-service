"""37분 단일 L4 원본을 8대와 장애 시점별 가정에 맞춰 환산한다. 공식 채점과 분리한다."""
import argparse
from collections import Counter
import hashlib
from itertools import accumulate
import json
import math
from pathlib import Path

import l4_continuous_report as continuous
import l4_endurance_report as judge
import l4_projection as projection
import scaling_review as scaling
import score_frontier as sf
import sustained_http as bench
import sustained_review


COUNTS = {"1": 500, "2": 9000, "3": 50000, "4": 500000, "5": 1800000}
INTERVAL = 10
PROFILES = {
    "best": dict(exclude_s=0, replace_s=120, absorb=True),
    "conservative": dict(exclude_s=10, replace_s=300, absorb=False),
}


def _check_row(stats, row, seconds):
    expected = continuous._row(stats, seconds)
    if continuous._canonical(expected) != continuous._canonical({k: row[k] for k in expected}):
        raise ValueError("원본 재판정과 응답 수·상태·지연 집계가 다릅니다.")


def _microseconds(ms):
    value = ms * 1000
    if not math.isfinite(value) or abs(value - round(value)) > 1e-6:
        raise ValueError("원본 지연의 마이크로초 단위가 다릅니다.")
    return round(value)


def _extract(folder, checked):
    """실행 증거 검증 후 같은 원본에서 창별 정답 지연 분포를 재구성한다."""
    state, report = checked["state"], checked["report"]
    plan = bench.describe(0)
    if (state["mode"] != "L4" or state["suite"] != "endurance" or state["worker_index"] != 0
            or state["seed"] != bench.SEED or state["interval"] != INTERVAL
            or report["plan"] != plan or plan["workers"] != 8 or plan["seconds"] != 2220
            or plan["planned"] != 295038 or plan["measured_planned"] != 294938
            or plan["global_measured"] != sf.REQUESTS or sf.REQUESTS != 2359500
            or sf.WINDOW != INTERVAL or sf.SCORED_SECONDS != 1740 or len(report["windows"]) != 222
            or folder.is_symlink() or {p.name for p in folder.glob("part-*")} != {
                f"part-{i:04d}.json.gz" for i in range(222)}):
        raise ValueError("0번 워커의 37분 전체 측정과 222개 창이 필요합니다.")
    if sustained_review.review(report) != checked["review"]:
        raise ValueError("검증한 37분 보고서와 상세 집계가 다릅니다.")
    answers, tolerance = judge.bundle.answers()
    if len(answers) != 1000:
        raise ValueError("사진 1,000장의 로컬 정답이 필요합니다.")
    state_key = continuous._canonical(state)
    overall, measured = bench.Stats(plan["planned"]), bench.Stats(plan["measured_planned"])
    windows = {name: [] for name in COUNTS}
    number = 0
    for segment, stage in zip(bench.segments(0), report["stages"], strict=True):
        group = bench.Stats(segment.before(segment.seconds))
        for t in range(0, segment.seconds, INTERVAL):
            expected = report["windows"][number]
            start = segment.before(t)
            n = segment.before(t + INTERVAL) - start
            records, digest = continuous._read(folder / f"part-{number:04d}.json.gz", state_key, number,
                                               segment, t, INTERVAL, n)
            if expected["sha256"] != digest or type(expected["part"]) is not int or expected["part"] != number:
                raise ValueError("검증이 끝난 10초 원본의 내용이나 번호가 바뀌었습니다.")
            local, stats = sf.Window(n), bench.Stats(n)
            counters = (stats, group, overall, measured) if segment.included else (stats, group, overall)
            for i, record in enumerate(records):
                status, outcome, ms, lag = continuous._outcome(record, overall.sent % len(answers), answers, tolerance)
                us, lag_us = _microseconds(ms), _microseconds(lag)
                # 발송 목표, 실제 발송 지연, 응답 지연과 전체 경과 시간의 반올림을 대조한다.
                index = segment.first + (start + i) * bench.WORKERS
                target = segment.start + index * segment.seconds / segment.count
                if (not t * segment.count <= index * segment.seconds < (t + INTERVAL) * segment.count
                        or (target - report["elapsed_s"]) * 1e6 + lag_us + us > 2):
                    raise ValueError("발송 창 경계 또는 종료 시각이 원본과 모순됩니다.")
                for counter in counters:
                    counter.start(lag / 1000)
                    counter.finish(outcome, status, ms)
                if outcome == "ok":
                    local.correct[us] += 1
                elif outcome in ("wrong", "bad_format", "id_mismatch"):
                    local.wrong += 1
                elif outcome == "timeout" or status == 504:
                    local.timeout += 1
                elif outcome == "conn_error":
                    local.lost += 1
                else:
                    local.rejected += 1
            del records
            if local.checked_count() != expected["correct"]:
                raise ValueError("정답 지연 분포와 10초 창의 정답 수가 다릅니다.")
            _check_row(stats, expected, INTERVAL)
            if segment.included:
                windows[segment.name].append(local)
            number += 1
        _check_row(group, stage, segment.seconds)
    _check_row(overall, report["overall"], plan["seconds"])
    _check_row(measured, report["measured"], sf.SCORED_SECONDS)
    for name in ("state.gz", "initial.gz", "summary.gz"):
        path = folder / name
        if (path.is_symlink() or not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != checked["receipts"][name]):
            raise ValueError("실행 근거를 확인한 뒤 설정·시작·종료 원본이 바뀌었습니다.")
    return windows


def _expand(sample, sent, *, lost=0, rejected=0):
    """누적 비율을 정수로 반올림해 전체 요청 수와 지연 순위를 보존한다."""
    ok = sample.checked_count()
    if (not sample.sent or any(type(n) is not int or n < 0 for n in (sent, lost, rejected))
            or lost + rejected > sent):
        raise ValueError("표본 수 또는 장애로 처리할 수 없는 요청 수가 다릅니다.")
    served = sent - lost - rejected
    cumulative = accumulate((ok, sample.wrong, sample.rejected, sample.lost, sample.timeout))
    ends = [projection.ratio(served, total, sample.sent) for total in cumulative]
    correct, wrong, refused, dropped, late = (b - a for a, b in zip([0, *ends[:-1]], ends, strict=True))
    row = sf.Window(sent, projection.scaled(sample.correct, correct), wrong=wrong,
                    rejected=refused + rejected, lost=dropped + lost, timeout=late)
    row.checked_count()
    return row


def _fleet(windows):
    """구간 경계에 정확히 도착한 요청은 다음 창에 넣는다. 8배 반올림 오차를 누적하지 않는다."""
    if set(windows) != set(COUNTS) or set(sf.LOAD) != set(COUNTS):
        raise ValueError("채점 구간 다섯 개가 필요합니다.")
    full, down, excluded = ({name: [] for name in COUNTS} for _ in range(3))
    for segment in bench.segments(0):
        if not segment.included:
            continue
        name = segment.name
        rpm, seconds = sf.LOAD[name]
        if (segment.count != COUNTS[name] or segment.seconds != seconds
                or len(windows[name]) * INTERVAL != seconds or segment.start != scaling.BEGIN[name]):
            raise ValueError("채점 구간과 10초 창의 수가 다릅니다.")
        for i, sample in enumerate(windows[name]):
            t = i * INTERVAL
            sent = scaling.count_at(t + INTERVAL, rpm) - scaling.count_at(t, rpm)
            if sample.sent != segment.before(t + INTERVAL) - segment.before(t):
                raise ValueError("해당 10초에 배분된 단일 워커의 요청 수가 다릅니다.")
            full[name].append(_expand(sample, sent))
            # 이탈한 한 대의 몫을 제외 전 연결 유실, 제외 후 여유 처리량이 없을 때 거절로 분리한다.
            down[name].append(_expand(sample, sent, lost=sample.sent))
            excluded[name].append(_expand(sample, sent, rejected=sample.sent))
        if sum(w.sent for w in full[name]) != COUNTS[name]:
            raise ValueError("단계별 환산 발송 수가 명세와 다릅니다.")
    return full, down, excluded


def _case(fleet, stage, at, profile):
    if (profile not in PROFILES or stage not in sf.LOAD or type(at) is not int
            or not 0 <= at < sf.LOAD[stage][1] or at % INTERVAL):
        raise ValueError("장애 시점은 채점 구간의 시작부터 10초 간격으로 지정하세요.")
    settings = PROFILES[profile]
    start = scaling.BEGIN[stage] + at
    full, down, excluded = fleet
    result = {name: [] for name in COUNTS}
    affected = Counter()
    for name in COUNTS:
        # 단계 끝에서 교체 대기를 끊지 않는다. 다음 정상 구간도 감소한 용량을 겪을 수 있다.
        for i, window in enumerate(full[name]):
            elapsed = scaling.BEGIN[name] + i * INTERVAL - start
            if 0 <= elapsed < settings["replace_s"]:
                affected[name] += INTERVAL
                if elapsed < settings["exclude_s"]:
                    window = down[name][i]
                elif not settings["absorb"]:
                    window = excluded[name][i]
            result[name].append(window)
    return result, dict(affected)


def _summary(rows):
    low = [r["conservative_total"] for r in rows if r["conservative_total"] is not None]
    high = [r["stage_end_total"] for r in rows if r["stage_end_total"] is not None]
    return dict(cases=len(rows), eligible=sum(r["eligible"] for r in rows), gradable=len(low),
                recovery_censored=sum(r["recovery_censored"] for r in rows),
                min_conservative=min(low, default=None), max_stage_end=max(high, default=None))


def project(windows, *, security=15, operations=5, fixed_idle=False):
    """174개 발송 경계의 단일 장애를 각각 독립적으로 모의한다."""
    if type(fixed_idle) is not bool:
        raise ValueError("한가 구간의 대수 설정을 확인하세요.")
    fleet = _fleet(windows)
    plan = scaling.schedule(scaling.GUARD_RULE, scaling.Clock())
    scored, idle = plan.prices()
    if any(plan.available(s) != 8 for s in range(scaling.SCORED, scaling.IDLE, INTERVAL)):
        raise ValueError("채점 중 8대 가정과 계산한 대수 일정이 다릅니다.")
    if fixed_idle:
        idle = (8 * sf.GPU_HOURLY + sf.ALB_HOURLY) / 60
    normal = {}
    for name, group in fleet[0].items():
        hist = Counter()
        for w in group:
            hist.update(w.correct)
        correct, wrong = sum(hist.values()), sum(w.wrong for w in group)
        normal[name] = dict(sent=COUNTS[name], correct=correct, wrong=wrong,
                            failed=COUNTS[name] - correct - wrong, **sf.percentiles_ms(hist))
    scenarios = []
    for profile in PROFILES:
        for stage, (_, seconds) in sf.LOAD.items():
            for at in range(0, seconds, INTERVAL):
                stages, affected = _case(fleet, stage, at, profile)
                grade = sf.grade(stages, stage, at, scored, idle, security=security, operations=operations)
                if ({k: v["sent"] for k, v in grade["stages"].items()} != COUNTS
                        or grade["correct"] + grade["wrong"] + grade["failed"] != sf.REQUESTS):
                    raise ValueError("환산 판정의 전체 분모가 다릅니다.")
                # 항목별 점수와 복구가 불확실한 두 합계는 채점기 값을 그대로 전달한다.
                grade.pop("recovery_windows_sent_correct")
                detail = grade.pop("stages")
                scenarios.append(dict(profile=profile, down_scored_seconds=affected, fault=detail[stage], **grade))
    profiles = {key: dict(assumptions=value, **_summary([r for r in scenarios if r["profile"] == key]))
                for key, value in PROFILES.items()}
    by_fault = {name: _summary([r for r in scenarios if r["fault_stage"] == name]) for name in COUNTS}
    return dict(mode="single_worker_projection_only", official_score=None, workers=8, scored_requests=sf.REQUESTS,
                assumptions=dict(security_passed=security, operations_passed=operations,
                                 scored_usd=scored, idle_usd_per_min=idle, fixed_idle=fixed_idle),
                unknown=dict(actual_fault_stage=None, actual_fault_at_s=None, actual_recovery_s=None,
                             reroute_capacity=None, in_flight_losses=None, extra_network_ms=None, actual_usd=None),
                no_fault=normal, profiles=profiles, by_fault=by_fault, summary=_summary(scenarios), scenarios=scenarios,
                notes=[
                    "단일 L4의 정답·오답·실패 비율과 정답 지연 분포를 창별 요청 수에 비례해 환산했다.",
                    "워밍업과 한가는 원본만 대조한다. 8대의 실제 편차, ALB 지연, 이탈 순간 진행 중인 요청의 손실은 모른다.",
                    "최선은 즉시 제외하고 남은 7대가 전부 흡수하며 120초 후 교체한다. 기존 오답과 거절률은 유지한다.",
                    "보수 시나리오는 10초간 이탈한 한 대 몫을 유실하고, 이후 300초 시점까지 그 몫을 거절한다.",
                    "교체 대기 중에도 8대와 ALB 비용을 가정했다. 한가 마지막 180초는 고정 8대 옵션 외에는 guard8 일정을 쓴다.",
                    "장애는 각 채점 창의 시작에서 따로 가정했다. 실제 시점은 미상이며 중간 시각은 모의하지 않았다.",
                    "마지막 장애 창의 성공률이 99% 미만이면 보수 합계에서 복구 점수를 제외한다.",
                    "범위는 계산 가능한 가정들 사이의 차이이며 통계적 신뢰구간이나 공식 점수의 상하한으로 해석할 수 없다."])


def collect(package, folder, **options):
    package, folder = Path(package), Path(folder)
    checked = judge.collect(package, folder)
    windows = _extract(folder, checked)
    return _from_verified(windows, checked, **options)


def _from_verified(windows, checked, **options):
    """같은 검증 결과에 한가 구간의 과금 조건을 각각 적용한다."""
    result = project(windows, **options)
    report, state = checked["report"], checked["state"]
    result["source"] = dict(suite=state["source"], candidate=state["candidate"], worker=0,
                            windows=len(report["windows"]), scored_windows=sum(map(len, windows.values())),
                            sent=report["overall"]["sent"], measured=report["measured"],
                            direct=checked["direct"], transport_ok=report["transport_ok"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("folder", type=Path, metavar="results")
    parser.add_argument("--security", type=int, default=15, help="통과를 가정한 보안 규칙 수")
    parser.add_argument("--operations", type=int, default=5, help="통과를 가정한 운영 규칙 수")
    parser.add_argument("--fixed-idle", action="store_true", help="한가 구간도 8대 유지 비용으로 계산")
    print(json.dumps(collect(**vars(parser.parse_args())), ensure_ascii=False, allow_nan=False))
