"""첫 수요 급증 이후의 확장 기한과 초기 GPU 절약의 손익분기점을 오프라인에서 검토한다."""
import argparse
from bisect import bisect_left
from collections import defaultdict
from decimal import Decimal
from functools import lru_cache
import json
import math

from balance_review import SHAPES, arrivals
import elastic
import scaling_review as sr
from simulate import TIMEOUT


INITIAL = (2, 3, 4)
RAMP = sr.BEGIN["3"] - sr.BEGIN["2"]
GUARD_COST = (sr.IDLE - sr.SCORED) * (8 * sr.GPU_HOURLY + sr.ALB_HOURLY) / 3600


@lru_cache(maxsize=6)
def _counts(shape, slip):
    """15개 발송자의 1·2단계 요청을 분 경계별로 센다. 2단계 전송만 최대 1초 늦춰 본다."""
    if shape not in SHAPES or type(slip) is not int or slip not in (0, 1):
        raise ValueError("발송 위상과 지연을 확인하세요.")
    elapsed = sr.LOAD["1"][1]
    events = [t - elapsed * sr.SECOND for t, _ in arrivals("1", shape, elapsed)]
    events.extend(t + slip * sr.SECOND for t, _ in arrivals("2", shape, RAMP))
    # 가장 늦은 첫 신호와 지표 누락 한 번까지 포함한다.
    return {s: bisect_left(events, s * sr.SECOND) - bisect_left(events, (s - 60) * sr.SECOND)
            for s in range(1, 181)}


def commands(shape="spread", *, threshold=250, slip=0, missed=0, lag=60):
    """2단계 진입 후 실제 증설 명령까지의 초를 분 위상 0~59 순서로 반환한다."""
    if (any(type(x) is not int for x in (threshold, missed, lag))
            or threshold not in (201, 250) or missed not in (0, 1) or not 0 <= lag <= 120):
        raise ValueError("확대 조건, 신호 누락, 발동 지연을 확인하세요.")
    counts = _counts(shape, slip)
    return tuple(lag + [s for s in range(60 - p, 181, 60) if counts[s] >= threshold][missed]
                 for p in range(60))


def timing(offsets):
    """동일 초에 등록과 첫 요청이 겹치는 경우를 구별한다. 정렬 개수는 성공 확률이 아니다."""
    if len(offsets) != 60 or any(type(t) is not int or not 0 <= t < RAMP for t in offsets):
        raise ValueError("분 경계 60개 모두에 대한 증설 시각을 확인하세요.")
    budgets = sorted(RAMP - t for t in offsets)
    samples = list(range(60, 601, 60)) + [350, 351, 390, 410, 411, 450]
    return dict(action_after_stage2_s=[min(offsets), max(offsets)],
                strict_all_phases_max_boot_s=min(budgets) - 1,
                ready_at_or_before_out_of_60={b: 60 - bisect_left(budgets, b) for b in sorted(samples)},
                # 60~600초의 모든 정수 기동 시간에 대해 지연되는 위상 수를 복원할 수 있다.
                inclusive_budget_s_by_phase=[RAMP - t for t in offsets])


def savings(initial, offsets):
    """경보 명령부터 8대 과금, 동일 정답 수·공통 축소 일정일 때만 성립하는 증분이다."""
    if type(initial) is not int or initial not in (*INITIAL, 8):
        raise ValueError("비교할 시작 대수를 확인하세요.")
    lead = sr.BEGIN["2"] - sr.SCORED
    seconds = [sr.METER * ((lead + t - shift + sr.METER - 1) // sr.METER)
               for t in offsets for shift in range(sr.METER)]
    saved = [(8 - initial) * sr.GPU_HOURLY * d / 3600 for d in (min(seconds), max(seconds))]
    gain = [20 / 3 * math.log10(GUARD_COST / (GUARD_COST - v)) for v in saved]
    return dict(saved_scored_usd=[round(v, 6) for v in saved],
                cost_points_if_equal_correct=[round(v, 5) for v in gain],
                additional_recovery_break_even_s=[round(v * 300 / 8, 2) for v in gain])


def outage(stage, ready, rate):
    """1대 종료 후 남은 7대가 일정 처리율로 일한다는 가정에서 기한을 넘길 최소 요청 수를 구한다."""
    if (stage not in ("2", "3") or len(ready) != 7 or any(type(t) is not int or t < 0 for t in ready)
            or not math.isfinite(rate) or rate <= 0):
        raise ValueError("단계와 장애 후 7대의 투입 시각·처리율을 확인하세요.")
    rpm = sr.LOAD[stage][0]
    numerator, denominator = Decimal(str(rate)).as_integer_ratio()

    def upper(start, end):
        # 해당 구간에서 쓸 수 있는 모든 GPU 시간을 합산한다. 대기·오답·분산 손실은 무시한다.
        return numerator * sum(max(0, end - max(start, t)) for t in ready) // denominator

    # 장애 뒤 300초 이내에 기한이 끝나는 요청만 본다. 기동 전후를 1초 간격으로 검사한다.
    misses = max(sr.count_at(stop - TIMEOUT, rpm) - upper(0, stop) for stop in range(TIMEOUT, 301))
    bad = 0
    for end in range(sr.WINDOW, 301 - TIMEOUT, sr.WINDOW):
        needed = 0
        for start in range(end - sr.WINDOW, bad - sr.WINDOW, -sr.WINDOW):
            sent = sr.count_at(start + sr.WINDOW, rpm) - sr.count_at(start, rpm)
            needed += (sent * 99 + 99) // 100
            # 한 구간의 각 창을 99%까지 채울 여력이 없다면 하나 이상의 창은 반드시 미달한다.
            if needed > upper(start, end + TIMEOUT):
                bad = start + sr.WINDOW
                break
    return dict(min_overdue=max(0, misses), min_last_bad_end_s=bad)


def capacity():
    """기존 L4 64장 실험 평균을 가정값으로만 쓴다. 실제 HTTP 처리 한계가 아니다."""
    pilot = json.loads((sr.ROOT / "local/measurements/l4-gcp-20261222.json").read_text(encoding="utf-8"))
    rates = {}
    for precision, size in (("fp32", 1), ("fp16", 4)):
        row, = [r for r in pilot["results"] if (r["profile"], r["precision"], r["batch"])
                == ("direct", precision, size)]
        if row["n"] != 64 or row["wrong"] or row["partial_images"] or row["runtime"]["device_name"] != "NVIDIA L4":
            raise ValueError("저장된 GPU 표본을 확인하세요.")
        rates[size] = row["images_per_second"]
    latest = max(commands())
    stage2 = sr.LOAD["2"][0] / 60
    stage3 = sr.LOAD["3"][0] / 60
    required = math.ceil(stage3 / rates[4])
    cases = {}
    delay = max(0, latest + 480 - RAMP)
    for n in (*INITIAL, 8):
        # 단계 진입 때 초기 호스트 한 대가 종료되고 300초 안에 대체되지 않는다고 가정한다.
        cases[n] = dict(
            required_rps_stage2_one_down=round(stage2 / (n - 1), 5),
            required_rps_stage2_one_down_one_late=round(stage2 / (n - 2), 5) if n > 2 else None,
            added_needed_by_stage3_one_down=max(0, required - (n - 1)),
            stage2_boot300=outage("2", [0] * (n - 1) + [latest + 300] * (8 - n), rates[1]),
            stage3_boot480=outage("3", [0] * (n - 1) + [delay] * (8 - n), rates[4]))
    return dict(assumed_rps=rates, phase=commands().index(latest), stage3_need_healthy=required,
                stage3_added_late_s=delay, stage3_one_late=outage("3", [0] * 6 + [delay], rates[4]),
                cases=cases)


def paired_history():
    """보존된 장애별 원자료에서 guard8과 같은 조건끼리만 차이를 집계한다. 재실행하지 않는다."""
    grouped = defaultdict(list)
    for profile in sr.PROFILES:
        for suite, (clock, _) in sr.SUITES.items():
            report = json.loads((sr.DEST / f"{profile}-{suite}.json").read_text(encoding="utf-8"))
            sr.audit_report(report, profile, suite)
            base = report["cases"]["guard8"]
            for n in INITIAL:
                case = report["cases"][f"early{n}"]
                margin = sr.BEGIN["3"] - case["actions"][0][0] - clock.boot
                diff = sr.comparison(base, case)
                for i, fault in enumerate(sr.LOAD):
                    old, new = base["by_fault"][i], case["by_fault"][i]
                    grouped[profile, n, margin >= 0].append(dict(
                        suite=suite, fault=fault, margin_s=margin, score=diff["total_delta"][i],
                        stability=diff["stability_delta"][i],
                        fault_success_pp=diff["fault_success_delta_pp"][i],
                        guard8_last_bad_s=old["last_bad_s"], candidate_last_bad_s=new["last_bad_s"],
                        guard8_censored=old["censored"], candidate_censored=new["censored"]))
    def stats(rows):
        return dict(pairs=len(rows), losses=sum(r["score"] < 0 for r in rows),
                    stability_losses=sum(r["stability"] < 0 for r in rows),
                    worst=min(rows, key=lambda r: r["score"]), best_delta=max(r["score"] for r in rows))

    comparisons = []
    for (profile, n, ready), rows in grouped.items():
        row = dict(profile=profile, initial=n, ready_by_stage3=ready, **stats(rows))
        # 정각 도착을 포함한 이전 보고서와 동시에, 등록이 실제로 더 일렀던 경우도 분리한다.
        before = [r for r in rows if r["margin_s"] > 0]
        if before:
            row["strictly_before_stage3"] = stats(before)
        comparisons.append(row)
    return comparisons


def templates():
    """현행 템플릿에서 초기 대수와 확대 기준 외 변경이 없는지 확인한다."""
    source = sr.kit.load_template((sr.ROOT / "exam/template.yaml").read_text(encoding="utf-8"))
    resources = source["Resources"]
    host = resources["HostGroup"]["Properties"]
    alarm = resources["ScaleOutAlarm"]["Properties"]
    if (int(host["DesiredCapacity"]) != elastic.START or alarm["Threshold"] != elastic.SCALE_OUT
            or host.get("HealthCheckType", "EC2") != "EC2"
            or resources["HostTemplate"]["Properties"]["LaunchTemplateData"]["InstanceType"] != "g6.xlarge"):
        raise ValueError("현재 기본 배포 정책과 분석의 가정이 다릅니다.")
    checked = {}
    rules = {"guard8": sr.GUARD_RULE, **{f"early{n}": sr.RULES[f"early{n}"] for n in INITIAL},
             "early4-201": sr.Rule(4, 201, 20)}
    for name, rule in rules.items():
        host["DesiredCapacity"], alarm["Threshold"] = str(rule.initial), rule.expand
        text, checked[name] = sr.verify_template(rule)
        if sr.kit.load_template(text) != source:
            raise ValueError("대수와 경보 외에 다른 템플릿 변경이 있습니다.")
    return checked


def envelope(clocks):
    """2단계 진입 시점의 발송 간격과 0~1초 지연 양 끝값을 모두 고려한 최단 준비 여유다."""
    limits = defaultdict(list)
    for row in clocks:
        limits[row["lag"], row["missed"], row["threshold"]].append(row["strict_all_phases_max_boot_s"])
    return [dict(lag=lag, missed=missed, threshold=threshold, strict_max_boot_s=min(values))
            for (lag, missed, threshold), values in limits.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true", help="기존 18개 시뮬레이션 상세 파일이 있을 때만 사용")
    args = parser.parse_args()
    options = [dict(shape=shape, slip=slip, missed=missed, lag=lag, threshold=threshold)
               for shape in SHAPES for slip in (0, 1) for missed in (0, 1) for lag in (0, 60, 120)
               for threshold in (250, 201)]
    clocks = [dict(c, **timing(commands(**c))) for c in options]
    result = dict(mode="offline_sensitivity_only", checked=templates(), guard8_scored_usd=GUARD_COST,
                  envelope=envelope(clocks), timing=clocks,
                  savings_lag60={n: savings(n, commands()) for n in INITIAL}, capacity=capacity(),
                  history=paired_history() if args.history else None, notes=[
                      "전송 시각이 ALB 지표에 반영된다고 가정하며 최초 확대 신호 한 번의 누락을 별도로 본다.",
                      "기동은 명령부터 EC2·ECS·이미지·예열·등록과 ALB 정상 판정까지 모두 포함한다.",
                      "비용은 채점 구간 계량만 비교한다. 복구 손익분기점은 300초 상한 전 반올림 전 값이다.",
                      "기존 모의 장애 결과와 새 정률 계산 모두 AWS 서비스 실측이 아니다.",
                      "이력의 score·stability·fault_success_pp는 guard8 대비 차이다. censored는 마지막 창 미복구다.",
                      "정률 계산은 2단계 FP32 단건, 3단계 FP16 네 장의 GCP 평균을 가상 상한으로 고정했다.",
                      "한 대 장애는 단계 시작에 가정한다. 3단계 한 대 지연은 총 일곱 대 중 하나가 늦는 별도 조건이다."])
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
