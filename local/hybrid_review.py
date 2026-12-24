"""서로 다른 L4 실행을 합친 가상 전환의 민감도만 계산한다. 후보 선정·배포 입력을 만들지 않는다."""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import mean

import fleet_trials as trials
import l4_projection as lp


ROOT = Path(__file__).resolve().parent / "results/goal"
RUNS = {5: ("mixed", "mixed1"), 6: ("kernels", "kernels1"), 8: ("flow", "flow2"), 9: ("dual", "dual2")}
NORMAL = "search-float-main"
CALM = ("low", "normal", "loss", "return", "t-before", "t-loss", "t-return")
BUSY = ("high", "peak")
# 연속 전환 사용 여부, 전수 검사로 정확도 제한, 마지막 응답 대기 반영, 대체 시간(초).
CASES = {"observed": (True, False, False, 300), "guarded": (True, True, True, 300),
         "early_return": (True, True, True, 120), "independent": (False, False, False, 300)}
NOTES = (
    "다른 실행의 원본을 합친 로컬 가설이다. 실제 전환 성능·공식 점수·후보 선정·배포 근거로 사용할 수 없다.",
    "묶음·계획·환경·실행 검증과 로컬 재채점을 통과한 전체 정책만 포함한다. 누락 표본을 다른 정책에서 보충하지 않는다.",
    "한 대에서 검증한 1 RPS를 1·2단계에 대입한다. 3단계 21→24→21 RPS는 T6 FP32, "
    "4·5단계 209·750 RPS는 같은 혼잡 정책의 관측치다. 전환 비용·메모리 경합·오판은 반영하지 않는다.",
    "8대 균등 분산과 guard8 비용, 보안·운영 15점을 가정한다. 각 단계의 시작에 한 대가 사라지고 "
    "10초 뒤 제외된다. 혼잡 구간의 남은 서버는 실측 처리량까지만 인정한다.",
    "장애 단계 5가지가 동등한 가중치다. 정확도는 정답÷판정, 자격은 95% 이상이다. "
    "5가지 모두 계산 가능할 때만 보수 점수의 최저와 평균을 낸다. 마지막 창도 99% 미만이면 복구 점수는 0이다.",
    "측정 p95는 각 구간 정답만 사용한다. 환산 p95는 장애 단계를 뺀 정답별 지연 분포를 재가중한다. "
    "실패는 오답을 제외한 미판정 전체로, 거절과 시간 초과·장애 유실 등을 포함한다.",
    "observed는 HTTP 조건부 정확도와 발송 시간, guarded는 해당 경로 직접 정확도로 상한을 두고 "
    "마지막 응답 대기까지 포함한다. early_return은 guarded에서 120초 복귀, independent는 observed에서 "
    "연속 전환 대신 독립 21·24 RPS 표본을 사용한다. 나머지는 300초 복귀다.",
    "T9 대조의 차이는 실제 단일 L4 전환 실행에서 가설을 뺀 값이다. 점수 차이는 양쪽 모두 8대 환산이다. "
    "같은 모델 설정이라도 엔진 빌드와 대기 정책 차이가 있으므로 순수 전환 비용으로 해석하지 않는다.",
)


@dataclass
class Profile:
    label: str
    config: dict
    policy: dict
    checks: dict
    samples: dict
    hists: dict
    rates: dict


def _read(folder, key, task, state, suite, validator, answers):
    item = lp.read_record(folder, key + ".json.gz")
    trials.focus.validate_record(item, key, task, state, suite)
    expected = suite.configurations()[task["name"]]
    if (trials.fingerprint(item["task"]) != trials.fingerprint(task)
            or trials.fingerprint(item["config"]) != trials.fingerprint(expected)):
        raise ValueError("원본의 설정 또는 자료형이 계획과 다릅니다. " + key)
    validator(item)
    data = item["data"]
    row, delays = trials.judge.score(task, data, *answers)
    if task["kind"] == "http":
        row["elapsed_s"] = lp.duration(task, data)
        if suite.SUITE == "dual":
            modes = item["observed"]["execution"]["routes"]["modes"]
            row["routed_images"] = {k: modes[k]["images"] for k in ("normal", "busy")}
    elif task["kind"] == "transition":
        elapsed = data["elapsed_s"]
        if not math.isfinite(elapsed) or elapsed < sum(s["seconds"] for s in row["stages"]):
            raise ValueError("연속 측정의 발송 또는 경과 시간이 다릅니다.")
    identity = trials.fingerprint([item["runtime"], item["observed"]["placement"]])
    return identity, row, delays


def _profile(label, definition, records, tasks, suite):
    http, final, screens = definition
    wanted = [final, *screens, *http.values()]
    if len({records[key][0] for key in wanted}) != 1:
        return None, "직접 검사와 HTTP 사이 실행 환경 또는 엔진 변경"
    task = tasks[http["transition"]]
    name, batch = task["name"], task["batch"]
    samples, hists = {}, {}
    for key in http.values():
        _, row, delays = records[key]
        for part in row.get("stages", [row]):
            stage = part["stage"]
            role = ("t-" if row["kind"] == "transition" else "") + stage
            if not part["correct"]:
                return None, "정답 지연 근거 없음 " + role
            samples[role] = part
            hists[role] = lp.histograms(part, delays[stage])
    if set(samples) != set(CALM + BUSY):
        raise ValueError("저부하·전환·혼잡 원본 구성이 맞지 않습니다.")
    direct = dict(records[final][1])
    if suite.SUITE == "dual":
        screen, = screens
        direct["busy"] = records[screen][1]
    checks = {batch: direct}
    rates = {g: lp.rates(samples, checks, name, g) for g in (False, True)}
    return Profile(label, suite.configurations()[name], task["policy"], direct, samples, hists, rates), None


def collect(package, folder, trial, *, tags=None):
    """실행 중인 폴더는 목록을 한 번 고정한다. 기록이 완비된 정책의 원본만 한 번씩 검증한다."""
    state = lp.read_record(folder, "state.gz")
    required = RUNS[trial][0]
    suite, validator = trials.protocol(required)
    if state != suite.identity(trials.judge.bundle.verify(package), False):
        raise ValueError("측정 패키지와 L4 원본이 다릅니다.")
    summary_path = folder / "summary.gz"
    summary = None
    if summary_path.exists() or summary_path.is_symlink():
        summary = lp.read_record(folder, "summary.gz")
        if summary["state"] != state:
            raise ValueError("종료 기록의 실행 정보가 현재 측정과 다릅니다.")
    tasks = suite.tasks()
    groups = trials.groups(tasks)
    files = {path.name.removesuffix(".json.gz") for path in folder.glob("*.json.gz")}
    if files - tasks.keys():
        raise ValueError("측정 계획 밖의 기록입니다.")
    if tags is not None:
        if set(tags) - groups.keys():
            raise ValueError("해당 실행에 없는 정책입니다.")
        groups = {tag: groups[tag] for tag in tags}
    answers = trials.judge.bundle.answers()
    records, profiles, excluded = {}, {}, {}
    for tag, definition in groups.items():
        http, final, screens = definition
        keys = [final, *screens, *http.values()]
        missing = sorted(set(keys) - files)
        if missing:
            excluded[tag] = f"필수 기록 {len(missing)}건 누락"
            continue
        for key in keys:
            if key not in records:
                records[key] = _read(folder, key, tasks[key], state, suite, validator, answers)
        profile, reason = _profile(f"T{trial}/{tag}", definition, records, tasks, suite)
        if reason:
            excluded[tag] = reason
        else:
            profiles[tag] = profile
    complete = bool(summary and not (summary["events"] or summary["missing"]) and files == tasks.keys())
    evidence = dict(suite=required, state_sha256=trials.fingerprint(state), available=len(files), planned=len(tasks),
                    run_complete=complete,
                    rechecked=len(records), complete_policies=sorted(profiles), excluded=excluded)
    return profiles, evidence


def _traffic(source, role):
    row = source.samples[role]
    fields = ("rps", "seconds", "sent", "judged", "correct", "wrong", "failed", "timeouts",
              "http_503", "accuracy", "p95_ms", "elapsed_s", "routed_images")
    data = {k: row[k] for k in fields if k in row}
    return dict(data, wrong_per_judged=row["wrong"] / row["judged"],
                failed_per_sent=row["failed"] / row["sent"], correct_rps=row["correct"] / row["seconds"])


def _fault(row):
    if row["latency_ms"]["p95_ms"][0] != row["latency_ms"]["p95_ms"][1]:
        raise ValueError("정답별 원본 응답 지연이 필요합니다.")
    if row["correct"] + row["wrong"] + row["failed"] != lp.sf.REQUESTS:
        raise ValueError("장애 단계 가설의 전체 요청 수가 다릅니다.")
    return dict(eligible=row["eligible"], accuracy=row["accuracy"], conservative=row["low"],
                stage_end=row["high"], p95_ms=row["latency_ms"]["p95_ms"][0], correct=row["correct"],
                wrong=row["wrong"], failed=row["failed"], last_bad_s=row["last_bad_window_end_s"],
                censored=row["recovery_censored"], high=row["stages"]["4"], peak=row["stages"]["5"])


def project(normal, busy, cases=CASES):
    """정책별 실측 지연 히스토그램과 독립 전수 검사만 가져온다. 원본이나 설정은 합치지 않는다."""
    sources = {**dict.fromkeys(CALM, normal), **dict.fromkeys(BUSY, busy)}
    samples = {k: p.samples[k] for k, p in sources.items()}
    hists = {k: p.hists[k] for k, p in sources.items()}
    prices = lp.scaling.schedule(lp.scaling.GUARD_RULE, lp.scaling.Clock()).prices()
    result = {}
    for name, (continuous, guarded, drain, replace) in cases.items():
        rates = {k: p.rates[guarded][k] for k, p in sources.items()}
        elapsed = {k: samples[k]["elapsed_s"] for k in BUSY} if drain else {}
        faults = {stage: _fault(lp.replay(samples, hists, rates, stage, continuous, replace,
                                          onset=0, exclude=10, prices=prices, elapsed=elapsed))
                  for stage in lp.sf.LOAD}
        scores = [v["conservative"] for v in faults.values()]
        result[name] = dict(eligible_cases=sum(v["eligible"] for v in faults.values()),
                            min_accuracy=min(v["accuracy"] for v in faults.values()),
                            worst_score=min(scores) if None not in scores else None,
                            mean_score=round(mean(scores), 3) if None not in scores else None,
                            max_p95_ms=max(v["p95_ms"] for v in faults.values()), faults=faults)
    return result


def describe(source):
    def counts(d):
        return {k: d[k] for k in ("batch", "n", "correct", "wrong", "accuracy", "timeouts")}

    return dict(direct=counts(source.checks),
                busy_direct=counts(source.checks["busy"]) if "busy" in source.checks else None,
                policy=source.policy, measured={k: _traffic(source, k) for k in CALM + BUSY})


def _differences(left, right, omit=()):
    return sorted(k for k in (left.keys() | right.keys()) - set(omit)
                  if k not in left or k not in right or left[k] != right[k])


def _delta(actual, expected):
    return None if actual is None or expected is None else round(actual - expected, 6)


def compare_dual(normal, busy, dual, forecast, actual):
    """빌더 수준만 다른 근사 대조에는 차이를 표시하고, 정밀도·모델이 다르면 짝짓지 않는다."""
    ignored = ("group", "service")
    if _differences(normal.config, dual.config["normal"], ignored):
        return None
    builder = _differences(busy.config, dual.config["busy"], ignored)
    if builder not in ([], ["optimization_level"]):
        return None
    differences = {key: _differences(source.policy, dual.policy)
                   for key, source in (("normal", normal), ("busy", busy))}
    by_stage = {}
    for role in CALM + BUSY:
        before = _traffic(busy if role in BUSY else normal, role)
        after = _traffic(dual, role)
        if (before["rps"], before["sent"]) != (after["rps"], after["sent"]):
            raise ValueError("전환 대조에 사용한 송신 계획이 다릅니다.")
        by_stage[role] = {k: _delta(after[k], before[k])
                          for k in ("wrong", "failed", "correct", "p95_ms", "accuracy")}
    scores = {name: {k: _delta(actual[name][k], forecast[name][k])
                     for k in ("worst_score", "mean_score", "min_accuracy", "max_p95_ms")} for name in forecast}
    return dict(dual=dual.label, busy_source=busy.label, builder_differences=builder,
                policy_differences=differences, stage_deltas=by_stage, projection_deltas=scores)


def compare(normal, busy, dual=(), cases=CASES):
    if normal.label != f"T6/{NORMAL}" or any(normal.config.get(k + "_precision") != "fp32" for k in ("det", "pose")):
        raise ValueError("평시 측정은 T6 search-float-main FP32만 사용합니다.")
    if not busy or not cases:
        raise ValueError("완전한 혼잡 정책과 장애 가설이 필요합니다.")
    baseline = project(normal, normal, cases)
    hypotheses = {p.label: project(normal, p, cases) for p in busy}
    actual = {p.label: project(p, p, cases) for p in dual}
    deltas = []
    for real in dual:
        for source in busy:
            row = compare_dual(normal, source, real, hypotheses[source.label], actual[real.label])
            if row is not None:
                deltas.append(row)
    settings = {key: dict(continuous=continuous, validation_guard=guarded, include_drain=drain, replace_s=replace)
                for key, (continuous, guarded, drain, replace) in cases.items()}
    return dict(mode="local_cross_run_hypothesis_only", selection_allowed=False, deployable=False,
                notes=NOTES, cases=settings, normal_source=normal.label,
                measurements={p.label: describe(p) for p in (normal, *busy, *dual)},
                normal_only_projection=baseline, hypotheses=hypotheses, dual_projections=actual,
                dual_deltas=deltas)


def review(root=ROOT, busy_trials=(5, 6, 8), *, dual=False, dual_package=None, cases=CASES):
    if not busy_trials or not set(busy_trials) <= {5, 6, 8}:
        raise ValueError("혼잡 경로는 T5·T6·T8에서만 가져옵니다.")
    evidence, busy, transitions = {}, [], []
    for i in sorted({6, *busy_trials} | ({9} if dual else set())):
        package = root / "bundles" / RUNS[i][1] / "pilot"
        if i == 9 and dual_package is not None:
            package = dual_package
        raw = root / "gce" / f"l4trial{i}" / "out"
        tags = [NORMAL] if i == 6 and i not in busy_trials else None
        profiles, evidence[f"T{i}"] = collect(package, raw, i, tags=tags)
        if i == 6:
            if NORMAL not in profiles:
                raise ValueError("T6 평시 기준 정책을 검증하지 못했습니다.")
            normal = profiles.pop(NORMAL)
        if i == 9:
            transitions.extend(profiles.values())
        elif i in busy_trials:
            busy.extend(profiles.values())
    return dict(verified=evidence, **compare(normal, busy, transitions, cases))


def brief(result):
    for row in result["notes"]:
        yield row
    for label, v in result["verified"].items():
        yield (f"{label} 실행 완료 {v['run_complete']}, 원본 {v['available']}/{v['planned']}개, 재검증 {v['rechecked']}개, "
               f"완비 정책 {len(v['complete_policies'])}개, 제외 {len(v['excluded'])}개")
    yield "정책별 209·750 RPS 실측 (각 정답/오답/실패/p95 ms) 및 장애 5종 환산 (자격 수/최저점/평균점/최저 정확도)"
    table = {result["normal_source"]: result["normal_only_projection"], **result["hypotheses"],
             **result["dual_projections"]}
    for label, cases in sorted(table.items()):
        actual = result["measurements"][label]["measured"]
        cells = [label]
        for role in BUSY:
            r = actual[role]
            cells.append(f"{r['correct']}/{r['wrong']}/{r['failed']}/{r['p95_ms']:.1f}")
        for key, row in cases.items():
            cells.append(f"{key} {row['eligible_cases']}/{row['worst_score']}/{row['mean_score']}/{row['min_accuracy']:.3%}")
        yield " | ".join(cells)
    for row in result["dual_deltas"]:
        yield (f"{row['dual']} - {row['busy_source']} 빌더 차이 {row['builder_differences']} "
               f"정책 차이 {row['policy_differences']} 평균점 차이 "
               + ", ".join(f"{k} {v['mean_score']}" for k, v in row["projection_deltas"].items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--goal", type=Path, default=ROOT)
    parser.add_argument("--busy-trials", type=int, nargs="+", choices=(5, 6, 8), default=(5, 6, 8))
    parser.add_argument("--dual", action="store_true", help="완비된 T9 정책도 재검증해 차이 계산")
    parser.add_argument("--dual-package", type=Path, help="T9 실제 pilot 경로 (기본 bundles/dual2/pilot)")
    parser.add_argument("--cases", choices=tuple(CASES), nargs="+", default=tuple(CASES))
    parser.add_argument("--brief", action="store_true", help="비교표만 표시")
    args = parser.parse_args()
    result = review(args.goal, args.busy_trials, dual=args.dual or args.dual_package is not None,
                    dual_package=args.dual_package, cases={k: CASES[k] for k in args.cases})
    if args.brief:
        print("\n".join(brief(result)))
    else:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
