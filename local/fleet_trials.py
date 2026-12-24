"""선별 실험의 원본을 다시 채점해 대수별 비교에 필요한 정확한 지연 분포를 만든다."""
from pathlib import Path

import l4_focus as focus
import l4_focus_report as judge
import l4_projection as projection
from l4_sweep import fingerprint


SUITES = ("focus", "refine", "finish", "mixed", "kernels", "peaks", "flow", "routed", "dual", "tensor", "branches", "surge", "reserve", "tactics", "warp")


def protocol(name):
    """각 측정에 사용한 묶음별 실행 근거 검사기를 고른다."""
    if name == "focus":
        return focus, judge.check_evidence
    if name == "refine":
        import l4_refine_report as report
    elif name == "finish":
        import l4_finish_report as report
    elif name == "mixed":
        import l4_mixed_report as report
    elif name == "kernels":
        import l4_kernels_report as report
    elif name == "peaks":
        import l4_peaks_report as report
    elif name == "flow":
        import l4_flow_report as report
    elif name == "warp":
        import l4_warp_report as report
    elif name == "routed":
        import l4_routed_report as report
    elif name == "dual":
        import l4_dual_report as report
    elif name == "surge":
        import l4_surge_report as report
    elif name == "tensor":
        import l4_tensor_report as report
    elif name == "branches":
        import l4_branches_report as report
    elif name == "reserve":
        import l4_reserve_report as report
    elif name == "tactics":
        import l4_tactics_report as report
    else:
        raise ValueError("지원하지 않는 선별 실험입니다.")
    return report.suite, report.check_evidence


def groups(tasks):
    """기존 추정의 이름을 유지하고 전환 검사와 전체 정책이 일치하는 표본만 묶는다."""
    result = {}
    for key, transition in tasks.items():
        if transition["kind"] != "transition":
            continue
        name, policy = transition["name"], transition["policy"]
        tag = key.removeprefix("transition-")
        if name == focus.RECOVERED:
            tag = tag.replace(focus.RECOVERED + "-", "ranked-", 1)
        matching = {k: t for k, t in tasks.items() if t["name"] == name and t.get("policy", policy) == policy}
        tests = {t["stage"]: k for k, t in matching.items() if t["kind"] == "http"}
        screens = [k for k, t in matching.items() if t["kind"] == "screen"]
        validations = [k for k, t in matching.items() if t["kind"] == "validation"]
        if (tag in result or len(validations) != 1 or len(matching) != len(tests) + len(screens) + 2
                or {role: tasks[k]["rps"] for role, k in tests.items()} != dict(focus.plan.RATES)
                or any(t["batch"] != transition["batch"] for t in matching.values() if t["kind"] != "screen")):
            raise ValueError("측정 계획의 이름, 배치 또는 정책별 부하 구간이 모호합니다. " + key)
        result[tag] = (dict(tests, transition=key), validations[0], screens)
    return result


def _recheck(report, package, raw, suite, validator, tasks, wanted):
    """기존 수집기가 읽은 같은 원본에서 정답 지연만 별도로 보존한다."""
    summary = raw / "summary.gz"
    if (summary.is_symlink() or summary.exists() and not summary.is_file()
            or projection.read_record(raw, "state.gz") != report["state"]):
        raise ValueError("원본 측정 폴더와 상태·종료 파일의 경로를 확인하세요.")
    delays, reference = {}, None
    configs = suite.configurations()

    def check(record):
        nonlocal reference
        key, task = record["key"], record["task"]
        # 파이썬에서 0과 False가 같더라도 측정 계획의 정책과 자료형까지 일치해야 한다.
        if (fingerprint(task) != fingerprint(tasks[key])
                or fingerprint(record["config"]) != fingerprint(configs[task["name"]])):
            raise ValueError("측정 원본의 정책과 실행 설정이 다릅니다. " + key)
        validator(record)
        if key in wanted:
            if reference is None:
                reference = judge.bundle.answers()
            _, delays[key] = judge.score(task, record["data"], *reference)

    # 묶음·실험 계획 해시, 장치, 실행 증거, 원본별 점수와 최종 집계를 기존 수집기로 재검사한다.
    checked = judge.collect(package, raw, partial=True, suite=suite, validator=check)
    if fingerprint(projection.normalized(checked)) != fingerprint(projection.normalized(report)):
        raise ValueError("회수한 원본을 재채점한 결과와 선별 실험 보고서가 다릅니다.")
    return checked, delays


def inputs(report, raw, package, candidates):
    """리허설이나 집계만 있는 보고서를 차단하고 완비된 개별 정책의 민감도만 비교한다."""
    if raw is None or package is None or report["state"].get("mode") != "L4":
        raise ValueError("L4 선별 실험에는 실측 보고서와 원본 --raw 및 측정 패키지 --bundle이 필요합니다.")
    suite, validator = protocol(report["state"]["suite"])
    tasks = suite.tasks()
    policies = groups(tasks)
    if candidates is not None:
        names = {candidates} if isinstance(candidates, str) else set(candidates)
        if not names <= policies.keys():
            raise ValueError("해당 선별 실험에 없는 정책입니다.")
        policies = {tag: value for tag, value in policies.items() if tag in names}
    wanted = {key for http, _, _ in policies.values() for key in http.values()}
    checked, delays = _recheck(report, Path(package), Path(raw), suite, validator, tasks, wanted)
    scores = checked["scores"]
    selected, excluded = {}, {}
    for tag, (http, validation, screens) in policies.items():
        keys = [validation, *screens, *http.values()]
        missing = [k for k in keys if k not in scores]
        if missing:
            excluded[tag] = ["필수 측정 누락 " + k for k in missing]
            continue
        placements = {scores[k]["placement_id"] for k in keys}
        if len(placements) != 1:
            excluded[tag] = ["직접 검증과 부하 검사 사이 실행 엔진 또는 예열 조건이 달라짐"]
            continue
        samples, hists = {}, {}
        for key in http.values():
            row = scores[key]
            for sample in row.get("stages", [row]):
                stage = sample["stage"]
                role = ("t-" if row["kind"] == "transition" else "") + stage
                samples[role] = sample
                hists[role] = projection.histograms(sample, delays[key][stage])
        if any(not sample["correct"] for sample in samples.values()):
            excluded[tag] = ["정답별 지연 근거 없는 구간 " + k for k, v in samples.items() if not v["correct"]]
            continue
        estimate = checked["estimates"][tag]
        task = tasks[http["transition"]]
        name, batch = task["name"], task["batch"]
        if estimate["name"] != name or estimate["policy"] != task["policy"]:
            raise ValueError("연속 전환의 실행 설정과 원본 추정의 정책이 일치하지 않습니다.")
        direct = scores[validation]
        fields = ("name", "batch", "n", "correct", "wrong", "timeouts", "accuracy", "images_per_second",
                  *projection.PCTS)
        checks = {batch: {k: direct[k] for k in fields}}
        if suite.SUITE in ("routed", "dual", "surge", "reserve"):
            screen, = screens
            checks[batch]["busy"] = {k: scores[screen][k] for k in fields}
        evidence = dict(policy=task["policy"], config=suite.configurations()[name], placement_id=direct["placement_id"],
                        records=keys, ok_ms_sha256=fingerprint({k: delays[k] for k in http.values()}),
                        samples={role: {k: row[k] for k in ("rps", "seconds", "sent", "correct", "wrong", "failed")}
                                 for role, row in samples.items()})
        selected[tag] = dict(
            name=name, samples=samples, hists=hists, trial=evidence,
            elapsed={role: samples[role]["elapsed_s"] for role in ("high", "peak")},
            validations=checks, blocked_by=estimate["blocked_by"],
            rates={g: projection.rates(samples, checks, name, g) for g in (False, True)})
    return selected, excluded, checked["checked"]
