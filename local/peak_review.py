"""L4의 재검사 정책별 직접 추론 원본을 로컬 정답으로 다시 채점한다."""
import argparse
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
import random

import l4_bundle as bundle
import l4_focus as focus
import l4_peaks as suite
import l4_peaks_report as report
import l4_score as scorer
import l4_sweep as sweep
import peak_policy


SPLIT_SEED = 4191
HOLDOUT_COUNT = 200


@dataclass
class _Run:
    rows: list
    selected: set
    wrong: set
    timeouts: set
    outputs: list


def _holdout(items):
    # L4 입력은 이미 시드 233으로 섞였다. 원본 이름순으로 분할한 뒤 현재 입력 순서에 대응시킨다.
    paths = [path for path, _ in items]
    if len(paths) != 1000 or len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("서로 다른 원본 사진 1,000장이 필요합니다.")
    order = sorted(range(len(paths)), key=paths.__getitem__)
    random.Random(SPLIT_SEED).shuffle(order)
    return set(order[-HOLDOUT_COUNT:])


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("원본 JSON에 중복 필드가 있습니다.")
    return obj


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("원본 파일이 누락되었거나 연결 파일입니다.")
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream, object_pairs_hook=_unique)
    except sweep.BROKEN_RECORD as error:
        raise ValueError("측정 원본이 손상됐습니다.") from error


def _score(record, task, answers, tolerance):
    data = record["data"]
    if (set(data) != {"predictions", "features", "model_ms", "decode_ms"}
            or not all(isinstance(value, list) for value in data.values())
            or not all(isinstance(row, list) for row in data["features"])):
        raise ValueError("직접 추론 좌표와 관측 신호, 배치별 시간이 필요합니다.")
    # 실제 장치, 두 정밀도의 검출·관절 그래프 재생 수와 선택·재추론 횟수를 검증한다.
    report.check_evidence(record)
    rule, rows = record["config"]["rule"], data["features"]
    selected = {i for i, row in enumerate(rows) if peak_policy.decision(rule, row)}
    for row in rows:
        # 대비 범위를 넓히면 이미 포함된 관절의 기여량은 줄어들지 않는다.
        if not (row[3] <= row[5] <= row[7] and row[4] <= row[6] <= row[8]):
            raise ValueError("관측된 봉우리별 위치 변화량이 역전됐습니다.")
    score = scorer.score(task, data, answers, tolerance)
    if score["bad_format"] or score["judged"] != len(answers):
        raise ValueError("1,000장의 유효한 관절 좌표가 필요합니다.")
    # 총점만으로는 어떤 오답이 회복됐는지 알 수 없어 동일 판정기로 개별 결과를 대조한다.
    wrong = {i for i, (pair, target) in enumerate(zip(data["predictions"], answers, strict=True))
             if scorer._judge(pair, target, tolerance) == "wrong"}
    timeouts = {i for i in range(len(answers))
                if data["model_ms"][i // task["batch"]] + data["decode_ms"][i // task["batch"]] > scorer.LIMIT_MS}
    if (len(wrong) != score["wrong"] or len(timeouts) != score["timeouts"]
            or len(selected) != record["observed"]["execution"]["recomputed"]):
        raise ValueError("사진별 판정과 집계 또는 실제 재추론 수가 다릅니다.")
    # 좌표는 재채점 직후 놓고, 실험 간 정확히 같은 출력을 확인할 식별값만 메모리에 둔다.
    return _Run(rows, selected, wrong, timeouts, [sweep.fingerprint(p) for p in data["predictions"]])


def _compare(rule, run, off, group):
    prior, wrong, chosen = off.wrong & group, run.wrong & group, run.selected & group
    restored, regressed = prior - wrong, wrong - prior
    changed = {i for i in group if run.rows[i] != off.rows[i]}
    differences = {name: sum(run.rows[i][j] != off.rows[i][j] for i in changed)
                   for j, name in enumerate(peak_policy.FEATURES)}
    # 선택은 해당 실행에서 관측한 값으로 판정한다. 대조군의 신호는 차이 확인에만 쓴다.
    switched = sum(peak_policy.decision(rule, off.rows[i]) != (i in chosen) for i in changed)
    return dict(selected=len(chosen), selected_off_wrong=len(prior & chosen), missed_off_wrong=len(prior - chosen),
                selected_off_correct=len(chosen - prior), recovered=len(restored), regressed=len(regressed),
                recovered_selected=len(restored & chosen), regressed_selected=len(regressed & chosen),
                recovered_unselected=len(restored - chosen), regressed_unselected=len(regressed - chosen),
                common_wrong=len(prior & wrong), selected_still_wrong=len(prior & wrong & chosen),
                wrong=len(wrong), correct=len(group) - len(wrong), timeouts=len(run.timeouts & group),
                net_gain=len(restored) - len(regressed), changed_rows=len(changed),
                changed_values=sum(differences.values()), changed_by_feature=differences, changed_decisions=switched)


def _axis_coverage(runs, group):
    """다른 정책에서 실제로 재검사한 입력과 새 규칙이 고른 입력의 교집합만 센다."""
    off = runs["off"]
    selected = {i for i in group if peak_policy.decision("axis", off.rows[i])}
    observed, conflicts, recovered, regressed = set(), set(), set(), set()
    for i in selected - off.timeouts:
        # 첫 추론 신호가 바뀐 입력이나 시간 초과는 새 규칙의 근거로 활용하지 않는다.
        evidence = {(run.outputs[i], i in run.wrong) for run in runs.values()
                    if i in run.selected and i not in run.timeouts and run.rows[i] == off.rows[i]}
        if len(evidence) > 1:
            conflicts.add(i)
        elif evidence:
            observed.add(i)
            _, wrong = evidence.pop()
            if not wrong and i in off.wrong:
                recovered.add(i)
            if wrong and i not in off.wrong:
                regressed.add(i)
    return dict(mode="overlap_only", selected=len(selected), covered=len(observed),
                unknown=len(selected - observed), conflicting_coordinates=len(conflicts),
                selected_off_wrong=len(selected & off.wrong), covered_off_wrong=len(observed & off.wrong),
                recovered=len(recovered), regressed=len(regressed))


def _summary(runs, group):
    off = runs["off"]
    return dict(n=len(group), off_wrong=len(off.wrong & group), axis_overlap=_axis_coverage(runs, group),
                common_wrong_all=len(group.intersection(*(run.wrong for run in runs.values()))),
                rules={rule: _compare(rule, run, off, group) for rule, run in runs.items()})


def collect(package, folder, *, partial=False):
    """직접 검증이 끝난 정책만 대조한다. HTTP 구간이나 개별 사진 정보는 출력하지 않는다."""
    state = suite.identity(bundle.verify(package), False)
    if folder.is_symlink() or _read(folder / "state.gz") != state:
        raise ValueError("측정 원본과 실험 패키지의 실행 정보가 다릅니다.")
    tasks = suite.tasks()
    files = {p.name.removesuffix(".json.gz"): p for p in folder.glob("*.json.gz")}
    if files.keys() - tasks.keys():
        raise ValueError("실험 계획에 없는 측정 파일이 있습니다.")
    cases = suite.configurations()
    direct = {cases[t["name"]]["rule"]: (key, t) for key, t in tasks.items() if t["kind"] == "validation"}
    missing = [rule for rule, (key, _) in direct.items() if key not in files]
    if "off" in missing or len(direct) - len(missing) < 2 or (missing and not partial):
        raise ValueError("대조군 및 비교 정책의 직접 추론 원본이 부족합니다.")
    items, tolerance = bundle._items()
    holdout = _holdout(items)
    answers = [answer for _, answer in items]
    if (any(answer is None for answer in answers) or any(
            type(tolerance[k]) not in (float, int) or not math.isfinite(tolerance[k]) or tolerance[k] <= 0
            for k in ("keypoints_2d_px", "keypoints_3d_mm"))):
        raise ValueError("연습 정답과 허용 오차를 확인하세요.")
    reference = None
    runs = {}
    for rule, (key, task) in direct.items():
        if rule in missing:
            continue
        try:
            record = _read(files[key])
            focus.validate_record(record, key, task, state, suite)
            conditions = record["runtime"], record["observed"]["placement"]
            if reference is None:
                reference = conditions
            elif conditions != reference:
                raise ValueError("대조군과 실행 환경 또는 모델 구성이 다릅니다.")
            runs[rule] = _score(record, task, answers, tolerance)
            del record
        except (AttributeError, KeyError, IndexError, TypeError, OverflowError) as error:
            raise ValueError(f"{rule} 정책의 직접 추론 기록이 손상됐습니다.") from error
    return dict(split_seed=SPLIT_SEED, checked=len(runs), complete=not missing, missing_rules=missing,
                all=_summary(runs, set(range(len(items)))), holdout=_summary(runs, holdout))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--partial", action="store_true", help="직접 검증이 끝난 정책끼리만 비교")
    args = parser.parse_args()
    print(json.dumps(collect(args.package, args.results, partial=args.partial), ensure_ascii=False,
                     allow_nan=False, indent=2))
