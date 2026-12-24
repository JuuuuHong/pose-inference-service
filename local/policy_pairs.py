"""같은 사진 순서와 부하에서 두 정책 간 정답 수 차이를 응답 여부와 판정 변화로 나눈다."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import fleet_trials
import l4_bundle
import l4_focus as focus
import l4_focus_report as judge
import l4_score as score
import l4_sweep as sweep
import saturation_review as saturation


def outcomes(task, data, answers, tolerance):
    """채점기와 같은 순서로 처리한다. 반환값은 로컬에서만 비교하고 집계에 식별자를 남기지 않는다."""
    judged, _ = judge.score(task, data, answers, tolerance)
    expected = Counter()
    for part in judged.get("stages", [judged]):
        expected.update({k: part[k] for k in ("correct", "wrong", "failed")})
    results = []
    for n, (idx, status, ms, xy, xyz) in zip(data["request_batches"], data["records"], strict=True):
        if type(n) is not int or not 0 <= n <= task["batch"] or status == 200 and not n:
            raise ValueError("실행한 배치 크기를 확인할 수 없습니다.")
        if status != 200 or ms > score.LIMIT_MS:
            tag = "failed"
        else:
            tag = "correct" if score._judge((xy, xyz), answers[idx], tolerance) == "ok" else "wrong"
        results.append((idx, n, tag))
    if Counter(t for _, _, t in results) != expected:
        raise ValueError("짝을 이루는 판정과 개별 측정의 점수가 다릅니다.")
    return results


def photos(rows):
    observed = defaultdict(set)
    joint = defaultdict(set)
    counts = Counter()
    for i, n, label in rows:
        counts[label] += 1
        if label != "failed":
            observed[i].add(label)
            joint[(i, n)].add(label)
    return dict(sent=len(rows), correct=counts["correct"], wrong=counts["wrong"], failed=counts["failed"],
                unique_judged=len(observed), unique_wrong=sum("wrong" in s for s in observed.values()),
                changed_on_repeat=sum(len(s) > 1 for s in observed.values()),
                changed_same_batch=sum(len(s) > 1 for s in joint.values()))


def paired(a, b):
    matrix = Counter()
    overlap = [defaultdict(set), defaultdict(set)]
    changed_size = Counter()
    for left, right in zip(a, b, strict=True):
        i, n, first = left
        j, m, second = right
        if i != j:
            raise ValueError("정책별 사진 도착 순번이 다릅니다.")
        matrix[(first, second)] += 1
        for index, label in enumerate((first, second)):
            if label != "failed":
                overlap[index][i].add(label)
        if "failed" not in (first, second):
            changed_size[n != m, first != second] += 1
    before, after = photos(a), photos(b)
    admission = matrix["failed", "correct"] - matrix["correct", "failed"]
    changed = matrix["wrong", "correct"] - matrix["correct", "wrong"]
    wrong_admission = matrix["failed", "wrong"] - matrix["wrong", "failed"]
    if (admission + changed != after["correct"] - before["correct"]
            or wrong_admission - changed != after["wrong"] - before["wrong"]):
        raise ValueError("처리량과 판정 변화의 합이 정책 차이와 다릅니다.")
    common = overlap[0].keys() & overlap[1].keys()
    only = [current.keys() - other.keys() for current, other in (overlap, reversed(overlap))]
    return dict(before=before, after=after, common_photos=len(common),
                common_photos_outcomes_differ=sum(overlap[0][i] != overlap[1][i] for i in common),
                before_only_photos=len(only[0]), after_only_photos=len(only[1]),
                both_judged=sum(changed_size.values()), both_same_batch=changed_size[False, False] + changed_size[False, True],
                changed_same_batch=changed_size[False, True], changed_different_batch=changed_size[True, True],
                delta_correct_from_service=admission, delta_correct_from_judged=changed,
                delta_wrong_from_service=wrong_admission,
                matrix={x + "_to_" + y: matrix[x, y] for x in ("correct", "wrong", "failed")
                        for y in ("correct", "wrong", "failed")})


def collect(package, raw, *, partial=False):
    manifest = l4_bundle.verify(package)
    name = manifest["suite"]
    if name not in ("kernels", "peaks", "flow", "routed", "dual", "tensor", "branches", "surge", "reserve", "tactics", "warp"):
        raise ValueError("요청 단위 배치 기록이 있는 실험을 지정하세요.")
    suite, check = fleet_trials.protocol(name)
    state = suite.identity(manifest, False)
    if raw.is_symlink() or sweep.read(raw / "state.gz") != state:
        raise ValueError("수집 폴더와 실행한 묶음이 다릅니다.")
    tasks = suite.tasks()
    files = {f.name.removesuffix(".json.gz"): f for f in raw.glob("*.json.gz")}
    if files.keys() - tasks.keys() or not files or not partial and files.keys() != tasks.keys():
        raise ValueError("미완료 또는 계획과 다른 측정입니다.")
    answers, tolerance = l4_bundle.answers()
    groups = defaultdict(dict)
    singles = {}
    for key, task in tasks.items():
        if key not in files or task.get("stage", task["kind"]) not in ("high", "peak", "transition"):
            continue
        record = saturation._read(files[key])
        focus.validate_record(record, key, task, state, suite)
        check(record)
        t = task.get("stage", task["kind"])
        model = task["name"]
        label = key.removeprefix("http-").removeprefix("transition-").removeprefix(model+"-")
        if t != "transition":
            label = label.removesuffix("-" + t)
        fixed = dict(task)
        del fixed["policy"]
        sig = sweep.fingerprint((fixed, record["config"], record["runtime"], record["observed"]["placement"]))
        rows = outcomes(task, record["data"], answers, tolerance)
        singles[key] = photos(rows)
        if label in groups[model, t]:
            raise ValueError("중복된 정책의 측정이 있습니다.")
        groups[model, t][label] = sig, rows
    comparisons, excluded = [], []
    for (model, stage), versions in groups.items():
        for a, b in combinations(versions, 2):
            desc = dict(model=model, stage=stage, first=a, second=b)
            sig, left = versions[a]
            other, right = versions[b]
            if other != sig:
                excluded.append(desc)
                continue
            comparisons.append(dict(**desc, **paired(left, right)))
    return dict(state=state, complete=files.keys() == tasks.keys(), cases=singles,
                comparisons=comparisons, excluded=excluded, notes=[
                    "같은 실행 환경·엔진·예열 기록과 입력 순서가 있는 정책만 대조했다.",
                    "각 요청 순번에서 한쪽만 응답한 차이와 양쪽이 응답했을 때의 정답 변화를 따로 센다.",
                    "사진별 비교는 반복 요청을 한 장으로 묶는다. 서로 다른 요청이 독립 표본이라는 가정은 쓰지 않는다."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    print(json.dumps(collect(args.bundle, args.results, partial=args.partial), allow_nan=False, ensure_ascii=False))
