"""같은 TensorRT 연산 조건을 다시 준비했을 때 오답이 얼마나 겹치는지 대조한다."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import re

import fleet_trials
import l4_bundle as bundle
import l4_errors as errors
import l4_focus as focus
import l4_focus_report as judge
import l4_sweep as sweep
import live_http


def engine_group(placement):
    result = {}
    for stage in ("det", "pose"):
        data = placement["fast"][stage]
        policy = data.get("selective", {})
        result[stage] = dict(graph=data["graph_sha256"], options=data["options"],
                             precision_policy=policy.get("policy_sha256"),
                             scope=policy.get("receipt", {}).get("scope"),
                             tf32=data["tf32"], int8=data["int8"], capture=data["captured_batches"],
                             runtime={k: data["runtime"][k] for k in
                                      ("gpu", "architecture", "torch", "cuda", "onnx", "tensorrt",
                                       "capability", "tf32_override")})
    return result


def _keys(placement, field):
    return tuple(placement["fast"][k][field] for k in ("det", "pose"))


def _read(label, package, folder, answers, tolerance, inputs, missing):
    manifest = bundle.verify(package)
    suite, check = fleet_trials.protocol(manifest["suite"])
    state = suite.identity(manifest, False)
    if (folder.is_symlink() or sweep.read(folder / "state.gz") != state
            or live_http.samples(package / "sample")[1] != inputs):
        raise ValueError("실행 원본과 연습 사진 순서가 다릅니다.")
    summary = sweep.read(folder / "summary.gz")
    planned = suite.tasks()
    if summary["state"] != state or set(summary["missing"]) - planned.keys():
        raise ValueError("시험 원본과 종료 기록이 다릅니다.")
    for key, task in planned.items():
        if task["kind"] not in ("validation", "screen") or task["n"] != bundle.COUNT:
            continue
        path = folder / (key + ".json.gz")
        if key in summary["missing"]:
            if path.exists() or path.is_symlink():
                raise ValueError("종료 기록의 누락과 원본 목록이 다릅니다.")
            missing.append(label + "/" + key)
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError("비교 대상의 전수 측정이 없습니다. " + key)
        record = sweep.read(path)
        focus.validate_record(record, key, task, state, suite)
        check(record)
        placement = record["observed"]["placement"]
        if "busy" in placement:
            placement = placement["busy" if task["kind"] == "screen" else "normal"]
        if "fast" not in placement or "det" not in placement["fast"]:
            continue
        if placement.get("reference") or "warp" in placement.get("input", {}):
            continue
        fast = placement["fast"]
        if any(stage.get("confidence") for stage in fast.values()):
            continue
        predictions = record["data"]["predictions"]
        metrics = errors.distances(predictions, answers)
        score, _ = judge.score(task, record["data"], answers, tolerance)
        if score["timeouts"] or score["correct"] + score["wrong"] != bundle.COUNT:
            raise ValueError("시한 내의 전체 직접 측정만 비교합니다.")
        yield dict(tag=label + "/" + key, group=engine_group(placement), metrics=metrics,
                   plan=_keys(placement, "engine_sha256"), cache_key=_keys(placement, "cache_key"),
                   source=state["bundle"], record=bundle._digest(path),
                   adapter=fast["det"]["runtime"]["adapter_sha256"],
                   correct=score["correct"], fps=round(score["images_per_second"], 3),
                   coordinates=sweep.fingerprint(predictions))


def summarize(rows, tolerance):
    """같은 엔진 두 개를 공유한 측정을 새 빌드로 세지 않는다."""
    if not rows or len({r["tag"] for r in rows}) != len(rows):
        raise ValueError("중복되지 않는 측정 식별자가 필요합니다.")
    groups = defaultdict(list)
    for row in rows:
        groups[sweep.fingerprint(row["group"])].append(row)
    result = []
    for group in groups.values():
        if len(group) < 2:
            continue
        builds = {r["plan"] for r in group}
        mismatches = {}
        checks = {}
        for row in group:
            key = row["tag"]
            failed = {i for i, (x, z) in enumerate(row["metrics"])
                      if x > tolerance["keypoints_2d_px"] or z > tolerance["keypoints_3d_mm"]}
            if len(row["metrics"]) != bundle.COUNT or len(failed) != bundle.COUNT - row["correct"]:
                raise ValueError("독립 검사와 허용 오차 기준의 차이가 있습니다.")
            mismatches[key] = failed
            checks[key] = {k: row[k] for k in ("source", "record", "correct", "fps")}
        pairs = []
        for a, b in combinations(group, 2):
            x, y = mismatches[a["tag"]], mismatches[b["tag"]]
            pairs.append(dict(a=a["tag"], b=b["tag"],
                              same_engine=a["plan"] == b["plan"],
                              same_build_key=a["cache_key"] == b["cache_key"],
                              same_adapter=a["adapter"] == b["adapter"],
                              same_coordinates=a["coordinates"] == b["coordinates"],
                              common_wrong=len(x & y), a_only=len(x - y), b_only=len(y - x)))
        union = set.union(*mismatches.values())
        overlap = set.intersection(*mismatches.values())
        result.append(dict(settings=group[0]["group"], checks=checks, pairs=pairs, plans=len(builds),
                           always_correct=bundle.COUNT - len(union), always_wrong=len(overlap),
                           unstable=len(union - overlap), lowest_correct=min(r["correct"] for r in group),
                           highest_correct=max(r["correct"] for r in group)))
    return dict(mode="repeated_inference", count=bundle.COUNT, records=len(rows), groups=result,
                notes=["같은 JPEG 순서·모델·최적화 조건·라이브러리의 직접 실행만 비교한다.",
                       "같은 엔진 파일과 같은 빌드 키, 실행 어댑터 원문의 일치 여부를 따로 표시한다.",
                       "외부 서버 부하, 숨은 사진 분포와 원인별 영향은 판정할 수 없다.",
                       "검증은 로컬에서만 한다. 사진이나 좌표를 식별해 서비스 동작을 바꾸지 않는다."])


def review(inputs):
    rows, missing = [], []
    items, _ = bundle._items()
    identity = live_http.digest(path.read_bytes() for path, _ in items)
    answers, tolerance = bundle.answers()
    for label, package, folder in inputs:
        if not re.fullmatch("[a-zA-Z0-9-]{1,20}", label):
            raise ValueError("실험 이름은 영문·숫자와 하이픈으로 제한됩니다.")
        rows.extend(_read(label, Path(package), Path(folder), answers, tolerance, identity, missing))
    return dict(summarize(rows, tolerance), missing=missing)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", action="append", nargs=3, metavar=("NAME", "PACKAGE", "OUT"), required=True)
    print(json.dumps(review(cli.parse_args().source), ensure_ascii=False, allow_nan=False))
