"""네트워크 없이 L4 패키지를 만들고 실행 기록을 연습 정답과 대조한다."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import l4_bundle as bundle
import l4_plan as plan
import l4_score
import l4_sweep as sweep
from candidate import candidate_from_result


def transition(task, data, answers, tolerance):
    """연속된 세 구간에서 같은 배처로 받은 응답을 발송 순서대로 나눈다."""
    expected = sum(n * seconds for n, seconds in plan.TRANSITION)
    if not data["sent"] == data["planned"] == len(data["records"]) == expected:
        raise ValueError("전환 부하의 발송 건수가 다릅니다.")
    offset, stages = 0, []
    for label, (rate, seconds) in zip(("before", "loss", "return"), plan.TRANSITION, strict=True):
        count = rate * seconds
        part = dict(data, records=data["records"][offset:offset + count], planned=count, sent=count)
        stage = dict(task, kind="http", stage=label, offset=(task["offset"] + offset) % len(answers),
                     rps=rate, seconds=seconds)
        record = l4_score.score(stage, part, answers, tolerance)
        record.pop("ok_ms")
        stages.append(record)
        offset += count
    return dict(**task, stages=stages, schedule_ok=all(s["schedule_ok"] for s in stages),
                return_ge_99=stages[-1]["success_rate"] >= .99)


def expected_tasks(folder, state, *, skip_selection=False, fallback=None):
    cases = {**plan.variants(), **sweep.diagnostics(state)}
    tasks = {k: t for name in cases for k, t in plan.isolated_tasks(name)}
    tasks.update(plan.tasks(plan.CONTROL, 4))
    if not skip_selection and (folder / "selection.gz").exists():
        saved = sweep.read(folder / "selection.gz")
    elif fallback:
        saved = fallback
    else:
        return cases, tasks, []
    finalists = saved.get("finalists") if isinstance(saved, dict) else None
    if (not isinstance(finalists, list) or len(finalists) != 3 or saved.get("state") != state
            or any(not isinstance(pair, list) or len(pair) != 2 or type(pair[0]) is not str
                   or type(pair[1]) is not int for pair in finalists)
            or finalists[0][0] not in plan.variants() or finalists[0][0] in (plan.CONTROL, "fp32")
            or finalists[1][0] not in (plan.CONTROL, finalists[0][0])
            or finalists != [[finalists[0][0], 4], [finalists[1][0], 3], [finalists[1][0], 8]]):
        raise ValueError("결선 후보 목록이 올바르지 않습니다.")
    for name, size in finalists:
        tasks.update(plan.tasks(name, size))
    return cases, tasks, finalists


def check_evidence(task, config, item, *, use_tf32=False):
    observed, data = item["observed"], item["data"]
    if task["kind"] in ("http", "transition"):
        batches = data.get("batches")
        allowed = {str(i) for i in range(1, task["batch"] + 1)}
        if (not isinstance(batches, dict) or not batches.keys() <= allowed
                or any(type(count) is not int or count <= 0 for count in batches.values())):
            raise ValueError("배치 크기 또는 실행 횟수가 올바르지 않습니다.")
        total = sum(int(k) * n for k, n in batches.items())
        served = sum(row[1] == 200 for row in data["records"])
        if (type(data.get("sent")) is not int or data["sent"] != len(data["records"])
                or not served <= total <= data["sent"]):
            raise ValueError("HTTP 200 응답 수와 추론한 사진 수가 맞지 않습니다.")
    if config.get("rate_switch"):
        if observed.get("rate_switch") is not True:
            raise ValueError("전환 정책의 실행 기록이 없습니다.")
        if task["kind"] in ("screen", "validation"):
            required = "fp32" if task.get("low_load") else "fp16"
            if observed.get("precision") != required:
                raise ValueError("검증할 정밀도와 실행 기록이 다릅니다.")
        else:
            lanes = data.get("lanes", {})
            possible_low = sum(int(k) * v for k, v in batches.items() if int(k) <= 2)
            if (not isinstance(lanes, dict) or not lanes.keys() <= {"fp16", "fp32"}
                    or any(type(v) is not int or v <= 0 for v in lanes.values())
                    or sum(lanes.values()) != total or lanes.get("fp32", 0) > possible_low):
                raise ValueError("정밀도별 실행 수가 전체 배치와 다릅니다.")
            if task.get("stage") == "low" and lanes.get("fp32", 0) != total:
                raise ValueError("저부하 FP32 경로가 적용되지 않았습니다.")
            if task.get("stage") == "peak" and total and not lanes.get("fp16"):
                raise ValueError("고부하 FP16 경로가 적용되지 않았습니다.")
    if config.get("compile_features"):
        for key in ("det", "pose"):
            stat = observed["compiled"][key]
            if stat["calls"] != stat["executions"] or min(stat["compiles"], stat["calls"]) < 1:
                raise ValueError("컴파일된 실행 횟수가 부족합니다.")
    if config.get("preconvert_half") and observed["half_weights"]["saved_bytes"] <= 0:
        raise ValueError("가중치 변환 근거가 없습니다.")
    if "backend" in config:
        fixed = config["backend"].endswith("-fixed")
        ranked = config["backend"] in plan.RANKED
        for key in ("det", "pose"):
            placement = observed["placement"][key]
            if (placement["warmup_batches"] != list(range(1, plan.ORT_BATCH + 1))
                    or placement.get("io_binding") is not True or placement.get("use_tf32") is not use_tf32):
                raise ValueError("ONNX 부분 배치 예열, GPU 입출력 또는 정밀도 검증 기록이 누락됐습니다.")
            if fixed:
                if placement.get("fixed_batch") != plan.ORT_BATCH or placement.get("dedicated_stream") is not True:
                    raise ValueError("고정 배치와 공급자 전용 스트림 검증이 필요합니다.")
                if key == "det" and (placement.get("slots") != 256 or placement.get("channels") != 5
                                      or not re.fullmatch("[0-9a-f]{64}", str(placement.get("fixed_sha256")))):
                    raise ValueError("고정 크기 검출 출력의 검증 기록이 없습니다.")
            elif placement.get("fixed_batch") is not None:
                raise ValueError("가변 실행에 고정 배치 결과가 섞였습니다.")
            if ranked:
                if placement.get("dedicated_stream") is not True:
                    raise ValueError("최고점 요약 실행의 전용 스트림 기록이 없습니다.")
                if key == "det":
                    dense = observed.get("dense_images")
                    n = total if task["kind"] in ("http", "transition") else task["n"]
                    if (placement.get("summary_bytes") != 36 or placement.get("per_image") is not True
                            or not re.fullmatch("[0-9a-f]{64}", str(placement.get("ranked_sha256")))
                            or type(dense) is not int or not 0 <= dense <= n
                            or observed.get("detector_bytes") != n*36 + dense*84*8400*4):
                        raise ValueError("최고점 요약 바이트와 사진별 복구 내역이 일치하지 않습니다.")
            elif "ranked_sha256" in placement:
                raise ValueError("다른 검출 요약 결과가 섞였습니다.")
            if config["backend"].startswith("cuda"):
                if (set(placement["convolutions"]) != {"CUDAExecutionProvider"}
                        or placement["convolutions"]["CUDAExecutionProvider"] <= 0):
                    raise ValueError("CUDA 합성곱 실행 기록이 없습니다.")
            elif (placement["trt_kernels"] <= 0 or
                  set(placement["convolutions"]) - {"TensorrtExecutionProvider"}):
                raise ValueError("TensorRT 엔진 실행 기록이 없습니다.")
            else:
                dims = "640x640x3" if key == "det" else "384x288x3"
                expected = {label: f"pixels:{plan.ORT_BATCH if fixed else size}x{dims}" for label, size in
                            (("min", 1), ("opt", 3), ("max", plan.ORT_BATCH))}
                if placement.get("trt_profile") != expected or placement.get("trt_fp16_enable") is not True:
                    raise ValueError("TensorRT 정밀도 또는 배치 설정이 서비스와 다릅니다.")
    sizes = plan.SIZES if task["kind"] == "screen" else plan.graph_sizes(task["batch"])
    for name in ("detector", "pose"):
        if not config.get(name + "_graph"):
            continue
        counts = observed["replays"][name]
        if task["kind"] in ("http", "transition"):
            expected = data["batches"]
        else:
            full, rest = divmod(task["n"], task["batch"])
            expected = {str(task["batch"]): full}
            if rest:
                expected[str(rest)] = 1
        if counts != {str(n): expected.get(str(n), 0) for n in sizes}:
            raise ValueError("CUDA 그래프 실측 횟수가 일치하지 않습니다.")


def collect(folder, manifest, *, rehearsal=False):
    state = sweep.state_for(manifest, rehearsal)
    try:
        actual = sweep.read(folder / "state.gz")
    except sweep.BROKEN_RECORD as exc:
        raise ValueError("실행 식별 기록이 손상되어 다른 실험과 구분할 수 없습니다.") from exc
    if actual != state:
        raise ValueError("리허설, 실측 또는 측정 패키지가 일치하지 않습니다.")
    scores, runtimes, events = {}, {}, []
    fallback = None
    for key in ("core", "summary"):
        path = folder / (key + ".gz")
        if not path.exists():
            events.append({"missing": key})
            continue
        try:
            summary = sweep.read(path)
        except sweep.BROKEN_RECORD:
            events.append({"corrupt": path.name})
            continue
        if summary["state"] != state:
            raise ValueError("측정 환경이 다릅니다.")
        events.extend(summary["events"])
        if key == "core" and summary.get("finalists"):
            fallback = summary
    # 회수 중 결선 파일이 사라진 경우 같은 패키지의 코어 기록으로 부분 집계만 복원한다.
    if not (folder / "selection.gz").exists():
        events.append({"missing": "selection.gz"})
    try:
        cases, tasks, finalists = expected_tasks(folder, state, fallback=fallback)
    except sweep.BROKEN_RECORD:
        events.append({"corrupt": "selection.gz"})
        cases, tasks, finalists = expected_tasks(folder, state, skip_selection=True, fallback=fallback)
    unverified = {}
    if not finalists:
        # 두 출처 모두 없으면 계획상 가능한 결선만 미확인으로 분리한다. 다른 키는 계속 거부한다.
        for name in plan.variants():
            if name == "fp32":
                continue
            for size in ((3, 8) if name == plan.CONTROL else (3, 4, 8)):
                unverified.update(plan.tasks(name, size))
    if not rehearsal:
        answers, tolerance = bundle.answers()
    for path in sorted(folder.glob("*.json.gz")):
        key = path.name.removesuffix(".json.gz")
        task = tasks.get(key) or unverified.get(key)
        if not task:
            raise ValueError(f"예정한 실행이 아닙니다. {key}")
        try:
            item = sweep.read(path)
        except sweep.BROKEN_RECORD:
            events.append({"corrupt": path.name})
            continue
        if (item["state"] != state or item["key"] != key or item["task"] != task
                or item["config"] != cases[task["name"]]):
            raise ValueError(f"예정한 실행이 아닙니다. {key}")
        if key not in tasks:
            events.append({"unverified": path.name})
            continue
        if rehearsal:
            checked = task.get("n", 3 if task["kind"] == "transition" else 1)
            if item["data"] != {"checked": checked} or item["runtime"] != {"device": "mock"}:
                raise ValueError("리허설 결과를 확인하세요.")
            scores[key] = dict(kind=task["kind"])
            continue
        engine = item["config"].get("backend", "torch")
        runtime = item["runtime"]
        if engine in plan.ALL_ORT and (not runtime.get("onnxruntime") or
                                      (engine.startswith("trt-") and not runtime.get("tensorrt"))):
            raise ValueError("ONNX 실행 환경 버전이 누락됐습니다.")
        if (runtime["device"].split()[-1] != "L4" or runtimes.setdefault(engine, runtime) != runtime):
            raise ValueError("서로 다른 장비나 실행 환경입니다.")
        check_evidence(task, item["config"], item)
        evaluate = transition if task["kind"] == "transition" else l4_score.score
        row = evaluate(task, item["data"], answers, tolerance)
        row["observed"] = item["observed"]
        if "batches" in item["data"]:
            row["batches"] = item["data"]["batches"]
        scores[key] = row
    missing = sorted(tasks.keys() - scores.keys())
    invalid = [k for k, v in scores.items() if v.get("schedule_ok") is False]
    invalid.extend(k for k in missing if (folder / (k + ".invalid.gz")).exists())
    complete = bool(finalists) and not (events or missing or invalid)
    ranking = [] if rehearsal else l4_score.rank(scores)
    for row in scores.values():
        row.pop("ok_ms", None)
    # 모든 실험이 끝났더라도 비교 순위만으로는 배포 후보를 만들지 않는다.
    winner = next((row["policy"] for row in ranking if not row["blocked_by"]), None) if complete else None
    return dict(state=state, complete=complete, runtimes=runtimes, events=events, missing=missing,
                invalid=invalid, finalists=finalists, checked=len(scores), scores=scores,
                ranking=ranking, winner=winner)


def save_report(target, report):
    target.mkdir(parents=True, exist_ok=False)
    (target / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    if report["winner"]:
        (target / "winner.json").write_text(json.dumps(report["winner"], indent=2))


def verify_policies(onnx=False):
    # 사용자의 레지스트리에 접근하거나 제출 파일에 쓰지 않는다.
    policies = set()
    for name in (*plan.variants(), plan.ADAPTIVE, *(plan.ALL_ORT if onnx else ())):
        sizes = (plan.ORT_BATCH,) if name in plan.ALL_ORT else (3, 4, 8)
        if name == plan.ADAPTIVE:
            sizes = (8,)
        if name == "fp32":
            continue
        for maximum in sizes:
            for policy in plan.policies(name, maximum):
                runtime = ("ort-runtime" if name.startswith("trt-") else "ort-cuda") if name in plan.ALL_ORT else "torch"
                _, _, result = candidate_from_result("ghcr.io/example/pose:fixture", policy, runtime=runtime)
                if (result.security_points, result.ops_points, result.gpu_max) != (10, 5, 8):
                    raise RuntimeError("후보 설정이 템플릿 검증을 통과하지 못했습니다.")
                policies.add(tuple(sorted(policy.items())))
    return len(policies)


def source_changes(manifest):
    names = []
    # 과거에 만든 패키지로 현재 소스의 검사가 통과하는 것을 방지한다.
    for name in bundle.INFERENCE + bundle.RUNNER + (bundle.ONNX if manifest["onnx"] else ()):
        base = bundle.pilot.ROOT / "inference" if name in bundle.INFERENCE else bundle.pilot.HERE
        if bundle._digest(base / name) != manifest["files"][name]:
            names.append(name)
    return names


def check_sources(manifest):
    names = source_changes(manifest)
    if names:
        raise ValueError(f"빌드 후 {names[0]} 변경 감지. 새 경로에 패키지를 다시 만드세요.")


def archive_results(folder, manifest):
    """이전 패키지의 표본만 재판정한다. 현재 버전의 채택 후보는 절대 내보내지 않는다."""
    different = source_changes(manifest)
    if set(different) & {"l4_plan.py", "l4_sweep.py"}:
        raise ValueError("수집 당시의 실행 계획과 기록 형식이 필요합니다.")
    report = collect(folder, manifest)
    report.update(archive_only=True, changed_since_run=different, winner=None)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "rehearse", "collect", "archive"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--onnx", action="store_true")
    parser.add_argument("--suite", choices=plan.SUITES, help="패키지 생성 시 전체 또는 ONNX 한 쌍을 지정")
    parser.add_argument("--results", type=Path, help="회수한 out/L4 디렉터리")
    parser.add_argument("--export", type=Path, help="새 로컬 보고서 디렉터리")
    args = parser.parse_args()
    folder = args.folder.resolve()
    if args.action == "pack":
        suite = args.suite or "full"
        if suite != "full" and not args.onnx:
            parser.error("선택 측정에는 --onnx를 지정하세요.")
        manifest = bundle.build(folder, onnx=args.onnx, suite=suite)
        print(json.dumps(dict(files=len(manifest["files"]), bundle=sweep.fingerprint(manifest),
                              **plan.describe(args.onnx, suite))))
        return 0
    if args.suite:
        parser.error("이미 만들어진 패키지의 범위를 바꿀 수 없습니다.")
    manifest = bundle.verify(folder)
    if args.action == "archive":
        if not args.export or not args.results:
            parser.error("보관용 집계에는 --results와 --export가 필요합니다.")
        report = archive_results(args.results, manifest)
        save_report(args.export, report)
        print(json.dumps({k: report[k] for k in ("checked", "complete", "archive_only", "changed_since_run")}))
        return 0
    check_sources(manifest)
    if args.action == "rehearse":
        if args.results or args.export:
            parser.error("리허설은 별도 실측 경로를 사용하지 않습니다.")
        # 복구 검사는 기존 정상 결과에 영향을 주지 않도록 새 패키지에서만 수행한다.
        work = folder / "out/rehearsal"
        if work.exists():
            raise ValueError("리허설은 빈 작업 폴더가 필요합니다.")
        cmd = [sys.executable, "-B", str(folder / "l4_sweep.py"), "--rehearse"]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        before = {p.name: p.stat().st_mtime_ns for p in work.glob("*.json.gz")}
        interrupted = ["screen-direct-b3.json.gz", "final-adaptive8-b2.json.gz"]
        families = sweep.diagnostics(sweep.state_for(manifest, True))
        if "cuda" in families:
            interrupted.extend(("http-cuda-b4-p0-q1-peak.json.gz", "transition-trt-fp16-q0.json.gz"))
        if "cuda-fixed" in families:
            interrupted.extend(("http-cuda-fixed-b4-p0-q1-split-peak.json.gz",
                                "transition-trt-fp16-fixed-q1-split.json.gz"))
        if "cuda-ranked" in families:
            interrupted.extend(("http-cuda-ranked-b4-p0-q1-split-peak.json.gz",
                                "transition-trt-fp16-ranked-q1-split.json.gz"))
        for name in interrupted:
            (work / name).rename(work / (name + ".interrupted"))
        subprocess.run(cmd + ["--resume"], check=True, stdout=subprocess.DEVNULL)
        changed = [p.name for p in work.glob("*.json.gz") if p.stat().st_mtime_ns != before.get(p.name)]
        report = collect(work, manifest, rehearsal=True)
        if not report["complete"] or sorted(changed) != sorted(interrupted) or report["winner"] is not None:
            raise RuntimeError("모의 측정 중단 후 복구 검증 실패")
        policies = verify_policies(manifest["onnx"])
        # 실제 장비로 보낼 파일과 로컬 검사 출력을 분리한다.
        with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
            work.rename(Path(temp) / "verified")
        print(json.dumps(dict(mode="rehearsal", suite=manifest.get("suite", "full"),
                              files=len(manifest["files"]), checked=report["checked"],
                              resumed=sorted(changed), policies=policies, winner=None)))
        return 0
    if not args.export or not args.results:
        parser.error("실측 집계에는 --results와 --export가 필요합니다.")
    report = collect(args.results, manifest)
    save_report(args.export, report)
    print(json.dumps({k: report[k] for k in ("complete", "checked", "missing", "invalid", "events", "winner")}))
    return 0 if report["winner"] else 2


if __name__ == "__main__":
    sys.exit(main())
