"""정밀도·엔진 비교 패키지를 준비하고 회수한 기록을 로컬 정답으로만 판정한다."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import l4_bundle as bundle
import l4_errors
import l4_focus as focus
import l4_plan as plan
import l4_projection as projection
import l4_score as scorer
import l4_sweep as sweep


def counts(raw):
    if (not isinstance(raw, dict) or any(str(i) not in {str(n) for n in range(1, focus.BATCH + 1)}
            or type(v) is not int or v < 0 for i, v in raw.items())):
        raise ValueError("크기별 실행 수가 다릅니다.")
    return Counter({int(i): value for i, value in raw.items() if value})


def check_precision(observed, config, sizes):
    result = observed["fallback"]
    mode, rule = config["mode"], config["rule"]
    if not all(result[k] == config[k] for k in ("mode", "rule", "retry_batch")):
        raise ValueError("재추론 설정이 다릅니다.")
    calls, reasons = result["calls"], result["reasons"]
    if any(type(n) is not int or n < 0 for n in (*calls.values(), *reasons.values())):
        raise ValueError("재추론 집계가 올바르지 않습니다.")
    n, selected = sum(sizes), calls["selected"]
    precise_det = mode in ("det_fp32_pose_fast", "both_fp32")
    precise_pose = mode in ("det_fast_pose_fp32", "both_fp32")
    if (calls["batches"] != len(sizes) or calls["failed_batches"] or not 0 <= selected <= n
            or any(calls[k] != n for k in ("first", "received", "completed"))
            or any(calls[k] != selected for k in ("repeated", "replaced", "retry_batches"))
            or sum(reasons.values()) != selected or rule == "off" and selected
            or calls["redetected"] != (0 if precise_det else selected)
            or calls["reused_current_boxes"] != (selected if precise_det else 0)
            or result["retry_fraction"] != selected / n or result["selected_fraction"] != selected / n):
        raise ValueError("선택한 사진과 실제 재추론·완료 수가 다릅니다.")
    for step, precise, extra in (("det", precise_det, calls["redetected"]), ("pose", precise_pose, selected)):
        for use32 in (False, True):
            key = ("fp32-" if use32 else "fp16-") + step
            expected = Counter(sizes) if precise == use32 else Counter()
            if use32 and extra:
                expected[1] += extra
            if counts(observed["replays"][key]) != expected:
                raise ValueError("캡처 재실행과 첫 추론·재추론 수가 다릅니다. " + key)
    if observed["placement"]["fp16"]["converted"]["saved_bytes"] <= 0:
        raise ValueError("FP16 가중치 변환 기록이 없습니다.")


def check_engine(observed, config, sizes, runtime):
    placement, n = observed["placement"], sum(sizes)
    trt = "trt" in config["group"]
    if not runtime.get("onnxruntime") or trt and not str(runtime.get("tensorrt", "")).startswith("10.4."):
        raise ValueError("실행 엔진 버전이 다릅니다.")
    if set(placement) != {"det", "pose"}:
        raise ValueError("검출과 관절 모델의 실행 기록이 필요합니다.")
    if "backend" in config:
        for p in placement.values():
            if (p["io_binding"] is not True or p["use_tf32"] is not False or p["dedicated_stream"] is not True
                    or p["warmup_batches"] != list(range(1, focus.BATCH + 1))
                    or trt and (p["trt_fp16_enable"] is not True or p["trt_kernels"] < 1)
                    or not trt and p["convolutions"].get("CUDAExecutionProvider", 0) < 1):
                raise ValueError("ONNX 엔진 실행 위치 또는 예열이 다릅니다.")
        stats, det = observed["levels"], placement["det"]
        if (counts(stats["summary_calls"]) != Counter(sizes) or counts(stats["summary_replays"]) != Counter(sizes)
                or det["captured_batches"] != list(range(1, focus.BATCH + 1)) or det["summary_bytes"] != 36
                or len(det["raw_outputs"]) != 6 or not 0 <= stats["dense_images"] <= n
                or stats["detector_bytes"] != 36 * n + stats["dense_images"] * det["raw_bytes_per_image"]
                or observed["output_bytes"]["pose"] != n * 133 * 3 * 4):
            raise ValueError("검출 요약·관절 복원 실행이 다릅니다.")
        return
    for stage, data in placement.items():
        actual = observed["execution"][stage]
        options = data["options"]
        summary = 36 if stage == "det" else 133 * 3 * 4
        expected = Counter(sizes) if config["capture"] else Counter()
        if (data["tf32"] is not False or data["int8"] is not False or not data["dedicated_stream"]
                or data["runtime"]["tensorrt"] != runtime["tensorrt"] or options["maximum"] != focus.BATCH
                or options["precision"] != config["precision"] or options["optimum"] != config["optimum"]
                or not re.fullmatch("[0-9a-f]{64}", data["engine_sha256"]) or data["engine_bytes"] <= 0
                or counts(actual["batches"]) != Counter(sizes) or actual["images"] != n
                or counts(actual["graph_replays"]) != expected or data["summary_bytes"] != summary
                or not 0 <= actual["dense_images"] <= (n if stage == "det" else 0)
                or actual["read_bytes"] != n * summary + actual["dense_images"] * data["raw_bytes_per_image"]):
            raise ValueError("직접 TensorRT 엔진과 요약·복원 실행이 다릅니다.")


def check_evidence(record):
    task, data, config = record["task"], record["data"], record["config"]
    observed = record["observed"]
    sizes = focus.sizes_for(task, data)
    if not sizes or not all(math.isfinite(observed[k]) and observed[k] >= 0
                            for k in ("startup_s", "peak_allocated_mib")):
        raise ValueError("기동·메모리·실행 수를 확인하세요.")
    if "policy" in task:
        if (not math.isfinite(data["ready_s"]) or data["ready_s"] < 0
                or data["admission_ms"] != task["policy"].get("admission_ms", 0)
                or data["expired"] or data["schedule_ok"] is not True):
            raise ValueError("서버 예열 또는 부하 발송 기록이 다릅니다.")
    if "backend" in config and "trt" in config["group"]:
        if not all(re.fullmatch("[0-9a-f]{64}", info["cast_first_sha256"])
                   for info in observed["placement"].values()):
            raise ValueError("TensorRT 입력 변환의 해시가 없습니다.")
    if config["group"] == focus.RECOVERED:
        projection.session.check_evidence(task, config, record)
        if not record["runtime"].get("tensorrt") or observed["output_bytes"]["pose"] != sum(sizes)*133*3*4:
            raise ValueError("TensorRT 버전 또는 관절 출력 수가 다릅니다.")
    elif config["group"] == "precision":
        check_precision(observed, config, sizes)
    else:
        check_engine(observed, config, sizes, record["runtime"])


def score(task, data, answers, tol):
    if task["kind"] in ("validation", "screen"):
        row = scorer.score(task, data, answers, tol)
        projection.check_counts(row, task["n"], False)
        return row, {}
    rows, start, latencies = [], 0, {}
    for part in projection.sections(task):
        n = part["rps"] * part["seconds"]
        section = dict(data, records=data["records"][start:start + n], sent=n, planned=n)
        row = scorer.score(part, section, answers, tol)
        projection.check_counts(projection.normalized(row), n, True)
        if not row["schedule_ok"]:
            raise ValueError("발송 지연이 있는 구간입니다.")
        latencies[row["stage"]] = row.pop("ok_ms")
        rows.append(row)
        start += n
    if not start == len(data["records"]) == data["sent"] == data["planned"]:
        raise ValueError("발송 수가 맞지 않습니다.")
    return (rows[0] if task["kind"] == "http" else dict(task, stages=rows)), latencies


def estimate(scores, delays, suite=focus):
    """같은 정책으로 검증·독립 부하·연속 부하를 모두 마쳤을 때만 환산한다."""
    prices = projection.scaling.schedule(projection.scaling.GUARD_RULE, projection.scaling.Clock()).prices()
    comparisons = {}
    for key, row in scores.items():
        if row["kind"] != "transition":
            continue
        name, policy = row["name"], row["policy"]
        tests = [k for k, task in suite.tests(name) if task.get("policy", policy) == policy]
        if not all(k in scores for k in tests):
            continue
        samples, elapsed, raw, checks, screens = {}, {}, {}, {}, {}
        for other in tests:
            s = scores[other]
            if s["kind"] == "screen":
                screens[other] = s
                continue
            if s["kind"] == "validation":
                checks[s["batch"]] = s
                continue
            for sample in s.get("stages", [s]):
                role = sample["stage"]
                label = ("t-" if s["kind"] == "transition" else "") + role
                samples[label] = sample
                raw[label] = delays[other][role]
                if role in ("high", "peak"):
                    elapsed[role] = sample["elapsed_s"]
        if not all(r["correct"] for r in samples.values()):
            continue
        blocked = [k for k, r in samples.items() if r["correct"] != r["planned"]]
        blocked += [k for k, r in screens.items() if r["correct"] != r["n"] or r["timeouts"]]
        if any(r["correct"] < r["n"] or r["timeouts"] for r in checks.values()):
            blocked.append("validation")
        if suite.SUITE in ("routed", "dual", "surge", "reserve"):
            busy, = screens.values()
            size = busy["batch"]
            if busy["n"] != checks[size]["n"] or busy["n"] != 1000:
                raise ValueError("두 전수 검사에서 같은 1,000장을 처리해야 합니다.")
            checks[size] = dict(checks[size], busy=busy)
        estimate = projection.project_one(name, checks, samples, raw, onset=0, exclude=10,
                                          replacements=(300, 120), prices=prices, elapsed=elapsed)
        tag = key.removeprefix("transition-")
        if tag.startswith(focus.RECOVERED + "-"):
            tag = tag.replace(focus.RECOVERED + "-", "ranked-")
        comparisons[tag] = dict(name=name, policy=policy, blocked_by=blocked, **estimate)
    return comparisons


def collect(package, folder, *, rehearsal=False, partial=False, suite=focus, validator=None):
    manifest = bundle.verify(package)
    state = suite.identity(manifest, rehearsal)
    if sweep.read(folder / "state.gz") != state:
        raise ValueError("회수한 측정과 패키지가 다릅니다.")
    summary = sweep.read(folder / "summary.gz") if (folder / "summary.gz").is_file() else None
    if summary is not None and summary["state"] != state:
        raise ValueError("종료 기록이 다른 실행에 속합니다.")
    tasks, scores, delays, metrics, runtimes, placements = suite.tasks(), {}, {}, {}, {}, {}
    if not rehearsal:
        answers, tol = bundle.answers()
    # 혼잡 정책의 전수 검사도 HTTP 요청별 배치와 비교할 수 있도록 먼저 읽는다.
    files = sorted(folder.glob("*.json.gz"))
    if suite.SUITE in ("routed", "dual", "surge", "reserve"):
        files.sort(key=lambda p: not p.name.startswith(("final-", "screen-")))
    for path in files:
        key = path.name.removesuffix(".json.gz")
        if key not in tasks or path.is_symlink() or not path.is_file():
            raise ValueError("계획에 없는 측정 파일입니다. " + key)
        task = tasks[key]
        record = sweep.read(path)
        focus.validate_record(record, key, task, state, suite)
        if rehearsal:
            scores[key] = None
            continue
        (validator or check_evidence)(record)
        group = record["config"]["group"]
        observed, runtime, data = record["observed"], record["runtime"], record["data"]
        if runtimes.setdefault(group, runtime) != runtime:
            raise ValueError("같은 묶음의 실행 환경이 달라졌습니다.")
        placement = observed.pop("placement")
        # 도중에 프로세스를 다시 시작하면 실행 엔진 또는 예열 조건이 바뀔 수 있다.
        signature = sweep.fingerprint(placement)
        placements.setdefault(signature, placement)
        row, delays[key] = score(task, data, answers, tol)
        if task["kind"] == "validation" or task["kind"] == "screen" and suite.SUITE in ("routed", "dual", "surge", "reserve"):
            metrics[key] = l4_errors.distances(data["predictions"], answers)
        elif task["kind"] != "screen":
            row.update(ready_s=data["ready_s"], batches=data["batches"], elapsed_s=data["elapsed_s"])
            if suite.SUITE in ("flow", "warp"):
                row["step_times"] = data["step_times"]
            if "request_batches" in data:
                import l4_batch_errors
                # 정렬상 결선 직접 측정이 앞선다. 일부 기록만 회수된 경우 비교 근거가 없을 수 있다.
                direct = metrics.get(f"final-{task['name']}-b{task['batch']}")
                if direct is not None:
                    row["comparison"] = l4_batch_errors.summarize(data, direct, answers, tol)
                if suite.SUITE in ("routed", "dual", "surge", "reserve"):
                    busy = metrics.get(f"screen-{task['name']}-b{task['batch']}")
                    if busy is not None:
                        row["busy_comparison"] = l4_batch_errors.summarize(data, busy, answers, tol)
            if task["kind"] == "http":
                projection.duration(task, data)
        scores[key] = dict(row, observed=observed, placement_id=signature)
        if suite.SUITE == "warp" and task["kind"] == "validation":
            # 같은 엔진과 입력에 대해 전수 좌표가 일치하는지 확인한다. 사진이나 좌표는 집계에 넣지 않는다.
            scores[key]["coordinates_sha256"] = sweep.fingerprint(data["predictions"])
    missing = sorted(tasks.keys() - scores.keys())
    complete = bool(summary and not (missing or summary["missing"] or summary["events"]))
    if not complete and (rehearsal or not partial):
        raise ValueError(f"완료되지 않은 비교입니다. 누락 {len(missing)}건")
    result = dict(state=state, checked=len(scores), complete=complete, missing=missing, summary=summary,
                  winner=None)
    if not rehearsal:
        if suite.SUITE == "warp":
            from l4_warp_report import compare
            result["warp"] = compare(scores, placements)
        result.update(runtimes=runtimes, placements=placements, scores=scores, estimates=estimate(scores, delays, suite),
                      errors=l4_errors.analyze(metrics, tol) if metrics else {},
                      note="선별 실험. 연습 정답과 한 대의 루프백 부하를 사용한 추정이며 자동 채택하지 않음.")
    return result


def rehearse(package, suite=focus):
    package = package.resolve()
    manifest = bundle.verify(package)
    command = [sys.executable, "-B", str(package / Path(suite.__file__).name), "--rehearse"]
    raw = package / "out" / "rehearsal"
    if not raw.exists():
        subprocess.run(command, check=True, timeout=150)
    before = collect(package, raw, rehearsal=True, suite=suite)
    # 그룹별로 한 파일이 덜 기록된 상태를 모의한다. 완료된 대조 항목의 재실행도 감지한다.
    if raw.is_symlink() or raw.parent.is_symlink():
        raise ValueError("리허설 폴더를 확인하세요.")
    times = {p.name: p.stat().st_mtime_ns for p in raw.glob("*.json.gz")}
    incomplete = {next(k for k, t in suite.tasks().items()
                       if suite.configurations()[t["name"]]["group"] == group
                       and t["kind"] == "transition") + ".json.gz" for group in suite.LIMITS}
    with tempfile.TemporaryDirectory(dir=raw.parent) as tmp:
        backup = Path(tmp)
        try:
            for name in incomplete:
                (raw / name).rename(backup / name)
            subprocess.run(command + ["--resume"], check=True, timeout=150)
            changed = {p.name for p in raw.glob("*.json.gz") if times.get(p.name) != p.stat().st_mtime_ns}
            if changed != incomplete:
                raise ValueError("누락된 항목 이외의 리허설 결과가 달라졌습니다.")
            collect(package, raw, rehearsal=True, suite=suite)
        finally:
            for p in backup.iterdir():
                if not (raw / p.name).exists():
                    p.rename(raw / p.name)
    print(json.dumps(dict(resumed=sorted(incomplete))))
    subprocess.run(command + ["--resume"], check=True, timeout=150)
    after = collect(package, raw, rehearsal=True, suite=suite)
    if (before["state"] != after["state"] or before["checked"] != after["checked"]
            or after["summary"]["elapsed_s"] or bundle.verify(package) != manifest):
        raise ValueError("완료된 리허설을 재실행했거나 패키지가 변경됐습니다.")
    return after


def main(suite=focus, validator=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pack", "rehearse", "collect"))
    parser.add_argument("package", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    if args.mode == "pack":
        manifest = bundle.build(args.package, onnx=getattr(suite, "USE_ONNX", True), suite=suite.SUITE)
        result = dict(files=len(manifest["files"]), **suite.identity(manifest, True))
    elif args.mode == "rehearse":
        result = rehearse(args.package, suite)
    else:
        if not args.results:
            parser.error("회수한 원본이 있는 --results 경로가 필요합니다.")
        result = collect(args.package, args.results, partial=args.partial, suite=suite, validator=validator)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
