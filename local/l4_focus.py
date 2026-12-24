"""격리한 L4 한 대에서 FP32 재추론과 엔진 교체를 비교한다. 답안은 전송하지 않는다."""
import argparse
import asyncio
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import traceback

import l4_plan as plan
import l4_sweep as sweep


ROOT = Path(__file__).resolve().parent
SUITE = "focus"
PRIMARY = ("precision",)
# 설치·엔진 컴파일이 늦어져도 다른 실행 방식은 독립적으로 시도할 수 있게 상한을 둔다.
RECOVERED = "trt-fp16-ranked"
LIMITS = {"precision": 800, "trt": 350, "trt-graph": 170, RECOVERED: 395, "levels": 200, "levels-trt": 360}
ROUTES = {
    "precise": ("both_fp32", "off"),
    "cautious": ("both_fast", "cautious"),
    "pose32": ("det_fast_pose_fp32", "off"),
    "detect32": ("det_fp32_pose_fast", "off"),
    "weak": ("both_fast", "weak"),
    "strict": ("both_fast", "strict"),
    "half": ("both_fast", "off"),
}
BATCH = 4


def configurations():
    cases = {name: dict(group="precision", mode=mode, rule=rule, retry_batch=1)
             for name, (mode, rule) in ROUTES.items()}
    for group in ("trt", "trt-graph"):
        cases[group] = dict(group=group, precision="fp16", optimum=BATCH, capture=group == "trt-graph")
    for group, backend in (("levels", "cuda-levels"), ("levels-trt", "trt-fp16-levels")):
        cases[group] = dict(group=group, backend=backend, capture=True)
    cases[RECOVERED] = dict(group=RECOVERED, backend=RECOVERED, capture=False)
    return cases


def tests(name):
    """정답과 실행 시간에 무관하게 사전 지정한 동일한 표본으로 비교한다."""
    if name == RECOVERED:
        # 첫 비교에서 동적 입력 크기 오류로 빠진 조합이다. 다른 패키지의 결과와 합치지 않는다.
        yield from plan.isolated_tasks(name)
        return
    common = dict(name=name, batch=BATCH)
    yield f"final-{name}-b{BATCH}", dict(common, kind="validation", n=plan.COUNT)
    settings = dict(batch=BATCH, prefetch=name in ROUTES, queue=1, overload_wait_ms=0,
                    two_stage=False, admission_ms=0)
    policies = [("main", settings)]
    if name in ("trt-graph", "levels", "levels-trt"):
        policies.append(("split", dict(settings, two_stage=True)))
    if name in ("trt", "half", "cautious"):
        policies.append(("hold", dict(settings, admission_ms=150)))
    starts = plan.offsets()
    for suffix, policy in policies:
        for label, rps in plan.RATES:
            yield f"http-{name}-{suffix}-{label}", dict(
                common, kind="http", stage=label, policy=policy, offset=starts[label], rps=rps, seconds=plan.SECONDS)
        yield f"transition-{name}-{suffix}", dict(
            common, kind="transition", offset=starts["transition"], policy=policy)


def tasks():
    return {k: t for name in configurations() for k, t in tests(name)}


def identity(manifest, rehearsal):
    if manifest.get("suite") != "focus" or manifest["onnx"] is not True or manifest["count"] != plan.COUNT:
        raise ValueError("정밀도·엔진 비교용 패키지가 필요합니다.")
    return dict(mode="rehearsal" if rehearsal else "L4", bundle=sweep.fingerprint(manifest), suite="focus",
                plan=sweep.fingerprint(dict(cases=configurations(), tasks=tasks())))


def sizes_for(task, data):
    if task["kind"] in ("validation", "screen"):
        n, rest = divmod(task["n"], task["batch"])
        return [task["batch"]] * n + ([rest] if rest else [])
    counts = data["batches"]
    if (not counts or any(str(int(k)) != str(k) or not 1 <= int(k) <= task["batch"]
                          or type(v) is not int or v <= 0 for k, v in counts.items())):
        raise ValueError("배치 목록이 올바르지 않습니다.")
    sizes = [int(k) for k, v in counts.items() for _ in range(v)]
    if not sum(status == 200 for _, status, *_ in data["records"]) <= sum(sizes) <= data["sent"]:
        raise ValueError("실제 추론 수와 요청 수가 일치하지 않습니다.")
    return sizes


def model_setup(group, blobs, mock, runtime):
    """동일 엔진 안에서만 초기화·캡처를 공유한다. 실행 수는 매번 예열 후부터 집계한다."""
    if mock:
        return {n: (sweep.Rehearsal(), {}, {}) for n, c in configurations().items() if c["group"] == group}, len
    sizes = tuple(range(1, BATCH + 1))
    if group == "precision":
        from model import Model, decode_jpeg
        from precision_fallback import PrecisionFallback
        models, graphs, metadata = [], {}, {}
        for precision in ("fp16", "fp32"):
            model = Model("cuda:0", precision, "direct", batch_pixels=True,
                          preconvert_half=precision == "fp16", graph_batches=sizes, pose_graph_batches=sizes)
            model.warmup(sizes)
            for stage, graph in (("det", model.det_graph), ("pose", model.pose_graph)):
                if graph.captured_batches != sizes or graph.failed_batches:
                    raise RuntimeError(f"{precision} {stage} 캡처 누락")
                graphs[precision + "-" + stage] = graph
            models.append(model)
            metadata[precision] = dict(folded=model.folded, converted=model.half_stats)
        return {name: (PrecisionFallback(*models, mode=mode, rule=rule, retry_batch=1), graphs, metadata)
                for name, (mode, rule) in ROUTES.items()}, decode_jpeg
    from native_cpu import decode_jpeg
    import onnxruntime as ort
    runtime["onnxruntime"] = ort.__version__
    if "trt" in group:
        import tensorrt as trt
        runtime["tensorrt"] = trt.__version__
    config = configurations()[group]
    sample = [decode_jpeg(x) for x in blobs[:BATCH]]
    if "backend" in config:
        from onnx_bench import prepare
        optimum = 3 if group == RECOVERED else (BATCH if "trt" in group else None)
        model, placement = prepare(config["backend"], 2, sizes, sample, compact=True, packaged=True,
                                   trt_opt_batch=optimum,
                                   capture_levels=config["capture"])
    else:
        from direct_trt import prepare
        extras = dict(capture_batches=sizes) if config["capture"] else {}
        cache = ROOT / "out" / "engine-cache"
        cache.mkdir(exist_ok=True, mode=0o700)
        model, placement = prepare(sample, batches=sizes, precision=config["precision"], optimum=config["optimum"],
                                   cache_dir=cache, workspace_mib=1024, optimization_level=3, **extras)
    return {group: (model, {}, placement)}, decode_jpeg


def start_counts(model, config, graphs):
    if graphs:
        model.report(reset=True)
        return {key: dict(g.replays) for key, g in graphs.items()}
    if "backend" in config:
        model.output_bytes = {"det": 0, "pose": 0}
        if config["backend"].endswith("-ranked"):
            model.fixed_detector.read_bytes = model.fixed_detector.dense_reads = 0
        else:
            model.fixed_detector.reset_counters()
    else:
        model.reset_counters()
    return {}


def end_counts(model, config, graphs, initial, sizes):
    if graphs:
        replays = {}
        for key, graph in graphs.items():
            if graph.failed_batches:
                raise ValueError("그래프 실행 실패")
            replays[key] = {n: v - initial[key][n] for n, v in graph.replays.items()}
        return dict(replays=replays, fallback=model.report())
    if "backend" in config:
        if config["backend"].endswith("-ranked"):
            return dict(detector_bytes=model.fixed_detector.read_bytes, dense_images=model.fixed_detector.dense_reads,
                        output_bytes=model.output_bytes.copy())
        return dict(levels=model.fixed_detector.execution(sizes), output_bytes=model.output_bytes.copy())
    return dict(execution=model.execution(sizes))


def measure(model, config, graphs, decode, blobs, task, cuda, deadline, *, trace_batches=False, trace_steps=False):
    from l4_http import run_stage
    mock = cuda is None
    if not mock and "arrival_seed" in task:
        from l4_http import ARRIVAL_SEED
        if (task["kind"] != "transition" or type(task["arrival_seed"]) is not int
                or task["arrival_seed"] != ARRIVAL_SEED):
            raise ValueError("전환 발송 시드는 지정한 연속 전환 실험에서만 사용할 수 있습니다.")
    initial = {}

    def ready():
        if not mock:
            cuda.synchronize()
            cuda.reset_peak_memory_stats()
            initial.update(start_counts(model, config, graphs))

    if task["kind"] in ("validation", "screen"):
        ready()
        data = sweep.direct(model, decode, blobs, task, cuda.synchronize if cuda else lambda: None, deadline)
    else:
        # 실제 모델을 호출할 스레드에서 크기별 초기화 비용을 준비 시간으로 분리한다.
        maximum = task["batch"]
        images = [decode(x) for x in blobs[:maximum]]
        settings = {k: v for k, v in task["policy"].items() if k != "backend"}
        if "arrival_seed" in settings:
            raise ValueError("발송 시드는 서버 정책과 별도로 지정하세요.")
        split = settings.get("two_stage", False)
        examples = []

        def first():
            for n in range(1, maximum + 1):
                if split:
                    examples.append(model.detect_people(images[:n]))
                else:
                    model(images[:n])

        def second(_):
            for detection in examples:
                model.estimate_poses(detection)
            examples.clear()

        prepare = getattr(model, "measurement_warmup", None)
        if callable(prepare) and not mock:
            workers = prepare(images, split)
            first, second = workers["warmup"], workers.get("pose_warmup")
        schedule = None
        if task["kind"] == "transition":
            schedule = ((100, .01),) * 3 if mock else plan.TRANSITION
            if not mock and "arrival_seed" in task:
                settings["arrival_seed"] = task["arrival_seed"]
        data = asyncio.run(run_stage(
            model, decode, blobs, **settings, offset=task["offset"], deadline=deadline,
            warmup=first, pose_warmup=second if split else None, on_ready=ready, rate_schedule=schedule,
            trace_batches=trace_batches, trace_steps=trace_steps and not mock,
            rps=1 if mock else task.get("rps", 1), seconds=1 if mock else task.get("seconds", 1)))
        if data["expired"]:
            raise TimeoutError("발송 시간 초과")
    if mock:
        expected = task.get("n", 3 if task["kind"] == "transition" else 1)
        count = len(data.get("predictions", data.get("records", [])))
        if count != expected or any(row[1] != 200 for row in data.get("records", [])):
            raise ValueError("리허설의 요청 전부가 처리되지 않았습니다.")
        return dict(checked=count), {}
    sizes = sizes_for(task, data)
    totals = end_counts(model, config, graphs, initial, sizes)
    totals.update(peak_allocated_mib=round(cuda.max_memory_allocated() / 2**20, 1))
    return data, totals


def pending(folder, group, suite=None):
    suite = suite or sys.modules[__name__]
    cases = suite.configurations()
    return [(key, task) for key, task in suite.tasks().items() if cases[task["name"]]["group"] == group
            and not (folder / (key + ".json.gz")).is_file()]


def run_group(folder, state, group, deadline, suite=None):
    suite = suite or sys.modules[__name__]
    todo = pending(folder, group, suite)
    if not todo:
        return
    started = time.monotonic()
    rehearsal = state["mode"] == "rehearsal"
    runtime, cuda = sweep.device(rehearsal)
    blobs = [(ROOT / "sample" / f"{i:04d}.jpg").read_bytes() for i in range(plan.COUNT)]
    models, decode = suite.model_setup(group, blobs, rehearsal, runtime)
    startup_s = round(time.monotonic() - started, 3)
    failures = set()
    for key, task in todo:
        last = 0 if rehearsal else sweep.last_send(task)
        if not rehearsal and task["kind"] == "transition" and "arrival_seed" in task:
            from l4_http import transition_targets_us
            last = transition_targets_us(task["arrival_seed"])[-1] / 1_000_000
        if time.monotonic() + last >= deadline:
            raise TimeoutError("다음 측정 시한 초과")
        name = task["name"]
        if name in failures:
            continue
        config = suite.configurations()[name]
        # 이전 조합의 실행 문맥을 새 엔진을 만들기 전에 놓아 준다.
        model = None
        try:
            # 대용량 엔진은 현재 후보를 최초로 실행할 때만 준비할 수 있다.
            model, graphs, placement = models[name]
            data, observed = suite.measure(model, config, graphs, decode, blobs, task, cuda, deadline)
            if not rehearsal:
                observed.update(startup_s=startup_s + getattr(models, "build_time", 0.), placement=placement)
            record = dict(state=state, key=key, task=task, config=config, runtime=runtime,
                          observed=observed, data=data)
            if data.get("schedule_ok") is False:
                sweep.save(folder / (key + ".invalid.gz"), record)
                print("부하 발송 지연", key, flush=True)
                continue
            sweep.save(folder / (key + ".json.gz"), record)
            print("완료", key, flush=True)
        except (TimeoutError, MemoryError):
            raise
        except Exception:
            # 한 정밀도 경로에만 실패가 있으면 나머지도 독립적으로 확인한다.
            traceback.print_exc()
            print("후보 중단", name, key, flush=True)
            failures.add(name)
    if failures:
        raise RuntimeError(f"실패한 후보 {sorted(failures)}")


def validate_record(record, key, task, state, suite=None):
    suite = suite or sys.modules[__name__]
    if (record["state"] != state or record["task"] != task or record["key"] != key
            or record["config"] != suite.configurations()[task["name"]]):
        raise ValueError("설계와 기록이 다릅니다. " + key)
    if state["mode"] == "rehearsal":
        checked = task.get("n", 3 if task["kind"] == "transition" else 1)
        if (record["data"] != dict(checked=checked) or record["observed"]
                or record["runtime"] != dict(device="mock")):
            raise ValueError("리허설 기록에 좌표나 실행 측정값이 섞였습니다.")
    elif (record["runtime"]["device"].split()[-1] != "L4"
          or record["data"].get("schedule_ok", True) is not True):
        raise ValueError("L4 측정 장치 또는 발송 기록을 확인하세요.")
    elif "arrival_seed" in task or any(k in record["data"] for k in (
            "arrival_seed", "target_us", "sent_us", "finished_us")):
        from l4_http import check_arrivals
        check_arrivals(record["task"], record["data"])


def restart_incomplete(folder, state, suite):
    """같은 모델의 모든 측정을 한 프로세스에서 재현한다. 이전 실행은 별도 폴더에 남긴다."""
    meta = folder / "state.gz"
    if folder.is_symlink() or meta.is_symlink() or not meta.is_file() or sweep.read(meta) != state:
        raise ValueError("같은 패키지로 실행한 원본이 필요합니다.")
    planned = suite.tasks()
    files = {}
    for p in folder.glob("*.json.gz"):
        key = p.name.removesuffix(".json.gz")
        if key not in planned or not p.is_file() or p.is_symlink():
            raise ValueError("실험 계획 밖의 파일입니다. " + key)
        files[key] = p
    # 부분 기록을 진단용으로 보관하되 다른 실행의 정상 기록을 덮어쓰지 않는다.
    repeat = {task["name"] for key, task in planned.items() if key not in files}
    for key, p in files.items():
        task = planned[key]
        try:
            record = sweep.read(p)
        except sweep.BROKEN_RECORD:
            repeat.add(task["name"])
            continue
        validate_record(record, key, task, state, suite)
    retired = [p for key, p in files.items() if planned[key]["name"] in repeat]
    if retired:
        archive = Path(tempfile.mkdtemp(prefix=folder.name + "-previous-", dir=folder.parent))
        sweep.save(archive / "state.gz", state)
        for p in retired:
            p.rename(archive / p.name)
        print("이전 부분 기록 분리", len(retired), sorted(repeat), flush=True)
    return repeat


def supervise(folder, state, lock, cap, suite=None):
    suite = suite or sys.modules[__name__]
    start = time.monotonic()
    end = start + cap
    if (folder / "state.gz").is_file():
        if sweep.read(folder / "state.gz") != state:
            raise ValueError("다른 실행 환경의 결과입니다.")
    else:
        sweep.save(folder / "state.gz", state)
    planned = suite.tasks()
    for p in folder.glob("*.json.gz"):
        key = p.name.removesuffix(".json.gz")
        validate_record(sweep.read(p), key, planned[key], state, suite)
    mock = state["mode"] == "rehearsal"
    events, elapsed = [], {}
    for group, limit in suite.LIMITS.items():
        if not pending(folder, group, suite):
            continue
        now = time.monotonic()
        until = min(end, now + (45 if mock else limit))
        if until - now < 3:
            break
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                   OPENBLAS_NUM_THREADS="1", NVIDIA_TF32_OVERRIDE="0")
        # TF32 허용 비교는 별도 프로세스에서만 실행하고 그 외의 강제 비활성화를 유지한다.
        if group in getattr(suite, "TF32_GROUPS", ()):
            env.pop("NVIDIA_TF32_OVERRIDE", None)
        python = sys.executable
        if not mock:
            if group in suite.PRIMARY:
                env["PYTHONPATH"] = "/opt/mmpose/projects/rtmpose3d"
            else:
                python = str(Path.home() / "ort-env/bin/ort-python")
                ready = "trt-ready" if "trt" in group else "ort-ready"
                if not (Path.home() / "ort-env" / ready).is_file():
                    events.append(dict(name=group, error="라이브러리 준비 실패"))
                    continue
        args = [python, "-B", str(Path(suite.__file__).resolve()), "--rehearse" if mock else "--run",
                "--child", group, "--deadline", str(until - 1)]
        print("시작", group, round(until - now), flush=True)
        try:
            child = subprocess.Popen(args, env=env, start_new_session=True, pass_fds=(lock.fileno(),))
        except OSError as exc:
            events.append(dict(name=group, error=type(exc).__name__))
            continue
        try:
            code = child.wait(timeout=max(.1, until - time.monotonic()))
            if code:
                events.append(dict(name=group, exit_code=code))
        except subprocess.TimeoutExpired:
            events.append(dict(name=group, stopped="time"))
        finally:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
        elapsed[group] = round(time.monotonic() - now, 3)
    remaining = [g for g in suite.LIMITS if pending(folder, g, suite)]
    summary = dict(state=state, elapsed_s=elapsed, retry_order=remaining, events=events,
                   missing=[k for g in remaining for k, _ in pending(folder, g, suite)])
    sweep.save(folder / "summary.gz", summary)
    return summary


def main(suite=None):
    suite = suite or sys.modules[__name__]
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rehearse", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--repeat-incomplete", action="store_true",
                        help="재개할 때 미완료 모델의 전수 검사와 모든 부하를 다시 측정")
    parser.add_argument("--child", choices=tuple(suite.LIMITS), help=argparse.SUPPRESS)
    parser.add_argument("--deadline", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeat_incomplete and (not args.resume or args.child or not (args.run or args.rehearse)):
        parser.error("--repeat-incomplete는 상위 실행기의 --resume과 함께 사용하세요.")
    if not (args.rehearse or args.run):
        print(json.dumps(dict(cases=suite.configurations(), count=len(suite.tasks()), limits=suite.LIMITS)))
        return 0
    # 프로세스별 엔진 준비 시간까지 포함한다. 외부 실행기의 실제 남은 시간은 별도로 적용된다.
    limit = getattr(suite, "MAX_SECONDS", sweep.MAX_SECONDS)
    if args.child:
        if not args.deadline or not 0 < args.deadline - time.monotonic() <= limit:
            parser.error("자식 실행의 시한이 올바르지 않습니다.")
    elif args.run and not 1 <= (args.seconds or 0) <= limit:
        parser.error(f"실측에는 --seconds 1~{limit}을 명시하세요.")
    from verify_bundle import verify
    os.umask(0o077)
    manifest = verify(ROOT)
    state = suite.identity(manifest, args.rehearse)
    folder = ROOT / "out" / state["mode"]
    if args.child:
        if sweep.read(folder / "state.gz") != state:
            raise ValueError("원래 작업의 파일 해시를 확인하세요.")
        run_group(folder, state, args.child, args.deadline, suite)
        return 0
    folder.parent.mkdir(exist_ok=True)
    with (folder.parent / (state["mode"] + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.repeat_incomplete:
            restart_incomplete(folder, state, suite)
        else:
            folder.mkdir(exist_ok=args.resume)
        summary = supervise(folder, state, lock, 120 if args.rehearse else args.seconds, suite)
        print(json.dumps(summary, ensure_ascii=False))
        return 2 if summary["events"] or summary["missing"] else 0


if __name__ == "__main__":
    sys.exit(main())
