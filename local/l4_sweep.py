"""이미 준비된 단일 L4에서만 실행하는 측정기. 기본 실행은 계획 출력으로 끝난다."""
import argparse
import asyncio
import fcntl
import gc
import gzip
import hashlib
import json
import os
import platform
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zlib

sys.dont_write_bytecode = True
import l4_plan as plan


ROOT = Path(__file__).resolve().parent
MAX_SECONDS = 1800
BROKEN_RECORD = (EOFError, gzip.BadGzipFile, zlib.error, UnicodeDecodeError, json.JSONDecodeError)


def fingerprint(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def state_for(manifest, rehearsal):
    """패키지를 만들 때 고른 비교 범위를 복구·재개·집계 과정에서도 유지한다."""
    state = dict(mode="rehearsal" if rehearsal else "L4", bundle=fingerprint(manifest), onnx=manifest["onnx"])
    if "suite" in manifest:
        if not state["onnx"] or manifest["suite"] not in ("dynamic", "fixed", "ranked"):
            raise ValueError("선택 측정용 패키지 설정이 다릅니다.")
        state["suite"] = manifest["suite"]
    return state


def diagnostics(state):
    return plan.experiments(state["onnx"], state.get("suite", "full"))


def _archive(path, reason):
    # 같은 파일이 여러 번 잘려도 이전 원본을 덮어쓰지 않는다. 집계 대상 확장자도 피한다.
    index = 1
    while (target := path.with_name(f"{path.name}.{reason}.{index}")).exists():
        index += 1
    return target


def save(path, obj):
    # 중단된 임시 파일을 보존한다. 완료된 측정값만 원자적으로 공개한다.
    raw = json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        stream.write(gzip.compress(raw, compresslevel=1))
        stream.flush()
        os.fsync(stream.fileno())
    if path.exists():
        shutil.copy2(path, _archive(path, "previous"))
    Path(stream.name).replace(path)


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        return json.load(source)


def direct(model, decode, blobs, task, sync, deadline):
    size, n = task["batch"], task["n"]
    times, decodes, predictions = [], [], []
    if len(blobs) < n:
        raise ValueError("측정용 사진 수가 부족합니다.")
    sync()
    for offset in range(0, n, size):
        if time.monotonic() >= deadline:
            raise TimeoutError("배치 실행 시한 초과")
        start = time.perf_counter()
        images = [decode(blob) for blob in blobs[offset:min(n, offset + size)]]
        if any(image is None for image in images):
            raise ValueError("JPEG 디코딩 실패")
        middle = time.perf_counter()
        result = model(images)
        sync()
        end = time.perf_counter()
        if len(result) != len(images):
            raise ValueError("출력 개수 확인 실패")
        predictions.extend(result)
        times.append((end - middle) * 1000)
        decodes.append((middle - start) * 1000)
    return dict(predictions=predictions, model_ms=times, decode_ms=decodes)


class Rehearsal:
    """경로와 저장·복구만 검사한다. 이 출력은 채점기에 전달하지 않는다."""
    batch_pixels = False

    @staticmethod
    def det_input(data):
        from types import SimpleNamespace
        return dict(inputs=data["img"], data_samples=SimpleNamespace(set_metainfo=lambda meta: None))

    def __call__(self, images, **kwargs):
        return [([[0, 0]] * 133, [[0, 0, 0]] * 133)] * len(images)

    def detect_people(self, images):
        return images

    estimate_poses = __call__


def build(name, config, sizes, blobs, rehearsal):
    if rehearsal:
        model = Rehearsal()
        if name == plan.ADAPTIVE:
            model.low_model = Rehearsal()
        return model, len, {}, {}
    if "backend" in config:
        from l4_ort import load
        model, decode, placement = load(config["backend"], blobs, sizes)
        return model, decode, {}, dict(placement=placement)
    from model import Model, decode_jpeg
    if name == plan.ADAPTIVE:
        model = Model("cuda:0", "fp16", "direct")
        model.warmup()
        model.low_model = Model("cuda:0", "fp32", "direct")
        model.low_model.warmup()
        model.low_model([decode_jpeg(blob) for blob in blobs[:2]])
        return model, decode_jpeg, {}, dict(rate_switch=True, folded=model.folded)
    options = dict(config)
    det, pose = options.pop("detector_graph"), options.pop("pose_graph")
    model = Model("cuda:0", graph_batches=sizes if det else (), pose_graph_batches=sizes if pose else (),
                  **options)
    model.warmup()
    graphs = {k: v for k, v in (("detector", model.det_graph), ("pose", model.pose_graph)) if v is not None}
    for graph in graphs.values():
        if graph.captured_batches != sizes:
            raise RuntimeError(f"{name} 그래프 캡처 누락")
    info = dict(half_weights=model.half_stats, folded=model.folded)
    return model, decode_jpeg, graphs, info


def evidence(graphs, initial, task, data):
    if task["kind"] in ("http", "transition"):
        expected = data["batches"]
    else:
        full, rest = divmod(task["n"], task["batch"])
        expected = {task["batch"]: full}
        if rest:
            expected[rest] = 1
    counts = {}
    for key, graph in graphs.items():
        delta = {n: value - initial[key][n] for n, value in graph.replays.items()}
        if graph.failed_batches or any(delta[n] != expected.get(n, 0) for n in delta):
            raise RuntimeError(f"{key} 캡처와 실제 실행 횟수가 다릅니다.")
        counts[key] = delta
    return counts


def last_send(task):
    """추론과 응답을 기다리지 않아도 마지막 요청 발송까지 필요한 시간."""
    if task["kind"] == "transition":
        return sum(seconds for _, seconds in plan.TRANSITION) - 1 / plan.TRANSITION[-1][0]
    if task["kind"] == "http":
        return task["seconds"] - 1 / task["rps"]
    return 0


def measure_group(folder, state, name, maximum, blobs, deadline, runtime, cuda):
    from l4_http import run_stage

    rehearsal = state["mode"] == "rehearsal"
    config = {**plan.variants(), **diagnostics(state)}[name]
    tasks = list(plan.tasks(name, maximum) if maximum else plan.isolated_tasks(name))
    sizes = plan.graph_sizes(maximum) if maximum else tuple(t["batch"] for _, t in plan.screening(name))
    todo = []
    for key, task in tasks:
        path = folder / (key + ".json.gz")
        if path.exists():
            old = read(path)
            if (old["task"] != task or old["config"] != config or old["runtime"] != runtime
                    or old["key"] != key or old["state"] != state):
                raise ValueError(f"이전 측정의 조건이 다릅니다. {key}")
            if old["data"].get("schedule_ok", True):
                continue
        todo.append((key, task))
    if not todo:
        return
    sync = cuda.synchronize if cuda else lambda: None
    started = time.monotonic()
    if started + (0 if rehearsal else last_send(todo[0][1])) >= deadline:
        raise TimeoutError("모델 예열 전에 이미 측정 시간이 부족합니다.")
    model, decode, graphs, info = build(name, config, sizes, blobs, rehearsal)
    if not rehearsal and "backend" not in config:
        for size in sizes:
            if time.monotonic() >= deadline:
                raise TimeoutError("예열 시간 초과")
            model([decode(b) for b in blobs[:size]])
    sync()
    info["startup_s"] = round(time.monotonic() - started, 3)
    for key, task in todo:
        if time.monotonic() + (0 if rehearsal else last_send(task)) >= deadline:
            raise TimeoutError("다음 측정에 필요한 시간이 부족합니다.")
        if cuda:
            cuda.reset_peak_memory_stats()
        initial = {k: dict(g.replays) for k, g in graphs.items()}
        if not rehearsal and name in plan.RANKED:
            model.fixed_detector.read_bytes = model.fixed_detector.dense_reads = 0
        if task["kind"] in ("http", "transition"):
            policy = task["policy"]
            settings = {k: policy[k] for k in ("batch", "queue", "prefetch", "overload_wait_ms")}
            if policy.get("two_stage"):
                settings["two_stage"] = True
            if policy.get("rate_switch"):
                settings["low_model"] = model.low_model
            if task["kind"] == "transition":
                settings["rate_schedule"] = ((100, .01),) * 3 if rehearsal else plan.TRANSITION
            data = asyncio.run(run_stage(model, decode, blobs, **settings,
                                         rps=1 if rehearsal else task.get("rps", 1),
                                         seconds=1 if rehearsal else task.get("seconds", 1),
                                         deadline=deadline, offset=task["offset"]))
            if data["expired"]:
                raise TimeoutError("부하 측정 시한 초과")
        else:
            runner = model.low_model if task.get("low_load") else model
            data = direct(runner, decode, blobs, task, sync, deadline)
        observed = dict(info, replays=evidence(graphs, initial, task, data))
        if not rehearsal and name in plan.RANKED:
            observed.update(detector_bytes=model.fixed_detector.read_bytes,
                            dense_images=model.fixed_detector.dense_reads)
        if name == plan.ADAPTIVE and "predictions" in data:
            observed["precision"] = "fp32" if task.get("low_load") else "fp16"
        if graphs and "batches" in data:
            counts = data["batches"]
            observed["eager_batches"] = {n: cnt for n, cnt in counts.items() if n not in sizes}
            total = sum(n * count for n, count in counts.items())
            covered = sum(n * count for n, count in counts.items() if n in sizes)
            observed["graph_images"] = covered
            observed["graph_coverage"] = covered / total if total else None
        if getattr(model, "compiled", None) is not None:
            observed["compiled"] = model.compiled.stats()
        if cuda and "backend" not in config:
            observed["peak_allocated_mib"] = round(cuda.max_memory_allocated() / 2**20, 1)
        if rehearsal:
            # 모의 좌표나 속도는 실측 파일과 같은 형식으로 내보내지 않는다.
            data = dict(checked=len(data.get("predictions", data.get("records", []))))
        record = dict(state=state, key=key, task=task, config=config, runtime=runtime,
                      observed=observed, data=data)
        if data.get("schedule_ok") is False:
            save(folder / (key + ".invalid.gz"), record)
            print("발송 시각이 밀려 재측정 필요", key, flush=True)
            continue
        save(folder / (key + ".json.gz"), record)
        print("완료", key, flush=True)


def device(rehearsal):
    if rehearsal:
        return dict(device="mock"), None
    import cv2
    import torch
    cuda = torch.cuda
    if cuda.device_count() != 1 or cuda.get_device_name(0).split()[-1] != "L4":
        raise RuntimeError("단일 NVIDIA L4가 필요합니다.")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    return dict(device=cuda.get_device_name(0), torch=str(torch.__version__), cuda=torch.version.cuda,
                architecture=platform.machine(), opencv=cv2.__version__, cudnn=torch.backends.cudnn.version()), cuda


def existing(folder, state, damaged=None):
    times = {}
    for path in folder.glob("*.json.gz"):
        try:
            item = read(path)
        except BROKEN_RECORD:
            if damaged is None:
                raise
            damaged[path] = "broken"
            continue
        key = item["key"]
        if item["state"] != state or path.name != key + ".json.gz":
            raise ValueError("실행 정보가 다른 체크포인트입니다.")
        if damaged is not None and item["data"].get("schedule_ok") is False:
            damaged[path] = "invalid"
            continue
        if item["task"]["kind"] == "screen":
            data = item["data"]
            times[key] = 1 if state["mode"] == "rehearsal" else sum(data["decode_ms"]) + sum(data["model_ms"])
    return times


def recover_selection(folder, state, times, damaged):
    # 결선 파일의 키가 가리키는 후보 조합이 유일한 경우에는 예비 측정 일부가 잘려도 복원한다.
    variants = plan.variants()
    known = {k for n in (*variants, *diagnostics(state)) for k, _ in plan.isolated_tasks(n)}
    known.update(k for k, _ in plan.tasks(plan.CONTROL, 4))
    extra = {p.name.removesuffix(".json.gz") for p in folder.glob("*.json.gz") if p not in damaged} - known
    if not extra:
        return []
    matches = []
    for name in variants:
        if name in (plan.CONTROL, "fp32"):
            continue
        for fastest in (plan.CONTROL, name):
            finalists = [(name, 4), (fastest, 3), (fastest, 8)]
            if extra <= {k for n, size in finalists for k, _ in plan.tasks(n, size)}:
                matches.append(finalists)
    if len(matches) == 1:
        return matches[0]
    if all(k in times for n in variants if n != "fp32" for k, _ in plan.screening(n)):
        finalists = plan.shortlist(times)
        if finalists in matches:
            return finalists
    raise ValueError("기존 결선 후보를 확인할 수 없습니다. 원래 selection.gz를 복원하세요.")


def recover(folder, state):
    """잠금을 획득한 부모만 실행한다. 다른 패키지나 읽기 권한 오류는 복구로 숨기지 않는다."""
    damaged, metadata = {}, {}
    for name in ("state", "selection", "core", "summary"):
        path = folder / (name + ".gz")
        if not path.exists():
            continue
        try:
            data = read(path)
        except BROKEN_RECORD:
            damaged[path] = "broken"
            continue
        if (data if name == "state" else data["state"]) != state:
            raise ValueError("같은 측정 패키지만 이어서 실행할 수 있습니다.")
        metadata[name] = data
    times = existing(folder, state, damaged)
    finalists = metadata.get("core", {}).get("finalists")
    if "selection" not in metadata and not finalists:
        finalists = recover_selection(folder, state, times, damaged)
    backups = []
    for path, reason in damaged.items():
        backups.append(path.rename(_archive(path, reason)).name)
    if "state" not in metadata:
        save(folder / "state.gz", state)
    if "selection" not in metadata and finalists:
        save(folder / "selection.gz", dict(state=state, finalists=finalists))
    return backups


def execute(folder, state, deadline, diagnostic=None):
    rehearsal = state["mode"] == "rehearsal"
    runtime, cuda = device(rehearsal)
    blobs = [(ROOT / "sample" / f"{i:04d}.jpg").read_bytes() for i in range(plan.COUNT)]
    if diagnostic:
        if not rehearsal and diagnostic in plan.ALL_ORT:
            import onnxruntime
            runtime["onnxruntime"] = onnxruntime.__version__
            if diagnostic.startswith("trt-"):
                import tensorrt
                runtime["tensorrt"] = tensorrt.__version__
        measure_group(folder, state, diagnostic, None, blobs, deadline, runtime, cuda)
        return
    events = []

    def group(name, maximum=None):
        try:
            measure_group(folder, state, name, maximum, blobs, deadline, runtime, cuda)
        except TimeoutError:
            raise
        except Exception as error:
            events.append(dict(name=name, batch=maximum, error=type(error).__name__, reason=str(error)[:240]))
            print("후보 중단", events[-1], flush=True)
        finally:
            gc.collect()
            if cuda:
                cuda.empty_cache()

    finalists = []
    try:
        # 대조군과 1,000장 검사를 먼저 남긴다. 그래프 실패가 다른 후보를 막지 않는다.
        group(plan.CONTROL)
        group(plan.CONTROL, 4)
        for name in plan.variants():
            if name != plan.CONTROL:
                group(name)
        selection = folder / "selection.gz"
        if selection.exists():
            fixed = read(selection)
            if fixed["state"] != state:
                raise ValueError("결선 후보의 측정 환경이 다릅니다.")
            finalists = fixed["finalists"]
        else:
            finalists = plan.shortlist(existing(folder, state))
            if finalists:
                save(selection, dict(state=state, finalists=finalists))
        for name, maximum in finalists:
            group(name, maximum)
    except TimeoutError:
        events.append(dict(stopped="time"))
    finally:
        save(folder / "core.gz", dict(state=state, events=events, finalists=finalists))


def pending_groups(folder, state):
    """실제 남은 작업만 센다. 결선 선발 전에는 같은 수의 임시 후보로 소요량만 계산한다."""
    done = {p.name.removesuffix(".json.gz") for p in folder.glob("*.json.gz")}
    selection = folder / "selection.gz"
    core = folder / "core.gz"
    screens = {k: task for n in plan.variants() for k, task in plan.screening(n)}
    finalists = (read(selection)["finalists"] if selection.exists()
                 else plan.shortlist(dict.fromkeys(screens, 1)))
    # execute와 같은 순서로 첫 미완료 구간을 찾는다.
    planned = dict(plan.screening(plan.CONTROL))
    planned.update(plan.tasks(plan.CONTROL, 4))
    planned.update(screens)
    for name, size in finalists:
        planned.update(plan.tasks(name, size))
    groups = {}
    todo = [task for k, task in planned.items() if k not in done]
    if todo or not selection.exists() or not core.exists() or read(core)["events"]:
        groups["core"] = todo
    for name in diagnostics(state):
        todo = [task for k, task in plan.isolated_tasks(name) if k not in done]
        if todo:
            groups[name] = todo
    if "suite" in state and plan.ADAPTIVE in groups:
        # 두 모델을 불러와 검증하는 적응형을 먼저 실행하고 남은 시간을 다시 배분한다.
        groups = {plan.ADAPTIVE: groups.pop(plan.ADAPTIVE), **groups}
    return groups


def workload(name, tasks, rehearsal):
    # HTTP 발송 시각은 줄일 수 없다. 이미지 수와 모델 준비 비용은 분배용 상대 가중치다.
    if rehearsal:
        return 3, max(1, len(tasks))
    fixed = 3
    for task in tasks:
        if task["kind"] == "transition":
            fixed += sum(seconds for _, seconds in plan.TRANSITION)
        elif task["kind"] == "http":
            fixed += task["seconds"]
    if name == "core":
        builds = {(t["name"], None if t["kind"] == "screen" else t["batch"]) for t in tasks}
        setup = 5 * max(1, len(builds))
    elif name == plan.ADAPTIVE:
        # FP16과 FP32 두 모델을 모두 예열한다. 이전 L4의 direct FP32 배치 1·2 처리량
        # 9.315·12.043장/초를 내림해 저부하 검증만 별도로 배분한다. 새 측정값은 아니다.
        setup = 20
    else:
        setup = 80 if name.startswith("trt-") else 30 if name.startswith("compile-") else 10
    work = 0
    for task in tasks:
        rate = {1: 9, 2: 12}[task["batch"]] if task.get("low_load") else 25
        if name == plan.ADAPTIVE and task["kind"] == "validation" and task["batch"] == 3:
            # 3장 배치의 L4 실측이 없어 인접한 2장 배치의 FP16 19.41장/초를 내림해 쓴다.
            rate = 19
        work += task.get("n", 0) / rate
    return fixed, setup + work


def time_share(name, loads, left, minimum=3):
    # 전부 들어가지 않는 경우에도 예열과 좌표 검사에 최소 1/4의 몫을 남긴다.
    duration = sum(d for d, _ in loads.values())
    weight = sum(w for _, w in loads.values())
    factor = min(1, left * .75 / duration)
    fixed, work = loads[name]
    share = fixed * factor + (left - duration * factor) * work / weight
    limit = left if name == "core" else 600 if name in plan.ALL_ORT or name == plan.ADAPTIVE else 240
    return min(left, limit, max(minimum, 3, share))


def supervise(folder, state, seconds, lock):
    # 컴파일러나 외부 엔진이 멈춰도 앞선 측정 파일은 보존한다.
    start = time.monotonic()
    end = start + seconds
    events = []
    mode = "--rehearse" if state["mode"] == "rehearsal" else "--run"
    groups = pending_groups(folder, state)
    summary_path = folder / "summary.gz"
    history = read(summary_path) if summary_path.exists() else {}
    previous = history.get("retry_order", [])
    priority = list(dict.fromkeys([n for n in previous if n in groups] + list(groups)))
    loads = {n: workload(n, groups[n], mode == "--rehearse") for n in priority}
    if mode == "--run" and state["onnx"]:
        for backend in plan.ALL_ORT:
            flag = "trt-ready" if backend.startswith("trt-") else "ort-ready"
            if backend in loads and not (Path.home() / "ort-env" / flag).is_file():
                del loads[backend]
                events.append(dict(name=backend, error="설치 확인 실패"))
    budgets = {}
    for name in list(loads):
        left = end - time.monotonic()
        if left < 3:
            events.append(dict(stopped="time", next=name))
            break
        python = sys.executable
        if name in plan.ALL_ORT and mode == "--run":
            python = str(Path.home() / "ort-env/bin/ort-python")
            if not Path(python).is_file():
                del loads[name]
                events.append(dict(name=name, error="ORT 환경 없음"))
                continue
        minimum = 3
        if mode == "--run" and groups[name]:
            # 남은 전환 검사를 한 구간도 발송하지 못할 만큼 짧게 나누지 않는다.
            first = last_send(groups[name][0])
            if first + 1 >= left:
                del loads[name]
                events.append(dict(name=name, stopped="time"))
                continue
            minimum += first
            # 직전 시도에서 한 건도 못 남긴 첫 후보는 예열 중 반복 중단되지 않게 한다.
            if not budgets and name in history.get("stalled", []):
                minimum = max(minimum, 2 * history["budgets_s"][name])
        cap = time_share(name, loads, left, minimum)
        del loads[name]
        budgets[name] = round(cap, 3)
        until = min(end, time.monotonic() + cap)
        args = [python, "-B", str(Path(__file__).resolve()), mode, "--child", name,
                "--deadline", str(until - 1)]
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                   OPENBLAS_NUM_THREADS="1", NVIDIA_TF32_OVERRIDE="0")
        if mode == "--run" and name not in plan.ALL_ORT:
            env["PYTHONPATH"] = "/opt/mmpose/projects/rtmpose3d"
        # 상위 프로세스가 끊겨도 작업 중에는 두 번째 실행이 같은 결과에 쓰지 못하게 한다.
        try:
            child = subprocess.Popen(args, start_new_session=True, env=env, pass_fds=(lock.fileno(),))
        except OSError as exc:
            events.append(dict(name=name, error=type(exc).__name__, reason=str(exc)[:240]))
            continue
        try:
            code = child.wait(timeout=max(.1, until - time.monotonic()))
            if code:
                events.append(dict(name=name, exit_code=code))
        except subprocess.TimeoutExpired:
            events.append(dict(name=name, stopped="time"))
        finally:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
    remaining = pending_groups(folder, state)
    # 이번에 실행하지 못한 진단부터 재개한다. 전부 시도해도 일부가 남으면 첫 순서를 순환한다.
    deferred = [n for n in priority if n in remaining and n not in budgets]
    partial = [n for n in budgets if n in remaining]
    stalled = [n for n in partial if len(remaining[n]) == len(groups[n])]
    if not deferred and len(partial) > 1:
        partial = partial[1:] + partial[:1]
    invalid = sorted(p.name for p in folder.glob("*.invalid.gz")
                     if not (folder / p.name.replace(".invalid.gz", ".json.gz")).exists())
    summary = dict(state=state, events=events, elapsed_s=round(time.monotonic() - start, 3),
                   invalid=invalid, budgets_s=budgets, retry_order=deferred + partial, stalled=stalled)
    save(summary_path, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rehearse", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--deadline", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not (args.run or args.rehearse):
        if (ROOT / "manifest.json").is_file() and (ROOT / "verify_bundle.py").is_file():
            from verify_bundle import verify
            index = verify(ROOT)
            description = plan.describe(index["onnx"], index.get("suite", "full"))
        else:
            description = plan.describe((ROOT / "l4_ort.py").is_file())
        print(json.dumps(description))
        return 0
    if args.child:
        if not args.deadline or not 0 < args.deadline - time.monotonic() <= MAX_SECONDS:
            parser.error("작업 시한을 확인하세요.")
    elif args.run and (not args.seconds or not 1 <= args.seconds <= MAX_SECONDS):
        parser.error(f"실측에는 --seconds 1~{MAX_SECONDS}을 명시하세요.")
    os.umask(0o077)
    from verify_bundle import verify
    manifest = verify(ROOT)
    state = state_for(manifest, args.rehearse)
    folder = ROOT / "out" / state["mode"]
    if args.child:
        if read(folder / "state.gz") != state:
            raise ValueError("부모 실행과 패키지 확인값이 다릅니다.")
        execute(folder, state, args.deadline, None if args.child == "core" else args.child)
        return 0
    folder.parent.mkdir(exist_ok=True)
    with (folder.parent / (state["mode"] + ".lock")).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("같은 패키지의 측정이 이미 실행 중입니다.")
        return launch(folder, state, args, lock)


def launch(folder, state, args, lock):
    start = time.monotonic()
    folder.mkdir(exist_ok=args.resume)
    for name in recover(folder, state):
        print("원본 보존 후 재측정 대상 등록", name, flush=True)
    # 대용량 결과의 무결성을 검사하는 시간도 실측 상한 안에 포함한다.
    seconds = max(0, args.seconds - (time.monotonic() - start)) if args.run else 120
    summary = supervise(folder, state, seconds, lock)
    print(json.dumps(summary, ensure_ascii=False))
    return 2 if (summary["events"] or summary["invalid"] or summary["retry_order"] or not (folder / "core.gz").is_file()
                 or read(folder / "core.gz")["events"]) else 0


if __name__ == "__main__":
    sys.exit(main())
