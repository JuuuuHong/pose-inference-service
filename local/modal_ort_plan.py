"""단일 L4에서 ORT만 진단할 오프라인 계획. 원격 실행·배포 명령은 제공하지 않는다."""
import argparse
import gzip
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zlib

import l4_plan as plan
import l4_sweep as sweep


HERE = Path(__file__).resolve().parent
MOUNT = "/checkpoints"
SOFT_LIMIT = 1680
# Modal의 cpu 단위는 물리 코어다. 2코어를 4vCPU에 가까운 비교 조건으로 둔다.
RESOURCES = dict(gpu="L4", cpu=(2.0, 2.0), memory=(12288, 12288), max_containers=1,
                 timeout=1800, startup_timeout=180, retries=0, scaledown_window=2,
                 single_use_containers=True, block_network=True)


def tasks():
    return {key: task for name in plan.ORT for key, task in plan.isolated_tasks(name)}


def state_for(build_id, photos):
    if len(photos) != plan.COUNT or any(type(b) is not bytes or not b.startswith(b"\xff\xd8") for b in photos):
        raise ValueError("순서가 고정된 연습 JPEG 1,000장이 필요합니다.")
    photo_id = hashlib.sha256(b"".join(hashlib.sha256(b).digest() for b in photos)).hexdigest()
    return dict(mode="modal-ort", onnx=True, bundle=sweep.fingerprint([build_id, photo_id]))


def pending(completed, seconds):
    if type(seconds) is not int or not 1 <= seconds <= SOFT_LIMIT:
        raise ValueError(f"계산 시간은 1~{SOFT_LIMIT}초로 지정하세요.")
    if (not isinstance(completed, (list, tuple)) or any(type(k) is not str for k in completed)
            or len(set(completed)) != len(completed) or set(completed) - tasks().keys()):
        raise ValueError("이미 검증한 작업 이름을 중복 없이 지정하세요.")
    todo = {}
    for k, task in tasks().items():
        if k not in completed:
            todo.setdefault(task["name"], []).append(k)
    return todo


def _child():
    # 이 프로세스에만 실행 목록을 제한한다. 예열은 이전 작업과 관계없이 배치 1~4를 전부 수행한다.
    args = json.load(sys.stdin)
    name = args["name"]
    selected = set(args["keys"])
    if name not in plan.ORT or not selected or not selected <= dict(plan.isolated_tasks(name)).keys():
        raise ValueError("예정한 ORT 작업이 아닙니다.")

    class Remaining:
        def __getattr__(self, key):
            return getattr(plan, key)

        def isolated_tasks(self, backend):
            return ((k, t) for k, t in plan.isolated_tasks(backend) if k in selected)

    old_root, old_plan = sweep.ROOT, sweep.plan
    try:
        sweep.ROOT = Path(args["inputs"])
        sweep.plan = Remaining()
        sweep.execute(Path(args["folder"]), args["state"], args["until"], diagnostic=name)
    finally:
        sweep.ROOT, sweep.plan = old_root, old_plan


def supervise(inputs, folder, state, groups, deadline, checkpoint):
    # 한 후보가 고장 나도 다른 후보에는 새 프로세스와 남은 시간을 배분한다.
    events = []
    planned = tasks()
    loads = {name: sweep.workload(name, [planned[key] for key in keys], False) for name, keys in groups.items()}
    for name, keys in groups.items():
        start = time.monotonic()
        minimum = 3 + sweep.last_send(planned[keys[0]])
        budget = sweep.time_share(name, loads, deadline - start, minimum)
        del loads[name]
        if budget < 3:
            events.append(dict(name=name, stopped="time"))
            break
        args = dict(name=name, keys=keys, inputs=str(inputs), folder=str(folder),
                    state=state, until=start + budget - 1)
        try:
            child = subprocess.run([sys.executable, "-B", "-c", "from modal_ort_plan import _child; _child()"],
                                   cwd=HERE, input=json.dumps(args).encode(), timeout=budget, check=False)
            if child.returncode:
                events.append(dict(name=name, exit_code=child.returncode))
        except subprocess.TimeoutExpired:
            events.append(dict(name=name, stopped="time"))
        # 추론 자식이 종료된 뒤에만 플랫폼에 체크포인트 반영을 요청한다.
        checkpoint.commit()
    return events


def worker(photos, state, completed, seconds, checkpoint):
    """함수 입력은 사진과 실행 식별자, 이미 확인한 작업명 및 임시 볼륨 핸들뿐이다."""
    groups = pending(completed, seconds)
    deadline = time.monotonic() + seconds
    build_id = (HERE / "build-id").read_text()
    if not groups or state != state_for(build_id, photos):
        raise ValueError("측정 이미지 또는 사진 순서가 바뀌었거나 새로 실행할 작업이 없습니다.")
    folder = Path(MOUNT) / "results"
    # 한 시도에는 하나의 빈 임시 볼륨을 사용한다. 이미 기록된 시도의 재시작을 거부한다.
    folder.mkdir(mode=0o700, exist_ok=False)
    sweep.save(folder / "state.gz", state)
    checkpoint.commit()
    with tempfile.TemporaryDirectory() as work:
        inputs = Path(work) / "sample"
        inputs.mkdir()
        import os
        for i, raw in enumerate(photos):
            payload = raw[:2] + b"\xff\xfe\x00\x12" + os.urandom(16) + raw[2:]
            (inputs / f"{i:04d}.jpg").write_bytes(payload)
        events = supervise(inputs.parent, folder, state, groups, deadline, checkpoint)
    # 빈 볼륨에서 시작하므로 written은 이 시도에서 쓴 파일 수다. 이전 결과는 따로 검증한다.
    summary = dict(events=events, written=sum(1 for _ in folder.glob("*.json.gz")), completed_before=sorted(completed))
    sweep.save(folder / "summary.gz", dict(state=state, **summary))
    checkpoint.commit()
    return summary


def _worker_source():
    # 정답 로더와 로컬 경로, 클라이언트 코드를 빌드 컨텍스트에 포함하지 않는다.
    return ("import hashlib, json, subprocess, sys, tempfile, time\nfrom pathlib import Path\n"
            "import l4_plan as plan\nimport l4_sweep as sweep\n"
            "HERE = Path(__file__).resolve().parent\n"
            f"MOUNT = {MOUNT!r}\nSOFT_LIMIT = {SOFT_LIMIT}\n"
            + "\n".join(inspect.getsource(f) for f in (tasks, state_for, pending, _child, supervise, worker)))


def _runtime(source):
    # 진단 함수 한 개에서 CUDA와 TensorRT를 함께 쓰므로 공통 기반과 TRT 설치 단계만 합친다.
    base, cuda, rest = source.partition("FROM ort-base AS ort-cuda\n")
    _, trt, rest = rest.partition("FROM ort-base AS ort-runtime\n")
    runtime, service, _ = rest.partition("FROM ${ORT_RUNTIME} AS ort-service\n")
    base = base.replace("ARG ORT_RUNTIME=ort-runtime\n", "").replace(" AS ort-base\n", "\n")
    if (not all((cuda, trt, service)) or source.count("FROM ") != 4 or "FROM python:3.10-" not in base
            or "onnxruntime-gpu==" not in base or "tensorrt-cu12==" not in runtime):
        raise ValueError("Python 3.10 ORT 런타임 빌드 단계를 확인하세요.")
    return base + runtime


def prepare(directory=None, *, verify=False):
    """기본은 허용된 파일들의 해시만 읽는다. 인자로 빈 경로가 주어지면 빌드 자료도 만든다."""
    import l4_bundle as bundle
    import ort_context

    inference = HERE.parent / "inference"
    names = tuple(n for n in ort_context.FILES if n != "ort_service.py")
    files = {n: HERE / n for n in names + ("l4_ort.py", "l4_plan.py", "l4_http.py", "l4_sweep.py")}
    files.update({n: inference / n for n in ("server.py", "pipeline.py", "batch_pixels.py")})
    runtime = _runtime((inference / "Dockerfile.ort").read_text())
    if any(path.resolve() != path or not path.is_file() for path in files.values()):
        raise ValueError("측정 파일 누락 또는 연결 경로입니다.")
    # 원격 Python 모듈은 패키지 파일로 명시하고 로컬 저장소 자동 수집을 비활성화한다.
    copies = "".join(f"COPY {n} /root/{n}\n" for n in (*files, "modal_ort_plan.py", "build-id"))
    docker = (runtime + "WORKDIR /root\n" + copies
              + "RUN python -B -c 'import l4_http, l4_ort, modal_ort_plan, onnx_cpu; "
                "onnx_cpu.verify_manifest(compact=True, packaged=True)'\n")
    generated = {"Dockerfile": docker, "modal_ort_plan.py": _worker_source()}
    digests = {name: bundle._digest(src) for name, src in files.items()}
    source = json.loads(files["results/onnx-graphs/manifest.json"].read_text())
    packed = json.loads(files["results/onnx-compact/manifest.json"].read_text())
    if source["config_sha256"] != digests["results/native-graphs/config.json"]:
        raise ValueError("그래프 변환 설정이 달라졌습니다.")
    for model in ("det", "pose"):
        if (source[model]["sha256"] != packed[model]["source_sha256"]
                or packed[model]["sha256"] != digests[f"results/onnx-compact/{model}.onnx"]):
            raise ValueError(f"축약 그래프 연결 또는 해시 오류 {model}")
    digests.update({name: hashlib.sha256(s.encode()).hexdigest() for name, s in generated.items()})
    build_id = sweep.fingerprint([digests, RESOURCES])
    generated["build-id"] = build_id
    if verify:
        if (directory is None or directory.is_symlink() or not directory.is_dir()
                or any(p.is_symlink() for p in directory.rglob("*"))
                or {p.relative_to(directory).as_posix() for p in directory.rglob("*") if not p.is_dir()}
                != set(files) | set(generated)
                or any(bundle._digest(directory / n) != digests[n] for n in files)
                or any((directory / n).read_bytes() != value.encode() for n, value in generated.items())):
            raise ValueError("빌드 컨텍스트에 미허용 파일이나 변경 사항이 있습니다.")
    elif directory is not None:
        if directory.is_symlink() or not directory.is_dir() or any(directory.iterdir()):
            raise ValueError("비어 있는 빌드 디렉터리가 필요합니다.")
        for name, src in files.items():
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, path)
            if bundle._digest(path) != digests[name]:
                raise ValueError(f"복사 중 파일 변경 {name}")
        for name, value in generated.items():
            (directory / name).write_text(value)
    return build_id, sorted([*files, *generated])


def declare(sdk, directory, checkpoint):
    """단일 함수를 선언한다. 클라이언트·볼륨 생성, 실행과 배포는 수행하지 않는다."""
    prepare(directory, verify=True)
    image = sdk.Image.from_dockerfile(directory / "Dockerfile", context_dir=directory, ignore=[])
    app = sdk.App("pose-ort-diagnostics", include_source=False)
    fn = app.function(image=image, volumes={MOUNT: checkpoint}, **RESOURCES)(worker)
    return app, fn


def _collect_attempt(folder, state, answers, tolerance, expected, rows, runtimes):
    """이번에 회수한 폴더만 검사한다. 앞선 시도의 정상 기록을 갱신할 수 없다."""
    import l4_score
    import l4_session as session

    if (state.get("mode") != "modal-ort" or len(answers) != plan.COUNT or folder.is_symlink()
            or sweep.read(folder / "state.gz") != state):
        raise ValueError("패키지, 연습 자료 또는 결과 경로가 다릅니다.")
    before = sorted(rows)
    events, invalid = [], set()
    summary = None
    received = 0
    for path in sorted(folder.iterdir()):
        if path.is_symlink() or not path.is_file():
            raise ValueError("결과는 일반 파일만 허용합니다.")
        if path.name.endswith(".invalid.gz"):
            invalid.add(path.name.removesuffix(".invalid.gz"))
            continue
        if not (path.name == "summary.gz" or path.name.endswith(".json.gz")):
            continue
        key = path.name.removesuffix(".json.gz")
        if path.name != "summary.gz" and key not in expected:
            raise ValueError(f"계획에 없는 작업 {key}")
        if key in rows:
            raise ValueError(f"이미 검증한 작업이 반복됐습니다. {key}")
        if path.name != "summary.gz":
            received += 1
        try:
            item = sweep.read(path)
        except (EOFError, gzip.BadGzipFile, zlib.error, UnicodeDecodeError, json.JSONDecodeError):
            # 회수 도중 끊긴 파일 하나가 다른 정상 기록의 채점을 막지 않게 한다.
            events.append(dict(incomplete_file=path.name))
            if key in expected:
                invalid.add(key)
            continue
        if path.name == "summary.gz":
            summary = item
            if summary["state"] != state:
                raise ValueError("다른 시도의 요약 기록입니다.")
            events.extend(summary["events"])
            continue
        task = expected[key]
        if (item["state"] != state or item["key"] != key or item["task"] != task
                or item["config"] != {"backend": task["name"]}):
            raise ValueError(f"다른 설정의 측정 기록 {key}")
        name, runtime = task["name"], item["runtime"]
        if (runtime.get("device", "").split()[-1:] != ["L4"] or not runtime.get("onnxruntime")
                or (name.startswith("trt-") and not runtime.get("tensorrt"))
                or runtimes.setdefault(name, runtime) != runtime):
            raise ValueError("L4 장치나 실행 환경이 다릅니다.")
        session.check_evidence(task, item["config"], item)
        score = session.transition if task["kind"] == "transition" else l4_score.score
        row = score(task, item["data"], answers, tolerance)
        if not row.get("schedule_ok", True):
            invalid.add(key)
            continue
        rows[key] = dict(row, observed=item["observed"])
    written = None if summary is None else summary.get("written")
    if summary is not None:
        if type(written) is not int or written != received:
            events.append(dict(written_mismatch=True, written=written, received=received))
        if summary.get("completed_before", []) != before:
            events.append(dict(previous_mismatch=True))
    elif len(rows) == len(expected) and not events:
        events.append(dict(missing="summary.gz"))
    return dict(previous=len(before), written=written, received=received, checked=len(rows) - len(before),
                summary_present=summary is not None, events=events), invalid


def collect(folder, state, answers, tolerance, *, previous=()):
    """이전 회수 폴더를 시간순으로 재검증한다. 완료에는 마지막 시도의 정상 종료 요약이 필요하다."""
    import l4_score

    expected = tasks()
    rows, runtimes, attempts = {}, {}, []
    invalid = set()
    for current in (*previous, folder):
        attempt, errors = _collect_attempt(current, state, answers, tolerance, expected, rows, runtimes)
        attempts.append(attempt)
        invalid.update(errors)
    # 앞선 시도의 중단 기록은 남기되, 이후 실제로 복구된 작업을 다시 누락으로 보지 않는다.
    events = attempts[-1]["events"]
    ranking = l4_score.rank(rows)
    for row in rows.values():
        row.pop("ok_ms", None)
    missing = sorted(expected.keys() - rows.keys())
    return dict(state=state, complete=attempts[-1]["summary_present"] and not (missing or events),
                checked=len(rows), completed=sorted(rows), events=events, attempts=attempts,
                missing=missing, invalid=sorted(invalid & set(missing)), scores=rows,
                runtimes=runtimes, ranking=ranking, winner=None)


def main(argv=None):
    import l4_bundle as bundle
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, help="이미 로컬로 회수된 결과만 판정")
    parser.add_argument("--previous-results", type=Path, action="append", default=[],
                        help="재개 전 회수한 폴더를 오래된 순서대로 한 번씩 지정")
    args = parser.parse_args(argv)
    if args.previous_results and not args.results:
        parser.error("마지막 회수 폴더를 --results에 지정하세요.")
    build_id, files = prepare()
    items, tolerance = bundle._items()
    photos = [path.read_bytes() for path, _ in items]
    state = state_for(build_id, photos)
    if args.results:
        result = collect(args.results, state, [answer for _, answer in items], tolerance, previous=args.previous_results)
    else:
        length = sum(t.get("seconds", 0) if t["kind"] != "transition" else sum(s for _, s in plan.TRANSITION)
                     for t in tasks().values())
        result = dict(state=state, files=files, images=len(photos), jpeg_bytes=sum(map(len, photos)),
                      resources=RESOURCES, soft_limit_s=SOFT_LIMIT, http_s=length,
                      planned={name: len(keys) for name, keys in pending([], SOFT_LIMIT).items()},
                      policies={name: len(list(plan.policies(name, plan.ORT_BATCH))) for name in plan.ORT},
                      network_call=False, winner=None)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
