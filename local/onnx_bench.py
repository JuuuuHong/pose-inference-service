"""현재 장치만 사용하는 ONNX 측정기. 워밍업에서 검출기와 관절 모델의 실행 장치를 확인한다."""
import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import random
import tempfile
import time
from collections import Counter
from pathlib import Path

import onnx
import torch
import onnxruntime as ort

if __package__:
    from .onnx_cpu import OnnxModel
    from .onnx_export import MODELS, cast_first, digest
else:
    from onnx_cpu import OnnxModel
    from onnx_export import MODELS, cast_first, digest


CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"
TRT = "TensorrtExecutionProvider"
TRT_BUILDER_LEVEL = "trt_builder_optimization_level"
PRIMARY = {"cpu": CPU, "cuda": CUDA, "trt": TRT, "trt-fp16": TRT}
FIXED = ("cpu-fixed", "cuda-fixed", "trt-fp16-fixed")
RANKED = ("cpu-ranked", "cuda-ranked", "trt-fp16-ranked")
LEVELS = ("cpu-levels", "cuda-levels", "trt-fp16-levels")


def _validate_tf32(backend, use_tf32):
    if type(use_tf32) is not bool:
        raise ValueError("use_tf32는 참 또는 거짓이어야 합니다.")
    if use_tf32 and backend != "cuda":
        raise ValueError("--use-tf32는 CUDA 단독 실행에서만 허용합니다.")
    if use_tf32 and os.getenv("NVIDIA_TF32_OVERRIDE", "").strip() == "0":
        raise ValueError("NVIDIA_TF32_OVERRIDE=0이 TF32 허용 요청과 충돌합니다.")


def provider_plan(backend, shape, batches, *, trt_opt_batch=None, trt_builder_optimization_level=None,
                  use_tf32=False):
    if backend in ("cuda-fixed", "cuda-ranked", "cuda-levels"):
        backend = "cuda"
    _validate_tf32(backend, use_tf32)
    if trt_opt_batch is not None and (PRIMARY[backend] != TRT or not 1 <= trt_opt_batch <= max(batches)):
        raise ValueError("TensorRT 최적 배치는 1부터 최대 배치 사이여야 합니다.")
    if trt_builder_optimization_level is not None and (
            PRIMARY[backend] != TRT or type(trt_builder_optimization_level) is not int
            or not 0 <= trt_builder_optimization_level <= 5):
        raise ValueError("TensorRT 빌더 최적화 수준은 TensorRT 전용이며 0~5 사이의 정수여야 합니다.")
    if backend == "cpu":
        return [(CPU, {})]
    # TF32를 허용해도 각 커널이 어떤 정밀도로 계산했는지는 이 옵션만으로 확인할 수 없다.
    plan = [(CUDA, {"device_id": 0, "use_tf32": int(use_tf32)})]
    if PRIMARY[backend] == TRT:
        # 최대 배치만 측정해도 서버는 단일 요청과 부분 배치를 처리한다.
        sizes = sorted(batches)
        opt = trt_opt_batch if trt_opt_batch is not None else sizes[len(sizes) // 2]
        dims = "x".join(map(str, shape))
        trt = {"device_id": 0, "trt_fp16_enable": backend == "trt-fp16"}
        # 생략하면 기존 옵션과 캐시 키를 유지한다. 0도 명시적으로 지정할 수 있다.
        if trt_builder_optimization_level is not None:
            trt[TRT_BUILDER_LEVEL] = trt_builder_optimization_level
        for key, size in (("min", 1), ("opt", opt), ("max", sizes[-1])):
            trt[f"trt_profile_{key}_shapes"] = f"pixels:{size}x{dims}"
        plan.insert(0, (TRT, trt))
    return plan


def trt_environment():
    """캐시를 요청했을 때만 GPU와 TensorRT 버전을 확인한다."""
    try:
        import tensorrt
    except ImportError as exc:
        raise RuntimeError("엔진 캐시에는 TensorRT 버전을 확인할 tensorrt 모듈이 필요합니다.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("엔진 캐시에 사용할 CUDA 장치 정보를 확인할 수 없습니다.")
    gpu = torch.cuda.get_device_properties(0)
    return dict(onnxruntime=ort.__version__, tensorrt=tensorrt.__version__, cuda=torch.version.cuda,
                architecture=platform.machine(), gpu=gpu.name, capability=[gpu.major, gpu.minor],
                tf32_override=os.getenv("NVIDIA_TF32_OVERRIDE"))


def check_provider_options(session, requested):
    """예열이 끝난 세션의 정밀도, 배치 크기와 스트림을 읽는다. 주소는 결과에 저장하지 않는다."""
    if requested[0][0] == CPU:
        return {}
    active = session.get_provider_options()
    result = {}
    for provider, settings in requested:
        current = active.get(provider, {})
        if str(current.get("device_id")) != str(settings["device_id"]):
            raise RuntimeError(f"{provider}에서 지정한 GPU를 확인할 수 없습니다.")
        stream = settings.get("user_compute_stream")
        if stream is not None:
            if not int(stream) or str(current.get("user_compute_stream")) != str(stream):
                raise RuntimeError(f"{provider}의 전용 스트림 등록을 확인할 수 없습니다.")
            result["dedicated_stream"] = True
        flag = "trt_fp16_enable" if provider == TRT else "use_tf32"
        value = str(current.get(flag, "")).lower()
        if value not in ("0", "1", "false", "true") or (value in ("1", "true")) != bool(settings[flag]):
            raise RuntimeError(f"{provider}의 {flag} 설정이 다릅니다.")
        result[flag] = value in ("1", "true")
        if provider == TRT:
            if TRT_BUILDER_LEVEL in settings:
                # ORT 1.20.2는 세션에 등록된 정수를 문자열로 돌려준다.
                actual = current.get(TRT_BUILDER_LEVEL)
                if type(actual) not in (str, int) or str(actual) != str(settings[TRT_BUILDER_LEVEL]):
                    raise RuntimeError(f"TensorRT 세션의 {TRT_BUILDER_LEVEL}을 확인할 수 없습니다.")
                result[TRT_BUILDER_LEVEL] = int(actual)
            profile = {}
            for label in ("min", "opt", "max"):
                key = f"trt_profile_{label}_shapes"
                if current.get(key) != settings[key]:
                    raise RuntimeError(f"TensorRT 세션의 {label} 배치 크기가 다릅니다.")
                profile[label] = current[key]
            result["trt_profile"] = profile
    return result


def engine_cache_path(root, model_path, trt_options, environment):
    # 입력 사진과 추론 결과는 저장하지 않는다. 그래프나 빌드 조건이 다르면 엔진을 분리한다.
    identity = dict(graph=digest(Path(model_path)), environment=environment, options=trt_options)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return Path(root).expanduser().resolve() / key


def verify_execution(events, backend):
    """라이브러리 등록만 성공하고 실제 연산은 CPU에 남는 경우를 걸러낸다."""
    counts = Counter()
    convs = Counter()
    engines = 0
    for event in events:
        args = event.get("args", {})
        provider = args.get("provider")
        if event.get("cat") != "Node" or not provider:
            continue
        counts[provider] += 1
        op = args.get("op_name", "")
        if "Conv" in op:
            convs[provider] += 1
        # 메모리 복사나 보조 연산만 맡은 공급자를 엔진 실행으로 세지 않는다.
        if provider == TRT and ("TRTKernel" in op or "TRTEngineOp" in op):
            engines += 1
    primary = PRIMARY[backend]
    if not (engines if primary == TRT else convs[primary]):
        raise RuntimeError(f"{primary}의 모델 실행을 확인할 수 없습니다. {dict(counts)}")
    if set(convs) - {primary}:
        raise RuntimeError(f"{primary} 외의 공급자가 합성곱을 실행했습니다. {dict(convs)}")
    return dict(nodes=dict(counts), convolutions=dict(convs), trt_kernels=engines)


def trt_input_graph(source, destination, name):
    """UINT8 전치를 따로 분할해 동적 프로필의 입력 이름이 바뀌는 경우를 막는다."""
    graph = onnx.load(source)
    cast_first(graph.graph, name)
    onnx.save(graph, destination)
    del graph
    onnx.checker.check_model(str(destination))
    return digest(destination)


def prepare(backend, threads, batches, sample, *, compact=False, packaged=False, trt_opt_batch=None,
            trt_builder_optimization_level=None, trt_cache_dir=None, warmup_batches=(), io_binding=True,
            capture_levels=False, use_tf32=False):
    fixed = backend in FIXED
    ranked = backend in RANKED
    levels = backend in LEVELS
    if capture_levels and (not levels or backend == "cpu-levels"):
        raise ValueError("요약 그래프 캡처에는 CUDA 또는 TensorRT 레벨별 출력이 필요합니다.")
    if ranked or levels:
        backend = backend.rsplit("-", 1)[0]
        if not compact or not io_binding:
            raise ValueError("최고점 요약에는 축약 그래프와 입출력 바인딩이 필요합니다.")
    if fixed:
        backend = backend.removesuffix("-fixed")
        if not compact or not io_binding or max(batches) != 4:
            raise ValueError("고정 실행에는 축약 그래프, 입출력 바인딩과 최대 배치 4가 필요합니다.")
        if PRIMARY[backend] == TRT:
            if trt_opt_batch not in (None, 4):
                raise ValueError("고정 TensorRT는 모든 배치를 네 장으로 실행합니다.")
            trt_opt_batch = 4
    if trt_cache_dir is not None and PRIMARY[backend] != TRT:
        raise ValueError("엔진 캐시는 TensorRT 전용입니다.")
    plans = {name: provider_plan(backend, shape, batches, trt_opt_batch=trt_opt_batch, use_tf32=use_tf32,
                                 trt_builder_optimization_level=trt_builder_optimization_level)
             for name, (shape, _) in MODELS.items()}
    missing = {p for plan in plans.values() for p, _ in plan} - set(ort.get_available_providers())
    if missing:
        raise RuntimeError(f"이 환경에서 사용할 수 없는 실행 공급자 {sorted(missing)}")
    streams = {}
    if (fixed or ranked or levels) and backend != "cpu":
        for name, providers in plans.items():
            # 별도 스트림이 두 세션의 수명 전체에 걸쳐 유지돼야 한다.
            stream = torch.cuda.Stream(device=0)
            streams[name] = stream
            for provider, settings in providers:
                settings["user_compute_stream"] = str(stream.cuda_stream)
                if fixed and provider == TRT:
                    settings["trt_profile_min_shapes"] = settings["trt_profile_max_shapes"]
        if levels and streams["det"].cuda_stream == streams["pose"].cuda_stream:
            raise RuntimeError("검출과 관절 실행의 전용 스트림이 분리되지 않았습니다.")
    warmup = set(batches).union(warmup_batches)
    if PRIMARY[backend] == TRT:
        warmup.update((1, trt_opt_batch or 1))
    if min(warmup) < 1 or max(warmup) > max(batches) or len(sample) < max(warmup):
        raise ValueError("워밍업 배치 범위와 표본 수를 확인하세요.")
    environment = trt_environment() if trt_cache_dir is not None else None
    caches = {}
    rewritten = {}
    with tempfile.TemporaryDirectory() as temp:
        def factory(name, path, options):
            options.enable_profiling = True
            options.profile_file_prefix = str(Path(temp) / name)
            if compact and PRIMARY[backend] == TRT:
                target = Path(temp) / (name + "-input.onnx")
                rewritten[name] = trt_input_graph(path, target, name)
                path = str(target)
            if environment is not None:
                trt = plans[name][0][1]
                # 프로세스마다 달라지는 스트림 포인터는 엔진의 빌드 조건이 아니다.
                key_options = {k: v for k, v in trt.items() if k != "user_compute_stream"}
                folder = engine_cache_path(trt_cache_dir, path, key_options, environment)
                folder.mkdir(parents=True, exist_ok=True, mode=0o700)
                caches[name] = dict(key=folder.name, environment=environment,
                                    engines_before=len(list(folder.glob("*.engine"))))
                trt.update(trt_engine_cache_enable=True, trt_engine_cache_path=str(folder))
            session = ort.InferenceSession(path, options, providers=plans[name])
            session.disable_fallback()
            if session.get_providers()[:len(plans[name])] != [p for p, _ in plans[name]]:
                raise RuntimeError(f"{name}에서 요청한 실행 공급자가 비활성화됐습니다.")
            return session

        extra = dict(fixed_batch=4) if fixed else {}
        if ranked:
            extra["ranked_batch"] = max(batches)
        if levels:
            extra["levels_batch"] = max(batches)
        model = OnnxModel(threads, factory, compact=compact, packaged=packaged, **extra)
        if streams:
            model.compute_streams = streams
            if levels:
                model.fixed_detector.bind_compute_stream(streams["det"])
        bound = io_binding and compact and backend != "cpu"
        if bound:
            model.enable_cuda_io(max(batches))
        for size in sorted(warmup):
            model(sample[:size])
        placement = {}
        for name, session in model.sessions.items():
            events = json.loads(Path(session.end_profiling()).read_text())
            placement[name] = verify_execution(events, backend)
            placement[name].update(check_provider_options(session, plans[name]))
            placement[name]["warmup_batches"] = sorted(warmup)
            placement[name]["io_binding"] = bound
            if ranked and name == "det":
                placement[name].update(ranked_sha256=model.fixed_sha256, summary_bytes=36,
                                       per_image=model.fixed_detector.per_image)
            if fixed:
                placement[name]["fixed_batch"] = 4
                if name == "det":
                    placement[name]["fixed_sha256"] = model.fixed_sha256
                    placement[name]["slots"] = model.fixed_detector.slots
                    placement[name]["channels"] = model.fixed_detector.channels
            if PRIMARY[backend] == TRT:
                trt = plans[name][0][1]
                if name in rewritten:
                    placement[name]["cast_first_sha256"] = rewritten[name]
                if name in caches:
                    folder = Path(trt["trt_engine_cache_path"])
                    placement[name]["engine_cache"] = dict(**caches[name], engines_after=len(list(folder.glob("*.engine"))))
        if use_tf32 and (set(placement) != set(MODELS)
                         or any(stage.get("use_tf32") is not True for stage in placement.values())):
            raise RuntimeError("검출과 관절 세션의 TF32 허용 설정을 모두 확인해야 합니다.")
        if levels:
            detector = model.fixed_detector
            if (set(placement) != set(MODELS) or not model.levels
                    or detector.stream is not streams.get("det")
                    or model.output_bytes["pose"] != sum(warmup) * 133 * 3 * 4):
                raise RuntimeError("레벨별 검출과 133개 관절 출력의 연결을 확인할 수 없습니다.")
            # ORT 프로파일에는 PyTorch 요약이 포함되지 않으므로 실제 실행 횟수도 함께 검사한다.
            evidence = detector.execution(warmup)
            captured = list(detector.capture_warmed()) if capture_levels else []
            if capture_levels and captured != sorted(warmup):
                raise RuntimeError("예열한 배치 중 요약 그래프를 캡처하지 못한 크기가 있습니다.")
            placement["det"].update(levels_sha256=model.fixed_sha256, io_binding=True,
                                    raw_outputs=[o.name for o in detector.session.get_outputs()],
                                    raw_bytes_per_image=detector.raw_bytes, summary_bytes=detector.summary_bytes,
                                    summary_device=detector.device, summary_precision="fp32",
                                    per_image=detector.per_image, captured_batches=captured, warmup=evidence)
            placement["pose"]["warmup_indices_bytes"] = model.output_bytes["pose"]
            detector.reset_counters()
    return model, placement


def main():
    # 로컬 정답 파일과 HTTP 부하 도구는 원격 추론 패키지에 포함하지 않는다.
    from evaluate import evaluate
    from bench_model import benchmark
    from native_cpu import decode_jpeg
    from practice_loadtool_v1.loadtool import load_answers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=(*PRIMARY, *FIXED, *RANKED, *LEVELS), required=True)
    parser.add_argument("--compact", action="store_true", help="검출 후보와 관절 인덱스만 반환하는 그래프 사용")
    parser.add_argument("--capture-levels", action="store_true", help="GPU 레벨별 검출 요약을 CUDA 그래프로 캡처")
    parser.add_argument("--use-tf32", action="store_true", help="CUDA 단독 실행에서 TF32 계산 허용")
    parser.add_argument("--no-io-binding", action="store_true", help="축약 GPU 모델의 입출력 버퍼 재사용을 끄고 비교")
    parser.add_argument("--batch", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--trt-opt-batch", type=int, help="TensorRT 최적 배치 크기 (기본은 정렬한 배치의 가운데 값)")
    parser.add_argument("--trt-builder-optimization-level", type=int, choices=range(6),
                        help="TensorRT 빌더 최적화 수준 0~5 (생략 시 실행 공급자 기본값)")
    parser.add_argument("--trt-cache-dir", help="TensorRT 엔진을 재사용할 신뢰할 수 있는 로컬 디렉터리")
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--seed", type=int, default=233)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--http-rps", type=float, nargs="+", help="직접 추론 후 루프백에서 확인할 초당 요청 수")
    parser.add_argument("--http-seconds", type=int, default=5)
    args = parser.parse_args()
    backend = args.backend.removesuffix("-fixed").removesuffix("-ranked").removesuffix("-levels")
    try:
        _validate_tf32(backend, args.use_tf32)
    except ValueError as exc:
        parser.error(str(exc))
    if args.backend in LEVELS and (not args.compact or args.no_io_binding):
        parser.error("레벨별 출력에는 --compact와 입출력 바인딩이 필요합니다.")
    if args.capture_levels and (args.backend not in LEVELS or backend == "cpu"):
        parser.error("--capture-levels는 cuda-levels 또는 trt-fp16-levels에서만 지원합니다.")
    if PRIMARY[backend] != TRT and any(v is not None for v in (
            args.trt_opt_batch, args.trt_builder_optimization_level, args.trt_cache_dir)):
        parser.error("--trt-opt-batch, --trt-builder-optimization-level, --trt-cache-dir는 TensorRT 전용입니다.")
    if args.trt_opt_batch is not None and not 1 <= args.trt_opt_batch <= max(args.batch):
        parser.error("--trt-opt-batch는 1부터 최대 배치 사이여야 합니다.")
    if args.trt_cache_dir is not None and not args.trt_cache_dir.strip():
        parser.error("--trt-cache-dir에 디렉터리를 지정하세요.")
    data = Path(__file__).resolve().parent / "data"
    items, tol = load_answers(data / "practice_answers_v1.jsonl", data / "coco_practice_v1/images")
    if (not 1 <= args.limit <= len(items) or not 1 <= args.threads <= 64
            or len(set(args.batch)) != len(args.batch)
            or any(b < 1 or b > min(32, args.limit) for b in args.batch)):
        parser.error("표본 수는 자료 수 이하, 배치는 표본 수 이하의 서로 다른 1~32, 스레드는 1~64여야 합니다.")
    if args.http_rps and (args.http_seconds < 1 or any(
            not math.isfinite(r * args.http_seconds) or r * args.http_seconds < 1 for r in args.http_rps)):
        parser.error("HTTP 검사는 요청량마다 1건 이상 발송해야 합니다.")
    random.Random(args.seed).shuffle(items)
    torch.set_num_threads(args.threads)
    sample = [decode_jpeg(p.read_bytes()) for p, _ in items[:max(args.batch)]]
    start = time.perf_counter()
    # 직접 측정의 마지막 부분 배치와 서버의 모든 중간 배치를 측정 전에 실행한다.
    warmup = (range(1, max(args.batch) + 1) if args.http_rps else
              {args.limit % size for size in args.batch} - {0})
    model, placement = prepare(args.backend, args.threads, args.batch, sample, compact=args.compact,
                               trt_opt_batch=args.trt_opt_batch, trt_cache_dir=args.trt_cache_dir,
                               trt_builder_optimization_level=args.trt_builder_optimization_level,
                               warmup_batches=warmup, io_binding=not args.no_io_binding,
                               capture_levels=args.capture_levels, use_tf32=args.use_tf32)
    startup = round(time.perf_counter() - start, 3)
    runtime = dict(onnxruntime=ort.__version__, architecture=platform.machine(), placement=placement)
    passed = True
    for size in args.batch:
        # run()은 결과를 CPU 배열로 반환한다. PyTorch의 GPU 메모리 수치는 ORT 사용량을 나타내지 않는다.
        model.output_bytes = dict.fromkeys(MODELS, 0)
        if args.backend in FIXED + RANKED:
            model.fixed_detector.read_bytes = model.fixed_detector.dense_reads = 0
        if args.backend in LEVELS:
            model.fixed_detector.reset_counters()
        stats = evaluate(model, items[:args.limit], tol, size, decode_jpeg=decode_jpeg)
        if args.backend in FIXED + RANKED:
            stats["detector_bytes"] = model.fixed_detector.read_bytes
            stats["dense_images" if args.backend in RANKED else "dense_batches"] = model.fixed_detector.dense_reads
        if args.backend in LEVELS:
            measured = (min(size, args.limit - i) for i in range(0, args.limit, size))
            stats.update(model.fixed_detector.execution(measured))
            if model.output_bytes["pose"] != args.limit * 133 * 3 * 4:
                raise RuntimeError("실제 측정 표본 수와 관절 출력량이 다릅니다.")
        result = dict(**stats, device="cpu" if backend == "cpu" else "cuda:0",
                      seed=args.seed, threads=args.threads, folded=model.folded,
                      profile=("onnx-compact-" if args.compact else "onnx-") + args.backend,
                      runtime=runtime, startup_seconds=startup, output_bytes=model.output_bytes,
                      precision="fp16" if backend == "trt-fp16" else "fp32")
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
        passed &= stats["accuracy"] >= .95 and stats["images_over_model_deadline"] == 0
    if args.http_rps:
        # 동일 세션에 각 배치 상한을 적용해 실제 서버의 대기, 실패, 좌표 정확도를 확인한다.
        settings = vars(args).copy()
        if not args.use_tf32:
            settings.pop("use_tf32")
        if args.trt_builder_optimization_level is None:
            settings.pop(TRT_BUILDER_LEVEL)
        if args.backend not in LEVELS:
            settings.pop("capture_levels")
        for limit in args.batch:
            stages = asyncio.run(benchmark(model, decode_jpeg, items[:args.limit], tol,
                                           args.http_rps, args.http_seconds, batch_size=limit))
            print(json.dumps(dict(http_stages=stages, max_batch=limit, settings=settings, runtime=runtime),
                             ensure_ascii=False, allow_nan=False), flush=True)
            passed &= all(s["schedule_ok"] and (s["accuracy"] or 0) >= .95 for s in stages)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
