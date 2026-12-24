"""검출과 관절 추정에 축약 ONNX를 사용하고 기존 HTTP 배처로 요청을 받는다."""
import logging
import os
from pathlib import Path
import sys

from aiohttp import web

if __package__:
    from inference.server import create_app
    from . import finish_runtime, flow_runtime, kernel_runtime, mixed_runtime, trt_pipeline
else:
    # 이미지에서는 실행 모듈과 서버가 같은 디렉터리에 있다.
    here = Path(__file__).resolve().parent
    if not (here / "server.py").is_file():
        sys.path.insert(0, str(here.parent / "inference"))
    from server import create_app
    import finish_runtime
    import flow_runtime
    import kernel_runtime
    import mixed_runtime
    import trt_pipeline


DIRECT = ("direct-trt-fp16", "direct-trt-fp16-graph")
TUNED = {"direct-trt-" + name: name for name in trt_pipeline.profiles()}
BUILDERS = (kernel_runtime, flow_runtime)
COMPARISONS = {service: module for module in (finish_runtime, mixed_runtime, *BUILDERS)
               for service in module.SERVICES}
SUPPORTED = {p + suffix for p in ("cpu", "cuda", "trt-fp16")
             for suffix in ("", "-fixed", "-ranked", "-levels")} | set(DIRECT) | set(TUNED) | set(COMPARISONS)


def _load_kernel(name, sample, threads, *, runtime=kernel_runtime):
    """실제 생성된 두 엔진의 설정을 확인한 뒤에만 HTTP 워커를 준비한다."""
    if __package__:
        from .direct_trt import EnginePool
        from . import trt_accuracy
    else:
        from direct_trt import EnginePool
        import trt_accuracy

    config = runtime.profiles()[name]
    maximum, optimum, level = (config[k] for k in ("maximum", "optimum", "optimization_level"))
    if len(sample) != maximum:
        raise ValueError("엔진의 최대 배치와 예열 사진 수가 다릅니다.")
    # 실험과 같은 빈 프로세스 전용 풀에서 시작하고 디스크 캐시는 지정하지 않는다.
    model, placement = runtime.Factory(sample, pool=EnginePool(max_engines=2), threads=threads).prepare(name)
    if set(placement.get("fast", {})) != {"det", "pose"}:
        raise RuntimeError("검출·관절 엔진 두 개의 빌드 기록이 필요합니다.")
    override = None if any(config.get(s + "_precision") == "tf32" for s in ("det", "pose")) else "0"
    for stage in ("det", "pose"):
        info = placement["fast"][stage]
        expected = dict(maximum=maximum, optimum=optimum, optimization_level=level, workspace_mib=1024,
                        precision=config.get(stage + "_precision", "fp16"))
        profile = tuple((n, *trt_accuracy.base.INPUT[stage]) for n in (1, optimum, maximum))
        if config.get("group", "").startswith(("trt-tensor-", "trt-branch-")):
            math = info.get("formats", {})
            environment = info.get("runtime", {})
            mode = expected["precision"]
            io = "fp32" if mode == "tf32" else mode
            if (info.get("tf32") is not (mode == "tf32") or info.get("int8") is not False
                    or "tf32_override" not in environment or environment["tf32_override"] != override
                    or os.environ.get("NVIDIA_TF32_OVERRIDE") != override
                    or type(math.get(io + "_conv_io")) is not int or math[io + "_conv_io"] <= 0
                    or io == "fp32" and math.get("fp16_conv_io") != 0):
                raise RuntimeError(f"{stage} 엔진의 TF32와 실제 입출력 형식을 확인할 수 없습니다.")
        if (info.get("options") != expected or any(type(info["options"][k]) is not type(v) for k, v in expected.items())
                or info.get("profile") != profile or any(type(x) is not int for row in info["profile"] for x in row)
                or type(info.get("inspected_batch")) is not int or info["inspected_batch"] != optimum
                or info.get("cache_hit") is not False or info.get("engine_reused") is not False
                or info.get("captured_batches") != list(trt_pipeline.captures(config))
                or any(type(n) is not int for n in info["captured_batches"])):
            raise RuntimeError(f"{stage} 엔진의 빌더·배치 또는 초기화 기록이 다릅니다.")
        scope = config[stage + "_scope"]
        if scope is None:
            if "selective" in info:
                raise RuntimeError(f"{stage} 단일 정밀도 엔진에 선택 제약이 적용됐습니다.")
            continue
        selection = info.get("selective", {})
        receipt = selection.get("receipt", {})
        policy = trt_accuracy
        if scope in ("reghead", "clshead"):
            if __package__:
                from . import trt_branches as policy
            else:
                import trt_branches as policy
        if (receipt.get("scope") != scope or type(receipt.get("optimization_level")) is not int
                or receipt["optimization_level"] != level
                or selection.get("policy_sha256") != policy.policy_sha256(scope)):
            raise RuntimeError(f"{stage} 엔진의 선택 정밀도 제약 또는 빌더 수준이 다릅니다.")
    return model


def load_model(backend, size, threads):
    import numpy as np
    import torch

    if __package__:
        from .native_cpu import decode_jpeg
        from .onnx_bench import prepare
    else:
        from native_cpu import decode_jpeg
        from onnx_bench import prepare

    # prepare가 가중치 해시와 두 실행 공급자의 실제 연산을 검증한 뒤에만 기동한다.
    torch.set_num_threads(threads)
    sizes = tuple(range(1, size + 1))
    sample = [np.full((480, 640, 3), 114, dtype=np.uint8)] * size
    if backend in COMPARISONS:
        if __package__:
            from .fast_jpeg import decode_jpeg
        else:
            from fast_jpeg import decode_jpeg
        runtime = COMPARISONS[backend]
        name = runtime.SERVICES[backend]
        if runtime in BUILDERS:
            model = _load_kernel(name, sample, threads, runtime=runtime)
        else:
            model, _ = runtime.Factory(sample, threads=threads).prepare(name)
        logging.info("실행 구성 %s 검증 및 배치 1~%d 준비 완료", name, size)
        return model, decode_jpeg
    if backend in TUNED:
        profile = TUNED[backend]
        model, placement = trt_pipeline.Engines(sample, threads=threads).prepare(profile)
        hashes = {stage: v["engine_sha256"] for stage, v in placement["fast"].items()}
        logging.info("TensorRT 준비 완료, 구성 %s, 배치 1~%d, 엔진 %s", profile, size, hashes)
        return model, decode_jpeg
    if backend in DIRECT:
        if __package__:
            from .direct_trt import prepare as direct
        else:
            from direct_trt import prepare as direct
        captures = sizes if backend.endswith("-graph") else ()
        model, placement = direct(sample, batches=sizes, precision="fp16", optimum=size,
                                  workspace_mib=1024, optimization_level=3, capture_batches=captures)
    else:
        opt = (min(3, size) if backend in ("trt-fp16", "trt-fp16-ranked")
               else size if backend in ("trt-fp16-fixed", "trt-fp16-levels") else None)
        extra = dict(capture_levels=True) if backend in ("cuda-levels", "trt-fp16-levels") else {}
        model, placement = prepare(backend, threads, sizes, sample, compact=True, packaged=True,
                                   trt_opt_batch=opt, **extra)
    model.output_bytes = dict.fromkeys(placement, 0)
    logging.info("ONNX 준비 완료, 공급자 %s, 배치 1~%d, 실행 내역 %s", backend, size, placement)
    return model, decode_jpeg


def worker_warmup(model, size, separate):
    """실제 요청을 담당하는 두 스레드 각각에서 부분 배치를 확인한다."""
    def first():
        import numpy as np
        sample = [np.full((480, 640, 3), 114, dtype=np.uint8)] * size
        if separate:
            return [model.detect_people(sample[:n]) for n in range(1, size + 1)]
        for n in range(1, size + 1):
            if len(model(sample[:n])) != n:
                raise RuntimeError("서비스 예열 결과 수가 다릅니다.")

    def second(detections):
        for n, batch in enumerate(detections, 1):
            if len(model.estimate_poses(batch)) != n:
                raise RuntimeError("관절 단계 예열 결과 수가 다릅니다.")
    return dict(warmup=first, pose_warmup=second if separate else None)


def build_app(env=None):
    env = os.environ if env is None else env
    backend = env.get("ORT_BACKEND", "cuda")
    threads = int(env.get("ORT_THREADS", "2"))
    size = int(env.get("BATCH_SIZE", "4"))
    adaptive = env.get("ADAPTIVE_WAIT", "1")
    separate = env.get("ORT_PIPELINE", "0")
    if backend not in SUPPORTED:
        raise ValueError("지원되지 않는 ORT_BACKEND 설정입니다.")
    if backend in COMPARISONS:
        runtime = COMPARISONS[backend]
        config = runtime.profiles()[runtime.SERVICES[backend]]
        if size != config["maximum"]:
            raise ValueError("대조 실험에 사용한 최대 배치 크기가 필요합니다.")
    if backend in TUNED and size != trt_pipeline.profiles()[TUNED[backend]]["maximum"]:
        raise ValueError("TensorRT 실행 구성에 맞는 최대 배치 크기가 필요합니다.")
    if (backend.endswith(("-fixed", "-levels")) or backend in DIRECT) and size != 4:
        raise ValueError("고정 출력·레벨별 요약·직접 엔진 실행에는 배치 크기 4가 필요합니다.")
    if not 1 <= size <= 32 or not 1 <= threads <= 64:
        raise ValueError("배치는 1~32, CPU 스레드는 1~64 범위여야 합니다.")
    if adaptive not in ("0", "1") or env.get("DETECTION_PREFETCH", "0") != "0":
        raise ValueError("ADAPTIVE_WAIT는 0 또는 1이며 검출 선행 처리는 지원하지 않습니다.")
    options = dict(batch_size=size, pending_batches=int(env.get("MAX_PENDING_BATCHES", "1")),
                   wait_ms=float(env.get("WAIT_MS", "2")), adaptive_wait=adaptive == "1",
                   overload_wait_ms=float(env.get("OVERLOAD_WAIT_MS", "0")),
                   overload_window_ms=float(env.get("OVERLOAD_WINDOW_MS", "100")))
    if separate not in ("0", "1") or (separate == "1" and options["pending_batches"] not in (1, 2)):
        raise ValueError("ORT_PIPELINE은 0 또는 1이며 활성화 시 추가 대기 한두 배치가 필요합니다.")
    if not 0 <= options["pending_batches"] <= 3 or (options["overload_wait_ms"] and
            (options["pending_batches"] != int(separate) or not options["adaptive_wait"])):
        raise ValueError("대기 배치 개수와 과부하 대기 조건이 맞지 않습니다.")
    admission = int(env.get("ADMISSION_MS", "0"))
    if not 0 <= admission <= 2000:
        raise ValueError("접수 보류 시간은 0~2,000ms입니다.")
    if backend in flow_runtime.SERVICES:
        # 같은 배치라도 단계 분리, 대기 공간과 과부하 대기를 조합한 정책 단위로 확인한다.
        name = flow_runtime.SERVICES[backend]
        policy = dict(batch=size, prefetch=False, queue=options["pending_batches"],
                      overload_wait_ms=options["overload_wait_ms"], two_stage=separate == "1", admission_ms=admission)
        if (threads != 2 or not options["adaptive_wait"] or options["wait_ms"] != 2
                or options["overload_window_ms"] != 100
                or not any(policy == planned for _, planned in flow_runtime.policies(name))):
            raise ValueError("단계별 지연 실험의 서비스 설정과 대기 정책이 다릅니다.")
    if admission:
        options["admission_ms"] = admission
    model, decode = load_model(backend, size, threads)
    if not backend.startswith("cpu"):
        options.update(worker_warmup(model, size, separate == "1"))
    if separate == "1":
        app = create_app(model.estimate_poses, decode, detect=model.detect_people, **options)
    else:
        app = create_app(model, decode, **options)
    if backend in finish_runtime.SERVICES and config.get("workers", 1) > 1:
        async def release_workers(_):
            model.close()
        app.on_cleanup.append(release_workers)
    return app


def configure_math(env):
    """라이브러리 로드 전에 TF32 허용 비교와 엄격한 나머지 프로필을 구분한다."""
    profile = finish_runtime.SERVICES.get(env.get("ORT_BACKEND", "cuda"))
    allow = finish_runtime.profiles().get(profile, {}).get("tf32", False)
    value = env.get("NVIDIA_TF32_OVERRIDE", "")
    if value and (allow or value != "0"):
        raise ValueError("지정한 TF32 설정이 프로필과 충돌합니다.")
    if allow:
        env.pop("NVIDIA_TF32_OVERRIDE", None)
    else:
        env["NVIDIA_TF32_OVERRIDE"] = "0"


def main():
    configure_math(os.environ)
    logging.basicConfig(level=logging.INFO)
    port = int(os.getenv("PORT", "8080"))
    if not 1 <= port <= 65535:
        raise ValueError("포트는 1~65535 범위여야 합니다.")
    web.run_app(build_app(), host=os.getenv("HOST", "127.0.0.1"), port=port, access_log=None)


if __name__ == "__main__":
    main()
