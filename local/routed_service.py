"""실측한 도착량 전환 조합으로만 단일 GPU 서비스를 구성한다."""
import logging
import os
from pathlib import Path
import sys

from aiohttp import web

if __package__:
    from . import routed_runtime as runtime
    from inference.server import create_app
else:
    here = Path(__file__).resolve().parent
    if not (here / "server.py").is_file():
        sys.path.insert(0, str(here.parent / "inference"))
    from server import create_app
    import routed_runtime as runtime


def configure(env):
    name, suffix = env.get("ROUTED_PROFILE"), env.get("ROUTED_POLICY")
    config = runtime.profiles().get(name)
    if not config or env.get("ROUTED_BACKEND") != config["group"]:
        raise ValueError("현재 이미지에서 처리할 수 있는 모델과 프로필이 필요합니다.")
    option = dict(runtime.policies(name)).get(suffix)
    if option is None:
        raise ValueError("검증할 정책 이름을 지정하세요.")
    fixed = dict(NVIDIA_TF32_OVERRIDE="0", TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0",
                 BATCH_SIZE=str(config["maximum"]), MAX_PENDING_BATCHES=str(option["queue"]),
                 ADAPTIVE_WAIT="1", WAIT_MS="2", ADMISSION_MS="0", OVERLOAD_WAIT_MS="0",
                 OVERLOAD_WINDOW_MS="100", DETECTION_PREFETCH=str(int(option["prefetch"])),
                 TWO_STAGE=str(int(option["two_stage"])), ORT_PIPELINE=str(int(option["two_stage"])),
                 RATE_SWITCH="0", COMPILE_FEATURES="0", OMP_NUM_THREADS="2",
                 MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", PORT="8080")
    if (any(env.get(key, value) != value for key, value in fixed.items())
            or any(env.get(key) for key in ("ORT_BACKEND", "MATH_PROFILE", "PEAK_PROFILE", "PEAK_POLICY"))):
        raise ValueError("정밀도 또는 대기열 개별 설정이 측정한 서버 구성과 다릅니다.")
    env["NVIDIA_TF32_OVERRIDE"] = "0"
    return name, config, option


def _torch(config):
    if __package__:
        from . import peak_adaptive, peak_runtime, peak_service
        from inference.pipeline import DetectionPipeline
    else:
        import peak_adaptive
        import peak_runtime
        import peak_service
        from pipeline import DetectionPipeline
    from model import decode_jpeg
    fast, ref, placement = peak_runtime.prepare()
    model = peak_adaptive.Engine(fast, ref, config["rule"], config["busy"])
    pipeline = DetectionPipeline(model)
    warm = peak_service.worker_warmup("peak-" + config["rule"], model, ref, pipeline, placement)
    return model, pipeline, decode_jpeg, dict(pipeline=pipeline, warmup=warm)


def _trt(name, config, separate):
    import numpy as np
    if __package__:
        from . import fast_jpeg, ort_service
    else:
        import fast_jpeg
        import ort_service
    size = config["maximum"]
    sample = [np.full((480, 640, 3), 114, dtype=np.uint8) for _ in range(size)]
    model = ort_service._load_kernel(name, sample, 2, runtime=runtime)
    if getattr(model.fast, "peak_features", False) is not True or model.reference is None:
        raise RuntimeError("후보 이동량과 FP32 검증 경로를 모두 확인해야 합니다.")
    workers = ort_service.worker_warmup(model, size, separate)
    first, second = workers["warmup"], workers["pose_warmup"]

    def finish():
        measured = model.execution(range(1, size + 1))
        if measured["routes"]["arrivals"] or measured["routes"]["modes"]["busy"]["images"]:
            raise RuntimeError("실제 HTTP 서비스 전의 초기화 기록을 확인하세요.")
        # 검증 입력이 선택되지 않아도 실제 재검사 스레드에서 각각의 크기를 확인한다.
        for n in range(1, config["retry"] + 1):
            if len(model.reference(sample[:n])) != n:
                raise RuntimeError("재검사 작업자의 응답 수가 다릅니다.")
        model.reset_counters()

    def warmup():
        model.reset_counters()
        batches = first()
        if not separate:
            finish()
        return batches

    def pose_warmup(batches):
        second(batches)
        finish()

    options = dict(warmup=warmup)
    if separate:
        options.update(detect=model.detect_people, pose_warmup=pose_warmup)
    return model, (model.estimate_poses if separate else model), fast_jpeg.decode_jpeg, options


def load(name, config, separate):
    if "torch" in sys.modules or os.environ.get("NVIDIA_TF32_OVERRIDE") != "0":
        raise RuntimeError("TF32를 끄고 새 프로세스에서 시작해야 합니다.")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("GPU 한 대가 필요합니다.")
    torch.set_num_threads(2)
    return _torch(config) if config["group"] == runtime.TORCH else _trt(name, config, separate)


def build_app(env=None):
    name, config, option = configure(os.environ if env is None else env)
    model, forward, decode, options = load(name, config, option["two_stage"])
    return create_app(forward, decode, on_arrival=model.on_arrival, batch_size=option["batch"],
                      pending_batches=option["queue"], admission_ms=option["admission_ms"],
                      adaptive_wait=True, wait_ms=2, overload_wait_ms=option["overload_wait_ms"],
                      overload_window_ms=100, **options)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    web.run_app(build_app(), host="0.0.0.0", port=8080, access_log=None)
