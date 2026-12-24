"""검출·관절별 TF32 허용 조건을 고정한 단일 GPU TensorRT 서비스."""
import logging
import os
import sys

from aiohttp import web

# 프로세스의 연산 설정을 확인하기 전에는 torch와 모델 모듈을 불러오지 않는다.
if __package__:
    from . import ort_service, tensor_runtime as runtime
else:
    import ort_service
    import tensor_runtime as runtime


OVERRIDE = "NVIDIA_TF32_OVERRIDE"
create_app = ort_service.create_app


def experiment(name):
    if isinstance(name, str) and name.startswith("branch-"):
        if __package__:
            from . import branch_runtime
        else:
            import branch_runtime
        return branch_runtime
    return runtime


def configure(env):
    """시험 프로필과 대기열을 검증한 뒤 전달받은 환경에만 TF32 조건을 적용한다."""
    name, suffix = env.get("TENSOR_PROFILE"), env.get("TENSOR_POLICY")
    study = experiment(name)
    config = study.profiles().get(name)
    if (not config or config["service"] != name or config["rule"] != "off"
            or config["pinned"] is not True or config["capture"] is not True):
        raise ValueError("측정한 TensorRT 프로필을 지정하세요.")
    policy = dict(study.policies(name)).get(suffix)
    if not policy or policy["batch"] != config["maximum"] or policy["prefetch"] is not False:
        raise ValueError("해당 프로필의 처리 단계를 선택하세요.")
    split = str(int(policy["two_stage"]))
    fixed = dict(BATCH_SIZE=str(policy["batch"]), MAX_PENDING_BATCHES=str(policy["queue"]),
                 ADMISSION_MS=str(policy["admission_ms"]), OVERLOAD_WAIT_MS=str(policy["overload_wait_ms"]),
                 ADAPTIVE_WAIT="1", WAIT_MS="2", OVERLOAD_WINDOW_MS="100", DETECTION_PREFETCH="0",
                 TWO_STAGE=split, ORT_PIPELINE=split, RATE_SWITCH="0", COMPILE_FEATURES="0",
                 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0", ORT_THREADS="2", OMP_NUM_THREADS="2",
                 MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", HOST="0.0.0.0", PORT="8080")
    conflicts = ("ORT_BACKEND", "MATH_PROFILE", "PEAK_PROFILE", "PEAK_POLICY", "TENSOR_BACKEND",
                 "ROUTED_BACKEND", "ROUTED_PROFILE", "ROUTED_POLICY", "DUAL_BACKEND", "DUAL_PROFILE", "DUAL_POLICY")
    if any(env.get(k, v) != v for k, v in fixed.items()) or any(env.get(k) for k in conflicts):
        raise ValueError("운영 환경과 측정한 프로필·대기 정책이 다릅니다.")
    allow = runtime.tf32(config)
    override = env.get(OVERRIDE, "")
    if override not in ("", "0") or allow and override != "":
        raise ValueError("TF32 허용 여부와 명시된 환경 변수가 충돌합니다.")
    if env is os.environ and "torch" in sys.modules:
        raise RuntimeError("연산 설정을 적용하기 전에 torch가 이미 초기화됐습니다.")
    if allow:
        # 기본 이미지의 빈 값만 제거한다. 명시적으로 비활성화한 설정은 위에서 거부한다.
        env.pop(OVERRIDE, None)
    else:
        env[OVERRIDE] = "0"
    return name, config, policy


def worker_warmup(model, size, separate):
    """HTTP 작업자에서 검출과 관절 그래프를 배치별로 한 번씩 재생한 뒤 집계를 초기화한다."""
    workers = ort_service.worker_warmup(model, size, separate)
    sizes = tuple(range(1, size + 1))

    def finish():
        measured = model.execution(sizes)
        counts = dict.fromkeys(sizes, 1)
        if (measured["reference"] is not None or measured["fallback"]["rule"] != "off"
                or any(measured["fast"][stage][key] != counts for stage in ("det", "pose")
                       for key in ("batches", "graph_replays"))):
            raise RuntimeError("부분 배치와 검출·관절 그래프 실행 기록이 다릅니다.")
        model.reset_counters()

    def warmup():
        model.reset_counters()
        batches = workers["warmup"]()
        if not separate:
            finish()
        return batches

    def pose_warmup(batches):
        workers["pose_warmup"](batches)
        finish()

    options = dict(warmup=warmup)
    if separate:
        options.update(detect=model.detect_people, pose_warmup=pose_warmup)
    return options


def load(name, config, separate):
    """테스트용 설정 사전과 별개로 라이브러리가 실제로 읽는 프로세스 환경을 검사한다."""
    allow = runtime.tf32(config)
    if ("torch" in sys.modules or (OVERRIDE in os.environ if allow else os.environ.get(OVERRIDE) != "0")
            or os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "0") != "0"):
        raise RuntimeError("측정한 TF32 조건을 적용한 새 프로세스에서 시작하세요.")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA 장치 한 대가 필요합니다.")
    torch.set_num_threads(2)
    import numpy as np
    if __package__:
        from .fast_jpeg import decode_jpeg
    else:
        from fast_jpeg import decode_jpeg
    size = config["maximum"]
    sample = [np.full((480, 640, 3), 114, dtype=np.uint8) for _ in range(size)]
    model = ort_service._load_kernel(name, sample, 2, runtime=experiment(name))
    if model.rule != "off" or model.reference is not None:
        raise RuntimeError("재검사 엔진이 없는 단일 추론 경로가 필요합니다.")
    forward = model.estimate_poses if separate else model
    return model, forward, decode_jpeg, worker_warmup(model, size, separate)


def build_app(env=None):
    name, config, policy = configure(os.environ if env is None else env)
    _, forward, decode, options = load(name, config, policy["two_stage"])
    return create_app(forward, decode, batch_size=policy["batch"], pending_batches=policy["queue"],
                      admission_ms=policy["admission_ms"], adaptive_wait=True, wait_ms=2,
                      overload_wait_ms=policy["overload_wait_ms"], overload_window_ms=100, **options)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    web.run_app(build_app(), host="0.0.0.0", port=8080, access_log=None)
