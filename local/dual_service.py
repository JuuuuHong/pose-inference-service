"""평상시와 혼잡 시에 독립된 TensorRT 엔진을 사용하는 단일 GPU 서비스."""
import logging
import os
from pathlib import Path
import sys
from types import SimpleNamespace

if __package__:
    from inference.server import create_app, serve
    from . import dual_engine, dual_runtime as runtime, ort_service, reserve_runtime, surge_runtime
else:
    here = Path(__file__).resolve().parent
    if not (here / "server.py").is_file():
        sys.path.append(str(here.parent / "inference"))
    from server import create_app, serve
    import dual_engine
    import dual_runtime as runtime
    import ort_service
    import reserve_runtime
    import surge_runtime


GROUP = runtime.TRT
MODES = ("normal", "busy")


def experiment(name):
    if isinstance(name, str) and name.startswith("reserve-"):
        return reserve_runtime
    if isinstance(name, str) and name.startswith("surge-"):
        return surge_runtime
    return runtime


def _parts(name, config):
    """실험에 저장된 엔진 설정과 서비스에서 실제 호출할 생성기를 대조한다."""
    study = experiment(name)
    # 혼잡 판단만 바뀐다. 두 생성기와 회귀 분기의 정밀도 설정은 선행 실험과 같다.
    parts = (surge_runtime.parts(reserve_runtime.SOURCES[name]) if study is reserve_runtime
             else study.parts(name))
    if set(parts) != set(MODES):
        raise ValueError("평상시와 혼잡 시의 모델 구성이 모두 필요합니다.")
    for mode, (module, key) in parts.items():
        actual = module.profiles()[key]
        precision = "fp32" if mode == "normal" else "fp16"
        if (config[mode] != actual or any(type(config[mode][k]) is not type(v) for k, v in actual.items())
                or any(actual.get(k, "fp16") != precision for k in ("det_precision", "pose_precision"))
                or actual["maximum"] != config["maximum"] or actual["rule"] != "off"):
            raise ValueError("측정한 엔진의 설정과 서비스 구성이 다릅니다.")
    return parts


def configure(env):
    name, suffix = env.get("DUAL_PROFILE"), env.get("DUAL_POLICY")
    study = experiment(name)
    config = study.profiles().get(name)
    if (not config or config["service"] != name or config["group"] != GROUP
            or env.get("DUAL_BACKEND") != GROUP or config["maximum"] != 4):
        raise ValueError("두 엔진에 맞는 이미지와 실험 프로필이 필요합니다.")
    policy = dict(study.policies(name)).get(suffix)
    if not policy or policy["batch"] != config["maximum"] or policy["prefetch"] is not False:
        raise ValueError("해당 프로필에서 측정한 처리 단계를 선택하세요.")
    if study is reserve_runtime:
        expected = dict(batch=4, prefetch=False, queue=2, overload_wait_ms=0, admission_ms=0, two_stage=True,
                        busy_wait_ms=8, strategy=suffix, spare=study.STRATEGIES[suffix])
        if (policy != expected or any(type(policy[k]) is not type(v) for k, v in expected.items())
                or config.get("windows") != [list(w) for w in study.WINDOWS]):
            raise ValueError("대기 수와 순간 가속 기준이 실험과 다릅니다.")
    _parts(name, config)
    split = str(int(policy["two_stage"]))
    fixed = dict(NVIDIA_TF32_OVERRIDE="0", TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0",
                 BATCH_SIZE=str(policy["batch"]), MAX_PENDING_BATCHES=str(policy["queue"]),
                 ADMISSION_MS=str(policy["admission_ms"]), OVERLOAD_WAIT_MS=str(policy["overload_wait_ms"]),
                 ADAPTIVE_WAIT="1", WAIT_MS="2", OVERLOAD_WINDOW_MS="100", DETECTION_PREFETCH="0",
                 TWO_STAGE=split, ORT_PIPELINE=split, RATE_SWITCH="0", COMPILE_FEATURES="0",
                 ORT_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                 HOST="0.0.0.0", PORT="8080")
    fixed["TRACK_BACKLOG"] = "1" if study is reserve_runtime else "0"
    conflicts = ("ORT_BACKEND", "MATH_PROFILE", "PEAK_PROFILE", "PEAK_POLICY",
                 "ROUTED_BACKEND", "ROUTED_PROFILE", "ROUTED_POLICY")
    if any(env.get(k, v) != v for k, v in fixed.items()) or any(env.get(k) for k in conflicts):
        raise ValueError("개별 환경 설정이 측정한 두 엔진과 대기 정책에 맞지 않습니다.")
    env["NVIDIA_TF32_OVERRIDE"] = "0"
    return name, config, policy


def worker_warmup(model, size, separate):
    workers = ort_service.worker_warmup(model, size, separate)
    return dual_engine.worker_warmup(model, size, separate, workers)


def load(name, config, separate):
    if "torch" in sys.modules or os.environ.get("NVIDIA_TF32_OVERRIDE") != "0":
        raise RuntimeError("TF32를 끈 새 프로세스에서 시작해야 합니다.")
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
    parts = _parts(name, config)
    models = []
    for mode in MODES:
        module, key = parts[mode]
        # 기본 TensorRT 모듈의 생성기 이름만 다르다. 동일한 빌드·정밀도 검사를 거친다.
        if module is ort_service.trt_pipeline:
            module = SimpleNamespace(profiles=module.profiles, Factory=module.Engines)
        models.append(ort_service._load_kernel(key, sample, 2, runtime=module))
    model = getattr(experiment(name), "Engine", dual_engine.Engine)(*models)
    forward = model.estimate_poses if separate else model
    return model, forward, decode_jpeg, worker_warmup(model, size, separate)


def build_app(env=None):
    name, config, policy = configure(os.environ if env is None else env)
    model, forward, decode, options = load(name, config, policy["two_stage"])
    if experiment(name) is reserve_runtime:
        # 서비스에는 요청별 흔적을 남기지 않는다. 예열 함수는 서버의 실제 작업자에서 이 설정 후 호출된다.
        model.configure(policy["strategy"], policy["busy_wait_ms"], trace=False)
        options = dict(options, track_backlog=True)
    elif "busy_wait_ms" in policy:
        model.set_admission(policy["busy_wait_ms"])
    return create_app(forward, decode, on_arrival=model.on_arrival, broken=model.broken, batch_size=policy["batch"],
                      pending_batches=policy["queue"], admission_ms=policy["admission_ms"],
                      adaptive_wait=True, wait_ms=2, overload_wait_ms=policy["overload_wait_ms"],
                      overload_window_ms=100, **options)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    serve(build_app())
