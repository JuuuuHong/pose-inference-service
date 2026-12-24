"""한 개의 CUDA 작업자에서 시험한 합성곱 정밀도와 배치 구성을 그대로 서비스한다."""
import logging
import math
import os
from pathlib import Path
import sys

from aiohttp import web

# 전역 TF32 설정을 정하기 전에는 torch와 이를 불러오는 모델 코드를 가져오지 않는다.
if __package__:
    from inference.pipeline import DetectionPipeline
    from inference.server import create_app
    from . import torch_math
else:
    here = Path(__file__).resolve().parent
    if not (here / "server.py").is_file():
        sys.path.insert(0, str(here.parent / "inference"))
    from pipeline import DetectionPipeline
    from server import create_app
    import torch_math


BATCHES = (1, 2, 3, 4)
FIXED = dict(DEVICE="cuda:0", PRECISION="fp32", MODEL_PROFILE="direct", BATCH_PIXELS="1",
             DETECTOR_GRAPH_BATCHES="1,2,3,4", POSE_GRAPH_BATCHES="1,2,3,4",
             PRECONVERT_HALF="0", BATCH_SIZE="4", DETECTION_PREFETCH="1", RATE_SWITCH="0",
             TWO_STAGE="0", ORT_PIPELINE="0", MAX_PENDING_BATCHES="1", WAIT_MS="2",
             ADAPTIVE_WAIT="1", ADMISSION_MS="0", OVERLOAD_WAIT_MS="0", OVERLOAD_WINDOW_MS="100")


def configure_math(env):
    """환경값이 없는 경우에도 프로필별 허용 범위를 라이브러리 초기화 전에 명시한다."""
    name = env.get("MATH_PROFILE")
    profiles = torch_math.profiles()
    if name not in profiles:
        raise ValueError("측정 대상 MATH_PROFILE 한 개를 지정하세요.")
    for key, value in FIXED.items():
        if env.get(key, value) != value:
            raise ValueError(f"{key} 설정이 측정 조건과 다릅니다.")
    allow = profiles[name]["tf32"]
    override = env.get("NVIDIA_TF32_OVERRIDE", "")
    if ((override and (allow or override != "0"))
            or env.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "0") != "0"):
        raise ValueError("프로필과 TF32 강제 설정이 충돌합니다.")
    if allow:
        env.pop("NVIDIA_TF32_OVERRIDE", None)
    else:
        env["NVIDIA_TF32_OVERRIDE"] = "0"
    return name


def load_model(name):
    if "torch" in sys.modules:
        raise RuntimeError("TF32 설정을 적용하려면 torch가 없는 새 프로세스에서 시작하세요.")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("추론 컨테이너에는 CUDA 장치 한 개가 필요합니다.")
    torch.set_num_threads(2)
    from model import decode_jpeg
    model, placement = torch_math.prepare(name, batches=BATCHES)
    return model, decode_jpeg, placement


def _valid_output(pair):
    return (len(pair) == 2 and all(
        len(points) == 133 and all(len(point) == width and all(math.isfinite(x) for x in point)
                                   for point in points)
        for points, width in zip(pair, (2, 3), strict=True)))


def worker_warmup(name, model, pipeline, placement):
    """실제 추론 작업자에서 부분 배치까지 재생한 뒤에만 HTTP 수신을 시작한다."""
    def warmup():
        import numpy as np
        sample = [np.full((480, 640, 3), 114, dtype=np.uint8) for _ in BATCHES]
        model.reset_counters()
        for n in BATCHES:
            images = sample[:n]
            # 선행 처리로 생성한 검출 버퍼는 각 실행에서 한 번만 소비한다.
            results = model(images, prepared=[pipeline.transform(img) for img in images])
            if len(results) != n or not all(_valid_output(pair) for pair in results):
                raise RuntimeError("예열 응답의 관절 수·차원·좌표가 유효하지 않습니다.")
        torch_math.check_evidence(name, placement, model.execution(BATCHES), BATCHES, batches=BATCHES)
        model.reset_counters()
        logging.info("추론 작업자 준비 완료, 구성 %s, 검출·관절 그래프 배치 %s", name, BATCHES)
    return warmup


def build_app():
    name = configure_math(os.environ)
    model, decode, placement = load_model(name)
    if not model.batch_pixels or placement["tf32_override"] != os.environ.get("NVIDIA_TF32_OVERRIDE"):
        raise RuntimeError("검출 선행 처리 또는 프로필의 TF32 환경을 확인하세요.")
    pipeline = DetectionPipeline(model)
    return create_app(pipeline, decode, pipeline=pipeline, warmup=worker_warmup(name, model, pipeline, placement),
                      batch_size=4, pending_batches=1, wait_ms=2, adaptive_wait=True,
                      admission_ms=0, overload_wait_ms=0, overload_window_ms=100)


def main():
    logging.basicConfig(level=logging.INFO)
    web.run_app(build_app(), host="0.0.0.0", port=8080, access_log=None)


if __name__ == "__main__":
    main()
