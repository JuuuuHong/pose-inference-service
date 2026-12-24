"""고정된 봉우리 재검사 규칙과 대기열 조합으로 단일 작업자 추론 서비스를 시작한다."""
import logging
import math
import os
from pathlib import Path
import sys

from aiohttp import web

# TF32 설정은 torch 및 모델 모듈을 읽기 전에 적용한다.
if __package__:
    from inference.pipeline import DetectionPipeline
    from inference.server import create_app
    from . import peak_policy, peak_runtime
else:
    here = Path(__file__).resolve().parent
    if not (here / "server.py").is_file():
        sys.path.insert(0, str(here.parent / "inference"))
    from pipeline import DetectionPipeline
    from server import create_app
    import peak_policy
    import peak_runtime


BATCHES = (1, 2, 3, 4)
PROFILES = {"peak-" + rule: rule for rule in peak_policy.RULES}
WARMUP_PROFILES = {"peak-" + rule: rule for rule in peak_policy.ADAPTIVE_RULES}
# 대기 배치 수와 포화 상태에서의 최대 묶음 대기 시간(ms)을 함께 고정한다.
POLICIES = {"main": (1, 0), "short": (0, 8), "buffer": (3, 0)}
SUPPORTED = frozenset(("peak-" + rule, policy) for policy, rules in (
    ("main", peak_policy.RULES), ("short", ("off", "balanced", "margin", "guard")),
    ("buffer", ("margin", "guard"))) for rule in rules)
FIXED = dict(DEVICE="cuda:0", PRECISION="fp16", MODEL_PROFILE="direct", BATCH_PIXELS="1",
             DETECTOR_GRAPH_BATCHES="1,2,3,4", POSE_GRAPH_BATCHES="1,2,3,4",
             PRECONVERT_HALF="1", BATCH_SIZE="4", DETECTION_PREFETCH="1", RATE_SWITCH="0",
             TWO_STAGE="0", ORT_PIPELINE="0", COMPILE_FEATURES="0", WAIT_MS="2", ADAPTIVE_WAIT="1",
             ADMISSION_MS="0", OVERLOAD_WINDOW_MS="100", NVIDIA_TF32_OVERRIDE="0",
             TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0")


def configure_peak(env):
    """허용한 조합을 명시해야 하며 외부 변수로 개별 설정만 바꿀 수 없다."""
    profile, policy = env.get("PEAK_PROFILE"), env.get("PEAK_POLICY")
    if (profile, policy) not in SUPPORTED or env.get("MATH_PROFILE") or env.get("ORT_BACKEND"):
        raise ValueError("지원하는 PEAK_PROFILE과 PEAK_POLICY 조합을 지정하세요.")
    pending, overload = POLICIES[policy]
    expected = dict(FIXED, MAX_PENDING_BATCHES=str(pending), OVERLOAD_WAIT_MS=str(overload))
    for key, value in expected.items():
        if env.get(key, value) != value:
            raise ValueError(f"{key} 설정이 지정한 재검사 조건과 다릅니다.")
    env["NVIDIA_TF32_OVERRIDE"] = "0"
    return profile, policy


def load_model(profile):
    if "torch" in sys.modules or os.environ.get("NVIDIA_TF32_OVERRIDE") != "0":
        raise RuntimeError("TF32를 끈 새 프로세스에서 모델을 준비하세요.")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("추론 컨테이너에는 CUDA 장치 한 개가 필요합니다.")
    torch.set_num_threads(2)
    from model import decode_jpeg
    fast, reference, placement = peak_runtime.prepare()
    model = peak_runtime.Engine(fast, reference, PROFILES[profile])
    return model, reference, decode_jpeg, placement


def _check_results(results, size):
    if (len(results) != size or any(len(pair) != 2 or any(
            len(points) != 133 or any(len(point) != width or not all(math.isfinite(x) for x in point)
                                      for point in points)
            for points, width in zip(pair, (2, 3), strict=True)) for pair in results)):
        raise RuntimeError("예열 응답의 장수, 관절 개수, 좌표 차원 또는 유한성을 확인하세요.")


def worker_warmup(profile, model, reference, pipeline, placement):
    """리스너가 열리기 전 실제 작업자에서 두 정밀도의 그래프 재생을 확인한다."""
    def warmup():
        import numpy as np
        sample = [np.full((480, 640, 3), 114, dtype=np.uint8) for _ in BATCHES]
        # 모의 사진이 어느 규칙에서도 선택되지 않을 수 있어 FP32 경로를 별도로 점검한다.
        graphs = (reference.det_graph, reference.pose_graph)
        before = [g.replays[1] for g in graphs]
        _check_results(reference(sample[:1]), 1)
        if any(g.replays[1] != count + 1 for g, count in zip(graphs, before, strict=True)):
            raise RuntimeError("FP32 검출·관절 그래프가 한 번씩 실행되지 않았습니다.")
        model.reset_counters()
        for n in BATCHES:
            images = sample[:n]
            results = model(images, prepared=[pipeline.transform(img) for img in images])
            _check_results(results, n)
        peak_runtime.check_evidence(placement, model.execution(BATCHES), BATCHES, WARMUP_PROFILES[profile])
        model.reset_counters()
        logging.info("검출·관절 그래프 예열 완료, 구성 %s, 배치 %s", profile, BATCHES)
    return warmup


def build_app():
    profile, policy = configure_peak(os.environ)
    model, reference, decode, placement = load_model(profile)
    if model.batch_pixels is not True:
        raise RuntimeError("검출 선행 처리에는 일괄 전처리 모델이 필요합니다.")
    pending, overload = POLICIES[policy]
    pipeline = DetectionPipeline(model)
    return create_app(pipeline, decode, pipeline=pipeline,
                      warmup=worker_warmup(profile, model, reference, pipeline, placement),
                      batch_size=4, pending_batches=pending, wait_ms=2, adaptive_wait=True,
                      admission_ms=0, overload_wait_ms=overload, overload_window_ms=100)


def main():
    logging.basicConfig(level=logging.INFO)
    web.run_app(build_app(), host="0.0.0.0", port=8080, access_log=None)


if __name__ == "__main__":
    main()
