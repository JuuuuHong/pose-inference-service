"""같은 사진에서 입력 정밀도, 합성곱별 TF32 허용, 제한된 cuDNN 탐색을 비교한다."""
import os
import sys

import l4_finish as previous
import l4_focus as focus
import l4_plan as plan
import l4_refine as refine
import l4_sweep as sweep
import mixed_runtime
import torch_math


SUITE = "mixed"
PRIMARY = tuple(torch_math.profiles())
TF32_GROUPS = tuple(n for n, c in torch_math.profiles().items() if c["tf32"])
# 각 PyTorch 후보는 독립 프로세스에서만 캡처한다. 시작 비용이 큰 cuDNN 탐색은 마지막에 둔다.
TRT_GROUP = "trt-mixed"
LIMITS = {**dict.fromkeys(TF32_GROUPS, 260), TRT_GROUP: 1100, "math-tuned": 365}
SPLIT = ("stem-accurate", "stem-retry")


def configurations():
    torch = {name: dict(c, maximum=4, group=name, service=name) for name, c in torch_math.profiles().items()}
    return {**torch, **{name: dict(c, group=TRT_GROUP) for name, c in mixed_runtime.profiles().items()}}


def tests(name):
    # 이전 실험에서 쓴 사진 순서와 요청 간격을 유지한다. 서버의 전처리만 엔진별로 다르다.
    config = configurations()[name]
    batch = config["maximum"]
    base = dict(name=name, batch=batch)
    yield f"final-{name}-b{batch}", dict(base, kind="validation", n=plan.COUNT)
    policy = dict(batch=batch, prefetch=name in PRIMARY, queue=1, overload_wait_ms=0,
                  two_stage=False, admission_ms=0)
    settings = [("main", policy)]
    if name in SPLIT:
        settings.append(("split", dict(policy, two_stage=True)))
    # 비교 기준 정책과 같은 구간·표본인지 실제 측정 계획에서 읽는다.
    for suffix, current in settings:
        for _, task in previous.tests("serial"):
            if task["kind"] == "validation":
                continue
            label = ("http-" + name + "-" + suffix + "-" + task["stage"]
                     if task["kind"] == "http" else "transition-" + name + "-" + suffix)
            yield label, dict(task, **base, policy=current)


def tasks():
    return {key: task for name in configurations() for key, task in tests(name)}


def identity(manifest, rehearsal):
    if manifest.get("suite") != SUITE or manifest["onnx"] is not True or manifest["count"] != plan.COUNT:
        raise ValueError("합성곱 정밀도 실험에 맞는 입력과 모델이 필요합니다.")
    return dict(mode="rehearsal" if rehearsal else "L4", bundle=sweep.fingerprint(manifest), suite=SUITE,
                plan=sweep.fingerprint(dict(cases=configurations(), tasks=tasks(), limits=LIMITS)))


def model_setup(group, blobs, mock, runtime):
    cases = {n: c for n, c in configurations().items() if c["group"] == group}
    if not cases:
        raise ValueError("지원하지 않는 실험입니다.")
    if mock:
        return {name: (sweep.Rehearsal(), {}, {}) for name in cases}, len
    runtime["tf32_override"] = os.environ.get("NVIDIA_TF32_OVERRIDE")
    if runtime["tf32_override"] != (None if group in TF32_GROUPS else "0"):
        raise RuntimeError("TF32 실행 조건과 계획이 다릅니다.")
    if group in PRIMARY:
        from model import decode_jpeg
        model, placement = torch_math.prepare(group, batches=tuple(range(1, cases[group]["maximum"] + 1)))
        return {group: (model, {}, placement)}, decode_jpeg
    import onnxruntime as ort
    import tensorrt as trt
    from direct_trt import EnginePool
    from fast_jpeg import decode_jpeg
    runtime.update(onnxruntime=ort.__version__, tensorrt=trt.__version__)
    maximum = max(c["maximum"] for c in cases.values())
    sample = [decode_jpeg(blob) for blob in blobs[:maximum]]
    return refine.Models(sample, EnginePool(max_engines=6), factory=mixed_runtime.Factory,
                         experiment=SUITE), decode_jpeg


measure = focus.measure


if __name__ == "__main__":
    sys.exit(focus.main(sys.modules[__name__]))
