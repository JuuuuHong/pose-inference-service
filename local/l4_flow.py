"""단계 분리 상태에서 다음 배치의 채움률과 지연·정확도를 함께 재는 L4 비교."""
import os
import sys

import flow_runtime
import l4_finish as previous
import l4_focus as focus
import l4_plan as plan
import l4_refine as refine
import l4_sweep as sweep


SUITE = "flow"
PRIMARY = ()
MAX_SECONDS = 2250
# 한 후보의 모든 정책을 같은 프로세스에서 측정한다. 나머지 후보는 빌드 시간과 결과를 공유하지 않는다.
LIMITS = {"trt-flow-four": 630, "trt-flow-head": 400, "trt-flow-pair": 405,
          "trt-flow-wide": 495, "trt-flow-large": 515}


def configurations():
    return {key: dict(c, group="trt-" + key) for key, c in flow_runtime.profiles().items()}


def tests(name):
    size = configurations()[name]["maximum"]
    base = dict(name=name, batch=size)
    yield f"final-{name}-b{size}", dict(base, kind="validation", n=plan.COUNT)
    for suffix, policy in flow_runtime.policies(name):
        for _, task in previous.tests("serial"):
            if task["kind"] == "validation":
                continue
            tag = name + "-" + suffix
            label = "http-" + tag + "-" + task["stage"] if task["kind"] == "http" else "transition-" + tag
            yield label, dict(task, **base, policy=policy)


def tasks():
    return {k: task for name in configurations() for k, task in tests(name)}


def identity(manifest, rehearsal):
    if manifest.get("suite") != SUITE or manifest.get("onnx") is not True or manifest.get("count") != plan.COUNT:
        raise ValueError("단계별 지연 검사용 전체 묶음이 필요합니다.")
    return dict(mode="rehearsal" if rehearsal else "L4", bundle=sweep.fingerprint(manifest), suite=SUITE,
                plan=sweep.fingerprint(dict(cases=configurations(), tasks=tasks(), limits=LIMITS)))


def model_setup(group, blobs, mock, runtime):
    cases = [(n, c) for n, c in configurations().items() if c["group"] == group]
    if len(cases) != 1 or group not in LIMITS:
        raise ValueError("지연 검사는 프로세스마다 한 종류의 엔진을 사용합니다.")
    name, config = cases[0]
    if mock:
        return {name: (sweep.Rehearsal(), {}, {})}, len
    runtime["tf32_override"] = os.environ.get("NVIDIA_TF32_OVERRIDE")
    if runtime["tf32_override"] != "0":
        raise RuntimeError("검사 프로세스를 시작하기 전에 TF32를 꺼 주세요.")
    from direct_trt import EnginePool
    from fast_jpeg import decode_jpeg
    import onnxruntime as ort
    import tensorrt as trt
    runtime.update(onnxruntime=ort.__version__, tensorrt=trt.__version__)
    sample = [decode_jpeg(b) for b in blobs[:config["maximum"]]]
    return refine.Models(sample, EnginePool(max_engines=2), factory=flow_runtime.Factory,
                         experiment=SUITE), decode_jpeg


def measure(model, config, graphs, decode, blobs, task, cuda, deadline):
    return focus.measure(model, config, graphs, decode, blobs, task, cuda, deadline,
                         trace_batches=True, trace_steps=True)


if __name__ == "__main__":
    sys.exit(focus.main(sys.modules[__name__]))
