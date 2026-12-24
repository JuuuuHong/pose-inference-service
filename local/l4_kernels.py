"""동일한 입력과 요청 간격으로 TensorRT 탐색 비용과 처리량을 교차 검증한다."""
import os
import sys

import kernel_runtime
import l4_finish as previous
import l4_focus as focus
import l4_plan as plan
import l4_refine as refine
import l4_sweep as sweep


SUITE = "kernels"
PRIMARY = ()
# 각 항목은 독립 프로세스로 시작한다. 느린 탐색 한 건이 다른 후보의 검증 시간을 차지하지 않게 한다.
SECONDS = {"search-one": 405, "search-two": 350, "search-wide": 345, "search-small": 210,
           "search-head": 215, "search-float": 300, "search-stem": 215, "search-three": 410}
LIMITS = {"trt-" + name: value for name, value in SECONDS.items()}
SPLIT = ("search-one", "search-two", "search-wide")
SHORT = ("search-one",)


def configurations():
    return {name: dict(c, group="trt-" + name) for name, c in kernel_runtime.profiles().items()}


def tests(name):
    config = configurations()[name]
    batch = config["maximum"]
    base = dict(name=name, batch=batch)
    yield f"final-{name}-b{batch}", dict(base, kind="validation", n=plan.COUNT)
    policy = dict(batch=batch, prefetch=False, queue=1, overload_wait_ms=0,
                  two_stage=False, admission_ms=0)
    settings = [("main", policy)]
    if name in SPLIT:
        settings.append(("split", dict(policy, two_stage=True)))
    if name in SHORT:
        settings.append(("short", dict(policy, queue=0, overload_wait_ms=8)))
    for suffix, current in settings:
        for _, task in previous.tests("serial"):
            if task["kind"] == "validation":
                continue
            label = ("http-" + name + "-" + suffix + "-" + task["stage"]
                     if task["kind"] == "http" else "transition-" + name + "-" + suffix)
            yield label, dict(task, **base, policy=current)


def tasks():
    return {k: task for name in configurations() for k, task in tests(name)}


def identity(manifest, rehearsal):
    if manifest.get("suite") != SUITE or manifest.get("onnx") is not True or manifest.get("count") != plan.COUNT:
        raise ValueError("TensorRT 빌더 검증용 패키지가 필요합니다.")
    return dict(mode="rehearsal" if rehearsal else "L4", bundle=sweep.fingerprint(manifest), suite=SUITE,
                plan=sweep.fingerprint(dict(cases=configurations(), tasks=tasks(), limits=LIMITS)))


def model_setup(group, blobs, mock, runtime):
    cases = [(name, c) for name, c in configurations().items() if c["group"] == group]
    if len(cases) != 1 or group not in LIMITS:
        raise ValueError("커널 탐색은 프로세스마다 한 종류만 실행합니다.")
    name, config = cases[0]
    if mock:
        return {name: (sweep.Rehearsal(), {}, {})}, len
    runtime["tf32_override"] = os.environ.get("NVIDIA_TF32_OVERRIDE")
    if runtime["tf32_override"] != "0":
        raise RuntimeError("커널 탐색 전 TF32를 비활성화하세요.")
    from direct_trt import EnginePool
    from fast_jpeg import decode_jpeg
    import onnxruntime as ort
    import tensorrt as trt
    runtime.update(onnxruntime=ort.__version__, tensorrt=trt.__version__)
    sample = [decode_jpeg(b) for b in blobs[:config["maximum"]]]
    pool = EnginePool(max_engines=2)
    return refine.Models(sample, pool, factory=kernel_runtime.Factory, experiment=SUITE), decode_jpeg


def measure(model, config, graphs, decode, blobs, task, cuda, deadline):
    return focus.measure(model, config, graphs, decode, blobs, task, cuda, deadline, trace_batches=True)


if __name__ == "__main__":
    sys.exit(focus.main(sys.modules[__name__]))
