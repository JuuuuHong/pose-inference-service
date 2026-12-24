"""평상시와 포화 시 사용하는 두 엔진의 독립 전수 검사와 실제 HTTP 전환 실험."""
import os
import sys

import dual_runtime as runtime
import l4_focus as focus
import l4_plan as plan
import l4_refine as refine
import l4_routed as routed
import l4_sweep as sweep


SUITE = "dual"
MAX_SECONDS = 2250
PRIMARY = ()
LIMITS = {runtime.TRT: MAX_SECONDS}


def configurations():
    return runtime.profiles()


def tests(name):
    yield from routed.profile_tests(runtime, name)


def tasks():
    return {k: v for name in configurations() for k, v in tests(name)}


def identity(manifest, rehearsal):
    if manifest.get("suite") != SUITE or manifest["onnx"] is not True or manifest["count"] != plan.COUNT:
        raise ValueError("독립 정밀도 엔진 실험 전용 묶음이 필요합니다.")
    return dict(mode="rehearsal" if rehearsal else "L4", bundle=sweep.fingerprint(manifest), suite=SUITE,
                plan=sweep.fingerprint(dict(cases=configurations(), tasks=tasks(), limits=LIMITS)))


def model_setup(group, blobs, mock, info):
    return setup_experiment(group, blobs, mock, info, sys.modules[__name__])


def setup_experiment(group, blobs, mock, info, experiment):
    if group != runtime.TRT:
        raise ValueError("독립 모델 두 개를 사용할 TensorRT 프로세스가 필요합니다.")
    if mock:
        return {name: (sweep.Rehearsal(), {}, {}) for name in experiment.configurations()}, len
    info["tf32_override"] = os.environ.get("NVIDIA_TF32_OVERRIDE")
    if info["tf32_override"] != "0":
        raise RuntimeError("평시 FP32 엔진의 TF32가 비활성화되지 않았습니다.")
    import onnxruntime as ort
    import tensorrt as trt
    from fast_jpeg import decode_jpeg
    info.update(onnxruntime=ort.__version__, tensorrt=trt.__version__)
    maximum = max(c["maximum"] for c in experiment.configurations().values())
    sample = [decode_jpeg(b) for b in blobs[:maximum]]
    return refine.Models(sample, None, factory=experiment.runtime.Factory, experiment=experiment.SUITE), decode_jpeg


def measure(model, config, graphs, decode, blobs, task, cuda, deadline):
    if task["kind"] == "screen" and cuda is not None:
        model = routed.Busy(model)
    return focus.measure(model, config, graphs, decode, blobs, task, cuda, deadline, trace_batches=True)


if __name__ == "__main__":
    sys.exit(focus.main(sys.modules[__name__]))
