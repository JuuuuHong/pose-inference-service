"""TF32 허용 부위를 바꿀 때 실제 좌표와 같은 서버의 처리량을 함께 비교한다."""
import os
import sys

import l4_focus as focus
import l4_plan as plan
import l4_refine as refine
import l4_routed as routed
import l4_sweep as sweep
import tensor_runtime as runtime


SUITE = "tensor"
PRIMARY = ()
MAX_SECONDS = 2250
TF32_GROUPS = tuple(c["group"] for c in runtime.profiles().values() if runtime.tf32(c))
LIMITS = {cfg["group"]: (430 if len(list(runtime.policies(name))) == 2 else 290)
          for name, cfg in runtime.profiles().items()}


def configurations():
    return runtime.profiles()


def tests(name):
    for key, task in routed.profile_tests(runtime, name):
        if task["kind"] != "screen":
            yield key, task


def tasks():
    return {k: t for name in configurations() for k, t in tests(name)}


def identity(manifest, rehearsal):
    if manifest.get("suite") != SUITE or manifest["onnx"] is not True or manifest["count"] != plan.COUNT:
        raise ValueError("TF32 비교용 전체 측정 묶음이 필요합니다.")
    return dict(mode="rehearsal" if rehearsal else "L4", bundle=sweep.fingerprint(manifest), suite=SUITE,
                plan=sweep.fingerprint(dict(cases=configurations(), tasks=tasks(), limits=LIMITS, tf32=TF32_GROUPS)))


def model_setup(group, blobs, mock, info):
    return setup_experiment(group, blobs, mock, info, sys.modules[__name__])


def setup_experiment(group, blobs, mock, info, experiment):
    cases = [(n, c) for n, c in experiment.configurations().items() if c["group"] == group]
    if group not in experiment.LIMITS or len(cases) != 1:
        raise ValueError("하나의 프로세스에서는 같은 연산 설정만 비교합니다.")
    name, c = cases[0]
    if mock:
        return {name: (sweep.Rehearsal(), {}, {})}, len
    expected = None if runtime.tf32(c) else "0"
    info["tf32_override"] = os.environ.get("NVIDIA_TF32_OVERRIDE")
    if info["tf32_override"] != expected:
        raise RuntimeError("TensorRT 설정에 맞는 프로세스 TF32 조건이 아닙니다.")
    import onnxruntime as ort
    import tensorrt as trt
    from direct_trt import EnginePool
    from fast_jpeg import decode_jpeg
    info.update(onnxruntime=ort.__version__, tensorrt=trt.__version__)
    sample = [decode_jpeg(b) for b in blobs[:c["maximum"]]]
    return refine.Models(sample, EnginePool(max_engines=2), factory=experiment.runtime.Factory,
                         experiment=experiment.SUITE), decode_jpeg


def measure(model, config, graphs, decode, blobs, task, cuda, deadline):
    return focus.measure(model, config, graphs, decode, blobs, task, cuda, deadline, trace_batches=True)


if __name__ == "__main__":
    sys.exit(focus.main(sys.modules[__name__]))
