"""같은 사진과 엔진으로 관절 입력 전송과 좌표 재현 여부를 비교한다."""
import os
import sys

import l4_flow as flow
import l4_focus as focus
import l4_plan as plan
import l4_refine as refine
import l4_sweep as sweep
import warp_runtime as runtime


SUITE = "warp"
PRIMARY = ()
MAX_SECONDS = 2250
# 각 프로세스에서 실행 문맥은 새로 만든다. 같은 정밀도의 두 번째 경로부터 엔진 파일만 재사용한다.
LIMITS = {c["group"]: (530 if c["warp"] == "opencv" else 350) for c in runtime.profiles().values()}


def configurations():
    return runtime.profiles()


def tests(name):
    for key, task in flow.tests("flow-four"):
        if task["kind"] != "validation" and task["policy"] not in dict(runtime.policies(name)).values():
            continue
        yield key.replace("flow-four", name), dict(task, name=name)


def tasks():
    return {key: task for name in configurations() for key, task in tests(name)}


def identity(manifest, rehearsal):
    if (manifest.get("suite") != SUITE or manifest.get("onnx") is not True
            or type(manifest.get("count")) is not int or manifest["count"] != plan.COUNT):
        raise ValueError("관절 입력 대조용 전체 측정 묶음이 필요합니다.")
    return dict(mode="rehearsal" if rehearsal else "L4", bundle=sweep.fingerprint(manifest), suite=SUITE,
                plan=sweep.fingerprint(dict(cases=configurations(), tasks=tasks(), limits=LIMITS)))


def model_setup(group, blobs, mock, info):
    cases = [name for name, c in configurations().items() if c["group"] == group]
    if group not in LIMITS or len(cases) != 1:
        raise ValueError("관절 입력 비교는 프로세스마다 한 종류만 사용합니다.")
    if mock:
        return {cases[0]: (sweep.Rehearsal(), {}, {})}, len
    info["tf32_override"] = os.environ.get("NVIDIA_TF32_OVERRIDE")
    if info["tf32_override"] != "0":
        raise RuntimeError("TF32 설정을 확인하세요.")
    import cv2
    import onnxruntime as ort
    import tensorrt as trt
    import triton
    from direct_trt import EnginePool
    from fast_jpeg import decode_jpeg
    info.update(onnxruntime=ort.__version__, tensorrt=trt.__version__, triton=triton.__version__,
                opencv=cv2.__version__)
    sample = [decode_jpeg(b) for b in blobs[:configurations()[cases[0]]["maximum"]]]
    return refine.Models(sample, EnginePool(max_engines=2), factory=runtime.Factory,
                         experiment=SUITE), decode_jpeg


def measure(model, config, graphs, decode, blobs, task, cuda, deadline):
    data, observed = flow.measure(model, config, graphs, decode, blobs, task, cuda, deadline)
    if cuda is not None and config["warp"] == "opencv" and task["kind"] == "validation":
        import nvjpeg_decode
        # 기존 측정의 처리량과 전송 기록을 먼저 확정한다. 보조 대조도 두 경로에서 매번 다시 추론한다.
        data["jpeg"] = nvjpeg_decode.measure(model, decode, blobs, cuda, deadline)
    return data, observed


if __name__ == "__main__":
    sys.exit(focus.main(sys.modules[__name__]))
