"""검출과 관절 모델 각각의 TF32 허용 여부를 고정한 TensorRT 비교군."""
if __package__:
    from . import trt_pipeline
else:
    import trt_pipeline


def profiles():
    # 입력·출력·배치는 같은 형식을 사용한다. TF32 허용 시에도 외부 자료형은 FP32다.
    baseline = trt_pipeline.profiles()["graphs"]
    settings = {}

    def add(name, det, pose, *, level=1, det_scope=None, pose_scope=None, size=4):
        settings[name] = dict(baseline, maximum=size, optimum=size, optimization_level=level,
                              det_precision=det, pose_precision=pose, det_scope=det_scope, pose_scope=pose_scope,
                              service=name, group="trt-" + name)

    add("tensor-both", "tf32", "tf32")
    add("tensor-det", "tf32", "fp32")
    add("tensor-head", "tf32", "fp16", level=0, pose_scope="dense")
    add("tensor-pose", "fp16", "tf32", level=0, det_scope="head")
    add("tensor-logits", "fp16", "tf32", level=0, det_scope="logits")
    add("tensor-pair", "tf32", "tf32", size=2)
    add("tensor-float", "fp32", "fp32")
    return settings


def tf32(config):
    return any(config[part + "_precision"] == "tf32" for part in ("det", "pose"))


def policies(name):
    size = profiles()[name]["maximum"]
    main = dict(batch=size, prefetch=False, queue=1, overload_wait_ms=0, two_stage=False, admission_ms=0)
    yield "split", dict(main, two_stage=True)
    if name in ("tensor-both", "tensor-det", "tensor-pose", "tensor-float"):
        yield "main", main


class Factory(trt_pipeline.Engines):
    def prepare(self, name):
        return self.prepare_parts(profiles()[name])
