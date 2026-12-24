"""두 검출 분기의 FP32 적용 범위와 관절 추론의 정밀도를 비교한다."""
if __package__:
    from . import tensor_runtime, trt_pipeline
else:
    import tensor_runtime
    import trt_pipeline


tf32 = tensor_runtime.tf32


def profiles():
    baseline = trt_pipeline.profiles()["graphs"]
    result = {}

    def add(name, scope, *, level=1, pose="fp16", head="dense"):
        # 두 분기 모두 마지막 출력층은 FP32다. 앞 합성곱만 별도 제약을 받는다.
        result[name] = dict(baseline, service=name, group="trt-" + name, maximum=4, optimum=4,
                            optimization_level=level, det_precision="fp16" if scope else "fp32",
                            det_scope=scope, pose_precision=pose, pose_scope=head)

    add("branch-reg", "reghead", level=0)
    add("branch-cls", "clshead", level=0)
    add("branch-pose", None, pose="tf32", head=None)
    add("branch-reg-opt", "reghead")
    add("branch-cls-opt", "clshead")
    add("branch-norm", "normhead")
    add("branch-float", None, head="head")
    return result


def policies(name):
    if name not in profiles():
        raise ValueError("검출 분기 실험의 프로필이 필요합니다.")
    main = dict(batch=4, prefetch=False, queue=1, overload_wait_ms=0, two_stage=False, admission_ms=0)
    yield "split", dict(main, two_stage=True)
    if name in ("branch-reg", "branch-cls", "branch-pose", "branch-reg-opt"):
        yield "main", main


class Factory(trt_pipeline.Engines):
    def prepare(self, name):
        return self.prepare_parts(profiles()[name])
