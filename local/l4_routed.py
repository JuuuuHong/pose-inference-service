"""실제 도착량에 따른 재검사 방식을 두 가지 직접 전수 검증과 HTTP 부하로 비교한다."""
import os
import sys

import l4_finish
import l4_focus as focus
import l4_plan as plan
import l4_refine as refine
import l4_sweep as sweep
import peak_policy
import request_rate
import routed_runtime as runtime


SUITE = "routed"
MAX_SECONDS = 2250
PRIMARY = (runtime.TORCH,)
LIMITS = {runtime.TORCH: 720, runtime.TRT: 1680}


def configurations():
    return runtime.profiles()


def tests(name):
    yield from profile_tests(runtime, name)


def profile_tests(settings, name):
    c = settings.profiles()[name]
    batch = c["maximum"]
    base = dict(name=name, batch=batch)
    yield f"final-{name}-b{batch}", dict(base, kind="validation", n=plan.COUNT)
    yield f"screen-{name}-b{batch}", dict(base, kind="screen", n=plan.COUNT)
    for suffix, policy in settings.policies(name):
        for _, task in l4_finish.tests("serial"):
            if task["kind"] == "validation":
                continue
            tag = name + "-" + suffix
            key = "http-" + tag + "-" + task["stage"] if task["kind"] == "http" else "transition-" + tag
            yield key, dict(task, **base, policy=policy)


def tasks():
    return {k: t for name in configurations() for k, t in tests(name)}


def identity(manifest, rehearsal):
    if manifest.get("suite") != SUITE or manifest["onnx"] is not True or manifest["count"] != plan.COUNT:
        raise ValueError("부하에 따른 정밀도 전환 실험 패키지가 필요합니다.")
    return dict(mode="rehearsal" if rehearsal else "L4", bundle=sweep.fingerprint(manifest), suite=SUITE,
                plan=sweep.fingerprint(dict(cases=configurations(), tasks=tasks(), limits=LIMITS)))


def model_setup(group, blobs, mock, info):
    cases = {k: t for k, t in configurations().items() if t["group"] == group}
    if not cases or group not in LIMITS:
        raise ValueError("지원하지 않는 실험 그룹입니다.")
    if mock:
        return {name: (sweep.Rehearsal(), {}, {}) for name in cases}, len
    info["tf32_override"] = os.environ.get("NVIDIA_TF32_OVERRIDE")
    if info["tf32_override"] != "0":
        raise RuntimeError("FP32 재검사에서는 TF32를 비활성화해야 합니다.")
    if group in PRIMARY:
        from model import decode_jpeg
        import peak_adaptive
        fast, ref, placement = peak_adaptive.peak_runtime.prepare()
        return {name: (peak_adaptive.Engine(fast, ref, c["rule"], c["busy"]), {}, placement)
                for name, c in cases.items()}, decode_jpeg
    import onnxruntime as ort
    import tensorrt as trt
    from direct_trt import EnginePool
    from fast_jpeg import decode_jpeg
    info.update(onnxruntime=ort.__version__, tensorrt=trt.__version__)
    maximum = max(c["maximum"] for c in cases.values())
    sample = [decode_jpeg(b) for b in blobs[:maximum]]
    # 일치하는 엔진 계획만 파일에서 재활용한다. 실행 문맥과 캡처는 새로 준비한다.
    return refine.Models(sample, EnginePool(max_engines=2), factory=runtime.Factory, experiment=SUITE), decode_jpeg


class Busy:
    """입력 1,000장의 혼잡 경로만 따로 검사한다. HTTP를 전송하지 않는 전수 검사다."""

    def __init__(self, model):
        self.model = model

    def reset_counters(self):
        self.model.reset_counters()
        # 관측기에 급증 신호만 한 번 준다. 보낸 요청 수와 정답률에는 포함하지 않는다.
        for _ in range(getattr(type(self.model), "screen_signals", request_rate.ENTER_COUNT)):
            self.model.on_arrival(0.)

    def __call__(self, images):
        return self.model(images)

    def execution(self, sizes):
        return self.model.execution(sizes)


def measure(model, config, graphs, decode, blobs, task, cuda, deadline):
    if task["kind"] == "screen" and cuda is not None:
        model = Busy(model)
    if task["kind"] != "validation" or cuda is None:
        return focus.measure(model, config, graphs, decode, blobs, task, cuda, deadline, trace_batches=True)
    with peak_policy.observe() as features:
        data, observed = focus.measure(model, config, graphs, decode, blobs, task, cuda, deadline)
    if len(features) != task["n"]:
        raise ValueError("재검사 기준 확인을 위한 신호가 누락됐습니다.")
    data["features"] = features
    return data, observed


if __name__ == "__main__":
    sys.exit(focus.main(sys.modules[__name__]))
