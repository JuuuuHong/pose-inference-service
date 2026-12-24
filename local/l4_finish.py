"""같은 JPEG로 두 모델의 정밀도와 부하·정확도 관계를 확인한다."""
import os
import sys

import finish_runtime as runtime_settings
import l4_focus as focus
import l4_plan as plan
import l4_refine as refine
import l4_sweep as sweep


SUITE = "finish"
PRIMARY = ()
TF32_GROUPS = ("allow-tf32",)
# 정밀도 대조군의 첫 기동과 처리량을 먼저 측정한다. 프로세스끼리 모델이나 캐시를 공유하지 않는다.
LIMITS = {"allow-tf32": 295, "trt-parts": 1120, "control": 275,
          "trt-ranked-zero": 260, "trt-levels-zero": 260}
GROUPS = {"tf": "allow-tf32", "control": "control", "ranked-zero": "trt-ranked-zero",
          "levels-zero": "trt-levels-zero"}
# 엔진 한 개에서 검출·관절 실행을 분리하면서 단계별 계산이 누락되지 않는지 대조한다.
SPLIT = ("float", "float-det", "tf", "control")
# 단독 고부하의 짧은 도착·종료 편향을 줄이고, 연속 30초 검사는 다른 실험과 동일하게 유지한다.
SECONDS = {"low": 4, "normal": 8, "loss": 8, "return": 8, "high": 10, "peak": 10}


def configurations():
    return {k: dict(v, group=GROUPS.get(k, "trt-parts")) for k, v in runtime_settings.profiles().items()}


def tests(name):
    config = configurations()[name]
    size = config["maximum"]
    base = dict(name=name, batch=size)
    yield f"final-{name}-b{size}", dict(base, kind="validation", n=plan.COUNT)
    main = dict(batch=size, prefetch=False, queue=1, overload_wait_ms=0, two_stage=False, admission_ms=0)
    settings = [("main", main)]
    if name in SPLIT:
        settings.append(("split", dict(main, two_stage=True)))
    # 저부하와 중간 부하의 독립 네 표본은 겹치지 않는다. 연속·고부하 구간에서 같은 사진도 매번 다시 계산한다.
    starts = {"low": 0, "normal": 4, "loss": 172, "return": 364,
              "high": 532, "peak": 766, "transition": plan.offsets()["transition"]}
    for suffix, policy in settings:
        for stage, rate in plan.RATES:
            yield f"http-{name}-{suffix}-{stage}", dict(
                base, kind="http", stage=stage, policy=policy, offset=starts[stage], rps=rate,
                seconds=SECONDS[stage])
        yield f"transition-{name}-{suffix}", dict(base, kind="transition", policy=policy,
                                                 offset=starts["transition"])


def tasks():
    return {k: t for name in configurations() for k, t in tests(name)}


def identity(manifest, rehearsal):
    if manifest.get("suite") != SUITE or manifest["onnx"] is not True or manifest["count"] != plan.COUNT:
        raise ValueError("정밀도와 전처리 검증용 패키지가 필요합니다.")
    return dict(mode="rehearsal" if rehearsal else "L4", bundle=sweep.fingerprint(manifest), suite=SUITE,
                plan=sweep.fingerprint(dict(cases=configurations(), tasks=tasks(), limits=LIMITS)))


def model_setup(group, blobs, mock, runtime):
    cases = {k: c for k, c in configurations().items() if c["group"] == group}
    if mock:
        return {name: (sweep.Rehearsal(), {}, {}) for name in cases}, len
    from fast_jpeg import decode_jpeg
    import onnxruntime as ort
    runtime.update(onnxruntime=ort.__version__, tf32_override=os.environ.get("NVIDIA_TF32_OVERRIDE"))
    if runtime["tf32_override"] != (None if group in TF32_GROUPS else "0"):
        raise RuntimeError("비교하려는 TF32 설정과 프로세스 설정이 일치하지 않습니다.")
    pool = None
    if "trt" in group:
        import tensorrt as trt
        runtime["tensorrt"] = trt.__version__
        if group == "trt-parts":
            from direct_trt import EnginePool
            pool = EnginePool(max_engines=6)
    maximum = max(c["maximum"] for c in cases.values())
    sample = [decode_jpeg(b) for b in blobs[:maximum]]
    return refine.Models(sample, pool, factory=runtime_settings.Factory, experiment=SUITE), decode_jpeg


def measure(model, config, graphs, decode, blobs, task, cuda, deadline):
    data, evidence = focus.measure(model, config, graphs, decode, blobs, task, cuda, deadline)
    if cuda is not None and config.get("workers", 1) > 1:
        evidence["stream"] = model.stream_info()
    return data, evidence


if __name__ == "__main__":
    sys.exit(focus.main(sys.modules[__name__]))
