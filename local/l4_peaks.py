"""멀리 떨어진 관절 후보와 신뢰도를 근거로 일부 요청을 FP32 배치 1로 재검사한다."""
import os
import sys

import l4_focus as focus
import l4_plan as plan
import l4_sweep as sweep
import peak_policy


SUITE = "peaks"
USE_ONNX = False
PRIMARY = ("peak-spatial",)
LIMITS = {PRIMARY[0]: 1920}
BATCH = 4
SHORT = ("off", "balanced", "margin", "guard")
BUFFER = ("margin", "guard")
# 재검사 기준과 대기 공간 효과를 분리한다. 실제 클라이언트와 마찬가지로 각 요청에는 별도의 JPEG가 들어온다.
DURATION = dict(low=4, normal=8, loss=8, high=10, peak=10, **{"return": 8})
STARTS = dict(low=0, normal=4, loss=172, high=532, peak=766, **{"return": 364})


def configurations():
    return {"peak-" + rule: dict(rule=rule, group=PRIMARY[0], maximum=BATCH, retry=1,
                                 service="peak-" + rule) for rule in peak_policy.RULES}


def tests(name):
    config = configurations()[name]
    common = dict(name=name, batch=BATCH)
    yield f"final-{name}-b{BATCH}", dict(common, kind="validation", n=plan.COUNT)
    main = dict(batch=BATCH, prefetch=True, queue=1, overload_wait_ms=0, two_stage=False, admission_ms=0)
    options = [("main", main)]
    if config["rule"] in SHORT:
        options.append(("short", dict(main, queue=0, overload_wait_ms=8)))
    if config["rule"] in BUFFER:
        options.append(("buffer", dict(main, queue=3)))
    for suffix, policy in options:
        for stage, rate in plan.RATES:
            yield f"http-{name}-{suffix}-{stage}", dict(
                common, kind="http", stage=stage, policy=policy, rps=rate,
                seconds=DURATION[stage], offset=STARTS[stage])
        yield f"transition-{name}-{suffix}", dict(common, kind="transition", policy=policy,
                                                  offset=plan.offsets()["transition"])


def tasks():
    return {k: t for name in configurations() for k, t in tests(name)}


def identity(manifest, rehearsal):
    if manifest.get("suite") != SUITE or manifest["onnx"] is not False or manifest["count"] != plan.COUNT:
        raise ValueError("재검사 정책에 필요한 PyTorch 패키지가 아닙니다.")
    return dict(mode="rehearsal" if rehearsal else "L4", bundle=sweep.fingerprint(manifest), suite=SUITE,
                plan=sweep.fingerprint(dict(cases=configurations(), tasks=tasks(), limits=LIMITS)))


def model_setup(group, blobs, mock, runtime):
    if group not in PRIMARY:
        raise ValueError("올바르지 않은 재검사 실험 그룹입니다.")
    if mock:
        return {name: (sweep.Rehearsal(), {}, {}) for name in configurations()}, len
    runtime["tf32_override"] = os.environ.get("NVIDIA_TF32_OVERRIDE")
    if runtime["tf32_override"] != "0":
        raise RuntimeError("FP32 검증에는 TF32를 금지한 프로세스가 필요합니다.")
    import peak_runtime
    from model import decode_jpeg
    fast, reference, placement = peak_runtime.prepare()
    return {name: (peak_runtime.Engine(fast, reference, c["rule"]), {}, placement)
            for name, c in configurations().items()}, decode_jpeg


def measure(model, config, graphs, decode, blobs, task, cuda, deadline):
    direct = task["kind"] == "validation" and cuda is not None
    if not direct:
        return focus.measure(model, config, graphs, decode, blobs, task, cuda, deadline, trace_batches=True)
    with peak_policy.observe() as features:
        data, observed = focus.measure(model, config, graphs, decode, blobs, task, cuda, deadline)
    if len(features) != task["n"]:
        raise ValueError("전체 사진의 재검사 근거가 수집되지 않았습니다.")
    data["features"] = features
    return data, observed


if __name__ == "__main__":
    sys.exit(focus.main(sys.modules[__name__]))
