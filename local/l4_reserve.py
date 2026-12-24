"""같은 3단계 요청 수를 무작위 간격으로 보내 일시적 혼잡 대응을 대조한다."""
import sys

import l4_dual as dual
import l4_focus as focus
import l4_plan as plan
import l4_routed as routed
import l4_surge as surge
import l4_sweep as sweep
import reserve_runtime as runtime


SUITE = "reserve"
PRIMARY = ()
MAX_SECONDS = dual.MAX_SECONDS
LIMITS = {runtime.TRT: MAX_SECONDS}
ARRIVAL_SEED = 947


def configurations():
    return runtime.profiles()


def tests(name):
    for key, task in routed.profile_tests(runtime, name):
        if task["kind"] == "transition":
            task = dict(task, arrival_seed=ARRIVAL_SEED)
        yield key, task


def tasks():
    return {k: v for name in configurations() for k, v in tests(name)}


def identity(manifest, rehearsal):
    if manifest.get("suite") != SUITE or manifest["onnx"] is not True or manifest["count"] != plan.COUNT:
        raise ValueError("요청 간격 실험용 묶음이 필요합니다.")
    return dict(mode="rehearsal" if rehearsal else "L4", suite=SUITE, bundle=sweep.fingerprint(manifest),
                plan=sweep.fingerprint(dict(cases=configurations(), tasks=tasks(), limits=LIMITS)))


def model_setup(group, blobs, mock, info):
    return dual.setup_experiment(group, blobs, mock, info, sys.modules[__name__])


def measure(model, config, graphs, decode, blobs, task, cuda, deadline):
    settings = dict(task.get("policy", {}))
    strategy = settings.pop("strategy", "guard")
    if settings.pop("spare", None) != runtime.STRATEGIES[strategy]:
        raise ValueError("임시 가속의 대기 요청 기준이 다릅니다.")
    if cuda is not None:
        model.configure(strategy, settings.get("busy_wait_ms"), trace=True)
    active = dict(task, policy=settings) if settings else task
    data, observed = surge.measure(model, config, graphs, decode, blobs, active, cuda, deadline)
    if cuda is not None:
        # 시각과 개수만 원본에 넣고 응답 좌표는 기존 로컬 채점기에서만 다룬다.
        data["arrivals"] = model.routes.times
        data["decisions"] = model.routes.choices
    return data, observed


if __name__ == "__main__":
    sys.exit(focus.main(sys.modules[__name__]))
