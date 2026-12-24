"""저부하 FP32와 포화 시 고속 추론을 유지하면서 접수 한도의 영향을 비교한다."""
import sys

import l4_dual as dual
import l4_focus as focus
import l4_plan as plan
import l4_routed as routed
import l4_sweep as sweep
import surge_runtime as runtime


SUITE = "surge"
MAX_SECONDS = dual.MAX_SECONDS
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
        raise ValueError("접수 한도 실험용 전체 묶음이 필요합니다.")
    return dict(mode="rehearsal" if rehearsal else "L4", bundle=sweep.fingerprint(manifest), suite=SUITE,
                plan=sweep.fingerprint(dict(cases=configurations(), tasks=tasks(), limits=LIMITS)))


def model_setup(group, blobs, mock, info):
    return dual.setup_experiment(group, blobs, mock, info, sys.modules[__name__])


def measure(model, config, graphs, decode, blobs, task, cuda, deadline):
    active = task
    policy = task.get("policy", {})
    if "busy_wait_ms" in policy:
        active = dict(task, policy={k: v for k, v in policy.items() if k != "busy_wait_ms"})
    if cuda is not None:
        model.set_admission(policy.get("busy_wait_ms"))
    return dual.measure(model, config, graphs, decode, blobs, active, cuda, deadline)


if __name__ == "__main__":
    sys.exit(focus.main(sys.modules[__name__]))
