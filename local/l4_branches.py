"""검출 회귀 경로와 분류 경로를 나눠 검증하는 독립 L4 실행 계획."""
import sys

import branch_runtime as runtime
import l4_focus as focus
import l4_plan as plan
import l4_routed as routed
import l4_sweep as sweep
import l4_tensor as tensor


SUITE = "branches"
PRIMARY = ()
MAX_SECONDS = tensor.MAX_SECONDS
TF32_GROUPS = tuple(c["group"] for c in runtime.profiles().values() if runtime.tf32(c))
LIMITS = {cfg["group"]: (430 if len(list(runtime.policies(name))) == 2 else 350)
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
        raise ValueError("검출 분기 실험용 전체 측정 묶음이 필요합니다.")
    return dict(mode="rehearsal" if rehearsal else "L4", bundle=sweep.fingerprint(manifest), suite=SUITE,
                plan=sweep.fingerprint(dict(cases=configurations(), tasks=tasks(), limits=LIMITS, tf32=TF32_GROUPS)))


def model_setup(group, blobs, mock, info):
    return tensor.setup_experiment(group, blobs, mock, info, sys.modules[__name__])


measure = tensor.measure


if __name__ == "__main__":
    sys.exit(focus.main(sys.modules[__name__]))
