"""단일 TensorRT 모델의 커널 탐색 수준 및 고정·동적 배치 범위를 L4에서 비교한다."""
import sys

import l4_focus as focus
import l4_plan as plan
import l4_routed as routed
import l4_sweep as sweep
import l4_tensor as tensor
import tactic_runtime as runtime


SUITE = "tactics"
PRIMARY = ()
MAX_SECONDS = 2250
TF32_GROUPS = tuple(c["group"] for c in runtime.profiles().values() if runtime.tf32(c))
# 그룹마다 별도 프로세스로 빌드한다. 높은 수준의 커널 탐색에 준비 시간을 더 배정한다.
LIMITS = {cfg["group"]: {1: 280, 3: 470, 4: 750}[cfg["optimization_level"]]
          for cfg in runtime.profiles().values()}


def configurations():
    return runtime.profiles()


def tests(name):
    # 전수 검사 1건, 독립 부하 6건, 30초 연속 전환 1건이다. 별도 혼잡 엔진은 없다.
    for key, task in routed.profile_tests(runtime, name):
        if task["kind"] != "screen":
            yield key, task


def tasks():
    return {key: task for name in configurations() for key, task in tests(name)}


def identity(manifest, rehearsal):
    if (manifest.get("suite") != SUITE or manifest.get("onnx") is not True
            or type(manifest.get("count")) is not int or manifest["count"] != plan.COUNT):
        raise ValueError("탐색 수준·배치 범위 실험용 전체 측정 묶음이 필요합니다.")
    return dict(mode="rehearsal" if rehearsal else "L4", bundle=sweep.fingerprint(manifest), suite=SUITE,
                plan=sweep.fingerprint(dict(cases=configurations(), tasks=tasks(), limits=LIMITS, tf32=TF32_GROUPS)))


def model_setup(group, blobs, mock, info):
    return tensor.setup_experiment(group, blobs, mock, info, sys.modules[__name__])


measure = tensor.measure


if __name__ == "__main__":
    sys.exit(focus.main(sys.modules[__name__]))
