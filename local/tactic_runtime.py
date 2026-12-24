"""기존 선택 정밀도와 고정 전송 버퍼에서 TensorRT 탐색 수준 및 배치 범위만 바꾼다."""
if __package__:
    from . import kernel_runtime, tensor_runtime, trt_pipeline
else:
    import kernel_runtime
    import tensor_runtime
    import trt_pipeline


tf32 = tensor_runtime.tf32


def profiles():
    base = kernel_runtime.profiles()
    settings = {}

    def add(name, size, level, reference="search-one"):
        # 기존 빌더의 최솟값은 1이다. 크기 1만 고정이고 나머지는 작은 배치도 허용한다.
        settings[name] = dict(base[reference], service=name, group="trt-" + name,
                              det_precision="fp16", pose_precision="fp16",
                              maximum=size, optimum=size, optimization_level=level)

    add("tactic-logits-b4-l3", 4, 3)
    add("tactic-logits-b2-l1", 2, 1)
    add("tactic-logits-b1-l1", 1, 1)
    add("tactic-logits-b4-l4", 4, 4)
    add("tactic-head-b4-l3", 4, 3, "search-head")
    return settings


def policies(name):
    candidates = profiles()
    if name not in candidates:
        raise ValueError("커널 탐색 계획에 없는 모델입니다.")
    size = candidates[name]["maximum"]
    wait = {4: 8, 2: 5, 1: 0}[size]
    yield "split", dict(batch=size, prefetch=False, queue=1, overload_wait_ms=wait,
                        two_stage=True, admission_ms=0)


class Factory(trt_pipeline.Engines):
    def prepare(self, name):
        return self.prepare_parts(profiles()[name])
