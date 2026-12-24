"""동일한 TensorRT 엔진에서 관절 입력 생성만 OpenCV·CUDA·Triton으로 교체한다."""
if __package__:
    from . import flow_runtime, kernel_runtime, trt_pipeline
else:
    import flow_runtime
    import kernel_runtime
    import trt_pipeline


MODES = ("opencv", "triton", "torch")
PRECISIONS = {"fast": "search-one", "float": "search-float"}


def profiles():
    configs = kernel_runtime.profiles()
    result = {}
    for label, reference in PRECISIONS.items():
        for mode in MODES:
            name = "warp-" + label + "-" + mode
            result[name] = dict(configs[reference], service=name, group="trt-" + name, warp=mode)
    return result


def policies(name):
    if name not in profiles():
        raise ValueError("검사 계획에 없는 관절 입력 경로입니다.")
    for suffix, policy in flow_runtime.policies("flow-four"):
        if suffix in ("wait", "split"):
            yield suffix, policy


class Factory(trt_pipeline.Engines):
    def prepare(self, name):
        import torch
        config = profiles()[name]
        # 장치에 만든 엔진·실행 문맥·그래프를 그대로 쓴다. 검출과 관절을 연결하는 래퍼만 교체한다.
        base, placement = self.prepare_parts(config)
        if config["warp"] == "opencv":
            return base, placement
        if __package__:
            from . import gpu_pose
        else:
            import gpu_pose
        fast = gpu_pose.prepare(base.fast.model, config["maximum"], backend=config["warp"])
        del base
        model = self.combine(config, fast, None)
        sizes = tuple(range(1, config["maximum"] + 1))
        model.reset_counters()
        for n in sizes:
            if len(model(self.sample[:n])) != n:
                raise RuntimeError("장치 관절 입력 예열에 실패했습니다.")
        model.execution(sizes)
        model.reset_counters()
        torch.cuda.synchronize()
        return model, dict(placement, input=fast.feed_info())
