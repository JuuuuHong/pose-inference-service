"""평시 FP32와 수요 급증 시의 별도 TensorRT 모델을 독립적으로 준비한다."""
if __package__:
    from . import kernel_runtime, mixed_runtime, trt_pipeline
else:
    import kernel_runtime
    import mixed_runtime
    import trt_pipeline


TRT = "trt-dual"
BUSY = {"dual-head": (trt_pipeline, "head"),
        "dual-scoped": (trt_pipeline, "scoped"),
        "dual-norm": (mixed_runtime, "norm-det")}


def parts(name):
    return dict(normal=(kernel_runtime, "search-float"), busy=BUSY[name])


def profiles():
    settings = {}
    for name in BUSY:
        sides = {mode: module.profiles()[key] for mode, (module, key) in parts(name).items()}
        if any(c["maximum"] != 4 or c["rule"] != "off" or not c["capture"] or not c["pinned"]
               for c in sides.values()):
            raise ValueError("독립 검출과 관절 추론은 같은 최대 배치와 사전 준비된 실행 경로를 요구합니다.")
        settings[name] = dict(group=TRT, service=name, maximum=4, **sides)
    return settings


def policies(name):
    main = dict(batch=profiles()[name]["maximum"], prefetch=False, queue=1, overload_wait_ms=0,
                two_stage=False, admission_ms=0)
    split = dict(main, two_stage=True)
    yield "split", split
    yield "buffer", dict(split, queue=2)
    if name != "dual-norm":
        yield "main", main
        yield "short", dict(main, queue=0, overload_wait_ms=8)


class Factory(trt_pipeline.Engines):
    def prepare(self, name):
        return self.prepare_modes(profiles()[name])

    def prepare_modes(self, config, engine=None):
        if __package__:
            from .direct_trt import EnginePool
            from .dual_engine import Engine
        else:
            from direct_trt import EnginePool
            from dual_engine import Engine
        models, placement = {}, {}
        for mode in ("normal", "busy"):
            # 프로세스 메모리의 실행 문맥과 버퍼는 두 경로가 공유하지 않는다.
            branch = trt_pipeline.Engines(self.sample, pool=EnginePool(max_engines=2),
                                          threads=self.threads, cache=self.cache)
            models[mode], placement[mode] = branch.prepare_parts(config[mode])
        return (engine or Engine)(**models), placement
