"""실측 도착률에 따른 재검사 기준과 실제 서비스 엔진 설정을 한 군데에서 관리한다."""
if __package__:
    from . import kernel_runtime, trt_pipeline
else:
    import kernel_runtime
    import trt_pipeline


TORCH = "adaptive-pose"
TRT = "trt-blend"


def profiles():
    """기본 설정은 평시와 혼잡 시를 각각 별도의 전수 표본으로 검사한다."""
    opt = kernel_runtime.profiles()
    cases = {}

    def add(name, rule, busy, engine=None, level=0, retry=1):
        if engine is None:
            options = dict(group=TORCH, maximum=4)
        else:
            options = dict(opt[engine], optimization_level=level, group=TRT, peak_features=True)
        options.update(rule=rule, busy=busy, retry=retry, service=name)
        cases[name] = options

    add("route-margin", "margin", "off")
    add("route-axis", "axis", "low")
    add("route-fixed", "axis", "axis")
    add("blend-head", "margin", "off", "search-head")
    add("blend-care", "guard", "low", "search-head")
    add("blend-strong", "broad", "low", "search-head", retry=2)
    add("blend-four", "margin", "off", "search-one")
    add("blend-wide", "guard", "low", "search-wide")
    add("blend-search", "margin", "low", "search-one", 1)
    return cases


def policies(name):
    c = profiles()[name]
    torch = c["group"] == TORCH
    ordinary = dict(batch=c["maximum"], prefetch=torch, queue=1, overload_wait_ms=0,
                    two_stage=False, admission_ms=0)
    if torch:
        if name == "route-margin":
            yield "main", ordinary
        # 여러 건이 한꺼번에 재검사될 때 평시 요청을 바로 거절하지 않도록 한다.
        yield "buffer", dict(ordinary, queue=3)
        return
    if name in ("blend-head", "blend-care"):
        yield "main", ordinary
    split = dict(ordinary, two_stage=True)
    yield "split", split
    if name in ("blend-head", "blend-care", "blend-wide"):
        yield "buffer", dict(split, queue=2)


class Factory(trt_pipeline.Engines):
    def prepare(self, name):
        c = profiles()[name]
        if c["group"] != TRT:
            raise ValueError("TensorRT로 실행할 수 있는 설정이 아닙니다.")
        # 서로 다른 후보 사이에 메모리의 엔진을 공유하지 않는다. 디스크 계획 적중만 따로 기록한다.
        if self.pool is not None:
            self.pool.clear()
        return self.prepare_parts(c)

    def combine(self, c, fast, reference):
        if __package__:
            from .blend_engine import Engine
        else:
            from blend_engine import Engine
        return Engine(fast, reference, c["rule"], c["busy"], c["retry"])
