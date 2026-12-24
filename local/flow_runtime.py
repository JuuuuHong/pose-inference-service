"""검출과 관절 실행이 겹치는 정도를 비교할 때 사용할 TensorRT 설정."""
if __package__:
    from . import kernel_runtime, trt_pipeline
else:
    import kernel_runtime
    import trt_pipeline


def profiles():
    """한 후보 안에서는 모든 대기 정책이 같은 엔진·워밍업·출력 형식을 사용한다."""
    original = kernel_runtime.profiles()
    result = {}
    # 종전의 4장 대조군을 유지한다. 나머지 네 크기에서는 검출 헤드 정밀도와 빌더 설정을 고정한다.
    for label, size in (("four", 4), ("head", 4), ("pair", 2), ("wide", 8), ("large", 16)):
        name = "flow-" + label
        reference = label == "four"
        source = "search-one" if reference else "search-head"
        result[name] = dict(original[source], maximum=size, optimum=size, service="direct-trt-" + name,
                            optimization_level=1 if reference else 0)
    return result


SERVICES = {c["service"]: name for name, c in profiles().items()}
BUFFERED = ("flow-four", "flow-wide", "flow-large")


def policies(name):
    size = profiles()[name]["maximum"]
    main = dict(batch=size, prefetch=False, queue=1, overload_wait_ms=0, two_stage=False, admission_ms=0)
    split = dict(main, two_stage=True)
    # 포화 시에만 기다린다. 유휴 서버의 단독 요청은 모든 정책에서 즉시 시작한다.
    wait = {2: 8, 4: 8, 8: 14, 16: 20}[size]
    yield "main", main
    yield "split", split
    yield "wait", dict(split, overload_wait_ms=wait)
    if name in BUFFERED:
        yield "buffer", dict(split, queue=2)


class Factory(trt_pipeline.Engines):
    def prepare(self, name):
        return self.prepare_parts(profiles()[name])
