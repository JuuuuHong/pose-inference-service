"""동일한 원형 모델에서 TensorRT의 커널 탐색 수준과 최적화 배치를 바꾼다."""
if __package__:
    from . import trt_pipeline
else:
    import trt_pipeline


def profiles():
    base = trt_pipeline.profiles()
    settings = {}

    def add(name, level, *, size=4, target="scoped", optimum=None):
        settings[name] = dict(base[target], maximum=size, optimum=optimum or size,
                              optimization_level=level, service="direct-trt-" + name)

    # 같은 정밀도를 유지한 채 탐색 비용과 실행 속도를 비교한다.
    add("search-one", 1)
    add("search-two", 2)
    add("search-wide", 1, size=8)
    add("search-small", 1, optimum=1)
    add("search-head", 1, target="head")
    add("search-float", 1, target="graphs")
    settings["search-float"].update(det_precision="fp32", pose_precision="fp32")
    add("search-stem", 1)
    settings["search-stem"].update(det_scope="stemlogits")
    add("search-three", 3)
    return settings


SERVICES = {c["service"]: name for name, c in profiles().items()}


class Factory(trt_pipeline.Engines):
    def prepare(self, name):
        return self.prepare_parts(profiles()[name])
