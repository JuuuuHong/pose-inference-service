"""실제 서버와 L4 대조군이 같은 검출·관절 정밀도와 배치 구성을 공유한다."""
if __package__:
    from . import trt_pipeline
else:
    import trt_pipeline


def profiles():
    # 이전 측정의 이름과 조건을 유지한다. 새 비교에는 먼저 입력과 전처리도 고정해 둔다.
    result = {}

    def add(name, det, pose, *, workers=1, level=0, maximum=4, rule="off"):
        base = trt_pipeline.profiles()["graphs"]
        result[name] = dict(base, maximum=maximum, optimum=maximum, det_precision=det, pose_precision=pose,
                            workers=workers, rule=rule, optimization_level=level,
                            service="direct-trt-" + name)

    add("float", "fp32", "fp32")
    add("float-det", "fp32", "fp16")
    add("float-head", "fp32", "fp16")
    result["float-head"]["pose_scope"] = "head"
    add("float-pose", "fp16", "fp32")
    # 같은 모델과 엔진에서 동점 처리 개선 후 전처리 동시 실행의 영향만 분리한다.
    add("serial", "fp16", "fp16")
    add("parallel", "fp16", "fp16", workers=2)
    # 공급자별로 선택·확인한 연산 설정이 다르므로 서비스 이름도 분리한다.
    for name, backend, tf32, level, optimum in (
            ("tf", "cuda-ranked", True, None, None),
            ("control", "cuda-ranked", False, None, None),
            ("ranked-zero", "trt-fp16-ranked", False, 0, 3),
            ("levels-zero", "trt-fp16-levels", False, 0, 4)):
        result[name] = dict(maximum=4, backend=backend, tf32=tf32, optimization_level=level, optimum=optimum,
                            capture=backend.endswith("-levels"), service="ort-" + name)
    return result


SERVICES = {case["service"]: name for name, case in profiles().items()}


class Factory:
    """엔진을 공유해도 서비스의 실행 문맥과 예열은 설정마다 새로 준비한다."""

    def __init__(self, sample, *, pool=None, cache=None, threads=2):
        self.direct = trt_pipeline.Engines(sample, pool=pool, cache=cache, threads=threads)
        self.sample, self.threads = sample, threads

    def prepare(self, name):
        config = profiles()[name]
        maximum = config["maximum"]
        if len(self.sample) < maximum:
            raise ValueError("워밍업 표본 수가 최대 배치보다 적습니다.")
        if "backend" in config:
            if __package__:
                from .onnx_bench import prepare
            else:
                from onnx_bench import prepare
            sizes = tuple(range(1, maximum + 1))
            model, placement = prepare(config["backend"], self.threads, sizes, self.sample,
                                       compact=True, packaged=True, use_tf32=config["tf32"],
                                       trt_builder_optimization_level=config["optimization_level"],
                                       trt_opt_batch=config["optimum"], capture_levels=config["capture"])
            model.output_bytes = dict(det=0, pose=0)
            return model, placement
        model, placement = self.direct.prepare_parts(config)
        if config["workers"] == 1:
            return model, placement
        if __package__:
            from .trt_stream import Streamed
        else:
            from trt_stream import Streamed
        model = Streamed(model, workers=config["workers"], pose_min=4)
        try:
            for n in range(1, maximum + 1):
                if len(model(self.sample[:n])) != n:
                    raise RuntimeError("병렬 전처리 결과 수를 확인하세요.")
            model.execution(range(1, maximum + 1))
            model.reset_counters()
            return model, placement
        except BaseException:
            model.close()
            raise
