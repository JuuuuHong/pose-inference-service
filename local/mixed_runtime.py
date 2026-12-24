"""입력부와 출력부 정밀도의 영향을 분리하는 서버·측정 공용 TensorRT 설정."""
if __package__:
    from . import trt_pipeline
else:
    import trt_pipeline


def profiles():
    # 비교의 출발점은 검출 헤드와 관절 후반부에만 FP32를 사용하는 배치 4 설정이다.
    baseline = trt_pipeline.profiles()["head"]
    result = {}
    for name, det, pose in (
        ("stem-det", "stemhead", "dense"),
        ("norm-det", "normhead", "dense"),
        ("stem-both", "stemhead", "stemdense"),
        ("norm-both", "normhead", "normdense"),
        ("stem-accurate", "stemhead", "stemhead"),
    ):
        result[name] = dict(baseline, det_scope=det, pose_scope=pose)
    # 선택 재추론은 같은 첫 번째 엔진의 결과와 비교한다. 이미 디코딩한 입력만 사용한다.
    result["stem-retry"] = dict(result["stem-accurate"], rule="cautious", retry=2)
    return {n: dict(c, service="direct-trt-" + n) for n, c in result.items()}


SERVICES = {c["service"]: name for name, c in profiles().items()}


class Factory(trt_pipeline.Engines):
    def prepare(self, name):
        return self.prepare_parts(profiles()[name])
