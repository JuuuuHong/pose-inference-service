"""직접 TensorRT와 선택적 FP32 재추론의 실행 구성을 서버와 성능 검사에서 공유한다."""
from collections import Counter


def profiles():
    settings = {}

    def add(name, maximum=4, *, rule="off", retry=1, capture=True, det=None, pose=None, pinned=True):
        # 첫 요청 전 엔진 두 개를 새로 빌드한다. 기동 제한 안에서 비교할 수 있도록 전부 같은 레벨을 쓴다.
        settings[name] = dict(maximum=maximum, rule=rule, retry=retry, pinned=pinned, capture=capture,
                              det_scope=det, pose_scope=pose, optimum=maximum, optimization_level=0)

    add("plain", pinned=False, capture=False)
    add("pinned", capture=False)
    add("graphs")
    add("cautious", rule="cautious")
    add("weak", rule="weak")
    add("strict", rule="strict")
    add("paired", rule="cautious", retry=2)
    add("wide", 8)
    add("wide-retry", 8, rule="cautious", retry=2)
    add("scoped", det="logits", pose="dense")
    add("scoped-retry", det="logits", pose="dense", rule="cautious", retry=2)
    add("head", det="head", pose="dense")
    add("large", 16)
    return settings


def captures(config):
    maximum = config["maximum"]
    if not config["capture"]:
        return ()
    # 크기별 문맥을 모두 유지하지 않아도 부분 배치는 기존 동적 엔진이 그대로 처리한다.
    return tuple(sorted(set(range(1, min(maximum, 4) + 1)) | {n for n in (8, 16) if n <= maximum}))


class Reference:
    """FP32 재검사만 위한 별도 ONNX CUDA 엔진. 요청 간에 좌표나 입력을 보관하지 않는다."""
    precision = "fp32"

    def __init__(self, model):
        self.model = model
        self.reset_counters()

    def __call__(self, images):
        result = self.model(images)
        self.calls[len(images)] += 1
        return result

    def reset_counters(self):
        self.calls = Counter()
        self.model.fixed_detector.read_bytes = self.model.fixed_detector.dense_reads = 0
        self.model.output_bytes = dict(det=0, pose=0)

    def execution(self, sizes):
        sizes = list(sizes)
        detector = self.model.fixed_detector
        n = sum(sizes)
        if (self.calls != Counter(sizes) or not 0 <= detector.dense_reads <= n
                or detector.read_bytes != 36 * n + detector.dense_reads * 84 * 8400 * 4
                or self.model.output_bytes["pose"] != n * 133 * 3 * 4):
            raise RuntimeError("재추론 엔진 실행·전송 기록을 확인할 수 없습니다.")
        return dict(batches=dict(self.calls), images=n, detector_bytes=detector.read_bytes,
                    dense_images=detector.dense_reads, pose_bytes=self.model.output_bytes["pose"])


class Engines:
    """실험에서는 동일 조건 엔진을 재사용한다. 일반 서비스는 요청한 구성 하나만 만든다."""

    def __init__(self, sample, *, pool=None, cache=None, threads=2):
        self.sample, self.pool, self.cache, self.threads = sample, pool, cache, threads
        self.reference = self.ref_info = None

    def prepare(self, name):
        return self.prepare_parts(profiles()[name])

    def combine(self, c, fast, reference):
        if __package__:
            from .trt_precision import PrecisionFallback
        else:
            from trt_precision import PrecisionFallback
        return PrecisionFallback(fast, reference, rule=c["rule"], retry_batch=c["retry"])

    def prepare_parts(self, c):
        """검출기와 관절 모델에 서로 다른 연산 정밀도를 적용할 수 있다."""
        import torch
        if __package__:
            from .direct_trt import prepare
            from .fast_jpeg import PinnedInputs
        else:
            from direct_trt import prepare
            from fast_jpeg import PinnedInputs
        maximum = c["maximum"]
        if len(self.sample) < maximum:
            raise ValueError("최대 배치를 준비할 예열 사진이 부족합니다.")
        sizes = tuple(range(1, maximum + 1))
        overrides = {k: c[k] for k in ("det_precision", "pose_precision", "peak_features") if k in c}
        fast, info = prepare(self.sample, batches=sizes, capture_batches=captures(c),
                             optimum=c["optimum"], optimization_level=c["optimization_level"],
                             engine_pool=self.pool, cache_dir=self.cache, confidence=c["rule"] != "off",
                             det_scope=c["det_scope"], pose_scope=c["pose_scope"], **overrides)
        feed = None
        if c["pinned"]:
            fast = PinnedInputs(fast, maximum=maximum)
            feed = fast.feed_info()
        retry = c["rule"] != "off"
        reused = self.reference is not None and retry
        if retry and not reused:
            if __package__:
                from .onnx_bench import prepare as reference
            else:
                from onnx_bench import prepare as reference
            base, self.ref_info = reference("cuda-ranked", self.threads, (1, 2, 3, 4), self.sample,
                                            compact=True, packaged=True)
            self.reference = Reference(base)
        model = self.combine(c, fast, self.reference if retry else None)
        model.reset_counters()
        for size in sizes:
            if len(model(self.sample[:size])) != size:
                raise RuntimeError("예열 중 실행 결과 수가 일치하지 않습니다.")
        model.execution(sizes)
        model.reset_counters()
        torch.cuda.synchronize()
        placement = dict(fast=info, input=feed, reference=self.ref_info if retry else None,
                         reference_reused=reused)
        return model, placement
