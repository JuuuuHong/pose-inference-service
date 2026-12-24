"""고정한 원래 모델로 L4에서 전송·배치·정밀도·재추론을 분리 비교한다."""
from pathlib import Path
import gc
import sys
import time

import l4_focus as focus
import l4_plan as plan
import l4_sweep as sweep
from trt_pipeline import Engines, Reference, captures, profiles


SUITE = "refine"
PRIMARY = ()
# 그룹별 시간 상한 안에서도 전체 실행 시한이 우선한다.
LIMITS = {"trt-retry": 820, "trt-wide": 350, "trt-scope": 520, "trt-large": 240}
ROOT = Path(__file__).resolve().parent


def configurations():
    cases = profiles()
    groups = {"trt-retry": ("plain", "pinned", "graphs", "cautious", "weak", "strict", "paired"),
              "trt-wide": ("wide", "wide-retry"), "trt-scope": ("scoped", "scoped-retry", "head"),
              "trt-large": ("large",)}
    for group, names in groups.items():
        for name in names:
            cases[name].update(group=group, split=name not in ("plain", "pinned", "strict", "paired", "weak"),
                               fast=name in ("graphs", "wide", "large"))
    return cases


def tests(name):
    c = configurations()[name]
    batch = c["maximum"]
    common = dict(name=name, batch=batch)
    yield f"final-{name}-b{batch}", dict(common, kind="validation", n=plan.COUNT)
    policy = dict(batch=batch, prefetch=False, queue=1, overload_wait_ms=0, two_stage=False, admission_ms=0)
    policies = [("main", policy)]
    if c["split"]:
        policies.append(("split", dict(policy, two_stage=True)))
    if c["fast"]:
        policies.append(("short", dict(policy, queue=0, overload_wait_ms=8)))
    starts = plan.offsets()
    for suffix, p in policies:
        for label, rate in plan.RATES:
            yield f"http-{name}-{suffix}-{label}", dict(
                common, kind="http", stage=label, policy=p, offset=starts[label], rps=rate, seconds=plan.SECONDS)
        yield f"transition-{name}-{suffix}", dict(
            common, kind="transition", offset=starts["transition"], policy=p)


def tasks():
    return {k: t for name in configurations() for k, t in tests(name)}


def identity(manifest, rehearsal):
    if manifest.get("suite") != SUITE or manifest["onnx"] is not True or manifest["count"] != plan.COUNT:
        raise ValueError("재추론과 배치 검증용 패키지가 필요합니다.")
    return dict(mode="rehearsal" if rehearsal else "L4", bundle=sweep.fingerprint(manifest), suite=SUITE,
                plan=sweep.fingerprint(dict(cases=configurations(), tasks=tasks(), limits=LIMITS)))


class Models:
    """같은 비교 항목의 HTTP 검사에서만 실행 문맥을 유지한다."""

    def __init__(self, sample, pool, *, factory=Engines, experiment="refine"):
        cache = ROOT / "out" / (experiment + "-engines")
        cache.mkdir(exist_ok=True, mode=0o700)
        self.builder = factory(sample, pool=pool, cache=cache)
        self.current = self.name = None

    def __getitem__(self, name):
        if self.name == name:
            return self.current
        import torch
        if self.current is not None and callable(close := getattr(self.current[0], "close", None)):
            close()
        self.current = self.name = None
        gc.collect()
        torch.cuda.empty_cache()
        start = time.monotonic()
        print("엔진 준비", name, flush=True)
        model, placement = self.builder.prepare(name)
        self.build_time = round(time.monotonic() - start, 3)
        self.current, self.name = (model, {}, placement), name
        print("엔진 예열 완료", name, self.build_time, flush=True)
        return self.current


def model_setup(group, blobs, mock, runtime):
    cases = {n: c for n, c in configurations().items() if c["group"] == group}
    if mock:
        return {name: (sweep.Rehearsal(), {}, {}) for name in cases}, len
    from direct_trt import EnginePool
    from fast_jpeg import decode_jpeg
    import onnxruntime as ort
    import tensorrt as trt
    runtime.update(onnxruntime=ort.__version__, tensorrt=trt.__version__)
    maximum = max(c["maximum"] for c in cases.values())
    sample = [decode_jpeg(b) for b in blobs[:maximum]]
    return Models(sample, EnginePool(max_engines=6)), decode_jpeg


measure = focus.measure


if __name__ == "__main__":
    sys.exit(focus.main(sys.modules[__name__]))
