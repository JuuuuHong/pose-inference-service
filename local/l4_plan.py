"""L4에서 실행할 순서와 로컬 채점기가 공유하는 측정 조건."""
from itertools import product


SIZES = (1, 2, 3, 4, 8)
SCREEN_N = 24
COUNT = 1000
CONTROL = "direct"
ADAPTIVE = "adaptive8"
ADAPTIVE_CHECKS = (1, 2, 3, 4)
ORT = ("cuda", "trt-fp16", "cuda-fixed", "trt-fp16-fixed")
RANKED = ("cuda-ranked", "trt-fp16-ranked")
ALL_ORT = ORT + RANKED
SUITES = ("full", "dynamic", "fixed", "ranked")
ORT_BATCH = 4
SECONDS = 2
# 1·2단계의 저부하, 3단계 정상·한 대 이탈·복원, 4·5단계 대당 요청률.
# 각 구간은 독립적으로 시작한다. 실제 인스턴스 교체 시간은 측정할 수 없다.
RATES = (("low", 1), ("normal", 21), ("loss", 24), ("return", 21), ("high", 209), ("peak", 750))
TRANSITION = ((21, 10), (24, 10), (21, 10))


def offsets():
    """같은 순서를 유지하되 각 부하를 서로 다른 사진부터 시작한다."""
    # 연속 전환 660장을 뒷부분에, 앞의 네 부하 134장을 처음에 둔다.
    # 남는 206장을 고부하 두 구간의 앞쪽에 반씩 배정한다. 이후에는 원래 순서로 순환한다.
    # 모든 엔진·정책에 동일하며 결과·사진 내용에 의존하지 않는다.
    start = max(0, COUNT - sum(rate * seconds for rate, seconds in TRANSITION))
    result = {"transition": start}
    cursor = 0
    for key, rate in RATES:
        if key not in ("high", "peak"):
            result[key] = cursor % COUNT
            cursor += rate * SECONDS
    busy = [key for key, _ in RATES if key in ("high", "peak")]
    for i, key in enumerate(busy):
        result[key] = (cursor + i * max(0, start - cursor) // len(busy)) % COUNT
    return result


def variants():
    cases = {}
    for pixels, half, det, pose in product((False, True), repeat=4):
        if pose and not pixels:
            continue
        flags = dict(batch_pixels=pixels, preconvert_half=half, detector_graph=det, pose_graph=pose)
        name = "-".join(k for k, v in zip(("pixels", "half", "det", "pose"), flags.values()) if v)
        cases[name or CONTROL] = dict(profile="direct", precision="fp16", compile_features=False, **flags)
    cases["fp32"] = dict(cases[CONTROL], precision="fp32")
    return cases


def experiments(onnx, suite="full"):
    # 각 외부 엔진과 컴파일 실험은 독립된 프로세스에서 실행한다.
    if suite not in SUITES or suite != "full" and not onnx:
        raise ValueError("선택 측정은 ONNX를 포함한 패키지에서만 지원합니다.")
    if suite != "full":
        # 시작 전에 비교 범위를 고정한다. 일부 결과가 빠진 전체 측정을 선택 측정으로 바꾸지 않는다.
        engines = RANKED if suite == "ranked" else [n for n in ORT if n.endswith("-fixed") == (suite == "fixed")]
        return {ADAPTIVE: dict(rate_switch=True), **{n: dict(backend=n) for n in engines}}
    base = variants()
    cases = {name: dict(backend=name) for name in ORT} if onnx else {}
    cases[ADAPTIVE] = dict(rate_switch=True)
    cases.update({"compile-" + name: dict(base[name], compile_features=True)
                  for name in ("pixels-half", CONTROL, "pixels", "half")})
    return cases


def graph_sizes(maximum):
    return tuple(range(1, maximum + 1)) if maximum <= 6 else (1, 2, 3, 4, max(5, maximum // 2), maximum)


def policies(name, maximum):
    if name == ADAPTIVE:
        if maximum != 8:
            raise ValueError("접수 빈도 전환은 최대 8장으로만 측정합니다.")
        yield dict(rate_switch=True, batch=8, prefetch=False, queue=0, overload_wait_ms=35)
        return
    # 작은 큐와 추가 대기 한 배치를 같은 표본과 발송률로 비교한다.
    if name in ALL_ORT:
        if maximum != ORT_BATCH:
            raise ValueError("ONNX 서버는 검증한 최대 배치만 사용할 수 있습니다.")
        config = dict(backend=name)
    else:
        config = variants()[name]
    for prefetch in ((False,) if name in ALL_ORT else (False, True)):
        for queue, delay in ((1, 0), (0, 35)):
            yield dict(**config, batch=maximum, prefetch=prefetch, queue=queue,
                       overload_wait_ms=delay)
    if name in ALL_ORT:
        yield dict(**config, batch=maximum, prefetch=False, queue=1, overload_wait_ms=0, two_stage=True)


def tasks(name, maximum):
    starts = offsets()
    tag = f"final-{name}-b{maximum}"
    yield tag, dict(kind="validation", name=name, batch=maximum, n=COUNT)
    for policy in policies(name, maximum):
        suffix = f"p{int(policy['prefetch'])}-q{policy['queue']}"
        if policy.get("two_stage"):
            suffix += "-split"
        for stage, rps in RATES:
            yield f"http-{name}-b{maximum}-{suffix}-{stage}", dict(
                kind="http", name=name, batch=maximum, policy=policy, stage=stage,
                rps=rps, seconds=SECONDS, offset=starts[stage])
    if name in ALL_ORT or name == ADAPTIVE:
        # 모든 대기 정책에서 장애 전후에 같은 배처를 계속 사용해 검사한다.
        for policy in policies(name, maximum):
            suffix = "-split" if policy.get("two_stage") else ""
            yield f"transition-{name}-q{policy['queue']}{suffix}", dict(
                kind="transition", name=name, batch=maximum, offset=starts["transition"], policy=policy)
    elif maximum == 4 and name != CONTROL:
        yield f"transition-{name}", dict(kind="transition", name=name, batch=maximum, offset=starts["transition"],
                                         policy=list(policies(name, maximum))[-1])


def screening(name):
    sizes = SIZES if name in variants() else (1, 2, 3, 4)
    if name == ADAPTIVE:
        sizes = tuple(range(1, 9))
    for size in sizes:
        yield f"screen-{name}-b{size}", dict(kind="screen", name=name, batch=size, n=SCREEN_N)


def isolated_tasks(name):
    # 예열과 엔진 빌드는 1회만 수행한다. 재개할 때도 전체 목록 기준으로 누락을 확인한다.
    yield from screening(name)
    if name in ALL_ORT:
        yield from tasks(name, ORT_BATCH)
    elif name == ADAPTIVE:
        # 저부하 FP32 두 크기와 중간 부하에서 빈번한 FP16 3·4장 배치를 전체 검증한다.
        for size in ADAPTIVE_CHECKS:
            yield f"final-{name}-b{size}", dict(kind="validation", name=name, batch=size, n=COUNT,
                                                low_load=size <= 2)
        yield from tasks(name, 8)


def shortlist(results):
    # 원격에는 정답이 없다. 같은 사진을 처리한 시간으로만 다음 검사 대상을 추린다.
    # 정답률과 최종 선택은 원본 정답을 보유한 로컬에서만 계산한다.
    candidates = []
    for name in variants():
        if name == "fp32":
            continue
        samples = [results.get(key) for key, _ in screening(name)]
        if all(samples):
            candidates.append((sum(samples), name))
    others = [(total, name) for total, name in candidates if name != CONTROL]
    if not others:
        return []
    # 4장에서는 대조군과 가장 빠른 변경안을 비교한다. 나머지는 대조군도 선발 대상이다.
    fastest = min(candidates)[1]
    return [(min(others)[1], 4), (fastest, 3), (fastest, 8)]


def describe(onnx, suite="full"):
    checks = experiments(onnx, suite)
    return dict(suite=suite, screening=list(variants()), sizes=SIZES, screen_images=SCREEN_N,
                control=[CONTROL, 4], finalist_batches=[4, 3, 8], photos_per_validation=COUNT,
                http_conditions_per_batch=len(list(policies("pixels", 4))), stages=RATES, transition=TRANSITION,
                seconds_per_stage=SECONDS, offsets=offsets(), diagnostics=[n for n in checks if n not in ALL_ORT],
                ort_servers={name: dict(batch=ORT_BATCH, checks=len(list(isolated_tasks(name))))
                             for name in checks if name in ALL_ORT})
