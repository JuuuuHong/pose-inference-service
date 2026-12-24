"""현재 배치의 봉우리 신호로 한 장씩 FP32 재추론하고 두 경로의 실행 수를 대조한다."""
from collections import Counter
from contextlib import contextmanager
from threading import Lock

if __package__:
    from . import peak_policy
else:
    import peak_policy


_BATCHES = {"fp16": (1, 2, 3, 4), "fp32": (1,)}
_STAGES = ("det", "pose")
# 여러 규칙이 같은 프로세스의 모델과 고정 출력 버퍼를 공유한다.
_WORKER = Lock()


@contextmanager
def _exclusive():
    if not _WORKER.acquire(blocking=False):
        raise RuntimeError("두 정밀도의 그래프를 한 작업자에서 순서대로 호출하세요.")
    try:
        yield
    finally:
        _WORKER.release()


def _require_graph(*args, **kwargs):
    raise RuntimeError("캡처한 장치·스트림·배치로만 추론할 수 있습니다.")


def _snapshot(models):
    counts = {}
    for precision, model in models.items():
        sizes = _BATCHES[precision]
        for stage in _STAGES:
            graph = getattr(model, stage + "_graph")
            if (graph is None or graph.allowed_batches != sizes or graph.captured_batches != sizes
                    or graph.failed_batches or set(graph.replays) != set(sizes)
                    or any(type(k) is not int or type(v) is not int or v < 1
                           for k, v in graph.replays.items())):
                raise RuntimeError(f"{precision} {stage} 그래프의 캡처 또는 초기 재생이 누락됐습니다.")
            counts[precision + "-" + stage] = {str(k): v for k, v in graph.replays.items()}
    return counts


def _placement(models):
    result = {}
    for precision, model in models.items():
        result[precision] = dict(
            direct=model.direct, half=model.half, batch_pixels=model.batch_pixels, folded=model.folded,
            converted_bytes=model.half_stats["saved_bytes"] if model.half_stats is not None else 0,
            signals=list(peak_policy.SIGNALS) if callable(getattr(model.pose_graph, "collect", None)) else [],
            captured_batches={s: list(getattr(model, s + "_graph").captured_batches) for s in _STAGES})
    _check_placement(result)
    return result


def _check_placement(placement):
    if not isinstance(placement, dict) or set(placement) != set(_BATCHES):
        raise ValueError("두 정밀도의 배치 기록이 필요합니다.")
    for precision, sizes in _BATCHES.items():
        fast = precision == "fp16"
        row = placement[precision]
        if (not isinstance(row, dict) or row.get("direct") is not True or row.get("half") is not fast
                or row.get("batch_pixels") is not True or type(row.get("folded")) is not int or row["folded"] < 1
                or type(row.get("converted_bytes")) is not int
                or (row["converted_bytes"] < 1 if fast else row["converted_bytes"] != 0)
                or row.get("signals") != (list(peak_policy.SIGNALS) if fast else [])
                or row.get("captured_batches") != {s: list(sizes) for s in _STAGES}
                or any(type(n) is not int for group in row["captured_batches"].values() for n in group)):
            raise ValueError(f"{precision} 정밀도, 봉우리 통계 또는 그래프 준비 조건이 다릅니다.")


def prepare():
    """전용 프로세스에서 워밍업 전에 FP16 그래프에만 추가 통계를 설치한다."""
    from model import Model
    if __package__:
        from . import peak_graph
    else:
        import peak_graph

    with _exclusive():
        models = {}
        for precision, sizes in _BATCHES.items():
            model = Model("cuda:0", precision, "direct", batch_pixels=True, graph_batches=sizes,
                          pose_graph_batches=sizes, preconvert_half=precision == "fp16")
            if precision == "fp16":
                peak_graph.install(model)
            model.warmup(sizes)
            models[precision] = model
        _snapshot(models)
        placement = _placement(models)
        for model in models.values():
            # 캡처 실패나 스트림 변경을 일반 추론으로 대체하면 비교 대상이 바뀐다.
            model.det_graph.forward = model.pose_graph.forward = _require_graph
        return models["fp16"], models["fp32"], placement


def _check_execution(data, sizes, rule):
    if (not sizes or any(type(n) is not int or n not in _BATCHES["fp16"] for n in sizes)
            or not isinstance(data, dict) or rule not in peak_policy.ADAPTIVE_RULES or data.get("rule") != rule):
        raise ValueError("측정 배치 또는 재추론 규칙이 다릅니다.")
    if (any(type(data.get(k)) is not int for k in ("images", "completed", "selected", "recomputed", "failures"))
            or data["images"] != sum(sizes) or data["completed"] != data["images"] or data["failures"] != 0
            or not 0 <= data["selected"] <= data["images"] or data["selected"] != data["recomputed"]
            or rule == "off" and data["selected"] != 0):
        raise ValueError("입력 수, 처리 결과 또는 FP32 재추론 건수가 다릅니다.")
    counts = Counter(sizes)
    fast = {str(k): counts[k] for k in _BATCHES["fp16"]}
    retry = {"1": data["selected"]}
    expected = {p + "-" + s: fast if p == "fp16" else retry for p in _BATCHES for s in _STAGES}
    if (data.get("batches") != {k: n for k, n in fast.items() if n} or data.get("graph_replays") != expected
            or any(type(n) is not int for stage in (data["batches"], *data["graph_replays"].values())
                   for n in stage.values())):
        raise ValueError("두 정밀도의 검출·관절 그래프 실행 수가 일치하지 않습니다.")


def check_evidence(placement, execution, sizes, rule):
    """GPU 및 수치 연산 패키지가 없는 호스트에서도 실행 증거를 대조한다."""
    _check_placement(placement)
    _check_execution(execution, tuple(sizes), rule)


class Engine:
    """모델과 합계만 유지한다. 각 호출의 재검사에는 해당 요청의 원본 사진만 사용한다."""

    batch_pixels = True

    def __init__(self, fast, reference, rule):
        if __package__:
            from . import precision_fallback
        else:
            import precision_fallback
        if rule not in peak_policy.ADAPTIVE_RULES:
            raise ValueError("알 수 없는 재추론 규칙입니다.")
        precision_fallback._check_models(fast, reference)
        self._ops = precision_fallback
        self._models = dict(fp16=fast, fp32=reference)
        self.rule = rule
        self.reset_counters()

    def reset_counters(self):
        with _exclusive():
            self._initial = _snapshot(self._models)
            self._batches = Counter()
            self._counts = dict(images=0, completed=0, selected=0, recomputed=0, failures=0)

    def execution(self, sizes):
        with _exclusive():
            replays = _snapshot(self._models)
            for stage, group in replays.items():
                for size in group:
                    group[size] -= self._initial[stage][size]
            data = dict(rule=self.rule, batches=dict(self._batches), graph_replays=replays, **self._counts)
            _check_execution(data, tuple(sizes), self.rule)
            return data

    def __call__(self, images, mark=None, *, prepared=None):
        with _exclusive():
            try:
                return self._run(images, mark, prepared)
            except BaseException:
                self._counts["failures"] += 1
                raise

    def _run(self, images, mark, prepared):
        import numpy as np
        self._ops._check_batch(images, prepared)
        n = len(images)
        if n not in _BATCHES["fp16"]:
            raise ValueError("첫 추론은 캡처된 1~4장 배치가 필요합니다.")
        self._counts["images"] += n
        fast, reference = self._models["fp16"], self._models["fp32"]
        boxes, detections = self._ops._detect(fast, images, mark, prepared=prepared, observe=True)
        with fast.pose_graph.collect() as signals:
            output, scores = self._ops._pose(fast, images, boxes, mark, observe=True)
        # 대조군도 같은 신호를 산출해야 선택 정책의 차이만 비교할 수 있다.
        mask = peak_policy.select(self.rule, scores, detections, signals)
        if (not isinstance(mask, np.ndarray) or mask.shape != (n,) or mask.dtype != np.bool_
                or self.rule == "off" and mask.any()):
            raise ValueError("재검사 대상은 입력별 참·거짓 값이어야 합니다.")
        selected = np.flatnonzero(mask).tolist()
        self._counts["selected"] += len(selected)
        if mark:
            mark("confidence_select")
        retry_mark = (lambda name: mark("retry_" + name)) if mark else None
        for index in selected:
            # 첫 검출에 소비한 준비 버퍼와 상자를 재사용하지 않는다.
            current = [images[index]]
            precise, _ = self._ops._detect(reference, current, retry_mark)
            result, _ = self._ops._pose(reference, current, precise, retry_mark)
            output[index] = result[0]
            self._counts["recomputed"] += 1
        self._counts["completed"] += len(output)
        self._batches[str(n)] += 1
        return output
