"""서버 단계별 대기와 모델 호출별 CPU 벽시계 시간을 원본 시료 없이 집계한다.

create_app(..., on_timing=obs.on_timing)과 obs.wrap(model, "model")을 함께 쓴다.
두 단계 실행은 detect_people에 "det", estimate_poses에 "pose"를 지정한다.
HTTP의 detector_wait는 inference_wait에 포함되며 response는 응답 생성까지다.
즉시 거절 경로에는 서버 콜백이 없으므로 전체 응답 수는 별도로 확인해야 한다.
"""
from math import isfinite
from threading import Lock
from time import perf_counter_ns


_HTTP = ("admission", "read", "decode", "det_prepare", "queue", "detector_wait", "inference_wait", "response")
_MARKS = frozenset(("det_prepare", "det_forward", "pick_boxes", "pose_prepare", "pose_forward", "coordinates",
                    "confidence_select", "retry_forward"))
_NS_PER_MS = 1_000_000


class _Distribution:
    """상위 8비트로 구간을 나눈다. 분위수는 최근접 순위 값의 상한이며 상대 오차는 1/128 미만이다."""

    def __init__(self):
        self.count = self.total = self.maximum = 0
        self.bins = {}

    def add(self, ns):
        # 전체 측정 건수에 비례해 메모리가 늘어나지 않도록 구간별 빈도만 더한다.
        step = 1 << max(0, ns.bit_length() - 8)
        upper = ((ns + step - 1) // step) * step
        self.bins[upper] = self.bins.get(upper, 0) + 1
        self.count += 1
        self.total += ns
        self.maximum = max(ns, self.maximum)

    def summary(self):
        row = dict(count=self.count, sum_ms=self.total / _NS_PER_MS,
                   mean_ms=self.total / self.count / _NS_PER_MS, max_ms=self.maximum / _NS_PER_MS)
        cumulative = 0
        for upper, count in sorted(self.bins.items()):
            cumulative += count
            for pct in (50, 95, 99):
                key = f"p{pct}_ms"
                if key not in row and cumulative * 100 >= pct * self.count:
                    row[key] = min(upper, self.maximum) / _NS_PER_MS
            if "p99_ms" in row:
                break
        return row


class _Group:
    def __init__(self):
        self.count = self.failed = 0
        self.operations = {}

    def record(self, timings):
        self.count += 1
        for key, value in timings:
            if key not in self.operations:
                self.operations[key] = _Distribution()
            self.operations[key].add(value)

    def summary(self):
        return dict(count=self.count, operations={k: v.summary() for k, v in self.operations.items()})


class Observer:
    """측정 구간마다 새로 만든다. 집계 중에만 잠그고 검출과 관절 실행은 독립적으로 둔다."""

    def __init__(self):
        self._lock = Lock()
        self._http = {}
        self._model = {}

    def on_timing(self, status, timings):
        """서버가 실제 통지한 항목만 상태 코드별로 센다. 누락한 단계를 0으로 채우지 않는다."""
        if not isinstance(status, int) or not 100 <= status <= 599 or not isinstance(timings, dict):
            raise ValueError("서버의 HTTP 상태 코드와 단계별 시간이 필요합니다.")
        values = []
        for name in _HTTP:
            if name in timings:
                ms = timings[name]
                if type(ms) not in (float, int) or not isfinite(ms) or ms < 0:
                    raise ValueError("서버 처리 시간은 0 이상의 유한한 밀리초 값이어야 합니다.")
                values.append((name, round(ms * _NS_PER_MS)))
        code = str(int(status))
        with self._lock:
            if code not in self._http:
                self._http[code] = _Group()
            self._http[code].record(values)

    def wrap(self, operation, stage):
        """단계별로 입력 배치 크기와 호출 시간을 집계하고 원래 결과나 예외를 그대로 전달한다."""
        if not callable(operation) or type(stage) is not str or stage not in ("model", "det", "pose"):
            raise ValueError("추론 함수와 model·det·pose 단계 중 하나를 지정하세요.")

        def forward(inputs):
            size = len(inputs)
            if not 1 <= size <= 32:
                raise ValueError("실제 배치는 1~32장이어야 합니다.")
            intervals = []

            def mark(name):
                nonlocal last
                now = perf_counter_ns()
                # 임의의 문자열이나 요청 식별자가 집계 키로 남지 않게 한다.
                key = name if type(name) is str and name in _MARKS else "other"
                intervals.append((key, now - last))
                last = now

            failed = True
            start = last = perf_counter_ns()
            try:
                result = operation(inputs, mark)
                failed = False
                return result
            finally:
                end = perf_counter_ns()
                # 호출 자체는 한 번 센다. 반복된 retry_forward는 실행한 횟수만큼 기록한다.
                intervals.extend((("tail", end - last), ("total", end - start)))
                with self._lock:
                    groups = self._model.setdefault(stage, {})
                    if size not in groups:
                        groups[size] = _Group()
                    group = groups[size]
                    group.failed += int(failed)
                    group.record(intervals)

        return forward

    def summary(self):
        """밀리초 단위 집계의 독립된 사본을 반환한다. 실패한 호출과 그 입력 장수도 포함한다."""
        with self._lock:
            http = {code: group.summary() for code, group in self._http.items()}
            model = {stage: {str(n): dict(group.summary(), images=n * group.count, failed=group.failed)
                             for n, group in groups.items()} for stage, groups in self._model.items()}
        return dict(http=http, model=model)
