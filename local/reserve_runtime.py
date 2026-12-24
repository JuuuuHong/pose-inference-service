"""순간적인 요청 쏠림과 지속 과부하를 구분하고 필요한 한 배치만 가속한다."""
if __package__:
    from . import request_rate, surge_runtime
else:
    import request_rate
    import surge_runtime


TRT = surge_runtime.TRT
WINDOWS = ((11, .075), (24, .250))
# 별도 측정에서 각 정책의 엔진·예열 조건을 공유한다.
STRATEGIES = {"base": None, "guard": None, "reserve": 2, "tight": 3}
SOURCES = {"reserve-fast": "surge-fast", "reserve-head": "surge-head", "reserve-reg": "surge-reg"}


def profiles():
    source = surge_runtime.profiles()
    return {name: dict(source[key], service=name, windows=[list(w) for w in WINDOWS])
            for name, key in SOURCES.items()}


def policies(name):
    if name not in SOURCES:
        raise ValueError("준비된 전환 정책이 없습니다.")
    settings = dict(surge_runtime.policies(SOURCES[name]))["fill"]
    for label, limit in STRATEGIES.items():
        yield label, dict(settings, strategy=label, spare=limit)


def windows_for(strategy):
    if strategy not in STRATEGIES:
        raise ValueError("알 수 없는 대기열 규칙입니다.")
    return request_rate.Routes.windows if strategy == "base" else WINDOWS


class Routes(request_rate.Routes):
    def __init__(self, strategy, *, trace=False):
        self.windows = windows_for(strategy)
        self.trigger = min(c for c, _ in self.windows)
        self.spare = STRATEGIES[strategy]
        self.trace = trace
        super().__init__("normal", "busy")

    def reset(self):
        # 워커가 모두 멈춘 경계에서만 호출한다. 실제 서비스는 요청별 이력을 적재하지 않는다.
        super().reset()
        self.rescued = 0
        self.first_fast = None
        self.by_backlog = [0] * 13
        self.times = [] if self.trace else None
        self.choices = [] if self.trace else None

    def arrival(self, now):
        mode = super().arrival(now)
        if self.trace:
            # 도착 관측기는 하나의 이벤트 루프에서만 호출한다.
            self.times.append(now)
        return mode

    def _select(self, n, backlog):
        if n > 4 or backlog is not None and (type(backlog) is not int or not 0 <= backlog <= 12):
            raise ValueError("배치와 대기 수가 검증된 요청 용량을 벗어났습니다.")
        observed = self._counts["arrivals"]
        if backlog is not None:
            self.by_backlog[backlog] += 1
        mode = self._mode
        if (mode == "normal" and n == 4 and self.spare is not None
                and backlog is not None and backlog >= self.spare):
            # 이 선택으로 전체 접수 한도를 바꾸지 않는다. 관절 워커는 검출 시 선택을 이어받는다.
            self.rescued += 1
            mode = "busy"
        if mode == "busy" and self.first_fast is None:
            self.first_fast = observed
        if self.trace:
            self.choices.append([observed, n, backlog, mode])
        return mode

    def summary(self):
        return dict(rescued=self.rescued, first_fast=self.first_fast, by_backlog=self.by_backlog.copy())


class Engine(surge_runtime.Engine):
    track_backlog = True
    screen_signals = min(count for count, _ in WINDOWS)

    def __init__(self, normal, busy):
        super().__init__(normal, busy)
        self.configure("reserve", 8)

    def configure(self, strategy, wait_ms, *, trace=False):
        if type(trace) is not bool:
            raise ValueError("측정 원본 보존 여부를 확인하세요.")
        self.set_admission(wait_ms)
        with self._lock:
            self._require_idle()
            self.routes = Routes(strategy, trace=trace)
            self.trigger_count = self.routes.trigger
            self._clear()

    def _check_routes(self, routes, sizes):
        request_rate.verify(routes, "normal", "busy", arrivals=routes["arrivals"], sizes=sizes, repeated=0,
                            enter_count=self.trigger_count, relief=self.routes.rescued)

    def execution(self, sizes):
        result = super().execution(sizes)
        result["demand"] = self.routes.summary()
        return result


class Factory(surge_runtime.Factory):
    def prepare(self, name):
        return self.prepare_modes(profiles()[name], Engine)
