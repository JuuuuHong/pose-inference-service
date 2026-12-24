"""평시에는 대기 공간을 남기고 급증하면 이미 접수한 작업을 유지하며 새 접수만 줄인다."""
if __package__:
    from . import branch_runtime, dual_engine, dual_runtime, kernel_runtime
else:
    import branch_runtime
    import dual_engine
    import dual_runtime
    import kernel_runtime


TRT = dual_runtime.TRT
BUSY = {"surge-fast": (kernel_runtime, "search-one"), "surge-head": (kernel_runtime, "search-head"),
        "surge-reg": (branch_runtime, "branch-reg-opt")}


def parts(name):
    return dict(normal=(kernel_runtime, "search-float"), busy=BUSY[name])


def profiles():
    return {name: dict(service=name, group=TRT, maximum=4,
                       **{mode: module.profiles()[key] for mode, (module, key) in parts(name).items()})
            for name in BUSY}


def policies(name):
    if name not in BUSY:
        raise ValueError("수요 전환 실험용 설정이 필요합니다.")
    base = dict(batch=4, prefetch=False, queue=1, overload_wait_ms=0, two_stage=True, admission_ms=0)
    yield "split", base
    yield "trim", dict(base, queue=2, busy_wait_ms=0)
    yield "fill", dict(base, queue=2, busy_wait_ms=8)


class Engine(dual_engine.Engine):
    # 실제 엔진은 전수 검사, 여러 HTTP 정책에 순차 사용한다. 진행 중에는 바꾸지 않는다.
    busy_wait_ms = None

    def set_admission(self, wait):
        if wait is not None and (type(wait) is not int or wait not in (0, 8)):
            raise ValueError("계획에서 선택한 대기 시간만 사용할 수 있습니다.")
        with self._lock:
            self._require_idle()
            self.busy_wait_ms = wait

    def _clear(self):
        super()._clear()
        self._arrived = dict(normal=0, busy=0)

    def on_arrival(self, now):
        with self._lock:
            mode = self.routes.arrival(now)
            self._arrived[mode] += 1
            if self.busy_wait_ms is not None:
                return (1, self.busy_wait_ms) if mode == "busy" else (2, 0)

    def execution(self, sizes):
        result = super().execution(sizes)
        with self._lock:
            if sum(self._arrived.values()) != result["routes"]["arrivals"]:
                raise RuntimeError("접수 기준별 요청 수와 전체 도착 수가 다릅니다.")
            if self.busy_wait_ms is not None:
                result["admission"] = dict(self._arrived, normal_queue=2, busy_queue=1,
                                           busy_wait_ms=self.busy_wait_ms)
        return result


class Factory(dual_runtime.Factory):
    def prepare(self, name):
        return self.prepare_modes(profiles()[name], Engine)
