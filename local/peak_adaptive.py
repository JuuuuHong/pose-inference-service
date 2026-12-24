"""도착량에 따라 배치 단위로 봉우리 재검사 규칙을 고른다."""
if __package__:
    from . import peak_policy, peak_runtime, request_rate
else:
    import peak_policy
    import peak_runtime
    import request_rate


def _check_rules(normal, busy):
    if (normal not in peak_policy.ADAPTIVE_RULES or normal == "off"
            or busy not in ("off", "low") and not normal == busy == "axis"):
        raise ValueError("평상시와 혼잡 시에 사용할 봉우리 재검사 규칙을 확인하세요.")


def check_evidence(placement, execution, sizes, normal, busy="off", *, arrivals=0):
    """직접 검증은 도착 0건, HTTP 검증은 접수 전 집계한 모든 도착 건수와 대조한다."""
    _check_rules(normal, busy)
    sizes = tuple(sizes)
    peak_runtime.check_evidence(placement, execution, sizes, normal)
    request_rate.verify(execution.get("routes"), normal, busy, arrivals=arrivals,
                        sizes=sizes, repeated=execution["selected"])


class Engine(peak_runtime.Engine):
    """첫 추론과 재검사 모두 기존 단일 작업자의 그래프와 카운터를 그대로 사용한다."""

    def __init__(self, fast, reference, normal, busy="off"):
        _check_rules(normal, busy)
        self.normal, self.busy = normal, busy
        # 부모 생성자는 초기 그래프 재생 횟수를 기록하며 reset_counters를 호출한다.
        self.routes = request_rate.Routes(normal, busy)
        super().__init__(fast, reference, normal)

    def on_arrival(self, now):
        self.routes.arrival(now)

    def reset_counters(self):
        super().reset_counters()
        self.routes.reset()

    def _run(self, images, mark, prepared):
        # 부모의 배타 실행 구간에서만 규칙을 바꾼다. 도중에 온 요청은 다음 배치부터 반영한다.
        n = len(images)
        rule = self.routes.choose(n)
        try:
            if rule not in (self.normal, self.busy):
                raise ValueError("준비한 두 경로에 없는 재검사 규칙입니다.")
            before = self._counts["recomputed"]
            self.rule = rule
            result = super()._run(images, mark, prepared)
            self.routes.complete(n, self._counts["recomputed"] - before)
            return result
        except BaseException:
            self.routes.abort()
            raise
        finally:
            self.rule = self.normal

    def execution(self, sizes):
        data = super().execution(sizes)
        data["routes"] = self.routes.report()
        return data
