"""서버가 실제로 받은 요청 간격을 보고 다음 배치의 재검사 규칙을 고른다."""
from collections import deque
import math
from threading import Lock


# 분할 검출이 다음 배치를 준비하는 동안에도 진행 중인 관절 배치의 기준은 고정한다.
ENTER_SECONDS = .2
LEAVE_SECONDS = .5
ENTER_COUNT = 10
LEAVE_COUNT = 16
MODES = ("normal", "busy")


class Routes:
    """입력 사진·결과·사용자 식별자는 보관하지 않는다. 규칙은 추론 스레드 하나가 고른다."""

    windows = ((ENTER_COUNT, ENTER_SECONDS),)

    def __init__(self, normal, busy):
        if not all(isinstance(x, str) and x for x in (normal, busy)):
            raise ValueError("평소와 포화 시의 처리 규칙이 모두 필요합니다.")
        self.rules = dict(normal=normal, busy=busy)
        self._lock = Lock()
        self._pending = None
        self.reset()

    def reset(self):
        with self._lock:
            if self._pending is not None:
                raise RuntimeError("처리 중인 배치가 남아 있습니다.")
            self._mode = "normal"
            self._last_burst = None
            self._arrivals = deque(maxlen=max(LEAVE_COUNT + 1, *(count for count, _ in self.windows)))
            self._counts = dict(arrivals=0, entered=0, left=0)
            self._modes = {s: dict(batches=0, images=0, repeated=0) for s in MODES}

    def arrival(self, now):
        # 접수 전에 호출한다. 이미 포화한 서버가 느리게 처리한 요청만 세면 수요를 과소평가한다.
        if type(now) not in (float, int) or not math.isfinite(now) or now < 0:
            raise ValueError("단조 시각이 필요합니다.")
        with self._lock:
            times = self._arrivals
            if times and now < times[-1]:
                raise ValueError("도착 시각이 과거로 돌아갔습니다.")
            times.append(now)
            self._counts["arrivals"] += 1
            recent = any(len(times) >= count and times[-count] > now - seconds
                         for count, seconds in self.windows)
            quiet = len(times) <= LEAVE_COUNT or times[-(LEAVE_COUNT + 1)] <= now - LEAVE_SECONDS
            if recent:
                self._last_burst = now
                if self._mode == "normal":
                    self._mode = "busy"
                    self._counts["entered"] += 1
            elif quiet and self._mode == "busy" and now - self._last_burst >= LEAVE_SECONDS:
                self._mode = "normal"
                self._counts["left"] += 1
            return self._mode

    def _select(self, n, backlog):
        return self._mode

    def choose(self, n, *, backlog=None):
        if type(n) is not int or not 1 <= n <= 32:
            raise ValueError("한 배치에 1~32장의 입력이 필요합니다.")
        with self._lock:
            if self._pending is not None:
                raise RuntimeError("동시 처리하는 작업자별로 독립된 규칙 집계가 필요합니다.")
            mode = self._select(n, backlog)
            self._pending = (mode, n)
            return self.rules[mode]

    def complete(self, n, retry_count):
        with self._lock:
            if (self._pending is None or type(n) is not int or n != self._pending[1]
                    or type(retry_count) is not int or not 0 <= retry_count <= n):
                raise ValueError("처리 중인 배치의 입력 수와 재검사 수가 다릅니다.")
            mode = self._pending[0]
            if self.rules[mode] == "off" and retry_count:
                raise ValueError("재검사를 끈 상태에서 추가 추론이 기록됐습니다.")
            data = self._modes[mode]
            data["batches"] += 1
            data["images"] += n
            data["repeated"] += retry_count
            self._pending = None

    def abort(self):
        """예외가 난 현재 호출만 해제한다. 실패는 외부 실행 기록에서 별도로 센다."""
        with self._lock:
            self._pending = None

    def report(self):
        with self._lock:
            if self._pending is not None:
                raise RuntimeError("배치를 마치기 전에 집계할 수 없습니다.")
            return dict(**self._counts, final=self._mode, rules=self.rules.copy(),
                        modes={k: v.copy() for k, v in self._modes.items()})


def verify(data, normal, busy, *, arrivals, sizes, repeated, enter_count=ENTER_COUNT, relief=0):
    """실행 수·상태 전환 수·재검사 수를 실제 HTTP 도착 및 장치 집계와 대조한다."""
    sizes = tuple(sizes)
    if (not isinstance(data, dict) or set(data) != {"arrivals", "entered", "left", "final", "rules", "modes"}
            or data["rules"] != dict(normal=normal, busy=busy) or data["final"] not in MODES
            or not isinstance(data["modes"], dict) or set(data["modes"]) != set(MODES)
            or any(type(data[key]) is not int or data[key] < 0 for key in ("arrivals", "entered", "left"))
            or any(type(x) is not int or not 1 <= x <= 32 for x in sizes)
            or type(arrivals) is not int or type(repeated) is not int or data["arrivals"] != arrivals
            or data["entered"] - data["left"] != int(data["final"] == "busy")
            or type(enter_count) is not int or enter_count < 1 or type(relief) is not int or relief < 0
            or arrivals < enter_count * data["entered"] + int(data["left"] > 0 and data["final"] == "normal")):
        raise ValueError("서버의 수요 집계와 전환 기록이 일치하지 않습니다.")
    totals = dict(batches=0, images=0, repeated=0)
    for mode, stats in data["modes"].items():
        if (not isinstance(stats, dict) or set(stats) != set(totals)
                or any(type(v) is not int or v < 0 for v in stats.values())
                or not stats["batches"] * min(sizes, default=1) <= stats["images"] <= stats["batches"] * max(sizes, default=1)
                or stats["repeated"] > stats["images"] or stats["repeated"] and data["rules"][mode] == "off"
                or mode == "busy" and (stats["batches"] < relief or stats["images"] < 4 * relief
                                       or stats["batches"] > relief and not data["entered"])):
            raise ValueError("부하별 입력 및 재검사 수가 올바르지 않습니다.")
        for k in totals:
            totals[k] += stats[k]
    if totals != dict(batches=len(sizes), images=sum(sizes), repeated=repeated):
        raise ValueError("부하별 기록과 실제 추론 수가 다릅니다.")
