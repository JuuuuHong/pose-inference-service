"""명세 2.1 부하와 로컬 실험용 고정 처리시간 모델."""
import argparse
import math
from collections import deque
from dataclasses import dataclass

# 단계, 분당 요청 수, 지속 시간(초). 처음과 마지막 구간은 채점에서 제외한다.
STAGES = [
    ("warmup", 100, 120),
    ("1", 100, 300),
    ("2", 1_000, 540),
    ("3", 10_000, 300),
    ("4", 100_000, 300),
    ("5", 360_000, 300),
    ("idle", 100, 360),
]


@dataclass(frozen=True)
class Outage:
    start: float
    exclude_after: float
    replace_after: float

    def __post_init__(self):
        if not all(math.isfinite(v) and v >= 0 for v in
                   (self.start, self.exclude_after, self.replace_after)):
            raise ValueError("장애 관련 시간은 0 이상의 유한한 값이어야 합니다.")
        if self.exclude_after > self.replace_after:
            raise ValueError("교체 시간은 라우팅 제외 시간 이상이어야 합니다.")


class Pool:
    """가상 워커당 한 건씩 직렬 처리한다. 반환값은 HTTP 상태와 대기 포함 소요 시간이다."""

    def __init__(self, workers, gpu_rps, queue, outage=None):
        if not 1 <= workers <= 8 or queue < 0 or not math.isfinite(gpu_rps) or gpu_rps <= 0:
            raise ValueError("워커는 1~8대, 대당 처리량은 양수, 대기열은 0 이상이어야 합니다.")
        self.duration = 1 / gpu_rps
        self.slots = [deque() for _ in range(workers)]
        self.limit = 1 + queue
        self.next = 0
        self.outage = outage
        self.reset = False

    def resize(self, count):
        if not 1 <= count <= 8:
            raise ValueError("허용 워커 수는 1~8입니다.")
        if count < len(self.slots):
            del self.slots[count:]
        else:
            self.slots.extend(deque() for _ in range(count - len(self.slots)))

    def reserve(self, now):
        # 입력 시각은 단조 증가한다. 장애가 발생하면 0번 워커의 대기열을 잃는다.
        fault = self.outage
        down = excluded = False
        if fault and now >= fault.start:
            if not self.reset:
                self.slots[0].clear()
                self.reset = True
            down = now < fault.start + fault.replace_after
            excluded = down and now >= fault.start + fault.exclude_after

        # 진행 중 요청이 가장 적은 워커를 선택하고 동률이면 순환한다.
        count = len(self.slots)
        chosen = None
        fewest = self.limit
        for offset in range(count):
            i = (self.next + offset) % count
            if i == 0 and excluded:
                continue
            pending = self.slots[i]
            while pending and pending[0] <= now + 1e-9:
                pending.popleft()
            if len(pending) < fewest:
                chosen, fewest = i, len(pending)
                if not fewest:
                    break
        if chosen is None:
            return 503, 0.0
        self.next = (chosen + 1) % count
        if chosen == 0 and down:
            return 502, 0.0
        pending = self.slots[chosen]
        finish = (pending[-1] if pending else now) + self.duration
        pending.append(finish)
        if chosen == 0 and fault and now < fault.start < finish:
            return 502, fault.start - now
        return 200, finish - now


def add_options(parser):
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--gpu-rps", type=float, default=2, help="대당 가정 처리량")
    parser.add_argument("--queue", type=int, default=1, help="처리 중인 한 건 외 대당 대기 상한")
    parser.add_argument("--exclude-after", type=float, default=10, help="장애 후 라우팅 제외까지 초")
    parser.add_argument("--replace-after", type=float, default=60, help="장애 후 새 워커 준비까지 초")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="대기열과 장애를 제외한 정상 상태 처리량 상한")
    parser.add_argument("--rps", type=float, default=2, help="GPU당 초당 처리량 가정")
    args = parser.parse_args()
    if not math.isfinite(args.rps) or args.rps <= 0:
        parser.error("양수 처리량을 입력하세요")
    print("GPU당", args.rps, "건/초 가정, 구간별 요청 대비 처리 가능 비율")
    for n in (4, 7, 8):
        ratios = [min(1, n * args.rps * 60 / rpm) for _, rpm, _ in STAGES[1:-1]]
        print(f"{n}대", *(f"{ratio:.2%}" for ratio in ratios))
