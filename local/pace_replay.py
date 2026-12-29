"""방식 전환과 접수 규칙을 가상 시각으로 재생한다. 여러 호스트가 로드 밸런서 뒤에 있을 때만 드러나는 일을 GPU 없이 본다.

서버의 접수·배치 코드(inference/server.py)와 방식 전환(fused_service.Pace), 조립 설정(build_app)은 실제 코드다. GPU와 디코딩,
전송 시간만 흉내 낸다. 기다리는 대신 시계를 옮기므로 컴퓨터가 바빠도 결과가 같다. GPU는 한 번에 하나만 계산한다고 본다.

사용: python local/pace_replay.py [다시 계산하는 시간 ms]
"""
import asyncio
import os
import random
import selectors
import sys
from collections import Counter
from concurrent.futures import Future, ProcessPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import fused_service
import server

# 한 장의 (검출, 관절) GPU 시간(초)이다. 혼잡 때 한 대가 초당 120장을 답한 L4 실측에 맞췄다. FP32는 혼자 돌 때의 AWS 실측이다.
QUICK = {"rush": (.0057, .0025), "steady": (.0060, .0025)}
# 빠른 계산과 겹쳐 돌면 더 걸린다. 완성 이미지에 초당 83건을 고르게 보낸 L4 실측(503 0.2~1.0%, p95 105ms)에는 45ms가 맞는다.
EXACT = .031
# 보통 방식에서 FP32로 다시 계산하는 사진의 비율(표본 831장의 값)
AGAIN = .035
# 요청 하나의 본문 받기, 디코딩, 답 보내기에 드는 시간(초)과 디코딩에 쓰는 코어 수
READ, DECODE, REPLY, CORES = .0015, .004, .0015, 3
# 로드 밸런서의 노드 수. 노드마다 자기가 보낸 요청만 센다.
NODES = 2


class Clock(selectors.DefaultSelector):
    """이벤트 루프가 기다리려 하면 그만큼 시계를 옮긴다."""
    now = 0.

    def select(self, timeout=None):
        if timeout is None:
            raise RuntimeError("끝나지 않은 일이 있는데 예약된 일이 없습니다.")
        self.now += max(0., timeout)
        return super().select(0)


class Loop(asyncio.SelectorEventLoop):
    def __init__(self):
        self.clock = Clock()
        super().__init__(self.clock)

    def time(self):
        return self.clock.now

    def call_soon_threadsafe(self, callback, *args, context=None):
        return self.call_soon(callback, *args, context=context)

    def run_in_executor(self, pool, stage, forward, inputs, last):
        # 서버가 작업자 스레드에 맡기는 것은 검출과 관절뿐이다. 여기서는 둘 다 코루틴이다.
        return self.create_task(forward(inputs, last))


class Batch(SimpleNamespace):
    def __len__(self):
        return self.size


class Host:
    """제출 조립과 같은 서버 한 대. 모델의 계산만 가상 GPU로 바꾼다."""

    def __init__(self, loop, seed):
        self.loop, self.rng, self.modes = loop, random.Random(seed), Counter()
        self.model = fused_service.Model(None, {"threshold": .3}, pinned=False)
        self.gpu, self.cores = 0., [0.] * CORES
        self.detectors, self.poser = asyncio.Semaphore(2), asyncio.Semaphore(1)
        with patch.object(fused_service, "decode", lambda raw: raw):
            app = fused_service.build_app(SimpleNamespace(
                detect_people=self.detect, estimate_poses=self.estimate, on_arrival=self.model.on_arrival,
                broken=lambda: False, report=None, warmup=None, pose_warmup=None))
        self.batcher = app[server.BATCHER]
        self.handler, = (route.handler for route in app.router.routes() if route.method == "POST")
        self.life = self.batcher.lifespan(app)

    async def start(self):
        await anext(self.life)
        self.batcher.decode_pool = SimpleNamespace(submit=self.decode, shutdown=lambda **_: None)

    async def stop(self):
        await anext(self.life, None)

    def book(self, seconds):
        """GPU에 올린 일이 끝날 시각"""
        self.gpu = max(self.gpu, self.loop.time()) + seconds
        return self.gpu

    async def until(self, at):
        await asyncio.sleep(max(0., at - self.loop.time()))

    async def detect(self, photos, last):
        async with self.detectors:
            if self.loop.time() >= last:
                return server._EXPIRED
            size, mode, ticket = len(photos), self.model.pace.mode, 0.
            self.modes[mode] += size
            if mode != "calm":
                find, trace = QUICK[mode]
                await self.until(self.book(size * find))
                ticket = self.book(size * trace)            # 관절까지 올려 두고 끝나기를 기다리지 않는다
            return Batch(size=size, mode=mode, ticket=ticket)

    async def estimate(self, batch, last):
        async with self.poser:
            if self.loop.time() >= last:
                return server._EXPIRED
            await self.until(batch.ticket)
            share = {"calm": 1., "steady": AGAIN, "rush": 0.}[batch.mode]
            for _ in range(sum(self.rng.random() < share for _ in range(len(batch)))):
                await self.until(self.book(EXACT))
            return [((), ())] * len(batch)

    def decode(self, work):
        done, core = Future(), min(range(CORES), key=self.cores.__getitem__)
        self.cores[core] = max(self.cores[core], self.loop.time()) + DECODE * self.rng.uniform(.75, 1.25)
        self.loop.call_at(self.cores[core], lambda: done.set_result(work()))
        return done

    async def read(self):
        await asyncio.sleep(READ)
        return b"\xff\xd8"

    async def ask(self):
        try:
            status = (await self.handler(SimpleNamespace(headers={"X-Request-Id": "0"}, read=self.read))).status
        except server.web.HTTPException as error:
            status = error.status
        if status == 200:
            await asyncio.sleep(REPLY)
        return status


def even(rate, seconds, rng, senders=15):
    """송신자 열다섯이 저마다 고른 간격으로 보낸다. 시작하는 때는 제각각이다. 실제 측정의 요청은 이쪽에 가까웠다."""
    step = senders / rate
    return sorted(phase + i * step for phase in [rng.random() * step for _ in range(senders)]
                  for i in range(int(seconds / step) + 1) if phase + i * step < seconds)


def irregular(rate, seconds, rng):
    """서로 상관없이 온다(포아송 도착)."""
    times, now = [], rng.expovariate(rate)
    while now < seconds:
        times.append(now)
        now += rng.expovariate(rate)
    return times


def replay(plan, hosts, *, arrive=even, seed=0):
    """plan은 (초, 초당 요청)의 목록이다. 요청마다 (보낸 시각, 상태, 걸린 초, 호스트)와 호스트별 방식의 사진 수를 돌려준다."""
    rng, loop, rows, begin, times = random.Random(seed), Loop(), [], 0., []
    for seconds, rate in plan:
        times += [begin + at for at in arrive(rate, seconds, rng)]
        begin += seconds

    async def run():
        fleet = [Host(loop, seed * 100 + i) for i in range(hosts)]
        for host in fleet:
            await host.start()
        opened, last = [[0] * hosts for _ in range(NODES)], [0] * NODES

        async def send(at):
            # 처리 중인 요청이 가장 적은 호스트로 보내고(템플릿의 least_outstanding_requests), 같으면 차례로 돌린다. 두 번째
            # 측정의 3단계에서 한 호스트가 15초마다 받은 수는 표준편차가 1건이 안 됐다. 아무나 고르면 16건쯤이 된다.
            k = rng.randrange(NODES)
            node = opened[k]
            last[k] = target = min(range(hosts), key=lambda i: (node[i], (i - last[k] - 1) % hosts))
            node[target] += 1
            status = await fleet[target].ask()
            node[target] -= 1
            rows.append((at, status, loop.time() - at, target))

        tasks = []
        for at in times:
            await asyncio.sleep(max(0., at - loop.time()))
            tasks.append(loop.create_task(send(at)))
        await asyncio.gather(*tasks)
        for host in fleet:
            await host.stop()
        return [host.modes for host in fleet]

    asyncio.set_event_loop(loop)
    try:
        with patch.object(server, "time", SimpleNamespace(monotonic=loop.time)):
            return rows, loop.run_until_complete(run())
    finally:
        asyncio.set_event_loop(None)
        loop.close()


def summary(rows, hosts, since, until):
    """since부터 until까지 보낸 요청의 (503 비율, 한 대가 1초에 답한 수, p50·p95·p99 ms, 호스트별 초당 답)"""
    kept = [row for row in rows if since <= row[0] < until]
    good = sorted(1000 * took for _, status, took, _ in kept if status == 200)
    each = Counter(host for _, status, _, host in kept if status == 200)
    return dict(rejected=1 - len(good) / len(kept), answered=len(good) / (until - since) / hosts,
                ms=[round(good[int(share * len(good))]) for share in (.5, .95, .99)],
                each=[round(each[host] / (until - since)) for host in range(hosts)])


# 지금 규칙, 두 번째 측정까지 쓴 규칙(혼잡이면 늘 골라 받고 초당 60건 아래에서야 나온다), 들어가는 기준을 초당 140건으로 높인 규칙
RULES = {"지금": dict(FULL=(100, 1.)), "전": dict(FULL=(30, .5)), "들어가기 140건/초": dict(RUSH=(42, .3))}
# (이름, 앞 부하, 재는 부하, 호스트 수, 재는 초)
CASES = (("두 대만 남은 3단계, 한 대에 초당 83건", 83.3, 166.7, 2, 60), ("세 대로 받는 3단계, 한 대에 초당 56건", 16.7, 166.7, 3, 60),
         ("여덟 대의 4단계, 한 대에 초당 208건", 166.7, 1666.7, 8, 20))


def measure(args):
    rule, (name, before, rate, hosts, seconds), arrive, seed, exact = args
    with patch.multiple(fused_service.Pace, **RULES[rule]), patch.dict(globals(), EXACT=exact):
        rows, _ = replay([(5, before), (seconds + 1, rate)], hosts, arrive=arrive, seed=seed)
    return summary(rows, hosts, 6, 6 + seconds)


def main(exact=EXACT, seeds=(1, 2, 3)):
    jobs = [(rule, case, arrive, seed, exact) for case in CASES for arrive in (even, irregular) for rule in RULES for seed in seeds]
    with ProcessPoolExecutor(max(1, os.cpu_count() // 2)) as pool:
        found = dict(zip(jobs, pool.map(measure, jobs)))
    for case in CASES:
        for arrive in (even, irregular):
            print(f"{case[0]} · {'고른 간격' if arrive is even else '불규칙한 도착'}")
            for rule in RULES:
                runs = [found[rule, case, arrive, seed, exact] for seed in seeds]
                print(f"  {rule:18} 503 " + " ".join(f"{run['rejected']:6.2%}" for run in runs) + "  대당 초당 답 "
                      + " ".join(f"{run['answered']:5.1f}" for run in runs) + "  p50·p95·p99 "
                      + " ".join("·".join(map(str, run["ms"])) for run in runs) + "  호스트별 " + str(runs[0]["each"]))


if __name__ == "__main__":
    main(*(float(ms) / 1000 for ms in sys.argv[1:]))
