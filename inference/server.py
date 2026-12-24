"""추론 전용 HTTP 서버. 선택적으로 현재 배치의 관절 계산과 다음 배치의 검출을 겹친다."""
import asyncio
import json
import logging
import os
import signal
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial

from aiohttp import web


@dataclass
class Job:
    image: object
    queued: float
    deadline: float
    reply: asyncio.Future
    timings: dict = None
    batch_size: int = 0


@dataclass(slots=True)
class _Decode:
    decode: object
    raw: bytes
    deadline: float

    def __call__(self):
        # 실행기에서 기다리는 사이 취소됐다면 사진을 읽지 않고 끝낸다.
        raw = self.raw
        if raw is None or time.monotonic() >= self.deadline:
            raise asyncio.TimeoutError
        return self.decode(raw)


_EXPIRED = object()
# 엔진을 다시 쓸 수 없을 때 이미 실패 처리한 응답을 내보낼 시간만 두고 프로세스를 끝낸다.
ABORT_DELAY_S = 0.5
ABORT_CODE = 70
# 종료 신호를 받은 뒤 요청을 계속 받는 시간이다. ALB가 상태 확인 연속 2회 실패(5초 간격, 최대 약 10초)로
# 이 대상을 뺄 때까지 버티도록 그보다 길게 잡는다. 그 전에 강제 종료되면 거기서 끝난다.
DRAIN_S = 12.0


def _run_stage(forward, inputs, last_deadline):
    # 검출과 관절은 각자의 스레드에서 앞 배치를 기다릴 수 있다.
    # 한 건이라도 기한이 남아 있으면 순서와 그래프 크기를 그대로 유지한다.
    if time.monotonic() >= last_deadline:
        return _EXPIRED
    return forward(inputs)


class RateSwitch:
    """최근 접수량과 실제 포화만 본다. 한 요청의 추론 중에는 정밀도와 배치 크기를 바꾸지 않는다."""
    sizes = {"low": 2, "middle": 4, "high": 8}

    def __init__(self):
        self.mode = "low"
        self.accepted = deque(maxlen=64)
        self.last_rejection = None

    def select(self, now, waiting):
        while self.accepted and self.accepted[0] <= now - 1:
            self.accepted.popleft()
        n = len(self.accepted)
        # 진입과 이탈 기준을 다르게 두어 경계 근처에서 모드가 계속 바뀌지 않도록 한다.
        if (self.last_rejection is not None and now - self.last_rejection < 1
                or n >= (32 if self.mode == "high" else 40)):
            self.mode = "high"
        elif waiting <= 2 and n <= (5 if self.mode == "low" else 3):
            self.mode = "low"
        else:
            self.mode = "middle"
        return self.sizes[self.mode]


class Batcher:
    def __init__(self, predict, batch_size=4, wait_ms=2, timeout=9.5, pending_batches=1,
                 adaptive_wait=True, overload_wait_ms=0, overload_window_ms=100, detect=None,
                 low_predict=None, warmup=None, pose_warmup=None, track_backlog=False,
                 broken=None, abort=None):
        if not 1 <= batch_size <= 32 or not 0 <= wait_ms <= 50 or not 0 < timeout < 10:
            raise ValueError("배치 크기, 대기 시간, 제한 시간을 확인하세요.")
        self.predict = predict
        if any(fn is not None and not callable(fn) for fn in (broken, abort)):
            raise ValueError("엔진 상태 확인과 종료에는 함수가 필요합니다.")
        # broken()이 참이면 엔진을 다시 쓸 수 없다. 상태 확인으로 교체를 기다리지 않고 프로세스를 끝낸다.
        self.broken = broken
        self.abort = os._exit if abort is None else abort
        self.stopping = False
        # 종료 신호를 받고 남은 요청을 처리하는 중이면 참이다. 상태 확인만 실패로 답한다.
        self.draining = False
        if detect is not None and (not callable(detect) or pending_batches not in (1, 2)):
            raise ValueError("검출과 관절을 분리하려면 검출 함수와 한두 배치의 추가 공간이 필요합니다.")
        self.detect = detect
        if type(track_backlog) is not bool or (track_backlog and detect is None):
            raise ValueError("남은 요청 수 전달에는 별도 검출 작업자가 필요합니다.")
        self.track_backlog = track_backlog
        if ((warmup is not None and not callable(warmup))
                or (pose_warmup is not None and (not callable(pose_warmup) or detect is None or warmup is None))):
            raise ValueError("관절 예열은 두 모델을 별도 스레드에서 예열할 때만 지원합니다.")
        self.warmup = warmup
        self.pose_warmup = pose_warmup
        self.inflight = {}
        if low_predict is not None and (not callable(low_predict) or detect is not None
                or (batch_size, pending_batches, wait_ms, adaptive_wait, overload_wait_ms, overload_window_ms)
                != (8, 0, 2, True, 35, 100)):
            raise ValueError("부하 전환은 최대 8장, 추가 대기 없이 2ms 및 포화 시 35ms 대기에서 지원합니다.")
        self.switch = RateSwitch() if low_predict is not None else None
        self.low_predict = low_predict
        self.size = batch_size
        self.wait = wait_ms / 1000
        self.adaptive_wait = adaptive_wait
        self.timeout = timeout
        if type(pending_batches) is not int or not 0 <= pending_batches <= 3:
            raise ValueError("추가 대기 배치는 0에서 3 사이의 정수여야 합니다.")
        if not 0 <= overload_wait_ms <= 50 or not 0 < overload_window_ms <= 1000:
            raise ValueError("과부하 대기 시간과 적용 구간을 확인하세요.")
        # 두 단계일 때는 두 배치가 동시에 실행되므로 두 번째 공간까지는 실행 용량이다.
        slots = 2 if detect is not None else 1
        if overload_wait_ms and (1 + pending_batches != slots or not adaptive_wait):
            raise ValueError("과부하 대기는 실행 공간 외 추가 대기열이 없는 적응형 모드에서만 사용합니다.")
        self.overload_wait = overload_wait_ms / 1000
        self.overload_window = overload_window_ms / 1000
        self.rejected_inflight = False
        self.last_overload = None
        self.overload_wake = None
        self.capacity = batch_size * (1 + pending_batches)
        self.queue = asyncio.Queue(maxsize=self.capacity)
        self.active = set()
        self.running = set()
        self.responding = set()
        self.detached_decodes = set()
        self.on_release = None
        self.preparing = 0
        self.started = None
        self.errors = 0
        self.stats = Counter()

    async def lifespan(self, app):
        self.thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
        # 기존 기본 실행기와 동일한 스레드 상한을 사용하고 종료까지 직접 관리한다.
        self.decode_pool = ThreadPoolExecutor(thread_name_prefix="jpeg")
        if self.detect is not None:
            self.pose_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pose")
        tasks = []
        try:
            # 첫 요청부터 같은 추론 스레드의 CUDA 상태를 쓴다. 예열 실패 시 리스너를 열지 않는다.
            if self.warmup is not None:
                loop = asyncio.get_running_loop()
                warmed = await loop.run_in_executor(self.thread, self.warmup)
                if self.pose_warmup is not None:
                    await loop.run_in_executor(self.pose_thread, self.pose_warmup, warmed)
                del warmed
            self.worker = asyncio.create_task(self.run())
            tasks.append(self.worker)
            tasks.append(asyncio.create_task(self.metrics()))
            yield
        finally:
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            self.decode_pool.shutdown(wait=True, cancel_futures=True)
            self.thread.shutdown(wait=True, cancel_futures=True)
            if self.detect is not None:
                self.pose_thread.shutdown(wait=True, cancel_futures=True)

    async def metrics(self):
        while True:
            await asyncio.sleep(15)
            if self.stats:
                logging.info("15초 집계 %s", dict(self.stats))
                self.stats.clear()

    def healthy(self):
        return (not self.worker.done() and self.errors < 3 and not self.stopping and not self.draining
                and (self.started is None or time.monotonic() - self.started < self.timeout))

    def release(self, reply):
        # 계산이 끝난 요청은 모델 쪽에서 이미 자리를 반환했다.
        if reply in self.responding:
            self.responding.remove(reply)
        elif reply in self.active and reply not in self.detached_decodes:
            self.active.remove(reply)
            if self.on_release is not None:
                self.on_release()

    async def decode(self, decode, raw, deadline, reply):
        work = _Decode(decode, raw, deadline)
        loop = asyncio.get_running_loop()
        waiter = loop.create_future()

        def finished(done):
            # 취소된 HTTP와 실제 작업 종료를 분리한다. 접수 상태는 이벤트 루프에서만 바꾼다.
            if waiter.cancelled():
                self.detached_decodes.discard(reply)
                self.release(reply)
            elif done.cancelled():
                waiter.cancel()
            elif (error := done.exception()) is not None:
                waiter.set_exception(error)
            else:
                waiter.set_result(done.result())

        task = self.decode_pool.submit(work)
        task.add_done_callback(lambda done: loop.call_soon_threadsafe(finished, done))
        try:
            return await waiter
        except asyncio.CancelledError:
            work.raw = None
            if not task.done():
                self.detached_decodes.add(reply)
            raise

    def ready(self, job):
        if not job.reply.done() and job.deadline > time.monotonic():
            return True
        self.stats["queue_expired"] += 1
        return False

    def enqueue(self, job):
        # 실행 중인 모델이 늦어지면 취소된 요청이 큐에 남아 있을 수 있다.
        # 가득 찬 경우에만 한 바퀴 돌며 유효한 요청의 순서를 보존한다.
        if self.queue.full():
            for _ in range(self.queue.qsize()):
                queued = self.queue.get_nowait()
                if self.ready(queued):
                    self.queue.put_nowait(queued)
        self.queue.put_nowait(job)
        if self.overload_wake is not None:
            self.overload_wake.set()

    async def collect(self):
        while True:
            first = await self.queue.get()
            if self.ready(first):
                break
        batch = [first]
        limit = self.size
        if self.switch is not None:
            previous = self.switch.mode
            limit = self.switch.select(time.monotonic(), 1 + self.queue.qsize())
            if self.switch.mode != previous:
                self.stats[f"switch_{previous}_to_{self.switch.mode}"] += 1
        # 직전 추론 중 수용량 초과가 있었을 때만 새로 열린 자리를 채울 시간을 준다.
        overloaded = (self.last_overload is not None and
                      (self.switch is None or self.switch.mode == "high") and
                      first.queued <= self.last_overload + self.overload_window)
        wake = self.overload_wake if overloaded else None
        if overloaded:
            end = min(max(first.queued, self.last_overload) + self.overload_wait, first.deadline)
            self.stats["overload_batches"] += 1
        else:
            end = min(first.queued + self.wait, first.deadline)
        while len(batch) < limit:
            try:
                job = self.queue.get_nowait()
            except asyncio.QueueEmpty:
                # 단독 요청만 즉시 내보낸다. 동시 요청이 보이면 원래 대기 한도를 유지한다.
                if self.adaptive_wait and not overloaded and len(batch) == 1 and not self.preparing:
                    # 같은 시점에 도착해 아직 핸들러로 전달되지 않은 요청도 수용한다.
                    await asyncio.sleep(0)
                    if not self.queue.empty():
                        continue
                    if not self.preparing:
                        break
                left = end - time.monotonic()
                if left <= 0:
                    break
                try:
                    if wake is not None:
                        # 큐가 비어 있는 동안만 대기한다. 새 요청 또는 포화 해제를 알리되
                        # 기존 큐에서 작업을 빼거나 실행 중인 배치를 취소하지 않는다.
                        if self.overload_wake is not wake:
                            break
                        wake.clear()
                        await asyncio.wait_for(wake.wait(), left)
                        continue
                    job = await asyncio.wait_for(self.queue.get(), left)
                except asyncio.TimeoutError:
                    break
            if self.ready(job):
                batch.append(job)
                end = min(end, job.deadline)
        return [j for j in batch if self.ready(j)]

    async def run(self):
        if self.detect is None:
            while True:
                await self.process(await self.collect())
        # 검출과 관절은 각자 전용 워커에서 한 번에 한 배치만 실행한다.
        # 두 배치가 모두 사용 중이면 추가로 큐를 비우지 않는다.
        process = self._with_backlog if self.track_backlog else self.process
        pending = set()
        try:
            while True:
                if len(pending) == 2:
                    done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    for task in done:
                        task.result()
                batch = await self.collect()
                if batch:
                    pending.add(asyncio.create_task(process(batch)))
        finally:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    def _with_backlog(self, batch):
        # 다음 collect가 먼저 대기열을 비울 수 있으므로 코루틴 예약 전에 고정한다.
        return self.process(batch, backlog=self.preparing + self.queue.qsize())

    async def process(self, batch, *, backlog=None):
        if self.detect is not None:
            # 배치를 별도 작업으로 예약한 사이 취소되면 이미지가 이미 반환됐을 수 있다.
            batch = [job for job in batch if self.ready(job)]
        if not batch:
            return
        loop = asyncio.get_running_loop()
        began = time.monotonic()
        self.inflight[id(batch)] = began
        self.started = min(self.inflight.values())
        for job in batch:
            self.running.add(job.reply)
            job.batch_size = len(batch)
            if job.timings is not None:
                job.timings["queue"] = (began - job.queued) * 1000
        try:
            images = [j.image for j in batch]
            if self.detect is None:
                forward = self.predict
                if self.switch is not None:
                    self.stats[f"images_{self.switch.mode}"] += len(images)
                    if self.switch.mode == "low":
                        forward = self.low_predict
                results = await loop.run_in_executor(self.thread, forward, images)
            else:
                last = max(job.deadline for job in batch)
                detector = self.detect
                if self.track_backlog:
                    # process만 직접 호출했을 때는 현재 수를 사용한다. 0도 유효한 관측치다.
                    if backlog is None:
                        backlog = self.preparing + self.queue.qsize()
                    detector = partial(detector, backlog=backlog)
                boxes = await loop.run_in_executor(self.thread, _run_stage, detector, images, last)
                if boxes is _EXPIRED:
                    self.stats["expired_before_detection"] += len(batch)
                    return
                if len(boxes) != len(batch):
                    raise ValueError("입력 개수와 검출 결과 개수가 다릅니다.")
                detected = time.monotonic()
                if all(job.reply.done() or job.deadline <= detected for job in batch):
                    self.stats["expired_after_detection"] += len(batch)
                    return
                for job in batch:
                    if job.timings is not None:
                        job.timings["detector_wait"] = 1000 * (detected - began)
                # 일부 요청이 취소돼도 남아 있는 결과의 순서와 배치 크기를 보존한다.
                results = await loop.run_in_executor(self.pose_thread, _run_stage, self.predict, boxes, last)
                if results is _EXPIRED:
                    self.stats["expired_before_pose"] += len(batch)
                    return
            if len(results) != len(batch):
                raise ValueError("입력 개수와 결과 개수가 다릅니다.")
            self.errors = 0
            for job, result in zip(batch, results):
                if not job.reply.done():
                    job.reply.set_result(result)
        except Exception:
            self.errors += 1
            fatal = self.broken is not None and not self.stopping and self.broken()
            if self.errors == 1 or fatal:
                logging.exception("배치 추론 실패")
            self.stats["batch_errors"] += 1
            for job in batch:
                if not job.reply.done():
                    job.reply.set_exception(web.HTTPServiceUnavailable())
            if fatal:
                # 실행 오류가 난 엔진은 이 프로세스에서 다시 쓰지 못한다. 컨테이너가 새로 뜨도록 끝낸다.
                self.stopping = True
                logging.error("추론 엔진을 다시 쓸 수 없어 %.1f초 뒤 프로세스를 종료합니다.", ABORT_DELAY_S)
                loop.call_later(ABORT_DELAY_S, self.abort, ABORT_CODE)
        finally:
            # 구간 경계를 통과한 배치도 건수와 소요 시간을 같은 집계에 남긴다.
            finished = time.monotonic()
            if self.rejected_inflight and not self.errors:
                self.last_overload = finished
            elif self.detect is None or self.errors:
                self.last_overload = None
            # 단계가 둘이면 직전 배치의 포화 신호를 다음 배치가 먼저 지울 수 있다.
            # collect에서 최초 대기 시각과 적용 구간을 검사하므로 중복된 대기를 더하지 않는다.
            if self.switch is not None and self.last_overload is not None:
                self.switch.last_rejection = finished
            self.rejected_inflight = False
            elapsed_ms = round(1000 * (finished - began))
            self.stats[f"batch_{len(batch)}"] += 1
            self.stats[f"batch_{len(batch)}_ms"] += elapsed_ms
            self.stats["inference_ms"] += elapsed_ms
            self.stats["queue_us"] += round(1e6 * sum(began - j.queued for j in batch))
            self.stats["inference_inputs"] += len(batch)
            self.stats["cancelled_inflight"] += sum(job.reply.cancelled() for job in batch)
            for job in batch:
                reply = job.reply
                job.image = None
                self.running.remove(reply)
                # 직렬화를 기다리는 응답은 별도 상한까지만 추론 자리를 먼저 돌려준다.
                # 상한에 닿으면 나머지는 HTTP 종료 때까지 기존 자리를 그대로 쓴다.
                if reply.done() and reply in self.active and len(self.responding) < self.capacity:
                    self.active.remove(reply)
                    self.responding.add(reply)
            del self.inflight[id(batch)]
            self.started = min(self.inflight.values(), default=None)
            if self.on_release is not None:
                self.on_release()


# serve가 종료 신호를 받았을 때 상태 확인 응답을 바꾸려고 앱에서 배치 처리기를 찾는 열쇠다.
BATCHER = web.AppKey("batcher", Batcher)


def overloaded_response():
    # 과부하는 정상적인 용량 제한이므로 요청마다 예외와 오류 본문을 만들 필요가 없다.
    return web.Response(status=503, body=b"")


class PendingAdmission:
    """모든 자리가 찼을 때 디코딩 전의 최신 한 건만 잠시 보류한다."""

    def __init__(self, batcher, pipeline, wait_ms):
        if type(wait_ms) is not int or not 0 <= wait_ms <= 2000:
            raise ValueError("접수 대기는 0~2,000ms 정수로 지정하세요.")
        self.batcher = batcher
        self.pipeline = pipeline
        self.limit = batcher.capacity
        self.wait = wait_ms / 1000
        self.pending = None
        self.timer = None
        self.timer_at = None
        if wait_ms:
            batcher.on_release = self.promote
            if pipeline is not None:
                pipeline.on_release = self.promote

    def adjust(self, policy):
        """도착 콜백이 지정한 한도를 이번 접수부터 적용한다. 기존 작업과 큐의 크기는 그대로 둔다."""
        b = self.batcher
        if policy is None:
            # 도착 시각만 관찰하는 서버는 원래 설정과 포화 기록을 유지한다.
            if self.limit == b.capacity:
                return
            policy = (2, 0)
        if (type(policy) is not tuple or len(policy) != 2 or any(type(v) is not int for v in policy)
                or not (policy == (2, 0) or policy[0] == 1 and 0 <= policy[1] <= 50)):
            raise ValueError("접수 설정은 평시 (2, 0) 또는 포화 시 (1, 0~50) 정수 쌍이어야 합니다.")
        if (b.detect is None or self.pipeline is not None or self.wait or b.adaptive_wait is not True
                or type(b.size) is not int or b.capacity != 3 * b.size
                or self.limit == b.capacity and b.overload_wait):
            raise ValueError("접수 전환은 두 단계, 추가 두 배치, 접수·포화 대기 0인 적응형 서버에서만 지원합니다.")
        queue, wait_ms = policy
        self.limit = b.size * (1 + queue)
        b.overload_wait = wait_ms / 1000
        if wait_ms:
            if b.overload_wake is None:
                b.overload_wake = asyncio.Event()
        else:
            # 포화 해제 후에는 직전 거절이나 아직 끝나지 않은 추론에서 대기가 되살아나지 않는다.
            b.rejected_inflight = False
            b.last_overload = None
            if b.overload_wake is not None:
                b.overload_wake.set()
                b.overload_wake = None

    def full(self):
        # 취소된 HTTP 응답과 별도로 아직 종료되지 않은 모델 작업까지 세되 중복은 뺀다.
        b, p = self.batcher, self.pipeline
        if b.worker.done() or len(b.active) >= self.limit:
            return True
        if b.running.issubset(b.active) and (p is None or p.running.issubset(b.active)):
            return False
        busy = b.running if p is None else b.running | p.running
        return len(b.active | busy) >= self.limit

    def _clear(self):
        self.pending = None
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None

    def _arm(self, expires, now):
        # 보류 건이 계속 교체돼도 기존 타이머가 먼저 울리면 그때 최신 기한을 확인한다.
        if self.timer is not None:
            if self.timer_at <= expires:
                return
            self.timer.cancel()
        self.timer_at = expires
        self.timer = asyncio.get_running_loop().call_later(max(0, expires - now), self._expire)

    def _expire(self):
        self.timer = None
        if self.pending is None:
            return
        _, gate, expires = self.pending
        if gate.done():
            return
        now = time.monotonic()
        if now >= expires:
            gate.set_result(False)
        else:
            self._arm(expires, now)

    def promote(self):
        if self.pending is None or self.full():
            return
        future, gate, expires = self.pending
        self._clear()
        if gate.done():
            return
        if time.monotonic() >= expires:
            gate.set_result(False)
            return
        # 응답 코루틴이 다시 실행되기 전에 자리를 예약한다.
        self.batcher.active.add(future)
        gate.set_result(True)

    async def hold(self, future, deadline):
        if not self.wait or self.batcher.worker.done():
            return False
        if self.pending is not None:
            _, old, _ = self.pending
            if not old.done():
                old.set_result(False)
                self.batcher.stats["admission_replaced"] += 1
        gate = asyncio.get_running_loop().create_future()
        now = time.monotonic()
        expires = min(now + self.wait, deadline)
        self.pending = future, gate, expires
        self.batcher.stats["admission_held"] += 1

        self._arm(expires, now)
        try:
            if not await gate:
                return False
            self.batcher.stats["admission_promoted"] += 1
            return True
        finally:
            if self.pending is not None and self.pending[1] is gate:
                self._clear()


def create_app(predict, decode, *, on_timing=None, on_batch=None, on_arrival=None,
               pipeline=None, admission_ms=0, **settings):
    """계측을 켜면 접수한 요청의 응답 상태와 단계별 밀리초만 콜백에 전달한다."""
    if on_arrival is not None and not callable(on_arrival):
        raise ValueError("요청 도착 시각을 받는 함수가 필요합니다.")
    batcher = Batcher(predict, **settings)
    admission = PendingAdmission(batcher, pipeline, admission_ms)
    if pipeline is not None and batcher.switch is not None:
        raise ValueError("서로 다른 정밀도 모델에 검출 선행 처리를 공유할 수 없습니다.")
    app = web.Application(client_max_size=10 * 1024 * 1024)
    if pipeline is not None:
        app.cleanup_ctx.append(pipeline.lifespan)
    app.cleanup_ctx.append(batcher.lifespan)
    app[BATCHER] = batcher

    async def health(request):
        return web.Response(status=200 if batcher.healthy() else 503)

    async def handle(request, rid, deadline, future, timings):
        batcher.preparing += 1
        try:
            if timings is not None:
                started = time.monotonic()
            raw = await request.read()
            if timings is not None:
                read = time.monotonic()
                timings["read"] = (read - started) * 1000
            if not raw.startswith(b"\xff\xd8"):
                raise web.HTTPBadRequest(text="JPEG required")
            image = await batcher.decode(decode, raw, deadline, future)
            del raw
            if timings is not None:
                timings["decode"] = (time.monotonic() - read) * 1000
            if image is None:
                raise web.HTTPBadRequest(text="Invalid JPEG")
            if pipeline is not None:
                if timings is not None:
                    preparing = time.monotonic()
                try:
                    image = await pipeline.prepare(image, deadline, future)
                except asyncio.TimeoutError:
                    raise
                except Exception:
                    batcher.stats["prepare_errors"] += 1
                    raise web.HTTPServiceUnavailable()
                finally:
                    if timings is not None:
                        timings["det_prepare"] = (time.monotonic() - preparing) * 1000
        finally:
            batcher.preparing -= 1
        job = Job(image, time.monotonic(), deadline, future, timings)
        del image
        try:
            batcher.enqueue(job)
        except asyncio.QueueFull:
            batcher.stats["queue_full"] += 1
            raise web.HTTPServiceUnavailable()
        try:
            result = await future
        finally:
            # 대기 중 취소되더라도 큐가 다음에 비워질 때까지 사진을 붙잡지 않는다.
            job.image = None
            if timings is not None:
                resumed = time.monotonic()
                waiting = (resumed - job.queued) * 1000
                if "queue" in timings:
                    timings["inference_wait"] = waiting - timings["queue"]
                else:
                    # 대기 중 만료되어 실제 모델 실행에 들어가지 못한 경우다.
                    timings["queue"] = waiting
        body = json.dumps({"request_id": rid, "keypoints_2d": result[0], "keypoints_3d": result[1]},
                          allow_nan=False, separators=(",", ":"))
        response = web.Response(text=body, content_type="application/json")
        if timings is not None:
            timings["response"] = (time.monotonic() - resumed) * 1000
        batcher.stats["ok"] += 1
        if on_batch is not None:
            # 로컬 측정기만 요청 번호와 실제 추론 배치 크기를 연결한다. 응답 형식과 내용은 유지한다.
            try:
                on_batch(rid, job.batch_size)
            except Exception:
                batcher.stats["batch_metric_errors"] += 1
        return response

    async def infer(request):
        rid = request.headers.get("X-Request-Id")
        if not rid:
            raise web.HTTPBadRequest(text="X-Request-Id required")
        if on_arrival is not None:
            # 요청이 몰려 이미 가득 찬 경우도 포함한다. 주소나 요청 내용은 전달하지 않는다.
            admission.adjust(on_arrival(time.monotonic()))
        if admission.pending is not None:
            admission.promote()
        full = admission.full()
        if full:
            if batcher.overload_wait and batcher.running:
                batcher.rejected_inflight = True
            if not admission.wait or batcher.worker.done():
                batcher.stats["rejected"] += 1
                return overloaded_response()
        arrived = time.monotonic()
        deadline = arrived + batcher.timeout
        future = asyncio.get_running_loop().create_future()
        timings = {} if on_timing is not None else None
        status = None
        try:
            if full:
                if not await admission.hold(future, deadline):
                    batcher.stats["rejected"] += 1
                    return overloaded_response()
                if timings is not None:
                    timings["admission"] = (time.monotonic() - arrived) * 1000
            else:
                batcher.active.add(future)
            if batcher.switch is not None:
                batcher.switch.accepted.append(time.monotonic())
            # 보류 시간도 원래 요청의 제한 시간에 포함한다.
            response = await asyncio.wait_for(handle(request, rid, deadline, future, timings),
                                              deadline - time.monotonic())
            status = response.status
            return response
        except web.HTTPException as exc:
            status = exc.status
            raise
        except asyncio.TimeoutError:
            status = 504
            batcher.stats["timeout"] += 1
            raise web.HTTPGatewayTimeout()
        finally:
            batcher.release(future)
            if timings is not None and status is not None:
                try:
                    on_timing(status, timings)
                except Exception:
                    batcher.stats["timing_errors"] += 1

    app.router.add_get("/health", health)
    app.router.add_post("/infer", infer)
    return app


def serve(app, drain_s=DRAIN_S, **listen):
    """서비스 프로세스로 실행한다. 종료 신호를 받으면 /health만 503으로 답하고 drain_s초 동안 요청을 계속 처리한다.

    호스트가 종료될 때 바로 연결을 끊으면 ALB가 이 대상을 빼기 전까지 온 요청이 모두 실패한다.
    신호 처리기는 프로세스 전체에 걸리므로 create_app이 아니라 서비스를 실행하는 이 지점에서만 건다.
    측정 도구나 시험처럼 앱을 다른 프로그램 안에서 띄우는 경우에는 그 프로그램의 신호 처리를 건드리지 않는다.
    """
    if type(drain_s) not in (int, float) or not 0 <= drain_s <= 30:
        raise ValueError("종료 신호 뒤 요청을 받는 시간은 0~30초여야 합니다.")
    batcher = app[BATCHER]
    closing = False

    def leave():
        # 종료 정리는 처리 중인 요청이 끝나기를 기다린다. 한 번 시작한 뒤에는 뒤에 온 신호나 예약해 둔 종료가
        # 그 정리를 다시 끊지 않게 한다.
        nonlocal closing
        if closing:
            return
        closing = True
        raise web.GracefulExit()

    def on_term(loop):
        # 같은 신호가 여러 번 올 수 있다. 기동 관리 프로그램은 받은 신호를 다시 넘기는데, 호스트가 종료되면서
        # 시스템이 컨테이너의 프로세스들에 직접 보내면 둘이 겹친다. 첫 신호만 쓰고, 종료 정리가 시작된 뒤에 온 신호는 버린다.
        if batcher.draining or closing:
            return
        batcher.draining = True
        logging.warning("종료 신호를 받아 %.1f초 동안 /health는 503으로 답하고 요청은 계속 처리합니다.", drain_s)
        loop.call_later(drain_s, leave)

    async def arm(app):
        # 예열이 끝나 포트를 열기 직전에 불린다. 그 전의 종료 신호는 받을 요청이 없으므로 aiohttp 기본 동작대로
        # 기다리지 않고 종료 정리로 넘어간다. 실행 중인 예열 호출은 끝나야 프로세스가 끝난다.
        loop = asyncio.get_running_loop()
        try:
            # web.run_app이 건 처리기를 바꾼다. 해제는 web.run_app이 종료 정리 끝에 한다.
            # SIGINT는 전처럼 기다리지 않고 종료 정리를 시작하되, 정리 중에 다시 와도 끊지 않는다.
            loop.add_signal_handler(signal.SIGTERM, on_term, loop)
            loop.add_signal_handler(signal.SIGINT, leave)
        except NotImplementedError:
            logging.warning("이 환경은 신호 처리기를 지원하지 않아 종료 신호를 받으면 바로 끝납니다.")

    if drain_s:
        app.on_startup.append(arm)
    web.run_app(app, access_log=None, **(listen or dict(host="0.0.0.0", port=8080)))


if __name__ == "__main__":
    from model import Model, decode_jpeg

    logging.basicConfig(level=logging.INFO)
    size = int(os.getenv("BATCH_SIZE", "4"))
    def graph_sizes(name):
        batches = tuple(map(int, os.getenv(name, "").replace(",", " ").split()))
        if any(n > size for n in batches):
            raise ValueError(f"{name}의 그래프 배치가 최대 배치보다 큽니다.")
        return batches

    model = Model(os.getenv("DEVICE", "cuda:0"), os.getenv("PRECISION", "fp32"),
                  os.getenv("MODEL_PROFILE", "base"), graph_batches=graph_sizes("DETECTOR_GRAPH_BATCHES"),
                  pose_graph_batches=graph_sizes("POSE_GRAPH_BATCHES"),
                  preconvert_half=os.getenv("PRECONVERT_HALF", "0") == "1",
                  batch_pixels=os.getenv("BATCH_PIXELS", "0") == "1")
    pipeline = None
    low = None
    if os.getenv("RATE_SWITCH", "0") == "1":
        if (os.getenv("MODEL_PROFILE") != "direct" or os.getenv("PRECISION") != "fp16"
                or os.getenv("DETECTION_PREFETCH", "0") != "0"):
            raise ValueError("저부하 FP32 전환에는 검출 선행 처리를 끈 direct FP16 모델이 필요합니다.")
        low = Model(os.getenv("DEVICE", "cuda:0"), "fp32", "direct")
    if os.getenv("DETECTION_PREFETCH", "0") == "1":
        from pipeline import DetectionPipeline
        pipeline = DetectionPipeline(model)
    def warmup():
        # CPU 검사에서는 전체 크기를 예열하지 않는다. GPU는 부분 배치까지 미리 실행한다.
        gpu = os.getenv("DEVICE", "cuda:0").startswith("cuda")
        model.warmup(range(1, size + 1) if gpu else ())
        if low is not None:
            low.warmup((1, 2) if gpu else ())
        logging.info("추론 스레드 예열 완료, 최대 배치 %d", size)

    app = create_app(pipeline or model, decode_jpeg, pipeline=pipeline, low_predict=low,
                     warmup=warmup,
                     batch_size=size, wait_ms=float(os.getenv("WAIT_MS", "2")),
                     admission_ms=int(os.getenv("ADMISSION_MS", "0")),
                     adaptive_wait=os.getenv("ADAPTIVE_WAIT", "1") == "1",
                     pending_batches=int(os.getenv("MAX_PENDING_BATCHES", "1")),
                     overload_wait_ms=float(os.getenv("OVERLOAD_WAIT_MS", "0")),
                     overload_window_ms=float(os.getenv("OVERLOAD_WINDOW_MS", "100")))
    serve(app)
