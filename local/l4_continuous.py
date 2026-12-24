"""정답을 싣지 않고 한 HTTP 서버에 8대 중 한 대 몫을 보내 10초씩 원본을 남긴다."""
import asyncio
from collections import Counter
import gzip
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import aiohttp
from aiohttp.test_utils import TestServer

if __package__:
    from . import l4_http, sustained_http
else:
    # 원격 묶음은 같은 폴더에 서버를 두며 소스 트리에서는 inference에 있다.
    here = Path(__file__).resolve().parent
    if not (here / "server.py").is_file():
        sys.path.append(str(here.parent / "inference"))
    import l4_http
    import sustained_http


MAX_INFLIGHT = 256


def _windows(worker_index, stages, interval):
    """창마다 요청 목표 시각을 분리하되 경계 밖의 첫 행을 소비하지 않는다."""
    for stage in sustained_http.segments(worker_index, stages):
        targets = stage.targets()
        for start in range(0, stage.seconds, interval):
            end = min(start + interval, stage.seconds)
            count = stage.before(end) - stage.before(start)
            meta = dict(stage=stage.name, start_s=stage.start + start, seconds=end - start)
            yield meta, (next(targets)[1] for _ in range(count))


def _save(folder, metadata, records):
    # 긴 좌표 목록을 한 번에 문자열로 만들면 다른 스레드에서도 발송 루프가 멈출 수 있다.
    # 한 행씩 인코딩하고 압축이 끝난 파일만 공개한다. 동시 실행의 기존 파일도 바꾸지 않는다.
    target = folder / f"part-{metadata['part']:04d}.json.gz"

    def encode(obj):
        return json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()

    with tempfile.NamedTemporaryFile(dir=folder) as temp:
        with gzip.GzipFile(filename="", mode="wb", fileobj=temp, compresslevel=1, mtime=0) as stream:
            stream.write(encode(metadata)[:-1] + b',"records":[')
            for i, record in enumerate(records):
                stream.write((b"," if i else b"") + encode(record))
            stream.write(b"]}")
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name, target)


class _Window:
    """응답을 받은 즉시 작업 참조를 놓고 발송 순서에 맞는 칸에 결과만 남긴다."""

    def __init__(self, meta):
        self.meta = meta
        self.rows = []
        self.status = Counter()
        self.max_lag = 0.
        self.peak = self.waiting = self.unscheduled = 0
        self.done = asyncio.Event()
        self.error = None

    def track(self, task, pending):
        slot = len(self.rows)
        self.rows.append(None)
        pending.add(task)
        self.peak = max(self.peak, len(pending))
        self.waiting += 1
        self.done.clear()

        def release(future):
            pending.discard(future)
            try:
                result = future.result()
                if result is not None:
                    row, lag = result
                    self.status[row[1]] += 1
                    self.max_lag = max(self.max_lag, lag)
                    self.rows[slot] = [*row, round(max(0., lag) * 1000, 3)]
            except (asyncio.CancelledError, Exception) as exc:
                # 기록기가 먼저 중단되더라도 모든 작업 예외를 회수한다.
                if self.error is None:
                    self.error = exc
            finally:
                self.waiting -= 1
                if not self.waiting:
                    self.done.set()

        task.add_done_callback(release)

    async def records(self):
        # 발송이 끝난 창에서만 호출한다. 발송이 없는 창도 정상적으로 반환한다.
        if self.waiting:
            await self.done.wait()
        if self.error is not None:
            raise self.error
        # 공통 시한을 넘겨 HTTP를 시작하지 못한 요청은 집계에서 제외한다.
        if sum(self.status.values()) != len(self.rows):
            return [row for row in self.rows if row is not None]
        return self.rows


async def _drain(folder, state, windows):
    """저장 대기와 늦은 응답 때문에 다음 창 발송을 미루지 않는다."""
    status = Counter()
    parts = 0
    max_lag = 0.
    while (window := await windows.get()) is not None:
        rows = await window.records()
        status.update(window.status)
        max_lag = max(max_lag, window.max_lag)
        if rows or not window.rows:
            metadata = dict(state=state, part=parts, **window.meta)
            save_start = time.monotonic()
            write = asyncio.create_task(asyncio.to_thread(_save, folder, metadata, rows))
            try:
                await asyncio.shield(write)
            finally:
                # 취소돼도 디스크 쓰기가 끝나기 전에 상위 실행기가 폴더를 회수하지 않게 한다.
                await write
            planned = len(window.rows) + window.unscheduled
            print(f"연속 측정 part={parts:04d} stage={metadata['stage']} start_s={metadata['start_s']} "
                  f"seconds={metadata['seconds']} planned={planned} sent={len(rows)} skipped={planned - len(rows)} "
                  f"status_codes={dict(window.status)} peak_inflight={window.peak} "
                  f"max_send_lag_ms={window.max_lag * 1000:.3f} "
                  f"save_ms={(time.monotonic() - save_start) * 1000:.1f} queued={windows.qsize()}", flush=True)
            parts += 1
        del window, rows
    return dict(status), max_lag, parts


async def _send(session, url, blobs, folder, state, deadline, worker_index, stages, interval, plan):
    # 이전 창의 마지막 요청이 10초 걸릴 수 있다. 그보다 오래 저장이 밀리면 측정을 중단한다.
    windows = asyncio.Queue(maxsize=math.ceil(l4_http.TIMEOUT / interval) + len(stages) + 3)
    writer = asyncio.create_task(_drain(folder, state, windows))
    pending = set()

    ordinal = peak = 0
    stopped = False
    started = time.monotonic()
    try:
        for meta, delays in _windows(worker_index, stages, interval):
            window = _Window(meta)
            for delay in delays:
                target = started + delay
                if target >= deadline:
                    stopped = True
                    break
                await asyncio.sleep(max(0., target - time.monotonic()))
                if writer.done():
                    writer.result()
                if window.error is not None:
                    raise window.error
                if time.monotonic() >= deadline or len(pending) >= MAX_INFLIGHT:
                    # 용량 부족으로 발송을 미루거나 중간 요청을 건너뛰면 사진 순서가 달라진다.
                    stopped = True
                    break
                index = ordinal % len(blobs)
                window.track(asyncio.create_task(l4_http._post(
                    session, url, blobs[index], index, ordinal, target, deadline)), pending)
                ordinal += 1
            if stopped:
                # 중단을 결정한 현재 요청과 창에서 아직 꺼내지 않은 요청까지 누락으로 센다.
                window.unscheduled = 1 + sum(1 for _ in delays)
            peak = max(peak, window.peak)
            if window.rows or not stopped:
                windows.put_nowait(window)
            del window
            if stopped:
                break
        if not stopped:
            # 마지막 요청이 일찍 끝나도 한가 구간의 마지막 초까지 같은 서버를 유지한다.
            end = min(deadline, started + plan["seconds"])
            await asyncio.sleep(max(0., end - time.monotonic()))
        if pending:
            await asyncio.gather(*pending)
        finished = time.monotonic()
        windows.put_nowait(None)
        codes, lag, parts = await writer
    finally:
        remaining = [writer, *pending]
        for task in remaining:
            if not task.done():
                task.cancel()
        await asyncio.gather(*remaining, return_exceptions=True)
    sent = sum(codes.values())
    expired = stopped or sent != plan["planned"] or finished >= deadline
    return dict(elapsed_s=round(max(0 if expired else plan["seconds"], finished - started), 6),
                planned=plan["planned"], sent=sent, expired=expired, schedule_ok=not expired and lag <= 1,
                status_codes=codes, max_send_lag_ms=round(lag * 1000, 3), parts=parts,
                peak_inflight=peak, max_inflight=MAX_INFLIGHT)


async def run(model, decode, blobs, *, folder, state, deadline, batch, queue, prefetch, two_stage,
              overload_wait_ms, admission_ms, warmup=None, pose_warmup=None, on_ready=None,
              worker_index=0, stages=sustained_http.FULL, interval=10, on_arrival=None):
    """단계별 기록에는 사진 번호, HTTP 상태, 지연, 2D·3D 좌표, 발송 지연(ms)을 남긴다."""
    folder = Path(folder)
    if folder.is_symlink() or not folder.is_dir() or any(folder.glob("part-*")):
        raise ValueError("기존 연속 측정 조각이 없는 출력 폴더가 필요합니다.")
    if (not isinstance(state, dict) or type(interval) is not int or interval < 1 or math.isnan(deadline)
            or not 1 <= len(blobs) <= 1000
            or not all(isinstance(b, bytes) and b.startswith(b"\xff\xd8") for b in blobs)):
        raise ValueError("실행 식별자, 저장 주기, 시한과 JPEG 1~1000장을 확인하세요.")
    if type(prefetch) is not bool or type(two_stage) is not bool or (two_stage and (prefetch or queue not in (1, 2))):
        raise ValueError("검출·관절 분리 실행에는 선행 처리 없이 대기 한두 배치가 필요합니다.")
    reserve = state.get("source") == "reserve"
    if reserve:
        callback = getattr(model, "on_arrival", None)
        if (getattr(model, "track_backlog", False) is not True or two_stage is not True
                or state["policy"].get("busy_wait_ms") != 8 or not callable(callback)
                or on_arrival is not None and on_arrival != callback):
            raise ValueError("예비 경로에서는 검출 워커에 대기 건수와 모델의 도착 관측기가 필요합니다.")
        on_arrival = callback
    if (reserve or state.get("source") == "surge") and "busy_wait_ms" in state["policy"]:
        if __package__:
            from inference.server import PendingAdmission
        else:
            from server import PendingAdmission
        if not callable(getattr(PendingAdmission, "adjust", None)) or not callable(on_arrival):
            raise ValueError("가변 접수를 지원하는 서버와 도착 관측기가 필요합니다.")
    stages = tuple(stages)
    state = json.loads(json.dumps(state, allow_nan=False))
    plan = sustained_http.describe(worker_index, stages)
    if time.monotonic() >= deadline:
        return dict(ready_s=None, elapsed_s=0., batches={}, planned=plan["planned"], sent=0, expired=True,
                    schedule_ok=False, status_codes={}, max_send_lag_ms=0., parts=0,
                    peak_inflight=0, max_inflight=MAX_INFLIGHT)
    pipeline = l4_http.DetectionPipeline(model) if prefetch else None
    detector = model.detect_people if two_stage else None
    forward = model.estimate_poses if two_stage else (pipeline or model)
    batches = Counter()

    def predict(images):
        batches[len(images)] += 1
        return forward(images)

    if on_arrival is None:
        on_arrival = getattr(model, "on_arrival", None)
    # 기존 서버에는 새 키를 전달하지 않는다. 예비 경로만 검출 직전 대기 건수를 관찰한다.
    tracking = {"track_backlog": True} if reserve else {}
    app = l4_http.create_app(predict, decode, pipeline=pipeline, batch_size=batch, pending_batches=queue,
                             on_arrival=on_arrival,
                             overload_wait_ms=overload_wait_ms, detect=detector, admission_ms=admission_ms,
                             warmup=warmup, pose_warmup=pose_warmup, **tracking)
    setup = time.monotonic()
    async with TestServer(app, host="127.0.0.1") as server:
        ready_s = time.monotonic() - setup
        if on_ready is not None:
            on_ready()
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as session:
            summary = await _send(session, server.make_url("/infer"), blobs, folder, state, deadline,
                                  worker_index, stages, interval, plan)
    if state.get("source") in ("surge", "branches", "reserve"):
        # 혼잡 시 대기 시간은 모델 콜백이 결정하므로 서버 초기 설정과 분리한다.
        summary["server_policy"] = dict(batch=batch, queue=queue, prefetch=pipeline is not None,
                                        two_stage=detector is not None, admission_ms=admission_ms,
                                        overload_wait_ms=overload_wait_ms, **tracking)
    return dict(summary, ready_s=ready_s, batches=dict(batches))
