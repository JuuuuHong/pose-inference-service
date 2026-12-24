"""한 장치의 루프백 HTTP 서버에 계획한 시각마다 요청을 보내고 로컬 판정용 좌표를 남긴다."""
import asyncio
import json
import math
import os
import random
import time
from collections import Counter

import aiohttp
from aiohttp.test_utils import TestServer

if __package__:
    from . import l4_plan
    from inference.pipeline import DetectionPipeline
    from inference.server import create_app
else:
    from pathlib import Path
    import sys

    # 로컬 원본 검증기는 inference 경로를 직접 지정하지 않고도 시각을 재생할 수 있다.
    here = Path(__file__).resolve().parent
    if not (here / "pipeline.py").is_file():
        sys.path.append(str(here.parent / "inference"))
    import l4_plan
    from pipeline import DetectionPipeline
    from server import create_app


TIMEOUT = 10
ARRIVAL_SEED = 947
SECOND = 1_000_000


def transition_targets_us(seed=ARRIVAL_SEED):
    """단일 난수열에서 각 10초 창의 시각을 독립 추출한다. 사진 순번은 그대로 둔다."""
    if type(seed) is not int or seed != ARRIVAL_SEED:
        raise ValueError("사전에 정한 전환 부하 시드가 필요합니다.")
    rng = random.Random(seed)
    events = []
    start = 0
    for rate, duration in l4_plan.TRANSITION:
        span = duration * SECOND
        events.extend(sorted(start + rng.randrange(span) for _ in range(rate * duration)))
        start += span
    return events


def _us(value, factor):
    if type(value) not in (int, float) or not 0 <= value < math.inf:
        raise ValueError("음수가 아닌 유한한 시간 값이 필요합니다.")
    raw = value * factor
    if not raw < math.inf or abs(raw - round(raw)) > 1e-6:
        raise ValueError("시간 기록의 마이크로초 정밀도가 다릅니다.")
    return round(raw)


def check_arrivals(task, data):
    """발송 시각을 재생하고 실제 발송·응답 완료 시각과 각 요청의 지연을 대조한다."""
    if not isinstance(task, dict) or not isinstance(data, dict):
        raise ValueError("발송 계획과 원본 기록이 필요합니다.")
    keys = {"arrival_seed", "target_us", "sent_us", "finished_us"}
    if "arrival_seed" not in task:
        if keys.intersection(data):
            raise ValueError("시각 분산을 지정하지 않은 측정에 분산 발송 기록이 있습니다.")
        return
    expected = transition_targets_us(task["arrival_seed"])
    n = len(expected)
    if (task.get("kind") != "transition" or type(data.get("arrival_seed")) is not int
            or "offset" in task and (type(task["offset"]) is not int or task["offset"] < 0)
            or data["arrival_seed"] != task["arrival_seed"] or data.get("expired") is not False
            or data.get("schedule_ok") is not True
            or any(type(data.get(k)) is not int or data[k] != n for k in ("sent", "planned"))
            or any(not isinstance(data.get(k), list) or len(data[k]) != n
                   for k in ("records", "target_us", "sent_us", "finished_us"))):
        raise ValueError("연속 전환의 시드·요청 수·발송 시각 기록이 다릅니다.")
    elapsed = _us(data.get("elapsed_s"), SECOND)
    max_lag = _us(data.get("max_send_lag_ms"), 1000)
    if (elapsed < sum(seconds for _, seconds in l4_plan.TRANSITION) * SECOND
            or max_lag > SECOND or "arrival_us" in data and (
                data["arrival_us"] != data["finished_us"] or any(type(v) is not int for v in data["arrival_us"]))):
        raise ValueError("전환 경과 시간 또는 최대 발송 지연이 다릅니다.")
    previous = worst = 0
    for i, (target, sent, finished, row) in enumerate(zip(
            data["target_us"], data["sent_us"], data["finished_us"], data["records"], strict=True)):
        if (any(type(v) is not int for v in (target, sent, finished)) or target != expected[i]
                or not target <= sent <= finished <= elapsed or sent < previous or sent - target > SECOND):
            raise ValueError("계획과 다른 발송 순서 또는 측정 시간 밖의 요청입니다.")
        # 발송·완료·응답 지연을 각각 반올림하므로 두 시각의 차에는 최대 1µs 차이가 난다.
        if (not isinstance(row, (tuple, list)) or len(row) != 5
                or type(row[0]) is not int or not 0 <= row[0] < l4_plan.COUNT
                or type(row[1]) is not int or not (row[1] == 0 or 100 <= row[1] <= 599)
                or row[1] != 0 and finished - sent > TIMEOUT * SECOND
                or "offset" in task and row[0] != (task["offset"] + i) % l4_plan.COUNT
                or abs(finished - sent - _us(row[2], 1000)) > 1):
            raise ValueError("원본 사진 순번 또는 개별 응답 지연이 다릅니다.")
        worst = max(worst, sent - target)
        previous = sent
    if abs(max_lag - worst) > 1:
        raise ValueError("개별 발송 지연과 최대 지연이 일치하지 않습니다.")


def _coordinates(raw, rid):
    try:
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get("request_id") != rid:
            return None, None
        xy, xyz = data.get("keypoints_2d"), data.get("keypoints_3d")
        for points, width in ((xy, 2), (xyz, 3)):
            if not isinstance(points, list) or len(points) != 133:
                return None, None
            for point in points:
                if (not isinstance(point, list) or len(point) != width
                        or not all(type(v) in (int, float) and math.isfinite(v) for v in point)):
                    return None, None
        return xy, xyz
    except (ValueError, OverflowError, RecursionError):
        return None, None


async def _post(session, url, blob, index, ordinal, target, deadline, *, start=None, trace_sent=False):
    # JPEG 주석의 길이 필드에는 길이 자체의 2바이트도 포함한다.
    body = b"".join((blob[:2], b"\xff\xfe\x00\x12", os.urandom(16), memoryview(blob)[2:]))
    rid = f"p0-{ordinal}"
    headers = {"Content-Type": "image/jpeg", "X-Request-Id": rid}
    sent = time.monotonic()
    if sent >= deadline:
        return None
    # aiohttp가 긴 제한 시간을 다음 정수 초로 올림하지 않도록 한다.
    timeout = aiohttp.ClientTimeout(total=min(TIMEOUT, deadline - sent), ceil_threshold=TIMEOUT + 1)
    xy = xyz = None
    try:
        async with session.post(url, headers=headers, data=body, timeout=timeout,
                                allow_redirects=False) as response:
            status = response.status
            raw = await response.read()
            if status == 200:
                xy, xyz = _coordinates(raw, rid)
    except (aiohttp.ClientError, asyncio.TimeoutError):
        status = 0
    finished = time.monotonic()
    if finished - sent > TIMEOUT or finished >= deadline:
        status, xy, xyz = 0, None, None
    data = [index, status, round((finished - sent) * 1000, 3), xy, xyz], sent - target
    if start is None:
        return data
    timed = (*data, round((finished - start) * SECOND))
    return (*timed, round((sent - start) * SECOND)) if trace_sent else timed


def _targets(schedule):
    # 이전 구간의 응답 완료 시각과 무관하게 최초 기준 시각에서 다음 구간을 시작한다.
    elapsed = 0
    for rate, duration in schedule:
        for index in range(int(rate * duration)):
            yield elapsed + index / rate
        elapsed += duration


async def run_stage(model, decode, blobs, *, batch, queue, overload_wait_ms, prefetch,
                    rps, seconds, deadline, offset=0, rate_schedule=None, two_stage=False,
                    low_model=None, admission_ms=0, warmup=None, pose_warmup=None, on_ready=None,
                    trace_batches=False, trace_steps=False, arrival_seed=None):
    """발송 순서대로 사진 번호, HTTP 상태, 지연과 좌표를 반환한다. 전송 실패와 시간 초과는 상태 0이다.

    rate_schedule이 있으면 rps와 seconds 대신 (초당 요청 수, 지속 시간) 구간들을 연속 실행한다.
    지정된 전환의 arrival_seed가 있으면 같은 창의 요청 수와 사진 순서를 유지하고 시각만 분산한다.
    """
    if (not 1 <= len(blobs) <= 1000 or not all(isinstance(b, bytes) and b.startswith(b"\xff\xd8") for b in blobs)
            or not isinstance(offset, int) or offset < 0):
        raise ValueError("JPEG 1~1000장과 음수가 아닌 시작 위치가 필요합니다.")
    schedule = ((rps, seconds),) if rate_schedule is None else tuple(rate_schedule)
    if not schedule or math.isnan(deadline):
        raise ValueError("유효한 종료 시각과 한 구간 이상의 부하가 필요합니다.")
    planned = seconds = 0
    for segment in schedule:
        if not isinstance(segment, (list, tuple)) or len(segment) != 2:
            raise ValueError("각 구간에 초당 요청 수와 지속 시간이 필요합니다.")
        rate, duration = segment
        if (any(not isinstance(v, (int, float)) or v <= 0 for v in segment)
                or not math.isfinite(rate * duration) or rate * duration < 1):
            raise ValueError("구간마다 최소 한 건 이상의 요청이 필요합니다.")
        planned += int(rate * duration)
        seconds += duration
    targets = None
    if arrival_seed is not None:
        if tuple(map(tuple, schedule)) != l4_plan.TRANSITION:
            raise ValueError("시각 분산은 지정된 3단계 연속 전환에만 적용합니다.")
        targets = transition_targets_us(arrival_seed)
    batches = Counter()
    lanes = Counter()
    if type(two_stage) is not bool or (two_stage and (prefetch or queue not in (1, 2))):
        raise ValueError("단계별 실행은 선행 처리 없이 추가 대기 한두 배치에서 지원합니다.")
    pipeline = DetectionPipeline(model) if prefetch else None
    detector = model.detect_people if two_stage else None
    forward = model.estimate_poses if two_stage else (pipeline or model)
    observer = None
    if trace_steps:
        if pipeline or low_model is not None:
            raise ValueError("단계 계측은 단일 엔진 구성에서만 지원합니다.")
        if __package__:
            from .flow_stats import Observer
        else:
            from flow_stats import Observer
        observer = Observer()
        if two_stage:
            detector = observer.wrap(detector, "det")
        forward = observer.wrap(forward, "pose" if two_stage else "model")

    def predict(images):
        batches[len(images)] += 1
        if low_model is not None:
            lanes["fp16"] += len(images)
        return forward(images)

    def low_predict(images):
        if not 1 <= len(images) <= 2:
            raise ValueError("저부하 FP32의 배치가 두 장을 초과했습니다.")
        batches[len(images)] += 1
        lanes["fp32"] += len(images)
        return low_model(images)

    per_request = bytearray(planned) if trace_batches else None

    def remember(rid, size):
        # 요청 본문, 좌표, 사진 내용과 무관한 발송 순번만 보존한다.
        ordinal = int(rid.removeprefix("p0-"))
        if not 0 <= ordinal < planned or per_request[ordinal] or not 1 <= size <= batch:
            raise ValueError("실제 요청의 배치 집계가 일치하지 않습니다.")
        per_request[ordinal] = size

    backlog = {"track_backlog": True} if getattr(model, "track_backlog", False) is True else {}
    app = create_app(predict, decode, pipeline=pipeline, batch_size=batch, pending_batches=queue,
                     on_arrival=getattr(model, "on_arrival", None),
                     on_batch=remember if trace_batches else None,
                     on_timing=observer.on_timing if observer else None,
                     overload_wait_ms=overload_wait_ms, detect=detector,
                     admission_ms=admission_ms, warmup=warmup, pose_warmup=pose_warmup,
                     low_predict=low_predict if low_model is not None else None, **backlog)
    tasks = []
    results = []
    started = finished = setup_start = time.monotonic()
    ready_s = None
    if started < deadline:
        async with TestServer(app, host="127.0.0.1") as server:
            # 실제 서빙 스레드에서의 예열은 따로 기록한다. 원래 종료 시각은 연장하지 않는다.
            ready_s = time.monotonic() - setup_start
            if on_ready is not None:
                on_ready()
            url = server.make_url("/infer")
            async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as session:
                started = time.monotonic()
                try:
                    delays = _targets(schedule) if targets is None else (t / SECOND for t in targets)
                    timing = dict(start=started, trace_sent=True) if targets is not None else dict(
                        start=started if trace_steps else None)
                    for ordinal, delay in enumerate(delays):
                        target = started + delay
                        if target >= deadline:
                            break
                        # 즉시 실행할 요청이 밀려 있어도 앞서 등록한 작업의 발송을 막지 않는다.
                        await asyncio.sleep(max(0, target - time.monotonic()))
                        if targets is not None:
                            # 타이머가 한 틱 일찍 깨어나도 상대 시각보다 먼저 발송하지 않는다.
                            while (remaining := target - time.monotonic()) > 0:
                                await asyncio.sleep(remaining)
                        if time.monotonic() >= deadline:
                            break
                        index = (offset + ordinal) % len(blobs)
                        tasks.append(asyncio.create_task(_post(session, url, blobs[index], index, ordinal,
                                                               target, deadline, **timing)))
                    # 완료 순서가 바뀌어도 사진 번호와 응답 좌표의 대응을 보존한다.
                    results = await asyncio.gather(*tasks)
                    finished = time.monotonic()
                finally:
                    for task in tasks:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
    records = [result[0] for result in results if result is not None]
    lag = max((result[1] for result in results if result is not None), default=0)
    expired = len(records) < planned or finished >= deadline
    extra = {"request_batches": list(per_request)} if trace_batches else {}
    if observer is not None:
        extra["arrival_us"] = [r[2] for r in results if r is not None]
        extra["step_times"] = observer.summary()
    if targets is not None and len(records) == planned:
        # 누락으로 순번이 달라진 기록에 시각을 끼워 맞추지 않는다. 실제 발송과 응답 완료는 별도다.
        extra.update(arrival_seed=arrival_seed, target_us=targets,
                     sent_us=[r[3] for r in results], finished_us=[r[2] for r in results])
    return dict(records=records, sent=len(records), planned=planned, batches=dict(batches), lanes=dict(lanes),
                **extra,
                schedule_ok=not expired and lag <= 1, expired=expired,
                status_codes=dict(Counter(row[1] for row in records)), max_send_lag_ms=round(lag * 1000, 3),
                ready_s=ready_s, admission_ms=admission_ms,
                elapsed_s=round(max(0 if expired else seconds, finished - started), 6))
