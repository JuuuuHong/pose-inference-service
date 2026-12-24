"""한 대의 루프백 배처에 8대 중 한 대의 연속 부하를 보낸다. 기본 동작은 계획 출력이다."""
import argparse
from array import array
import asyncio
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time


HERE = Path(__file__).resolve().parent
WORKERS = 8
SEED = 233
POLICIES = ("static", "split", "overload", "adaptive8")
# 연습 도구의 과거 4단계 시간표 대신 과제 명세 9장의 구간명·초·전체 요청 수·집계 여부를 쓴다.
FULL = (("warmup", 120, 200, False), ("1", 300, 500, True), ("2", 540, 9000, True),
        ("3", 300, 50000, True), ("4", 300, 500000, True), ("5", 300, 1800000, True),
        ("idle", 360, 600, False))
# 축약 검사는 모든 워커가 구간마다 적어도 한 요청을 받도록 한다.
QUICK = tuple((name, 1, max(WORKERS, round(count / seconds)), included)
              for name, seconds, count, included in FULL)


@lru_cache(maxsize=1)
def reference():
    if __package__:
        from .practice_loadtool_v1 import loadtool
    else:
        from practice_loadtool_v1 import loadtool
    return loadtool


@dataclass(frozen=True)
class Segment:
    name: str
    seconds: int
    count: int
    included: bool
    start: int
    base: int
    first: int

    def before(self, second):
        # 경계와 같은 시각의 요청은 다음 구간에 속한다. 나눗셈은 정수로 처리한다.
        stop = (second * self.count + self.seconds - 1) // self.seconds
        return len(range(self.first, stop, WORKERS))

    def targets(self):
        for index in range(self.first, self.count, WORKERS):
            yield self.base + index, self.start + index * self.seconds / self.count, index * self.seconds // self.count


def segments(worker_index, stages=FULL):
    if type(worker_index) is not int or not 0 <= worker_index < WORKERS:
        raise ValueError("워커 번호는 0~7이어야 합니다.")
    start = base = 0
    result = []
    for name, seconds, count, included in stages:
        if type(seconds) is not int or type(count) is not int or min(seconds, count) < 1:
            raise ValueError("구간 시간과 요청 수는 양의 정수여야 합니다.")
        result.append(Segment(name, seconds, count, included, start, base, (worker_index - base) % WORKERS))
        start += seconds
        base += count
    if not result:
        raise ValueError("최소 한 구간이 필요합니다.")
    return result


def describe(worker_index, stages=FULL):
    parts = segments(worker_index, stages)
    rows = [dict(stage=s.name, start_s=s.start, seconds=s.seconds, included=s.included,
                 global_planned=s.count, planned=s.before(s.seconds)) for s in parts]
    return dict(mode="full" if stages == FULL else "quick" if stages == QUICK else "custom",
                worker_index=worker_index, workers=WORKERS, seconds=sum(s.seconds for s in parts),
                global_measured=sum(s.count for s in parts if s.included),
                planned=sum(r["planned"] for r in rows),
                measured_planned=sum(r["planned"] for r in rows if r["included"]), stages=rows)


class Stats:
    """응답 본문과 요청 객체를 버리고 정답의 지연만 8바이트씩 보관한다."""

    def __init__(self, planned):
        self.planned = planned
        self.sent = self.late = self.dropped = 0
        self.max_lag = 0.
        self.outcomes = Counter()
        self.status = Counter()
        self.ok_ms = array("d")
        self.cached = None

    def start(self, lag):
        self.sent += 1
        self.late += lag > 1
        self.max_lag = max(self.max_lag, lag)

    def finish(self, outcome, status, ms):
        self.outcomes[outcome] += 1
        if status:
            self.status[status] += 1
        if outcome == "ok":
            self.ok_ms.append(ms)
            self.cached = None

    def report(self, *, latency=True):
        counts = {k: self.outcomes[k] for k in reference().OUTCOMES}
        finished = sum(counts.values())
        ok = counts["ok"]
        wrong = counts["wrong"] + counts["bad_format"] + counts["id_mismatch"]
        judged = ok + wrong
        row = dict(planned=self.planned, sent=self.sent, pending=self.sent - finished, finished=finished,
                   unsent=self.planned - self.sent, dropped_capacity=self.dropped,
                   late_over_1s=self.late, max_send_lag_ms=round(self.max_lag * 1000, 3),
                   schedule_ok=self.sent == self.planned and not self.late,
                   counts=counts, status_codes=dict(self.status), http_503=self.status[503],
                   http_504=self.status[504], correct=ok, wrong=wrong, judged=judged,
                   failed=finished - judged, accuracy=ok / judged if judged else None,
                   success_rate=ok / self.sent if self.sent else None)
        if latency:
            if self.cached is None:
                ordered = sorted(self.ok_ms)
                self.cached = {f"p{q}_ms": round(reference().pct(ordered, q), 3) if ordered else None
                               for q in (50, 95, 99)}
            row.update(self.cached)
        return row


def judge(raw, rid, expected, tolerance):
    try:
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get("request_id") is None:
            return "bad_format"
        if data["request_id"] != rid:
            return "id_mismatch"
        for field, width in (("keypoints_2d", 2), ("keypoints_3d", 3)):
            points = data.get(field)
            if not isinstance(points, list) or len(points) != reference().NUM_KEYPOINTS:
                return "bad_format"
            for point in points:
                if (not isinstance(point, list) or len(point) != width
                        or not all(type(v) in (int, float) and math.isfinite(v) for v in point)):
                    return "bad_format"
        return reference().check_answer(data, expected, tolerance)[0]
    except (ValueError, OverflowError, RecursionError):
        return "bad_format"


async def _post(session, url, item, tolerance, rid, target, groups):
    import aiohttp

    tool = reference()
    jpeg, expected = item
    raw = jpeg.read_bytes() if isinstance(jpeg, Path) else jpeg
    body = tool.with_random_comment(raw)
    del raw
    headers = {"Content-Type": "image/jpeg", "X-Request-Id": rid}
    timeout = aiohttp.ClientTimeout(total=tool.TIMEOUT_SEC, ceil_threshold=tool.TIMEOUT_SEC + 1)
    sent = time.monotonic()
    for group in groups:
        group.start(sent - target)
    status = 0
    try:
        async with session.post(url, data=body, headers=headers, timeout=timeout, allow_redirects=False) as response:
            status = response.status
            reply = await response.read()
            outcome = judge(reply, rid, expected, tolerance) if status == 200 else "http_error"
    except asyncio.TimeoutError:
        outcome = "timeout"
    except (aiohttp.ClientError, OSError):
        outcome = "conn_error"
    elapsed = time.monotonic() - sent
    # 만료된 200은 좌표의 일치 여부와 무관하게 정확도 분모에서 제외한다.
    if elapsed > tool.TIMEOUT_SEC:
        outcome = "timeout"
    for group in groups:
        group.finish(outcome, status, elapsed * 1000)


def save(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        json.dump(data, stream, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
        stream.flush()
        os.fsync(stream.fileno())
    Path(stream.name).replace(path)


def check_policy(policy, batch, queue):
    if (policy not in POLICIES or type(queue) is not int or not 0 <= queue <= 3
            or policy == "split" and queue not in (1, 2)
            or policy == "overload" and queue != 0
            or policy == "adaptive8" and (batch, queue) != (8, 0)):
        raise ValueError("단계 분리는 추가 배치 1~2, 포화 대기는 0, 적응형은 최대 8장과 추가 배치 0이 필요합니다.")


async def run(model, decode, items, tolerance, *, worker_index=0, stages=FULL, batch=4, queue=1,
              interval=10, max_inflight=128, out=None, metadata=None, policy="static", low_model=None,
              admission_ms=0):
    import aiohttp
    from aiohttp.test_utils import TestServer
    sys.path.insert(0, str(HERE.parent / "inference"))
    from server import create_app

    if not items or any(expected is None for _, expected in items):
        raise ValueError("모든 사진에 연습 정답이 필요합니다.")
    if type(interval) is not int or interval < 1 or not 1 <= max_inflight <= 512:
        raise ValueError("요약 주기와 동시 전송 한도를 확인하세요.")
    check_policy(policy, batch, queue)
    if (policy == "adaptive8") != (low_model is not None):
        raise ValueError("적응형 실행에만 별도 저부하 모델을 전달해야 합니다.")
    parts = segments(worker_index, stages)
    plan = describe(worker_index, stages)
    stats = [Stats(row["planned"]) for row in plan["stages"]]
    windows = []
    for part in parts:
        windows.append([Stats(part.before(min(t + interval, part.seconds)) - part.before(t))
                        for t in range(0, part.seconds, interval)])
    measured = Stats(plan["measured_planned"])
    batches = Counter()
    lanes = Counter()
    pending = set()
    peak = 0
    started = time.monotonic()

    def predict(images):
        batches[len(images)] += 1
        lanes["main"] += len(images)
        if policy == "split":
            return model.estimate_poses(images)
        return model(images)

    def low_predict(images):
        batches[len(images)] += 1
        lanes["low"] += len(images)
        return low_model(images)

    def snapshot(state):
        elapsed = time.monotonic() - started
        rows, periods = [], []
        for part, config, group, buckets in zip(parts, plan["stages"], stats, windows, strict=True):
            rows.append({**config, **group.report(latency=state != "running" or elapsed >= part.start + part.seconds)})
            for index, window in enumerate(buckets):
                offset = index * interval
                if part.start + offset <= elapsed:
                    periods.append(dict(stage=part.name, start_s=part.start + offset,
                                        seconds=min(interval, part.seconds - offset), **window.report()))
        complete = state == "finished" and all(r["pending"] == 0 for r in rows)
        valid = complete and all(r["schedule_ok"] for r in rows)
        return dict(plan=plan, state=state, elapsed_s=round(elapsed, 4), settings=metadata or {},
                    policy=policy, lanes=dict(lanes), retries=dict(getattr(model, "calls", {})),
                    batch=batch, queue=queue, admission_ms=admission_ms, interval_s=interval, batches=dict(batches),
                    max_inflight=max_inflight, peak_inflight=peak, schedule_ok=valid,
                    all_correct=valid and all(r["correct"] == r["planned"] for r in rows),
                    measured=measured.report(latency=state != "running"), stages=rows, windows=periods)

    async def wait_until(offset):
        nonlocal next_write
        while out is not None and next_write <= offset:
            await asyncio.sleep(max(0, started + next_write - time.monotonic()))
            # 저장 중 취소돼도 이전 요약이 뒤늦게 중단 기록을 덮어쓰지 않게 한다.
            writing = asyncio.create_task(asyncio.to_thread(save, out, snapshot("running")))
            try:
                await asyncio.shield(writing)
            finally:
                await writing
            next_write += interval
        await asyncio.sleep(max(0, started + offset - time.monotonic()))

    app = create_app(predict, decode, batch_size=batch, pending_batches=queue,
                     admission_ms=admission_ms,
                     detect=model.detect_people if policy == "split" else None,
                     overload_wait_ms=35 if policy in ("adaptive8", "overload") else 0,
                     low_predict=low_predict if policy == "adaptive8" else None)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.touch(exist_ok=False)
        save(out, snapshot("running"))
    try:
        # 루프백 서버 하나와 클라이언트 하나를 맨 마지막 응답까지 유지한다.
        async with TestServer(app, host="127.0.0.1") as server:
            url = server.make_url("/infer")
            async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as session:
                started = time.monotonic()
                next_write = interval
                try:
                    for part, group, buckets in zip(parts, stats, windows, strict=True):
                        for ordinal, delay, second in part.targets():
                            await wait_until(delay)
                            for task in tuple(pending):
                                if task.done():
                                    pending.remove(task)
                                    task.result()
                            groups = (group, buckets[second // interval])
                            if part.included:
                                groups += (measured,)
                            if len(pending) >= max_inflight:
                                # 응답을 기다려 발송률을 조절하면 손실이 감춰지므로 미발송으로 센다.
                                for counter in groups:
                                    counter.dropped += 1
                                continue
                            # 전체 번호를 그대로 쓰면 워커마다 사진 125장만 반복된다.
                            item = items[((ordinal // WORKERS) * 7919 + worker_index) % len(items)]
                            task = asyncio.create_task(_post(session, url, item, tolerance, f"p{worker_index}-{ordinal}",
                                                             started + delay, groups))
                            pending.add(task)
                            peak = max(peak, len(pending))
                    await wait_until(plan["seconds"])
                    await asyncio.gather(*pending)
                finally:
                    for task in pending:
                        task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
    except BaseException as error:
        if out is not None:
            save(out, dict(snapshot("interrupted"), error=type(error).__name__))
        raise
    report = snapshot("finished")
    if out is not None:
        save(out, report)
    return report


def metal(batch, compact, policy, guard, pose_head, adaptive_fp32=False):
    sys.path.insert(0, str(HERE))
    from verify_data import DATA, verify
    from metal_bench import CompactMetal, MetalModel, decode_jpeg, torch

    with redirect_stdout(sys.stderr):
        verify()
    items, tolerance = reference().load_answers(DATA / "practice_answers_v1.jsonl", DATA / "coco_practice_v1/images")
    random.Random(SEED).shuffle(items)
    torch.set_num_threads(1)
    started = time.monotonic()
    factory = CompactMetal if compact else MetalModel
    low = None
    if adaptive_fp32:
        if policy != "adaptive8" or guard or pose_head:
            raise ValueError("동일한 FP32 경로는 다른 정밀도 설정 없이 적응형 배치에서만 사용합니다.")
        model = low = factory()
    elif policy == "adaptive8":
        from metal_confidence import Observed, Retry
        low = factory()
        model = (Observed if guard else factory)(["pose"], True, {"det": "features"})
    else:
        model = factory(scopes={"pose": "head"} if pose_head else None)
    sample = [decode_jpeg(path.read_bytes()) for path, _ in items[:batch]]
    for runner, limit in ((model, batch), (None if low is model else low, batch if guard else 2)):
        if runner is None:
            continue
        for _ in range(3):
            runner(sample[:1])
        for size in range(2, limit + 1):
            runner(sample[:size])
        if compact:
            runner.release_stats()
    precision = "mixed" if low is not None and low is not model else "pose_head" if pose_head else "fp32"
    info = dict(device="mps", precision=precision, compact=compact, torch=str(torch.__version__), guard=guard,
                seed=SEED, photos=len(items), startup_s=round(time.monotonic() - started, 3),
                output_dtypes=model.dtypes)
    if guard:
        model = Retry(model, low, guard)
    return model, decode_jpeg, items, tolerance, info, low


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metal", action="store_true", help="맥 내장 GPU와 연습 사진을 사용해 실제로 실행")
    parser.add_argument("--compact", action="store_true", help="검출과 관절 출력을 GPU에서 축약")
    parser.add_argument("--policy", choices=POLICIES, default="static")
    parser.add_argument("--adaptive-fp32", action="store_true", help="FP32 모델 하나로 배치 크기 전환만 비교")
    parser.add_argument("--guard", choices=("weak", "cautious", "strict"), help="적응형 고부하에서 FP32 재추론")
    parser.add_argument("--pose-head", action="store_true", help="관절 모델의 마지막 합성곱 세 개만 FP16")
    parser.add_argument("--quick", action="store_true", help="각 단계 1초의 별도 축약 점검")
    parser.add_argument("--worker-index", type=int, choices=range(WORKERS), default=0)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--queue", type=int, choices=(0, 1), default=1)
    parser.add_argument("--admission-ms", type=int, default=0, help="포화 시 디코딩 전 최신 한 건만 기다리는 시간")
    parser.add_argument("--interval", type=int, choices=(10, 60), default=10)
    parser.add_argument("--max-inflight", type=int, default=128)
    parser.add_argument("--out", type=Path, help="요약을 저장할 새 JSON 파일")
    opts = parser.parse_args(args)
    if not 0 <= opts.admission_ms <= 2000:
        parser.error("추가 접수 대기는 0~2,000ms로 지정하세요.")
    if not 1 <= opts.batch <= 32 or not 1 <= opts.max_inflight <= 512:
        parser.error("배치 1~32와 동시 전송 1~512를 지정하세요.")
    try:
        check_policy(opts.policy, opts.batch, opts.queue)
    except ValueError as exc:
        parser.error(str(exc))
    if opts.guard and (opts.policy != "adaptive8" or not opts.compact):
        parser.error("재추론 비교에는 적응형 정책과 --compact가 필요합니다.")
    if opts.pose_head and opts.policy == "adaptive8":
        parser.error("고정된 부분 정밀도와 적응형 전환은 따로 측정하세요.")
    if opts.adaptive_fp32 and (opts.policy != "adaptive8" or opts.guard):
        parser.error("--adaptive-fp32는 --policy adaptive8에서 --guard 없이 사용하세요.")
    stages = QUICK if opts.quick else FULL
    if not opts.metal:
        print(json.dumps(dict(plan=describe(opts.worker_index, stages), batch=opts.batch, queue=opts.queue,
                              policy=opts.policy, guard=opts.guard, pose_head=opts.pose_head,
                              adaptive_fp32=opts.adaptive_fp32, admission_ms=opts.admission_ms)))
        return 0
    if opts.out is None or opts.out.exists():
        parser.error("실행하려면 --out으로 새 JSON 파일 경로를 지정하세요.")
    model, decode, items, tolerance, info, low = metal(opts.batch, opts.compact, opts.policy, opts.guard,
                                                      opts.pose_head, opts.adaptive_fp32)
    report = asyncio.run(run(model, decode, items, tolerance, worker_index=opts.worker_index,
                             stages=stages, batch=opts.batch, queue=opts.queue, interval=opts.interval,
                             max_inflight=opts.max_inflight, out=opts.out, metadata=info,
                             policy=opts.policy, low_model=low, admission_ms=opts.admission_ms))
    print(json.dumps({k: v for k, v in report.items() if k != "windows"}, allow_nan=False))
    return 2 if not report["schedule_ok"] else 0 if report["all_correct"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
