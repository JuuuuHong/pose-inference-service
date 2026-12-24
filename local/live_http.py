"""같은 VM의 127.0.0.1:8080 배포 후보만 검사한다. 정답 파일은 읽지 않는다."""
import argparse
import asyncio
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import aiohttp

# 개발 환경에서만 분리된 서버 모듈 위치를 추가한다. 독립 클라이언트에는 같은 폴더의 모듈을 쓴다.
_source = Path(__file__).resolve()
if not _source.with_name("pipeline.py").is_file():
    sys.path.append(str(_source.parents[1] / "inference"))

import l4_http as http
import l4_plan as plan
import l4_sweep as sweep


NS = 1_000_000_000
READY_SECONDS = 600
HEALTH_SECONDS = 2
PROBE_SECONDS = 5
INFER = "http://127.0.0.1:8080/infer"
HEALTH = "http://127.0.0.1:8080/health"
SOI = b"\xff\xd8"
COM = b"\xff\xfe\x00\x12"
VERSION = 1


def stages():
    # 구간은 한 시각을 기준으로 차례로 시작한다. 앞 구간의 미완료 응답을 기다리지 않는다.
    rates, offsets = dict(plan.RATES), plan.offsets()
    result = [("low", 10, 100, 0)]
    offset = offsets["transition"]
    for label, (rate, seconds) in zip(("before", "loss", "return"), plan.TRANSITION, strict=True):
        result.append((label, rate, seconds, offset))
        offset = (offset + rate * seconds) % plan.COUNT
    result.extend((name, rates[name], 10, offsets[name]) for name in ("high", "peak"))
    result.append(("recovery", rates["return"], 10, offsets["return"]))
    return result


def targets():
    ordinal = start = 0
    for label, rate, seconds, offset in stages():
        for i, delay in enumerate(http._targets(((rate, seconds),))):
            yield label, ordinal, (offset+i) % plan.COUNT, start + round(delay * NS)
            ordinal += 1
        start += seconds * NS


def digest(blobs):
    # JPEG 주석의 난수가 달라져도 원본 사진 순서는 일치해야 한다.
    fingerprint = hashlib.sha256()
    for blob in blobs:
        if not blob.startswith(SOI) or len(blob) <= 2:
            raise ValueError("JPEG 입력이 아닙니다.")
        pos = 2
        while blob.startswith(COM, pos):
            pos += 20
        if pos >= len(blob):
            raise ValueError("입력의 JPEG 주석을 확인하세요.")
        fingerprint.update(hashlib.sha256(memoryview(blob)[pos:]).digest())
    return fingerprint.hexdigest()


def samples(folder):
    expected = [f"{i:04d}.jpg" for i in range(plan.COUNT)]
    if folder.is_symlink() or not folder.is_dir() or sorted(p.name for p in folder.iterdir()) != expected:
        raise ValueError("순서대로 번호를 매긴 연습 사진 1,000장이 필요합니다.")
    blobs = []
    for name in expected:
        path = folder / name
        if path.is_symlink() or not path.is_file() or not 2 < path.stat().st_size <= 10*1024**2 - 20:
            raise ValueError("일반 JPEG 파일이 필요합니다.")
        packed = path.read_bytes()
        # 묶음을 만들 때 넣은 20바이트만 벗긴다. 발송할 때마다 새 주석을 한 번만 붙인다.
        if not packed.startswith(SOI + COM) or len(packed) <= 22:
            raise ValueError("묶음을 만들 때 지정한 JPEG 주석이 없습니다.")
        blobs.append(SOI + packed[22:])
    return blobs, digest(blobs)


def _decode(raw, rid):
    xy, xyz = http._coordinates(raw, rid)
    if xy is not None:
        return "ok", xy, xyz
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError, OverflowError):
        data = None
    reason = "id_mismatch" if isinstance(data, dict) and data.get("request_id") != rid else "format"
    return reason, None, None


async def _wait(until):
    while (remaining := until - time.monotonic_ns()) > 0:
        await asyncio.sleep(remaining / NS)


async def _exchange(session, origin, cutoff, body=None, rid=None):
    """본문·헤더·예외 문자열을 기록하지 않는다. 전송 실패와 시간 초과는 사유를 따로 남긴다."""
    sent = time.monotonic_ns()
    if sent >= cutoff:
        return None
    health = body is None
    limit = HEALTH_SECONDS if health else http.TIMEOUT
    timeout = aiohttp.ClientTimeout(total=min(limit, (cutoff-sent)/NS), ceil_threshold=limit+1)
    status, reason, xy, xyz = 0, "transport", None, None
    try:
        if health:
            request = session.get(HEALTH, allow_redirects=False, timeout=timeout)
        else:
            headers = {"Content-Type": "image/jpeg", "X-Request-Id": rid}
            request = session.post(INFER, data=body, headers=headers, allow_redirects=False, timeout=timeout)
        async with request as response:
            raw = await response.read()
            status = response.status
            if status != 200:
                reason = "http"
            elif health:
                reason = "ok"
            else:
                reason, xy, xyz = _decode(raw, rid)
    except asyncio.TimeoutError:
        status, reason = 0, "timeout" if cutoff-sent >= limit*NS else "deadline"
    except (aiohttp.ClientError, OSError):
        status, reason = 0, "transport"
    end = time.monotonic_ns()
    if end >= cutoff or end - sent > limit*NS:
        status, reason, xy, xyz = 0, "deadline" if end >= cutoff else "timeout", None, None
    return [sent-origin, end-origin, status, reason, xy, xyz]


async def _startup(session, origin, cutoff):
    attempts = []
    while time.monotonic_ns() < cutoff:
        row = await _exchange(session, origin, cutoff)
        if row is None:
            break
        attempts.append(row[:4])
        if row[2] == 200:
            break
        await _wait(min(cutoff, time.monotonic_ns() + NS))
    return attempts


async def _probes(session, origin, base, cutoff):
    observations = []
    duration = sum(row[2] for row in stages())
    for delay in range(0, duration+1, PROBE_SECONDS):
        target = base + delay*NS
        if target >= cutoff:
            break
        await _wait(target)
        row = await _exchange(session, origin, cutoff)
        if row is None:
            break
        observations.append([target-origin, *row[:4]])
    return observations


async def _post(session, origin, cutoff, nonce, blob, ordinal, index, target):
    # 같은 사진도 요청마다 새 본문과 ID를 쓴다.
    body = b"".join((SOI, COM, os.urandom(16), memoryview(blob)[2:]))
    row = await _exchange(session, origin, cutoff, body, f"{nonce}-{ordinal}")
    if row is None:
        return None
    # 순번·사진 번호·목표·발송·완료(기동 기준 ns)·HTTP 상태·형식 판정·좌표 두 쌍.
    return [ordinal, index, target-origin, *row]


async def _traffic(infer, health, blobs, origin, base, cutoff):
    nonce = os.urandom(12).hex()
    requests = []
    checks = asyncio.create_task(_probes(health, origin, base, cutoff))
    try:
        for stage, ordinal, index, offset in targets():
            target = base + offset
            if target >= cutoff:
                break
            await _wait(target)
            if time.monotonic_ns() >= cutoff:
                break
            task = asyncio.create_task(_post(infer, origin, cutoff, nonce, blobs[index], ordinal, index, target))
            requests.append((stage, task))
            # 지연된 클라이언트가 미리 생성된 작업의 출발까지 막지 않게 한다.
            if len(requests) % 16 == 0:
                await asyncio.sleep(0)
        await _wait(min(cutoff, base + sum(x[2] for x in stages())*NS))
        await asyncio.gather(checks, *(task for _, task in requests))
        results = {label: [] for label, *_ in stages()}
        for label, task in requests:
            row = task.result()
            if row is not None:
                results[label].append(row)
        return results, checks.result()
    finally:
        active = [task for _, task in requests if not task.done()]
        if not checks.done():
            active.append(checks)
        for task in active:
            task.cancel()
        if active:
            await asyncio.gather(*active, return_exceptions=True)


def sha(path):
    data = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024*1024), b""):
            data.update(chunk)
    return data.hexdigest()


def _write(folder, name, obj):
    path = folder / name
    if path.exists() or path.is_symlink():
        raise ValueError("기존 원본을 변경할 수 없습니다.")
    sweep.save(path, obj)
    return sha(path)


def _stats(startup, base, rows, probes, elapsed_ns, budget_ns):
    planned = sum(rate*seconds for _, rate, seconds, _ in stages())
    total = sum(len(group) for group in rows.values())
    sent = [r for group in rows.values() for r in group]
    lag = max((r[3] - r[2] for r in sent), default=0)
    checks = sum(x[2] for x in stages()) // PROBE_SECONDS + 1
    ready = bool(startup and startup[-1][2] == 200)
    scheduled = ready and total == planned and lag <= NS and elapsed_ns < budget_ns
    healthy = ready and len(probes) == checks and all(p[3] == 200 for p in probes)
    return dict(ready=ready, ready_s=startup[-1][1]/NS if ready else None,
                load_start_s=base/NS if base is not None else None, elapsed_s=elapsed_ns/NS,
                planned=planned, sent=total, unsent=planned-total, schedule_ok=scheduled,
                expired=elapsed_ns >= budget_ns, max_send_lag_ms=lag/1e6 if total else None,
                status_codes=dict(Counter(str(r[5]) for r in sent)), outcomes=dict(Counter(r[6] for r in sent)),
                probe_planned=checks, probe_sent=len(probes), probe_ok=healthy,
                probe_status_codes=dict(Counter(str(p[3]) for p in probes)))


async def collect(sample, out, start_ns, deadline_s):
    if (type(start_ns) is not int or not 0 < start_ns <= time.monotonic_ns()
            or type(deadline_s) is not int or not 1 <= deadline_s <= 1800):
        raise ValueError("같은 호스트의 시작 시각과 측정 제한 시간을 확인하세요.")
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    if out.is_symlink() or not out.is_dir() or any(out.iterdir()):
        raise ValueError("새 측정 폴더 또는 비어 있는 폴더가 필요합니다.")
    cutoff = start_ns + deadline_s*NS
    options = dict(trust_env=False, auto_decompress=False, cookie_jar=aiohttp.DummyCookieJar())
    async with aiohttp.ClientSession(**options) as health:
        # 기동 확인과 JPEG 일괄 읽기를 겹치되 사진 준비 시간은 최초 200 응답 지연에 포함하지 않는다.
        startup, (blobs, signature) = await asyncio.gather(
            _startup(health, start_ns, min(cutoff, start_ns+READY_SECONDS*NS)),
            asyncio.to_thread(samples, sample))
        state = dict(version=VERSION, run=os.urandom(16).hex(), plan=sweep.fingerprint(stages()),
                     inputs=signature, deadline_s=deadline_s)
        hashes = {"startup.gz": _write(out, "startup.gz", dict(state=state, startup=startup))}
        rows, probes, base = {}, [], None
        if startup and startup[-1][2] == 200 and time.monotonic_ns() < cutoff:
            async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), **options) as infer:
                base = time.monotonic_ns() - start_ns
                rows, probes = await _traffic(infer, health, blobs, start_ns, start_ns+base, cutoff)
        elapsed = time.monotonic_ns() - start_ns
    # 전송 시각에 압축 작업이 끼어들지 않게 응답·건강검사를 모두 회수한 뒤 한 구간씩 기록한다.
    stats = _stats(startup, base, rows, probes, elapsed, deadline_s*NS)
    for label, records in rows.items():
        name = label + ".json.gz"
        hashes[name] = _write(out, name, dict(state=state, stage=label, records=records))
    _write(out, "summary.gz", dict(state=state, base_ns=base, elapsed_ns=elapsed,
                                   files=hashes, health=probes, stats=stats))
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, default=Path("sample"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start-ns", type=int, required=True, help="같은 VM에서 컨테이너 시작 직전의 time.monotonic_ns()")
    parser.add_argument("--deadline-s", type=int, default=900, help="기동을 포함한 전체 제한 시간")
    args = parser.parse_args(argv)
    try:
        stats = asyncio.run(collect(args.sample, args.out, args.start_ns, args.deadline_s))
    except (OSError, ValueError, RuntimeError, OverflowError):
        print(json.dumps(dict(status="capture_error")), file=sys.stderr)
        return 2
    print(json.dumps(stats, sort_keys=True, allow_nan=False), flush=True)
    # HTTP 응답의 정답 여부는 이 호스트에서 판정하지 않는다. 503 등은 모두 원본에 포함된다.
    return 0 if stats["schedule_ok"] and stats["probe_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
