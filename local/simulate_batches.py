"""저장된 파일럿 보고서로 균등 분배한 단계별 동적 배치 처리를 모의한다."""
import argparse
import json
import math
from collections import Counter, defaultdict, deque
from pathlib import Path

from batch_capacity import DEADLINE_MS, analyze
from capacity import STAGES
from simulate import percentiles

# 5단계의 1/6 ms 도착 간격과 보고서의 마이크로초 단위를 정수로 다룬다.
TICKS = 3000
LOAD = {name: (rpm, seconds) for name, rpm, seconds in STAGES if name.isdigit()}


def curves(report, latency="mean"):
    groups = defaultdict(list)
    for row in report["results"]:
        if row.get("runtime") != report.get("runtime"):
            raise ValueError("보고서와 개별 실행 환경이 다릅니다.")
        groups[row["profile"], row["precision"]].append(row)
    if not groups:
        raise ValueError("보고서에 실측 결과가 없습니다.")
    for (profile, precision), rows in groups.items():
        # 같은 프로필 안에서 표본, 장치, 스레드와 중복 측정을 검사한다.
        analyze(rows)
        measured = {}
        for row in rows:
            size = row["batch"]
            model = row["full_batch_model"]
            ms = (size * 1000 / model["images_per_second"] if latency == "mean"
                  else model[latency + "_ms"])
            decode = row["decode_ms_per_image"]
            if not math.isfinite(decode) or decode < 0:
                raise ValueError("디코딩 시간을 확인하세요.")
            measured[size] = ms + decode * size
        yield profile, precision, measured


def interpolate(measured):
    sizes = sorted(measured)
    if not sizes or sizes[0] != 1 or sizes[-1] > 32 or any(
            type(k) is not int or not math.isfinite(v) or v <= 0 for k, v in measured.items()):
        raise ValueError("배치 1부터 유효한 양의 실측 시간이 필요합니다.")
    # 장당 처리량 대신 양쪽 실측 배치의 총 소요 시간 사이를 직선으로 잇는다.
    times = dict(measured)
    for lo, hi in zip(sizes, sizes[1:]):
        for i in range(lo + 1, hi):
            times[i] = measured[lo] + (measured[hi] - measured[lo]) * (i - lo) / (hi - lo)
    return times


def worker(count, interval, times, size, wait, capacity, adaptive, timeout, burst, fast=True,
           *, recent_ms=None, recent_wait_ms=35, wait_from="queued"):
    """단일 워커의 도착 묶음을 처리한다. _ms 옵션은 정수 틱으로 바꾼다."""
    if wait_from not in ("queued", "free", "rejected") or not 0 <= recent_wait_ms <= 50:
        raise ValueError("추가 대기의 기산점과 대기 시간(0~50ms)을 확인하세요.")
    if recent_ms is not None:
        if (not 0 < recent_ms <= 1000 or capacity != size
                or (wait_from == "rejected" and (not adaptive or recent_wait_ms == 0))
                or recent_wait_ms * TICKS >= timeout):
            raise ValueError("최근 실행 기준 대기는 추가 큐 없이 유효한 시간 범위에서만 가능합니다.")
        recent = round(recent_ms * TICKS)
        extended = round(recent_wait_ms * TICKS)
    elif wait_from != "queued" or recent_wait_ms != 35:
        raise ValueError("추가 대기를 사용하려면 최근 실행 시간 범위도 지정하세요.")
    pending = deque()
    stats = Counter()
    busy_until = running = 0
    rejected_inflight = False

    def advance(now):
        nonlocal busy_until, running, rejected_inflight
        while pending:
            # 배치를 채운 마지막 요청이 도착하기 전에는 추론을 시작할 수 없다.
            start = max(busy_until, pending[min(size, len(pending)) - 1])
            if start >= now:
                break
            if pending[0] + timeout <= start:
                pending.popleft()
                stats["timeout"] += 1
                continue
            if len(pending) < size:
                # 대기 중 도착이 계속돼도 첫 요청의 대기 한도는 연장하지 않는다.
                if (recent_ms is not None and busy_until and pending[0] <= busy_until + recent
                        and (wait_from != "rejected" or rejected_inflight)):
                    origin = pending[0] if wait_from == "queued" else max(pending[0], busy_until)
                    start = max(start, origin + extended)
                elif not (adaptive and len(pending) == 1):
                    start = max(start, pending[0] + wait)
                if start >= now:
                    break
                if pending[0] + timeout <= start:
                    pending.popleft()
                    stats["timeout"] += 1
                    continue
            rejected_inflight = False
            running = min(size, len(pending))
            stats["batch", running] += 1
            busy_until = start + times[running]
            # 응답이 만료돼도 실행 중인 모델은 완료될 때까지 자리를 차지한다.
            for _ in range(running):
                elapsed = busy_until - pending.popleft()
                if elapsed > timeout:
                    stats["timeout"] += 1
                    if elapsed > DEADLINE_MS * TICKS:
                        stats["over_10s"] += 1
                else:
                    stats["us", round(elapsed * 1000 / TICKS)] += 1
        while pending and pending[0] + timeout <= now:
            pending.popleft()
            stats["timeout"] += 1

    seen = {}
    sent = 0
    while sent < count:
        now = sent * interval
        advance(now)
        if busy_until <= now:
            running = 0
        # 상태와 도착 간격이 같으면 다음 주기도 같다. 마지막 불완전 묶음은 직접 처리한다.
        if fast and len(seen) < 128:
            state = (max(0, busy_until - now), running, tuple(t - now for t in pending))
            if recent_ms is not None:
                # 완료 후 지난 시간과 직전 추론 중의 거절 여부가 다음 배치 대기를 바꾼다.
                state += (busy_until - now if busy_until else None, rejected_inflight)
            if state in seen:
                prev, snapshot = seen[state]
                period = sent - prev
                repeats = (count - sent) // period
                delta = repeats * period * interval
                for key in stats:
                    stats[key] += repeats * (stats[key] - snapshot[key])
                busy_until += delta
                pending = deque(t + delta for t in pending)
                sent += repeats * period
                fast = False
                continue
            seen[state] = sent, stats.copy()
        if fast and running and running + len(pending) == capacity:
            # 과부하에서는 완료 또는 대기 만료 전까지 오는 묶음을 모두 거절한다.
            free = min(busy_until, pending[0] + timeout) if pending else busy_until
            groups = 1 + (free - now - 1) // (interval * burst)
            skipped = min(groups * burst, count - sent)
            stats["rejected"] += skipped
            rejected_inflight = True
            sent += skipped
            continue
        incoming = min(burst, count - sent)
        accepted = min(incoming, capacity - running - len(pending))
        pending.extend([now] * accepted)
        stats["rejected"] += incoming - accepted
        if running and incoming > accepted:
            rejected_inflight = True
        sent += incoming
    advance(math.inf)
    return stats


def simulate(measured, size, workers=8, stage="3", wait_ms=2, queue=1, adaptive=True,
             timeout_ms=9500, burst=1, fast=True, *, recent_ms=None, recent_wait_ms=35, wait_from="queued"):
    times = interpolate(measured)
    if (size not in times or not 1 <= workers <= 8 or stage not in LOAD or queue not in (0, 1)
            or not 0 <= wait_ms <= 50 or not wait_ms < timeout_ms <= DEADLINE_MS or burst < 1):
        raise ValueError("배치 범위, 워커 수, 단계, 대기열과 시간 설정을 확인하세요.")
    ticks = {k: max(1, round(v * TICKS)) for k, v in times.items()}
    rpm, seconds = LOAD[stage]
    total = rpm * seconds // 60
    # 라운드 로빈에서 요청 수가 같은 워커는 시작 시각만 다르므로 한 번만 계산한다.
    base, extra = divmod(total, workers)
    interval = 60000 * TICKS * workers // rpm
    stats = Counter()
    for count, copies in ((base, workers - extra), (base + 1, extra)):
        if copies:
            part = worker(count, interval, ticks, size, round(wait_ms * TICKS), size * (1 + queue),
                          adaptive, round(timeout_ms * TICKS), burst, fast,
                          recent_ms=recent_ms, recent_wait_ms=recent_wait_ms, wait_from=wait_from)
            for key, value in part.items():
                stats[key] += value * copies
    hist = {key[1]: v for key, v in stats.items() if isinstance(key, tuple) and key[0] == "us"}
    batches = {n: stats["batch", n] for n in range(1, size + 1) if stats["batch", n]}
    served = sum(hist.values())
    return dict(workers=workers, max_batch=size, sent=total, within_limit=served,
                fraction=served / total, rejected=stats["rejected"], timeout=stats["timeout"],
                projected_over_10s=stats["over_10s"], latency_ms=percentiles(hist) or None,
                batches=batches, interpolated_images=sum(k * v for k, v in batches.items() if k not in measured))


def compare(report, latency="mean", workers=(8, 7), **options):
    results = []
    for profile, precision, measured in curves(report, latency):
        samples = {r["batch"]: r["full_batch_model"]["samples"] for r in report["results"]
                   if (r["profile"], r["precision"]) == (profile, precision)}
        runs = []
        for n in workers:
            for size in sorted(measured):
                run = simulate(measured, size, workers=n, **options)
                if size == 1:
                    baseline = run["within_limit"]
                run["delta_vs_batch1"] = run["within_limit"] - baseline
                runs.append(run)
        results.append(dict(profile=profile, precision=precision, samples=samples,
                            measured_batch_ms=measured, runs=runs))
    return dict(runtime=report.get("runtime"), latency=latency, settings=options,
                missing=report.get("missing", []), results=results,
                notes=[
                    "각 단계는 빈 워커에서 시작한다. 균등 순환 배정하며 burst는 워커별 동시 도착 수다. 장애 전환은 제외한다.",
                    "실측 평균 또는 지정한 백분위 지연이 반복된다고 가정한다. 표본이 적으면 꼬리 지연은 불확실하다.",
                    "실측 모델 시간에 장당 평균 디코딩을 직렬로 더한다. 미측정 중간 크기는 선형 보간하며 외삽하지 않는다.",
                    "대기 한도와 동시에 도착하면 합류한다. 적응형은 추가 대기가 적용되지 않은 단독 요청을 즉시 처리한다. 전송과 응답 비용은 제외한다.",
                    "timeout은 대기 중 만료를 포함한다. projected_over_10s는 실행을 끝까지 기다렸을 때 10초를 넘길 부분집합이다.",
                    "within_limit은 제한 내 완료한 요청 수다. 정답 여부와 실제 서버의 지연 편차는 반영하지 않는다.",
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--stage", choices=LOAD, default="3")
    parser.add_argument("--workers", nargs="+", type=int, default=[8, 7])
    parser.add_argument("--latency", choices=("mean", "p50", "p95"), default="mean")
    parser.add_argument("--wait-ms", type=float, default=2)
    parser.add_argument("--fixed-wait", dest="adaptive", action="store_false")
    parser.add_argument("--queue", type=int, choices=(0, 1), default=1)
    parser.add_argument("--recent-ms", type=float, default=argparse.SUPPRESS,
                        help="이전 추론 종료 후 추가 대기를 적용할 구간(ms). 큐 0에서만 지원")
    parser.add_argument("--recent-wait-ms", type=float, default=argparse.SUPPRESS,
                        help="최근 실행 시 별도 배치 대기 상한(ms), 기본 35")
    parser.add_argument("--wait-from", choices=("queued", "free", "rejected"), default=argparse.SUPPRESS,
                        help="첫 접수 기준, 직전 종료 이후 기준, 추론 중 거절이 있을 때만 직전 종료 이후 기준")
    parser.add_argument("--burst", type=int, default=1)
    parser.add_argument("--timeout-ms", type=float, default=9500)
    args = vars(parser.parse_args())
    try:
        report = json.loads(args.pop("report").read_text(encoding="utf-8"))
        print(json.dumps(compare(report, **args), indent=2, ensure_ascii=False, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
