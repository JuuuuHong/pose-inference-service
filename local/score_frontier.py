"""명세 2.1의 채점식을 실측 모델 지연과 가상 부하에 적용한다. 외부 요청은 보내지 않는다."""
import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean, median

from capacity import STAGES
from elastic import CapacityPlan, PAST_SCALE_OUT, RESERVE_LOW_PERIODS
from simulate import ALB_HOURLY, GPU_HOURLY
from simulate_batches import LOAD, TICKS, curves, interpolate

SECOND = 1000 * TICKS
WINDOW = 10
SCORED_SECONDS = sum(seconds for _, seconds in LOAD.values())
REQUESTS = sum(rpm * seconds // 60 for rpm, seconds in LOAD.values())


@dataclass
class Window:
    """발송 시각으로 구분한 10초 집계. 정답 히스토그램의 지연 단위는 μs다."""
    sent: int
    correct: Counter = field(default_factory=Counter)
    wrong: int = 0
    rejected: int = 0
    lost: int = 0
    timeout: int = 0

    def checked_count(self):
        counts = (self.sent, self.wrong, self.rejected, self.lost, self.timeout, *self.correct.values())
        if (any(type(n) is not int or n < 0 for n in counts)
                or any(type(us) is not int or not 0 < us <= 10_000_000 for us in self.correct)):
            raise ValueError("발송·판정 수와 정답 지연 범위를 확인하세요.")
        n = sum(self.correct.values())
        if n + self.wrong + self.rejected + self.lost + self.timeout != self.sent:
            raise ValueError("발송 수와 정답·오답·실패 수의 합계가 다릅니다.")
        return n


def percentiles_ms(histogram):
    # 연습용 loadtool.py의 pct와 같은 순위값을 히스토그램에서 구한다.
    count = sum(histogram.values())
    result = {}
    if count:
        ranks = {p: min(count, max(1, round(p / 100 * count + .5))) for p in (50, 95, 99)}
        seen = 0
        for us, n in sorted(histogram.items()):
            seen += n
            for p, rank in ranks.items():
                if seen >= rank:
                    result.setdefault(f"p{p}_ms", us / 1000)
    return result


def grade(stages, fault_stage, fault_at, scored_usd, idle_usd_per_min, *, security=15, operations=5):
    """10장의 항목별 로그식을 그대로 적용한다. 복구 300초의 하한만 명시돼 있다."""
    if (set(stages) != set(LOAD) or fault_stage not in LOAD or type(fault_at) is not int
            or fault_at % WINDOW or not 0 <= fault_at < WINDOW * len(stages[fault_stage])):
        raise ValueError("채점 5단계와 장애 구간·시각을 확인하세요.")
    if (type(security) is not int or not 0 <= security <= 15
            or type(operations) is not int or not 0 <= operations <= 5
            or any(not math.isfinite(x) or x <= 0 for x in (scored_usd, idle_usd_per_min))):
        raise ValueError("보안·운영 규칙 수와 채점·유휴 비용을 확인하세요.")
    stats, histogram, recovery = {}, Counter(), []
    correct = wrong = 0
    for name in LOAD:
        windows = stages[name]
        sent = sum(w.sent for w in windows)
        if not sent:
            raise ValueError("발송 표본이 없는 채점 구간입니다.")
        n = errors = 0
        for i, w in enumerate(windows):
            ok = w.checked_count()
            if name != fault_stage:
                histogram.update(w.correct)
            elif i * WINDOW >= fault_at:
                recovery.append((w.sent, ok))
            n += ok
            errors += w.wrong
        stats[name] = dict(sent=sent, correct=n, wrong=errors, failed=sent - n - errors,
                           rejected=sum(w.rejected for w in windows), lost=sum(w.lost for w in windows),
                           timeout=sum(w.timeout for w in windows), success=n / sent)
        correct += n
        wrong += errors

    # 한 창에서 99%를 정확히 맞춘 경우는 복구 실패가 아니다.
    last_bad = max((i * WINDOW for i, (sent, ok) in enumerate(recovery, 1)
                    if ok * 100 < sent * 99), default=0)
    censored = last_bad == len(recovery) * WINDOW
    normal = [v for k, v in stats.items() if k != fault_stage]
    success = sum(Decimal(v["correct"]) / v["sent"] for v in normal) / len(normal)
    fault = stats[fault_stage]
    accuracy = Decimal(correct) / (correct + wrong) if correct + wrong else None
    latencies = percentiles_ms(histogram)
    per_k = Decimal(str(scored_usd)) * 1000 / correct if correct else None
    eligible = accuracy is not None and correct * 100 >= (correct + wrong) * 95
    points = dict(success=20 * success, accuracy=5 * accuracy if accuracy is not None else None)
    for key in ("p50_ms", "p95_ms", "p99_ms"):
        points[key] = 5 * (1 - Decimal(str(latencies[key])).log10() / 4) if key in latencies else None
    points.update(fault_success=12 * Decimal(fault["correct"]) / fault["sent"],
                  recovery=8 * Decimal(max(0, 300 - last_bad)) / 300,
                  cost=-20 * per_k.log10() / 3 if per_k is not None else None,
                  sustainability=-5 * Decimal(str(idle_usd_per_min)).log10() / 4,
                  security=10 * Decimal(security) / 15, operations=Decimal(operations))
    rounded = {k: v.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) if v is not None else None
               for k, v in points.items()}
    total = conservative = None
    if eligible and None not in rounded.values():
        total = sum(rounded.values())
        # 마지막 창의 성공률이 99% 미만이면 이후의 복구 시점은 관측하지 못했다.
        conservative = total - rounded["recovery"] if censored else total
    return dict(fault_stage=fault_stage, fault_at_s=fault_at, stages=stats, eligible=eligible,
                correct=correct, wrong=wrong, failed=sum(v["failed"] for v in stats.values()),
                accuracy=float(accuracy) if accuracy is not None else None,
                normal_mean_success=float(success), **latencies,
                recovery_windows_sent_correct=recovery, recovery_censored=censored,
                last_bad_window_end_s=last_bad, scored_usd=scored_usd,
                idle_usd_per_min=idle_usd_per_min, usd_per_1000_correct=float(per_k) if per_k else None,
                points={k: float(v) if v is not None else None for k, v in rounded.items()},
                stage_end_total=float(total) if total is not None else None,
                conservative_total=float(conservative) if conservative is not None else None,
                gap_to_100=float(100 - conservative) if conservative is not None else None)


def ideal(scored_usd, idle_usd_per_min):
    """모든 정답·1ms·즉시 복구를 가정한 비교 기준과 반올림 전 100점에 필요한 지연."""
    if any(not math.isfinite(x) or x <= 0 for x in (scored_usd, idle_usd_per_min)):
        raise ValueError("비용은 양수여야 합니다.")
    perfect = {}
    for s, (rpm, seconds) in LOAD.items():
        count = rpm * seconds // 60
        perfect[s] = [Window(count, Counter({1000: count}))]
    point = grade(perfect, "5", 0, scored_usd, idle_usd_per_min)
    raw_cost = -20 * math.log10(scored_usd * 1000 / REQUESTS) / 3
    raw_idle = -5 * math.log10(idle_usd_per_min) / 4
    return dict(all_correct_1ms_total=point["stage_end_total"], points=point["points"],
                latency_geomean_ms_for_100_before_rounding=10 ** ((raw_cost + raw_idle - 25) / 3.75))


@dataclass(frozen=True)
class Policy:
    maximum: int = 8
    minimum: int = 2
    reserve: bool = True
    initial: int | None = None
    boot_seconds: int = 300
    batch: int = 4
    queue: int = 1
    wait_ms: int = 2
    overload_wait_ms: int = 0
    exclude_seconds: int = 10
    replace_seconds: int = 300
    extra_ms: float = 0

    def __post_init__(self):
        if (type(self.reserve) is not bool
                or any(type(x) is not int for x in (self.minimum, self.maximum, self.batch, self.queue,
                                                     self.wait_ms, self.overload_wait_ms))
                or not 2 <= self.minimum <= self.maximum <= 8 or not 1 <= self.batch <= 32
                or self.queue not in (0, 1) or not 0 <= self.wait_ms <= 50
                or not 0 <= self.overload_wait_ms <= 50 or (self.queue and self.overload_wait_ms)):
            raise ValueError("GPU 대수, 배치 크기, 대기 정책을 확인하세요.")
        if self.initial is not None and (not self.reserve or type(self.initial) is not int
                                         or not self.minimum <= self.initial <= self.maximum):
            raise ValueError("선기동 대수는 선기동 정책의 최소~최대 범위여야 합니다.")
        if (any(type(t) is not int or t < 0 or t % WINDOW
                for t in (self.boot_seconds, self.exclude_seconds, self.replace_seconds))
                or self.exclude_seconds > self.replace_seconds or not math.isfinite(self.extra_ms)
                or self.extra_ms < 0):
            raise ValueError("기동·제외·복원은 10초 단위이며 추가 지연은 0 이상이어야 합니다.")


class Node:
    def __init__(self):
        self.running = []
        self.waiting = []
        self.busy_until = 0
        self.rejected = False
        self.overloaded = False
        self.event = math.inf

    def drop(self):
        for _, window in self.running + self.waiting:
            window.lost += 1
        self.__init__()


class Pool:
    """미완료 요청 수가 최소인 서버를 순환 선택한다. 같은 시각에는 완료 후 새로 받는다."""
    def __init__(self, policy, times_ms, errors, sample_count):
        self.policy = policy
        self.times = {k: max(1, round(ms * TICKS)) for k, ms in interpolate(times_ms).items()}
        if policy.batch > max(self.times) or set(errors) != set(times_ms):
            raise ValueError("측정하지 않은 최대 크기 밖으로 외삽하거나 정확도 자료가 누락됐습니다.")
        if (type(sample_count) is not int or sample_count < 1
                or any(type(n) is not int or not 0 <= n <= sample_count for n in errors.values())):
            raise ValueError("표본 수와 배치별 오답 수를 확인하세요.")
        self.sample_count = sample_count
        self.errors = {k: errors.get(k, max(errors.values())) for k in self.times}
        self.phase = {k: sample_count // 2 for k in self.times}
        self.extra = round(policy.extra_ms * TICKS)
        self.limit = policy.batch * (1 + policy.queue)
        self.track_rejected = bool(policy.overload_wait_ms)
        self.measured_sizes = set(times_ms)
        self.nodes = [Node() for _ in range(policy.maximum)]
        self.next = 0
        self.batches = Counter()

    def _admit(self, node, at, record):
        node.waiting.append((at, record))

    def _batch_policy(self, node, now):
        return self.policy

    def _duration(self, node, now, size):
        return self.times[size]

    def _error_model(self, node):
        return self.phase, self.errors

    def _wrong(self, node, size):
        # 오답률은 전체 표본 비율대로 균등 분산한다. 실전 사진별 오류 순서는 모른다.
        phase, errors = self._error_model(node)
        phase[size] += errors[size]
        if phase[size] < self.sample_count:
            return False
        phase[size] -= self.sample_count
        return True

    def _complete(self, node):
        size = len(node.running)
        for start, record in node.running:
            elapsed = node.busy_until - start
            if elapsed > 9500 * TICKS or elapsed + self.extra > 10 * SECOND:
                record.timeout += 1
                continue
            if self._wrong(node, size):
                record.wrong += 1
            else:
                record.correct[max(1, round((elapsed + self.extra) * 1000 / TICKS))] += 1
        node.running = []
        node.overloaded = node.rejected
        node.rejected = False

    def _collect(self, node, now):
        while node.waiting and node.waiting[0][0] + 9500 * TICKS <= now:
            node.waiting.pop(0)[1].timeout += 1
        if not node.waiting:
            node.event = math.inf
            return
        first = node.waiting[0][0]
        p = self._batch_policy(node, now)
        due = now
        if len(node.waiting) < p.batch:
            if p.overload_wait_ms and node.overloaded and first <= node.busy_until + 100 * TICKS:
                due = max(first, node.busy_until) + p.overload_wait_ms * TICKS
            elif len(node.waiting) > 1:
                due = first + p.wait_ms * TICKS
        if due > now:
            node.event = min(due, first + 9500 * TICKS)
            return
        node.running, node.waiting = node.waiting[:p.batch], node.waiting[p.batch:]
        size = len(node.running)
        self.batches[size] += 1
        node.busy_until = node.event = now + self._duration(node, now, size)

    def advance(self, now):
        for node in self.nodes:
            while node.event <= now:
                if node.running:
                    self._complete(node)
                self._collect(node, node.event)

    def block(self, record, at, interval, ready, down, excluded, fast=True):
        """한 구간의 도착을 처리한다. 새 자리가 열리지 않는 연속 거절만 건너뛴다."""
        nodes = self.nodes
        first = int(excluded)
        live = ready - first
        remaining = record.sent
        while remaining:
            self.advance(at)
            lowest, index = self.limit + 1, 0
            for offset in range(live):
                i = first + (self.next - first + offset) % live
                n = len(nodes[i].running) + len(nodes[i].waiting)
                if n < lowest:
                    lowest, index = n, i
                    if not lowest:
                        break
            step = 1
            if down and index == 0:
                # 제외 전 즉시 연결 실패를 가정한다. 미완료 수가 작아 같은 서버로 쏠릴 수 있다.
                record.lost += 1
            elif lowest == self.limit:
                if fast:
                    before = min(node.event for node in nodes) - at
                    step = min(remaining, (before + interval - 1) // interval)
                record.rejected += step
                if self.track_rejected:
                    for d in range(min(step, live)):
                        node = nodes[first + (index - first + d) % live]
                        if node.running:
                            node.rejected = True
            else:
                node = nodes[index]
                self._admit(node, at, record)
                if not node.running:
                    self._collect(node, at)
            self.next = first + (index - first + step) % live
            at += interval * step
            remaining -= step


def simulate(policy, times_ms, errors, sample_count, fault_stage, onset=0, *, fast=True):
    return replay(Pool(policy, times_ms, errors, sample_count), fault_stage, onset, fast=fast)


def replay(pool, fault_stage, onset=0, *, fast=True):
    """워밍업부터 한가 구간까지 같은 대기열과 추론 상태를 유지한다."""
    if fault_stage not in LOAD or type(onset) is not int or onset % WINDOW:
        raise ValueError("장애 단계와 10초 단위 시작 시각을 확인하세요.")
    duration = LOAD[fault_stage][1]
    offset = onset if onset >= 0 else duration + onset
    if not 0 <= offset < duration:
        raise ValueError("선택한 단계 안에서 장애 시점을 지정하세요.")
    policy = pool.policy
    plan = CapacityPlan(policy.minimum, policy.maximum, policy.boot_seconds, policy.reserve)
    if policy.initial is not None:
        # DesiredCapacity만 낮춘 비교군이다. 장기 저부하·급감 축소와 최대 확장 기준을 유지한다.
        plan.billed = plan.ready = policy.initial
    stages = {s: [] for s in LOAD}
    changes = []
    now = arrivals = scored_gpu_s = idle_gpu_s = 0
    fault = math.inf
    for name, rpm, seconds in STAGES:
        if name == fault_stage:
            fault = now + offset
        interval, rem = divmod(60 * SECOND, rpm)
        if rem or seconds % WINDOW:
            raise ValueError("도착 간격 또는 구간 길이를 정확하게 표현할 수 없습니다.")
        for t in range(0, seconds, WINDOW):
            pool.advance(now * SECOND)
            if now and now % 60 == 0:
                plan.minute(now, arrivals)
                arrivals = 0
            ready = plan.available(now)
            if now == fault:
                pool.nodes[0].drop()
            down = fault <= now < fault + policy.replace_seconds
            excluded = down and now >= fault + policy.exclude_seconds
            state = (plan.billed, ready - int(down), ready - int(excluded))
            if not changes or changes[-1][1:] != state:
                changes.append((now, *state))
            # 요청 간격이 창의 길이를 나누지 못할 때도 단계 전체 발송 수를 보존한다.
            index = (t * rpm + 59) // 60
            sent = ((t + WINDOW) * rpm + 59) // 60 - index
            record = Window(sent)
            if name in stages:
                stages[name].append(record)
                scored_gpu_s += plan.billed * WINDOW
            elif name == "idle" and t >= seconds - 180:
                idle_gpu_s += plan.billed * WINDOW
            pool.block(record, (now - t) * SECOND + index * interval, interval, ready, down, excluded, fast)
            arrivals += sent
            now += WINDOW
    pool.advance((now + 10) * SECOND)
    cost = (GPU_HOURLY * scored_gpu_s + ALB_HOURLY * SCORED_SECONDS) / 3600
    idle = (GPU_HOURLY * idle_gpu_s / 180 + ALB_HOURLY) / 60
    result = grade(stages, fault_stage, offset, cost, idle)
    result.update(capacity_events_s_billed_healthy_routed=changes,
                  batches_including_warmup_idle=dict(sorted(pool.batches.items())),
                  interpolated_images_including_warmup_idle=sum(
                      k * n for k, n in pool.batches.items() if k not in pool.measured_sizes))
    return result


def padded_projection(selected, measured, errors, batch, mode):
    """실제 사진만 해독하고 부족한 칸을 채운다는 가정이다. 패딩 모델 실측은 없다."""
    if mode == "off":
        return measured, errors
    if mode not in ("timing", "full") or batch not in measured:
        raise ValueError("고정 형상은 최대 배치의 실측 지연이 필요합니다.")
    row = next(r for r in selected if r["batch"] == batch)
    if row["partial_images"]:
        raise ValueError("부분 묶음이 섞인 측정의 정답률은 고정 형상으로 추정할 수 없습니다.")
    decode = row["decode_ms_per_image"]
    times = {n: measured[batch] - (batch - n) * decode for n in range(1, batch + 1)}
    projected = {n: errors[batch] if mode == "full" else errors.get(n, max(errors.values())) for n in times}
    return times, projected


def compare(report, *, profile="direct", precision="fp16", latency="mean", workers=(8,),
            minimum=2, reserve=True, initial=None, boot_seconds=300, sizes=None, queues=(1, 0), onset=0,
            exclude_seconds=10, replace_seconds=300, all_correct=False, extra_ms=0, pad_to_max="off"):
    """모델 지연은 저장한 측정값만 쓴다. 미측정 중간 크기는 선형 보간한다."""
    selected = [r for r in report["results"] if (r["profile"], r["precision"]) == (profile, precision)]
    if (not selected or not isinstance(report.get("runtime"), dict) or any(r["device"] != "cuda:0" for r in selected)
            or report.get("runtime", {}).get("device_name") != "NVIDIA L4"):
        raise ValueError("선택한 프로필의 NVIDIA L4 실측 기록이 없습니다.")
    measured = next(ms for p, k, ms in curves(report, latency) if (p, k) == (profile, precision))
    errors = {r["batch"]: 0 if all_correct else r["wrong"] for r in selected}
    samples = selected[0]["n"]
    sizes = sorted(measured) if sizes is None else sizes
    if not sizes or not workers or not queues:
        raise ValueError("최대 배치, 서버 대수, 대기 정책이 필요합니다.")
    ranked = []
    for maximum in workers:
        for batch in sizes:
            times, projected = padded_projection(selected, measured, errors, batch, pad_to_max)
            for queue in queues:
                policy = Policy(maximum=maximum, minimum=minimum, reserve=reserve, initial=initial,
                                boot_seconds=boot_seconds, batch=batch, queue=queue,
                                overload_wait_ms=0 if queue or batch == 1 else 35,
                                exclude_seconds=exclude_seconds, replace_seconds=replace_seconds, extra_ms=extra_ms)
                trials = [simulate(policy, times, projected, samples, name, onset) for name in LOAD]
                if pad_to_max != "off":
                    for trial in trials:
                        counts = trial["batches_including_warmup_idle"]
                        trial["padding_slots_including_warmup_idle"] = sum((batch - k) * n for k, n in counts.items())
                scores = [r["conservative_total"] for r in trials]
                ok = None not in scores
                reference = ideal(trials[0]["scored_usd"], trials[0]["idle_usd_per_min"])
                ranked.append(dict(policy=vars(policy), all_gradable=ok,
                                   projected_ms_including_decode=times, projected_wrong=projected,
                                   worst=min(scores) if ok else None, median=median(scores) if ok else None,
                                   mean=round(mean(scores), 3) if ok else None,
                                   all_requests_correct=all(r["correct"] == REQUESTS for r in trials),
                                   precheck_62min_usd=round((maximum * GPU_HOURLY + ALB_HOURLY) * 62 / 60, 5),
                                   ideal=reference, scenarios=trials))
    ranked.sort(key=lambda r: (r["all_gradable"], r["worst"], r["median"], r["mean"]), reverse=True)
    return dict(mode="simulation_only", profile=profile, precision=precision,
                runtime=report["runtime"], batch_time_model=latency, batch_ms_with_decode=measured,
                samples_per_batch=samples, measured_wrong={r["batch"]: r["wrong"] for r in selected},
                seed=selected[0]["seed"], all_correct_assumption=all_correct, pad_to_max=pad_to_max,
                onset=onset, scored_requests=REQUESTS, ranked=ranked,
                notes=[
                    "명세 2.1 잠정 수치와 10장 표를 적용했다. 5장은 정확도를 자격으로만 설명하지만 10장은 5점을 배정한다.",
                    "정확도는 장애 포함 채점 전 구간, 정상 성공률·정답 지연은 장애 단계를 뺀다. 지연 순위는 연습 도구와 같다.",
                    "항목은 소수 둘째 자리까지 사사오입한 뒤 합산한다. 복구는 300초부터 0점이며 로그식은 자르지 않는다.",
                    "장애 시점부터 단계 끝까지 10초씩 관측한다. 마지막 창이 99% 미만이면 보수적 합계에서 복구 점수를 뺀다.",
                    "각 단계에서 따로 한 대가 종료되는 다섯 경우다. 보수적 합계 최저점·중앙값·평균 순이며 실제 순위 예측은 아니다.",
                    "균일 도착과 최소 미완료 요청 분배를 가정했다. 동률은 순환, 제외 전 장애 서버로 보낸 요청은 즉시 실패한다.",
                    "추론·대기 중의 서버 종료는 유실이다. 정책 변경과 기동은 설정 초 단위로 모델링하며 실제 AWS 전환은 미측정이다.",
                    "최대 8대 이외의 설정은 ASG와 확장 정책의 대수를 함께 변경한 가정이다. 현 템플릿의 기준 이미지 성능은 다르다.",
                    f"선기동 initial 지정 시 초기 대수만 바꾼다. 저부하 {RESERVE_LOW_PERIODS}분 또는 급감 시 최소 대수, 분당 {PAST_SCALE_OUT}건 이상이면 최대로 확장한다.",
                    "채점 중에는 기동·교체 중인 목표 대수도 과금한다. 유휴 비용은 마지막 180초 기준이며 보안·운영 15점을 가정한다.",
                    "각 배치의 모델 시간에 평균 JPEG 해독 시간을 직렬 합산했다. 미측정 중간 크기 시간은 선형 보간한다.",
                    "오답은 배치별 표본 비율대로 균등 분산하며 미측정 크기는 최대 오답률이다. all_correct_assumption 시 모두 정답이다.",
                    "pad_to_max는 가정이다. timing은 부분 묶음에 최대 배치 모델 시간만, full은 최대 배치 오답률도 적용한다.",
                    "패딩 시 실제 사진만 해독하며 여분 입력 채우기 비용은 모른다. 표본의 정답률과 복구 시간은 비공개 사진에서 달라진다.",
                    "추가 지연은 응답 시간에만 더한다. HTTP 전송·경합, 사진별 지연과 오답 순서가 실제와 다를 수 있다.",
                    "ideal은 처리량 제한을 무시한 무오답·무실패·복구 0초 산술 비교다. 실측 성능이나 점수 상한이 아니다.",
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--profile", default="direct")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--latency", choices=("mean", "p50", "p95"), default="mean")
    parser.add_argument("--workers", type=int, nargs="+", default=[8])
    parser.add_argument("--minimum", type=int, default=2)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--demand", dest="reserve", action="store_false", help="최소 대수부터 요청 수에 맞춰 확장")
    start.add_argument("--initial", type=int, help="장기 저부하·급감 축소를 유지하며 초기 대수만 변경")
    parser.add_argument("--boot-seconds", type=int, default=300)
    parser.add_argument("--sizes", type=int, nargs="+")
    parser.add_argument("--queues", type=int, nargs="+", choices=(0, 1), default=[1, 0])
    parser.add_argument("--onset", type=int, default=0, help="장애 단계 시작 후 초, 음수면 단계 끝 기준")
    parser.add_argument("--exclude-seconds", type=int, default=10)
    parser.add_argument("--replace-seconds", type=int, default=300)
    parser.add_argument("--all-correct", action="store_true", help="성공한 응답이 전부 정답이라는 가정으로 재계산")
    parser.add_argument("--pad-to-max", choices=("off", "timing", "full"), default="off",
                        help="부분 배치 패딩 가정. timing은 시간만, full은 오답률까지 최대 배치에서 가져온다.")
    parser.add_argument("--extra-ms", type=float, default=0)
    args = vars(parser.parse_args())
    try:
        report = json.loads(args.pop("report").read_text(encoding="utf-8"))
        print(json.dumps(compare(report, **args), indent=2, ensure_ascii=False, allow_nan=False))
    except (KeyError, OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
