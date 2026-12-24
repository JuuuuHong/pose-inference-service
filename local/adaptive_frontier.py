"""서버가 실제 접수한 요청과 거절 신호로 정밀도와 최대 배치를 바꾸는 오프라인 가설 실험."""
import argparse
import json
import math
import random
from collections import Counter, deque
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean, median

from score_frontier import LOAD, SECOND, STAGES, TICKS, WINDOW, Node, Policy, Pool, replay
from simulate_batches import curves, interpolate

LOW, MIDDLE, HIGH = "low", "middle", "high"
ERROR_CASES = ("observed", "low-one", "all-one", "all-clean", "threshold")


@dataclass(frozen=True)
class Strategy:
    peak: int
    queue: int
    use_fp32: bool = True
    fixed: bool = False
    skip_middle: bool = False
    mid_padding: str = "off"


# low는 FP32 최대 2장, middle은 FP16 최대 4장, high는 FP16 최대 8장 또는 16장이다.
STRATEGIES = {
    "fixed4": Strategy(4, 1, False, True),
    "fixed8": Strategy(8, 0, False, True),
    "fixed16": Strategy(16, 0, False, True),
    "fp16-rate8": Strategy(8, 0, False),
    "fp16-rate16": Strategy(16, 0, False),
    "adaptive4": Strategy(4, 1),
    "adaptive8": Strategy(8, 0),
    "adaptive16": Strategy(16, 0),
    "adaptive8-queue": Strategy(8, 1),
    "adaptive16-queue": Strategy(16, 1),
    "dual8": Strategy(8, 0, skip_middle=True),
    "adaptive8-pad-time": Strategy(8, 0, mid_padding="timing"),
    "adaptive8-pad-full": Strategy(8, 0, mid_padding="full"),
}


@dataclass(frozen=True)
class Timing:
    switch_ms: float = 5
    mid_on: int = 6
    low_back: int = 3
    peak_on: int = 40
    peak_hold: int = 32
    reject_hold_ms: int = 1000
    jitter_pct: float = 0
    independent_errors: bool = False
    stress_seed: int = 233

    def __post_init__(self):
        if (not math.isfinite(self.switch_ms) or not 0 <= self.switch_ms <= 1000
                or not 0 <= self.jitter_pct <= 50 or type(self.independent_errors) is not bool
                or type(self.stress_seed) is not int
                or not 0 <= self.low_back < self.mid_on < self.peak_hold <= self.peak_on <= 64
                or not 0 < self.reject_hold_ms <= 5000):
            raise ValueError("전환 시간과 요청 빈도 임계값을 확인하세요.")


class RateNode(Node):
    def __init__(self):
        super().__init__()
        self.accepted = deque(maxlen=64)
        self.last_reject = -math.inf
        self.active = self.next_mode = None

    def choose(self, now, strategy, timing):
        """자기 서버에 도착한 과거의 접수·거절과 현재 대기 수만 참조한다."""
        if strategy.fixed:
            return HIGH if strategy.peak > 4 else MIDDLE
        while self.accepted and self.accepted[0] <= now - SECOND:
            self.accepted.popleft()
        n = len(self.accepted)
        rejected = now - self.last_reject < timing.reject_hold_ms * TICKS
        high = n >= (timing.peak_hold if self.active == HIGH else timing.peak_on)
        if strategy.peak > 4 and (rejected or high):
            return HIGH
        low = n < timing.mid_on if self.active in (None, LOW) else n <= timing.low_back
        if strategy.use_fp32 and not rejected and len(self.waiting) <= 2 and low:
            return LOW
        return HIGH if strategy.skip_middle else MIDDLE


def measurements(report, latency="mean", errors="observed"):
    """같은 표본·시드·장치의 direct FP32와 FP16을 묶고 중간 크기만 보간한다."""
    if errors not in ERROR_CASES or latency not in ("mean", "p95"):
        raise ValueError("오답률·지연 가정이 유효하지 않습니다.")
    if not isinstance(report.get("runtime"), dict) or report["runtime"].get("device_name") != "NVIDIA L4":
        raise ValueError("L4에서 측정한 기록이 필요합니다.")
    rows = [r for r in report["results"] if r["profile"] == "direct"]
    if (not rows or len({(r["n"], r["seed"], r["threads"]) for r in rows}) != 1
            or any(r["device"] != "cuda:0" or r["partial_images"] for r in rows)):
        raise ValueError("두 정밀도에서 같은 표본과 실행 조건으로 완전한 배치를 측정해야 합니다.")
    models = {precision: data for profile, precision, data in curves(report, latency) if profile == "direct"}
    if (set(models) != {"fp16", "fp32"} or set(models["fp16"]) != {1, 2, 4, 8, 16}
            or not {1, 2}.issubset(models["fp32"])):
        raise ValueError("배치별 L4 측정값이 충분하지 않습니다.")
    n = rows[0]["n"]
    # 1/64와 정확히 1%인 경우도 정수로 계산해 창 경계에서 반올림 오류를 피한다.
    denominator = math.lcm(n, 64, 100)
    wrong, memory, measured_wrong = {}, {}, {}
    for precision in models:
        data = [r for r in rows if r["precision"] == precision]
        measured_wrong[precision] = {r["batch"]: r["wrong"] for r in data}
        observed = {r["batch"]: r["wrong"] * (denominator // n) for r in data}
        if errors == "all-one" or (errors == "low-one" and precision == "fp32"):
            observed = dict.fromkeys(observed, denominator // 64)
        elif errors == "all-clean":
            observed = dict.fromkeys(observed, 0)
        elif errors == "threshold":
            observed = dict.fromkeys(observed, denominator // 100)
        wrong[precision] = observed
        memory[precision] = {r["batch"]: r["peak_allocated_mib"] for r in data}
        if any(not math.isfinite(v) or v <= 0 for v in memory[precision].values()):
            raise ValueError("GPU 메모리 계측치를 확인하세요.")
    decode = next(r["decode_ms_per_image"] for r in rows if r["precision"] == "fp16" and r["batch"] == 4)
    return dict(ms=models, measured_wrong=measured_wrong, wrong=wrong, denominator=denominator,
                peak_mib=memory, n=n, seed=rows[0]["seed"], fp16_batch4_decode_ms=decode)


class AdaptivePool(Pool):
    def __init__(self, data, strategy, timing, *, extra_ms=0, exclude_seconds=10, replace_seconds=300):
        policy = Policy(batch=strategy.peak, queue=strategy.queue,
                        overload_wait_ms=0 if strategy.queue else 35, extra_ms=extra_ms,
                        exclude_seconds=exclude_seconds, replace_seconds=replace_seconds)
        super().__init__(policy, data["ms"]["fp16"], data["wrong"]["fp16"], data["denominator"])
        self.strategy = strategy
        self.timing = timing
        self.nodes = [RateNode() for _ in self.nodes]
        self.ids = {node: i for i, node in enumerate(self.nodes)}
        # 경로의 실행 순서가 바뀌어도 다른 서버나 오답 난수열을 건드리지 않는다.
        self.latency_rng = {node: random.Random(16 * timing.stress_seed + 2 * i) for node, i in self.ids.items()}
        self.error_rng = {node: random.Random(16 * timing.stress_seed + 2 * i + 1) for node, i in self.ids.items()}
        self.track_rejected = True
        self.policies = {LOW: replace(policy, batch=2, overload_wait_ms=0),
                         MIDDLE: replace(policy, batch=4, overload_wait_ms=0), HIGH: policy}
        self.low_times = {k: max(1, round(v * TICKS)) for k, v in interpolate(data["ms"]["fp32"]).items()}
        self.low_errors = data["wrong"]["fp32"]
        self.low_phase = {k: self.sample_count // 2 for k in self.low_times}
        # 중간 부하의 부분 입력을 4장으로 채우는 경우는 고정 형상 실측 전의 가설이다.
        self.padded = {n: round((data["ms"]["fp16"][4] - (4 - n) * data["fp16_batch4_decode_ms"]) * TICKS)
                       for n in range(1, 5)}
        self.pad_errors = dict.fromkeys(self.padded, self.errors[4])
        self.pad_phase = dict.fromkeys(self.padded, self.sample_count // 2)
        self.padding_slots = 0
        self.changes = []
        self.by_mode = Counter()
        self.model_ticks = 0
        self.penalty = round(timing.switch_ms * TICKS)

    def _admit(self, node, at, record):
        node.accepted.append(at)
        super()._admit(node, at, record)

    def _complete(self, node):
        if node.rejected:
            node.last_reject = node.busy_until
        super()._complete(node)

    def _batch_policy(self, node, now):
        node.next_mode = node.choose(now, self.strategy, self.timing)
        return self.policies[node.next_mode]

    def _duration(self, node, now, size):
        before, current = node.active, node.next_mode
        if before != current:
            self.changes.append((now, self.ids[node], before, current))
        node.active = current
        self.by_mode[current] += size
        elapsed = (self.low_times if current == LOW else self.times)[size]
        if current == MIDDLE and self.strategy.mid_padding != "off":
            self.padding_slots += 4 - size
            elapsed = self.padded[size]
        spread = self.timing.jitter_pct / 100
        if spread:
            elapsed = max(1, round(elapsed * self.latency_rng[node].uniform(1 - spread, 1 + spread)))
        self.model_ticks += elapsed
        return elapsed + (self.penalty if before is not None and before != current else 0)

    def _error_model(self, node):
        if node.active == MIDDLE and self.strategy.mid_padding == "full":
            return self.pad_phase, self.pad_errors
        return (self.low_phase, self.low_errors) if node.active == LOW else super()._error_model(node)

    def _wrong(self, node, size):
        if self.timing.independent_errors:
            _, errors = self._error_model(node)
            return self.error_rng[node].randrange(self.sample_count) < errors[size]
        return super()._wrong(node, size)

    def diagnostics(self):
        # 단계 경계는 사후 분석에서만 읽는다. 서버의 결정 시점에는 미래 부하를 볼 수 없다.
        elapsed = 0
        stages = {}
        for name, _, seconds in STAGES:
            wanted = {"3": HIGH if self.strategy.skip_middle else MIDDLE, "4": HIGH, "idle": LOW}.get(name)
            if wanted:
                first = {}
                for tick, host, _, mode in self.changes:
                    if mode == wanted and elapsed * SECOND <= tick < (elapsed + seconds) * SECOND:
                        first.setdefault(host, tick - elapsed * SECOND)
                if first:
                    stages[name] = dict(target=wanted, hosts=len(first),
                                        first_ms=round(min(first.values()) / TICKS, 3),
                                        last_ms=round(max(first.values()) / TICKS, 3))
            elapsed += seconds
        changes = Counter(f"{a}_to_{b}" for _, _, a, b in self.changes if a is not None)
        return dict(images_started_by_mode=dict(self.by_mode), transitions=dict(changes), padding_slots=self.padding_slots,
                    transition_ms_across_gpus=round(sum(changes.values()) * self.penalty / TICKS, 3),
                    model_decode_seconds_across_gpus=round(self.model_ticks / SECOND, 3),
                    first_target_dispatch_by_stage=stages)


def replay_one(data, strategy, timing, fault, onset=0, *, fast=True, **options):
    pool = AdaptivePool(data, strategy, timing, **options)
    result = replay(pool, fault, onset, fast=fast)
    result["including_warmup_and_idle"] = pool.diagnostics()
    return result


def bad_window_probability(sent, p):
    """서로 독립적인 오답만 존재하는 이상 조건에서 창 성공률이 99% 미만일 확률."""
    if type(sent) is not int or not 1 <= sent <= 1667 or not 0 <= p < 1:
        raise ValueError("1~3단계의 10초 발송 수와 오답률이 필요합니다.")
    term = good = (1 - p) ** sent
    for k in range(1, sent // 100 + 1):
        term *= (sent - k + 1) / k * p / (1 - p)
        good += term
    return min(1.0, max(0.0, 1 - good))


def sensitivity():
    result = {}
    for stage in ("1", "2", "3"):
        rpm, duration = LOAD[stage]
        windows = [((t + WINDOW) * rpm + 59) // 60 - (t * rpm + 59) // 60 for t in range(0, duration, WINDOW)]
        probabilities = {}
        for expected in (0, 1 / 100, 1 / 64):
            p = [bad_window_probability(sent, expected) for sent in windows]
            probabilities[str(expected)] = dict(mean_bad_window_probability=mean(p),
                                              at_least_one_bad=1 - math.prod(1 - bad for bad in p))
        result[stage] = dict(window_count=len(windows), sent_counts=sorted(set(windows)),
                             allowed_wrong=sorted({n // 100 for n in windows}), by_error_rate=probabilities)
    return result


def compare(report, *, strategies=tuple(STRATEGIES), timing=Timing(), latency="mean", errors="observed",
            onset=0, extra_ms=0, exclude_seconds=10, replace_seconds=300):
    if not strategies or len(set(strategies)) != len(strategies) or set(strategies) - STRATEGIES.keys():
        raise ValueError("서로 다른 배치 정책을 선택하세요.")
    data = measurements(report, latency, errors)
    trials = {}
    for name in strategies:
        strategy = STRATEGIES[name]
        scenarios = [replay_one(data, strategy, timing, fault, onset, extra_ms=extra_ms,
                                exclude_seconds=exclude_seconds, replace_seconds=replace_seconds)
                     for fault in LOAD]
        scores = [s["conservative_total"] for s in scenarios]
        stability = [round(s["points"]["fault_success"] +
                           (0 if s["recovery_censored"] else s["points"]["recovery"]), 2) for s in scenarios]
        memory = data["peak_mib"]
        half = max(v for n, v in memory["fp16"].items() if n <= strategy.peak)
        single = max(v for n, v in memory["fp32"].items() if n <= 2) if strategy.use_fp32 else 0
        trials[name] = dict(strategy=vars(strategy), capacity=strategy.peak * (1 + strategy.queue),
                            peak_mib_separate_runs=dict(fp16=half, fp32=single, sum=round(half + single, 2)),
                            conservative_by_fault=scores, stability_by_fault=stability,
                            worst=min(scores) if None not in scores else None,
                            median=median(scores) if None not in scores else None,
                            mean=round(mean(scores), 3) if None not in scores else None,
                            all_requests_correct=all(not s["failed"] and not s["wrong"] for s in scenarios),
                            scenarios=scenarios)
    return dict(mode="simulation_only", profile="direct", timing=vars(timing), latency=latency, errors=errors,
                onset=onset, extra_ms=extra_ms, exclude_seconds=exclude_seconds, replace_seconds=replace_seconds,
                inputs=data, trials=trials, sensitivity=sensitivity(), notes=[
                    "동일 L4 한 대의 배치 실측을 8대에 적용했다. 두 경로 상주와 빠른 전환은 가정이며 HTTP·AWS 실측은 없다.",
                    "서버별 직전 1초 접수 수는 과부하 때 실제 도착 수보다 작다. 직전 추론 중 거절이 있었다면 종료 시각부터 별도 신호를 유지한다.",
                    "저부하 FP32 최대 2장, 중간 FP16 최대 4장, 고부하 FP16 최대 8·16장이다. low 복귀는 대기 2장 이하일 때만 허용한다.",
                    "dual8은 중간 모드 없이 두 경로만 전환한다. pad-time은 중간 모드에서 4장 추론 시간만, pad-full은 오답률도 4장과 같다고 가정한다.",
                    "패딩은 실제 사진만 해독하며 여분 칸을 채우는 비용은 제외했다. 패딩 후의 속도·정확도 실측은 없다.",
                    "상태가 바뀌는 첫 묶음에 전환 비용을 추가한다. 각 서버가 기동 전에 두 정밀도와 배치 크기를 예열했다고 가정한다.",
                    "수용량은 최댓값 × (1 + queue)로 일정하다. queue 0은 고부하에서만 직전 추론 중 거절 후 35ms까지 더 모은다.",
                    "연산과 JPEG 해독은 직렬이다. 지연 표본은 평균 또는 모델 p95를 반복하며 미측정 중간 배치 시간은 선형 보간한다.",
                    "기본은 배치별 오답 균등 분산이다. 미측정 크기에는 같은 정밀도에서 관측한 최대 오답률을 적용한다.",
                    "jitter_pct로 지정한 ±% 범위에서 배치별 시간을 균등하게 흔들고, independent_errors는 응답별로 오답을 독립 추출한다. 둘 다 민감도 가정이다.",
                    "measured_wrong은 동일한 표본 n장의 오답 수다. wrong을 denominator로 나눈 비율을 실험에 사용한다.",
                    "균일한 도착과 고정 배치 시간이 맞물려 나타나는 변화가 있어 전환 지연과 점수 변화가 단조롭지 않을 수 있다.",
                    "sensitivity는 전부 응답한 경우의 독립적인 오답 가정이다. 해당 값은 균등 분산으로 구한 모의 점수에 다시 반영하지 않는다.",
                    "메모리는 서로 다른 실행의 할당량 최댓값을 더한 참고치다. 작업 공간, 예약 메모리, 프로세스 상주량은 미확인이다.",
                    "명세 2.1 10장 산식을 사용했다. 5장과 달리 정확도 5점을 포함하며 장애 단계가 끝날 때 복구를 확인하지 못하면 복구 0점이다.",
                    "장애 5경우의 중앙값·최저점은 가설 비교용이다. 공식 측정 결과와 실제 순위를 예측하지 않는다.",
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=tuple(STRATEGIES))
    parser.add_argument("--switch-ms", type=float, default=5)
    parser.add_argument("--jitter-pct", type=float, default=0)
    parser.add_argument("--independent-errors", action="store_true")
    parser.add_argument("--stress-seed", type=int, default=233)
    parser.add_argument("--latency", choices=("mean", "p95"), default="mean")
    parser.add_argument("--errors", choices=ERROR_CASES, default="observed")
    parser.add_argument("--onset", type=int, default=0)
    parser.add_argument("--extra-ms", type=float, default=0)
    parser.add_argument("--exclude-seconds", type=int, default=10)
    parser.add_argument("--replace-seconds", type=int, default=300)
    args = vars(parser.parse_args())
    try:
        report = json.loads(args.pop("report").read_text(encoding="utf-8"))
        timing = Timing(**{k: args.pop(k) for k in ("switch_ms", "jitter_pct", "independent_errors", "stress_seed")})
        result = compare(report, timing=timing, **args)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (KeyError, ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
