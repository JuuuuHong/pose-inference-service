"""공식 연습 클라이언트로 루프백 추론 서버의 요청량별 성공률과 정답 처리량을 비교한다."""
import argparse
import asyncio
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean

from aiohttp.test_utils import TestServer

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "inference"
sys.path.insert(0, str(SOURCE) if (SOURCE / "server.py").is_file() else "/app")
sys.path.insert(0, str(HERE))
import device_options
from practice_loadtool_v1 import loadtool
from server import create_app


def summarize(rows, rps, duration, send_elapsed):
    planned = int(rps * duration)
    # 10초를 넘긴 200 응답은 응답 내용과 무관하게 실패다. 오답 분모에도 넣지 않는다.
    rows = [(t, ms, "timeout" if status == 200 and ms > loadtool.TIMEOUT_SEC * 1000 else outcome,
             status, rid, detail) for t, ms, outcome, status, rid, detail in rows]
    result = loadtool.summarize(rows, planned, rps, send_elapsed)
    # 발송 루프는 마지막 응답 전에 끝난다. 짧은 부하의 처리량이 부풀지 않도록 한다.
    result.pop("actual_rps")
    last_response = max((t + ms / 1000 for t, ms, *_ in rows), default=0)
    seconds = max(duration, last_response)
    counts = result["counts"]
    ok = counts["ok"]
    judged = ok + counts["wrong"] + counts["bad_format"] + counts["id_mismatch"]
    if not ok:
        for key in ("p50_ms", "p95_ms", "p99_ms", "max_ms"):
            result[key] = None

    # 응답은 순서가 바뀔 수 있다. 발송 번호로 각 요청의 계획 시각을 복원한다.
    ids = [int(row[4].removeprefix("p0-")) for row in rows]
    lag = max((row[0] - n / rps for n, row in zip(ids, rows)), default=0)
    complete = len(rows) == planned == len(set(ids)) and all(0 <= n < planned for n in ids)
    status = Counter(row[3] for row in rows if row[3])
    result.update(
        schedule_ok=complete and lag <= 1, max_send_lag_ms=round(lag * 1000, 3),
        judged=judged, accuracy=ok / judged if judged else None,
        success_rate=ok / len(rows) if rows else None,
        elapsed_s=round(seconds, 4), correct_rps=round(ok / seconds, 4),
        http_503=status[503], http_504=status[504], status_codes=dict(status),
    )
    return result


def distribution(values):
    ordered = sorted(values)
    return dict(n=len(values), mean=round(mean(values), 3),
                p50=round(loadtool.pct(ordered, 50), 3), p95=round(loadtool.pct(ordered, 95), 3))


async def benchmark(model, decode, items, tolerance, rates, duration, **settings):
    if not items or any(expected is None for _, expected in items):
        raise ValueError("모든 사진에 공식 연습 정답이 필요합니다.")
    stages = []
    for rps in rates:
        batches = Counter()
        samples = defaultdict(lambda: defaultdict(list))

        def observe(status, durations):
            # 서버의 200 응답에는 클라이언트가 오답으로 판정한 요청도 들어간다.
            group = samples[f"request_http_{status}"]
            for phase, ms in durations.items():
                group[phase].append(ms)

        def predict(images):
            size = len(images)
            batches[size] += 1
            phase = "model_error"
            started = time.monotonic()
            try:
                results = model(images)
                if len(results) == size:
                    phase = "pose_returned" if settings.get("detect") is not None else "model_returned"
                return results
            finally:
                # 호출당 한 번만 잰다. 일부 요청이 먼저 시간 초과돼도 모델은 계속 실행될 수 있다.
                elapsed = (time.monotonic() - started) * 1000
                samples[f"batch_{size}"][phase].append(elapsed)

        # 부하마다 서버를 닫아 시간 초과 후 남은 모델 작업까지 마무리한다.
        app = create_app(predict, decode, on_timing=observe, **settings)
        async with TestServer(app, host="127.0.0.1") as server:
            url = str(server.make_url("/")).rstrip("/")
            if await loadtool.wait_health(url, 5) < 0:
                raise RuntimeError("루프백 추론 서버가 준비되지 않았습니다.")
            rows, elapsed = await loadtool.run_load(
                url, rps, duration, items, proc_no=0, live=False, tol=tolerance)
        stage = summarize(rows, rps, duration, elapsed)
        stage["batches"] = dict(batches)
        stage["timings_ms"] = {group: {k: distribution(v) for k, v in phases.items()}
                               for group, phases in samples.items()}
        stages.append(stage)
    return stages


async def compare_batches(model, decode, items, tolerance, args):
    """앞뒤 순서로 두 번 실행해 같은 사진과 요청량에서 배치 크기만 비교한다."""
    reports = []
    for repetition, order in enumerate((args.sweep, args.sweep[::-1])):
        source = list(items)
        if repetition:
            random.Random(args.seed + 1).shuffle(source)
        for size in order:
            print(f"배치 {size} 비교 {repetition + 1}/2", file=sys.stderr, flush=True)
            stages = await benchmark(model, decode, source, tolerance, args.rps, args.duration,
                                     batch_size=size, wait_ms=args.wait_ms, pending_batches=args.queue,
                                     adaptive_wait=not args.fixed_wait, overload_wait_ms=args.overload_wait_ms,
                                     overload_window_ms=args.overload_window_ms)
            reports.append(dict(repetition=repetition + 1, batch=size, stages=stages))
    return reports


def rank_batches(trials):
    """매 반복의 구간별 성공률을 같은 가중치로 비교한다. 공식 시험 점수로 변환하지 않는다."""
    summaries = []
    for size in sorted({trial["batch"] for trial in trials}):
        rounds = [trial["stages"] for trial in trials if trial["batch"] == size]
        stages = [stage for group in rounds for stage in group]
        if not stages or not all(stage["schedule_ok"] for stage in stages):
            # 한 후보라도 부하 발송에 실패하면 전체 순위를 보류한다.
            return dict(valid=False, selected_batch=None, summaries=[])
        successes = [mean(stage["success_rate"] for stage in group) for group in rounds]
        correct = sum(s["counts"]["ok"] for s in stages)
        judged = sum(s["judged"] for s in stages)
        accuracy = correct / judged if judged else None
        latency = [s["p95_ms"] for s in stages if s["p95_ms"] is not None]
        worst_p95 = max(latency) if len(latency) == len(stages) else None
        summaries.append(dict(batch=size, correct=correct, sent=sum(s["sent"] for s in stages),
                              accuracy=accuracy, worst_round_success=min(successes),
                              mean_success=mean(successes), worst_stage_p95_ms=worst_p95,
                              eligible=accuracy is not None and accuracy >= .95 and worst_p95 is not None))
    # 부하의 한 구간에서라도 정답이 한 건도 없으면 지연을 비교할 수 없다.
    eligible = [s for s in summaries if s["eligible"]]
    best = max(eligible, key=lambda s: (s["worst_round_success"], s["mean_success"],
                                        -s["worst_stage_p95_ms"]), default=None)
    return dict(valid=True, selected_batch=best["batch"] if best else None, summaries=summaries)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rps", type=float, nargs="+", default=[1, 2, 4])
    parser.add_argument("--duration", type=int, default=5, help="요청량별 발송 시간(초)")
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument("--batch", type=int)
    sizes.add_argument("--sweep", type=int, nargs="+", help="여러 최대 배치 크기를 순서를 바꿔 두 차례씩 측정")
    parser.add_argument("--wait-ms", type=float, default=2)
    parser.add_argument("--fixed-wait", action="store_true", help="단독 요청도 배치 대기 적용")
    parser.add_argument("--overload-wait-ms", type=float, default=0)
    parser.add_argument("--overload-window-ms", type=float, default=100)
    parser.add_argument("--queue", type=int, choices=(0, 1), default=1)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--native", choices=("plain", "packed"))
    device_options.add_options(parser)
    parser.add_argument("--profile", choices=("base", "fold", "layout", "both", "fused", "filtered", "compact", "postprocess", "direct"))
    args = parser.parse_args(argv)
    if args.sweep is None and args.batch is None:
        args.batch = 4
    args.profile = args.profile or ("filtered" if args.native else "base")
    if args.duration < 1 or any(not math.isfinite(r * args.duration) or r * args.duration < 1 for r in args.rps):
        parser.error("요청량마다 1건 이상 발송할 수 있도록 양수 RPS와 발송 시간을 확인하세요.")
    if not all(1 <= n <= 32 for n in (args.sweep or [args.batch])) or not 0 <= args.wait_ms <= 50:
        parser.error("배치 크기 1~32, 배치 대기 0~50ms를 확인하세요.")
    if args.sweep and (len(set(args.sweep)) != len(args.sweep) or len(args.sweep) < 2):
        parser.error("비교할 배치 크기를 서로 다르게 두 개 이상 지정하세요.")
    if (not 0 <= args.overload_wait_ms <= 50 or not 0 < args.overload_window_ms <= 1000
            or args.overload_wait_ms and (args.queue or args.fixed_wait)):
        parser.error("과부하 대기는 --queue 0 적응형 모드, 0~50ms 대기와 0 초과 1000ms 이하 구간을 사용하세요.")
    if args.native and (args.device, args.precision, args.profile) != ("cpu", "fp32", "filtered"):
        parser.error("로컬 변환 모델은 CPU, FP32, filtered에서만 사용할 수 있습니다.")
    device_options.validate(parser, args, args.sweep or [args.batch])
    if args.device == "cpu" and args.precision == "fp16":
        parser.error("FP16은 CUDA 장치에서만 지원합니다.")
    return args


def main():
    args = parse_args()
    data = HERE / "data"
    items, tolerance = loadtool.load_answers(
        data / "practice_answers_v1.jsonl", data / "coco_practice_v1/images")
    if len(items) != 1000:
        raise SystemExit("연습 사진과 정답 1,000쌍을 확인하세요.")
    random.Random(args.seed).shuffle(items)
    # 모델 로딩 진단은 표준 오류로 보내고 표준 출력에는 JSON 한 건만 남긴다.
    with redirect_stdout(sys.stderr):
        sizes = args.sweep or [args.batch]
        if args.native:
            from native_cpu import NativeCPU, decode_jpeg
            model = NativeCPU(packed=args.native == "packed")
        else:
            from model import Model, decode_jpeg
            model = Model(args.device, args.precision, args.profile, **device_options.options(args, sizes))
        model.warmup()
        if args.device.startswith("cuda"):
            # 정적 컴파일은 단독 요청과 중간 크기의 배치도 별도 코드가 필요하다.
            for size in range(2, max(sizes) + 1) if args.compile_features else sizes:
                if size > 1:
                    model([decode_jpeg(path.read_bytes()) for path, _ in items[:size]])
        graphs = device_options.captured(model, args, sizes)
        initial = device_options.counters(graphs)
        if args.sweep:
            trials = asyncio.run(compare_batches(model, decode_jpeg, items, tolerance, args))
            stages = [s for trial in trials for s in trial["stages"]]
            report = dict(settings=vars(args), trials=trials, comparison=rank_batches(trials))
        else:
            stages = asyncio.run(benchmark(
                model, decode_jpeg, items, tolerance, args.rps, args.duration, batch_size=args.batch,
                wait_ms=args.wait_ms, pending_batches=args.queue, adaptive_wait=not args.fixed_wait,
                overload_wait_ms=args.overload_wait_ms, overload_window_ms=args.overload_window_ms))
            report = dict(settings=vars(args), stages=stages)
        report.update(device_options.report(model, args, graphs, initial))
    print(json.dumps(report, allow_nan=False))
    return 0 if all(s["schedule_ok"] for s in stages) else 2


if __name__ == "__main__":
    sys.exit(main())
