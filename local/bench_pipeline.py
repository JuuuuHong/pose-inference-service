"""공식 연습 자료와 루프백 클라이언트로 검출 전처리 선실행 여부만 교차 비교한다."""
import asyncio
import json
import random
import sys
from contextlib import redirect_stdout

if __package__:
    from . import bench_model as bench
else:
    import bench_model as bench
from pipeline import DetectionPipeline


async def compare(model, decode, items, tolerance, args):
    pipeline = DetectionPipeline(model)
    reports = []
    for repeat, order in enumerate(((False, True), (True, False))):
        source = list(items)
        random.Random(args.seed + repeat).shuffle(source)
        for enabled in order:
            current = pipeline if enabled else None
            stages = await bench.benchmark(
                current or model, decode, source, tolerance, args.rps, args.duration,
                pipeline=current, batch_size=args.batch, wait_ms=args.wait_ms,
                pending_batches=args.queue, adaptive_wait=not args.fixed_wait,
                overload_wait_ms=args.overload_wait_ms, overload_window_ms=args.overload_window_ms)
            reports.append(dict(repetition=repeat + 1, prefetch=enabled, stages=stages))
    return reports


def main():
    args = bench.parse_args()
    if args.native or args.sweep:
        raise SystemExit("MMDetection 컨테이너에서 --batch 한 가지 크기로 비교하세요.")
    data = bench.HERE / "data"
    items, tolerance = bench.loadtool.load_answers(
        data / "practice_answers_v1.jsonl", data / "coco_practice_v1/images")
    if len(items) != 1000:
        raise SystemExit("연습 사진과 정답 1,000쌍을 확인하세요.")
    with redirect_stdout(sys.stderr):
        from model import Model, decode_jpeg
        model = Model(args.device, args.precision, args.profile, **bench.device_options.options(args, [args.batch]))
        model.warmup()
        if args.device.startswith("cuda") and args.batch > 1:
            for size in range(2, args.batch + 1) if args.compile_features else [args.batch]:
                model([decode_jpeg(path.read_bytes()) for path, _ in items[:size]])
        graphs = bench.device_options.captured(model, args, [args.batch])
        initial = bench.device_options.counters(graphs)
        trials = asyncio.run(compare(model, decode_jpeg, items, tolerance, args))
        runtime = bench.device_options.report(model, args, graphs, initial)
    valid = all(s["schedule_ok"] for trial in trials for s in trial["stages"])
    print(json.dumps(dict(settings=vars(args), trials=trials, schedule_ok=valid, **runtime), allow_nan=False))
    return 0 if valid else 2


if __name__ == "__main__":
    sys.exit(main())
