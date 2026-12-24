"""연습 자료를 컨테이너 또는 로컬 CPU 모델에 넣어 배치별 오차와 처리량을 비교한다."""
import argparse
import asyncio
import json
import os
import platform
import random
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import torch

source = Path(__file__).resolve().parent.parent / "inference"
sys.path.insert(0, str(source) if (source / "server.py").is_file() else "/app")
from aiohttp.test_utils import TestServer
from server import create_app
from practice_loadtool_v1.loadtool import (
    TIMEOUT_SEC, check_answer, load_answers, mean_dist, pct, run_load, summarize, wait_health, with_random_comment,
)


async def http_check(model, items, tolerance, batch, concurrent, decode_jpeg, *, pipeline=None):
    # 컨테이너와 네이티브 CPU 모두 루프백에서만 검사한다.
    app = create_app(pipeline or model, decode_jpeg, batch_size=batch, pipeline=pipeline)
    async with TestServer(app, host="127.0.0.1") as server:
        url = str(server.make_url("/")).rstrip("/")
        if await wait_health(url, 5) < 0:
            raise RuntimeError("준비 상태 확인 실패")
        # 공식 클라이언트를 한 건씩 동시에 시작해 서로 다른 사진과 요청 ID를 검증한다.
        trials = await asyncio.gather(*(run_load(url, 1, 1, items, i, False, tolerance)
                                        for i in range(concurrent)))
        rows = [row for records, _ in trials for row in records]
        result = summarize(rows, concurrent, concurrent, max(elapsed for _, elapsed in trials))
        # 동시에 발송하는 데 걸린 시간은 서버 처리량을 의미하지 않는다.
        result.pop("actual_rps", None)
        result.pop("planned_rps", None)
        result["status_codes"] = dict(Counter(r[3] for r in rows))
        if not result["counts"]["ok"]:
            # 성공한 요청이 없을 때 성공 지연이 0ms로 보이지 않도록 한다.
            for key in ("p50_ms", "p95_ms", "p99_ms", "max_ms"):
                result[key] = None
        print(json.dumps({"http_smoke": result}), flush=True)
        return result["counts"]["ok"] == concurrent


def evaluate(model, items, tolerance, batch, timings=False, device="cpu", decode_jpeg=None):
    if decode_jpeg is None:
        from model import decode_jpeg
    errors = []
    stages = Counter()
    max_px = max_mm = 0
    full_batches_ms = []
    over_limit = 0
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    def mark(name):
        nonlocal previous
        # 계측 중에만 비동기 커널을 기다린다. 처리량 측정과 구분한다.
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        now = time.perf_counter()
        stages[name] += now - previous
        previous = now

    started = time.perf_counter()
    for i in range(0, len(items), batch):
        group = items[i:i + batch]
        previous = time.perf_counter()
        images = [decode_jpeg(with_random_comment(p.read_bytes())) for p, _ in group]
        if timings:
            mark("read_decode")
        before_model = time.perf_counter()
        result = model(images, mark if timings else None)
        # 좌표가 CPU 목록으로 반환될 때까지 측정한다. 불완전한 마지막 배치는 분포에서 뺀다.
        elapsed = time.perf_counter() - before_model
        if elapsed > TIMEOUT_SEC:
            over_limit += len(group)
        if len(group) == batch:
            full_batches_ms.append(elapsed * 1000)
        for (file, expected), (xy, xyz) in zip(group, result, strict=True):
            status, detail = check_answer(dict(keypoints_2d=xy, keypoints_3d=xyz), expected, tolerance)
            max_px = max(max_px, mean_dist(xy, expected["k2"]))
            max_mm = max(max_mm, 1000 * mean_dist(xyz, expected["k3"]))
            if status != "ok":
                errors.append((file.name, detail))
        if timings:
            mark("verify")
        completed = i + len(group)
        if completed // 50 > i // 50:
            print(f"좌표 확인 {completed}/{len(items)}장, 오답 {len(errors)}장, "
                  f"추론만으로 시간 초과 {over_limit}장", file=sys.stderr, flush=True)
    seconds = time.perf_counter() - started
    full_batches_ms.sort()
    measured = len(full_batches_ms)
    distribution = None
    if measured:
        distribution = dict(samples=measured, images_per_second=round(1000 * measured * batch / sum(full_batches_ms), 3),
                            **{f"p{q}_ms": round(pct(full_batches_ms, q), 3) for q in (50, 95, 99)})
    return dict(batch=batch, n=len(items), wrong=len(errors), accuracy=1 - len(errors) / len(items),
                seconds=round(seconds, 3), images_per_second=round(len(items) / seconds, 3),
                full_batch_model=distribution, partial_images=len(items) % batch,
                images_over_model_deadline=over_limit,
                peak_allocated_mib=(round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
                                    if device.startswith("cuda") else None),
                ms_per_image={k: round(1000 * v / len(items), 3) for k, v in stages.items()},
                max_mean_px=round(max_px, 5), max_mean_mm=round(max_mm, 5),
                first_errors=errors[:10])


def main():
    import device_options
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--profile", default="base")
    device_options.add_options(parser)
    parser.add_argument("--native", choices=("plain", "packed"), help="로컬 CPU 변환 모델 사용")
    parser.add_argument("--seed", type=int, help="같은 표본으로 설정을 비교할 때 사용할 난수 시드")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--batch", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--timings", action="store_true", help="단계별 장당 평균 시간 측정")
    parser.add_argument("--http", action="store_true", help="공식 클라이언트로 로컬 1건의 정답과 제한 시간 확인")
    parser.add_argument("--http-burst", type=int, help="최대 배치로 로컬 서버를 띄워 동시 HTTP 요청 검사")
    args = parser.parse_args()
    data = Path(__file__).parent / "data"
    items, tolerance = load_answers(data / "practice_answers_v1.jsonl", data / "coco_practice_v1/images")
    if len(items) != 1000 or not 1 <= args.limit <= 1000 or not all(1 <= b <= 32 for b in args.batch):
        parser.error("연습 사진 1,000장, 표본 1~1,000장, 배치 크기 1~32를 확인하세요.")
    if args.http_burst is not None and not 1 <= args.http_burst <= min(32, args.limit):
        parser.error("동시 요청 수는 1~32건 사이에서 표본 수 이내여야 합니다.")
    device_options.validate(parser, args, args.batch)
    if args.seed is not None:
        random.Random(args.seed).shuffle(items)
    if args.native:
        if args.device != "cpu" or args.precision != "fp32" or args.profile != "filtered":
            parser.error("로컬 변환 모델은 CPU, FP32, filtered 설정에서만 사용할 수 있습니다.")
        from native_cpu import NativeCPU, decode_jpeg
        model = NativeCPU(packed=args.native == "packed")
    else:
        from model import Model, decode_jpeg
        model = Model(args.device, args.precision, args.profile, **device_options.options(args, args.batch))
    model.warmup()
    runtime = dict(architecture=platform.machine(), torch=str(torch.__version__), opencv=cv2.__version__,
                   device_name=torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else "cpu")
    if args.batch_pixels:
        runtime["batch_pixels"] = True
    if os.getenv("OMP_WAIT_POLICY"):
        runtime["omp_wait_policy"] = os.getenv("OMP_WAIT_POLICY")
        runtime["kmp_blocktime"] = os.getenv("KMP_BLOCKTIME")
    graphs = device_options.captured(model, args, args.batch)
    for name, graph in graphs.items():
        runtime[f"{name}_graph_batches"] = graph.captured_batches
    worst = 1
    for size in args.batch:
        if args.device.startswith("cuda") and size > 1 and args.limit >= size:
            # 배치 크기별 첫 커널 초기화를 측정에서 분리한다.
            model([decode_jpeg(p.read_bytes()) for p, _ in items[:size]])
            remainder = args.limit % size
            if args.compile_features and remainder > 1:
                model([decode_jpeg(p.read_bytes()) for p, _ in items[:remainder]])
        initial = device_options.counters(graphs)
        result = evaluate(model, items[:args.limit], tolerance, size, args.timings, args.device, decode_jpeg)
        result.update(device_options.report(model, args, graphs, initial, size=size))
        print(json.dumps(dict(device=args.device, precision=args.precision, profile=args.profile, native=args.native,
                              threads=torch.get_num_threads(), runtime=runtime,
                              folded=model.folded, seed=args.seed, **result)), flush=True)
        worst = min(worst, result["accuracy"])
    if args.compile_features and args.http_burst:
        for size in range(2, min(max(args.batch), args.http_burst) + 1):
            model([decode_jpeg(p.read_bytes()) for p, _ in items[:size]])
    if (args.http or args.http_burst) and not asyncio.run(
            http_check(model, items, tolerance, max(args.batch), args.http_burst or 1, decode_jpeg)):
        return 2
    return 0 if worst >= .95 else 1


if __name__ == "__main__":
    sys.exit(main())
