"""검출에 올린 원본 BGR 버퍼로 관절 입력을 만드는 MPS 독립 실험."""

import argparse
import asyncio
import json
import math
import os
import random
from collections import Counter
from pathlib import Path
from threading import Lock
from time import perf_counter

import cv2
import numpy as np
import torch

if __package__:
    from . import warp_review as warp
    from .metal_bench import CompactMetal
    from .metal_layers import bounds
    from .native_cpu import decode_jpeg, pose_input, resize_batch
else:
    import warp_review as warp
    from metal_bench import CompactMetal
    from metal_layers import bounds
    from native_cpu import decode_jpeg, pose_input, resize_batch


# 부호 있는 시프트와 반정밀도 연산에 의존하지 않고 격자 하나당 RGB 세 값을 합성한다.
SHADER = """
#include <metal_stdlib>
using namespace metal;

inline int floor32(int v) {
    return v < 0 ? -((31-v) / 32) : v / 32;
}

inline int3 rgb_at(device const uchar *src, device const int *m, int x, int y) {
    if (x < 0 || y < 0 || x >= m[3] || y >= m[2]) return int3(0);
    int p = 3 * (m[0] + m[1] * y + x);
    return int3(int(src[p+2]), int(src[p+1]), int(src[p]));
}

inline void interpolate(device uchar *out, device const uchar *src,
                        device const int *table, uint gid, bool general) {
    const int i = int(gid) / (384 * 288);
    const int pixel = int(gid) % (384 * 288);
    const int x = pixel % 288, y = pixel / 288;
    device const int *m = table + i * (general ? 1348 : 676);
    const int qx = general ? floor32(m[4+x] + m[4+576+y]) : m[4+x];
    const int qy = general ? floor32(m[4+288+x] + m[4+576+384+y]) : m[4+288+y];
    const int l = floor32(qx), t = floor32(qy);
    const int fx = qx - 32*l, fy = qy - 32*t;
    const int3 a = rgb_at(src,m,l,t)*(32-fx) + rgb_at(src,m,l+1,t)*fx;
    const int3 b = rgb_at(src,m,l,t+1)*(32-fx) + rgb_at(src,m,l+1,t+1)*fx;
    const int3 rgb = (a*(32-fy) + b*fy + 512) / 1024;
    const int dest = 3 * ((m[0] / (640 * 640)) * 384 * 288 + pixel);
    out[dest] = uchar(rgb.x);
    out[dest+1] = uchar(rgb.y);
    out[dest+2] = uchar(rgb.z);
}

kernel void warp_axes(device uchar *out, device const uchar *src, device const int *table,
                      uint gid [[thread_position_in_grid]]) {
    interpolate(out, src, table, gid, false);
}

kernel void warp_full(device uchar *out, device const uchar *src, device const int *table,
                      uint gid [[thread_position_in_grid]]) {
    interpolate(out, src, table, gid, true);
}
"""


class MetalWriter:
    def __init__(self):
        if not hasattr(torch.mps, "compile_shader"):
            raise RuntimeError("현재 PyTorch에 MPS 셰이더 컴파일 기능이 없습니다. --kernel tensor를 사용하세요.")
        try:
            self.library = torch.mps.compile_shader(SHADER)
        except RuntimeError as exc:
            raise RuntimeError(f"정수 보간 셰이더 컴파일 실패. --kernel tensor도 지원합니다. {exc}") from exc

    def __call__(self, detector, table, out):
        if (detector.device.type != "mps" or table.device != detector.device or out.device != detector.device
                or table.dtype != torch.int32 or table.ndim != 2
                or table.shape[1] not in (warp.COMPACT, warp.GENERAL)
                or not 1 <= len(table) <= len(detector) <= 16
                or detector.shape[1:] != (640, 640, 3) or out.shape != (len(detector), warp.H, warp.W, 3)
                or detector.dtype != torch.uint8 or out.dtype != torch.uint8
                or not all(t.is_contiguous() for t in (detector, table, out))):
            raise ValueError("MPS 보간 커널의 입력 및 출력 형식을 확인하세요.")
        fn = self.library.warp_axes if table.shape[1] == warp.COMPACT else self.library.warp_full
        fn(out, detector, table, threads=[len(table) * warp.H * warp.W])


def verify_kernel(device, rule, writer):
    """실제 측정 전에 축별 표와 일반 표를 모두 검사한다. CPU 자동 대체는 허용하지 않는다."""
    rng = np.random.default_rng(298)
    source = np.full((2, 640, 640, 3), 114, np.uint8)
    original = rng.integers(256, size=(424, 640, 3), dtype=np.uint8)
    source[1, :424] = original
    data = torch.from_numpy(source).to(device)
    for general in (False, True):
        forward = (np.float64([[.89, .125, 31.84], [-.04, .918, 11.77]]) if general
                   else np.float64([[.875, 0, 7.125], [0, .875, 19.875]]))
        cols, rows = warp.deltas(forward, rule)
        axes = np.concatenate((cols.ravel(), rows.ravel())) if general else warp.compact(cols, rows)
        meta = np.int32([640 * 640, 640, 424, 640])
        table = torch.from_numpy(np.concatenate((meta, axes))[None]).to(device)
        if writer is None:
            actual = warp.warp_rgb(data.view(-1, 3), table)[0]
        else:
            out = data.new_zeros((2, warp.H, warp.W, 3))
            writer(data, table, out)
            if out[0].cpu().numpy().any():
                raise RuntimeError("검출 배치의 다른 사진에 보간 결과가 섞였습니다.")
            actual = out[1]
        expected = cv2.warpAffine(original, forward, (warp.W, warp.H))
        if not np.array_equal(actual.cpu().numpy(), expected[:, :, ::-1]):
            raise RuntimeError("보간 커널의 합성 사진 대조 실패로 측정을 중단합니다.")
    # 검출 버퍼에서 꺼낸 사진과 CPU에서 자른 사진이 섞여도 각 요청의 위치가 같아야 한다.
    small = rng.integers(256, size=(341, 490, 3), dtype=np.uint8)
    boxes = np.float32([[5.25, 2.75, 384, 243], [18, 210, 604, 424]])
    images = [small, original]
    pixels, centers, scales, _ = warp.hybrid(images, boxes, data, rule, write=writer)
    result = pixels.cpu().numpy()
    for i, (image, box) in enumerate(zip(images, boxes, strict=True)):
        rgb, center, scale = pose_input(image, box)
        if (not np.array_equal(rgb, result[i]) or not np.array_equal(center, centers[i])
                or not np.array_equal(scale, scales[i])):
            raise RuntimeError("혼합 배치 순서 또는 픽셀·중심·크기가 OpenCV 기준과 다릅니다.")


class WarpModel:
    """한 호출 안에서만 MPS 검출 원본을 보존한다. 입력과 중간 텐서는 멤버에 남기지 않는다."""

    def __init__(self, model, rule, *, device="mps", writer=None, audit=False):
        self.base, self.rule, self.device = model, rule, torch.device(device)
        self.writer, self.audit = writer, audit
        self.lock = Lock()
        self.stats = Counter()

    def release_stats(self):
        stats, self.stats = self.stats, Counter()
        return stats

    def compare(self, images, boxes, inputs, centers, scales, axes, result):
        rows = [pose_input(im, box) for im, box in zip(images, boxes, strict=True)]
        ref, c, s = (np.stack(parts) for parts in zip(*rows, strict=True))
        actual = inputs.cpu().numpy()
        ref_axes = self.base.pose(torch.from_numpy(ref))
        baseline = self.base.coordinates(ref_axes, c, s, images)
        for i, ((xy, xyz), (a, b)) in enumerate(zip(result, baseline, strict=True)):
            self.stats["rgb_exact"] += int(np.array_equal(ref[i], actual[i]))
            self.stats["center_exact"] += int(np.array_equal(c[i], centers[i]))
            self.stats["scale_exact"] += int(np.array_equal(s[i], scales[i]))
            self.stats["bins_exact"] += int(np.array_equal(axes[i, :, :3], ref_axes[i, :, :3]))
            self.stats["pose_exact"] += int(np.array_equal(xy, a) and np.array_equal(xyz, b))
            self.stats["max_rgb_delta"] = max(self.stats["max_rgb_delta"], int(cv2.absdiff(ref[i], actual[i]).max()))

    @torch.inference_mode()
    def __call__(self, images, mark=None):
        with self.lock:
            detector = outputs = inputs = None
            try:
                pixels, sizes = resize_batch(images)
                inverse = np.float32([[w / rw, h / rh] * 2 for h, w, rh, rw in sizes])
                detector = torch.from_numpy(pixels).to(self.device)
                del pixels
                if mark:
                    mark("det_prepare")
                outputs = self.base.det(detector)
                if mark:
                    mark("det_forward")
                boxes = self.base.boxes(outputs, images, inverse)
                outputs = None
                if mark:
                    mark("pick_boxes")
                try:
                    inputs, centers, scales, upload = warp.hybrid(images, boxes, detector, self.rule,
                                                                  write=self.writer)
                except (NotImplementedError, RuntimeError) as exc:
                    raise RuntimeError(f"정수 RGB 보간 또는 배치 조립에 실패했습니다. {exc}") from exc
                if inputs.device.type != self.device.type or inputs.dtype != torch.uint8:
                    raise RuntimeError("보간 결과가 지정한 장치에 없습니다.")
                self.stats["images"] += len(images)
                self.stats["reused"] += sum(max(h, w) == 640 for h, w, _, _ in sizes)
                self.stats["upload_bytes"] += upload
                self.stats["reference_upload_bytes"] += inputs.nbytes
                if mark:
                    mark("pose_prepare")
                axes = self.base.pose(inputs)
                if mark:
                    mark("pose_forward")
                result = self.base.coordinates(axes, centers, scales, images)
                if mark:
                    mark("coordinates")
                if self.audit:
                    self.compare(images, boxes, inputs, centers, scales, axes, result)
                    if mark:
                        mark("audit")
                return result
            finally:
                if self.device.type == "mps":
                    torch.mps.synchronize()
                del detector, outputs, inputs


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, nargs="+", default=[4])
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=541)
    parser.add_argument("--kernel", choices=("shader", "tensor"), default="shader")
    parser.add_argument("--compact", action="store_true", help="기존 명령 호환용. 항상 축약 모델 사용")
    parser.add_argument("--half", choices=("det", "pose"), nargs="+", default=[])
    parser.add_argument("--preconvert", action="store_true")
    parser.add_argument("--det-fp16")
    parser.add_argument("--pose-fp16")
    parser.add_argument("--audit", action="store_true", help="기준 관절 경로도 실행해 출력과 입력 모두 대조")
    parser.add_argument("--http-only", action="store_true")
    parser.add_argument("--rps", nargs="+", type=float)
    parser.add_argument("--seconds", type=int, default=10)
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= 1000 or any(not 1 <= n <= min(16, args.limit) for n in args.batch):
        parser.error("표본 1~1,000장과 배치 1~16을 확인하세요.")
    if args.seconds < 1 or any(not math.isfinite(r*args.seconds) or r*args.seconds < 1 for r in args.rps or []):
        parser.error("각 부하 구간에서 한 건 이상 발송해야 합니다.")
    if args.http_only and not args.rps:
        parser.error("--http-only에는 --rps가 필요합니다.")
    if args.audit and args.rps:
        parser.error("관절 모델을 두 번 실행하는 --audit와 HTTP 부하 검사는 분리하세요.")
    if args.preconvert and not args.half:
        parser.error("--preconvert에는 --half가 필요합니다.")
    args.scopes = {k: s for k, s in (("det", args.det_fp16), ("pose", args.pose_fp16)) if s}
    if set(args.scopes).intersection(args.half):
        parser.error("동일 모델의 전체와 부분 정밀도 변환은 함께 지정할 수 없습니다.")
    try:
        for key, scope in args.scopes.items():
            bounds(key, scope)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def audit_passed(stats, n):
    return all(stats[k] == n for k in ("images", "rgb_exact", "center_exact", "scale_exact",
                                        "bins_exact", "pose_exact")) and not stats["max_rgb_delta"]


def main(argv=None):
    args = parse_args(argv)
    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("CPU 연산 대체가 꺼진 MPS가 필요합니다.")
    if __package__:
        from .bench_model import benchmark
        from .evaluate import evaluate, load_answers
    else:
        from bench_model import benchmark
        from evaluate import evaluate, load_answers
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    root = Path(__file__).resolve().parent / "data"
    items, tol = load_answers(root / "practice_answers_v1.jsonl", root / "coco_practice_v1/images")
    if len(items) != 1000:
        raise ValueError("연습 사진과 정답 1,000쌍이 필요합니다.")
    random.Random(args.seed).shuffle(items)
    items = items[:args.limit]
    started = perf_counter()
    rule = warp.calibrate()
    writer = MetalWriter() if args.kernel == "shader" else None
    try:
        verify_kernel("mps", rule, writer)
    except (RuntimeError, NotImplementedError) as exc:
        raise RuntimeError(f"MPS {args.kernel} 정수 보간 사전 검사 실패. {exc}") from exc
    base = CompactMetal(args.half, args.preconvert, args.scopes)
    model = WarpModel(base, rule, writer=writer, audit=args.audit)
    sample = [decode_jpeg(path.read_bytes()) for path, _ in items[:max(args.batch)]]
    for _ in range(3):
        model(sample[:1])
    for n in (range(2, max(args.batch)+1) if args.rps else sorted(set(args.batch) - {1})):
        model(sample[:n])
    del sample
    model.release_stats()
    base.release_stats()
    meta = dict(device="mps", torch=str(torch.__version__), opencv=cv2.__version__, seed=args.seed,
                kernel=args.kernel, audit=args.audit, fused=rule, output_dtypes=base.dtypes,
                autocast=args.half, preconverted=args.preconvert, fp16_convs=args.scopes,
                startup_s=round(perf_counter() - started, 3))
    passed = True
    for n in args.batch:
        if not args.http_only:
            report = evaluate(model, items, tol, n, timings=True, decode_jpeg=decode_jpeg)
            stats = model.release_stats()
            matched = audit_passed(stats, len(items)) if args.audit else None
            correct = not report["wrong"] and not report["images_over_model_deadline"]
            passed &= correct and matched is not False
            print(json.dumps(dict(**meta, **report, warp=stats, compact=base.release_stats(),
                                  same_as_opencv=matched, audit_passed=(matched and correct) if args.audit else None),
                             allow_nan=False), flush=True)
        if args.rps:
            stages = asyncio.run(benchmark(model, decode_jpeg, items, tol, args.rps, args.seconds, batch_size=n))
            passed &= all(s["schedule_ok"] and s["counts"]["ok"] == s["planned"] for s in stages)
            print(json.dumps(dict(**meta, batch=n, stages=stages, compact=base.release_stats(),
                                  warp=model.release_stats()), allow_nan=False), flush=True)
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
