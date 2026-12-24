"""동일 입력의 모델 출력과 각 경로에서 독립적으로 복원한 최종 좌표를 비교한다."""
import argparse
import json
import random
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
import torch

from native_cpu import NativeCPU, decode_jpeg
from onnx_cpu import OnnxCPU
from onnx_export import MODELS
from practice_loadtool_v1.loadtool import check_answer, load_answers, mean_dist, with_random_comment


def compare_outputs(name, reference, converted, report):
    def flatten(outputs):
        return (*outputs[0], *outputs[1]) if name == "det" else outputs

    for key, left, right in zip(MODELS[name][1], flatten(reference), flatten(converted), strict=True):
        if left.shape != right.shape or left.dtype != right.dtype:
            raise ValueError(f"{name}/{key} 출력 모양 또는 자료형이 다릅니다.")
        original = left.numpy()
        diff = np.abs(original - right.numpy())
        if not np.isfinite(diff).all():
            raise ValueError(f"{name}/{key} 비정상 출력")
        peak = float(diff.max())
        mean = float(diff.mean(dtype=np.float64))
        row = report.setdefault(key, dict(max_abs=0., max_batch_mae=0.))
        row["max_abs"] = max(row["max_abs"], peak)
        row["max_batch_mae"] = max(row["max_batch_mae"], mean)


def compare_coordinates(predictions, targets, tolerance):
    errors = []
    for (xy, xyz), answer in zip(predictions, targets, strict=True):
        status, _ = check_answer(dict(keypoints_2d=xy, keypoints_3d=xyz), answer, tolerance)
        errors.append((status == "ok", mean_dist(xy, answer["k2"]), 1000 * mean_dist(xyz, answer["k3"])))
    return dict(passed=sum(ok for ok, _, _ in errors), max_mean_px=round(max(e[1] for e in errors), 6),
                max_mean_mm=round(max(e[2] for e in errors), 6))


def compare_compact(models, items, tolerance, batch):
    """원본과 축약 경로를 번갈아 먼저 실행한다. 워밍업 출력과 준비 시간은 제외한다."""
    predictions = {k: [] for k in models}
    seconds = dict.fromkeys(models, 0.)
    for model in models.values():
        model.output_bytes = dict.fromkeys(MODELS, 0)
    for index, start in enumerate(range(0, len(items), batch)):
        group = items[start:start + batch]
        images = [decode_jpeg(with_random_comment(p.read_bytes())) for p, _ in group]
        for key in (reversed(models) if index % 2 else models):
            begin = perf_counter()
            predictions[key].extend(models[key](images))
            seconds[key] += perf_counter() - begin
        if (start + len(group)) // 16 > start // 16:
            print(f"원본과 축약 비교 {start + len(group)}/{len(items)}장", file=sys.stderr, flush=True)
    same = sum(a == b for a, b in zip(predictions["original"], predictions["compact"], strict=True))
    answers = [a for _, a in items]
    details = {k: dict(seconds=round(seconds[k], 4), output_bytes=model.output_bytes,
                       **compare_coordinates(predictions[k], answers, tolerance)) for k, model in models.items()}
    return dict(n=len(items), batch=batch, identical=same, **details)


class Observe:
    """비교 직전 한 배치의 모델 입력과 출력을 보관한다. 추론 결과 재사용은 하지 않는다."""
    def __init__(self, model):
        self.model = model

    def __call__(self, pixels):
        self.pixels = pixels
        self.outputs = self.model(pixels)
        return self.outputs


@torch.inference_mode()
def compare(original, converted, items, tolerance, batch):
    raw = {}
    expected, actual, answers = [], [], []
    times = [0., 0.]
    different_crops = 0
    for start in range(0, len(items), batch):
        group = items[start:start + batch]
        images = [decode_jpeg(with_random_comment(path.read_bytes())) for path, _ in group]
        answers.extend(answer for _, answer in group)
        for index, (model, results) in enumerate(((original, expected), (converted, actual))):
            begin = perf_counter()
            results.extend(model(images))
            times[index] += perf_counter() - begin
        for name in MODELS:
            left, right = getattr(original, name), getattr(converted, name)
            same = torch.equal(left.pixels, right.pixels)
            if name == "det" and not same:
                raise ValueError("검출기 입력이 다릅니다.")
            if not same:
                # 박스 차이에 따른 입력 변화가 원시 모델 오차에 섞이지 않도록 한다.
                different_crops += int((left.pixels != right.pixels).flatten(1).any(1).sum())
            outputs = right.outputs if same else right.model(left.pixels)
            compare_outputs(name, left.outputs, outputs, raw)
    target = [dict(k2=xy, k3=xyz) for xy, xyz in expected]
    return dict(batch=batch, n=len(items), different_crops=different_crops, raw=raw,
                torch_seconds=round(times[0], 4), onnx_seconds=round(times[1], 4),
                torch_vs_answers=compare_coordinates(expected, answers, tolerance),
                onnx_vs_answers=compare_coordinates(actual, answers, tolerance),
                onnx_vs_torch=compare_coordinates(actual, target, tolerance))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=233)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--threads", type=int, default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--onnx-only", action="store_true", help="TorchScript 실행 없이 공식 정답과 처리 시간 확인")
    mode.add_argument("--compare-compact", action="store_true", help="원본 ONNX와 축약 그래프의 좌표와 출력 크기 비교")
    args = parser.parse_args()
    data = Path(__file__).resolve().parent / "data"
    items, tolerance = load_answers(data / "practice_answers_v1.jsonl", data / "coco_practice_v1/images")
    if (not 1 <= args.limit <= len(items) or not 1 <= args.threads <= 64 or
            any(size < 1 or size > min(32, args.limit) for size in args.batch)):
        parser.error("표본 수, 스레드 수, 배치 크기를 확인하세요.")
    random.Random(args.seed).shuffle(items)
    torch.set_num_threads(args.threads)
    converted = OnnxCPU(args.threads)
    settings = dict(seed=args.seed, threads=args.threads, runtime=ort.__version__, device="cpu")
    if args.compare_compact:
        models = dict(original=converted, compact=OnnxCPU(args.threads, compact=True))
        for model in models.values():
            model.warmup()
        passed = True
        for size in args.batch:
            report = compare_compact(models, items[:args.limit], tolerance, size)
            print(json.dumps(dict(**settings, **report), allow_nan=False), flush=True)
            passed &= (report["identical"] == args.limit and report["compact"]["passed"] >= .95 * args.limit)
        return 0 if passed else 1
    if args.onnx_only:
        from evaluate import evaluate
        converted.warmup()
        passed = True
        for size in args.batch:
            report = evaluate(converted, items[:args.limit], tolerance, size, timings=True, decode_jpeg=decode_jpeg)
            print(json.dumps(dict(**settings, **report), allow_nan=False), flush=True)
            passed &= report["accuracy"] >= .95
        return 0 if passed else 1
    original = NativeCPU(packed=False)
    for model in (original, converted):
        model.warmup()
        model.det, model.pose = Observe(model.det), Observe(model.pose)
    passed = True
    for size in args.batch:
        report = compare(original, converted, items[:args.limit], tolerance, size)
        report.update(settings)
        print(json.dumps(report, allow_nan=False), flush=True)
        passed &= (report["onnx_vs_torch"]["passed"] == args.limit
                   and report["onnx_vs_answers"]["passed"] >= .95 * args.limit)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
