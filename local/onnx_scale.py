"""검출 입력 해상도를 줄일 때의 합성곱 연산량과 실제 좌표 오차를 독립적으로 평가한다."""
import argparse
import json
import math
import random
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

from native_cpu import decode_jpeg, pose_input
from onnx_compact import COMPACT
from onnx_cpu import OnnxCPU
from onnx_validate import compare_coordinates
from practice_loadtool_v1.loadtool import load_answers, with_random_comment


def conv_ops(model):
    # 묶음 합성곱에서도 가중치의 두 번째 차원은 묶음당 입력 채널 수다.
    # 곱셈과 덧셈을 두 번으로 세며 활성화, 행렬 곱, 통신은 합계에서 제외한다.
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 1
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in inferred.graph.value_info}
    shapes.update({w.name: list(w.dims) for w in inferred.graph.initializer})
    pooled = {n.output[0] for n in inferred.graph.node if n.op_type == "GlobalAveragePool"}
    count = total = fixed = 0
    for node in inferred.graph.node:
        if node.op_type == "Conv":
            weights, output = shapes[node.input[1]], shapes[node.output[0]]
            if (len(weights) != 4 or len(output) != 4 or not all(weights + output)
                    or weights[0] != output[1] or output[0] != 1):
                raise ValueError("합성곱의 고정 크기를 확인할 수 없습니다.")
            work = 2 * math.prod(weights[1:]) * math.prod(output)
            total += work
            if node.input[0] in pooled:
                fixed += work
            count += 1
    return dict(convolutions=count, operations=total, after_pool=fixed)


def detector_ops(stats, side, areas):
    # 전역 평균 풀링 뒤의 1×1 합성곱은 사진 면적과 무관하다.
    fixed = stats["after_pool"]
    return fixed + (stats["operations"] - fixed) * sum(areas) / (len(areas) * side * side)


def resize(image, side, margin=None):
    height, width = image.shape[:2]
    ratio = side / max(height, width)
    w, h = [max(1, int(length * ratio + .5)) for length in (width, height)]
    # 종횡비나 리사이즈는 유지하면서 사진 바깥의 여백만 32픽셀 단위로 줄인다.
    rows, columns = ((side, side) if margin is None else
                     tuple(min(side, math.ceil((n + margin) / 32) * 32) for n in (h, w)))
    pixels = np.full((1, rows, columns, 3), 114, np.uint8)
    cv2.resize(image, (w, h), dst=pixels[0, :h, :w], interpolation=cv2.INTER_LINEAR)
    return pixels, np.array([[width / w, height / h] * 2], dtype=np.float32)


def detector(side):
    graph = onnx.load(COMPACT / "det.onnx")
    dims = graph.graph.input[0].type.tensor_type.shape.dim
    dims[1].dim_value = dims[2].dim_value = side
    return graph


@torch.inference_mode()
def trial(model, side, items, tolerance, pose_ops, threads, margin=None):
    # 가중치를 바꾸지 않고 메모리에서 입력 크기만 고정한다. 배포용 파일은 그대로 둔다.
    graph = detector(side)
    stats = conv_ops(graph)
    if margin is not None:
        dims = graph.graph.input[0].type.tensor_type.shape.dim
        dims[1].dim_param, dims[2].dim_param = "height", "width"
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    model.sessions["det"] = ort.InferenceSession(graph.SerializeToString(), options,
                                                providers=["CPUExecutionProvider"])
    del graph
    predictions, durations, areas = [], [], []
    for path, _ in items:
        start = perf_counter()
        image = decode_jpeg(with_random_comment(path.read_bytes()))
        pixels, inverse = resize(image, side, margin)
        grid = pixels.shape[1:3]
        areas.append(math.prod(grid))
        boxes = model.boxes(model.det(torch.from_numpy(pixels)), [image], inverse, grid=grid)
        crop, center, scale = pose_input(image, boxes[0])
        axes = model.pose(torch.from_numpy(crop[None]))
        predictions.extend(model.coordinates(axes, [center], [scale], [image]))
        durations.append(perf_counter() - start)
    score = compare_coordinates(predictions, [target for _, target in items], tolerance)
    ops = detector_ops(stats, side, areas)
    return dict(side=side, margin=margin, n=len(items), square_detector=stats, pose=pose_ops,
                mean_detector_ops=round(ops), direct_conv_tflops_at_750=(ops + pose_ops["operations"]) * 750 / 1e12,
                seconds=round(sum(durations), 4), over_10s=sum(t > 10 for t in durations), **score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", nargs="+", type=int, default=[320, 384, 640])
    parser.add_argument("--margin", nargs="+", type=int, help="패딩을 줄일 때 남기는 최소 여백")
    parser.add_argument("--seed", type=int, default=233)
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--offset", type=int, default=0, help="같은 시드로 앞서 검사한 사진 수")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent / "data"
    items, tol = load_answers(root / "practice_answers_v1.jsonl", root / "coco_practice_v1/images")
    if (args.offset < 0 or not 1 <= args.limit <= len(items) - args.offset or not 1 <= args.threads <= 64
            or any(s < 32 or s > 640 or s % 32 for s in args.side)
            or any(m < 0 for m in (args.margin or []))):
        parser.error("표본, 스레드, 검출 크기(32의 배수)를 확인하세요.")
    random.Random(args.seed).shuffle(items)
    items = items[args.offset:args.offset + args.limit]
    torch.set_num_threads(args.threads)
    model = OnnxCPU(args.threads, compact=True, packaged=True)
    pose_ops = conv_ops(onnx.load(COMPACT / "pose.onnx"))
    for side in args.side:
        for margin in args.margin or [None]:
            row = trial(model, side, items, tol, pose_ops, args.threads, margin)
            print(json.dumps(dict(seed=args.seed, offset=args.offset, threads=args.threads, device="cpu", **row)),
                  flush=True)


if __name__ == "__main__":
    main()
