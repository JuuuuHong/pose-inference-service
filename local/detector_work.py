"""RTMDet-x의 층별 의존성과 선택적 회귀 합성곱을 실제 CPU 그래프에서 대조한다."""
import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

if __package__:
    from .onnx_export import MODELS, TARGET, digest
else:
    from onnx_export import MODELS, TARGET, digest


STRIDES = (8, 16, 32)


@dataclass(frozen=True)
class Head:
    stride: int
    feature: str
    channels: int
    nodes: frozenset
    per_cell: tuple

    @property
    def side(self):
        return 640 // self.stride


def dependencies(graph):
    """각 출력에서 입력까지 역방향으로 도달할 수 있는 모든 연산을 구한다."""
    producers = {name: i for i, node in enumerate(graph.node) for name in node.output}
    result = {}
    for output in graph.output:
        seen = set()
        stack = [output.name]
        while stack:
            i = producers.get(stack.pop())
            if i is not None and i not in seen:
                seen.add(i)
                stack.extend(graph.node[i].input)
        result[output.name] = seen
    return result


def profile(model):
    graph = model.graph
    if tuple(v.name for v in graph.output) != MODELS["det"][1]:
        raise ValueError("축약되지 않은 RTMDet 원본 그래프가 필요합니다.")
    deps = dependencies(graph)
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    shapes = {v.name: tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
              for v in (*inferred.graph.value_info, *inferred.graph.output)}
    del inferred
    constants = {n.output[0]: n.attribute[0].t for n in graph.node
                 if n.op_type == "Constant" and n.attribute[0].name == "value"}
    constants.update({w.name: w for w in graph.initializer})
    shapes.update({name: tuple(t.dims) for name, t in constants.items()})

    def signature(name):
        tensor = constants[name]
        value = hashlib.sha256(numpy_helper.to_array(tensor).tobytes()).hexdigest()
        return tensor.data_type, tuple(tensor.dims), value

    layers, usages, weights, exact, pools = {}, Counter(), defaultdict(list), defaultdict(list), []
    filters, zero_filters, copied_filters = set(), 0, 0
    for i, node in enumerate(graph.node):
        consumers = [name for name, used in deps.items() if i in used]
        if node.op_type == "GlobalAveragePool":
            pools.append(dict(name=node.name, input=shapes[node.input[0]][1:], used_by=consumers))
        if node.op_type != "Conv":
            continue
        w = shapes[node.input[1]]
        out = shapes[node.output[0]]
        if len(w) != 4 or len(out) != 4 or out[1] != w[0] or not all((*w, *out[1:])):
            raise ValueError("합성곱의 채널 수와 격자 크기를 확인하세요.")
        # 그룹 합성곱에서도 가중치의 두 번째 차원은 해당 그룹의 입력 채널 수다.
        per = 2 * math.prod(w)
        flops = per * math.prod(out[2:])
        usages[",".join(consumers)] += flops
        layers[i] = dict(name=node.name, weight=w, output=out[1:], flops=flops,
                         per_cell=per, used_by=consumers)
        params = tuple(signature(name) for name in node.input[1:])
        attrs = tuple(sorted(a.SerializeToString() for a in node.attribute))
        weights[params[0]].append(node.name)
        exact[node.input[0], attrs, params].append(node.name)
        # 같은 특징맵·같은 그룹에서 가중치와 편향이 완전히 같은 출력 채널만 중복으로 센다.
        kernel = numpy_helper.to_array(constants[node.input[1]])
        bias = numpy_helper.to_array(constants[node.input[2]]) if len(node.input) == 3 else np.zeros(w[0], kernel.dtype)
        groups = next((a.i for a in node.attribute if a.name == "group"), 1)
        zero_filters += int((np.count_nonzero(kernel, axis=(1, 2, 3)) == 0).sum())
        for channel, data in enumerate(kernel):
            key = (node.input[0], attrs, w[1:], channel // (w[0] // groups),
                   hashlib.sha256(data.tobytes()).digest(), bias[channel].tobytes())
            copied_filters += int(key in filters)
            filters.add(key)

    required = set().union(*(deps[f"cls{s}"] for s in STRIDES))
    heads = []
    for stride in STRIDES:
        key = f"reg{stride}"
        indices = deps[key] - required
        private = [graph.node[i] for i in sorted(indices)]
        consumed = {v for n in private for v in n.input if v and v not in constants}
        produced = {v for n in private for v in n.output}
        boundary = consumed - produced
        kinds = [n.op_type for n in private if n.op_type != "Constant"]
        if (len(boundary) != 1 or kinds != ["Conv", "Sigmoid", "Mul"] * 2 + ["Conv", "Exp", "Mul"]
                or any(indices & h.nodes for h in heads)):
            raise ValueError(f"{key}의 독립적인 회귀 경로가 예상과 다릅니다.")
        feature, = boundary
        if shapes[feature][1:] != (320, 640 // stride, 640 // stride):
            raise ValueError("분류와 회귀가 공유하는 특징맵의 크기가 다릅니다.")
        convs = [i for i in sorted(indices) if i in layers]
        for i, k, outputs in zip(convs, (3, 3, 1), (320, 320, 4), strict=True):
            attrs = {a.name: helper.get_attribute_value(a) for a in graph.node[i].attribute}
            if (layers[i]["weight"] != (outputs, 320, k, k) or attrs["group"] != 1
                    or attrs["dilations"] != [1, 1] or attrs["strides"] != [1, 1]
                    or attrs["pads"] != [k // 2] * 4):
                raise ValueError("회귀 합성곱의 범위가 달라졌습니다.")
        heads.append(Head(stride, feature, 320, frozenset(indices), tuple(layers[i]["per_cell"] for i in convs)))
    private = set().union(*(head.nodes for head in heads))
    if set(layers) - (required | private):
        raise ValueError("어느 출력도 이용하지 않는 합성곱을 발견했습니다.")
    summary = dict(total_flops=sum(usages.values()), conv_count=len(layers),
                   regression_flops=sum(layers[i]["flops"] for i in private if i in layers),
                   classification_dependencies=len(required & set(layers)),
                   duplicate_weights=[v for v in weights.values() if len(v) > 1],
                   duplicate_convs=[v for v in exact.values() if len(v) > 1],
                   output_filters=len(filters) + copied_filters, zero_filters=zero_filters,
                   duplicate_filters=copied_filters,
                   global_pooling=pools, output_dependencies=dict(usages))
    return heads, summary, list(layers.values())


def split_graph(model, heads):
    """공유 특징맵은 한 번만 계산하고 회귀 경로 세 개의 공간 차원만 가변으로 바꾼다."""
    graph = model.graph
    if graph.initializer:
        raise ValueError("가중치를 Constant 노드로 내보낸 원본 검출기만 지원합니다.")
    regressors = []
    for h in heads:
        shape = ["batch", h.channels, "height", "width"]
        source = helper.make_tensor_value_info(h.feature, TensorProto.FLOAT, shape)
        target = helper.make_tensor_value_info(f"reg{h.stride}", TensorProto.FLOAT, ["batch", 4, "height", "width"])
        sub = helper.make_graph([graph.node[i] for i in sorted(h.nodes)], f"reg{h.stride}", [source], [target])
        branch = helper.make_model(sub, opset_imports=model.opset_import, ir_version=model.ir_version)
        onnx.checker.check_model(branch, full_check=True)
        regressors.append(branch)
    for i in sorted(set().union(*(h.nodes for h in heads)), reverse=True):
        del graph.node[i]
    del graph.output[3:]
    for h in heads:
        shape = ["batch", h.channels, h.side, h.side]
        graph.output.append(helper.make_tensor_value_info(h.feature, TensorProto.FLOAT, shape))
    onnx.checker.check_model(model)
    return model, regressors


def halo(mask):
    """첫 회귀 합성곱의 유효 출력 위치는 두 번째 3×3 합성곱이 읽는 모든 칸이다."""
    height, width = mask.shape
    padded = np.pad(mask, 1)
    result = np.zeros_like(mask)
    for dy in range(3):
        for dx in range(3):
            result |= padded[dy:dy + height, dx:dx + width]
    return result


def plan(mask, mode="auto"):
    """교집합이 있는 패치도 격자마다 추출 위치 하나만 정한다. 사진 바깥은 각 층이 직접 패딩한다."""
    if mask.ndim != 2 or mask.dtype != bool or not min(mask.shape):
        raise ValueError("유효한 2차원 격자 마스크를 확인하세요.")
    if (mode not in ("dense", "levels", "bounds", "padded", "auto", "aligned")
            and (type(mode) is not int or mode < 1)):
        raise ValueError("타일 변 길이가 잘못됐습니다.")
    y, x = np.nonzero(mask)
    height, width = mask.shape
    if mode == "dense" or (mode == "levels" and len(y)):
        return [(0, 0, height, width)], (np.zeros_like(y), y, x)
    if not len(y):
        return [], (y, y, x)
    if mode in ("auto", "aligned"):
        # 작은 입력에서는 런타임의 누적 순서가 달라졌다. 32칸 이상으로 맞춘 실험을 분리한다.
        strategies = (("dense", "bounds", 4, 8, 16) if mode == "auto" else ("dense", "padded", 28))
        # 같은 연산량이면 겹침이 적고 패치 수가 작은 쪽을 쓴다.
        def cost(option):
            rects, _ = option
            return sum(h * w for _, _, h, w in rects), len(rects)

        return min((plan(mask, s) for s in strategies), key=cost)
    if mode in ("bounds", "padded"):
        top, left = max(0, y.min() - 2), max(0, x.min() - 2)
        bottom, right = min(height, y.max() + 3), min(width, x.max() + 3)
        if mode == "padded":
            h = min(height, max(32, math.ceil((bottom - top) / 8) * 8))
            w = min(width, max(32, math.ceil((right - left) / 8) * 8))
            top, left = min(top, height - h), min(left, width - w)
            bottom, right = top + h, left + w
        return [(top, left, bottom - top, right - left)], (np.zeros_like(y), y - top, x - left)
    # 같은 크기의 타일을 한 배치로 실행한다. 실제 경계를 넘어서는 부분은 사진 안쪽으로 이동한다.
    h, w = min(height, mode + 4), min(width, mode + 4)
    top = np.clip(y // mode * mode - 2, 0, height - h)
    left = np.clip(x // mode * mode - 2, 0, width - w)
    starts, index = np.unique(top * width + left, return_inverse=True)
    return [(p // width, p % width, h, w) for p in starts], (index.reshape(-1), y - top, x - left)


def selected_regression(feature, mask, run, mode="auto"):
    """회귀 결과 중 분류 조건을 만족하는 격자의 네 거리만 원래 격자 순서로 반환한다."""
    if (feature.ndim != 4 or feature.shape[0] != 1 or feature.shape[2:] != mask.shape
            or feature.dtype != np.float32):
        raise ValueError("한 장의 특징맵과 분류 마스크가 필요합니다.")
    rects, gather = plan(mask, mode)
    if not rects:
        return np.empty((0, 4), np.float32), 0, 0
    data = (feature if rects == [(0, 0, *mask.shape)] else
            np.stack([feature[0, :, y:y+h, x:x+w] for y, x, h, w in rects]))
    prediction = run(data)
    if prediction.dtype != np.float32 or prediction.shape != (len(rects), 4, *data.shape[2:]):
        raise ValueError("회귀 출력의 크기 또는 자료형이 다릅니다.")
    values = prediction.transpose(0, 2, 3, 1)[gather]
    if not np.isfinite(values).all():
        raise ValueError("회귀 출력에 유한하지 않은 값이 있습니다.")
    return values, int(len(data) * math.prod(data.shape[2:])), len(rects)


def regression_rows(outputs, heads, runners, mode):
    rows = []
    samples = []
    start = 0
    for head, logits, feature, run in zip(heads, outputs[:3], outputs[3:], runners, strict=True):
        if logits.shape != (1, 80, head.side, head.side) or not np.isfinite(logits).all():
            raise ValueError("검출 점수의 크기와 값을 확인하세요.")
        # 모든 클래스의 최대 로짓을 본다. sigmoid(-1) < 0.3이므로 더 낮은 칸은 선택될 수 없다.
        mask = logits[0].max(axis=0) >= -1
        cells = np.flatnonzero(mask)
        distances, area, tiles = selected_regression(feature, mask, run, mode)
        block = np.empty((len(cells), 86), np.float32)
        block[:, 0], block[:, 1] = 0, start + cells
        block[:, 2:82] = logits.reshape(80, -1)[:, cells].T
        block[:, 82:] = distances
        start += mask.size
        rows.append(block)
        first, second, third = head.per_cell
        samples.append(dict(stride=head.stride, candidates=len(cells), tiles=tiles, area=area,
                            flops=area * sum(head.per_cell),
                            sparse_lower=int(halo(mask).sum()) * first + len(cells) * (second + third)))
    return np.concatenate(rows), samples


def cpu_session(model, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def trial(model, heads, items, tolerance, threads, strategy):
    import torch
    from native_cpu import decode_jpeg, detector_input, pose_input
    from onnx_cpu import OnnxCPU
    from onnx_validate import compare_coordinates
    from practice_loadtool_v1.loadtool import with_random_comment

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    trunk, branches = split_graph(model, heads)
    front = cpu_session(trunk, threads)
    sessions = [cpu_session(branch, threads) for branch in branches]
    runners = [lambda feature, session=s, name=h.feature: session.run(None, {name: feature})[0]
               for h, s in zip(heads, sessions, strict=True)]
    original = OnnxCPU(threads, compact=True)
    results, expected, actual = [], [], []
    with torch.inference_mode():
        warmup = np.zeros((1, 640, 640, 3), np.uint8)
        original.det(torch.from_numpy(warmup))
        regression_rows(front.run(None, {"pixels": warmup}), heads, runners, "dense")
        for i, (path, _) in enumerate(items):
            image = decode_jpeg(with_random_comment(path.read_bytes()))
            pixels, inverse = detector_input(image)
            pixels = pixels[None]
            timings = {}
            # 1장마다 먼저 실행하는 경로를 바꾼다. JPEG 디코딩과 좌표 복원은 시간에서 뺀다.
            for key in (("base", "front") if i % 2 == 0 else ("front", "base")):
                start = perf_counter()
                if key == "base":
                    base = original.det(torch.from_numpy(pixels))
                else:
                    outputs = front.run(None, {"pixels": pixels})
                timings[key] = perf_counter() - start
            for mode in (("dense", strategy) if i % 2 == 0 else (strategy, "dense")):
                start = perf_counter()
                rows, info = regression_rows(outputs, heads, runners, mode)
                timings[mode] = perf_counter() - start
                if mode == "dense":
                    dense = rows
                else:
                    chosen, stats = rows, info
            timings["split"] = timings["front"] + timings[strategy]
            raw = base.numpy()
            np.testing.assert_array_equal(chosen[:, :82], raw[:, :82])
            np.testing.assert_array_equal(dense[:, :82], raw[:, :82])
            reference, = original.boxes(base, [image], [inverse])
            changed, = original.boxes(torch.from_numpy(chosen), [image], [inverse])
            for box, predictions in ((reference, expected), (changed, actual)):
                crop, center, scale = pose_input(image, box)
                axes = original.pose(torch.from_numpy(crop[None]))
                predictions.extend(original.coordinates(axes, [center], [scale], [image]))
            results.append(dict(regression=stats, timing_ms={k: round(t * 1000, 4) for k, t in timings.items()},
                                cells=len(raw), split_max=float(np.abs(raw - dense).max(initial=0)),
                                tile_max=float(np.abs(raw - chosen).max(initial=0)),
                                box_max_px=float(np.abs(reference - changed).max()),
                                same_coordinates=expected[-1] == actual[-1]))
            print(f"회귀 비교 {i+1}/{len(items)}장", file=sys.stderr, flush=True)
    answers = [target for _, target in items]
    times = {k: np.array([row["timing_ms"][k] for row in results]) for k in results[0]["timing_ms"]}
    return dict(samples=results, n=len(results), strategy=strategy, base=compare_coordinates(expected, answers, tolerance),
                tiled=compare_coordinates(actual, answers, tolerance),
                regression_flops=sum(r["flops"] for row in results for r in row["regression"]) / len(results),
                minimum_flops=sum(r["sparse_lower"] for row in results for r in row["regression"]) / len(results),
                same_boxes=sum(row["box_max_px"] == 0 for row in results),
                same_coordinates=sum(row["same_coordinates"] for row in results),
                regression_max=float(max(row["tile_max"] for row in results)),
                box_max_px=float(max(row["box_max_px"] for row in results)),
                p50_ms={k: round(float(np.median(v)), 4) for k, v in times.items()},
                regression_speedup=float(times["dense"].sum() / times[strategy].sum()),
                detector_speedup=float(times["base"].sum() / times["split"].sum()))


def main():
    from onnx_cpu import verify_manifest
    from onnx_scale import conv_ops
    from practice_loadtool_v1.loadtool import load_answers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=501)
    parser.add_argument("--strategy", choices=("auto", "levels", "aligned"), default="aligned")
    parser.add_argument("--layers", action="store_true", help="검출기의 모든 합성곱 내역 포함")
    args = parser.parse_args()
    data = Path(__file__).resolve().parent / "data"
    items, tolerance = load_answers(data / "practice_answers_v1.jsonl", data / "coco_practice_v1/images")
    if not 0 <= args.limit <= len(items) or not 1 <= args.threads <= 64:
        parser.error("사진 수와 스레드 수를 확인하세요.")
    verify_manifest(compact=True)
    pose = conv_ops(onnx.load(TARGET / "pose.onnx"))["operations"]
    model = onnx.load(TARGET / "det.onnx")
    heads, summary, layers = profile(model)
    total = pose + summary["total_flops"]
    report = dict(sha256=digest(TARGET / "det.onnx"), pose_flops=pose, detector=summary,
                  device="cpu", runtime=ort.__version__, seed=args.seed, threads=args.threads,
                  ideal_conv_speedup=total / (total - summary["regression_flops"]))
    if args.layers:
        report["layers"] = layers
    passed = True
    if args.limit:
        random.Random(args.seed).shuffle(items)
        result = trial(model, heads, items[:args.limit], tolerance, args.threads, args.strategy)
        report["trial"] = result
        report["tile_conv_speedup"] = total / (total - summary["regression_flops"] + result["regression_flops"])
        passed = (result["tiled"]["passed"] == args.limit and result["same_coordinates"] == args.limit
                  and result["same_boxes"] == args.limit and result["regression_max"] == 0)
    print(json.dumps(report, allow_nan=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
