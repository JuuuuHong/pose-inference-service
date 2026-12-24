"""검출 그래프에서 고정 여백이 차지하는 연산량을 실제 가중치의 구조로 계산한다."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import onnx


BASE = Path(__file__).resolve().parent
DETECTOR = BASE / "results/onnx-graphs/det.onnx"
LIST = BASE.parent / "docs/assets/coco_practice_v1_list.csv"
EARLY = "/Mul_3_output_0"
LATE = "/Concat_output_0"
GATE = "/HardSigmoid_output_0"


def _varint(stream):
    result = 0
    for shift in range(0, 70, 7):
        value = stream.read(1)
        if not value:
            break
        result |= (value[0] & 127) << shift
        if not value[0] & 128:
            return result
    raise ValueError("잘못된 ONNX 필드 길이입니다.")


def _sections(stream, end):
    """큰 검출기의 전체 가중치를 메모리에 올리지 않고 부분 메시지를 순서대로 읽는다."""
    while stream.tell() < end:
        number, wire = divmod(_varint(stream), 8)
        if wire == 2:
            size = _varint(stream)
            stop = stream.tell() + size
            if stop > end:
                raise ValueError("ONNX 필드가 상위 메시지를 벗어났습니다.")
            yield number, size
            stream.seek(stop)
        elif wire == 0:
            _varint(stream)
        elif wire in (1, 5):
            stream.seek(8 if wire == 1 else 4, 1)
        else:
            raise ValueError("지원하지 않는 ONNX 메시지입니다.")
    if stream.tell() != end:
        raise ValueError("잘못된 ONNX 메시지입니다.")


def read_graph(path):
    """첫 게이트까지만 실제로 실행한다. 나머지는 가중치의 연결과 모양만 검사한다."""
    with path.open("rb") as stream:
        size = next(length for number, length in _sections(stream, path.stat().st_size) if number == 7)
        graph = onnx.GraphProto()
        prefix = True
        for number, length in _sections(stream, stream.tell() + size):
            if number == 1:
                node = onnx.NodeProto()
                node.ParseFromString(stream.read(length))
                if node.op_type == "Constant":
                    tensor = node.attribute[0].t
                    if len(tensor.dims) == 4 and math.prod(tensor.dims) > 32:
                        values = onnx.numpy_helper.to_array(tensor)
                        if np.count_nonzero(values) != values.size or not np.isfinite(values).all():
                            raise ValueError("밀집 연결을 가정할 수 없는 검출 가중치입니다.")
                    if not prefix and len(tensor.dims) >= 1 and math.prod(tensor.dims) > 32:
                        tensor.ClearField("raw_data")
                graph.node.append(node)
                if GATE in node.output:
                    prefix = False
            elif number == 11:
                graph.input.add().ParseFromString(stream.read(length))
            elif number == 12:
                graph.output.add().ParseFromString(stream.read(length))
            elif number in (5, 15):
                raise ValueError("가중치가 Constant 연산으로 저장된 모델만 분석할 수 있습니다.")
        return graph


@dataclass(frozen=True)
class Support:
    """짧은 변의 위쪽 또는 왼쪽부터 사진에 의존하는 위치 수. 긴 변은 항상 전체다."""
    side: int
    strict: np.ndarray
    local: np.ndarray
    radius: int | None


def resized(height, width):
    if min(height, width) <= 0:
        raise ValueError("사진의 높이와 너비가 필요합니다.")
    ratio = 640 / max(height, width)
    return tuple(max(1, int(n * ratio + .5)) for n in (height, width))


def spread(length, side, pad, stride):
    # i번째 출력의 첫 입력 i*stride-pad가 사진에 닿는 마지막 지점까지 포함한다.
    return np.where(length > 0, np.minimum(side, (length + pad + stride - 1) // stride), 0)


def merge(inputs, side):
    if not inputs or any(s.side not in (1, side) for s in inputs):
        raise ValueError("공간 차원이 다른 특징맵입니다.")
    # 실제 의존성에서는 전역 평균으로 만든 1×1 게이트가 모든 위치로 퍼진다.
    # 국소 의존성에서만 이 값을 사진마다 무료로 얻는다고 가정한다.
    strict = np.maximum.reduce([s.strict if s.side == side else (s.strict > 0) * side for s in inputs])
    local = np.maximum.reduce([s.local for s in inputs if s.side == side])
    radius = max(s.radius for s in inputs) if all(s.radius is not None for s in inputs) else None
    return Support(side, strict, local, radius)


def overlap_taps(src, dst, kernel, stride, pad):
    """계산해야 하는 출력의 커널 중 고정 여백에 닿는 항만 센다. 합성곱의 자체 0 패딩은 제외한다."""
    if np.all(src.strict == src.side):
        return np.zeros_like(src.strict)
    pos = np.arange(dst.side)[:, None]
    taps = pos * stride + np.arange(kernel) - pad
    long_side = int(((taps >= 0) & (taps < src.side)).sum())
    valid = (pos < dst.strict[:, None, None]) & (taps >= src.strict[:, None, None]) & (taps < src.side)
    return valid.sum(axis=(1, 2)) * long_side


def outside_taps(src, dst, kernel, stride, pad):
    """합성곱 자체의 암묵적 0 패딩을 별도로 센다. 실제 엔진은 이미 건너뛸 수 있다."""
    taps = np.arange(dst.side)[:, None] * stride + np.arange(kernel) - pad
    valid = ((taps >= 0) & (taps < src.side)).sum(axis=1)
    missing = kernel * kernel * dst.side - valid * valid.sum()
    cumulative = np.concatenate(([0], missing.cumsum()))
    return int(cumulative[-1]), cumulative[dst.strict]


def profile(graph, lengths):
    """정사각 격자, 대칭 커널과 채널 방향 연결이 유지된 RTMDet-x만 분석한다."""
    lengths = np.asarray(lengths, dtype=np.int64)
    if lengths.ndim != 1 or len(lengths) == 0 or np.any((lengths < 1) | (lengths > 640)):
        raise ValueError("리사이즈한 짧은 변이 1~640이어야 합니다.")
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 1
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    shapes = {v.name: tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
              for v in (*inferred.graph.value_info, *inferred.graph.output)}
    states = {"pixels": Support(640, lengths, lengths, 0)}
    layers = []
    gates = []
    for node in graph.node:
        kind = node.op_type
        if kind == "Constant":
            continue
        key, = node.output
        _, channels, side, width = shapes[key]
        if side != width or not side:
            raise ValueError("정사각 특징맵이 필요합니다.")
        values = [states[x] for x in node.input if x in states]
        src = values[0]
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        if kind in ("Conv", "MaxPool"):
            k, stride, pad = attrs["kernel_shape"][0], attrs["strides"][0], attrs["pads"][0]
            if (attrs["kernel_shape"] != [k, k] or attrs["strides"] != [stride, stride]
                    or attrs["pads"] != [pad] * 4 or attrs["dilations"] != [1, 1]
                    or k != 2 * pad + 1 or stride > k or src.side != side * stride):
                raise ValueError("격자 지지 범위와 다른 합성곱입니다.")
            radius = None if src.radius is None else src.radius + (640 // src.side) * pad
            dst = Support(side, spread(src.strict, side, pad, stride), spread(src.local, side, pad, stride), radius)
            if kind == "Conv":
                cout, cin, kh, kw = shapes[node.input[1]]
                if (cout, kh, kw) != (channels, k, k):
                    raise ValueError("합성곱 연결과 출력의 모양이 다릅니다.")
                # 모든 가중치의 직접 곱셈과 덧셈을 각각 한 번씩 센다.
                weight = cout * cin * k * k
                partial = overlap_taps(src, dst, k, stride, pad) * (2 * cout * cin)
                outside, outside_live = outside_taps(src, dst, k, stride, pad)
                layers.append(dict(name=node.name, side=side, weights=weight, flops=2 * weight * side * side,
                                   fixed=(side - dst.strict) * (2 * weight * side),
                                   local=(side - dst.local) * (2 * weight * side), partial=partial,
                                   outside=outside * 2 * cout * cin, outside_live=outside_live * 2 * cout * cin,
                                   radius=radius))
        elif kind == "GlobalAveragePool":
            if np.any(src.strict == 0) or side != 1:
                raise ValueError("사진에 의존하는 전역 평균이 필요합니다.")
            gates.append(node.name)
            dst = Support(1, np.ones_like(lengths), np.ones_like(lengths), None)
        elif kind == "Resize":
            if (attrs["mode"] != b"nearest" or attrs["nearest_mode"] != b"floor"
                    or attrs["coordinate_transformation_mode"] != b"asymmetric" or side != src.side * 2):
                raise ValueError("검출기의 2배 최근접 이웃 확대만 지원합니다.")
            dst = Support(side, src.strict * 2, src.local * 2, None)
        elif kind in ("Transpose", "Cast", "Sub", "Div", "Add", "Mul", "Sigmoid", "Exp", "HardSigmoid", "Concat"):
            if kind == "Concat" and attrs["axis"] != 1:
                raise ValueError("공간이 아닌 채널 방향의 연결이 필요합니다.")
            dst = merge(values, side)
        else:
            raise ValueError(f"알 수 없는 공간 연산 {kind}")
        states[key] = dst
    if (len(gates) != 4 or len(layers) != 182 or states[EARLY].radius != 7 or states[LATE].radius != 55
            or states[EARLY].side != 160 or states[LATE].side != 160):
        raise ValueError("RTMDet-x의 앞쪽 합성곱 또는 전역 평균 구조가 달라졌습니다.")
    return layers, states


def required_prefix(length, radius, step, side, align):
    """마지막 유효 출력의 오른쪽 끝까지 필요하다. 원본 경계 너머는 각 층의 패딩에 맡긴다."""
    live = spread(length, side // step, radius, step)
    end = (live - 1) * step + radius + 1
    return np.minimum(side, (end + align - 1) // align * align), live


def segment_costs(layers, lengths, align=32):
    """잔차 경로를 끝낸 지점에서만 특징맵을 복원한다고 가정한다. 복사와 호출 비용은 제외한다."""
    if align < 4 or align % 4 or 640 % align:
        raise ValueError("입력 기준 정렬 단위가 잘못됐습니다.")
    # 앞쪽 4개 합성곱, 분기점의 1×1 두 개, 그 뒤 잔차 블록 4개가 끝나는 지점이다.
    cuts = (0, 1, 2, 3, 4, 6, 9, 12, 15, 18)
    cost = np.cumsum([0] + [row["flops"] for row in layers[:18]])
    segments = {}
    for i, j in itertools.combinations(cuts, 2):
        src_step = 640 // layers[i-1]["side"] if i else 1
        src_radius = layers[i-1]["radius"] if i else 0
        step, radius = 640 // layers[j-1]["side"], layers[j-1]["radius"]
        live = spread(lengths, 640 // step, radius, step)
        # 출력 경계의 커널이 읽을 마지막 입력까지 보존한다. 모든 거리는 원본 입력 픽셀 기준이다.
        limit = (live - 1) * step + (radius - src_radius) + src_step
        padded = np.minimum(640, (limit + align - 1) // align * align)
        segments[i, j] = (cost[j] - cost[i]) * (640 - padded) // 640
    options = []
    for count in range(len(cuts) - 1):
        best = None
        for middle in itertools.combinations(cuts[1:-1], count):
            path = (0, *middle, 18)
            saved = sum(segments[i, j] for i, j in zip(path, path[1:]))
            mean = float(saved.mean())
            if best is None or mean > best["mean_flops"]:
                best = dict(ends=list(path[1:]), mean_flops=mean)
        options.append(best)
    return options


def bounds(layers, lengths):
    total = sum(row["flops"] for row in layers)
    early = sum(row["flops"] for row in layers[:4])
    late = sum(row["flops"] for row in layers[4:18])
    direct, _ = required_prefix(lengths, 55, 4, 640, 32)
    first, first_live = required_prefix(lengths, 7, 4, 640, 32)
    second, _ = required_prefix(first_live, 12, 1, 160, 8)
    mid_end, mid_live = required_prefix(first_live, 6, 1, 160, 8)
    last_end, _ = required_prefix(mid_live, 6, 1, 160, 8)
    fixed = sum(row["fixed"] for row in layers)
    extra = sum(row["partial"] for row in layers)
    local = sum(row["local"] for row in layers)
    border = sum(row["outside"] for row in layers)
    border_live = sum(row["outside_live"] for row in layers)
    cut_one = (early + late) * (640 - direct) // 640
    cut_two = early * (640 - first) // 640 + late * (160 - second) // 160
    cut_three = sum(sum(row["flops"] for row in layers[i:i+6]) * (side - end) // side
                    for i, side, end in ((0, 640, first), (6, 160, mid_end), (12, 160, last_end)))
    if not np.all((cut_one <= cut_two) & (cut_two <= fixed) & (cut_three <= fixed) & (fixed <= local)):
        raise ValueError("의존성 상한과 실제로 생략할 수 있는 면적이 일치하지 않습니다.")

    def metric(values):
        mean = float(np.mean(values))
        return dict(mean_flops=mean, p50_flops=float(np.median(values)), max_flops=int(np.max(values)),
                    detector_fraction=mean / total, detector_work_ratio=total / (total - mean))

    return dict(n=len(lengths), detector_flops=total, weights=sum(row["weights"] for row in layers),
                pre_gate_flops=early + late, pre_gate_layers=18, early_flops=early,
                mean_input_padding=float(1 - lengths.mean() / 640),
                fixed=metric(fixed), fixed_with_partial=metric(fixed + extra),
                local_if_gates_free=metric(local), one_cut=metric(cut_one), two_cuts=metric(cut_two),
                three_cuts=metric(cut_three),
                implicit_zeros_flops=border, fixed_partial_and_zeros=metric(fixed + extra + border_live),
                segmentation_by_count=segment_costs(layers, lengths),
                fixed_layers=[row["name"] for row in layers if row["fixed"].max() > 0],
                conditional_layers=[row["name"] for row in layers if row["local"].max() > 0])


def prefix_sessions(graph):
    """전체 모델 대신 실제 가중치를 사용하는 첫 18층과 첫 채널 게이트만 CPU에서 대조한다."""
    import onnxruntime as ort

    ends = {n.output[0]: i + 1 for i, n in enumerate(graph.node)}

    def build(start, end, shape, out_shape, shortcut=None):
        input_type = onnx.TensorProto.UINT8 if start == "pixels" else onnx.TensorProto.FLOAT
        a = onnx.helper.make_tensor_value_info(start, input_type, shape)
        outputs = [onnx.helper.make_tensor_value_info(key, onnx.TensorProto.FLOAT, out_shape)
                   for key in (end, shortcut) if key]
        sub = onnx.helper.make_graph(graph.node[ends.get(start, 0):ends[end]], "prefix", [a], outputs)
        model = onnx.helper.make_model(sub, opset_imports=[onnx.helper.make_opsetid("", 17)], ir_version=8)
        onnx.checker.check_model(model)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
        def run(x):
            result = session.run(None, {start: np.ascontiguousarray(x)})
            return result if shortcut else result[0]

        return run

    first = build("pixels", EARLY, [1, "h", "w", 3], [1, 160, "a", "b"])
    second = build(EARLY, LATE, [1, 160, "h", "w"], [1, 160, "h", "w"])
    gate = build(LATE, GATE, [1, 160, 160, 160], [1, 160, 1, 1])
    shape = [1, 80, "h", "w"]
    branch = build("pixels", "/Mul_5_output_0", [1, "i", "j", 3], shape, "/Mul_4_output_0")
    middle = build("/Mul_5_output_0", "/Add_1_output_0", shape, shape)
    last = build("/Add_1_output_0", "/Add_3_output_0", shape, shape)
    return first, second, gate, branch, middle, last


def band(x, axis, start, stop):
    indices = [slice(None)] * x.ndim
    indices[axis] = slice(start, stop)
    return x[tuple(indices)]


def assemble(crop, fixed, axis, live, end):
    """실제 입력과 연결된 칸은 모두 새로 계산한다. 나머지는 모델 상수 응답의 같은 위치에서 채운다."""
    if not 0 < live <= end <= fixed.shape[axis] or live > crop.shape[axis]:
        raise ValueError("경계 합성곱에 필요한 범위가 부족합니다.")
    dynamic = band(crop, axis, 0, live)
    return dynamic if end == live else np.concatenate([dynamic, band(fixed, axis, live, end)], axis=axis)


def cropped(prefix, fixed, pixels, height, width, cuts):
    first, second, gate, branch, middle, last = prefix
    pixel_axis = 1 if height <= width else 2
    axis = pixel_axis + 1
    short = min(height, width)
    end, live = required_prefix(short, 55, 4, 640, 32)
    early_end, early_live = required_prefix(short, 7, 4, 640, 32)
    late_end, late_live = required_prefix(early_live, 12, 1, 160, 8)
    if late_live != live:
        raise ValueError("두 구간의 최종 유효 출력 길이가 일치하지 않습니다.")
    if cuts == 3:
        # 분기 뒤 3×3·5×5 합성곱이 두 번씩 이어진 구간마다 반경은 6칸 늘어난다.
        mid_end, mid_live = required_prefix(early_live, 6, 1, 160, 8)
        last_end, last_live = required_prefix(mid_live, 6, 1, 160, 8)
        if last_live != live:
            raise ValueError("세 구간의 최종 유효 출력 길이가 일치하지 않습니다.")
        z, shortcut = branch(band(pixels, pixel_axis, 0, early_end))
        m = middle(assemble(z, fixed[2], axis, early_live, mid_end))
        result = last(assemble(m, fixed[3], axis, mid_live, last_end))
        # 긴 경로와 짧은 경로의 유효 범위가 다르므로 각자 고유한 여백을 복원한다.
        result = assemble(result, fixed[1][:, :80], axis, live, 160)
        shortcut = assemble(shortcut, fixed[1][:, 80:], axis, early_live, 160)
        restored = np.concatenate((result, shortcut), axis=1)
        return restored, gate(restored)
    if cuts == 2:
        a = first(band(pixels, pixel_axis, 0, early_end))
        b = second(assemble(a, fixed[0], axis, early_live, late_end))
    elif cuts == 1:
        b = second(first(band(pixels, pixel_axis, 0, end)))
    else:
        raise ValueError("검사할 분할 구간 수는 1~3이어야 합니다.")
    restored = assemble(b, fixed[1], axis, live, 160)
    return restored, gate(restored)


def crop_shape(height, width):
    """세 구간에서 실제로 실행할 텐서 크기를 사진 방향까지 포함해 구한다."""
    a, live = required_prefix(min(height, width), 7, 4, 640, 32)
    b, live = required_prefix(live, 6, 1, 160, 8)
    c, _ = required_prefix(live, 6, 1, 160, 8)
    return (int(height <= width), int(a), int(b), int(c))


def verify_prefix(graph, rows, lengths, count, all_shapes=False):
    import cv2

    cv2.setNumThreads(1)
    prefix = prefix_sessions(graph)
    first, second, gate, branch, middle, _ = prefix
    blank = np.full((1, 640, 640, 3), 114, np.uint8)
    # 사진과 무관한 모델 상수다. 이 검사 도중 메모리에만 두며 사진별 특징이나 정답은 저장하지 않는다.
    a = first(blank)
    b = second(a)
    z = branch(blank)[0]
    m = middle(z)
    constant_gate = gate(b)
    samples = []
    # 태그나 정답을 보지 않고 입력 크기 분위수 또는 서로 다른 실행 모양마다 한 장을 본다.
    order = np.argsort(lengths, kind="stable")
    if all_shapes:
        examples = {}
        for index in order:
            row = rows[index]
            examples[crop_shape(*resized(int(row["height"]), int(row["width"])))] = index
        selected = examples.values()
    else:
        selected = order[np.linspace(0, len(rows)-1, count, dtype=int)]
    for index in selected:
        image = cv2.imread(str(BASE / "data/coco_practice_v1/images" / rows[index]["file_name"]), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("연습 사진이 없습니다.")
        height, width = resized(*image.shape[:2])
        short = min(height, width)
        if short != lengths[index]:
            raise ValueError("목록과 디코딩한 사진의 크기가 다릅니다.")
        pixels = blank.copy()
        pixels[0, :height, :width] = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
        axis = 2 if height <= width else 3
        _, live = required_prefix(short, 55, 4, 640, 32)
        start = perf_counter()
        original = second(first(pixels))
        original_gate = gate(original)
        ms = (perf_counter() - start) * 1000
        tail = band(original, axis, live, 160)
        fixed_tail = band(b, axis, live, 160)
        cold = original.copy()
        band(cold, axis, live, 160).fill(0)
        row = dict(resized=[height, width], crop_shape=crop_shape(height, width), live=int(live), full_ms=round(ms, 4),
                   fixed_tail_error=float(np.abs(tail - fixed_tail).max(initial=0)),
                   gated_tail_change=float(np.abs(tail * original_gate - fixed_tail * constant_gate).max(initial=0)),
                   zero_fill_gate_error=float(np.abs(gate(cold) - original_gate).max()))
        for cuts, key in enumerate(("one_cut", "two_cuts", "three_cuts"), 1):
            if all_shapes and cuts != 3:
                continue
            start = perf_counter()
            adjusted, adjusted_gate = cropped(prefix, (a, b, z, m), pixels, height, width, cuts)
            ms = (perf_counter() - start) * 1000
            row[key] = dict(ms=round(ms, 4), feature_error=float(np.abs(adjusted - original).max()),
                            gate_error=float(np.abs(adjusted_gate - original_gate).max()))
        samples.append(row)
    if all_shapes and {tuple(r["crop_shape"]) for r in samples} != set(examples):
        raise ValueError("입력 목록과 실제 디코딩된 사진의 방향이 다릅니다.")
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--samples", type=int, default=0, help="앞 18층과 첫 게이트를 대조할 실사진 수")
    mode.add_argument("--all-shapes", action="store_true", help="세 구간의 실행 크기마다 실사진 한 장씩 대조")
    parser.add_argument("--layers", action="store_true")
    args = parser.parse_args()
    with LIST.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not 0 <= args.samples <= len(rows):
        parser.error("실사진 수가 연습 자료 범위를 벗어났습니다.")
    lengths = np.array([min(resized(int(r["height"]), int(r["width"]))) for r in rows])
    sha = hashlib.sha256()
    with DETECTOR.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    manifest = json.loads(DETECTOR.with_name("manifest.json").read_text())
    if manifest["det"]["sha256"] != sha.hexdigest() or manifest["opset"] != 17:
        raise ValueError("변환한 그래프와 원본 기록이 다릅니다.")
    graph = read_graph(DETECTOR)
    layers, _ = profile(graph, lengths)
    report = dict(sha256=sha.hexdigest(), **bounds(layers, lengths))
    if args.layers:
        report["layers"] = [{k: float(v.mean()) if isinstance(v, np.ndarray) else v for k, v in layer.items()}
                            for layer in layers]
    if args.samples or args.all_shapes:
        report["prefix_samples"] = verify_prefix(graph, rows, lengths, args.samples, args.all_shapes)
    print(json.dumps(report, allow_nan=False, indent=2))
    return int(any(row["fixed_tail_error"] or row[k]["feature_error"] or row[k]["gate_error"]
                   for row in report.get("prefix_samples", ()) for k in ("one_cut", "two_cuts", "three_cuts") if k in row))


if __name__ == "__main__":
    raise SystemExit(main())
