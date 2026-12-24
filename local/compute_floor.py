"""실행 없이 ONNX 그래프의 사진당 직접 합성곱·행렬곱 연산 수와 L4의 정격 여유를 구한다."""
from collections import Counter
from itertools import zip_longest
import json
import math
from pathlib import Path


MODEL_DIR = Path(__file__).resolve().parent / "results/onnx-compact"
SOURCE = "https://www.nvidia.com/en-us/data-center/l4/"
# 공개 표에서 별표가 있는 Tensor Core 수치는 구조적 희소성을 가정하므로 절반을 사용한다.
DENSE = {"fp32": 30.3, "tf32": 120 / 2, "fp16": 242 / 2, "int8": 485 / 2}
TARGET = 6000 / 8
COUNTED = ("Conv", "Gemm", "MatMul")


def _varint(stream):
    value = 0
    for shift in range(0, 70, 7):
        part = stream.read(1)
        if not part:
            raise ValueError("잘린 ONNX 메타데이터입니다.")
        value |= (part[0] & 127) << shift
        if part[0] < 128:
            return value
    raise ValueError("잘못된 ONNX 필드 길이입니다.")


def _read(stream, end, message):
    """큰 가중치는 디스크에서 건너뛰며 작은 형태 상수와 그래프 구조만 보존한다."""
    skipped = 0
    while stream.tell() < end:
        begin = stream.tell()
        key = _varint(stream)
        wire = key & 7
        if wire == 2:
            size = _varint(stream)
            stop = stream.tell() + size
            if stop > end:
                raise ValueError("ONNX 필드가 파일 범위를 벗어납니다.")
            if size > 4096:
                field = message.DESCRIPTOR.fields_by_number.get(key >> 3)
                if field is None:
                    raise ValueError("알 수 없는 대형 ONNX 필드입니다.")
                if message.DESCRIPTOR.name == "TensorProto" and field.name in ("raw_data", "float_data"):
                    skipped += size
                    stream.seek(stop)
                    continue
                if field.message_type is not None:
                    child = getattr(message, field.name)
                    skipped += _read(stream, stop, child.add() if field.is_repeated else child)
                    continue
                if size > 1024 * 1024:
                    raise ValueError("지원하지 않는 대형 데이터 필드입니다.")
        elif wire == 0:
            _varint(stream)
            stop = stream.tell()
        elif wire in (1, 5):
            stop = stream.tell() + (8 if wire == 1 else 4)
        else:
            raise ValueError("지원하지 않는 ONNX 필드 형식입니다.")
        if stop > end:
            raise ValueError("ONNX 필드 범위를 확인하세요.")
        stream.seek(begin)
        message.MergeFromString(stream.read(stop - begin))
    return skipped


def metadata(path):
    import onnx

    model = onnx.ModelProto()
    with path.open("rb") as stream:
        skipped = _read(stream, path.stat().st_size, model)
    if len(model.graph.input) != 1:
        raise ValueError("입력 이미지 텐서 한 개가 필요합니다.")
    batch = model.graph.input[0].type.tensor_type.shape.dim[0]
    if batch.HasField("dim_value") and batch.dim_value != 1:
        raise ValueError("배치 1 또는 동적 배치가 필요합니다.")
    batch.dim_value = 1
    # 실행용 모델을 생성하지 않는다. 배치 크기를 고정한 사본에서 텐서의 모양만 계산한다.
    return onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True), skipped


def shapes(graph):
    result = {v.name: tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
              for v in (*graph.input, *graph.value_info, *graph.output)}
    result.update((w.name, tuple(w.dims)) for w in graph.initializer)
    return result


def _fixed(*tensors):
    if any(type(d) is not int or d <= 0 for tensor in tensors for d in tensor):
        raise ValueError("연산량을 결정할 수 없는 텐서 차원입니다.")


def conv(x, w, y, *, group=1, pads=(0, 0, 0, 0), strides=(1, 1), dilations=(1, 1)):
    """직접 합성곱 전체와 명시적인 0 패딩과의 곱을 전부 생략했을 때의 MAC를 센다."""
    _fixed(x, w, y, strides, dilations, (group,))
    if (not len(x) == len(w) == len(y) == 4 or len(pads) != 4 or len(strides) != 2 or len(dilations) != 2
            or min(pads) < 0 or x[0] != y[0] or x[1] != group * w[1] or w[0] != y[1] or w[0] % group):
        raise ValueError("2차원 합성곱의 묶음과 채널 수를 확인하세요.")
    full = math.prod(y) * math.prod(w[1:])
    valid = y[0] * y[1] * w[1]
    for axis in range(2):
        n, kernel, out = x[axis + 2], w[axis + 2], y[axis + 2]
        step, dilation = strides[axis], dilations[axis]
        before, after = pads[axis], pads[axis + 2]
        size = 1 + (n + before + after - (kernel - 1) * dilation - 1) // step
        if out != size:
            raise ValueError("합성곱 출력 크기와 패딩·보폭이 일치하지 않습니다.")
        # 각 커널 위치에서 입력 범위에 닿는 출력 인덱스의 구간을 구한다.
        cells = 0
        for offset in range(kernel):
            start = before - offset * dilation
            lo = max(0, (start + step - 1) // step)
            hi = min(out, (n + start + step - 1) // step)
            cells += max(0, hi - lo)
        valid *= cells
    return full, valid


def matrix(a, b, y, *, gemm=False, trans_a=False, trans_b=False):
    """행렬곱의 각 결과 원소마다 내적 길이만큼 센다. 벡터와 배치 브로드캐스트를 포함한다."""
    _fixed(a, b, y)
    a, b, y = tuple(a), tuple(b), tuple(y)
    if (not a or not b or (gemm and (len(a) != 2 or len(b) != 2))
            or not gemm and (trans_a or trans_b)):
        raise ValueError("행렬곱의 입력 차원과 전치 설정을 확인하세요.")
    a, b = (a[::-1] if trans_a else a), (b[::-1] if trans_b else b)
    left, right = ((1, *a) if len(a) == 1 else a), ((*b, 1) if len(b) == 1 else b)
    if left[-1] != right[-2]:
        raise ValueError("내적 길이가 일치하지 않습니다.")
    dims = []
    for i, j in zip_longest(left[:-2][::-1], right[:-2][::-1], fillvalue=1):
        if i != j and min(i, j) != 1:
            raise ValueError("배치 차원을 브로드캐스트할 수 없습니다.")
        dims.append(max(i, j))
    expected = tuple(reversed(dims)) + (left[-2:-1] if len(a) > 1 else ()) + (right[-1:] if len(b) > 1 else ())
    if y != expected:
        raise ValueError("행렬곱 출력 차원이 일치하지 않습니다.")
    return left[-1] * math.prod(y)


def _layers(graph):
    import onnx

    table = shapes(graph)
    required = {v.name for v in graph.output}
    for node in reversed(graph.node):
        if node.domain not in ("", "ai.onnx") or node.op_type in ("Loop", "If", "Scan", "ConvTranspose", "Einsum"):
            raise ValueError(f"별도 검토가 필요한 연산입니다. {node.op_type}")
        if not required.intersection(node.output):
            continue
        required.update(node.input)
        op = node.op_type
        if op not in COUNTED:
            continue
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        a, b = (table[name] for name in node.input[:2])
        out = table[node.output[0]]
        if op == "Conv":
            if attrs.get("auto_pad", b"NOTSET") != b"NOTSET" or tuple(attrs.get("kernel_shape", b[2:])) != b[2:]:
                raise ValueError("명시적 패딩과 가중치 크기를 확인하세요.")
            kwargs = {k: attrs[k] for k in ("group", "pads", "strides", "dilations") if k in attrs}
            mac, valid = conv(a, b, out, **kwargs)
            kernel = f"{b[2]}x{b[3]}"
            if tuple(attrs.get("strides", (1, 1))) != (1, 1):
                kernel += "_strided"
        else:
            mac = valid = matrix(a, b, out, gemm=op == "Gemm", trans_a=attrs.get("transA", 0),
                                 trans_b=attrs.get("transB", 0))
            kernel = op
        yield dict(name=node.name, op=op, left=a, right=b, output=out, kernel=kernel, mac=mac, valid_mac=valid)


def analyze(path):
    model, skipped = metadata(path)
    graph = model.graph
    layers = list(_layers(graph))
    count = Counter(node.op_type for node in graph.node)
    if not layers or len(layers) != sum(count[k] for k in COUNTED):
        raise ValueError("연결되지 않은 연산 또는 계산 누락을 확인하세요.")
    by_op = {k: dict(count=count[k], mac=sum(layer["mac"] for layer in layers if layer["op"] == k))
             for k in COUNTED}
    by_kernel = Counter()
    for layer in layers:
        by_kernel[layer["kernel"]] += layer["mac"]
    total = sum(by_kernel.values())
    valid = sum(layer["valid_mac"] for layer in layers)
    return dict(input=shapes(graph)[graph.input[0].name], skipped_tensor_bytes=skipped,
                mac=total, direct_ops=2 * total, valid_mac=valid, skip_pad_ops=2 * valid,
                counted=by_op, excluded={k: v for k, v in count.items() if k not in COUNTED},
                mac_by_kernel=dict(by_kernel.most_common()),
                largest_layers=sorted(layers, key=lambda x: -x["mac"])[:8])


def ceiling(ops, peak):
    """사진당 산술 연산 수와 초당 정격 연산 수만 비교한다. 실제 응답 속도 예측은 아니다."""
    if not all(math.isfinite(x) and x > 0 for x in (ops, peak)):
        raise ValueError("정격 처리량과 연산량은 양수여야 합니다.")
    capacity = peak * 1e12 / ops
    return dict(peak_teraops=peak, fps_at_peak=capacity, ms_per_image_at_peak=1000 / capacity,
                shortfall_pct=max(0., 100 * (1 - capacity / TARGET)), required_over_peak=TARGET / capacity,
                full_gpus_needed=math.ceil(6000 / capacity), fleet_fps_one_lost=7 * capacity)


def limits(models, key):
    det, pose = (models[name][key] for name in ("det", "pose"))
    total = det + pose
    pressures = {}
    for mode, peak in DENSE.items():
        budget = peak * 1e12 / TARGET
        row = ceiling(total, peak)
        # 750장에 도달할 때 관절 경로를 그대로 두고 검출기에 쓸 수 있는 연산량이다.
        row.update(detector_only_max_fps=peak * 1e12 / det,
                   detector_budget_gops=(budget - pose) / 1e9,
                   detector_reduction_pct=max(0., 100 * (1 - (budget - pose) / det)))
        pressures[mode] = row
    return dict(ops_per_image=total, required_teraops=TARGET * total / 1e12,
                detector_share_pct=100 * det / total, pose_share_pct=100 * pose / total, modes=pressures,
                int8_detector_fp16_pose_serial_fps=1e12 / (det / DENSE["int8"] + pose / DENSE["fp16"]))


def priorities(models):
    """해당 층에 국한한 연산량 절감에 따른 민감도다. 실제 엔진의 채택 가능성을 뜻하지 않는다."""
    total = sum(row["direct_ops"] for row in models.values())
    matrices = 2 * sum(row["counted"][kind]["mac"] for row in models.values() for kind in ("MatMul", "Gemm"))
    hotspot = 2 * models["det"]["mac_by_kernel"]["3x3"]
    top_five = 2 * sum(row["mac"] for row in models["det"]["largest_layers"][:5])
    return dict(det_3x3_stride1_pct=100 * hotspot / total, det_top_five_pct=100 * top_five / total,
                matrix_pct=100 * matrices / total,
                int8_conv_fp16_matrix_serial_fps=1e12 / ((total - matrices) / DENSE["int8"] + matrices / DENSE["fp16"]),
                fp16_required_det_3x3_cut_pct=100 * (total - DENSE["fp16"] * 1e12 / TARGET) / hotspot,
                fp16_fps_by_det_3x3_cut_pct={
                    pct: DENSE["fp16"] * 1e12 / (total - pct / 100 * hotspot) for pct in (0, 50, 75, 100)})


def report():
    models = {m: analyze(MODEL_DIR / f"{m}.onnx") for m in ("det", "pose")}
    return dict(mode="offline_graph_accounting", target_fps=TARGET,
                sources=[SOURCE, "https://docs.nvidia.com/deeplearning/performance/dl-performance-convolutional/index.html",
                         "https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/"],
                models=models, direct=limits(models, "direct_ops"), skip_pad=limits(models, "skip_pad_ops"),
                priorities=priorities(models),
                assumptions=[
                    "배치 1, 사진 한 장마다 검출과 관절 추론 각 1회, MAC마다 곱과 합 두 연산을 센다.",
                    "FP32는 명시된 정격, TF32·FP16·INT8은 NVIDIA 희소성 표기치의 절반을 쓴다.",
                    "direct는 직접 합성곱·행렬곱, skip_pad는 커널이 명시적 0 패딩에 닿는 곱을 모두 생략한다.",
                    "INT8은 행렬곱까지 모두 같은 정밀도로 실행할 수 있다고 가정한다. 정확도는 검증하지 않았다.",
                    "혼합 정밀도는 두 연산군을 직렬 실행하고 형변환은 무료라고 가정한다.",
                    "일부 층의 연산 절감은 가상 비교다. 계산을 생략하면 같은 결과가 나온다고 가정하지 않는다.",
                    "변환 합성곱·그래프 대체 등으로 연산 수가 달라질 수 있으므로 모든 알고리즘의 절대 한계는 아니다.",
                    "활성화·풀링·별도 편향·양자화·입출력·메모리·JPEG·후처리·통신·대기는 제외했다.",
                    "검출 예산의 음수 또는 100% 초과 삭감은 관절 경로만으로도 목표 연산 예산을 넘는 경우다.",
                    "실행 시간은 장당 처리량의 역수다. 실제 응답 지연이나 GPU 실측이 아니다."])


if __name__ == "__main__":
    print(json.dumps(report(), ensure_ascii=False, indent=2))
