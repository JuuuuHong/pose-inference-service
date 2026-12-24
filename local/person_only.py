"""사람 분류 한 채널로 충분한지 반례를 만들고 더 큰 합성곱 절감 후보를 계산한다."""

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

if __package__:
    from .detector_padding import _sections
else:
    from detector_padding import _sections


RESULTS = Path(__file__).resolve().parent / "results"


def read_layers(path):
    """합성곱의 입출력 모양과 실험에 필요한 작은 가중치 표본만 남긴다."""
    graph = onnx.GraphProto()
    constants = {}
    sample = None
    with path.open("rb") as stream:
        size = next(n for key, n in _sections(stream, path.stat().st_size) if key == 7)
        for key, n in _sections(stream, stream.tell() + size):
            if key in (11, 12):
                (graph.input if key == 11 else graph.output).add().ParseFromString(stream.read(n))
            elif key in (5, 15):
                raise ValueError("Constant 가중치만 지원합니다.")
            elif key == 1:
                # 큰 가중치를 원래 메시지에서 먼저 제거해 그래프 메모리 풀에 남기지 않는다.
                node = onnx.NodeProto()
                node.ParseFromString(stream.read(n))
                if node.op_type == "Constant":
                    tensor = node.attribute[0].t
                    if tuple(tensor.dims) in ((80, 320, 1, 1), (80,)):
                        constants[node.output[0]] = numpy_helper.to_array(tensor)
                    if sample is None and tuple(tensor.dims) == (320, 320, 3, 3):
                        sample = numpy_helper.to_array(tensor)[:64].copy()
                    if len(tensor.raw_data) > 4096:
                        tensor.ClearField("raw_data")
                graph.node.append(node)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 1
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    shapes = {v.name: tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
              for v in (*inferred.graph.value_info, *inferred.graph.output)}
    layers, heads = [], {}
    for node in graph.node:
        if node.op_type != "Conv":
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        cout, cin, kh, kw = shapes[node.input[1]]
        batch, c, h, w = shapes[node.output[0]]
        if batch != 1 or c != cout or not min(c, cin, h, w):
            raise ValueError("검증할 수 없는 합성곱 크기입니다.")
        standard = (attrs.get("group", 1) == 1 and attrs.get("dilations", [1, 1]) == [1, 1]
                    and attrs.get("pads") == [1] * 4 and (kh, kw) == (3, 3))
        stride = attrs.get("strides", [1, 1])
        layers.append(dict(name=node.name, cin=cin, cout=c, h=h, w=w,
                           eligible=standard and stride == [1, 1],
                           stride2=standard and stride == [2, 2],
                           direct=2 * cin * c * kh * kw * h * w))
        if node.output[0] in ("cls8", "cls16", "cls32"):
            if ((cout, cin, kh, kw) != (80, 320, 1, 1) or stride != [1, 1]
                    or attrs.get("group", 1) != 1 or h != w):
                raise ValueError("사람 분류 출력 구조가 다릅니다.")
            weight, bias = (constants[name] for name in node.input[1:])
            heads[node.output[0]] = (weight[:, :, 0, 0], bias, h)
    return layers, heads, sample


def collision(weight, bias, side, limit, nms_pre):
    """서로 다른 위치에 겹치지 않는 상자를 두고 사람 로짓은 모두 같도록 한다.

    실제 사진을 역으로 구성하는 실험은 아니다. 마지막 합성곱 입력이 음수가 아니어도
    타 클래스 순위가 사람 로짓에서 결정되지 않는다는 것을 실제 가중치로 보인다.
    """
    if not (side in (80, 40, 20) and 1 <= limit < (side-1)**2 and (limit + 1) * len(bias) <= nms_pre):
        raise ValueError("후보를 모두 수용하는 사전 제한과 유효한 출력 상한이 필요합니다.")
    weight, bias = weight.astype(np.float64), bias.astype(np.float64)
    p = weight[0]
    i, j = p.argmax(), p.argmin()
    if not p[i] > 0 > p[j]:
        raise ValueError("서로 반대 부호인 사람 채널 계수가 필요합니다.")
    person = np.maximum(p, 0)
    person *= 2 / (person @ person)
    # p[i]*(-p[j]) + p[j]*p[i] = 0. 배율은 2의 거듭제곱으로 둔다.
    rival = np.zeros_like(p)
    rival[i], rival[j] = -p[j] * 256, p[i] * 256
    winner, crowded = weight @ person + bias, weight @ rival + bias
    if (crowded[0] != bias[0] or winner[0] <= max(winner[1:].max(), bias.max(), 0.)
            or crowded[1:].max() <= winner[0]):
        raise ValueError("서로 다른 최고 순위를 증명하지 못했습니다.")
    # 격자 간격이 8픽셀 이상이므로 6×6 상자는 겹치지 않는다. 나머지 위치는 입력 0이다.
    x = np.arange(limit + 1)
    centers = np.column_stack((x % (side-1) + 1, x // (side-1) + 1)) * (640 // side)
    if np.unique(centers, axis=0).shape[0] != len(x) or centers.max() + 3 > 640:
        raise ValueError("상자 배치 실패")
    return dict(limit=limit, person_equal=True, person_logit=float(winner[0]),
                rival_logit=float(crowded[1:].max()), sparse_rank=1,
                crowded_rank_lower_bound=1 + limit * int((crowded[1:] > winner[0]).sum()))


def cpu_projection(weight, bias, side):
    """동일한 입력에서 출력 채널 수만 바뀌어도 FP32 누적 순서가 달라지는지 검사한다."""
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    shape = [1, weight.shape[1], side, side]
    data = np.random.default_rng(side).random(shape, dtype=np.float32) * 2 - .25

    def run(channels):
        node = helper.make_node("Conv", ["x", "w", "b"], ["y"], kernel_shape=[1, 1])
        src = helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, shape)
        dst = helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, channels, side, side])
        params = [numpy_helper.from_array(weight[:channels, :, None, None], "w"),
                  numpy_helper.from_array(bias[:channels], "b")]
        g = helper.make_graph([node], "projection", [src], [dst], params)
        model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
        session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
        return session.run(None, {"x": data})[0][0, 0].copy()

    delta = np.abs(run(80) - run(1))
    return dict(cells=delta.size, changed=int(np.count_nonzero(delta)), max_delta=float(delta.max()))


def transforms(m, kernel=3, balanced=False):
    """출력 길이 m과 필터 길이에 따른 1차원 Winograd 입력·가중치·출력 변환."""
    if kernel == 1 and m == 4:
        return np.eye(m), np.ones((m, 1)), np.eye(m)
    if kernel == 2 and m == 4:
        # 0, 1, -1, 2와 최고차항을 이용한 보간이다.
        bt = [[2, -1, -2, 1, 0], [0, -2, -1, 1, 0], [0, 2, -3, 1, 0],
              [0, -1, 0, 1, 0], [0, 2, -1, -2, 1]]
        g = [[.5, 0], [-.5, -.5], [-1/6, 1/6], [1/6, 1/3], [0, 1]]
        at = [[1, 1, 1, 1, 0], [0, 1, -1, 2, 0], [0, 1, 1, 4, 0], [0, 1, -1, 8, 1]]
    elif kernel == 3 and m == 2:
        bt = [[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]]
        g = [[1, 0, 0], [.5, .5, .5], [.5, -.5, .5], [0, 0, 1]]
        at = [[1, 1, 1, 0], [0, 1, -1, -1]]
    elif kernel == 3 and m == 4 and balanced:
        # 0, ±1, ±2에서 ±1만 ±1/2로 교체해 큰 계수에 따른 반올림 오차를 비교한다.
        bt = [[1, 0, -4.25, 0, 1, 0], [0, -2, -4, .5, 1, 0], [0, 2, -4, -.5, 1, 0],
              [0, -.5, -.25, 2, 1, 0], [0, .5, -.25, -2, 1, 0], [0, 1, 0, -4.25, 0, 1]]
        g = [[1, 0, 0], [-8/15, -4/15, -2/15], [-8/15, 4/15, -2/15],
             [1/30, 1/15, 2/15], [1/30, -1/15, 2/15], [0, 0, 1]]
        at = [[1, 1, 1, 1, 1, 0], [0, .5, -.5, 2, -2, 0],
              [0, .25, .25, 4, 4, 0], [0, .125, -.125, 8, -8, 1]]
    elif kernel == 3 and m == 4:
        bt = [[4, 0, -5, 0, 1, 0], [0, -4, -4, 1, 1, 0], [0, 4, -4, -1, 1, 0],
              [0, -2, -1, 2, 1, 0], [0, 2, -1, -2, 1, 0], [0, 4, 0, -5, 0, 1]]
        g = [[.25, 0, 0], [-1/6, -1/6, -1/6], [-1/6, 1/6, -1/6],
             [1/24, 1/12, 1/6], [1/24, -1/12, 1/6], [0, 0, 1]]
        at = [[1, 1, 1, 1, 1, 0], [0, 1, -1, 2, -2, 0],
              [0, 1, 1, 4, 4, 0], [0, 1, -1, 8, -8, 1]]
    else:
        raise ValueError("지원하지 않는 타일과 필터 크기입니다.")
    return tuple(np.asarray(a, np.float64) for a in (bt, g, at))


def phases(m, stride, balanced=False):
    """보폭 2인 경우 행·열의 짝홀 네 조합을 2×2, 2×1, 1×2, 1×1로 나눈다."""
    if stride not in (1, 2):
        raise ValueError("보폭 1 또는 2만 지원합니다.")
    dims = [transforms(m, balanced=balanced)] if stride == 1 else [transforms(m, 2), transforms(m, 1)]
    for i, y in enumerate(dims):
        for j, x in enumerate(dims):
            yield i, j, y, x


def winograd(x, weight, m, half=False, stride=1, balanced=False):
    """변환된 값만 선택적으로 FP16 반올림한다. 실제 장치 실행 시간의 추정에는 쓰지 않는다."""
    size = (m - 1) * stride + 3
    if (x.ndim != 4 or weight.ndim != 4 or x.shape[2:] != (size, size)
            or weight.shape[1:] != (x.shape[1], 3, 3)):
        raise ValueError("입력 타일과 필터 크기를 확인하세요.")
    result = None
    for i, j, rows, cols in phases(m, stride, balanced):
        by, gy, ay = (a.astype(x.dtype) for a in rows)
        bx, gx, ax = (a.astype(x.dtype) for a in cols)
        source = by @ x[..., i::stride, j::stride] @ bx.T
        filters = gy @ weight[..., i::stride, j::stride] @ gx.T
        if half:
            source = source.astype(np.float16).astype(np.float32)
            filters = filters.astype(np.float16).astype(np.float32)
        multiplied = np.einsum("bcij,ocij->boij", source, filters)
        partial = ay @ multiplied @ ax.T
        result = partial if result is None else result + partial
    return result


def sample_error(weight, m, stride=1, balanced=False):
    size = (m - 1) * stride + 3
    x = np.random.default_rng(708).standard_normal((8, weight.shape[1], size, size), dtype=np.float32)
    patches = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(-2, -1))
    patches = patches[:, :, ::stride, ::stride]
    ref = np.einsum("bcxyij,ocij->boxy", patches.astype(np.float64), weight.astype(np.float64))
    values = {"direct32": np.einsum("bcxyij,ocij->boxy", patches, weight),
              "direct_round16": np.einsum("bcxyij,ocij->boxy", patches.astype(np.float16).astype(np.float32),
                                          weight.astype(np.float16).astype(np.float32)),
              "transform64": winograd(x.astype(np.float64), weight.astype(np.float64), m, False, stride, balanced),
              "transform32": winograd(x, weight, m, False, stride, balanced),
              "transform_round16": winograd(x, weight, m, True, stride, balanced)}
    return {name: dict(max_abs=float(np.abs(y - ref).max()),
                       relative_rms=float(np.sqrt(((y - ref)**2).sum() / (ref**2).sum())))
            for name, y in values.items()}


def cost(layers, m, split_stride2=False, balanced=False):
    """가중치는 미리 변환하고 매 입력마다 필요한 변환·곱셈·누적은 따로 계산한다."""
    def sparse(matrix):
        # 0과 ±1의 곱셈은 세지 않는다. 행마다 필요한 덧셈과 상수 곱셈의 합이다.
        return int(np.count_nonzero(matrix) - len(matrix) + np.count_nonzero(
            (matrix != 0) & (np.abs(matrix) != 1)))

    accum = Counter()
    for layer in layers:
        accum["direct"] += layer["direct"]
        if layer["stride2"]:
            accum["stride2_direct"] += layer["direct"]
        if not layer["eligible"] and not (split_stride2 and layer["stride2"]):
            accum["remaining"] += layer["direct"]
            continue
        cin, cout, h, w = (layer[k] for k in ("cin", "cout", "h", "w"))
        tiles = math.ceil(h/m) * math.ceil(w/m)
        stride = 2 if layer["stride2"] else 1
        points = 0
        accum["eligible_count"] += 1
        accum["eligible_direct"] += layer["direct"]
        for _, _, (by, _, ay), (bx, _, ax) in phases(m, stride, balanced):
            points += len(by) * len(bx)
            accum["input"] += tiles * cin * (len(bx) * sparse(by) + len(by) * sparse(bx))
            accum["output"] += tiles * cout * (len(bx) * sparse(ay) + m * sparse(ax))
        accum["core"] += 2 * cin * cout * points * tiles
        accum["output"] += (stride**2 - 1) * cout * h * w
        accum["bias"] += cout * h * w
        # 네 분기를 모두 펼친 경우의 크기다. 메모리 융합 시에는 달라질 수 있다.
        accum["extra_fp16_weight_bytes"] += 2 * cin * cout * (points - 9)
        workspace = 2 * tiles * (cin + cout) * points
        accum["largest_fp16_tile_buffer"] = max(accum["largest_fp16_tile_buffer"], workspace)
        accum["materialized_tile_write_read_bytes"] += 2 * workspace
    accum["core_plus_remaining"] = accum["core"] + accum["remaining"]
    accum["with_transforms"] = sum(accum[k] for k in ("core_plus_remaining", "input", "output", "bias"))
    return dict(accum)


def main():
    det, heads, sample = read_layers(RESULTS / "onnx-graphs/det.onnx")
    pose, _, _ = read_layers(RESULTS / "onnx-graphs/pose.onnx")
    config = json.loads((RESULTS / "native-graphs/config.json").read_text())
    if len(heads) != 3 or sample is None:
        raise ValueError("세 개의 분류층과 3×3 가중치 표본이 필요합니다.")
    removed = sum(2 * (len(b) - 1) * w.shape[1] * h**2 for w, b, h in heads.values())
    base = sum(row["direct"] for row in det)
    total = base + sum(row["direct"] for row in pose)
    report = dict(detector=base, combined=total, limited_to_cpu=True,
                  config={k: config[k] for k in ("max_per_img", "nms_pre", "threshold")},
                  removed=removed, removed_detector_pct=100*removed/base,
                  removed_combined_pct=100*removed/total,
                  heads={}, alternatives={})
    for name, (w, b, h) in heads.items():
        cases = [collision(w, b, h, cap, config["nms_pre"]) for cap in sorted({100, config["max_per_img"]})]
        report["heads"][name] = dict(collisions=cases, cpu=cpu_projection(w, b, h))
    for m, split, balanced in ((2, False, False), (4, False, False), (4, True, False), (4, True, True)):
        summary = cost(det + pose, m, split, balanced)
        summary["core_tflops_at_750"] = 750 * summary["core_plus_remaining"] / 1e12
        summary["with_transforms_tflops_at_750"] = 750 * summary["with_transforms"] / 1e12
        summary["materialized_tile_write_read_gb_s_at_750"] = (
            750 * summary["materialized_tile_write_read_bytes"] / 1e9)
        key = f"tile{m}" + ("_stride2" if split else "") + ("_balanced" if balanced else "")
        tested_stride = 2 if split and not balanced else 1
        report["alternatives"][key] = dict(total=summary, det=cost(det, m, split, balanced),
                                          pose=cost(pose, m, split, balanced), sample_stride=tested_stride,
                                          sample_error=sample_error(sample, m, tested_stride, balanced))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
