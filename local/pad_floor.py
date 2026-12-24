"""검출기 우하단 패딩의 상수 전파와 입력 절단의 차이를 추론 없이 계산한다."""
from collections import Counter
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path

import compute_floor as cf


ROOT = Path(__file__).resolve().parent
SIDE = 640
FIRST_GATE = "/Concat_output_0"
HEADS = {f"{branch}{step}" for branch in ("reg", "cls") for step in (8, 16, 32)}


def resized(w, h):
    """inference/batch_pixels.py와 같은 긴 변 640, 양수에서 0.5를 더한 뒤 버림을 적용한다."""
    if min(w, h) <= 0:
        raise ValueError("원본 사진 크기를 확인하세요.")
    ratio = SIDE / max(w, h)
    return tuple(max(1, int(d * ratio + .5)) for d in (w, h))


def headers():
    """픽셀을 디코딩하지 않고 JPEG의 실제 가로·세로 및 회전 정보와 사진 목록을 대조한다."""
    from PIL import Image

    images = ROOT / "data/coco_practice_v1/images"
    paths, original, lengths, orientation = set(), Counter(), Counter(), Counter()
    with (ROOT.parent / "docs/assets/coco_practice_v1_list.csv").open(encoding="utf-8-sig", newline="") as f:
        for rec in csv.DictReader(f):
            name = rec["file_name"]
            if Path(name).name != name or name in paths:
                raise ValueError("연습 사진 이름이 중복되거나 형식이 잘못되었습니다.")
            paths.add(name)
            with Image.open(images / name) as photo:
                if (photo.format != "JPEG" or photo.getexif().get(274, 1) != 1
                        or photo.size != (int(rec["width"]), int(rec["height"]))):
                    raise ValueError("JPEG 크기 또는 회전 정보가 예상과 다릅니다.")
                original[photo.size] += 1
                w, h = resized(*photo.size)
            orientation["right" if w < h else "bottom" if h < w else "square"] += 1
            lengths[min(w, h)] += 1
    if len(paths) != 1000:
        raise ValueError("연습 사진 1,000장의 헤더가 필요합니다.")
    return lengths, dict(images=len(paths), original_shapes=len(original),
                         original_640=sum(n for dims, n in original.items() if max(dims) == SIDE),
                         padding_axis=orientation, resized_short_histogram=dict(sorted(lengths.items())),
                         mean_padding_pct=100 * (1 - sum(k * n for k, n in lengths.items()) / (SIDE * len(paths))))


def labels(keys):
    """경계 바깥은 0으로 구분한다. 순서가 같은 입력열만 같은 기호를 준다."""
    seen = {}
    return tuple(seen.setdefault(item, len(seen) + 1) for item in keys)


@dataclass(frozen=True)
class Map:
    # 정사각 대칭 커널에서는 한 축의 기호열만으로 배경의 2차원 패치 동등성을 결정할 수 있다.
    axis: tuple
    radius: int | None = 0
    global_gate: bool = False
    parts: tuple = ()

    @property
    def size(self):
        return len(self.axis)

    def live(self, short):
        # 전역 게이트는 같은 요청 내에서 모든 공간 위치에 동일하게 곱해지므로 따로 추적한다.
        if self.radius is None:
            return self.size
        stride = SIDE // self.size
        return min(self.size, (short + self.radius + stride - 1) // stride)

    def window(self, pad, stride):
        if self.size % stride:
            raise ValueError("정수 배율의 검출기만 지원합니다.")
        padded = (0,) * pad + self.axis + (0,) * pad
        axis = labels(padded[i:i+2*pad+1] for i in range(0, self.size, stride))
        radius = None if self.radius is None else self.radius + pad * (SIDE // self.size)
        return Map(axis, radius, self.global_gate)


def merge(inputs, concat):
    """게이트의 공간 방송과 잔차 연결을 구분한다. 연결한 채널별 원래 배경 범위도 보존한다."""
    size = max(m.size for _, m in inputs)
    if any(m.size not in (1, size) for _, m in inputs):
        raise ValueError("공간 크기가 맞지 않는 분기입니다.")
    spatial = [(c, m) for c, m in inputs if m.size == size]
    axis = labels(zip(*(m.axis for _, m in spatial), strict=True))
    radii = [m.radius for _, m in spatial]
    radius = None if None in radii else max(radii)
    parts = tuple(spatial) if concat else spatial[0][1].parts if len(spatial) == 1 else ()
    return Map(axis, radius, any(m.global_gate for _, m in inputs), parts)


def suffix(ids, weights):
    """각 시작점 이후의 총비용과 같은 기호마다 대표 한 번씩만 계산한 비용을 반환한다."""
    total, unique = [0] * (len(ids) + 1), [0] * (len(ids) + 1)
    seen = {}
    for i in range(len(ids) - 1, -1, -1):
        if seen.get(ids[i], weights[i]) != weights[i]:
            raise ValueError("같은 배경 기호에 서로 다른 경계가 들어갔습니다.")
        total[i] = total[i+1] + weights[i]
        unique[i] = unique[i+1] + (0 if ids[i] in seen else weights[i])
        seen[ids[i]] = weights[i]
    return total, unique


def tap_counts(axis, pad, stride):
    """동일 커널 오프셋과 동일 입력 기호를 갖는 유효 곱의 수를 구한다. 0 패딩은 제외한다."""
    total, unique = [0] * (len(axis) + 1), [0] * (len(axis) + 1)
    for delta in range(-pad, pad + 1):
        seen = set()
        for center in reversed(range(0, len(axis), stride)):
            pos = center + delta
            if 0 <= pos < len(axis):
                total[pos] += 1
                if axis[pos] not in seen:
                    unique[pos] += 1
                    seen.add(axis[pos])
    for i in range(len(axis) - 1, -1, -1):
        total[i] += total[i+1]
        unique[i] += unique[i+1]
    return total, unique


def convolution(src, dst, pad, stride, cin, cout, group, lengths):
    """한 요청 안에서 대표 패치도 반드시 계산한다. 다른 사진의 결과는 전혀 사용하지 않는다."""
    side, k = dst.size, 2 * pad + 1
    unit = 2 * cin * cout // group
    taps = [sum(0 <= i + d < src.size for d in range(-pad, pad+1))
            for i in range(0, src.size, stride)]
    dense, reps = suffix(dst.axis, [1] * side)
    valid, valid_reps = suffix(dst.axis, taps)
    parts = src.parts or ((cin, src),)
    if sum(c for c, _ in parts) != cin:
        raise ValueError("채널 분기 합계가 실제 입력과 다릅니다.")
    channels = [(c, m, *tap_counts(m.axis, pad, stride)) for c, m in parts]
    sums = Counter()
    for short, count in lengths.items():
        start = dst.live(short)
        free = dense[start] * dense[0] * unit * k * k
        repeated = free - reps[start] * reps[0] * unit * k * k
        no_zeros = (valid[start] * valid[0] - valid_reps[start] * valid_reps[0]) * unit
        candidates = distinct = 0
        for c, m, total, unique in channels:
            begin = m.live(short)
            candidates += c * total[begin] * total[0]
            distinct += c * unique[begin] * unique[0]
        upper = (candidates - distinct) * 2 * cout // group
        if not 0 <= no_zeros <= upper or not no_zeros <= repeated <= free:
            raise ValueError("입력 곱의 반복 상한과 동일한 출력 패치 수가 맞지 않습니다.")
        for prefix in (("within",) if dst.global_gate else ("independent", "within")):
            sums[prefix + "_free"] += count * free
            sums[prefix + "_saved"] += count * repeated
            sums[prefix + "_saved_valid"] += count * no_zeros
            sums[prefix + "_valid_upper"] += count * upper
    return dict(side=side, radius=dst.radius, global_gate=dst.global_gate,
                direct_ops=unit * k * k * side * side, valid_ops=unit * valid[0] ** 2,
                mean_saved={k: v / sum(lengths.values()) for k, v in sums.items()})


def profile(graph, lengths):
    """짧은 변의 전체 분포를 한 번에 조사한다. 가중치·특징맵이나 추론값은 계산하지 않는다."""
    import onnx

    shapes = cf.shapes(graph)
    states = {"pixels": Map((1,) * SIDE)}
    layers, gates, prefix = [], [], []
    if shapes["pixels"] != (1, SIDE, SIDE, 3):
        raise ValueError("검출 입력 크기가 예상과 다릅니다.")
    for node in graph.node:
        kind = node.op_type
        if kind == "Constant" or node.name.startswith("compact_"):
            continue
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        inputs = [(shapes[x][1], states[x]) for x in node.input if x in states]
        src = inputs[0][1]
        name, = node.output
        _, cout, height, width = shapes[name]
        if kind in ("Conv", "MaxPool"):
            k, stride, pad = attrs["kernel_shape"][0], attrs["strides"][0], attrs["pads"][0]
            if (k != 2 * pad + 1 or attrs["kernel_shape"] != [k] * 2 or attrs["strides"] != [stride] * 2
                    or attrs["dilations"] != [1, 1] or attrs["pads"] != [pad] * 4 or not 1 <= stride <= k):
                raise ValueError("검출기의 대칭 커널과 패딩을 확인하세요.")
            dst = src.window(pad, stride)
            if kind == "Conv":
                cin, group = inputs[0][0], attrs.get("group", 1)
                if shapes[node.input[1]] != (cout, cin // group, k, k):
                    raise ValueError("검출기 합성곱의 채널이 다릅니다.")
                layer = convolution(src, dst, pad, stride, cin, cout, group, lengths)
                layers.append(dict(name=node.name, **layer))
                if not dst.global_gate:
                    prefix.append((dst, layer["direct_ops"]))
        elif kind == "GlobalAveragePool":
            gates.append(node.name)
            dst = Map((1,), None, True)
        elif kind == "Resize":
            if (attrs["mode"] != b"nearest" or height != src.size * 2 or attrs["nearest_mode"] != b"floor"
                    or attrs["coordinate_transformation_mode"] != b"asymmetric" or src.live(min(lengths)) != src.size):
                raise ValueError("첫 확대 전에 사진과 연결되지 않은 배경이 남았습니다.")
            dst = Map(tuple(i for label in src.axis for i in (label, label)), None, src.global_gate)
        elif kind in ("Transpose", "Cast", "Sub", "Div", "Add", "Mul", "Sigmoid", "Exp", "HardSigmoid", "Concat"):
            if kind == "Concat" and attrs["axis"] != 1:
                raise ValueError("공간을 연결하는 연산은 지원하지 않습니다.")
            dst = merge(inputs, kind == "Concat")
        else:
            raise ValueError(f"알 수 없는 공간 연산입니다. {kind}")
        if height != width or dst.size != height:
            raise ValueError("검출기의 정사각 격자와 다른 크기입니다.")
        states[name] = dst
    if (len(layers) != 182 or len(gates) != 4 or len(prefix) != 18
            or not all(states[name].global_gate for name in HEADS)):
        raise ValueError("전역 게이트 및 검출 출력의 연결이 일치하지 않습니다.")
    return layers, states[FIRST_GATE], prefix


def align(short, step):
    if not 0 < short or step not in (32, 64):
        raise ValueError("입력 크기와 정렬 단위를 확인하세요.")
    return min(SIDE, ((short + step - 1) // step) * step)


def stable(frame, end):
    """절단 뒤에도 수용영역이 새 경계에 닿지 않는 연속 출력의 개수다."""
    step = SIDE // frame.size
    if end == SIDE:
        return frame.size
    if frame.radius is None or end % step:
        raise ValueError("첫 게이트 이전의 정렬된 경계가 필요합니다.")
    return max(0, (end - frame.radius + step - 1) // step)


def restore(short, step, gate, prefix):
    """앞 18층만 잘라 계산하고 같은 요청에서 누락된 배경을 복원할 때의 순 절감 연산 수다."""
    last = (gate.live(short) - 1) * (SIDE // gate.size) + gate.radius
    end = align(last + 1, step)
    gross = extra = 0
    for frame, ops in prefix:
        live, safe = frame.live(short), stable(frame, end)
        if safe < live:
            raise ValueError("절단으로 사진에 연결된 중간 특징이 달라질 수 있습니다.")
        # 원본과 동일하게 계산한 영역에서 이미 나온 배경 기호는 다시 계산할 필요가 없다.
        missing = set(frame.axis[live:]) - set(frame.axis[live:safe])
        extra += len(missing) * len(set(frame.axis)) * (ops // frame.size ** 2)
        gross += ops * (SIDE - end) // SIDE
    return end, gross, extra


def compare_crops(lengths, gate, prefix, step, margin, direct, fixed, pose):
    """종횡비와 사진의 리사이즈 크기를 유지한다. 절단은 원래의 114 배경에만 적용한다."""
    n = sum(lengths.values())
    sums, buckets = Counter(), Counter()
    cells = sum((SIDE // stride) ** 2 for stride in (8, 16, 32))
    for short, count in lengths.items():
        end = align(short + margin, step)
        buckets[end] += count
        if end == SIDE:
            continue
        safe = stable(gate, end)
        sums["cut"] += count
        if safe < gate.live(short):
            sums["live_reached"] += count
        sums["risk_rows"] += count * (end // (SIDE // gate.size) - safe)
        sums["removed_cells"] += count * cells * (SIDE - end) // SIDE
        # 전역 평균 뒤의 1×1 합성곱은 입력 공간 면적과 무관하다.
        sums["saved"] += count * (direct - fixed) * (SIDE - end) // SIDE
    mean = sums["saved"] / n
    return dict(stride=step, margin=margin, bucket_counts=dict(sorted(buckets.items())), cut_images=sums["cut"],
                live_receptive_field_at_risk=sums["live_reached"],
                first_pool_divisor_changed=sums["cut"], mean_removed_head_cells=sums["removed_cells"] / n,
                edge_rows_at_risk_per_cut=sums["risk_rows"] / max(1, sums["cut"]),
                mean_saved_ops=mean, detector_cut_pct=100 * mean / direct, total_cut_pct=100 * mean / (direct + pose),
                required_teraops_at_750=(direct + pose - mean) * cf.TARGET / 1e12)


def restore_costs(lengths, gate, prefix, step, direct):
    totals = Counter()
    n = sum(lengths.values())
    for short, count in lengths.items():
        end, gross, extra = restore(short, step, gate, prefix)
        if end < SIDE:
            totals["cut"] += count
        totals["gross"] += count * gross
        totals["extra"] += count * extra
    net = (totals["gross"] - totals["extra"]) / n
    return dict(stride=step, cut_images=totals["cut"], mean_gross_ops=totals["gross"] / n,
                mean_reconstruction_ops=totals["extra"] / n, mean_saved_ops=net, detector_cut_pct=100 * net / direct)


def report():
    lengths, images = headers()
    model, _ = cf.metadata(cf.MODEL_DIR / "det.onnx")
    layers, gate, prefix = profile(model.graph, lengths)
    direct = sum(row["direct_ops"] for row in layers)
    valid = sum(row["valid_ops"] for row in layers)
    fixed = sum(row["direct_ops"] for row in layers if row["side"] == 1)
    pose_model = cf.analyze(cf.MODEL_DIR / "pose.onnx")
    pose = pose_model["direct_ops"]
    metrics = {}
    for key in sorted(set().union(*(row["mean_saved"] for row in layers))):
        value = math.fsum(row["mean_saved"].get(key, 0) for row in layers)
        metrics[key] = dict(mean_saved_ops=value, detector_pct=100 * value / direct,
                            model_pct=100 * value / (direct + pose))
    arithmetic = {}
    for key in ("independent_saved", "within_saved", "independent_saved_valid", "independent_valid_upper",
                "within_saved_valid", "within_valid_upper"):
        # 두 모델의 암묵적 0과의 연산을 먼저 빼는 경우에는 반드시 유효한 입력에 대한 절감분만 뺀다.
        base = valid + pose_model["skip_pad_ops"] if "valid" in key else direct + pose
        ops = base - metrics[key]["mean_saved_ops"]
        arithmetic[key] = dict(ops_per_image=ops, teraops_at_750=ops * cf.TARGET / 1e12,
                               fp16_peak_fps=cf.DENSE["fp16"] * 1e12 / ops,
                               int8_peak_fps=cf.DENSE["int8"] * 1e12 / ops,
                               int8_peak_required_pct=ops * cf.TARGET / (cf.DENSE["int8"] * 1e10))
    cuts = [compare_crops(lengths, gate, prefix, step, margin, direct, fixed, pose)
            for step in (32, 64) for margin in (0, 64, 128)]
    restored = [restore_costs(lengths, gate, prefix, step, direct) for step in (32, 64)]
    return dict(mode="offline_structure_only", images=images, detector_ops=direct, detector_valid_ops=valid,
                fixed_1x1_ops=fixed, pose_ops=pose, first_gate_radius=gate.radius, first_gate_size=gate.size,
                metrics=metrics, arithmetic=arithmetic, crop_all_layers=cuts,
                restore_before_first_pool=restored, layers=layers, notes=[
                    "입력의 우하단 배경은 114다. 각 합성곱 자체의 바깥쪽 0과 구분한다.",
                    "independent는 사진에 의존하지 않는 배경만, within은 같은 사진의 게이트를 공유하는 배경도 포함한다.",
                    "free는 배경이 무료라는 낙관적 가정이다. saved는 각 동일 패치의 최초 계산을 요청별로 차감했다.",
                    "saved_valid는 암묵적 0과의 곱을 제외한다. valid_upper는 같은 커널 위치에서 반복되는 입력 곱을 합산한다.",
                    "valid_upper는 덧셈까지 함께 없앤다는 낙관적 가정이다. 항목끼리 합치면 중복된다.",
                    "arithmetic의 valid 시나리오는 두 모델에서 암묵적 0과의 곱을 모두 생략한다고 가정한다.",
                    "기존 compute_floor의 dense L4 정격을 사용한다. 정밀도별 정확도와 제어·메모리·통신 비용은 미측정이다.",
                    "모든 백분율은 직접 합성곱·행렬곱 기준이다. 전체 모델은 관절 추론을 한 번 포함한다.",
                    "정확한 절단안은 첫 전역 평균 전에 전체 특징을 복원한다. 복사·분기·캐시·대기 비용은 제외했다.",
                    "전체 절단안은 게이트의 분모와 검출 후보가 바뀐다. 위험은 구조적 전파 가능성이며 실측 오답률이 아니다.",
                    "수학적 등가성을 계산했다. 커널별 부동소수점 연산 순서와 실제 응답 시간은 검증하지 않았다."])


if __name__ == "__main__":
    print(json.dumps(report(), ensure_ascii=False, indent=2))
