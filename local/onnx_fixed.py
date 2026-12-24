"""검출 후보의 출력 모양을 고정하고, 버퍼가 다 찬 배치만 원시 출력을 읽는다."""
from threading import Lock

import numpy as np
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

if __package__:
    from .onnx_export import MODELS, OPSET
else:
    from onnx_export import MODELS, OPSET


SLOTS = 256
CELLS = 80**2 + 40**2 + 20**2
OUTPUTS = ("fixed_ids", "fixed_rows", "fixed_dense")


def from_compact(model):
    """검증된 축약 검출기에서 후처리만 교체한다. 큰 가중치를 두 번 배포하지 않는다."""
    if __package__:
        from .onnx_compact import compact_graph
    else:
        from onnx_compact import compact_graph
    outputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, ["batch", channels, width, width])
               for name, (channels, width) in zip(MODELS["det"][1],
                   ((c, w) for c in (80, 4) for w in (80, 40, 20)), strict=True)]
    spec = helper.make_model(helper.make_graph([], "det", [], outputs),
                             opset_imports=[helper.make_opsetid("", OPSET)])
    tail = compact_graph(spec, "det").graph
    graph = model.graph
    if (list(graph.node[-len(tail.node):]) != list(tail.node)
            or list(graph.initializer[-len(tail.initializer):]) != list(tail.initializer)
            or list(graph.output) != list(tail.output)):
        raise ValueError("기준 축약 검출기와 후처리 그래프가 다릅니다.")
    del graph.node[-len(tail.node):]
    del graph.initializer[-len(tail.initializer):]
    del graph.output[:]
    graph.output.extend(outputs)
    return fixed_graph(model, pairs=True)


def make_graph(source, target):
    import onnx
    graph = from_compact(onnx.load(source))
    onnx.save(graph, target)
    del graph
    onnx.checker.check_model(str(target))


def pad_batch(pixels, maximum):
    """현재 배치 안에서만 남는 칸을 채운다. 추가 칸의 출력은 사용자에게 전달하지 않는다."""
    if type(maximum) is not int or not 1 <= len(pixels) <= maximum <= 32:
        raise ValueError("고정 배치 크기와 요청 수가 맞지 않습니다.")
    if len(pixels) == maximum:
        return pixels
    padded = np.empty((maximum, *pixels.shape[1:]), dtype=pixels.dtype)
    padded[:len(pixels)] = pixels
    padded[len(pixels):] = pixels[-1]
    return padded


def fixed_graph(model, slots=SLOTS, *, pairs=False):
    """동일 사진의 8·16·32 격자를 이어 붙이고 모든 클래스와 거리 값을 남긴다."""
    graph = model.graph
    shapes = [[c, w, w] for c in (80, 4) for w in (80, 40, 20)]
    if (tuple(v.name for v in graph.output) != MODELS["det"][1]
            or not any(op.domain == "" and op.version == OPSET for op in model.opset_import)
            or any(v.type.tensor_type.elem_type != TensorProto.FLOAT
                   or [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim] != ["batch", *shape]
                   for v, shape in zip(graph.output, shapes, strict=True))):
        raise ValueError("640×640 원본 검출 그래프의 출력과 연산 버전을 확인하세요.")
    if type(slots) is not int or not 1 <= slots <= CELLS or type(pairs) is not bool:
        raise ValueError("검출 후보 저장 개수는 1~8,400의 정수여야 합니다.")

    def const(key, value, dtype=np.int64):
        graph.initializer.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), key))
        return key

    def op(kind, key, *inputs, **attrs):
        keys = [key] if isinstance(key, str) else key
        graph.node.append(helper.make_node(kind, inputs, keys, name=keys[0], **attrs))
        return key

    def flatten(prefix, channels):
        shape = const(f"fixed_{prefix}_shape", [0, channels, -1])
        levels = [op("Reshape", f"fixed_{prefix}{s}", f"{prefix}{s}", shape) for s in (8, 16, 32)]
        return op("Concat", f"fixed_{prefix}", *levels, axis=2)

    logits, distances = flatten("cls", 80), flatten("reg", 4)
    dense = op("Concat", OUTPUTS[2], logits, distances, axis=1)
    # NaN이나 무한대는 후보에 우선 포함해 호스트에서 검출한다. 점수 순서로 박스를 고르지 않는다.
    finite = op("Less", "fixed_finite", op("Abs", "fixed_abs", dense), const("fixed_inf", np.inf, np.float32))
    valid = op("ReduceMin", "fixed_valid", op("Cast", "fixed_flags", finite, to=TensorProto.FLOAT),
               axes=[1], keepdims=0)
    peaks = op("ReduceMax", "fixed_peaks", logits, axes=[1], keepdims=0)
    good = op("Greater", "fixed_good", valid, const("fixed_zero", 0, np.float32))
    rank = op("Where", "fixed_rank", good, peaks, "fixed_inf")
    _, indices = op("TopK", ["fixed_scores", "fixed_top"], rank, const("fixed_k", [slots]),
                    axis=1, largest=1, sorted=0)
    # FP16에선 2048보다 큰 격자 번호가 반올림될 수 있어 정수로 보존한다.
    if pairs:
        # 격자 최대값이 경계를 넘으면 그 격자에 유효한 클래스가 적어도 하나 존재한다.
        # 전체 후보가 슬롯보다 많다면 두 번째 TopK도 반드시 가득 차므로 절단을 감지할 수 있다.
        axis = const("fixed_axis", [1])
        top = op("Cast", "fixed_grids", indices, to=TensorProto.INT32)
        valid_top = op("GatherElements", "fixed_top_valid", valid, top, axis=1)
        mask = op("Greater", "fixed_mask", op("Unsqueeze", "fixed_valid3", valid_top, axis), "fixed_zero")
        column = op("Unsqueeze", "fixed_column", top, axis)
        tiled = op("Tile", "fixed_tiled", column, const("fixed_repeats", [1, 80, 1]))
        selected = op("GatherElements", "fixed_selected", logits, tiled, axis=2)
        selected = op("Where", "fixed_checked", mask, selected, "fixed_inf")
        flat = op("Reshape", "fixed_flat", selected, const("fixed_pair_shape", [0, -1]))
        score, location = op("TopK", ["fixed_score", "fixed_location"], flat, "fixed_k",
                             axis=1, largest=1, sorted=0)
        point = op("Cast", "fixed_point", location, to=TensorProto.INT32)
        width = const("fixed_width", slots, np.int32)
        label = op("Div", "fixed_label", point, width)
        index = op("Sub", "fixed_index", point, op("Mul", "fixed_start", label, width))
        cell = op("GatherElements", "fixed_cell", top, index, axis=1)
        offset = op("Mul", "fixed_offset", cell, const("fixed_count", 80, np.int32))
        ids = op("Add", OUTPUTS[0], offset, label)
        grid = op("Unsqueeze", "fixed_grid", cell, axis)
        edges = op("Tile", "fixed_edges", grid, const("fixed_dims", [1, 4, 1]))
        reg = op("GatherElements", "fixed_box", distances, edges, axis=2)
        rows = op("Concat", OUTPUTS[1], op("Unsqueeze", "fixed_value", score, axis), reg, axis=1)
    else:
        ids = op("Cast", OUTPUTS[0], indices, to=TensorProto.INT32)
        column = op("Unsqueeze", "fixed_column", ids, const("fixed_axis", [1]))
        tiled = op("Tile", "fixed_tiled", column, const("fixed_repeats", [1, 84, 1]))
        rows = op("GatherElements", OUTPUTS[1], dense, tiled, axis=2)
    del graph.output[:]
    for key, dtype, shape in ((ids, TensorProto.INT32, [slots]), (rows, TensorProto.FLOAT, [5 if pairs else 84, slots]),
                              (dense, TensorProto.FLOAT, [84, CELLS])):
        graph.output.append(helper.make_tensor_value_info(key, dtype, ["batch", *shape]))
    return model


def restore_cells(ids, rows, read_dense):
    """기존 축약 모델과 같은 [사진, 격자, 클래스 80개, 거리 4개] 순서로 반환한다."""
    pairs = rows.ndim == 3 and rows.shape[1] == 5
    upper = CELLS * 80 if pairs else CELLS
    if (ids.dtype != np.int32 or ids.ndim != 2 or not ids.shape[0] or not 1 <= ids.shape[1] <= CELLS
            or np.any(ids < 0) or np.any(ids >= upper) or rows.dtype != np.float32
            or rows.shape != (ids.shape[0], 5 if pairs else 84, ids.shape[1]) or not np.isfinite(rows).all()):
        raise ValueError("검출 후보의 모양, 자료형 또는 값을 확인하세요.")
    # sigmoid(-1) < 0.3이다. 한 사진이라도 전부 이 경계 이상이면 누락 여부를 단정하지 않는다.
    keep = (rows[:, 0] if pairs else rows[:, :80].max(axis=1)) >= -1
    order = np.argsort(ids, axis=1)
    sorted_ids = np.take_along_axis(ids, order, axis=1)
    if np.any(np.diff(sorted_ids, axis=1) <= 0):
        raise ValueError("검출 후보의 격자 번호가 중복됐습니다.")
    if keep.all(axis=1).any():
        # 이 배치의 동일 실행 출력을 한 번만 복사한다. 추론을 반복하거나 후보를 잘라내지 않는다.
        dense = read_dense()
        if (dense.dtype != np.float32 or dense.shape != (ids.shape[0], 84, CELLS)
                or not np.isfinite(dense).all()):
            raise ValueError("검출 원시 출력의 모양, 자료형 또는 값을 확인하세요.")
        batch, cells = np.nonzero(dense[:, :80].max(axis=1) >= -1)
        values = dense[batch, :, cells]
    else:
        # TopK의 동점 처리나 정렬 여부와 관계없이 원래 격자 순서대로 복원한다.
        batch, index = np.nonzero(np.take_along_axis(keep, order, axis=1))
        cells = sorted_ids[batch, index]
        values = rows[batch, :, order[batch, index]]
        if pairs:
            cells, labels = np.divmod(cells, 80)
            # 같은 격자의 모든 유효 클래스는 동일한 거리 네 개를 공유한다.
            unique = np.ones(len(batch), dtype=bool)
            unique[1:] = (np.diff(batch) != 0) | (np.diff(cells) != 0)
            group = np.cumsum(unique) - 1
            distances = values[unique, 1:]
            if not np.array_equal(distances[group], values[:, 1:]):
                raise ValueError("같은 격자의 클래스별 거리 값이 다릅니다.")
            # 버린 값은 전부 -1 미만이므로 기존 판정기가 고를 수 없는 유한 값으로 채운다.
            result = np.full((len(distances), 86), -20, np.float32)
            result[:, 0], result[:, 1], result[:, 82:] = batch[unique], cells[unique], distances
            result[group, 2 + labels] = values[:, 0]
            return result
    result = np.empty((len(batch), 86), np.float32)
    result[:, 0], result[:, 1], result[:, 2:] = batch, cells, values
    return result


class FixedBinding:
    """검출 전용 바인딩. 후보와 번호만 CPU에 바인딩해 원시 출력의 상시 복사를 피한다."""
    def __init__(self, session, maximum, device="cuda"):
        if device not in ("cpu", "cuda") or type(maximum) is not int or not 1 <= maximum <= 32:
            raise ValueError("실행 장치와 검출 최대 배치를 확인하세요.")
        outputs = session.get_outputs()
        if (tuple(v.name for v in outputs) != OUTPUTS
                or [v.type for v in outputs] != ["tensor(int32)", "tensor(float)", "tensor(float)"]
                or len(outputs[0].shape) != 2):
            raise ValueError("고정 검출 모델의 출력 형식을 확인하세요.")
        slots = outputs[0].shape[1]
        self.channels = outputs[1].shape[1] if len(outputs[1].shape) == 3 else None
        if (type(slots) is not int or not 1 <= slots <= CELLS or self.channels not in (5, 84)
                or [v.shape for v in outputs] != [["batch", slots], ["batch", self.channels, slots],
                                                 ["batch", 84, CELLS]]):
            raise ValueError("고정 검출 모델의 후보 개수와 격자 크기를 확인하세요.")
        self.session, self.maximum, self.device = session, maximum, device
        self.slots, self.buffers, self.lock = slots, {}, Lock()
        self.dense_reads = self.read_bytes = 0

    def _allocate(self, size):
        def allocate(shape, dtype, device):
            return ort.OrtValue.ortvalue_from_shape_and_type([size, *shape], dtype, device, 0)

        pixels = allocate(MODELS["det"][0], np.uint8, self.device)
        ids = allocate([self.slots], np.int32, "cpu")
        rows = allocate([self.channels, self.slots], np.float32, "cpu")
        dense = allocate([84, CELLS], np.float32, self.device)
        binding = self.session.io_binding()
        binding.bind_ortvalue_input("pixels", pixels)
        for name, value in zip(OUTPUTS, (ids, rows, dense), strict=True):
            binding.bind_ortvalue_output(name, value)
        return binding, pixels, ids, rows, dense

    def run(self, pixels):
        if (pixels.dtype != np.uint8 or pixels.ndim != 4 or pixels.shape[1:] != MODELS["det"][0]
                or not 1 <= pixels.shape[0] <= self.maximum):
            raise ValueError("고정 검출 모델의 입력 형식을 확인하세요.")
        size = pixels.shape[0]
        with self.lock:
            if size not in self.buffers:
                self.buffers[size] = self._allocate(size)
            binding, source, ids, rows, dense = self.buffers[size]

            def read_dense():
                self.dense_reads += 1
                # 결괏값 중 장치에 남아 있는 것은 원시 출력 하나다.
                values = dense.numpy() if self.device == "cpu" else binding.copy_outputs_to_cpu()[2]
                self.read_bytes += values.nbytes
                return values

            try:
                source.update_inplace(np.ascontiguousarray(pixels))
                binding.synchronize_inputs()
                self.session.run_with_iobinding(binding)
                binding.synchronize_outputs()
                indices, values = ids.numpy(), rows.numpy()
                self.read_bytes += indices.nbytes + values.nbytes
                return [restore_cells(indices, values, read_dense)]
            except Exception:
                del self.buffers[size]
                raise


def main():
    """실제 사진에 대해 활성 후보, 최종 박스, 정답 좌표를 검증한다."""
    import argparse
    import hashlib
    import json
    import random
    from pathlib import Path

    import onnx
    import torch
    from native_cpu import decode_jpeg, pose_input
    from batch_pixels import resize_batch
    from onnx_cpu import OnnxCPU
    from onnx_export import TARGET, digest
    from onnx_validate import compare_coordinates
    from practice_loadtool_v1.loadtool import load_answers, with_random_comment

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--cells", action="store_true", help="선택한 격자의 80개 클래스 모두 유지")
    parser.add_argument("--slots", type=int, default=SLOTS)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 2, 3, 4, 2])
    parser.add_argument("--seed", type=int, default=501)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    data = Path(__file__).resolve().parent / "data"
    items, tol = load_answers(data / "practice_answers_v1.jsonl", data / "coco_practice_v1/images")
    if (not 1 <= args.limit <= len(items) or not 1 <= args.threads <= 64 or not 1 <= args.slots <= CELLS
            or any(not 1 <= size <= 32 for size in args.batch)):
        parser.error("사진 수, 스레드 수, 검출 후보 저장 개수와 배치 크기를 확인하세요.")
    random.Random(args.seed).shuffle(items)
    items = items[:args.limit]
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    baseline = OnnxCPU(args.threads, compact=True)
    source = TARGET / "det.onnx"
    payload = fixed_graph(onnx.load(source), args.slots, pairs=not args.cells).SerializeToString()
    onnx.checker.check_model(payload, full_check=True)
    sha = hashlib.sha256(payload).hexdigest()
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(payload, options, providers=["CPUExecutionProvider"])
    del payload
    binding = FixedBinding(session, max(args.batch), "cpu")
    predictions, batches, counts, pairs = [], [], [], []
    with torch.inference_mode():
        while len(predictions) < len(items):
            start = len(predictions)
            group = items[start:start + args.batch[len(batches) % len(args.batch)]]
            images = [decode_jpeg(with_random_comment(path.read_bytes())) for path, _ in group]
            pixels, shapes = resize_batch(images)
            inverse = np.array([[w / nw, h / nh] * 2 for h, w, nh, nw in shapes], np.float32)
            fixed, = binding.run(pixels)
            reference = baseline.det(torch.from_numpy(pixels))
            raw = reference.numpy()
            active = raw[:, 2:82] >= -1
            np.testing.assert_array_equal(fixed[:, :2], raw[:, :2])
            np.testing.assert_array_equal(fixed[:, 82:], raw[:, 82:])
            np.testing.assert_array_equal(fixed[:, 2:82] >= -1, active)
            np.testing.assert_array_equal(fixed[:, 2:82][active], raw[:, 2:82][active])
            if args.cells:
                np.testing.assert_array_equal(fixed, raw)
            boxes = baseline.boxes(torch.from_numpy(fixed), images, inverse)
            np.testing.assert_array_equal(boxes, baseline.boxes(reference, images, inverse))
            crops, centers, scales = zip(*(pose_input(im, box) for im, box in zip(images, boxes, strict=True)))
            axes = baseline.pose(torch.from_numpy(np.stack(crops)))
            predictions.extend(baseline.coordinates(axes, centers, scales, images))
            batches.append(len(group))
            counts.extend(np.bincount(raw[:, 0].astype(int), minlength=len(group)).tolist())
            pairs.extend(int(active[raw[:, 0] == i].sum()) for i in range(len(group)))
    report = dict(n=len(items), seed=args.seed, batches=batches, device="cpu", threads=args.threads,
                  runtime=ort.__version__, fixed_sha256=sha, original_sha256=digest(source), slots=args.slots,
                  candidate_counts=counts, pairs=not args.cells, pair_counts=pairs,
                  same_active_cells=len(items), same_boxes=len(items), dense_batches=binding.dense_reads,
                  fixed_bytes=binding.read_bytes, compact_bytes=baseline.output_bytes["det"],
                  **compare_coordinates(predictions, [target for _, target in items], tol))
    print(json.dumps(report, allow_nan=False))
    return 0 if report["passed"] == len(items) else 1


if __name__ == "__main__":
    raise SystemExit(main())
