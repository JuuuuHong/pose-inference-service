"""유일한 유효 최고점이 확실하면 한 격자만 읽고, 모호하면 같은 실행의 전체 출력으로 복원한다."""
import math
from threading import Lock

import numpy as np
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

if __package__:
    from .onnx_export import MODELS, OPSET
    from .onnx_fixed import CELLS
else:
    from onnx_export import MODELS, OPSET
    from onnx_fixed import CELLS


OUTPUTS = ("best_meta", "best_values", "best_dense")
SHAPES = tuple((c, w, w) for c in (80, 4) for w in (80, 40, 20))


def raw_head():
    """가중치 없이 실제 검출기의 여섯 출력을 받아 후처리만 독립적으로 검사한다."""
    fields = [helper.make_tensor_value_info(k, TensorProto.FLOAT, ["batch", *shape])
              for k, shape in zip(MODELS["det"][1], SHAPES, strict=True)]
    return helper.make_model(helper.make_graph([], "head", fields, fields),
                             opset_imports=[helper.make_opsetid("", OPSET)], ir_version=8)


def from_compact(model, *, ranked=False):
    """검증된 축약 그래프의 후처리만 바꾼다."""
    if __package__:
        from .onnx_compact import compact_graph
    else:
        from onnx_compact import compact_graph
    graph = model.graph
    tail = compact_graph(raw_head(), "det").graph
    if (list(graph.node[-len(tail.node):]) != list(tail.node)
            or list(graph.initializer[-len(tail.initializer):]) != list(tail.initializer)
            or list(graph.output) != list(tail.output)):
        raise ValueError("기준 축약 검출기와 후처리 그래프가 다릅니다.")
    del graph.node[-len(tail.node):]
    del graph.initializer[-len(tail.initializer):]
    del graph.output[:]
    graph.output.extend(tail.input)
    return best_graph(model, ranked=ranked)


def make_graph(source, target):
    """동일한 축약 검출기의 마지막 연산만 바꿔 후보 순위에 따른 요약 그래프를 만든다."""
    import onnx
    graph = from_compact(onnx.load(source), ranked=True)
    onnx.save(graph, target)
    del graph
    onnx.checker.check_model(str(target))


def best_graph(model, *, ranked=False):
    """한 장마다 격자 번호 둘, 전체 후보 수, 사람 로짓 둘, 최고점의 네 거리를 출력한다."""
    graph = model.graph
    if (tuple(v.name for v in graph.output) != MODELS["det"][1]
            or not any(op.domain == "" and op.version == OPSET for op in model.opset_import)
            or any(v.type.tensor_type.elem_type != TensorProto.FLOAT
                   or [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim] != ["batch", *shape]
                   for v, shape in zip(graph.output, SHAPES, strict=True))):
        raise ValueError("640×640 검출 그래프의 출력과 연산 버전을 확인하세요.")

    def const(key, value, dtype=np.int64):
        graph.initializer.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), key))
        return key

    def op(kind, key, *inputs, **attrs):
        outputs = [key] if isinstance(key, str) else key
        graph.node.append(helper.make_node(kind, inputs, outputs, name=outputs[0], **attrs))
        return key

    def merge(prefix, channels):
        shape = const(f"best_{prefix}_shape", [0, channels, -1])
        levels = [op("Reshape", f"best_{prefix}{s}", f"{prefix}{s}", shape) for s in (8, 16, 32)]
        return op("Concat", f"best_{prefix}", *levels, axis=2)

    logits, reg = merge("cls", 80), merge("reg", 4)
    dense = op("Concat", OUTPUTS[2], logits, reg, axis=1)
    person = op("Gather", "best_person", logits, const("best_class", 0), axis=1)
    scores, indices = op("TopK", ["best_scores", "best_top"], person, const("best_k", [2]),
                         axis=1, largest=1, sorted=1)
    # 전체 클래스 중 1위 사람보다 먼저 출력될 수 있는 후보 수의 상계를 구한다.
    # 기본 경로는 sigmoid(-1) < 0.3인 점을 이용해 모든 유효 후보를 센다.
    cutoff = const("best_cutoff", -1, np.float32)
    if ranked:
        # 1위와 로짓이 1 이내인 후보를 빠짐없이 포함한다. 9 이상으로 포화되는
        # 영역은 로짓 8부터 전부 세어 FP32 sigmoid에서 동점이 된 타 클래스도 포함한다.
        # 2위도 포함해야 복원기가 두 최고점이 집계에서 빠졌는지 확인할 수 있다.
        highest = op("Gather", "best_peak", scores, const("best_primary", 0), axis=1)
        runner = op("Gather", "best_runner", scores, const("best_secondary", 1), axis=1)
        margin = op("Sub", "best_margin", highest, const("best_one", 1, np.float32))
        conservative = op("Min", "best_safe", margin, runner)
        bounded = op("Clip", "best_bound", conservative, cutoff, const("best_eight", 8, np.float32))
        cutoff = op("Unsqueeze", "best_per_picture", bounded, const("best_spatial_axes", [1, 2]))
    keep = op("GreaterOrEqual", "best_keep", logits, cutoff)
    # 최대 672,000개인 0·1의 합은 FP32가 정수로 정확히 나타낼 수 있는 범위 안이다.
    hits = op("ReduceSum", "best_hits", op("Cast", "best_float", keep, to=TensorProto.FLOAT),
              const("best_axes", [1, 2]), keepdims=0)
    count = op("Cast", "best_count", hits, to=TensorProto.INT32)
    # 선택되지 않은 격자까지 검사해 NaN이 섞인 TopK 순서를 신뢰하지 않는다.
    finite = op("Less", "best_finite", op("Abs", "best_abs", dense), const("best_inf", np.inf, np.float32))
    valid = op("ReduceMin", "best_valid", op("Cast", "best_flags", finite, to=TensorProto.FLOAT),
               axes=[1, 2], keepdims=0)
    good = op("Greater", "best_good", valid, const("best_zero", 0, np.float32))
    total = op("Where", "best_total", good, count, const("best_invalid", -1, np.int32))
    ids = op("Cast", "best_ids", indices, to=TensorProto.INT32)
    axis = const("best_axis", [1])
    meta = op("Concat", OUTPUTS[0], ids, op("Unsqueeze", "best_size", total, axis), axis=1)
    best = op("Gather", "best_first", ids, const("best_first_index", [0]), axis=1)
    grid = op("Unsqueeze", "best_grid", best, axis)
    tiled = op("Tile", "best_tiled", grid, const("best_dims", [1, 4, 1]))
    box = op("GatherElements", "best_box", reg, tiled, axis=2)
    edges = op("Squeeze", "best_edges", box, const("best_last", [2]))
    values = op("Concat", OUTPUTS[1], scores, edges, axis=1)
    del graph.output[:]
    for key, dtype, shape in ((meta, TensorProto.INT32, [3]), (values, TensorProto.FLOAT, [6]),
                              (dense, TensorProto.FLOAT, [84, CELLS])):
        graph.output.append(helper.make_tensor_value_info(key, dtype, ["batch", *shape]))
    return model


def _dense_rows(raw, size):
    if raw.dtype != np.float32 or raw.shape != (size, 84, CELLS) or not np.isfinite(raw).all():
        raise ValueError("같은 추론의 전체 검출 출력을 안전하게 읽을 수 없습니다.")
    batches, indices = np.nonzero(raw[:, :80].max(axis=1) >= -1)
    rows = np.empty((len(indices), 86), np.float32)
    rows[:, 0], rows[:, 1], rows[:, 2:] = batches, indices, raw[batches, :, indices]
    return rows


def restore_cells(meta, values, read_dense, *, max_per_img=300, nms_pre=30000):
    """기준 임계치 0.3과 클래스별 NMS에서만 사용한다. 읽은 버퍼를 참조하지 않는 새 행렬을 반환한다."""
    if (meta.dtype != np.int32 or meta.ndim != 2 or not len(meta) or meta.shape[1] != 3
            or values.dtype != np.float32 or values.shape != (len(meta), 6)
            or type(max_per_img) is not int or max_per_img < 1 or type(nms_pre) is not int):
        raise ValueError("최상위 검출 후보의 배열 또는 제약값을 확인하세요.")
    limit = min(max_per_img, nms_pre) if nms_pre > 0 else max_per_img
    result = []
    for b, (loc, row) in enumerate(zip(meta, values, strict=True)):
        best, second, count = map(int, loc)
        first, other, left, top, right, bottom = map(float, row)
        # 상한에 닿으면 타 클래스도 전체 순위에 영향을 줄 수 있다. 판정은 기존 경로에 맡긴다.
        if (not 0 <= best < CELLS or not 0 <= second < CELLS or best == second
                or not np.isfinite(row).all() or first < other
                or count > CELLS * 80 or not int(first >= -1) + int(other >= -1) <= count < limit):
            return _dense_rows(read_dense(), len(meta))
        if first < -1:
            continue
        # FP32 sigmoid의 반올림으로 생기는 동점과 임계치 주변도 원래 격자 순서로 확인한다.
        score = 1 / (1 + math.exp(-first))
        runner = 1 / (1 + math.exp(-max(-50, other)))
        if score - runner <= 1e-6 or abs(score - .3) <= 1e-6:
            return _dense_rows(read_dense(), len(meta))
        if score < .3:
            continue
        stride, start = (8, 0) if best < 6400 else ((16, 6400) if best < 8000 else (32, 8000))
        y, x = divmod(best - start, 640 // stride)
        x, y = x * stride, y * stride
        # 잘린 상자와 아주 작은 상자의 경우 원본 크기로 되돌린 후의 유효성 판단이 필요하다.
        width = min(640, x + right) - max(0, x - left)
        height = min(640, y + bottom) - max(0, y - top)
        if min(left, top, right, bottom) <= 0 or min(width, height) < 1:
            return _dense_rows(read_dense(), len(meta))
        result.append((b, best))
    rows = np.full((len(result), 86), -20, np.float32)
    for index, (b, best) in enumerate(result):
        rows[index, :3] = b, best, values[b, 0]
        rows[index, 82:] = values[b, 2:]
    return rows


def restore_images(meta, values, read_image, **limits):
    """동일 실행의 원시 출력을 사진 단위로 읽을 수 있을 때 모호한 사진만 복구한다."""
    if not meta.ndim or not len(meta) or not values.ndim or len(meta) != len(values):
        raise ValueError("후보 번호와 점수의 배치 크기가 다릅니다.")
    pieces = []
    for b in range(len(meta)):
        rows = restore_cells(meta[b:b+1], values[b:b+1], lambda: read_image(b), **limits)
        rows[:, 0] = b
        pieces.append(rows)
    return np.concatenate(pieces)


class BestBinding:
    """입력과 세 출력 모두 고정 크기로 묶어 둔다. 원시 출력은 필요한 호출에서만 CPU가 읽는다."""
    def __init__(self, session, maximum, device="cuda", *, cfg=None, per_image=False):
        if (type(maximum) is not int or not 1 <= maximum <= 32 or device not in ("cpu", "cuda")
                or type(per_image) is not bool):
            raise ValueError("최대 배치 또는 실행 장치가 다릅니다.")
        if cfg is not None and (cfg["threshold"] != .3 or cfg["strides"] != [8, 16, 32]):
            raise ValueError("기준 점수와 격자에 맞지 않습니다.")
        self.limits = {} if cfg is None else dict(max_per_img=cfg["max_per_img"], nms_pre=cfg["nms_pre"])
        pixels, = session.get_inputs()
        outputs = session.get_outputs()
        if (pixels.name != "pixels" or pixels.shape != ["batch", *MODELS["det"][0]]
                or pixels.type != "tensor(uint8)" or tuple(v.name for v in outputs) != OUTPUTS
                or [v.type for v in outputs] != ["tensor(int32)", "tensor(float)", "tensor(float)"]
                or [v.shape for v in outputs] != [["batch", 3], ["batch", 6], ["batch", 84, CELLS]]):
            raise ValueError("요약 검출 그래프가 아닙니다.")
        self.session, self.maximum, self.device = session, maximum, device
        self.per_image = per_image
        self.buffers, self.lock = {}, Lock()
        self.read_bytes = self.dense_reads = 0
        self.unsafe_buffer = None

    def _allocate(self, size):
        def allocate(shape, dtype, device):
            return ort.OrtValue.ortvalue_from_shape_and_type([size, *shape], dtype, device, 0)

        source = allocate(MODELS["det"][0], np.uint8, self.device)
        meta = allocate([3], np.int32, "cpu")
        values = allocate([6], np.float32, "cpu")
        binding = self.session.io_binding()
        binding.bind_ortvalue_input("pixels", source)
        binding.bind_ortvalue_output(OUTPUTS[0], meta)
        binding.bind_ortvalue_output(OUTPUTS[1], values)
        if self.per_image:
            import torch
            # 외부 포인터는 바인딩이 소유하지 않는다. 텐서를 함께 보관하고 복사가 끝나야 재사용한다.
            dense = torch.empty((size, 84, CELLS), dtype=torch.float32,
                                device="cuda:0" if self.device == "cuda" else "cpu")
            if self.device == "cuda":
                torch.cuda.current_stream(device=0).synchronize()
            binding.bind_output(OUTPUTS[2], self.device, 0, np.float32, list(dense.shape), dense.data_ptr())
        else:
            dense = allocate([84, CELLS], np.float32, self.device)
            binding.bind_ortvalue_output(OUTPUTS[2], dense)
        return binding, source, meta, values, dense

    def run(self, pixels, *, on_dense=None):
        if on_dense is not None and (not self.per_image or not callable(on_dense)):
            raise ValueError("전체 출력 전달은 사진별 복구에서만 사용할 수 있습니다.")
        if (pixels.dtype != np.uint8 or pixels.ndim != 4 or pixels.shape[1:] != MODELS["det"][0]
                or not 1 <= pixels.shape[0] <= self.maximum):
            raise ValueError("입력 사진의 크기 또는 자료형이 잘못됐습니다.")
        size = len(pixels)
        with self.lock:
            if self.unsafe_buffer is not None:
                raise RuntimeError("장치 동기화 실패 후에는 새 검출 바인딩이 필요합니다.")
            if size not in self.buffers:
                self.buffers[size] = self._allocate(size)
            binding, source, meta, values, dense = self.buffers[size]

            def read_dense():
                self.dense_reads += 1
                raw = dense.numpy() if self.device == "cpu" else binding.copy_outputs_to_cpu()[2]
                self.read_bytes += raw.nbytes
                return raw

            def read_image(index):
                self.dense_reads += 1
                # 장치에서 먼저 범위를 자른 뒤 연속된 사진 한 장만 동기 복사한다.
                raw = dense[index:index+1].cpu().numpy()
                self.read_bytes += raw.nbytes
                if on_dense is not None:
                    # CPU에서는 다음 실행에 덮어쓸 버퍼의 뷰다. 현재 요청이 소유한 배열로 분리한다.
                    on_dense(index, raw[0].copy() if self.device == "cpu" else raw[0])
                return raw

            try:
                source.update_inplace(np.ascontiguousarray(pixels))
                binding.synchronize_inputs()
                self.session.run_with_iobinding(binding)
                binding.synchronize_outputs()
                ids, rows = meta.numpy(), values.numpy()
                self.read_bytes += ids.nbytes + rows.nbytes
                if self.per_image:
                    return [restore_images(ids, rows, read_image, **self.limits)]
                return [restore_cells(ids, rows, read_dense, **self.limits)]
            except Exception:
                failed = self.buffers.pop(size)
                if self.per_image and self.device == "cuda":
                    import torch
                    # 외부 버퍼를 반환하기 전에 비동기 쓰기가 끝났는지 확인한다.
                    try:
                        torch.cuda.synchronize(device=0)
                    except Exception as exc:
                        # 완료를 확인할 수 없으면 같은 메모리를 재사용하지 않는다.
                        self.unsafe_buffer = failed
                        raise RuntimeError("검출 외부 버퍼의 장치 동기화에 실패했습니다.") from exc
                raise


def synthetic(mode):
    """사진을 사용하지 않는 후처리 대조용 사례를 만든다."""
    arrays = {key: np.full((1, *s), -20 if s[0] == 80 else 4, np.float32)
              for key, s in zip(MODELS["det"][1], SHAPES, strict=True)}
    if mode == "saturated":
        points = np.arange(300)
        arrays["cls8"][0, 1 + points % 79, 2 + points // 75, 1 + points % 75] = 5
        arrays["cls16"][0, 0, 3, 5] = 2
    elif mode in ("normal", "tie", "invalid"):
        arrays["cls8"][0, 1, 1, :64] = .5
        arrays["cls16"][0, 0, 3, 5] = 3
        arrays["cls32"][0, 0, 3, 5] = 1
        if mode == "tie":
            arrays["cls8"][0, 0, 5, 17] = 3
        if mode == "invalid":
            arrays["reg16"][0, :, 3, 5] = 0
    elif mode != "empty":
        raise ValueError("합성 입력의 종류가 다릅니다.")
    return arrays


def main():
    """같은 검출 원시 출력에서 기존 축약, 256쌍 고정, 최고점 요약의 박스와 시간을 비교한다."""
    import argparse
    import json
    import random
    import sys
    from pathlib import Path
    from time import perf_counter_ns

    import cv2
    import onnx
    import torch
    from native_cpu import decode_jpeg, detector_input
    from onnx_compact import compact_graph
    from onnx_cpu import OnnxModel
    from onnx_export import SOURCE, TARGET, digest
    from onnx_fixed import fixed_graph, restore_cells as restore_pairs
    from practice_loadtool_v1.loadtool import with_random_comment

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--seed", type=int, default=501)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--repeat", type=int, default=20)
    args = parser.parse_args()
    paths = sorted((Path(__file__).resolve().parent / "data/coco_practice_v1/images").glob("*.jpg"))
    if not 0 <= args.limit <= len(paths) or not 1 <= args.repeat <= 1000:
        parser.error("사진 수와 반복 횟수를 확인하세요.")
    rng = random.Random(args.seed)
    rng.shuffle(paths)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")

    def session(model):
        onnx.checker.check_model(model, full_check=True)
        return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])

    engines = dict(compact=session(compact_graph(raw_head(), "det")), pairs=session(fixed_graph(raw_head(), pairs=True)),
                   best=session(best_graph(raw_head())))
    cfg = json.loads((SOURCE / "config.json").read_text())
    if (cfg["threshold"], cfg["nms_pre"], cfg["max_per_img"], cfg["strides"]) != (.3, 30000, 300, [8, 16, 32]):
        raise ValueError("기준 검출 설정이 다릅니다.")
    model = OnnxModel.__new__(OnnxModel)
    model.cfg = cfg

    def compare(samples):
        times = {k: [] for k in engines}
        reads, sizes = dict.fromkeys(engines, 0), dict.fromkeys(engines, 0)
        n = 0
        for image, inverse, fields in samples:
            n += 1
            model.compact = False
            raw = [torch.from_numpy(fields[k]) for k in MODELS["det"][1]]
            reference = model.boxes((raw[:3], raw[3:]), [image], [inverse])
            model.compact = True
            for i in range(args.repeat + 1):
                for k in rng.sample(list(engines), len(engines)):
                    start = perf_counter_ns()
                    outputs = engines[k].run(None, fields)
                    size = outputs[0].nbytes
                    if k == "compact":
                        rows, = outputs
                    else:
                        size += outputs[1].nbytes

                        def fallback():
                            nonlocal size
                            size += outputs[2].nbytes
                            if i == 0:
                                reads[k] += 1
                            return outputs[2]

                        fn = restore_cells if k == "best" else restore_pairs
                        rows = fn(outputs[0], outputs[1], fallback)
                    stop = perf_counter_ns()
                    actual = model.boxes(torch.from_numpy(rows), [image], [inverse])
                    end = perf_counter_ns()
                    np.testing.assert_array_equal(reference, actual)
                    if i == 0:
                        sizes[k] += size
                    else:
                        times[k].append(((stop - start) / 1000, (end - start) / 1000))
        return {k: dict(same_boxes=n, dense_reads=reads[k], logical_bytes=sizes[k],
                        p50_head_us=round(float(np.median(v, axis=0)[0]), 3),
                        p50_to_box_us=round(float(np.median(v, axis=0)[1]), 3)) for k, v in times.items()}

    report = dict(runtime=ort.__version__, threads=1, device="cpu", seed=args.seed, repeat=args.repeat, batch=1)
    fixture = np.zeros((640, 640, 3), np.uint8)
    for mode in ("normal", "saturated", "tie", "invalid"):
        report[mode] = compare([(fixture, np.ones(4, np.float32), synthetic(mode))])
    if args.limit:
        path = TARGET / "det.onnx"
        report["sha256"] = digest(path)
        if json.loads((TARGET / "manifest.json").read_text())["det"]["sha256"] != report["sha256"]:
            raise ValueError("검출 그래프와 변환 기록이 다릅니다.")
        options.enable_cpu_mem_arena = options.enable_mem_pattern = False
        detector = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

        def actual_samples():
            for index, p in enumerate(paths[:args.limit]):
                image = decode_jpeg(with_random_comment(p.read_bytes()))
                pixels, inverse = detector_input(image)
                outputs = detector.run(list(MODELS["det"][1]), {"pixels": pixels[None]})
                yield image, inverse, dict(zip(MODELS["det"][1], outputs, strict=True))
                print(f"검출 후처리 대조 {index + 1}/{args.limit}장", file=sys.stderr, flush=True)

        report["practice"] = compare(actual_samples())
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
