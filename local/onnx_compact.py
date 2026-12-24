"""원본 ONNX 가중치는 그대로 두고 검출 후보와 관절 인덱스만 출력하도록 변환한다."""
import json

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

if __package__:
    from .onnx_export import MODELS, OPSET, TARGET, digest
else:
    from onnx_export import MODELS, OPSET, TARGET, digest


COMPACT = TARGET.parent / "onnx-compact"
OUTPUTS = {"det": ("cells",), "pose": ("indices",)}


def compact_graph(model, name):
    graph = model.graph
    if (tuple(v.name for v in graph.output) != MODELS[name][1]
            or not any(op.domain == "" and op.version == OPSET for op in model.opset_import)):
        raise ValueError("원본 ONNX 그래프의 출력과 연산 버전을 확인하세요.")

    def const(key, value, dtype=np.int64):
        graph.initializer.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), key))
        return key

    def op(kind, key, *inputs, **attrs):
        graph.node.append(helper.make_node(kind, inputs, [key], name="compact_" + key, **attrs))
        return key

    if name == "det":
        def merge(prefix, channels):
            shape = const(prefix + "_dims", [0, channels, -1])
            levels = [op("Reshape", f"{prefix}_flat{s}", f"{prefix}{s}", shape) for s in (8, 16, 32)]
            return op("Concat", prefix + "_all", *levels, axis=2)

        logits = merge("cls", 80)
        offsets = merge("reg", 4)
        # sigmoid(-1) < 0.3 이므로 이보다 낮은 셀은 어떤 클래스에서도 선택될 수 없다.
        # 전체 클래스의 상한은 유지한다. 낮은 후보까지 사용한 원본 NMS와 동점 순서는 다를 수 있다.
        peak = op("ReduceMax", "cell_peak", logits, axes=[1], keepdims=0)
        keep = op("GreaterOrEqual", "keep", peak, const("cutoff", -1, np.float32))
        ids = op("Transpose", "cell_ids", op("NonZero", "hits", keep), perm=[1, 0])
        parts = [op("Cast", "cell_locations", ids, to=TensorProto.FLOAT)]
        for src in (logits, offsets):
            data = op("Transpose", src + "_last", src, perm=[0, 2, 1])
            parts.append(op("GatherND", src + "_kept", data, ids))
        output = op("Concat", "cells", *parts, axis=1)
        shape = ["candidates", 86]
    else:
        axes = [op("ArgMax", k + "_index", k, axis=2, keepdims=1, select_last_index=0)
                for k in ("x", "y", "z")]
        indices = op("Concat", "xyz_bins", *axes, axis=2)
        peaks = [op("ReduceMax", k + "_peak", k, axes=[2], keepdims=1) for k in ("x", "y")]
        peak = op("Min", "xy_peak", *peaks)
        valid = op("Greater", "xy_valid", peak, const("zero", 0, np.float32))
        raw = op("Cast", "xyz", indices, to=TensorProto.FLOAT)
        output = op("Where", "indices", valid, raw, const("invalid", -1, np.float32))
        shape = ["batch", 133, 3]
    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info(output, TensorProto.FLOAT, shape))
    return model


def main():
    if __package__:
        from .onnx_cpu import verify_manifest
    else:
        from onnx_cpu import verify_manifest
    verify_manifest()
    COMPACT.mkdir(exist_ok=True)
    manifest = {}
    for name in MODELS:
        source = TARGET / f"{name}.onnx"
        graph = compact_graph(onnx.load(source), name)
        target = COMPACT / source.name
        staging = target.with_suffix(".tmp.onnx")
        onnx.save(graph, staging)
        onnx.checker.check_model(str(staging))
        staging.replace(target)
        manifest[name] = dict(source_sha256=digest(source), sha256=digest(target))
        del graph
    (COMPACT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
