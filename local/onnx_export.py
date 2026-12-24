"""기존 RTMDet·RTMW3D TorchScript를 배치 가변 CPU 검사용 ONNX로 내보낸다."""
import hashlib
import json
from pathlib import Path

import onnx
from onnx import TensorProto, helper
import torch

ROOT = Path(__file__).resolve().parent / "results"
SOURCE = ROOT / "native-graphs"
TARGET = ROOT / "onnx-graphs"
OPSET = 17
MODELS = {
    "det": ((640, 640, 3), ("cls8", "cls16", "cls32", "reg8", "reg16", "reg32")),
    "pose": ((384, 288, 3), ("x", "y", "z")),
}


def digest(path):
    # 원격 측정 환경의 Python 3.10에서도 전체 모델을 메모리에 올리지 않고 확인한다.
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def cast_first(graph, name):
    # TensorRT의 UINT8 입력은 먼저 변환해야 한다. 0~255는 FP32로 정확히 표현된다.
    entry, = graph.input
    tensor = entry.type.tensor_type
    users = [n for n in graph.node if "pixels" in n.input]
    if (entry.name != "pixels" or tensor.elem_type != TensorProto.UINT8
            or [d.dim_param or d.dim_value for d in tensor.shape.dim] != ["batch", *MODELS[name][0]]
            or len(users) != 1):
        raise ValueError("배치 가변 UINT8 입력 한 개가 필요합니다.")
    first = users[0]
    if first.op_type == "Cast" and any(a.name == "to" and a.i == TensorProto.FLOAT for a in first.attribute):
        return
    edge, = first.output
    followers = [n for n in graph.node if edge in n.input]
    if (first.op_type != "Transpose" or list(first.input) != ["pixels"]
            or not any(a.name == "perm" and list(a.ints) == [0, 3, 1, 2] for a in first.attribute)
            or len(followers) != 1 or followers[0].op_type != "Cast"
            or not any(a.name == "to" and a.i == TensorProto.FLOAT for a in followers[0].attribute)
            or any(v.name == edge for v in graph.output)):
        raise ValueError("검증되지 않은 입력 전처리를 임의로 변경할 수 없습니다.")
    cast = followers[0]
    final, = cast.output
    first.CopyFrom(helper.make_node("Cast", ["pixels"], [edge], name="input_fp32", to=TensorProto.FLOAT))
    cast.CopyFrom(helper.make_node("Transpose", [edge], [final], name="input_nchw", perm=[0, 3, 1, 2]))
    for value in graph.value_info:
        if value.name == edge:
            value.CopyFrom(helper.make_tensor_value_info(edge, TensorProto.FLOAT, ["batch", *MODELS[name][0]]))


@torch.no_grad()
def export(name):
    shape, outputs = MODELS[name]
    source = SOURCE / f"{name}.pt"
    model = torch.jit.load(str(source), map_location="cpu").eval()
    example = torch.zeros((1, *shape), dtype=torch.uint8)
    target = TARGET / f"{name}.onnx"
    staging = TARGET / f"{name}.tmp.onnx"
    # 기존 TorchScript를 직접 읽으므로 새로 트레이싱하지 않는다. 공간 크기는 고정한다.
    torch.onnx.export(model, example, str(staging), opset_version=OPSET, dynamo=False,
                      input_names=["pixels"], output_names=list(outputs),
                      dynamic_axes={key: {0: "batch"} for key in ("pixels", *outputs)})
    onnx.checker.check_model(str(staging))
    staging.replace(target)
    return dict(sha256=digest(target), source_sha256=digest(source), bytes=target.stat().st_size)


def main():
    torch.set_num_threads(2)
    TARGET.mkdir(parents=True, exist_ok=True)
    manifest = dict(opset=OPSET, torch=str(torch.__version__), onnx=onnx.__version__,
                    config_sha256=digest(SOURCE / "config.json"))
    for name in MODELS:
        manifest[name] = export(name)
        print(name, manifest[name], flush=True)
    path = TARGET / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
