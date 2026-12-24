"""RTMDet의 합성곱에 대칭 INT8 정적 양자화를 적용한다. 원본은 읽기 전용이다."""
import argparse
import json
import random
import tempfile
from pathlib import Path
from unittest.mock import patch

import cv2
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.calibrate import MinMaxCalibrater

from native_cpu import decode_jpeg, detector_input
from onnx_cpu import verify_manifest
from onnx_export import TARGET, digest

DATA = Path(__file__).resolve().parent / "data"
RESULTS = TARGET.parent / "int8-graphs"
DEFAULT_SEED = 878
INITIAL_CALIBRATION = 4
HOLDOUT_COUNT = 4


def result_path(seed, count):
    if (seed, count) == (DEFAULT_SEED, INITIAL_CALIBRATION):
        return RESULTS
    return RESULTS.with_name(f"int8-graphs-{seed}-{count}")


def split(names, seed, count):
    ordered = sorted(names)
    if len(set(ordered)) != len(ordered) or not 1 <= count < len(ordered):
        raise ValueError("사진 중복 또는 보정 사진 수를 확인하세요.")
    random.Random(seed).shuffle(ordered)
    if count > INITIAL_CALIBRATION:
        # 첫 실험에서 평가한 4장은 그대로 남기고, 그 뒤에서만 보정 사진을 더 뽑는다.
        if count + HOLDOUT_COUNT > len(ordered):
            raise ValueError("원래 평가 사진을 따로 남길 수 없습니다.")
        pivot = INITIAL_CALIBRATION + HOLDOUT_COUNT
        end = count + HOLDOUT_COUNT
        training = ordered[:INITIAL_CALIBRATION] + ordered[pivot:end]
        return training, ordered[INITIAL_CALIBRATION:pivot] + ordered[end:]
    return ordered[:count], ordered[count:]


def promote_weights(graph):
    # 고정한 TorchScript의 Conv 상수만 양자화기가 인식하는 initializer로 옮긴다.
    required = {key for node in graph.node if node.op_type == "Conv" for key in node.input[1:] if key}
    retained = []
    for node in graph.node:
        if node.op_type == "Constant" and node.output[0] in required:
            tensor = next(attr.t for attr in node.attribute if attr.name == "value")
            tensor.name = node.output[0]
            graph.initializer.append(tensor)
        else:
            retained.append(node)
    del graph.node[:]
    graph.node.extend(retained)
    if not required or required.difference(v.name for v in graph.initializer):
        raise ValueError("모든 합성곱 가중치와 편향을 확인할 수 없습니다.")


class Calibration(CalibrationDataReader):
    def __init__(self, paths):
        self.paths = iter(paths)

    def get_next(self):
        path = next(self.paths, None)
        if path is None:
            return None
        image = decode_jpeg(path.read_bytes())
        pixels, _ = detector_input(image)
        print("보정", path.name, flush=True)
        return {"pixels": pixels[None]}


def cpu_options():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return options


def calibration_session(calibrator):
    # ORT의 보정용 기본 세션은 사용 가능한 모든 코어를 쓰므로 두 스레드로 제한한다.
    options = cpu_options()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    calibrator.infer_session = ort.InferenceSession(str(calibrator.augmented_model_path), options,
                                                    providers=["CPUExecutionProvider"])


def coverage(model):
    initializers = {v.name: v for v in model.graph.initializer}
    producers = {key: n for n in model.graph.node for key in n.output}
    convs = [n for n in model.graph.node if n.op_type == "Conv"]
    for conv in convs:
        act, weight = (producers.get(key) for key in conv.input[:2])
        if any(node is None or node.op_type != "DequantizeLinear" or len(node.input) != 3
               for node in (act, weight)):
            raise ValueError(f"Conv 입력에 QDQ가 누락되었습니다. {conv.name}")
        kernel = initializers[weight.input[0]]
        axis = next((attr.i for attr in weight.attribute if attr.name == "axis"), 1)
        zero_points = [initializers[node.input[2]] for node in (act, weight)]
        if (kernel.data_type != onnx.TensorProto.INT8 or axis != 0
                or list(initializers[weight.input[1]].dims) != [kernel.dims[0]]
                or any(v.data_type != onnx.TensorProto.INT8 or onnx.numpy_helper.to_array(v).any()
                       for v in zero_points)):
            raise ValueError(f"대칭 INT8 채널별 양자화를 확인할 수 없습니다. {conv.name}")
    if not convs:
        raise ValueError("양자화할 Conv가 없습니다.")
    return len(convs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--calibration", type=int, default=INITIAL_CALIBRATION)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    verify_manifest()
    paths, evaluation = split((DATA / "coco_practice_v1/images").glob("*.jpg"), args.seed, args.calibration)
    output = result_path(args.seed, args.calibration)
    output.mkdir(exist_ok=True)
    original = TARGET / "det.onnx"
    source_sha = digest(original)
    target = output / "det.onnx"
    with tempfile.TemporaryDirectory(dir=output) as work:
        prepared = Path(work) / "det.onnx"
        pending = Path(work) / "quantized.onnx"
        model = onnx.load(original)
        promote_weights(model.graph)
        onnx.save(model, prepared)
        del model
        print("상수 변환 완료", flush=True)
        with patch.object(MinMaxCalibrater, "create_inference_session", calibration_session), \
                patch.object(tempfile, "tempdir", work):
            quantize_static(prepared, pending, Calibration(paths), op_types_to_quantize=["Conv"],
                            quant_format=QuantFormat.QDQ, per_channel=True,
                            activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                            calibrate_method=CalibrationMethod.MinMax, calibration_providers=["CPUExecutionProvider"],
                            extra_options={"ActivationSymmetric": True, "WeightSymmetric": True})
        onnx.checker.check_model(str(pending))
        count = coverage(onnx.load(pending))
        pending.replace(target)
    report = dict(source_sha256=source_sha, sha256=digest(target), seed=args.seed, convs=count,
                  holdout=[path.name for path in evaluation[:HOLDOUT_COUNT]],
                  calibration=[path.name for path in paths], bytes=target.stat().st_size, ort=ort.__version__)
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
