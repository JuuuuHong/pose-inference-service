"""보정에서 제외한 동일 사진으로 FP32 검출기와 정적 INT8 QDQ 검출기의 좌표 오차를 측정한다."""
import argparse
import json
from unittest.mock import patch

import numpy as np
import onnxruntime as ort
import torch

import native_cpu
from int8_export import DATA, DEFAULT_SEED, HOLDOUT_COUNT, INITIAL_CALIBRATION, cpu_options, result_path, split
from onnx_cpu import OnnxCPU
from onnx_export import TARGET, digest
from onnx_validate import compare_coordinates
from practice_loadtool_v1.loadtool import load_answers, with_random_comment


def holdout(items, manifest, limit):
    table = {path.name: (path, result) for path, result in items}
    if len(table) != len(items):
        raise ValueError("공식 정답 목록에 중복이 있습니다.")
    calibration, evaluation = split(table, manifest["seed"], len(manifest["calibration"]))
    if calibration != manifest["calibration"] or not 1 <= limit <= len(evaluation):
        raise ValueError("보정·평가 분리 또는 표본 수를 확인하세요.")
    if "holdout" in manifest and evaluation[:HOLDOUT_COUNT] != manifest["holdout"]:
        raise ValueError("고정 평가 사진 목록이 달라졌습니다.")
    return [table[name] for name in evaluation[:limit]]


def run_one(model, detector, image):
    # 두 경로는 검출기만 바꾸고 동일한 FP32 관절 추정기와 동일한 픽셀을 사용한다.
    model.sessions["det"] = detector
    with patch.object(native_cpu, "pose_input", wraps=native_cpu.pose_input) as observe:
        result, = model([image])
        box = observe.call_args.args[1]
    return result, box


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=HOLDOUT_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--calibration", type=int, default=INITIAL_CALIBRATION)
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = result_path(args.seed, args.calibration)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["seed"] != args.seed or len(manifest["calibration"]) != args.calibration:
        raise ValueError("보정 설정과 변환 기록이 다릅니다.")
    target = root / "det.onnx"
    if digest(target) != manifest["sha256"] or digest(TARGET / "det.onnx") != manifest["source_sha256"]:
        raise ValueError("양자화 원본 또는 결과가 변경되었습니다.")
    items, tolerance = load_answers(DATA / "practice_answers_v1.jsonl", DATA / "coco_practice_v1/images")
    selected = holdout(items, manifest, args.limit)
    model = OnnxCPU(2)
    original = model.sessions["det"]
    quantized = ort.InferenceSession(str(target), cpu_options(), providers=["CPUExecutionProvider"])
    fp32, int8, answers, box_errors = [], [], [], []
    for path, expected in selected:
        image = native_cpu.decode_jpeg(with_random_comment(path.read_bytes()))
        base, base_box = run_one(model, original, image)
        trial, trial_box = run_one(model, quantized, image)
        fp32.append(base)
        int8.append(trial)
        answers.append(expected)
        box_errors.append(float(np.max(np.abs(base_box - trial_box))))
        print(json.dumps(dict(file=path.name, max_box_px=round(box_errors[-1], 5),
                              fp32=compare_coordinates([base], [expected], tolerance),
                              int8=compare_coordinates([trial], [expected], tolerance))), flush=True)
    norm = [dict(k2=xy, k3=xyz) for xy, xyz in fp32]
    result = dict(calibration=len(manifest["calibration"]), n=len(selected), seed=manifest["seed"],
                  convs=manifest["convs"], detection="S8S8 QDQ", pose="FP32", batch=1,
                  max_box_px=round(max(box_errors), 5), runtime=ort.__version__,
                  fp32_vs_answers=compare_coordinates(fp32, answers, tolerance),
                  int8_vs_answers=compare_coordinates(int8, answers, tolerance),
                  int8_vs_fp32=compare_coordinates(int8, norm, tolerance))
    loss = result["fp32_vs_answers"]["passed"] - result["int8_vs_answers"]["passed"]
    result["accuracy_loss_pp"] = round(loss * 100 / len(selected), 5)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
