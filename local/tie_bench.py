"""응답 지연이 길어진 구간 첫 사진을 CPU에서 다시 추론해 전체 NMS와 단축 경로를 비교한다."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort
import torch

import l4_sweep
import tie_order as tie
from native_cpu import decode_jpeg, resize_batch
from onnx_export import MODELS, TARGET, digest


def spikes(record, cutoff_ms=500):
    if record["state"]["mode"] != "L4" or record["task"]["kind"] != "transition":
        raise ValueError("단일 L4에서 실제로 전송한 연속 부하 자료가 필요합니다.")
    data = record["data"]
    if (data["schedule_ok"] is not True or data["sent"] != len(data["records"])
            or data["sent"] != data["planned"] or data["expired"]):
        raise ValueError("전송 일정과 처리 결과가 올바르지 않습니다.")
    found = []
    delayed = False
    for index, status, latency, *_ in data["records"]:
        if not delayed and status == 200 and latency > cutoff_ms:
            found.append((index, latency))
        delayed = status == 200 and latency > cutoff_ms
    return found


def original(outputs, shape, factors):
    scores, labels, boxes = tie.detections(*outputs, factors)
    valid = (labels.numpy() == 0) & (scores.numpy() >= np.float32(.3))
    if not valid.any():
        return np.array([0, 0, shape[1], shape[0]], np.float32)
    return boxes[int(np.where(valid, scores.numpy(), -1).argmax())].numpy().copy()


@torch.inference_mode()
def compare(outputs, shape, factors, repeats):
    scores, labels, boxes = tie._candidates(*outputs, factors)
    short = tie._first_alive(scores, labels, boxes)
    timings = {"full": [], "selected": []}
    for run in range(repeats + 1):
        values = {}
        for key in (tuple(timings) if run % 2 == 0 else tuple(reversed(timings))):
            start = perf_counter()
            if key == "full":
                result = original(outputs, shape, factors)
            else:
                result = tie.person_box(*outputs, shape, factors)
            if run:
                timings[key].append((perf_counter() - start) * 1000)
            values[key] = result
        np.testing.assert_array_equal(values["full"], values["selected"])
    return dict(candidates=len(scores), shortcut=short is not None,
                median_ms={k: round(median(v), 4) for k, v in timings.items()},
                equal=True)


def run(package, raw, repeats=4):
    manifest = json.loads((package / "manifest.json").read_text())
    record = l4_sweep.read(raw)
    if (l4_sweep.fingerprint(manifest) != record["state"]["bundle"] or not 1 <= repeats <= 10
            or manifest["count"] != 1000):
        raise ValueError("묶음과 측정 식별자 또는 반복 수가 다릅니다.")
    matches = spikes(record)
    if not matches:
        raise ValueError("500ms 초과 응답 구간이 없습니다.")
    model = TARGET / "det.onnx"
    meta = json.loads((TARGET / "manifest.json").read_text())
    if digest(model) != meta["det"]["sha256"]:
        raise ValueError("검출기 해시가 다릅니다.")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    rows = []
    for index, latency in matches:
        name = f"sample/{index:04d}.jpg"
        if digest(package / name) != manifest["files"][name]:
            raise ValueError("부하 측정 원본과 입력이 다릅니다.")
        image = decode_jpeg((package / name).read_bytes())
        batch, ((h, w, new_h, new_w),) = resize_batch([image])
        factors = tuple(1 / float(v) for v in np.asarray([w / new_w, h / new_h], np.float32))
        tensors = tuple(map(torch.from_numpy, session.run(list(MODELS["det"][1]), {"pixels": batch})))
        result = compare((tensors[:3], tensors[3:]), image.shape, factors, repeats)
        rows.append(dict(l4_ms=latency, **result))
    return dict(source=record["key"], bundle=record["state"]["bundle"], seed=manifest["seed"],
                torch=str(torch.__version__), ort=ort.__version__, repeats=repeats,
                dense_count=record["observed"]["execution"]["fast"]["det"]["dense_images"],
                spikes=rows, note="L4에서 지연이 500ms를 넘기 시작한 사진을 CPU FP32로 다시 검출했다. "
                "순서 교차와 첫 회 제외를 적용한 CPU의 상자 선별 시간이다. GPU 재검증이 필요하다.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(run(args.package, args.raw, args.repeats), allow_nan=False, ensure_ascii=False))
