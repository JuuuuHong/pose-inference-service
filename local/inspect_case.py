"""허용 오차를 벗어난 사진의 디코딩, 박스 선택, 입력 자르기, 좌표 오차를 경로별로 대조한다."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from practice_loadtool_v1.loadtool import check_answer, load_answers, mean_dist, with_random_comment


def digest(pixels):
    # 좌표나 이미지는 파일에 저장하지 않고 중간 픽셀이 동일한지만 비교한다.
    return hashlib.sha256(np.ascontiguousarray(pixels).tobytes()).hexdigest()


def inspect(model, image, expected, tolerance, native=None):
    info = dict(decoded_bgr=digest(image), opencv=cv2.__version__)
    axes = []
    if native is not None:
        original = native.pose_input

        def observe(image, box):
            crop, center, scale = original(image, box)
            info.update(box=box.tolist(), crop_bgr=digest(crop[:, :, ::-1]))
            return crop, center, scale

        target = native
        forward = model.pose

        def capture(tensor):
            outputs = forward(tensor)
            axes.extend(outputs)
            return outputs

        head, attribute = model, "pose"
    else:
        original = model.pose_input

        def observe(data):
            info["box"] = data["bbox"][0].tolist()
            sample = original(data)
            info["crop_bgr"] = digest(sample["inputs"].permute(1, 2, 0).numpy())
            return sample

        target = model
        head, attribute = model.pose.head, "decode"
        decode = head.decode

        def capture(outputs):
            axes.extend(outputs)
            return decode(outputs)

    with patch.object(target, "pose_input", observe), patch.object(head, attribute, capture):
        (xy, xyz), = model([image])
    status, _ = check_answer(dict(keypoints_2d=xy, keypoints_3d=xyz), expected, tolerance)
    distances = np.linalg.norm(np.array(xy) - expected["k2"], axis=1)
    joint = int(distances.argmax())
    peaks = {}
    for axis, values in zip("xyz", axes, strict=True):
        logits = values[0, joint].detach().cpu().numpy()
        best, second = np.argsort(-logits, kind="stable")[:2]
        peaks[axis] = dict(first=int(best), second=int(second), margin=float(logits[best] - logits[second]))
    info.update(status=status, mean_px=round(mean_dist(xy, expected["k2"]), 5),
                mean_mm=round(1000 * mean_dist(xyz, expected["k3"]), 5),
                max_joint=joint, max_joint_px=round(float(distances[joint]), 5),
                other_mean_px=round(float(np.delete(distances, joint).mean()), 5), peaks=peaks)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", help="공식 연습 목록 안의 파일명")
    parser.add_argument("--native", choices=("packed", "plain"))
    parser.add_argument("--profile", choices=("base", "filtered", "compact", "postprocess", "direct"), default="filtered")
    args = parser.parse_args()
    data = Path(__file__).parent / "data"
    items, tolerance = load_answers(data / "practice_answers_v1.jsonl", data / "coco_practice_v1/images")
    found = [(p, answer) for p, answer in items if p.name == args.file]
    if len(found) != 1:
        parser.error("연습 자료에 있는 사진 한 장을 지정하세요.")
    path, expected = found[0]
    native = None
    if args.native:
        if args.profile != "filtered":
            parser.error("네이티브 CPU는 filtered만 지원합니다.")
        import native_cpu as native
        model = native.NativeCPU(packed=args.native == "packed")
        decode = native.decode_jpeg
    else:
        sys.path.insert(0, "/app")
        from model import Model, decode_jpeg
        model = Model("cpu", "fp32", args.profile)
        decode = decode_jpeg
    image = decode(with_random_comment(path.read_bytes()))
    result = inspect(model, image, expected, tolerance, native)
    print(json.dumps(dict(file=args.file, profile=args.profile, native=args.native, **result)))


if __name__ == "__main__":
    main()
