"""정답과 JPEG 누락, 파일 해시, 좌표 형식을 검사한다. 추론은 수행하지 않는다."""
import csv
import hashlib
import json
import math
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def verify():
    source = DATA / "coco_practice_v1"
    with (source / "list.csv").open(encoding="utf-8-sig") as f:
        manifest = list(csv.DictReader(f))
    expected = {row["file_name"] for row in manifest}
    if len(expected) != 1000 or len(manifest) != 1000:
        raise ValueError("연습 이미지 목록에 중복 또는 누락이 있습니다.")
    if expected != {p.name for p in (source / "images").glob("*.jpg")}:
        raise ValueError("사진 목록이 파일과 일치하지 않습니다.")
    for row in manifest:
        image = source / "images" / row["file_name"]
        if hashlib.sha256(image.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"파일 해시 불일치 {image.name}")

    with (DATA / "practice_answers_v1.jsonl").open(encoding="utf-8") as f:
        tolerance = json.loads(next(f))["tolerance"]
        if tolerance["keypoints_2d_px"] != 3.5 or tolerance["keypoints_3d_mm"] != 25:
            raise ValueError("명세 2.1과 허용 오차가 다릅니다.")
        for line in f:
            entry = json.loads(line)
            name = entry["file"]
            if name not in expected:
                raise ValueError(f"사진 누락 또는 중복 정답 {name}")
            expected.remove(name)
            for dim in (2, 3):
                points = entry[f"keypoints_{dim}d"]
                if len(points) != 133 or not all(
                    len(p) == dim and all(math.isfinite(x) for x in p) for p in points
                ):
                    raise ValueError(f"{dim}D 좌표 오류 {name}")
    if expected:
        raise ValueError(f"정답 {len(expected)}건 누락")
    print("사진 1,000장 해시, 정답 1,000건 파일명·좌표 형식·허용 오차 검증 완료")


if __name__ == "__main__":
    verify()
