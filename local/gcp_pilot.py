"""GCP 측정 입력 생성과 로컬 정답 대조. 이 도구에는 인스턴스 생성 기능이 없다."""
import argparse
import gzip
import json
import shutil
import tempfile
from pathlib import Path

import l4_report
import modal_pilot as pilot


def pack(folder, blobs):
    if len(blobs) != pilot.worker.COUNT:
        raise ValueError("연습 JPEG 64장이 필요합니다.")
    folder.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory() as temp:
        pilot.prepare(Path(temp))
        for name in ("make_answers.py", "model.py", "simcc.py", "l4_worker.py"):
            shutil.copyfile(Path(temp, name), folder / name)
    for path in (pilot.ROOT / "inference/person.py", pilot.HERE / "gcp_measure.py",
                 pilot.HERE / "gcp_setup.sh"):
        shutil.copyfile(path, folder / path.name)
    (folder / "sample").mkdir()
    for i, blob in enumerate(blobs):
        (folder / "sample" / f"{i:02d}.jpg").write_bytes(blob)


def collect(folder, answers, tolerance):
    def read(path):
        with gzip.open(path, "rt") as f:
            return json.load(f)

    summary = folder / "summary.json.gz"
    raw = read(summary) if summary.exists() else dict(seconds=None, events=[dict(stopped="partial")])
    rows = []
    for path in sorted(folder.glob("*.json.gz")):
        if path == summary:
            continue
        data = read(path)
        if raw.setdefault("runtime", data["runtime"]) != data["runtime"]:
            raise ValueError("서로 다른 실행 환경입니다.")
        rows.append(data["row"])
    if not rows:
        raise ValueError("측정 결과가 없습니다.")
    report = pilot.report(dict(**raw, rows=rows), answers, tolerance, gcp=True)
    # 같은 JPEG에서 여러 설정이 틀린 경우를 구별한다. 파일명과 개별 좌표는 저장하지 않는다.
    failed = set()
    for row, stats in zip(rows, report["results"], strict=True):
        distances = [(pilot.loadtool.mean_dist(xy, expected["k2"]),
                      1000 * pilot.loadtool.mean_dist(xyz, expected["k3"]))
                     for (xy, xyz), expected in zip(row["predictions"], answers, strict=True)]
        stats["max_mean_px"] = round(max(px for px, _ in distances), 5)
        stats["max_mean_mm"] = round(max(mm for _, mm in distances), 5)
        failed.update(i for i, (px, mm) in enumerate(distances)
                      if px > tolerance["keypoints_2d_px"] or mm > tolerance["keypoints_3d_mm"])
    report["distinct_images_over_tolerance"] = len(failed)
    l4_report.compare(report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "score"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    blobs, answers, tolerance = pilot.sample()
    if args.action == "pack":
        pack(args.folder, blobs)
        print("사진 수", len(blobs), "바이트", sum(map(len, blobs)))
    else:
        data = collect(args.folder, answers, tolerance)
        with tempfile.NamedTemporaryFile(mode="w", dir=pilot.HERE / "results", prefix="l4-gcp-",
                                         suffix=".json", delete=False) as f:
            json.dump(data, f, allow_nan=False, indent=2)
        print("집계 기록", f.name)
        print(l4_report.render(data))
