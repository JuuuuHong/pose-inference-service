"""동일 JPEG를 한 엔진에서 두 번 처리한 결과를 원본 실행 기록 및 로컬 정답과 대조한다."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import l4_bundle as bundle
import l4_errors as errors
import l4_focus as focus
import l4_refine_report as refine
import l4_score as scorer
import l4_sweep as sweep
import nvjpeg_decode as jpeg


def _times(values, n, *, positive=False):
    if (type(values) is not list or len(values) != n
            or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                   or (positive and v == 0) for v in values)):
        raise ValueError("배치별 측정 시간 또는 개수가 다릅니다.")


def _pixels(rows, n):
    if type(rows) is not list or len(rows) != n:
        raise ValueError("사진별 픽셀 기록이 누락되었습니다.")
    for row in rows:
        if type(row) is not list or len(row) != 7 or any(type(x) is not int or x < 0 for x in row):
            raise ValueError("디코딩 차이 기록의 형식이 다릅니다.")
        h, w, source, changed, channels, total, peak = row
        if (not 1 <= h <= jpeg.SIDE or not 1 <= w <= jpeg.SIDE or source not in (1, 3)
                or changed > h * w or not changed <= channels <= changed * 3 or peak > 255
                or bool(peak) != bool(changed) or not channels + max(0, peak - 1) <= total <= channels * peak):
            raise ValueError("픽셀 수·채널 수 또는 최대·누적 절대 오차가 맞지 않습니다.")


def _trace(pair, n):
    batches, remainder = divmod(n, jpeg.BATCH)
    if (remainder or not batches or batches % 2 or pair["first"] != list(jpeg.MODES) * (batches // 2)
            or set(pair["runs"]) != set(jpeg.MODES) or type(pair["jpeg_bytes"]) is not int
            or pair["jpeg_bytes"] <= n * 22 or not re.fullmatch("[0-9a-f]{64}", pair["source"])):
        raise ValueError("양쪽 JPEG 수, 원본, 처리 순서가 일치하지 않습니다.")
    _times(pair["copies_ms"], batches)
    _pixels(pair["pixels"], n)
    for run in pair["runs"].values():
        if set(run) != {"thread_ms", "model_ms", "decode_ms", "predictions"} or len(run["predictions"]) != n:
            raise ValueError("디코딩별 시간 또는 좌표 수를 확인하세요.")
        for field in ("thread_ms", "model_ms", "decode_ms"):
            _times(run[field], batches, positive=field != "thread_ms")
        for xy, xyz in run["predictions"]:
            if any(len(axis) != 133 or any(len(p) != width or any(
                    type(v) not in (int, float) or not math.isfinite(v) for v in p) for p in axis)
                    for axis, width in ((xy, 2), (xyz, 3))):
                raise ValueError("디코딩에 대응하는 관절 좌표가 유효하지 않습니다.")


def check(record):
    """두 추가 추론의 실행 수를 원래의 속도·정확도 집계와 별개로 확인한다."""
    config, task, data = record["config"], record["task"], record["data"]
    required = config["warp"] == "opencv" and task["kind"] == "validation"
    if ("jpeg" in data) != required:
        raise ValueError("지정한 두 직접 전수 검사에서만 JPEG 대조가 필요합니다.")
    if not required:
        return
    pair = data["jpeg"]
    placement = record["observed"]["placement"]
    actual = {k: placement["fast"][k]["engine_sha256"] for k in ("det", "pose")}
    base = {"status", "version", "library", "backend", "output", "batch", "engine"}
    if (pair["engine"] != actual or pair["version"] != jpeg.PACKAGE or pair["library"] != jpeg.LIB_SHA256
            or pair["backend"] != "DEFAULT" or pair["output"] != "BGRI"
            or type(pair["batch"]) is not int or pair["batch"] != task["batch"] or pair["batch"] != jpeg.BATCH):
        raise ValueError("같은 추론 엔진과 고정된 nvJPEG 설정이 필요합니다.")
    if pair["status"] == "failed":
        if (set(pair) != base | {"api", "code"} or type(pair["code"]) is not int or not 1 <= pair["code"] <= 10
                or pair["api"] not in {"nvjpegCreateEx", "nvjpegDestroy", "nvjpegJpegStateCreate",
                                       "nvjpegJpegStateDestroy", "nvjpegGetImageInfo",
                                       "nvjpegDecodeBatchedInitialize", "nvjpegDecodeBatched"}):
            raise ValueError("nvJPEG 오류 상태가 올바르지 않습니다.")
        return
    if (pair["status"] != "complete" or set(pair) != base | {
            "source", "jpeg_bytes", "copies_ms", "pixels", "first", "execution", "runs"}):
        raise ValueError("완전한 실행 결과를 확인하세요.")
    _trace(pair, task["n"])
    sizes = [jpeg.BATCH] * (2 * len(pair["first"]))
    execution = pair["execution"]
    for stage in ("det", "pose"):
        refine.check_stage(stage, placement["fast"][stage], execution["fast"][stage], config, sizes, record["runtime"])
    refine.check_fallback(config, sizes, execution, placement)


def summarize(record, answers, tolerance):
    """검증한 측정에서 원본 이미지와 개별 좌표를 제외한 비교값만 남긴다."""
    task, data = record["task"], record["data"]
    pair = data["jpeg"]
    if pair["status"] == "failed":
        return {k: pair[k] for k in ("status", "api", "code")}
    rows = pair["pixels"]
    pixels = sum(r[0] * r[1] for r in rows)
    changed = sum(r[3] for r in rows)
    n = len(rows)
    stats = dict(images=n, gray=sum(r[2] == 1 for r in rows), exact_images=sum(r[3] == 0 for r in rows),
                 pixels=pixels, changed_pixels=changed, changed_percent=100 * changed / pixels,
                 changed_channels=sum(r[4] for r in rows), max_channel_delta=max(r[6] for r in rows),
                 mean_absolute_channel_delta=sum(r[5] for r in rows) / (3 * pixels))
    timing, distances, judged = {}, {}, {}
    for mode, run in pair["runs"].items():
        score = scorer.score(task, run, answers, tolerance)
        if score["bad_format"]:
            raise ValueError("관절 좌표 형식이 잘못됐습니다.")
        ds = distances[mode] = errors.distances(run["predictions"], answers)
        judged[mode] = [x <= tolerance["keypoints_2d_px"] and z <= tolerance["keypoints_3d_mm"] for x, z in ds]
        if sum(judged[mode]) != score["correct"]:
            raise ValueError("연습 정답과 거리 기준 판정이 일치하지 않습니다.")
        elapsed = [a + b for a, b in zip(run["decode_ms"], run["model_ms"], strict=True)]
        timing[mode] = dict(score, decode_batch_ms=errors.quantiles(run["decode_ms"]),
                            decode_thread_ms_per_image=sum(run["thread_ms"]) / n,
                            end_to_end_batch_ms=errors.quantiles(elapsed),
                            first_s=sum(t for t, m in zip(elapsed, pair["first"], strict=True) if mode == m) / 1000)
    a, b = (pair["runs"][k]["predictions"] for k in jpeg.MODES)
    differences = errors.distances(b, ({"k2": xy, "k3": xyz} for xy, xyz in a))
    du, dv = zip(*differences, strict=True)
    flips = list(zip(judged["opencv"], judged["nvjpeg"], strict=True))
    info = dict(identical=sum(x == y for x, y in zip(a, b, strict=True)),
                control_repeat_identical=sum(x == y for x, y in zip(data["predictions"], a, strict=True)),
                regressions=sum(x and not y for x, y in flips), fixes=sum(y and not x for x, y in flips),
                mean_px=errors.quantiles(du), mean_mm=errors.quantiles(dv))
    return dict(status="complete", pixels=stats, coordinates=info, accuracy=errors.analyze(distances, tolerance),
                tests=timing, jpeg_bytes=pair["jpeg_bytes"], bgr_d2h_bytes=3 * pixels,
                d2h_stream_batch_ms=errors.quantiles(pair["copies_ms"]),
                speed_ratio=timing["opencv"]["seconds"] / timing["nvjpeg"]["seconds"])


def collect(package, folder):
    import l4_warp_report as report
    suite = report.suite
    manifest = bundle.verify(package)
    state = suite.identity(manifest, False)
    if folder.is_symlink() or (folder / "state.gz").is_symlink() or sweep.read(folder / "state.gz") != state:
        raise ValueError("실행 기록과 원본 패키지가 일치하지 않습니다.")
    items, tol = bundle._items()
    with (bundle.pilot.ROOT / "docs/assets/coco_practice_v1_list.csv").open(encoding="utf-8-sig", newline="") as f:
        metadata = {r["file_name"]: r for r in csv.DictReader(f)}
    rows = [metadata[path.name] for path, _ in items]
    answers = [answer for _, answer in items]
    hashes = sha256()
    for i, row in enumerate(rows):
        name = f"sample/{i:04d}.jpg"
        raw = (package / name).read_bytes()
        if (not raw.startswith(b"\xff\xd8\xff\xfe\x00\x12") or len(raw) != int(row["bytes"]) + 20
                or sha256(raw[:2] + raw[22:]).hexdigest() != row["sha256"]):
            raise ValueError("측정 패키지와 연습 정답의 JPEG 순서가 다릅니다.")
        hashes.update(bytes.fromhex(manifest["files"][name]))
    total = sum(int(r["bytes"]) + 20 for r in rows)
    result = {}
    for key, task in suite.tasks().items():
        if task["kind"] != "validation" or suite.configurations()[task["name"]]["warp"] != "opencv":
            continue
        path = folder / (key + ".json.gz")
        if path.is_symlink() or not path.is_file():
            raise ValueError("JPEG 비교를 포함한 직접 전수 검사 파일이 필요합니다.")
        record = sweep.read(path)
        focus.validate_record(record, key, task, state, suite)
        report.check_evidence(record)
        pair = record["data"]["jpeg"]
        if pair["status"] == "complete" and (
                pair["source"] != hashes.hexdigest() or pair["jpeg_bytes"] != total
                or any(d[:2] != [int(r["height"]), int(r["width"])]
                       for d, r in zip(pair["pixels"], rows, strict=True))):
            raise ValueError("JPEG 원본·전송된 사진의 크기·순서가 일치하지 않습니다.")
        result[task["name"]] = summarize(record, answers, tol)
    if len(result) != 2:
        raise ValueError("동일한 모델 설정의 두 정밀도 전수 검사가 필요합니다.")
    return dict(state=state, complete=all(r["status"] == "complete" for r in result.values()),
                version=jpeg.PACKAGE, library=jpeg.LIB_SHA256, batch=jpeg.BATCH,
                note="기본 백엔드는 내부 선택. BGR 장치 출력의 호스트 복사를 포함한다. HTTP·제출 후보 판정에서 제외.",
                profiles=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    print(json.dumps(collect(args.bundle, args.results), ensure_ascii=False, allow_nan=False, indent=2))
