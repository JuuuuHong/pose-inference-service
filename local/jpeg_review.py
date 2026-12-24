"""연습 JPEG의 구조와 손실 없는 디코더 교체 가능성을 로컬 CPU에서 점검한다."""

import csv
import ctypes as ct
import ctypes.util
import hashlib
import io
import json
import os
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, JpegImagePlugin


LOCAL = Path(__file__).resolve().parent
IMAGES = LOCAL / "data/coco_practice_v1/images"
MANIFEST = LOCAL.parent / "docs/assets/coco_practice_v1_list.csv"
SIDE = 640
TJPF_BGR, TJFLAG_ACCURATEDCT = 1, 4096
COLOR = ("RGB", "YCbCr", "GRAY", "CMYK", "YCCK")
SAMPLING = ("4:4:4", "4:2:2", "4:2:0", "GRAY", "4:4:0", "4:1:1", "4:4:1", "4:1:0", "2:4")


def load_turbojpeg():
    """설치된 공개 C API만 연결한다. 라이브러리가 없으면 OpenCV만 측정한다."""
    path = ct.util.find_library("turbojpeg")
    if not path:
        return None
    try:
        lib = ct.CDLL(path)
        i, p = ct.c_int, ct.c_void_p
        src = [p, ct.c_char_p, ct.c_ulong]
        lib.tjInitDecompress.argtypes, lib.tjInitDecompress.restype = [], p
        lib.tjDecompressHeader3.argtypes = src + [ct.POINTER(i)] * 4
        lib.tjDecompress2.argtypes = src + [p] + [i] * 5
        lib.tjDestroy.argtypes = [p]
        lib.tjGetErrorStr2.argtypes, lib.tjGetErrorStr2.restype = [p], ct.c_char_p
        return lib
    except (AttributeError, OSError):
        return None


def with_comment(raw):
    """채점 부하 도구처럼 SOI 바로 뒤에 임의의 16바이트 COM을 넣는다."""
    if not raw.startswith(b"\xff\xd8"):
        raise ValueError("JPEG SOI 누락")
    return raw[:2] + b"\xff\xfe\x00\x12" + os.urandom(16) + raw[2:]


def metadata(raw):
    with Image.open(io.BytesIO(raw)) as im:
        if im.format != "JPEG":
            raise ValueError("JPEG 파일이 아님")
        orientation = im.getexif().get(274)
        sampling = JpegImagePlugin.get_sampling(im)
        return {
            "size": f"{im.width}x{im.height}",
            "resize": "same" if max(im.size) == SIDE else "up" if max(im.size) < SIDE else "down",
            "mode": im.mode,
            "bits": im.bits,
            "sampling": SAMPLING[sampling] if sampling >= 0 else "GRAY" if im.mode == "L" else "other",
            "coding": "progressive" if im.info.get("progressive") else "sequential",
            "icc": bool(im.info.get("icc_profile")),
            "exif": bool(im.info.get("exif")),
            "orientation": "absent" if orientation is None else orientation,
        }


def prepare(image, out=None):
    """원본 BGR과 검출 입력을 동시에 유지한다. 이미 목적지에 쓴 경우 복사를 생략한다."""
    height, width = image.shape[:2]
    ratio = SIDE / max(height, width)
    w, h = (max(1, int(value * ratio + .5)) for value in (width, height))
    if out is None:
        out = np.empty((SIDE, SIDE, 3), np.uint8)
        cv2.resize(image, (w, h), dst=out[:h, :w], interpolation=cv2.INTER_LINEAR)
    if h < SIDE:
        out[h:] = 114
    if w < SIDE:
        out[:h, w:] = 114
    return image, out


def opencv(raw, padded=False):
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("OpenCV 디코딩 실패")
    return prepare(image) if padded else image


class Turbo:
    """동시에 한 작업에서만 쓰는 핸들. EXIF 방향 보정과 CMYK 변환을 제공하지 않는다."""

    def __init__(self, lib):
        self.lib = lib
        self.handle = lib.tjInitDecompress()
        if not self.handle:
            raise RuntimeError("디코딩 핸들 생성 실패")
        self.fields = tuple(ct.c_int() for _ in range(4))
        self.pointers = tuple(ct.byref(v) for v in self.fields)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.lib.tjDestroy(self.handle)
        self.handle = None

    def __call__(self, raw, padded=False):
        if not self.handle:
            raise RuntimeError("이미 닫힌 핸들")
        if self.lib.tjDecompressHeader3(self.handle, raw, len(raw), *self.pointers):
            raise ValueError(self.lib.tjGetErrorStr2(self.handle))
        w, h, _, color = (v.value for v in self.fields)
        if min(w, h) < 1 or w * h > 4_194_304 or color not in (0, 1, 2):
            raise ValueError("실험 범위 밖의 크기 또는 색상")
        out = None
        if padded and max(w, h) == SIDE:
            out = np.empty((SIDE, SIDE, 3), np.uint8)
            image = out[:h, :w]
        else:
            image = np.empty((h, w, 3), np.uint8)
        if self.lib.tjDecompress2(self.handle, raw, len(raw), image.ctypes.data, w,
                                 image.strides[0], h, TJPF_BGR, TJFLAG_ACCURATEDCT):
            raise ValueError(self.lib.tjGetErrorStr2(self.handle))
        return prepare(image, out) if padded else image


def compare(stat, ref, image):
    if ref is None or ref.shape != image.shape or ref.dtype != image.dtype:
        stat["invalid_shape_or_dtype"] += 1
    elif np.array_equal(ref, image):
        stat["exact"] += 1
    else:
        diff = cv2.absdiff(ref, image)
        stat["different"] += 1
        stat["different_pixels"] += int(np.any(diff, axis=2).sum())
        stat["max_channel_delta"] = max(stat["max_channel_delta"], int(diff.max()))


def inspect(rows, turbo):
    """파일·요청·직접 디코딩의 일치 여부를 사진 단위로 확인하고 집계값만 남긴다."""
    counts, checks = defaultdict(Counter), defaultdict(Counter)
    pixels = 0
    for row in rows:
        path = IMAGES / row["file_name"]
        src = path.read_bytes()
        if hashlib.sha256(src).hexdigest() != row["sha256"]:
            raise ValueError("배포 목록과 JPEG 해시 불일치")
        meta = metadata(src)
        if meta["size"] != f"{row['width']}x{row['height']}":
            raise ValueError("배포 목록과 JPEG 크기 불일치")
        for k, v in meta.items():
            counts[k][str(v)] += 1
        raw = with_comment(src)
        baseline = cv2.imread(str(path), cv2.IMREAD_COLOR)
        image, detector = opencv(raw, True)
        compare(checks["opencv_com_vs_imread"], baseline, image)
        pixels += image.shape[0] * image.shape[1]
        if turbo is None:
            continue
        try:
            direct = turbo(raw)
            _, _, sampling, color = turbo.fields
            counts["jpeg_color"][COLOR[color.value]] += 1
            code = sampling.value
            counts["jpeg_sampling"][SAMPLING[code] if 0 <= code < len(SAMPLING) else "other"] += 1
            compare(checks["direct_vs_imread"], baseline, direct)
            original, padded = turbo(raw, True)
            compare(checks["original_view_vs_imread"], baseline, original)
            compare(checks["detector_vs_opencv"], detector, padded)
        except ValueError:
            counts["unsupported"]["libturbojpeg"] += 1
    return dict(counts), dict(checks), pixels


def decode_many(decoder, data, padded):
    # 다른 프로세스에 CPU를 양보한 시간과 순수 작업 시간을 구분한다.
    cpu_start = time.thread_time_ns()
    latencies = []
    for raw in data:
        start = time.perf_counter_ns()
        decoder(raw, padded)
        latencies.append((time.perf_counter_ns() - start) / 1e6)
    return latencies, (time.thread_time_ns() - cpu_start) / 1e6


def benchmark(paths, lib, workers, repeats=4, block=40):
    """한 블록을 동일한 COM으로 AB·BA 교차 실행한다. 읽기·무작위 주석·워밍업은 제외한다."""
    paths = list(paths)
    rand = random.Random(541)
    timings, seconds = defaultdict(list), defaultdict(lambda: [0.] * repeats)
    cpu_ms = defaultdict(list)
    with ExitStack() as stack:
        engines = {"opencv": [opencv] * workers}
        if lib is not None:
            engines["turbo"] = [stack.enter_context(Turbo(lib)) for _ in range(workers)]
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
        warmup = [with_comment(p.read_bytes()) for p in paths[:8]]
        for decoders in engines.values():
            list(pool.map(decode_many, decoders, [warmup] * workers, [True] * workers))
        for run in range(repeats):
            rand.shuffle(paths)
            for n, i in enumerate(range(0, len(paths), block)):
                data = [with_comment(p.read_bytes()) for p in paths[i:i+block]]
                parts = [data[k::workers] for k in range(workers)]
                modes = (True, False) if (n + run // 2) % 2 else (False, True)
                for padded in modes:
                    names = list(engines)
                    if (n + run + padded) % 2:
                        names.reverse()
                    for name in names:
                        key = ("prepare" if padded else "decode", name)
                        start = time.perf_counter()
                        groups = list(pool.map(decode_many, engines[name], parts, [padded] * workers))
                        seconds[key][run] += time.perf_counter() - start
                        cpu_ms[key].append(sum(cpu for _, cpu in groups))
                        for group, _ in groups:
                            timings[key].extend(group)
    result = defaultdict(dict)
    for (mode, name), times in timings.items():
        wall = seconds[mode, name]
        result[mode][name] = dict(
            images=len(times), fps=round(len(times) / sum(wall), 2),
            cpu_ms_per_image=round(sum(cpu_ms[mode, name]) / len(times), 5),
            runs_fps=[round(len(paths) / t, 2) for t in wall],
            p50_p95_p99_ms=np.percentile(times, [50, 95, 99]).round(4).tolist(),
        )
    for mode, pair in result.items():
        if "turbo" in pair:
            pair["turbo_gain_pct"] = round(100 * (pair["turbo"]["fps"] / pair["opencv"]["fps"] - 1), 2)
            a, b = (np.asarray(cpu_ms[mode, name]) for name in ("opencv", "turbo"))
            pair["cpu_savings_pct"] = round(100 * (1 - b.sum() / a.sum()), 2)
            pair["cpu_savings_pct_per_block_p25_p50_p75"] = np.percentile(
                100 * (1 - b / a), [25, 50, 75]).round(2).tolist()
    return result


def main():
    cv2.setNumThreads(1)
    with MANIFEST.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1000 or len({r["file_name"] for r in rows}) != 1000:
        raise ValueError("연습 사진 1,000장 목록 필요")
    lib = load_turbojpeg()
    with ExitStack() as stack:
        turbo = stack.enter_context(Turbo(lib)) if lib is not None else None
        meta, checks, pixels = inspect(rows, turbo)
    ok = lib is not None and len(checks) == 4 and all(c["exact"] == len(rows) for c in checks.values())
    paths = [IMAGES / r["file_name"] for r in rows]
    result = dict(images=len(rows), pixels=pixels, metadata=meta, parity=checks,
                  opencv=cv2.__version__, turbo=str(Path(lib._name).resolve()) if lib else None,
                  opencv_jpeg=next((line.strip() for line in cv2.getBuildInformation().splitlines()
                                    if line.strip().startswith("JPEG:")), None), turbo_all_exact=ok)
    result["benchmarks"] = {n: benchmark(paths, lib if ok else None, n) for n in (1, 2)}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
