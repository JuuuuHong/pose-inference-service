"""회전 없는 RTMW3D 입력의 OpenCV 좌표 양자화와 RGB 보간을 독립적으로 대조한다."""

import csv
import json
import math
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch


LOCAL = Path(__file__).resolve().parent
H, W = 384, 288
X = np.arange(W, dtype=np.float64)
Y = np.arange(H, dtype=np.float64)
DST = np.float32([[144, 192], [0, 192], [0, 336]])
COMPACT, GENERAL = 4 + W + H, 4 + 2 * (W + H)


def fma(a, b, c):
    """파이썬 3.13 이전에도 곱과 합에 반올림을 한 번만 적용한다."""
    if hasattr(math, "fma"):
        return math.fma(a, b, c)
    return float(Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c)))


def matrix(box):
    """기준 구현처럼 중심·왼쪽·왼쪽 아래의 세 점을 먼저 FP32로 반올림한다."""
    c = (box[:2] + box[2:]) * .5
    w, h = (box[2:] - box[:2]) * 1.25
    s = np.array([w, w / .75] if w > h * .75 else [h * .75, h], np.float32)
    left = c - np.float32([s[0] / 2, 0])
    src = np.float32([c, left, left + [0, c[0] - left[0]]])
    return cv2.getAffineTransform(src, DST), c, s


def deltas(forward, rule):
    """열과 행을 따로 1/1024 단위로 반올림한다. 행 쪽에 1/64 반올림 편향을 넣는다.

    기준 https://github.com/opencv/opencv/blob/4.13.0/modules/imgproc/src/imgwarp.cpp
    """
    fused_translation, fused_row = rule
    a, b, tx, d, e, ty = map(float, forward.flat)
    det = fma(a, e, -b*d) if fused_translation else a*e - b*d
    if not math.isfinite(det) or not det:
        raise ValueError("특이한 아핀 변환은 지원하지 않습니다.")
    inv = 1. / det
    a, b, d, e = e*inv, -b*inv, -d*inv, a*inv
    offset = ((fma(-a, tx, -b*ty), fma(-d, tx, -e*ty)) if fused_translation
              else (-a*tx - b*ty, -d*tx - e*ty))
    columns = np.rint(np.array([a, d])[:, None] * X * 1024)
    slopes = np.array([b, e])[:, None]
    raw = (slopes * Y + np.asarray(offset)[:, None]) * 1024
    rows = np.rint(raw)
    if fused_row:
        # 이 실험의 640픽셀 범위에서 반올림 경계에 닿을 수 있는 행만 단일 반올림한다.
        for axis, y in zip(*np.nonzero(np.abs(raw - rows) >= .4999999)):
            rows[axis, y] = round(fma(slopes[axis, 0], float(y), offset[axis]) * 1024)
    if not (np.abs(columns).max() + np.abs(rows).max() < 32760 * 1024):
        raise ValueError("OpenCV 16비트 좌표 범위 밖입니다.")
    return columns.astype(np.int32), rows.astype(np.int32) + 16


def compact(columns, rows):
    """교차 항이 작아도 1/32 경계를 넘는 경우가 있다. 양 끝값 모두 같은 격자여야 한다."""
    x = (columns[0] + rows[0].min()) >> 5
    y = (rows[1] + columns[1].min()) >> 5
    if (not np.array_equal(x, (columns[0] + rows[0].max()) >> 5)
            or not np.array_equal(y, (rows[1] + columns[1].max()) >> 5)):
        return None
    return np.concatenate((x, y))


def calibrate():
    """로컬 CPU OpenCV의 역행렬과 행 연산이 곱셈·덧셈을 합치는지 합성 사진으로 검사한다."""
    rng = np.random.default_rng(497)
    source = rng.integers(256, size=(640, 640, 3), dtype=np.uint8)
    rules = [(a, b) for a in (False, True) for b in (False, True)]
    probes = 0
    for _ in range(3000):
        start = rng.uniform(-50, 600, 2)
        box = np.float32([*start, *(start + rng.uniform(.3, 640, 2))])
        forward = matrix(box)[0]
        possibilities = [deltas(forward, rule) for rule in rules]
        if len(rules) > 1 and all(np.array_equal(a, possibilities[0][0]) and np.array_equal(b, possibilities[0][1])
                                  for a, b in possibilities[1:]):
            continue
        expected = cv2.warpAffine(source, forward, (W, H), flags=cv2.INTER_LINEAR)
        valid = []
        for rule, (columns, rows) in zip(rules, possibilities, strict=True):
            grid = (columns[:, None, :] + rows[:, :, None]) >> 5
            x, y = grid.astype(np.float32) / 32
            if np.array_equal(cv2.remap(source, x, y, cv2.INTER_LINEAR), expected):
                valid.append(rule)
        rules = valid
        if len(rules) == 1:
            probes += 1
            if probes >= 8:
                return rules[0]
        if not rules:
            break
    raise RuntimeError("OpenCV 반올림 동작을 확인하지 못해 CPU 원본 처리가 필요합니다.")


@dataclass(frozen=True)
class Plan:
    table: torch.Tensor
    center: np.ndarray
    scale: np.ndarray
    count: int

    def run(self, source):
        if (source.dtype != torch.uint8 or source.ndim < 2 or source.shape[-1] != 3
                or source.numel() != 3 * self.count or not source.is_contiguous()
                or source.device.type not in ("cpu", "cuda")):
            raise ValueError("계획에 맞는 연속 BGR 원본 버퍼가 필요합니다.")
        return warp_rgb(source.view(-1, 3), self.table.to(source.device))


def checked_boxes(boxes, n):
    boxes = np.asarray(boxes, dtype=np.float32)
    if (not n or boxes.shape != (n, 4) or not np.isfinite(boxes).all()
            or np.any(boxes[:, 2:] <= boxes[:, :2]) or np.max(np.abs(boxes)) > 4096):
        raise ValueError("사진마다 유효한 소수점 상자가 하나씩 필요합니다.")
    return boxes


def plan(shapes, boxes, rule, *, canvas=None):
    """원본 순차 버퍼 또는 원본이 좌상단에 보존된 검출 입력 버퍼를 위한 작은 정수표를 만든다."""
    n = len(shapes)
    boxes = checked_boxes(boxes, n)
    if canvas is not None and tuple(canvas) != (640, 640):
        raise ValueError("기준 검출 입력 크기를 확인하세요.")
    count = 0
    small, full = [], []
    centers, scales = [], []
    for (h, w), box in zip(shapes, boxes, strict=True):
        if (any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (h, w))
                or not (1 <= min(h, w) and max(h, w) <= 640)):
            raise ValueError("640 이내의 연습 사진 크기만 지원합니다.")
        h, w = int(h), int(w)
        if canvas is not None and max(h, w) != 640:
            raise ValueError("리사이즈된 검출 버퍼는 원본으로 사용할 수 없습니다.")
        rows, pitch = (h, w) if canvas is None else canvas
        meta = np.int32([count, pitch, h, w])
        count += int(rows * pitch)
        if count >= 2**31:
            raise ValueError("32비트 색인 범위를 벗어났습니다.")
        forward, center, scale = matrix(box)
        centers.append(center)
        scales.append(scale)
        cols, lines = deltas(forward, rule)
        axes = compact(cols, lines)
        if axes is not None:
            small.append(np.concatenate((meta, axes)))
        full.append(np.concatenate((meta, cols.ravel(), lines.ravel())))
    table = np.stack(small if len(small) == n else full)
    return Plan(torch.from_numpy(table), np.stack(centers), np.stack(scales), count)


def axis(q, limit):
    """경계 밖은 인덱스와 가중치를 함께 0으로 만들어 패딩 색이 섞이지 않도록 한다."""
    left, frac = q >> 5, q & 31
    right = left + 1
    keep_l = (left >= 0) & (left < limit)
    keep_r = (right >= 0) & (right < limit)
    return left * keep_l, right * keep_r, (32 - frac) * keep_l, frac * keep_r


def warp_rgb(source, table):
    """호스트 동기화 없이 기기에서 색인·보간·반올림·채널 반전을 배치 처리한다."""
    n, length = table.shape
    base, pitch, height, width = table[:, :4].view(n, 4, 1, 1).unbind(1)
    if length == COMPACT:
        x, y = table[:, 4:4+W].unsqueeze(1), table[:, 4+W:].unsqueeze(2)
    elif length == GENERAL:
        cols = table[:, 4:4+2*W].reshape(n, 2, 1, W)
        rows = table[:, 4+2*W:].reshape(n, 2, H, 1)
        x, y = ((cols + rows) >> 5).unbind(1)
    else:
        raise ValueError("올바른 아핀 좌표표가 필요합니다.")
    xl, xr, wl, wr = axis(x, width)
    yt, yb, wt, wb = axis(y, height)

    def line(row):
        start = base + pitch * row

        def fetch(column):
            idx = (start + column).reshape(-1)
            return torch.index_select(source, 0, idx).reshape(n, H, W, 3)

        return (fetch(xl) * wl.unsqueeze(-1)).addcmul_(fetch(xr), wr.unsqueeze(-1))

    # 1/32씩 두 축을 합성한다. 최댓값 255×1024는 int32 안에 있고 중간 반올림은 없다.
    mixed = line(yt).mul_(wt.unsqueeze(-1)).addcmul_(line(yb), wb.unsqueeze(-1))
    return mixed.add_(512).bitwise_right_shift_(10).to(torch.uint8).flip(-1)


def hybrid(images, boxes, detector, rule, *, write=None):
    """크기 보존 사진은 검출 입력을 직접 읽고 리사이즈된 사진은 CPU 원본으로 처리한다."""
    n = len(images)
    boxes = checked_boxes(boxes, n)
    if (detector.shape != (n, 640, 640, 3) or not detector.is_contiguous()
            or detector.dtype != torch.uint8 or detector.device.type not in ("cpu", "cuda", "mps")
            or detector.numel() // 3 >= 2**31):
        raise ValueError("같은 순서의 연속된 BGR 검출 입력이 필요합니다.")
    if any(im.ndim != 3 or im.shape[2] != 3 or im.dtype != np.uint8
           or min(im.shape[:2]) < 1 or max(im.shape[:2]) > 640 for im in images):
        raise ValueError("연습 사진 크기 범위의 BGR 원본이 필요합니다.")
    use = [i for i, im in enumerate(images) if max(im.shape[:2]) == 640]
    resize = [i for i, im in enumerate(images) if max(im.shape[:2]) < 640]
    center, scale = np.empty((n, 2), np.float32), np.empty((n, 2), np.float32)
    upload = 0
    if use:
        p = plan([images[i].shape[:2] for i in use], boxes[use], rule, canvas=(640, 640))
        # 전체 검출 버퍼를 복사하거나 재배열하지 않고 첫 픽셀 색인만 바꾼다.
        table = p.table.clone()
        table[:, 0] = torch.tensor(use, dtype=torch.int32) * (640 * 640)
        upload += table.nbytes
        if write is None:
            reused = warp_rgb(detector.view(-1, 3), table.to(detector.device))
        else:
            # 사용자 정의 커널은 표의 원래 배치 위치에 곧바로 출력한다.
            reused = detector.new_empty((n, H, W, 3))
            write(detector, table.to(detector.device), reused)
        center[use], scale[use] = p.center, p.scale
        if not resize:
            return reused, center, scale, upload
    crops = np.empty((len(resize), H, W, 3), np.uint8)
    for pos, i in enumerate(resize):
        forward, center[i], scale[i] = matrix(boxes[i])
        bgr = cv2.warpAffine(images[i], forward, (W, H), flags=cv2.INTER_LINEAR)
        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=crops[pos])
    upload += crops.nbytes
    if use and write is not None:
        for pos, i in enumerate(resize):
            reused[i].copy_(torch.from_numpy(crops[pos]))
        return reused, center, scale, upload
    cpu_crops = torch.from_numpy(crops).to(detector.device)
    if not use:
        return cpu_crops, center, scale, upload
    order = torch.tensor(use + resize, dtype=torch.long).to(detector.device)
    out = detector.new_empty((n, H, W, 3))
    out.index_copy_(0, order[:len(use)], reused)
    out.index_copy_(0, order[len(use):], cpu_crops)
    return out, center, scale, upload + order.nbytes


def evaluate(images, boxes, source, rule, stats, mixed=None):
    if __package__:
        from .native_cpu import pose_input
    else:
        from native_cpu import pose_input

    start = perf_counter()
    reference = [pose_input(im, box) for im, box in zip(images, boxes, strict=True)]
    end_cv = perf_counter()
    prepared = plan([im.shape[:2] for im in images], boxes, rule)
    end_plan = perf_counter()
    result = prepared.run(source).numpy()
    end_torch = perf_counter()
    stats["opencv_s"] += end_cv - start
    stats["table_s"] += end_plan - end_cv
    stats["torch_s"] += end_torch - end_plan
    stats["cases"] += len(images)
    stats["general_batch_images"] += len(images) if prepared.table.shape[1] == GENERAL else 0
    stats["table_bytes"] += prepared.table.nbytes
    stats["crop_bytes"] += result.nbytes
    stats["raw_bytes"] += sum(im.nbytes for im in images)
    if mixed is not None:
        detector, counts = mixed
        before = perf_counter()
        combined, centers, scales, upload = hybrid(images, boxes, detector, rule)
        counts["cpu_s"] += perf_counter() - before
        counts["cases"] += len(images)
        counts["upload_bytes"] += upload
        reuse = sum(max(im.shape[:2]) == 640 for im in images)
        counts["reused"] += reuse
        counts["mixed_batches"] += int(0 < reuse < len(images))
        for i, (pixels, center, scale) in enumerate(reference):
            counts["rgb_exact"] += int(np.array_equal(pixels, combined[i].numpy()))
            counts["metadata_exact"] += int(np.array_equal(centers[i], center)
                                            and np.array_equal(scales[i], scale))
    for i, (pixels, center, scale) in enumerate(reference):
        stats["metadata_exact"] += int(np.array_equal(center, prepared.center[i])
                                       and np.array_equal(scale, prepared.scale[i]))
        if np.array_equal(pixels, result[i]):
            stats["rgb_exact"] += 1
        else:
            diff = cv2.absdiff(pixels, result[i])
            stats["different_pixels"] += int(np.any(diff, axis=2).sum())
            stats["max_channel_delta"] = max(stats["max_channel_delta"], int(diff.max()))


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rule = calibrate()
    rng = np.random.default_rng(602)
    with (LOCAL.parent / "docs/assets/coco_practice_v1_list.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1000 or len({r["file_name"] for r in rows}) != len(rows):
        raise ValueError("연습 사진 1,000장이 필요합니다.")
    stats = {"whole": Counter(), "fractional": Counter(), "hybrid_fractional": Counter()}
    batch = 4
    for start in range(0, len(rows), batch):
        images, full, fractions = [], [], []
        detector = np.full((batch, 640, 640, 3), 114, np.uint8)
        for i, row in enumerate(rows[start:start+batch]):
            path = LOCAL / "data/coco_practice_v1/images" / row["file_name"]
            im = cv2.imread(str(path), cv2.IMREAD_COLOR)
            w, h = int(row["width"]), int(row["height"])
            if im is None or im.shape != (h, w, 3):
                raise ValueError("연습 사진 크기가 목록과 일치하지 않습니다.")
            images.append(im)
            full.append([0, 0, w, h])
            x, y = rng.uniform(0, [.78*w, .78*h])
            fractions.append([x, y, rng.uniform(x+1, w), rng.uniform(y+1, h)])
            # 검출 버퍼의 오른쪽과 아래쪽 114는 관절 입력의 바깥쪽 0과 달라야 한다.
            ratio = 640 / max(w, h)
            rw, rh = (max(1, int(v * ratio + .5)) for v in (w, h))
            cv2.resize(im, (rw, rh), dst=detector[i, :rh, :rw], interpolation=cv2.INTER_LINEAR)
        source = torch.from_numpy(np.concatenate([im.reshape(-1, 3) for im in images]))
        mixed = torch.from_numpy(detector[:len(images)]), stats["hybrid_fractional"]
        evaluate(images, np.asarray(full, np.float32), source, rule, stats["whole"])
        evaluate(images, np.asarray(fractions, np.float32), source, rule, stats["fractional"], mixed)
    result = dict(opencv=cv2.__version__, torch=str(torch.__version__), device="cpu", threads=1,
                  batch=batch, seed=602, fused_translation=rule[0], fused_row=rule[1],
                  compact_bytes=COMPACT * 4, general_bytes=GENERAL * 4, full_grid_i32_bytes=2*W*H*4,
                  gather_i32_bytes=W*H*4, two_rgb_i32_planes=2*3*W*H*4, measurements=stats)
    print(json.dumps(result, indent=2))
    if any(s["cases"] != s["rgb_exact"] or s["cases"] != s["metadata_exact"] for s in stats.values()):
        raise SystemExit("기준과 픽셀 또는 메타데이터가 다릅니다.")


if __name__ == "__main__":
    main()
