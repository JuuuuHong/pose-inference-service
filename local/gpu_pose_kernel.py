"""OpenCV INTER_LINEAR와 같은 정수표를 읽어 BGR 검출 입력을 RGB 관절 입력으로 쓴다."""

import torch
import triton
import triton.language as tl


@triton.jit
def _floor32(value):
    # 음수의 정수 나눗셈·오른쪽 시프트 구현에 기대지 않고 항상 내림한다.
    return tl.where(value < 0, -1 - ((-1 - value) >> 5), value >> 5)


@triton.jit
def _sample(src, base, x, y, width, height, channel: tl.constexpr):
    # 유효 영역을 원본 크기로 제한한다. 패딩 114는 읽지 않으며 바깥은 0이다.
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    pixel = tl.where(inside, base + y * 640 + x, 0)
    return tl.load(src + pixel * 3 + channel, mask=inside, other=0).to(tl.int32)


@triton.jit
def _warp(src, table, dst, size, GENERAL: tl.constexpr, BLOCK: tl.constexpr):
    # 384×288은 256의 배수다. 한 프로그램은 같은 사진에서 연속 256픽셀을 처리한다.
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    u, v = pos % 288, pos // 288
    row = table + tl.program_id(1) * (1348 if GENERAL else 676)
    base = tl.load(row)
    pitch = tl.load(row + 1)
    height = tl.load(row + 2)
    width = tl.load(row + 3)
    # 호스트에서 검사한 표라도 배치 경계를 벗어나는 주소를 장치에 넘기지 않는다.
    valid = ((base >= 0) & (base < size * 640 * 640) & (base % (640 * 640) == 0)
             & (pitch == 640) & (height >= 1) & (height <= 640) & (width >= 1) & (width <= 640))
    base = tl.where(valid, base, 0)
    width = tl.where(valid, width, 0)
    height = tl.where(valid, height, 0)
    if GENERAL:
        # 교차 항이 격자를 바꾸는 사진은 열과 행을 합친 뒤에만 1/32로 내린다.
        qx = _floor32(tl.load(row + 4 + u) + tl.load(row + 580 + v))
        qy = _floor32(tl.load(row + 292 + u) + tl.load(row + 964 + v))
    else:
        qx = tl.load(row + 4 + u)
        qy = tl.load(row + 292 + v)
    x, y = _floor32(qx), _floor32(qy)
    fx, fy = qx & 31, qy & 31
    out = (base // (640 * 640)) * (384 * 288) + pos
    for c in tl.static_range(3):
        a = _sample(src, base, x, y, width, height, c)
        b = _sample(src, base, x + 1, y, width, height, c)
        d = _sample(src, base, x, y + 1, width, height, c)
        e = _sample(src, base, x + 1, y + 1, width, height, c)
        top = a * (32 - fx) + b * fx
        bottom = d * (32 - fx) + e * fx
        value = (top * (32 - fy) + bottom * fy + 512) >> 10
        tl.store(dst + out * 3 + (2 - c), value.to(tl.uint8), mask=valid & (pos >= 0))


def launch(src, table, dst):
    """검증된 정수표만 받는다. 현재 관절 스트림과 이미 등록된 입력 주소를 유지한다."""
    if (any(not x.is_contiguous() for x in (src, table, dst)) or not src.device == table.device == dst.device
            or src.dtype != torch.uint8 or dst.dtype != torch.uint8 or table.dtype != torch.int32
            or src.ndim != 4 or tuple(src.shape[1:]) != (640, 640, 3) or dst.shape != (len(src), 384, 288, 3)
            or table.ndim != 2 or table.shape[1] not in (676, 1348) or not 1 <= len(table) <= len(src) <= 4
            or src.data_ptr() == dst.data_ptr()):
        raise ValueError("검출·관절 또는 정수표 버퍼의 형식과 크기를 확인하세요.")
    _warp[(432, len(table))](src, table, dst, len(src), GENERAL=table.shape[1] == 1348, BLOCK=256, num_warps=4)
