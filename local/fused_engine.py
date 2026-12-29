"""검출·관절 모델을 직접 만든 커널로 실행한다. 가중치와 연산은 원본 그대로이고 실행기만 다르다.

Quick은 합성곱을 FP16(누산과 활성 함수는 FP32)으로 계산하는 커널(fused_conv)을 쓰고, 표(fused_tiles.json)에 없는 모양만
Half의 cuDNN 합성곱에 맡긴다. Full은 모든 계산을 FP32로 한다. 네 배쯤 느리지만 기준 모델과 사실상 같은 답을 낸다.
실행기들은 같은 단계 목록(fused_graph)을 쓰고, 배치 크기마다 CUDA 그래프로 기록해 두고 되풀이한다.

Engine은 검출과 관절 계산을 스트림 둘로 겹쳐 돌린다. 검출 결과가 호스트에 오면 사람 상자를 정하고, 검출 작업자가 그대로
사람 잘라내기와 관절 계산까지 GPU에 이어 올린다.
"""
from contextlib import contextmanager
import json
from pathlib import Path
import queue
import threading

import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from . import fused_conv, fused_graph, fused_heads, fused_kernels
    from .fused_heads import JOINTS
else:
    import fused_conv
    import fused_graph
    import fused_heads
    import fused_kernels
    from fused_heads import JOINTS


DETECTOR, POSE = (640, 640, 3), (384, 288, 3)
TILES = json.loads(Path(__file__).resolve().with_name("fused_tiles.json").read_text())
STRIDES, SIDES, STARTS = (8, 16, 32), (80, 40, 20), (0, 6400, 8000)
# 큰 사람을 찾는 보폭 32에서 사람 점수(로짓)가 이 값 이상이면 작은 사람을 찾는 보폭 8은 보지 않는다(Hurried). COCO 사진
# 5,500장 중 보폭 8에 더 높은 점수가 있는데 놓치는 것은 2장이다. 그 가운데 사람이 뚜렷한 1,831장(연습 사진 1,000장과
# 표본 831장)에서는 0장이고, 94%가 이 기준을 넘는다.
SURE = 1.2


class Layers:
    """단계 목록을 순서대로 실행한다."""

    def __init__(self, steps, final, device):
        self.steps, self.final, self.device = steps, final, device

    def _tensor(self, value, kind=torch.float32):
        return torch.tensor(np.asarray(value), device=self.device, dtype=kind)

    def __call__(self, pixels):
        return self.run(self.steps, {"pixels": pixels}, self.final)

    def run(self, steps, values, final):
        """values에서 시작해 steps를 실행하고 final(이름: 값의 이름)에 든 값을 돌려준다.

        중간 값은 마지막으로 쓰인 뒤 바로 놓아 메모리를 다시 쓰게 한다.
        """
        values, kept = dict(values), set(final.values())
        last = {name: i for i, step in enumerate(steps) for name in step.inputs}
        for i, step in enumerate(steps):
            made = getattr(self, step.kind)(step, values)
            if made is not None:
                values[step.output] = made
            for name in dict.fromkeys(step.inputs):
                if last[name] == i and name not in kept:
                    values.pop(name, None)
        return {name: values[key] for name, key in final.items()}


class Full(Layers):
    """모든 계산을 FP32로 한다. 사진은 한 장씩만 받는다.

    cuDNN의 FP32 합성곱은 특징맵이 작을수록 비효율적이다. 그런 합성곱은 같은 계산을 행렬 곱(cuBLAS)으로 바꿔서 한다.
    답은 FP32의 반올림 오차 안에서 같고, L4에서 사진 한 장의 검출과 관절 계산이 60ms에서 40ms로 줄었다.
    """

    def __init__(self, steps, final, kernels, device="cuda"):
        super().__init__(steps, final, device)
        self.kernels, self.data, self.spectra = kernels, {}, {}
        for step in steps:
            if step.weight is not None:
                self.data[step.output] = (self._tensor(step.weight), self._tensor(step.bias))
            elif step.kind == "input":
                self.data[step.output] = tuple(self._tensor(step.conf[k]).view(1, 3, 1, 1) for k in ("mean", "std"))

    def input(self, step, v):
        mean, std = self.data[step.output]
        return (v["pixels"].permute(0, 3, 1, 2).float().contiguous() - mean) / std

    @staticmethod
    def _way(size, conf, h, w):
        """합성곱 계산법. 4와 2는 그 크기의 칸으로 나누는 Winograd, 1은 창을 펼친 행렬 곱, 0은 cuDNN이다.

        경계는 두 모델에 나오는 모양마다 L4에서 재서 정했다. 묶음 행렬 곱은 열(칸)이 100개쯤은 되어야 빠르다.
        """
        stride = conf["stride"][0]
        if conf["groups"] != 1:
            return 0
        if (size, stride, conf["padding"][0]) == (3, 1, 1) and h * w < 20000:
            return next((m for m in (4, 2) if (h // m) * (w // m) >= 100), 1)
        return int(size == 1 or h * w <= 2000 * stride ** 2)

    def _convolve(self, step, v, active=False):
        """합성곱과 편향. active이면 활성 함수와 잔차까지 계산한다."""
        x, (weight, bias) = v[step.inputs[0]], self.data[step.output]
        rest = v[step.inputs[1]] if len(step.inputs) == 2 else None
        (_, inside, h, w), (outside, _, size, _) = x.shape, weight.shape
        way, stride, pad = self._way(size, step.conf, h, w), step.conf["stride"][0], step.conf["padding"][0]
        if way > 1:
            if step.output not in self.spectra:
                by = torch.tensor(fused_kernels.SPECTRUM[way], dtype=torch.float64, device=self.device)
                self.spectra[step.output] = torch.einsum("ia,ocab,jb->ijoc", by, weight.double(), by).flatten(0, 1).float()
            spectrum, th, tw = self.spectra[step.output], -(-h // way), -(-w // way)
            made = torch.empty((len(spectrum), inside, th * tw), device=self.device)
            count = inside * th * tw
            self.kernels.launch(f"split{way}", count, x, made, inside, h, w, th, tw, count)
            made = torch.bmm(spectrum, made)
            y, count = torch.empty((1, outside, h, w), device=self.device), outside * th * tw
            self.kernels.launch(f"join{way}", count, made, y, bias, rest, int(active), outside, h, w, th, tw, count)
            return y
        if way == 1:
            windows = x.flatten(2) if (size, stride) == (1, 1) else F.unfold(x, size, padding=pad, stride=stride)
            y = torch.addmm(bias[:, None], weight.flatten(1), windows[0])
            y = y.view(1, outside, (h + 2 * pad - size) // stride + 1, -1)
        else:
            y = F.conv2d(x, weight, bias, **step.conf)
        if active:
            F.silu(y, inplace=True)
        return y if rest is None else y.add_(rest)

    def head(self, step, v):
        return self._convolve(step, v)

    def conv(self, step, v):
        return self._convolve(step, v, active=True)

    def relu(self, step, v):
        return self._convolve(step, v).relu_()

    def attention(self, step, v):
        x = v[step.inputs[0]]
        by = F.conv2d(x.mean((2, 3), keepdim=True), *self.data[step.output])
        return x * (by * step.conf["alpha"] + step.conf["beta"]).clamp_(0, 1)

    def pool(self, step, v):
        size = step.conf["size"]
        return F.max_pool2d(v[step.inputs[0]], size, 1, size // 2)

    def twice(self, step, v):
        return F.interpolate(v[step.inputs[0]], scale_factor=2, mode="nearest")

    def shuffle(self, step, v):
        return F.pixel_shuffle(v[step.inputs[0]], step.conf["size"])

    def concat(self, step, v):
        return torch.cat([v[k] for k in step.inputs], 1)


class Half(Layers):
    """합성곱은 FP16으로, 그 뒤의 편향·활성 함수·잔차·이어 붙이기는 fused_kernels로 한 번에 계산한다."""

    def __init__(self, steps, final, kernels, device="cuda", kind=torch.half):
        super().__init__(steps, final, device)
        self.kernels, self.kind = kernels, kind
        self.data, self.width, self.start = {}, {}, {}
        for step in steps:
            if step.weight is not None:
                # 활성 함수가 없는 출력 합성곱과 채널 주의의 합성곱은 양이 적어 FP32로 한다.
                wide = step.kind in ("head", "attention")
                self.data[step.output] = (
                    self._tensor(step.weight, torch.float32 if wide else kind).to(memory_format=torch.channels_last),
                    self._tensor(step.bias, kind if step.kind == "relu" else torch.float32))
            elif step.kind == "input":
                self.data[step.output] = self._tensor(step.conf["mean"]), self._tensor(step.conf["std"])
            sizes = [self.width.get(k) for k in step.inputs]
            self.width[step.output] = (3 if step.kind == "input" else sum(sizes) if step.kind == "concat"
                                       else sizes[0] // step.conf["size"] ** 2 if step.kind == "shuffle"
                                       else sizes[0] if step.weight is None or step.kind == "attention"
                                       else len(step.weight))
            if step.kind == "concat":
                for i, name in enumerate(step.inputs):
                    self.start[step.output, name] = sum(sizes[:i])
        merged = {k for s in steps if s.kind in ("conv", "twice", "attention", "concat")
                  for k in [s.output, *(s.inputs if s.kind == "concat" else ())]}
        if any(self.width[k] % 8 for k in merged):
            raise ValueError("묶은 커널은 채널 수가 8의 배수인 값에만 쓸 수 있습니다.")

    def _empty(self, *shape):
        return torch.empty(shape, dtype=self.kind, device=self.device, memory_format=torch.channels_last)

    def _into(self, whole, part, v, n, h, w):
        """이어 붙일 버퍼 whole에서 part가 차지할 자리. 버퍼는 처음 쓰는 조각이 만든다."""
        if whole not in v:
            v[whole] = self._empty(n, self.width[whole], h, w)
        return v[whole], self.width[whole] // 8, self.start[whole, part] // 8

    def input(self, step, v):
        x = v["pixels"]
        y = self._empty(len(x), 3, *x.shape[1:3])
        self.kernels.launch("prepare", x.numel(), x, y, *self.data[step.output], x.numel())
        return y

    def conv(self, step, v):
        weight, bias = self.data[step.output]
        x = F.conv2d(v[step.inputs[0]], weight, None, **step.conf)
        rest = v[step.inputs[1]] if len(step.inputs) == 2 else None
        n, c, h, w = x.shape
        c8, n8 = c // 8, x.numel() // 8
        y, p8, o8 = (x, c8, 0) if step.into is None else self._into(step.into, step.output, v, n, h, w)
        self.kernels.launch("act", n8, x, y, bias, rest, c8, n8, p8, o8)
        return x if step.into is None else None

    def head(self, step, v):
        return F.conv2d(v[step.inputs[0]].float(), *self.data[step.output], **step.conf)

    def relu(self, step, v):
        return F.conv2d(v[step.inputs[0]], *self.data[step.output], **step.conf).relu_()

    def attention(self, step, v):
        # 배율을 곱하기 전의 값은 다른 곳에서 쓰지 않으므로(fused_graph가 확인한다) 같은 자리에 쓴다.
        x = v[step.inputs[0]]
        by = F.conv2d(x.mean((2, 3), keepdim=True, dtype=torch.float32), *self.data[step.output])
        by = (by * step.conf["alpha"] + step.conf["beta"]).clamp_(0, 1).flatten()
        n8 = x.numel() // 8
        self.kernels.launch("scale", n8, x, x, by, x.shape[1] // 8, n8, x.shape[2] * x.shape[3])
        return x

    def pool(self, step, v):
        size = step.conf["size"]
        return F.max_pool2d(v[step.inputs[0]], size, 1, size // 2)

    def twice(self, step, v):
        x = v[step.inputs[0]]
        n, c, h, w = x.shape
        if step.into is None:
            y, p8, o8 = self._empty(n, c, 2 * h, 2 * w), c // 8, 0
        else:
            y, p8, o8 = self._into(step.into, step.output, v, n, 2 * h, 2 * w)
        n8 = x.numel() // 2
        self.kernels.launch("twice", n8, x, y, c // 8, n8, p8, o8, w)
        return y if step.into is None else None

    def shuffle(self, step, v):
        return F.pixel_shuffle(v[step.inputs[0]], step.conf["size"]).contiguous(memory_format=torch.channels_last)

    def concat(self, step, v):
        for name in step.inputs:
            if name in v:                                   # 없으면 만든 단계가 이미 제자리에 썼다
                n, c, h, w = v[name].shape
                y, p8, o8 = self._into(step.output, name, v, n, h, w)
                n8 = n * c * h * w // 8
                self.kernels.launch("copy", n8, v[name], y, c // 8, n8, p8, o8)
        return v[step.output]


class Quick(Half):
    """합성곱을 fused_conv의 커널로 계산한다. tiles는 층 모양마다 L4에서 잰 가장 빠른 타일이고, 없는 모양은 Half대로 한다."""
    ACTIVE = dict(head=0, conv=1, relu=2)

    def __init__(self, steps, final, kernels, bench, tiles=TILES, device="cuda"):
        super().__init__(steps, final, kernels, device)
        self.bench, self.tiles, self.made = bench, tiles, {}
        self.steps = self._pyramids(self._start(self.steps))

    def _start(self, steps):
        """화소 정규화와 첫 합성곱(3×3, 보폭 2)을 한 단계(first)로 묶는다."""
        a, b = steps[:2]
        if ("first" not in self.tiles or (a.kind, b.kind, b.inputs, b.into) != ("input", "conv", [a.output], None)
                or any(a.output in s.inputs for s in steps[2:]) or b.weight.shape[1:] != (3, 3, 3)
                or b.conf != dict(stride=(2, 2), padding=(1, 1), groups=1)):
            return steps
        return [fused_graph.Step("first", a.inputs, b.output, b.order, b.weight, b.bias, a.conf), *steps[2:]]

    @staticmethod
    def _pyramids(steps):
        """x와, x를 5칸 최댓값 풀링으로 한 번·두 번·세 번 거듭한 값을 이어 붙이는 네 단계를 하나(pyramid)로 묶는다."""
        maker, used, result, gone = {s.output: s for s in steps}, {}, [], set()
        for name in (k for s in steps for k in s.inputs):
            used[name] = used.get(name, 0) + 1
        for s in steps:
            pools = [maker[k] for k in s.inputs[1:]] if s.kind == "concat" and len(s.inputs) == 4 else []
            if (pools and all(q.kind == "pool" and q.conf["size"] == 5 for q in pools)
                    and [q.inputs[0] for q in pools] == s.inputs[:3] and [used[k] for k in s.inputs[1:]] == [2, 2, 1]):
                gone.update(s.inputs[1:])
                s = fused_graph.Step("pyramid", s.inputs[:1], s.output, s.order)
            result.append(s)
        return [s for s in result if s.output not in gone]

    def _once(self, name, make):
        if name not in self.made:
            self.made[name] = make()
        return self.made[name]

    def first(self, step, v):
        x = v["pixels"]
        (n, h, w, _), c = x.shape, len(step.weight)
        d = fused_conv.first(c, h, w, **self.tiles["first"])
        tensors = self._once(step.output, lambda: (
            self._tensor(fused_conv.pack_first(step.weight, d), torch.half),
            *map(self._tensor, (step.bias, step.conf["mean"], step.conf["std"]))))
        y, kernel = self._empty(n, c, h // 2, w // 2), self.bench(fused_conv.FIRST, d)
        for i in range(n):
            kernel(x[i], y[i], *tensors)
        return y

    def pyramid(self, step, v):
        x = v[step.inputs[0]]
        n, c, h, w = x.shape
        y, deep = self._empty(n, 4 * c, h, w), 16
        kernel = self.bench(fused_conv.PYRAMID, fused_conv.constants(8, c // deep, C=c, H=h, W=w, CL=deep))
        for i in range(n):
            kernel(x[i], y[i], 4 * c // 8)
        return y

    def attention(self, step, v):
        x = v[step.inputs[0]]
        n, c, h, w = x.shape
        weight, bias = self.data[step.output]
        weight = self._once(step.output, lambda: weight.flatten(1).contiguous())
        # 스레드 하나가 채널 8개를 맡고 lines줄이 화소를 나눠 더한다. 블록 수는 L4의 연산 묶음(SM) 58개를 넘지 않게 한다.
        lines = min(8, max(1, 320 // (c // 8)))
        pixels = max(lines, -(-h * w // 58))
        parts, outs, size = -(-h * w // pixels), 8 if c <= 640 else 24, dict(C=c, H=h, W=w)
        mean = self.bench(fused_conv.MEAN, fused_conv.constants(lines * (c // 8) // 32, parts, PW=pixels, **size))
        gain = self.bench(fused_conv.GAIN, fused_conv.constants(8, -(-c // outs), NT=outs, **size))
        alpha, beta, n8 = float(step.conf["alpha"]), float(step.conf["beta"]), c * h * w // 8
        for i in range(n):
            sums, by = torch.empty(parts * c, device=self.device), torch.empty(c, device=self.device)
            mean(x[i], sums)
            gain(sums, by, weight, bias, parts, alpha, beta)
            self.kernels.launch("scale", n8, x[i], x[i], by, c // 8, n8, h * w)
        return x

    def _own(self, step, c, h, w):
        """이 합성곱에 쓸 (커널, 가중치, 편향). 표에 없는 모양이면 None이다."""
        (n, _, size, _), conf, rest = step.weight.shape, step.conf, int(len(step.inputs) == 2)
        tile = self.tiles.get(f"{step.kind} {c} {n} {h} {w} {size} {conf['stride'][0]} {rest}")
        if tile is None or conf["padding"] != (size // 2,) * 2 or conf["stride"][0] != conf["stride"][1]:
            return None
        if conf["groups"] == 1:
            d = fused_conv.direct(c, n, h, w, size, conf["stride"][0], RES=rest, ACT=self.ACTIVE[step.kind], **tile)
            source, weight = fused_conv.direct_source(d), fused_conv.pack_direct(step.weight, d)
        elif conf["groups"] == c == n and conf["stride"] == (1, 1) and (step.kind, rest) == ("conv", 0):
            d = fused_conv.thin(c, h, w, size, **tile)
            source, weight = fused_conv.THIN, fused_conv.pack_thin(step.weight)
        else:
            return None
        # 커널은 편향을 출력 채널 묶음만큼 읽는다. 모자라는 자리는 0으로 채운다.
        bias = np.pad(step.bias, (0, max(d["NT"], -(-n // 8) * 8) + 8 - n))
        return self.bench(source, d), self._tensor(weight, torch.half), self._tensor(bias)

    def _either(self, step, v, usual):
        x = v[step.inputs[0]]
        own = self._once(step.output, lambda: self._own(step, *x.shape[1:]))
        if own is None:
            return usual(step, v)
        (kernel, weight, bias), d = own, own[0].constants
        rest = v[step.inputs[1]] if len(step.inputs) == 2 else None
        n, c, h, w = len(x), d["N"], d["HO"], d["WO"]
        if d.get("KSPLIT"):
            # 입력 채널을 나눠 구한 부분합을 더해 채널마다 한 줄인 FP32로 만든다.
            parts, wide = d["C"] // d["CL"], d["NT"]
            y = torch.empty((n, c, h, w), device=self.device)
            join = self.bench(fused_conv.JOIN, fused_conv.constants(8, -(-h * w // 2), PH=2, NT=wide, HO=h * w, N=c,
                                                                    ACT=d["ACT"]))
            for i in range(n):
                sums = torch.empty(parts * h * w * wide, device=self.device)
                kernel(x[i], sums, weight, bias, None, 0, 0)
                join(sums, y[i], bias, parts)
            return y
        if d.get("TWO"):
            y, p8, o8 = torch.empty((n, c, h, w), device=self.device, memory_format=torch.channels_last), c // 8, 0
        elif step.into is None:
            y, p8, o8 = self._empty(n, c, h, w), c // 8, 0
        else:
            y, p8, o8 = self._into(step.into, step.output, v, n, h, w)
        for i in range(n):
            kernel(x[i], y[i], weight, bias, None if rest is None else rest[i], p8, o8)
        return y if step.into is None else None

    def conv(self, step, v):
        return self._either(step, v, super().conv)

    def relu(self, step, v):
        return self._either(step, v, super().relu)

    def head(self, step, v):
        return self._either(step, v, super().head)


class Boxes:
    """검출기의 상자 분기를 FP32로 계산한다. near는 사진마다 고른 한 칸만, whole은 모든 칸을 계산한다.

    한 칸의 상자는 3×3 합성곱 두 번과 1×1 합성곱 한 번을 거치므로 특징맵에서 그 칸을 둘러싼 5×5만 있으면 된다.
    """

    def __init__(self, levels, device="cuda"):
        self.names = [name for name, _ in levels]
        self.pairs = [[tuple(torch.tensor(a, device=device) for a in pair) for pair in pairs] for _, pairs in levels]
        self.reach = torch.arange(-2, 3, device=device)

    def near(self, features, cells):
        result, n = [], len(cells)
        for x, side, start, stride, pairs in zip(features, SIDES, STARTS, STRIDES, self.pairs, strict=True):
            if x is None:                                   # 계산하지 않은 레벨. cells에도 이 레벨의 칸은 없다
                result.append(torch.zeros((n, 4), device=cells.device))
                continue
            # 다른 레벨의 칸 번호도 범위 안으로 옮겨 그대로 계산하고, 맞는 레벨의 값만 마지막에 고른다.
            at = (cells - start).clamp(0, side * side - 1)
            rows, columns = (at // side)[:, None] + self.reach, (at % side)[:, None] + self.reach
            inside = (((rows >= 0) & (rows < side))[:, :, None] & ((columns >= 0) & (columns < side))[:, None])[:, None]
            where = rows.clamp(0, side - 1)[:, :, None] * side + columns.clamp(0, side - 1)[:, None]
            patch = x.flatten(2).gather(2, where.view(n, 1, 25).expand(-1, x.shape[1], -1)).float()
            # 특징맵 밖은 0으로 채우는 원래 합성곱과 같게 한다.
            patch = patch.view(n, -1, 5, 5) * inside
            first, second, last = pairs
            patch = F.silu(F.conv2d(patch, *first)) * inside[:, :, 1:4, 1:4]
            result.append(F.conv2d(F.silu(F.conv2d(patch, *second)), *last)[:, :, 0, 0].exp() * stride)
        level = (cells >= STARTS[1]).long() + (cells >= STARTS[2]).long()
        return torch.stack(result, 1).gather(1, level[:, None, None].expand(-1, 1, 4))[:, 0]

    def whole(self, features):
        result = []
        for x, stride, (first, second, last) in zip(features, STRIDES, self.pairs, strict=True):
            x = F.silu(F.conv2d(x.float(), *first, padding=1))
            x = F.silu(F.conv2d(x, *second, padding=1))
            result.append((F.conv2d(x, *last).exp() * stride).flatten(2))
        return torch.cat(result, 2)


class Tail:
    """관절 모델의 뒤쪽을 FP32로 실행한다. 두 특징맵을 받아 관절마다 x·y·z 축의 점수를 낸다."""

    def __init__(self, graph, device="cuda"):
        needed = set()

        def visit(name):
            node = graph.nodes.get(name)
            if name in fused_graph.MAPS or node is None or node.output[0] in needed:
                return
            needed.add(node.output[0])
            for source in node.input[:1] if node.op_type == "Reshape" else node.input:
                visit(source)

        for name in "xyz":
            visit(name)
        self.steps, self.device = [], device
        for name in sorted(needed, key=graph.order.__getitem__):
            node = graph.nodes[name]
            self.steps.append((self._function(graph, node), list(node.output)))

    def _function(self, graph, node):
        a, op = fused_graph._attributes(node), node.op_type
        fixed = {k: torch.tensor(graph.const[k], device=self.device) for k in node.input
                 if k in graph.const and graph.const[k].dtype == np.float32}
        read = [(lambda v, k=k: fixed[k]) if k in fixed else (lambda v, k=k: v[k]) for k in node.input if k]
        integers = [graph.const[k].reshape(-1).tolist() for k in node.input[1:]
                    if k in graph.const and graph.const[k].dtype == np.int64]
        if op == "Reshape":
            # (사진, 관절, 세로, 가로)를 (사진, 관절, 나머지)로 편다.
            shape = graph.nodes[node.input[1]]
            if shape.op_type != "Concat" or graph.const[shape.input[1]].tolist() != [-1]:
                raise ValueError("관절 특징을 펴는 방법이 다릅니다.")
            return lambda v: read[0](v).flatten(2)
        if op == "ReduceL2" and (a["axes"], a["keepdims"]) == ([-1], 1):
            return lambda v: read[0](v).norm(dim=-1, keepdim=True)
        if op == "Clip" and len(read) == 2:
            return lambda v: torch.maximum(read[0](v), read[1](v))
        if op == "Concat" and a["axis"] == 2:
            return lambda v: torch.cat([r(v) for r in read], 2)
        if op == "Split" and a["axis"] == 2:
            return lambda v: read[0](v).split(integers[0], 2)
        if op == "Unsqueeze":
            return lambda v: read[0](v).unsqueeze(integers[0][0])
        if op == "Squeeze":
            return lambda v: read[0](v).squeeze(integers[0][0])
        if op == "Transpose" and a["perm"] == [0, 2, 1]:
            return lambda v: read[0](v).transpose(1, 2)
        if op in ("Sigmoid", "Relu"):
            return lambda v, f=getattr(torch, op.lower()): f(read[0](v))
        if op in ("Mul", "Add", "Div", "MatMul"):
            f = dict(Mul=torch.mul, Add=torch.add, Div=torch.div, MatMul=torch.matmul)[op]
            return lambda v: f(read[0](v), read[1](v))
        raise ValueError(f"알 수 없는 연산입니다. {op} {node.output[0]}")

    def __call__(self, maps):
        v = {name: value.float() for name, value in maps.items()}
        for function, outputs in self.steps:
            made = function(v)
            v.update(zip(outputs, made if isinstance(made, tuple) else (made,), strict=True))
        return tuple(v[name] for name in "xyz")


def summarize(scores, features, boxes):
    """사진마다 [1·2위 칸, 후보 수, 1·2위 점수(로짓), 최고점 칸에서 네 변까지의 거리]를 한 줄로 만든다.

    값의 뜻과 순서는 ort_fastpath.summary와 같고, 상자 거리만 전체 대신 한 칸을 계산한다. scores와 features의 첫
    레벨이 None이면 나머지 레벨만 본다.
    """
    start = STARTS[int(scores[0] is None)]
    scores = [s for s in scores if s is not None]
    top, cells = torch.cat([s[:, 0].flatten(1) for s in scores], 1).topk(2, dim=1)
    cells = cells + start
    cutoff = torch.minimum(top[:, 0] - 1, top[:, 1]).clamp(-1, 8)[:, None, None, None]
    count = sum((s >= cutoff).sum(dim=(1, 2, 3), dtype=torch.int32) for s in scores)
    bounds = torch.stack([b for s in scores for b in torch.aminmax(s.flatten(1), dim=1)])
    count = torch.where(torch.isfinite(bounds).all(0), count, -1)
    edges = boxes.near(features, cells[:, 0])
    return torch.cat((cells.float(), count[:, None].float(), top, edges), 1)


def locate(axes):
    """관절마다 x·y·z 축의 최고점 칸. 2D 점수가 0 이하이면 -1이고, 사진의 점수에 비유한 값이 있으면 전부 NaN이다."""
    best, cells = zip(*(a.max(2) for a in axes))
    valid = (best[0] > 0) & (best[1] > 0)
    cells = torch.where(valid[..., None], torch.stack(cells, 2).float(), -1.)
    finite = torch.isfinite(torch.stack([b for a in axes for b in torch.aminmax(a.flatten(1), dim=1)])).all(0)
    return torch.where(finite[:, None, None], cells, torch.nan)


class Hurried:
    """사진 한 장의 검출을 둘로 나눈다. first에서 큰 사람이 분명하면(SURE) rest는 하지 않아도 된다.

    rest는 작은 사람을 찾는 보폭 8의 출력부다. 칸이 가장 많아 검출 시간의 8%쯤을 쓴다. found는 fused_heads.Found다.
    """

    def __init__(self, find, names, found):
        self.find, self.found, self.held = find, found, None
        self.values = [[find.final[k] for k in part] for part in (fused_graph.SCORES, names)]
        self.sooner, self.later = fused_graph.part(find.steps, [k for part in self.values for k in part[1:]])
        self.kept = {k for part in self.values for k in part[1:]}
        self.kept |= {k for s in self.later for k in s.inputs} - {s.output for s in self.later}

    def first(self, pixels):
        """보폭 16과 32만 본 summarize의 한 줄 뒤에 보폭 32의 가장 높은 사람 점수를 붙인다."""
        self.held = self.find.run(self.sooner, {"pixels": pixels}, {k: k for k in self.kept})
        return self.found(*([None, *(self.held[k] for k in part[1:])] for part in self.values)),

    def rest(self):
        """바로 앞 first에서 이어 계산해 모든 레벨을 본 한 줄을 만든다."""
        made = self.find.run(self.later, self.held, {part[0]: part[0] for part in self.values})
        return self.found(*([made[part[0]], *(self.held[k] for k in part[1:])] for part in self.values)),


class Recorded:
    """계산 하나를 CUDA 그래프로 기록해 두고 되풀이한다. 한 번에 한 작업자만 쓴다.

    forward는 사진 size장을 받는다. size가 0이면 받는 것 없이 앞 그래프가 GPU에 남긴 값에서 이어 계산한다.
    그래프는 GPU 주소만 기억한다. forward가 가중치와 커널을 붙잡고 있으므로 이 객체가 그것을 계속 들고 있는다.
    """

    def __init__(self, shape, size, forward):
        self.forward = forward
        self.pixels = torch.zeros((size, *shape), dtype=torch.uint8, device="cuda")
        sample = torch.randint(0, 256, self.pixels.shape, dtype=torch.uint8, device="cuda",
                               generator=torch.Generator("cuda").manual_seed(size))
        inputs = (self.pixels,) if size else ()
        self.pixels.copy_(sample)
        for _ in range(3):
            # 처음 몇 번은 합성곱 방식을 고르고 메모리를 확보한다.
            expected = [t.clone() for t in forward(*inputs)]
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.outputs = forward(*inputs)
        self.pixels.zero_()
        self.pixels.copy_(sample)
        self.graph.replay()
        if not all(torch.equal(torch.nan_to_num(a), torch.nan_to_num(b))
                   for a, b in zip(self.outputs, expected, strict=True)):
            raise RuntimeError("기록한 그래프의 결과가 바로 계산한 결과와 다릅니다.")

    def __call__(self, hosts=()):
        for slot, host in zip(self.pixels, hosts, strict=True):
            slot.copy_(host, non_blocking=True)
        return self.replay()

    def replay(self):
        """입력을 이미 pixels에 넣었을 때 부른다."""
        self.graph.replay()
        return self.outputs


class Receiver:
    """GPU 결과를 고정 메모리로 받는다. .cpu()로 받으면 기다리는 동안 다른 스레드의 GPU 전송까지 막힌다(L4 실측 8ms)."""

    def __init__(self, maximum, *shape):
        self.host = torch.empty((maximum, *shape), dtype=torch.float32, pin_memory=True)
        self.done = torch.cuda.Event(blocking=True)

    def __call__(self, value):
        part = self.host[:len(value)]
        part.copy_(value, non_blocking=True)
        self.done.record()
        self.done.synchronize()
        return part.numpy().copy()


class Lane:
    """검출 하나가 결과를 받고 사람을 잘라낼 때까지 혼자 쓰는 것. 크기별로 기록한 그래프와 그 뒤를 잇는 그래프, 받을 자리다."""

    def __init__(self, graphs, later=None, maximum=1):
        self.graphs, self.later, self.pixels = graphs, later, None
        self.rows = torch.empty((maximum, 10), pin_memory=True)
        # done은 요약이 호스트에 왔다는 표시, free는 잘라내기가 이 자리의 검출 입력을 다 읽었다는 표시다.
        self.done, self.free = torch.cuda.Event(blocking=True), torch.cuda.Event()


class Ticket:
    """이어 올린 관절 계산 하나의 결과를 받을 고정 메모리. 받지 않고 버려도 된다."""

    def __init__(self, size, judged):
        self.cells = torch.empty((size, JOINTS, 3), pin_memory=True)
        self.signals = torch.empty((size, JOINTS, 3, 3), pin_memory=True) if judged else None
        self.done = torch.cuda.Event(blocking=True)


class Engine:
    """서비스가 쓰는 계산을 묶는다. 입력은 고정 메모리의 텐서다.

    검출 작업자는 detected로 검출하고 follow로 관절 계산까지 올린다. 관절 작업자는 settle로 결과를 받고, exact_로 시작하는
    FP32 계산을 한다. 검출 작업자를 둘 두면 하나가 앞 검출을 기다리는 동안 다른 하나가 다음 검출을 올려 두어 GPU의 검출
    흐름이 비지 않는다. 그러려고 혼잡할 때 쓰는 그래프는 두 벌(Lane)이고, 나머지 크기는 한 벌이라 차례로 쓴다.
    """

    def __init__(self, detector, pose, maximum=4):
        det, joint = fused_graph.Graph(detector.graph), fused_graph.Graph(pose.graph)
        self._bench, tail = fused_kernels.Bench(), Tail(joint)
        kernels = fused_kernels.Kernels(self._bench)
        plans, levels = _plans(det, joint)
        self.boxes = Boxes(levels)
        find, trace = (Quick(*plan, kernels, self._bench) for plan in plans)
        exact_find, exact_trace = (Full(*plan, kernels) for plan in plans)
        found, posed = fused_heads.Found(levels, self._bench), fused_heads.Posed(joint, self._bench)
        self._crop = self._bench(fused_heads.CROP, fused_heads.CROPPED)
        sizes = range(1, maximum + 1)
        # GPU 호출이 한 번이라도 실패하면 이 프로세스의 CUDA 상태를 더 믿을 수 없다. 서버가 보고 프로세스를 끝낸다.
        self.failed = False
        self._first, self._second = torch.cuda.Stream(), torch.cuda.Stream(priority=-1)
        # 스트림마다 계산을 올리는 순서를 지킨다. 한 그래프의 입력을 쓰고 돌리고 결과를 복사하는 사이에 다른 계산이 끼면 안 된다.
        self._order, self._after = threading.Lock(), threading.Lock()
        # benchmark는 cuDNN이 이 GPU에서 가장 빠른 방식을 재서 고르게 한다. FP32를 TF32로 낮춰 계산하는 것은 막는다.
        with torch.inference_mode(), torch.backends.cudnn.flags(enabled=True, benchmark=True, deterministic=False,
                                                                 allow_tf32=False):
            # PyTorch는 cuBLAS 작업 공간을 기록한 그래프끼리 나눠 쓰게 한다. 동시에 도는 그래프가 모두 행렬 곱을 쓰면 서로의
            # 값을 덮을 수 있다. 행렬 곱은 FP32 그래프에만 있고, 이것은 모두 두 번째 스트림에서 차례로 돈다.
            self._quick, self._whole = queue.SimpleQueue(), queue.SimpleQueue()
            for _ in range(2):
                hurried = Hurried(find, self.boxes.names, found)
                first = Recorded(DETECTOR, 1, hurried.first)
                self._quick.put(Lane({1: first}, Recorded(DETECTOR, 0, hurried.rest)))
            detect = lambda x: (found(*_levels(find(x), self.boxes.names)),)
            self._whole.put(Lane({n: Recorded(DETECTOR, n, detect) for n in sizes}, maximum=maximum))
            self._joints = {n: Recorded(POSE, n, lambda x: posed(trace(x), True)) for n in sizes}
            self._plain = Recorded(POSE, 1, lambda x: posed(trace(x), False))
            self._exact_detect = Recorded(DETECTOR, 1, lambda x: self._found(exact_find(x)))
            self._exact_joints = Recorded(POSE, 1, lambda x: (locate(tail(exact_trace(x))),))
        self._row, self._cells = Receiver(1, 9), Receiver(1, JOINTS, 3)
        self._dense = Receiver(1, 84, STARTS[-1] + SIDES[-1] ** 2)

    def _found(self, out):
        scores, features = _levels(out, self.boxes.names)
        return summarize(scores, features, self.boxes), *scores, *features

    @contextmanager
    def _on(self, stream):
        try:
            with torch.inference_mode(), torch.cuda.stream(stream):
                yield
        except BaseException:
            self.failed = True
            raise

    @contextmanager
    def detected(self, hosts, hurried=False):
        """사진마다 summarize의 한 줄과, 블록을 벗어날 때까지 검출 입력을 지켜 주는 자리를 준다. follow는 그 안에서 부른다.

        hurried이고 한 장이면 보폭 8의 출력부는 필요할 때만 계산한다.
        """
        home = self._quick if hurried and len(hosts) == 1 else self._whole
        lane = home.get()
        try:
            yield self._detect(lane, hosts), lane
        finally:
            home.put(lane)

    def _detect(self, lane, hosts):
        n, graph = len(hosts), lane.graphs[len(hosts)]
        with self._on(self._first), self._order:
            lane.free.wait()
            lane.rows[:n].copy_(graph(hosts)[0], non_blocking=True)
            lane.done.record()
        lane.pixels = graph.pixels
        # GPU 오류는 끝나기를 기다릴 때 드러나기도 한다. 그때도 _on이 엔진을 고장으로 표시해야 프로세스가 교체된다.
        with self._on(self._first):
            lane.done.synchronize()
        if lane.later is not None and not lane.rows[0, 9] >= SURE:
            # 첫 스트림에는 다음 검출이 이미 올라가 있을 수 있으므로 두 번째 스트림에서 이어 계산한다. 앞 단계의 값은 이
            # 자리의 그래프에 남아 있다.
            with self._on(self._second), self._after:
                lane.rows.copy_(lane.later()[0], non_blocking=True)
                lane.done.record()
            with self._on(self._second):
                lane.done.synchronize()
        return lane.rows[:n, :9].numpy().copy()

    def follow(self, lane, cuts, judged):
        """검출이 끝난 사진에서 사람을 잘라 관절 계산까지 올리고, settle에 줄 표를 돌려준다. 끝나기를 기다리지 않는다.

        cuts는 사진마다 (검출 입력에서의 번호, 원본을 담은 고정 메모리, 너비, 높이, 사진 → 관절 입력의 아핀 변환)이다. 검출
        입력에 원본이 그대로 들어 있으면 원본 자리는 None이다.
        """
        n, ticket = len(cuts), Ticket(len(cuts), judged)
        graph = self._joints[n] if judged or n > 1 else self._plain
        with self._on(self._second), self._after:
            for (at, source, width, height, matrix), slot in zip(cuts, graph.pixels, strict=True):
                image = lane.pixels[at]
                if source is not None:
                    image = torch.empty_like(source, device="cuda")
                    image[:height].copy_(source[:height], non_blocking=True)
                self._crop(image, width, height, 3 * image.shape[1], *fused_heads.backward(matrix), slot)
            lane.free.record()
            cells, *signals = graph.replay()
            ticket.cells.copy_(cells, non_blocking=True)
            if judged:
                ticket.signals.copy_(signals[0], non_blocking=True)
            ticket.done.record()
        return ticket

    def settle(self, ticket):
        """사진마다 관절의 칸(locate)과, judged였으면 답이 흔들릴 확률을 구할 값(joint_stability.candidates)."""
        with self._on(self._second):
            ticket.done.synchronize()
        return ticket.cells.numpy(), None if ticket.signals is None else ticket.signals.numpy()

    def exact_detect(self, host):
        with self._on(self._second):
            return self._row(self._exact_detect([host])[0])[0]

    def exact_dense(self):
        """바로 앞 exact_detect가 본 사진의 모든 칸 점수(80)와 상자 거리(4)."""
        with self._on(self._second):
            _, *rest = self._exact_detect.outputs
            scores = torch.cat([s.flatten(2) for s in rest[:3]], 2)
            return self._dense(torch.cat((scores, self.boxes.whole(rest[3:])), 1))[0]

    def exact_joints(self, host):
        with self._on(self._second):
            return self._cells(self._exact_joints([host])[0])[0]


def _plans(det, joint):
    """두 모델의 (단계 목록, 출력 이름)과 검출기의 상자 분기."""
    levels = fused_graph.branch(det)
    return (fused_graph.lower(det, [*fused_graph.SCORES, *(name for name, _ in levels)]),
            fused_graph.lower(joint, fused_graph.MAPS)), levels


def _levels(out, names):
    return [out[k] for k in fused_graph.SCORES], [out[k] for k in names]


def wanted(detector, pose):
    """Engine이 쓰는 모든 커널의 (소스, 상수) 목록. 이미지를 만들 때 미리 컴파일하려고 GPU 없이 모양만 따라간다."""
    det, joint = fused_graph.Graph(detector.graph), fused_graph.Graph(pose.graph)
    plans, levels = _plans(det, joint)
    bench, names = fused_kernels.Wanted(), [name for name, _ in levels]
    find, trace = (Quick(*plan, bench, bench, device="meta") for plan in plans)
    pixels = (torch.empty((1, *shape), dtype=torch.uint8, device="meta") for shape in (DETECTOR, POSE))
    fused_heads.Found(levels, bench, "meta")(*_levels(find(next(pixels)), names))
    fused_heads.Posed(joint, bench, "meta")(trace(next(pixels)), True)
    bench(fused_heads.CROP, fused_heads.CROPPED)
    return [(fused_kernels.SOURCE, {}), *bench.kernels]
