"""단계 목록과 실행기의 계산을 CPU에서 원본 ONNX의 결과와 대조한다.

fused_kernels.SOURCE 가운데 FP32인 커널은 소스를 CPU용으로 컴파일해 그대로 돌리고, FP16인 것은 같은 색인 식을 쓰는 흉내로
바꾼다. 텐서 코어 커널(fused_conv, fused_heads)은 가중치를 커널이 읽는 순서대로 되풀어 같은 계산을 하는 흉내로 바꾼다. 층마다
고른 타일, 가중치 배치, 상수, 쓸 자리는 여기서 확인되고, 커널 본문은 L4에서만 확인할 수 있다.
"""
import ctypes
import dataclasses
import functools
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager, nullcontext
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


HERE = Path(__file__).resolve().parent
AVAILABLE = all(find_spec(key) is not None for key in ("numpy", "torch", "onnx", "onnxruntime", "cv2"))
if AVAILABLE:
    sys.path.insert(0, str(HERE))
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from onnx import TensorProto, helper, numpy_helper
    import fused_conv
    import fused_engine as engine
    import fused_graph
    import fused_heads
    import fused_kernels
    import joint_stability
    import ort_fastpath
MODELS = HERE / "results/onnx-compact"


@functools.lru_cache
def compiled():
    """fused_kernels.SOURCE를 CPU용 C++로 컴파일한다. GPU 전용 명령(asm)은 비우므로 FP32 커널만 쓸 수 있다."""
    text = """
#include <math.h>
#define asm(...)
#define __device__
#define __global__
#define __forceinline__ inline
struct uint4 { unsigned int x, y, z, w; };
static uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) { return {x, y, z, w}; }
static struct { int x; } blockIdx, threadIdx, blockDim = {256};
""" + fused_kernels.SOURCE
    for name, args in re.findall(r'extern "C" __global__ void (\w+)\(([^)]*)\)', fused_kernels.SOURCE):
        passed = ", ".join(a.split()[-1].lstrip("*") for a in args.split(","))
        text += (f'extern "C" void all_{name}(int count, {args}) {{ for (blockIdx.x = 0; blockIdx.x * 256 < count; '
                 f'blockIdx.x++) for (threadIdx.x = 0; threadIdx.x < 256; threadIdx.x++) {name}({passed}); }}\n')
    with tempfile.TemporaryDirectory() as folder:
        source, library = Path(folder) / "kernels.cpp", Path(folder) / "kernels.so"
        source.write_text(text)
        subprocess.run(["c++", "-std=c++17", "-O2", "-w", "-shared", "-fPIC", "-o", str(library), str(source)],
                       check=True, timeout=60)
        return ctypes.CDLL(str(library))


class Kernels:
    """fused_kernels.Kernels의 CPU 흉내. 자리를 벗어나거나 원소 수가 다르면 바로 실패한다."""

    def __init__(self):
        self.used = []

    def launch(self, name, count, *args):
        self.used.append(name)
        if name[:-1] in ("split", "join"):
            m, (c, h, w, th, tw, n) = int(name[-1]), args[-6:]
            made, plain = (args[1], args[0]) if name[:-1] == "split" else (args[0], args[1])
            assert n == count == c * th * tw and made.numel() == (m + 2) ** 2 * n and plain.numel() == c * h * w
            assert (th - 1) * m < h <= th * m and (tw - 1) * m < w <= tw * m
            values = [ctypes.c_void_p(a.data_ptr() if isinstance(a, torch.Tensor) else a) if a is None
                      or isinstance(a, torch.Tensor) else ctypes.c_int(a) for a in args]
            getattr(compiled(), "all_" + name)(ctypes.c_int(count), *values)
            return
        flat = lambda t: t.movedim(-3, -1).reshape(-1, 8)                         # 배치이거나 사진 한 장이다
        if name == "prepare":
            x, y, mean, std, n = args
            assert n == count == x.numel() == y.numel()
            c = torch.arange(n) % 3
            y.permute(0, 2, 3, 1).reshape(-1)[:] = (x.reshape(-1).float() - mean[c]) / std[c]
            return
        x, y, i = flat(args[0]), flat(args[1]), torch.arange(count)
        if name == "scale":
            by, c8, n8, area = args[2:]
            assert n8 == count == len(x)
            y[:] = x * by.view(-1, 8)[(i // (c8 * area)) * c8 + i % c8]
            return
        if name == "act":
            bias, rest, c8, n8, p8, o8 = args[2:]
        elif name == "copy":
            c8, n8, p8, o8 = args[2:]
        else:
            c8, n8, p8, o8, w = args[2:]
        assert n8 == count
        place = (i // c8) * p8 + o8 + i % c8
        assert int(place.max()) < len(y)
        if name == "twice":
            pixel = i // c8
            row = pixel // (2 * w)
            y[place] = x[((row // 2) * w + (pixel - row * 2 * w) // 2) * c8 + i % c8]
            return
        assert n8 == len(x)
        if name == "act":
            x = torch.nn.functional.silu(x + bias.view(-1, 8)[i % c8])
            x = x if rest is None else x + flat(rest)
        y[place] = x.to(y.dtype)


class Bench:
    """fused_kernels.Bench의 CPU 흉내. 커널마다 받은 버퍼를 커널이 읽는 순서로 되풀어 torch의 FP32로 같은 계산을 한다."""
    NAMES = {id(getattr(module, name)): name.lower() for module, names in (
        (fused_conv, ("THIN", "JOIN", "FIRST", "PYRAMID", "MEAN", "GAIN")),
        (fused_heads, ("TOP", "COUNT", "NEAR1", "NEAR2", "NEAR3", "EVEN", "ATTEND", "LOCATE"))) for name in names
    } if AVAILABLE else {}

    def __init__(self):
        self.used = []

    def __call__(self, source, constants):
        name = self.NAMES.get(id(source), "direct")
        assert name != "direct" or source == fused_conv.direct_source(constants)

        def run(*args, blocks=None):
            for value in args:
                # 커널은 주소로 읽는다. 텐서의 모양이 맞아도 메모리에 놓인 순서가 다르면 다른 값을 읽는다.
                assert not isinstance(value, torch.Tensor) or value.is_contiguous() or value.dim() == 3, name
            self.used.append((name, constants))
            getattr(self, name)(SimpleNamespace(**{"ACT": 1, "TWO": 0, "SLIM": 0, "KSPLIT": 0, **constants}), *args)
        run.constants = constants
        return run

    @staticmethod
    def flat(image, channels):
        """채널이 마지막인 특징맵 한 장의 메모리를 [화소][채널]로 본다."""
        image = image.permute(1, 2, 0) if image.dim() == 3 else image
        assert image.is_contiguous(), "채널이 마지막이 아닌 특징맵이다."
        return image.reshape(-1, channels)

    @staticmethod
    def lanes(d, weight, chunks, pairs):
        """가중치 버퍼를 [출력 채널][채널 묶음][걸음 쌍][쌍 안의 순서 2][16]으로 되푼다. 레인 하나가 uint4(FP16 8개)를 읽는다."""
        groups = -(-d.N // d.NT) * d.WN
        w = weight[:groups * chunks * pairs * d.NB * 32 * 8].float().view(groups, chunks, pairs, d.NB, 8, 4, 2, 2, 2)
        # 순서는 레인(출력 채널 8, 입력 채널 쌍 4), 걸음 2, 앞뒤 절반 2, 이웃한 채널 2이다.
        w = w.permute(0, 3, 4, 1, 2, 6, 7, 5, 8)
        return w.reshape(groups * d.NB * 8, chunks, pairs, 2, 16)

    def weights(self, d, weight):
        row = -(-d.R * d.CL // 16)
        steps, chunks = d.R * row, d.C // d.CL
        w = self.lanes(d, weight, chunks, steps if d.TWO else -(-steps // 2))
        w = (w[:, :, :, 0] + w[:, :, :, 1] if d.TWO else w.flatten(2, 3)[:, :, :steps]).reshape(-1, chunks, d.R, row * 16)
        assert not w[..., d.R * d.CL:].any() and not w[d.N:].any()
        w = w[:d.N, :, :, :d.R * d.CL].reshape(d.N, chunks, d.R, d.R, d.CL)
        return w.permute(0, 1, 4, 2, 3).reshape(d.N, d.C, d.R, d.R)

    @staticmethod
    def planes(d, x):
        """화소마다 채널이 이어진 특징맵 한 장을 torch의 [1][채널][세로][가로]로."""
        return x.view(1, d.H, d.W, d.C).permute(0, 3, 1, 2).float()

    ACTIVE = {0: lambda x: x, 1: lambda x: torch.nn.functional.silu(x), 2: lambda x: x.relu()}

    def write(self, d, out, y, p8, o8):
        assert out.shape == (d.HO * d.WO, d.N) and (o8 * 8 + d.N) <= p8 * 8
        self.flat(y, p8 * 8)[:, o8 * 8:o8 * 8 + d.N] = out.to(y.dtype)

    def direct(self, d, x, y, weight, bias, rest, p8, o8):
        x, w, conv = self.planes(d, self.flat(x, d.C)), self.weights(d, weight), torch.nn.functional.conv2d
        assert d.BLOCKS == -(-d.HO // d.PH) * -(-d.WO // d.PW) * -(-d.N // d.NT) * (d.C // d.CL if d.KSPLIT else 1)
        assert d.WP * d.MB * 16 >= d.PH * d.PW and len(bias) >= d.N
        if d.KSPLIT:
            y = y.view(d.C // d.CL, d.HO * d.WO, d.NT)
            for part in range(d.C // d.CL):
                at = slice(part * d.CL, part * d.CL + d.CL)
                y[part, :, :d.N] = conv(x[:, at], w[:, at], stride=d.S, padding=d.PAD)[0].flatten(1).T
            return
        out = conv(x, w, stride=d.S, padding=d.PAD)[0].flatten(1).T
        rest = None if rest is None else self.flat(rest, d.N).float()
        out = self.ACTIVE[d.ACT](out + (bias[:d.N] * rest if d.RES == 2 else bias[:d.N]))
        assert (rest is not None) == bool(d.RES) and y.dtype == (torch.float32 if d.TWO and not d.SLIM else torch.half)
        self.write(d, out + rest if d.RES == 1 else out, y, p8, o8)

    def thin(self, d, x, y, weight, bias, rest, p8, o8):
        w = weight.view(d.R, d.R, d.C).permute(2, 0, 1)[:, None].float()
        out = torch.nn.functional.conv2d(self.planes(d, self.flat(x, d.C)), w, bias[:d.C], padding=d.R // 2, groups=d.C)[0]
        self.write(d, torch.nn.functional.silu(out).flatten(1).T, y, p8, o8)

    def join(self, d, sums, y, bias, parts):
        out = sums.view(parts, d.HO, d.NT).sum(0)[:, :d.N] + bias[:d.N]
        assert y.is_contiguous()
        y.view(d.N, d.HO)[:] = self.ACTIVE[d.ACT](out).T

    def first(self, d, x, y, weight, bias, mean, std):
        assert x.shape == (d.H, d.W, 3) and x.is_contiguous()
        x = ((x.float() - mean) / std).permute(2, 0, 1)[None]
        w = self.lanes(d, weight, 1, 1).reshape(d.N, 32)
        assert not w[:, 27:].any()
        out = torch.nn.functional.conv2d(x, w[:, :27].reshape(d.N, 3, 3, 3).permute(0, 3, 1, 2), bias[:d.N], 2, 1)[0]
        self.write(d, torch.nn.functional.silu(out).flatten(1).T, y, d.N // 8, 0)

    def pyramid(self, d, x, y, p8):
        x, y = self.planes(d, self.flat(x, d.C)), self.flat(y, p8 * 8)
        for k in range(4):
            y[:, k * d.C:(k + 1) * d.C] = x[0].flatten(1).T.to(y.dtype)
            x = torch.nn.functional.max_pool2d(x, 5, 1, 2)

    def mean(self, d, x, sums):
        x, sums = self.flat(x, d.C).float(), sums.view(d.BLOCKS, d.C)
        for block in range(d.BLOCKS):
            sums[block] = x[block * d.PW:(block + 1) * d.PW].sum(0)

    def gain(self, d, sums, by, weight, bias, parts, alpha, beta):
        mean = sums.view(parts, d.C).sum(0) / (d.H * d.W)
        by[:] = ((weight.view(d.C, d.C) @ mean + bias) * alpha + beta).clamp(0, 1)

    # 검출 요약. TOP과 COUNT가 만들 값은 칸마다 나눠 모으는 순서만 다르므로 한 번에 구한다.
    def top(self, d, s0, s1, s2, tally, start):
        scores = torch.cat([self.flat(s, 80)[:, 0] for s in (s0, s1, s2) if s is not None])
        assert start == (6400 if s0 is None else 0) and len(scores) == 8400 - start
        order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
        self.best = [(start + i, float(scores[i])) for i in order[:2]] + [(0, float(self.flat(s2, 80)[:, 0].max()))]

    def count(self, d, s0, s1, s2, tally, row, start):
        (one, first), (two, second), (_, big) = self.best
        every = torch.cat([self.flat(s, 80) for s in (s0, s1, s2) if s is not None])
        tally[3] = -1 if not every.isfinite().all() else (every >= min(max(min(first - 1, second), -1), 8)).sum()
        row[0], row[1], row[3], row[4], row[9] = one, two, first, second, big

    def near1(self, d, f0, f1, f2, weight, row, sums):
        cell = int(row[0])
        level = (cell >= 6400) + (cell >= 8000)
        side, (y, x) = 80 >> level, divmod(cell - engine.STARTS[level], 80 >> level)
        f = self.flat((f0, f1, f2)[level], 320).float().view(side, side, 320)
        patch = torch.zeros(5, 5, 320)
        for a in range(5):
            for b in range(5):
                if 0 <= y + a - 2 < side and 0 <= x + b - 2 < side:
                    patch[a, b] = f[y + a - 2, x + b - 2]
        self.spot = level, side, y, x
        # 부분합은 [창의 칸 9 × 입력 채널 묶음 5][가운데 3×3의 자리 9][출력 채널]이다.
        w, sums = weight.view(3, 3, 3, 320, 320)[level], sums.view(9, 5, 9, 320)
        for k in range(9):
            for part in range(5):
                at = slice(part * 64, part * 64 + 64)
                near = patch[k // 3:k // 3 + 3, k % 3:k % 3 + 3, at].reshape(9, 64)
                sums[k, part] = near @ w[k // 3, k % 3, at]

    def near2(self, d, sums, bias, weight, row, following):
        level, side, y, x = self.spot
        patch = torch.nn.functional.silu(sums.view(45, 9, 320).sum(0) + bias.view(3, 320)[level])
        inside = [0 <= y + p // 3 - 1 < side and 0 <= x + p % 3 - 1 < side for p in range(9)]
        w, following = weight.view(3, 9, 320, 320)[level], following.view(9, 5, 320)
        for p in range(9):
            for part in range(5):
                at = slice(part * 64, part * 64 + 64)
                following[p, part] = inside[p] * patch[p, at] @ w[p, at]

    def near3(self, d, following, bias, weight, shift, row, tally):
        level = self.spot[0]
        x = torch.nn.functional.silu(following.view(45, 320).sum(0) + bias.view(3, 320)[level])
        row[5:9] = (weight.view(3, 4, 320)[level] @ x + shift.view(3, 4)[level]).exp() * (8 << level)
        row[2] = int(tally[3])

    # 관절 모델의 뒤쪽
    def even(self, d, x, y, unit, gain):
        x, y = x.view(133, d.C), y.view(133, d.WIDE)
        y[:] = 0
        y[:, :d.C] = (x * gain / (x.norm(dim=1, keepdim=True) * unit).clamp(min=1e-5)).half()

    def attend(self, d, z, y, gamma, shift, over):
        z = z.view(133, 1152)
        q, k = (z[:, 1024:] * gamma.view(2, 128)[i] + shift.view(2, 128)[i] for i in (0, 1))
        y.view(133, 512)[:] = (((q @ k.T).clamp(min=0) * over) ** 2 @ z[:, 512:1024] * z[:, :512]).half()

    def locate(self, d, axes, cells, signals):
        axes = [a.contiguous() for a in axes.view(1, 133, 1920).split(fused_heads.AXES, 2)]
        cells[:] = engine.locate(axes)[0]
        if signals is not None:
            assert d.FAR == joint_stability.FAR
            signals[:] = joint_stability.candidates(torch, axes)[0]


def small(change=None):
    """검출기와 관절 모델에 나오는 꼴을 모두 담은 작은 그래프."""
    rng, nodes, const = np.random.default_rng(1), [], []

    def value(name, array):
        const.append(numpy_helper.from_array(np.asarray(array), name))
        return name

    def node(op, inputs, output, **attributes):
        nodes.append(helper.make_node(op, inputs, [output], name=output, **attributes))
        return output

    def conv(source, name, inside, outside, size=3, stride=1, group=1):
        weight = rng.normal(0, 1, (outside, inside // group, size, size)) / (inside // group * size * size) ** .5
        return node("Conv", [source, value(name + ".w", weight.astype(np.float32)),
                             value(name + ".b", rng.normal(0, .3, outside).astype(np.float32))], name,
                    kernel_shape=[size, size], strides=[stride, stride], pads=[size // 2] * 4, dilations=[1, 1], group=group)

    def silu(name):
        return node("Mul", [name, node("Sigmoid", [name], name + ".s")], name + ".a")

    x = node("Cast", [node("Transpose", ["pixels"], "t", perm=[0, 3, 1, 2])], "f", to=TensorProto.FLOAT)
    x = node("Sub", [x, value("mean", np.float32([103, 116, 123]).reshape(1, 3, 1, 1))], "m")
    x = node("Div", [x, value("std", np.float32([57, 58, 59]).reshape(1, 3, 1, 1))], "n")
    a = silu(conv(x, "a", 3, 16, stride=2))
    b = node("Add", [silu(conv(a, "b", 16, 16)), a], "b.r")                     # 잔차
    c = silu(conv(b, "c", 16, 16, size=5, group=16))                            # 채널마다 따로 하는 합성곱
    d = node("Concat", [b, c], "d", axis=1)
    pooled = conv(node("GlobalAveragePool", [d], "e.p"), "e.c", 32, 32, size=1)
    d = node("Mul", [d, node("HardSigmoid", [pooled], "e.h", alpha=1 / 6, beta=.5)], "e")     # 채널 주의
    f = silu(conv(d, "g", 32, 32, stride=2))
    pools = [node("MaxPool", [f], f"p{k}", kernel_shape=[k, k], strides=[1, 1], pads=[k // 2] * 4) for k in (5, 9, 13)]
    h = silu(conv(node("Concat", [f, *pools], "h.i", axis=1), "h", 128, 32, size=1))
    up = node("Resize", [h, "", value("scales", np.float32([1, 1, 2, 2]))], "u", mode="nearest", nearest_mode="floor",
              coordinate_transformation_mode="asymmetric")
    side = silu(conv(d, "i", 32, 8, size=1))
    j = silu(conv(node("Concat", [up, side, c], "j.i", axis=1), "j", 56, 32))
    k = node("DepthToSpace", [j], "k", mode="CRD", blocksize=2)
    out1 = conv(k, "one", 8, 8, size=1)
    out2 = node("Relu", [conv(j, "r", 32, 7, size=7)], "two")
    if change:
        change(nodes)
    graph = helper.make_graph(nodes, "small", [helper.make_tensor_value_info("pixels", TensorProto.UINT8, ["n", "h", "w", 3])],
                              [helper.make_tensor_value_info(o, TensorProto.FLOAT, None) for o in (out1, out2, j)], const)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    return model


def run(model, names, pixels):
    copy = onnx.ModelProto()
    copy.CopyFrom(model)
    del copy.graph.output[:]
    copy.graph.output.extend(helper.make_tensor_value_info(n, TensorProto.FLOAT, None) for n in names)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(copy.SerializeToString(), options, providers=["CPUExecutionProvider"])
    return dict(zip(names, session.run(list(names), {"pixels": pixels.numpy()}), strict=True))


@unittest.skipUnless(AVAILABLE, "수치 환경이 필요합니다.")
class SmallGraphTests(unittest.TestCase):
    OUTPUTS = ("one", "two", "j.a")

    def setUp(self):
        torch.set_grad_enabled(False)
        self.addCleanup(torch.set_grad_enabled, True)
        self.pixels = torch.randint(0, 256, (3, 32, 48, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(2))

    def plan(self, model=None, outputs=OUTPUTS):
        return fused_graph.lower(fused_graph.Graph((model or small()).graph), outputs)

    def check(self, net, pixels, atol=2e-5):
        got, want = net(pixels), run(small(), self.OUTPUTS, pixels)
        self.assertEqual(set(got), set(self.OUTPUTS))
        for key in self.OUTPUTS:
            np.testing.assert_allclose(got[key].float().numpy(), want[key], atol=atol)

    # 32×48 입력에서 나오는 층마다의 타일. 쓸 수 있는 조합(여러 채널 묶음, 16의 배수가 아닌 채널, 나눠 더하기, FP16 둘로
    # 나눈 가중치)을 고루 넣었다.
    TILES = {"first": dict(PH=4, PW=8, WP=2),
             "conv 16 16 16 24 3 1 1": dict(PH=4, PW=8, NT=16, WP=2, WN=1, CL=8),
             "conv 16 16 16 24 5 1 0": dict(PH=4, PW=4, CL=8, WP=2),
             "conv 32 32 16 24 3 2 0": dict(PH=3, PW=5, NT=16, WP=1, WN=2, CL=16),
             "conv 128 32 8 12 1 1 0": dict(PH=8, PW=4, NT=32, WP=1, WN=2, CL=64),
             "conv 32 8 16 24 1 1 0": dict(PH=8, PW=8, NT=8, WP=4, WN=1),
             "conv 56 32 16 24 3 1 0": dict(PH=4, PW=4, NT=16, WP=1, WN=1, CL=56),
             "head 8 8 32 48 1 1 0": dict(PH=8, PW=8, NT=8, WP=4, WN=1, TWO=1),
             "relu 32 7 16 24 7 1 0": dict(PH=6, PW=7, WP=3, WN=1, CL=16, KSPLIT=1)}

    def test_quick_matches_the_original_graph(self):
        """표의 타일로 모든 합성곱을 직접 만든 커널로 계산한다. 하나라도 빠진 모양은 cuDNN 쪽(Half)으로 넘어간다."""
        for missing in (None, *self.TILES):
            with self.subTest(missing=missing):
                bench, tiles = Bench(), {k: v for k, v in self.TILES.items() if k != missing}
                net = engine.Quick(*self.plan(), Kernels(), bench, tiles, "cpu")
                self.check(net, self.pixels, atol=2e-2)
                kinds = [name for name, _ in bench.used]
                # 사진 세 장에서 합성곱 일곱(그중 하나는 부분합을 더하는 커널이 따로 있다), 채널 주의, 거듭한 풀링
                want = dict(first=3, direct=21, thin=3, join=3, mean=3, gain=3, pyramid=3)
                if missing:
                    want["first" if missing == "first" else "thin" if " 5 1 0" in missing else "direct"] -= 3
                    want["join"] -= 3 * ("relu" in missing)
                self.assertEqual({k: kinds.count(k) for k in want}, want)

    def test_tiles_that_cannot_hold_the_layer_are_refused(self):
        for change in (dict(NT=24), dict(CL=12), dict(WN=3)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                fused_conv.direct(16, 16, 16, 24, **{**dict(PH=4, PW=8, NT=16, WP=2, WN=2, CL=16), **change})
        with self.assertRaises(ValueError):
            fused_conv.thin(16, 16, 24, 5, 4, 6, 8, 2)

    def test_half_matches_the_original_graph(self):
        self.check(engine.Half(*self.plan(), Kernels(), "cpu", torch.float32), self.pixels)

    @unittest.skipUnless(shutil.which("c++"), "C++ 컴파일러가 필요합니다.")
    def test_full_matches_the_original_graph(self):
        # 사진 크기에 따라 합성곱 계산법이 달라진다. 100×140은 마지막 칸이 특징맵 밖으로 넘치는 경우다.
        for height, width, used in ((32, 48, set()), (64, 96, {"split2", "join2"}), (100, 140, {"split4", "join4"}),
                                    (320, 320, set())):
            with self.subTest(height=height, width=width):
                kernels = Kernels()
                pixels = torch.randint(0, 256, (1, height, width, 3), dtype=torch.uint8,
                                       generator=torch.Generator().manual_seed(height))
                self.check(engine.Full(*self.plan(), kernels, "cpu"), pixels)
                self.assertEqual(set(kernels.used), used)

    def test_ways_of_convolution(self):
        conf = lambda stride=1, padding=1, groups=1: dict(stride=(stride,) * 2, padding=(padding,) * 2, groups=groups)
        for size, setting, h, w, want in ((3, conf(), 40, 40, 4), (3, conf(), 48, 36, 4), (3, conf(), 80, 80, 4),
                                          (3, conf(), 20, 20, 2), (3, conf(), 24, 18, 2), (3, conf(), 12, 9, 1),
                                          (3, conf(), 160, 160, 0), (3, conf(2), 80, 80, 1), (3, conf(2), 160, 160, 0),
                                          (7, conf(1, 3), 24, 18, 1), (1, conf(1, 0), 160, 160, 1), (5, conf(1, 2, 8), 20, 20, 0)):
            with self.subTest(size=size, setting=setting, h=h, w=w):
                self.assertEqual(engine.Full._way(size, setting, h, w), want)

    def test_steps_are_merged_and_written_in_place(self):
        steps, final = self.plan()
        self.assertEqual([s.kind for s in steps], ["input", "conv", "conv", "conv", "concat", "attention", "conv", "pool",
                                                    "pool", "pool", "concat", "conv", "twice", "conv", "concat", "conv",
                                                    "shuffle", "head", "relu"])
        made = {s.output: s for s in steps}
        self.assertEqual(made["b.r"].inputs, ["a.a", "a.a"])
        # 여러 곳에서 쓰는 값(b.r, c.a, g.a)은 따로 두고, 이어 붙일 때만 쓰는 값은 바로 그 자리에 쓴다.
        self.assertEqual({k: s.into for k, s in made.items() if s.into}, {"u": "j.i", "i.a": "j.i"})
        # 9칸·13칸 풀링은 앞 풀링에서 5칸씩 이어 계산한다.
        self.assertEqual([(made[p].inputs, made[p].conf) for p in ("p5", "p9", "p13")],
                         [(["g.a"], dict(size=5)), (["p5"], dict(size=5)), (["p9"], dict(size=5))])
        self.assertEqual(final, {k: k for k in self.OUTPUTS})

    def test_plan_is_split_by_what_the_outputs_need(self):
        steps, _ = self.plan()
        first, rest = fused_graph.part(steps, ["two"])
        self.assertEqual([s.output for s in rest], ["k", "one"])
        net = engine.Half(*self.plan(), Kernels(), "cpu", torch.float32)
        held = net.run(first, {"pixels": self.pixels}, {"j.a": "j.a", "two": "two"})
        whole = net(self.pixels)
        torch.testing.assert_close(held["two"], whole["two"], rtol=0, atol=0)
        torch.testing.assert_close(net.run(rest, held, {"one": "one"})["one"], whole["one"], rtol=0, atol=0)
        # 이어 붙이는 버퍼(j.i)의 조각이 두 부분으로 갈리면 나누지 않는다.
        with self.assertRaises(ValueError):
            fused_graph.part([s for s in steps if s.output != "j.a"], ["u"])

    def test_unknown_shapes_are_refused(self):
        def gelu(nodes):
            next(n for n in nodes if n.name == "g.s").op_type = "Tanh"

        def dilated(nodes):
            conv = next(n for n in nodes if n.name == "g")
            next(a for a in conv.attribute if a.name == "dilations").ints[:] = [2, 2]

        def deep(nodes):
            shuffle = next(n for n in nodes if n.name == "k")
            next(a for a in shuffle.attribute if a.name == "mode").s = b"DCR"

        for change in (gelu, dilated, deep):
            with self.subTest(change=change.__name__), self.assertRaises(ValueError):
                self.plan(small(change))


@unittest.skipUnless(AVAILABLE, "수치 환경이 필요합니다.")
class OutputTests(unittest.TestCase):
    def setUp(self):
        torch.set_grad_enabled(False)
        self.addCleanup(torch.set_grad_enabled, True)
        make = torch.Generator().manual_seed(3)
        rand = lambda *shape: torch.randn(shape, generator=make)
        pairs = lambda: [((rand(6, 6, 3, 3) / 7).numpy(), rand(6).numpy()), ((rand(6, 6, 3, 3) / 7).numpy(), rand(6).numpy()),
                         ((rand(4, 6, 1, 1) / 3).numpy(), rand(4).numpy())]
        self.boxes = engine.Boxes([(f"f{s}", pairs()) for s in engine.SIDES], "cpu")
        self.features = [rand(2, 6, s, s) for s in engine.SIDES]
        self.scores = [rand(2, 80, s, s) - 6 for s in engine.SIDES]

    def distances(self):
        return self.boxes.whole(self.features).split([s * s for s in engine.SIDES], 2)

    def test_one_cell_matches_the_whole_branch(self):
        whole = self.boxes.whole(self.features)
        self.assertEqual(whole.shape, (2, 4, 8400))
        # 네 모서리와 변, 레벨 경계, 가운데
        cells = torch.tensor([0, 1, 79, 80, 3240, 6320, 6399, 6400, 6439, 7220, 7960, 7999, 8000, 8019, 8210, 8380, 8399])
        for b in range(2):
            near = self.boxes.near([f[b:b + 1].expand(len(cells), -1, -1, -1) for f in self.features], cells)
            np.testing.assert_allclose(near.numpy(), whole[b][:, cells].T.numpy(), rtol=1e-4)

    def test_summary_matches_the_existing_one(self):
        got = engine.summarize(self.scores, self.features, self.boxes)
        parts = [d.reshape(2, 4, s, s) for d, s in zip(self.distances(), engine.SIDES)]
        np.testing.assert_allclose(got.numpy(), ort_fastpath.summary([*self.scores, *parts]).numpy(), rtol=1e-4)
        self.scores[1][1, 5, 0, 0] = torch.nan
        np.testing.assert_array_equal(engine.summarize(self.scores, self.features, self.boxes)[:, 2].numpy() < 0, [False, True])

    def test_summary_without_the_first_level(self):
        got = engine.summarize([None, *self.scores[1:]], [None, *self.features[1:]], self.boxes)
        self.scores[0][:] = -100
        torch.testing.assert_close(got, engine.summarize(self.scores, self.features, self.boxes), rtol=0, atol=0)
        self.assertTrue((got[:, :2] >= engine.STARTS[1]).all())

    def test_locate_marks_missing_and_broken_joints(self):
        axes = [torch.rand((3, 133, n), generator=torch.Generator().manual_seed(n)) + .1 for n in (576, 768, 576)]
        axes[1][0, 7] = -1
        axes[2][2, 0, 0] = torch.inf
        cells = engine.locate(axes).numpy()
        want = np.stack([a.numpy().argmax(2) for a in axes], 2)
        np.testing.assert_array_equal(cells[1], want[1])
        np.testing.assert_array_equal(cells[0, 7], [-1, -1, -1])
        np.testing.assert_array_equal(np.delete(cells[0], 7, 0), np.delete(want[0], 7, 0))
        self.assertTrue(np.isnan(cells[2]).all())


class Mark:
    """torch.cuda.Event의 흉내. 무엇을 언제 했는지 순서를 남긴다."""

    def __init__(self, log, name):
        self.log, self.name = log, name

    def record(self):
        self.log.append(self.name + " 표시")

    def wait(self):
        self.log.append(self.name + " 기다림(GPU)")

    def synchronize(self):
        self.log.append(self.name + " 기다림")


@unittest.skipUnless(AVAILABLE, "수치 환경이 필요합니다.")
class DetectTests(unittest.TestCase):
    """기록한 그래프를 흉내로 바꿔, 검출을 어느 자리에서 어떤 순서로 올리고 보폭 8의 출력부를 언제 이어 계산하는지 본다."""
    def setUp(self):
        self.log = []

        @contextmanager
        def on(stream):
            self.log.append(stream)
            yield
        self.engine = engine.Engine.__new__(engine.Engine)
        self.engine._on, self.engine._first, self.engine._second = on, "첫 스트림", "둘째 스트림"
        self.engine._order, self.engine._after = threading.Lock(), threading.Lock()
        self.engine._quick, self.engine._whole = queue.SimpleQueue(), queue.SimpleQueue()
        self.first, self.rest = torch.zeros(1, 10), torch.full((1, 10), 5.)
        for name in ("가", "나"):
            self.engine._quick.put(self.lane(name, {1: self.graph(name + " 앞", self.first)}, self.graph(name + " 뒤", self.rest)))
        self.engine._whole.put(self.lane("전체", {n: self.graph(f"한 번에 {n}", torch.full((n, 10), float(n)))
                                                 for n in range(1, 5)}))

    def graph(self, name, rows):
        def play(hosts=()):
            self.log.append(name)
            return [rows]
        play.pixels = name
        return play

    def lane(self, name, graphs, later=None):
        lane = engine.Lane.__new__(engine.Lane)
        lane.graphs, lane.later, lane.pixels, lane.rows = graphs, later, None, torch.empty(len(graphs), 10)
        lane.done, lane.free = Mark(self.log, f"{name} 결과"), Mark(self.log, f"{name} 잘라내기")
        return lane

    def ask(self, photos=1, hurried=False):
        self.log.clear()
        with self.engine.detected([None] * photos, hurried) as (rows, lane):
            return rows, lane

    def test_small_people_are_looked_for_unless_a_big_one_is_clear(self):
        sure = np.float32(engine.SURE)
        for person, further in ((sure, False), (9, False), (np.nextafter(sure, np.float32(0)), True), (-3, True), (np.nan, True)):
            with self.subTest(person=person):
                self.first[:] = 2
                self.first[0, 9] = float(person)
                rows, _ = self.ask(hurried=True)
                np.testing.assert_array_equal(rows, np.full((1, 9), 5. if further else 2.))
                self.assertEqual([x for x in self.log if "뒤" in x or "앞" in x],
                                 [self.log[2], *([self.log[2][0] + " 뒤"] if further else [])])
                self.assertIn(" 앞", self.log[2])

    def test_order_of_work_on_the_two_streams(self):
        """앞 사진의 잘라내기가 검출 입력을 다 읽은 뒤에 새 사진을 쓰고, 이어 계산은 둘째 스트림에서 한다."""
        self.first[0, 9] = -1
        self.ask(hurried=True)
        self.assertEqual(self.log, ["첫 스트림", "가 잘라내기 기다림(GPU)", "가 앞", "가 결과 표시", "첫 스트림", "가 결과 기다림",
                                    "둘째 스트림", "가 뒤", "가 결과 표시", "둘째 스트림", "가 결과 기다림"])

    def test_other_calls_look_at_every_level_at_once(self):
        for n, hurried in ((1, False), (2, False), (2, True), (4, True)):
            rows, lane = self.ask(n, hurried)
            np.testing.assert_array_equal(rows, np.full((n, 9), float(n)))
            self.assertEqual((self.log[2], lane.pixels), (f"한 번에 {n}", f"한 번에 {n}"))
            self.assertNotIn("둘째 스트림", self.log)

    def test_two_rush_detections_use_separate_places_and_give_them_back(self):
        with self.engine.detected([None], True) as (one, first):
            with self.engine.detected([None], True) as (two, second):
                self.assertIsNot(first, second)
                self.assertTrue(self.engine._quick.empty())
        with self.assertRaises(RuntimeError), self.engine.detected([None], True):
            raise RuntimeError("이어 올리기 실패")
        self.assertEqual((self.engine._quick.qsize(), self.engine._whole.qsize()), (2, 1))

    def test_result_does_not_change_when_the_place_is_used_again(self):
        self.first[:] = 9
        rows, lane = self.ask(hurried=True)
        lane.rows[:] = 0
        np.testing.assert_array_equal(rows, np.full((1, 9), 9))

    def test_a_failed_call_is_remembered(self):
        """GPU 호출이 실패하면 failed가 켜져야 서버가 끝나고 새로 뜬다. 켜지지 않으면 고장 난 채로 남는다."""
        gpu = SimpleNamespace(failed=False)
        with mock.patch.object(torch.cuda, "stream", lambda _: nullcontext()):
            with engine.Engine._on(gpu, None):
                self.assertTrue(torch.is_inference_mode_enabled())
            self.assertFalse(gpu.failed)
            with self.assertRaisesRegex(RuntimeError, "GPU 오류"), engine.Engine._on(gpu, None):
                raise RuntimeError("GPU 오류")
        self.assertTrue(gpu.failed)

    def test_an_error_that_shows_up_while_waiting_is_remembered(self):
        """GPU 오류는 결과를 기다릴 때 드러나기도 한다. 첫 단계의 기다림과 이어 계산한 단계의 기다림에서 모두 알아채야 한다."""
        for turn in (1, 2):
            with self.subTest(turn=turn), mock.patch.object(torch.cuda, "stream", lambda _: nullcontext()):
                self.setUp()
                del self.engine._on
                self.engine.failed, self.first[0, 9] = False, -1
                waits = [None] * (turn - 1) + [RuntimeError("GPU 오류")]
                with (mock.patch.object(Mark, "synchronize", side_effect=waits),
                      self.assertRaisesRegex(RuntimeError, "GPU 오류")):
                    self.ask(hurried=True)
                self.assertTrue(self.engine.failed)


@unittest.skipUnless(AVAILABLE and (MODELS / "det.onnx").is_file() and (MODELS / "pose.onnx").is_file(),
                     "두 모델의 ONNX 파일이 필요합니다.")
class ReferenceModelTests(unittest.TestCase):
    """실제 모델 전체를 CPU에서 한 번씩 돌려 원본 ONNX와 대조한다."""

    @classmethod
    def setUpClass(cls):
        cls.models = [onnx.load(MODELS / f"{name}.onnx") for name in ("det", "pose")]
        # 이미지를 만들 때 컴파일해 둘 커널
        cls.wanted = {cls.key(Bench.NAMES.get(id(source), "direct"), constants)
                      for source, constants in engine.wanted(*cls.models)}

    @staticmethod
    def key(name, constants):
        return name, tuple(sorted(constants.items()))

    def setUp(self):
        torch.set_grad_enabled(False)
        self.addCleanup(torch.set_grad_enabled, True)

    def nets(self, plan):
        """FP32로 하면 원본과 같아야 하는 실행기"""
        yield engine.Half(*plan, Kernels(), "cpu", torch.float32)
        if shutil.which("c++"):
            yield engine.Full(*plan, Kernels(), "cpu")

    def picture(self, *shape):
        coarse = torch.rand((1, 3, shape[0] // 32, shape[1] // 32), generator=torch.Generator().manual_seed(4)) * 255
        smooth = torch.nn.functional.interpolate(coarse, shape, mode="bicubic").clamp(0, 255)
        return smooth.permute(0, 2, 3, 1).round().to(torch.uint8).contiguous()

    def check_kernels(self, bench):
        """쓴 커널이 모두 미리 컴파일해 둘 목록에 있다. 하나라도 빠지면 기동할 때 컴파일하느라 늦어진다."""
        self.assertLessEqual({self.key(*used) for used in bench.used}, self.wanted)

    def test_detector(self):
        model, pixels = self.models[0], self.picture(640, 640)
        graph = fused_graph.Graph(model.graph)
        levels = fused_graph.branch(graph)
        boxes, bench = engine.Boxes(levels, "cpu"), Bench()
        found = fused_heads.Found(levels, bench, "cpu")
        plan = fused_graph.lower(graph, [*fused_graph.SCORES, *boxes.names])
        want = run(model, (*fused_graph.SCORES, *boxes.names, *fused_graph.DISTANCES), pixels)
        dense = np.concatenate([want[k].reshape(1, 4, -1) for k in fused_graph.DISTANCES], 2)
        for net in self.nets(plan):
            with self.subTest(net=type(net).__name__):
                got = net(pixels)
                for key in fused_graph.SCORES:
                    np.testing.assert_allclose(got[key].numpy(), want[key], atol=5e-3)
                # 직접 계산해도 onnxruntime과 최대 0.025px 다르다. 상자 크기 수백 px에 대한 FP32의 반올림 오차다.
                np.testing.assert_allclose(boxes.whole([got[k] for k in boxes.names]).numpy(), dense, atol=.05)
        # 서비스가 쓰는 FP16 커널. 점수(로짓)의 평균 차이는 0.02, 가장 큰 차이는 0.14였다.
        quick = engine.Quick(*plan, Kernels(), bench, device="cpu")
        got = quick(pixels)
        for key in fused_graph.SCORES:
            np.testing.assert_allclose(got[key].numpy(), want[key], atol=.3)
            self.assertLess(np.abs(got[key].numpy() - want[key]).mean(), .05)
        row, = found(*engine._levels(got, boxes.names))
        torch.testing.assert_close(row[None, :9], engine.summarize(*engine._levels(got, boxes.names), boxes),
                                   rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(row[5:9].numpy(), dense[0, :, int(row[0])], atol=.5)

        # 나눠 계산해도 같은 값을 낸다. 뒤로 미루는 것은 보폭 8의 출력부(합성곱 네 번)뿐이다. 작은 사람이 1위인 사진이
        # 되도록 보폭 8의 사람 점수를 올린다. 올리지 않으면 보폭 8을 빠뜨려도 답이 같다.
        raised = [dataclasses.replace(s, bias=s.bias + 9 * (np.arange(len(s.bias)) == 0).astype(s.bias.dtype))
                  if s.output == fused_graph.SCORES[0] else s for s in plan[0]]
        net = engine.Quick(raised, plan[1], Kernels(), bench, device="cpu")
        scores, features = engine._levels(net(pixels), boxes.names)
        hurried = engine.Hurried(net, boxes.names, found)
        brief, = hurried.first(pixels)
        torch.testing.assert_close(brief, found([None, *scores[1:]], [None, *features[1:]]), rtol=0, atol=0)
        self.assertGreaterEqual(brief[0, 0], engine.STARTS[1])
        self.assertEqual(brief[0, 9], scores[2][0, 0].max())
        whole = found(scores, features)
        self.assertLess(whole[0, 0], engine.STARTS[1])
        torch.testing.assert_close(hurried.rest()[0], whole, rtol=0, atol=0)
        self.assertEqual([s.kind for s in hurried.later], ["conv", "conv", "conv", "head"])
        self.check_kernels(bench)

    def test_pose(self):
        model, pixels = self.models[1], self.picture(384, 288)
        graph = fused_graph.Graph(model.graph)
        want = run(model, (*fused_graph.MAPS, "x", "y", "z", "indices"), pixels)
        plan, tail, bench = fused_graph.lower(graph, fused_graph.MAPS), engine.Tail(graph, "cpu"), Bench()
        for net in self.nets(plan):
            with self.subTest(net=type(net).__name__):
                axes = tail(net(pixels))
                for key, value in zip("xyz", axes):
                    np.testing.assert_allclose(value.numpy(), want[key], atol=2e-3)
                np.testing.assert_array_equal(engine.locate(axes).numpy(), want["indices"])
                self.assertEqual(joint_stability.candidates(torch, axes).shape, (1, 133, 3, 3))
        maps = engine.Quick(*plan, Kernels(), bench, device="cpu")(pixels)
        for key in fused_graph.MAPS:
            np.testing.assert_allclose(maps[key].float().numpy(), want[key], atol=.05)
        # 뒤쪽을 묶은 커널은 FP32로 하나씩 계산한 것과 같은 점수를 낸다. 가장 큰 차이는 0.0002였다.
        posed = fused_heads.Posed(graph, bench, "cpu")
        axes = posed.axes(*(maps[k][0].float().reshape(fused_heads.JOINTS, -1).contiguous() for k in fused_graph.MAPS))
        axes = axes[None].split(fused_heads.AXES, 2)
        for got, value in zip(axes, tail(maps), strict=True):
            torch.testing.assert_close(got, value, rtol=0, atol=1e-3)
        cells, signals = posed(maps, True)
        torch.testing.assert_close(cells, engine.locate(axes), rtol=0, atol=0)
        torch.testing.assert_close(signals, joint_stability.candidates(torch, axes), rtol=0, atol=0)
        torch.testing.assert_close(posed(maps, False)[0], cells, rtol=0, atol=0)
        self.check_kernels(bench)

    def test_every_tile_in_the_table_is_used(self):
        """모양이 바뀌어 표의 이름과 어긋나면 그 층은 말없이 느린 쪽(cuDNN)으로 넘어간다."""
        used = set()

        class Table(dict):
            def get(self, key, default=None):
                used.add(key)
                return super().get(key, default)

        plans, _ = engine._plans(*(fused_graph.Graph(m.graph) for m in self.models))
        for plan, shape in zip(plans, (engine.DETECTOR, engine.POSE)):
            bench = fused_kernels.Wanted()
            net = engine.Quick(*plan, bench, bench, Table(engine.TILES), "meta")
            net(torch.empty((1, *shape), dtype=torch.uint8, device="meta"))
            self.assertEqual(net.steps[0].kind, "first")
        self.assertEqual(set(engine.TILES) - used, {"first"})
        # 표에 없는 모양은 직접 만든 커널이 더 빠르지 않았던 셋이다.
        self.assertEqual(len(used - set(engine.TILES)), 3)


if __name__ == "__main__":
    unittest.main()
