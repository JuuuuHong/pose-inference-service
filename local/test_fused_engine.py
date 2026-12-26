"""단계 목록과 실행기의 계산을 CPU에서 원본 ONNX의 결과와 대조한다.

CUDA 커널 가운데 FP32인 것은 소스를 CPU용으로 컴파일해 그대로 돌리고, FP16인 것은 같은 색인 식을 쓰는 흉내로 바꾼다.
"""
import ctypes
import dataclasses
import functools
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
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
    import fused_engine as engine
    import fused_graph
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
        flat = lambda t: t.permute(0, 2, 3, 1).reshape(-1, 8)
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
        y[place] = x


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
    f = silu(conv(d, "g", 32, 24, stride=2))
    pools = [node("MaxPool", [f], f"p{k}", kernel_shape=[k, k], strides=[1, 1], pads=[k // 2] * 4) for k in (5, 9, 13)]
    h = silu(conv(node("Concat", [f, *pools], "h.i", axis=1), "h", 96, 32, size=1))
    up = node("Resize", [h, "", value("scales", np.float32([1, 1, 2, 2]))], "u", mode="nearest", nearest_mode="floor",
              coordinate_transformation_mode="asymmetric")
    side = silu(conv(d, "i", 32, 8, size=1))
    j = silu(conv(node("Concat", [up, side, c], "j.i", axis=1), "j", 56, 32))
    k = node("DepthToSpace", [j], "k", mode="CRD", blocksize=2)
    out1 = conv(k, "one", 8, 5, size=1)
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

    def check(self, net, pixels):
        got, want = net(pixels), run(small(), self.OUTPUTS, pixels)
        self.assertEqual(set(got), set(self.OUTPUTS))
        for key in self.OUTPUTS:
            np.testing.assert_allclose(got[key].numpy(), want[key], atol=2e-5)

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


@unittest.skipUnless(AVAILABLE, "수치 환경이 필요합니다.")
class DetectTests(unittest.TestCase):
    """기록한 그래프와 받는 버퍼를 흉내로 바꿔, 혼잡할 때 보폭 8의 출력부를 언제 이어 계산하는지 본다."""

    def detect(self, photos, hurried, person=0., others=0.):
        """돌린 그래프의 이름들과 돌려받은 줄. person은 보폭 32의 사람 점수이고 others는 그 줄의 나머지 값이다."""
        used, brief = [], np.full((1, 10), others, np.float32)
        brief[0, 9] = person

        def graph(name, row):
            return lambda *_: used.append(name) or [row]
        gpu = SimpleNamespace(_on=lambda _: nullcontext(), _first=None, _brief=lambda x: x, _rows=lambda x: x,
                              _sooner=graph("앞", brief), _later=graph("뒤", "모든 레벨"), _detect={n: graph(n, "한 번에") for n in (1, 2)})
        return used, engine.Engine.detect(gpu, [None] * photos, hurried)

    def test_small_people_are_looked_for_unless_a_big_one_is_clear(self):
        sure = np.float32(engine.SURE)
        used, row = self.detect(1, True, sure, others=-1)
        self.assertEqual(used, ["앞"])
        np.testing.assert_array_equal(row, np.full((1, 9), -1))
        for person in (np.nextafter(sure, np.float32(0)), -3, np.nan):
            with self.subTest(person=person):
                self.assertEqual(self.detect(1, True, person, others=9), (["앞", "뒤"], "모든 레벨"))

    def test_other_calls_look_at_every_level_at_once(self):
        self.assertEqual(self.detect(2, True), ([2], "한 번에"))
        self.assertEqual(self.detect(1, False), ([1], "한 번에"))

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


@unittest.skipUnless(AVAILABLE and (MODELS / "det.onnx").is_file() and (MODELS / "pose.onnx").is_file(),
                     "축약한 기준 모델이 필요합니다.")
class ReferenceModelTests(unittest.TestCase):
    """실제 모델 전체를 CPU에서 한 번씩 돌려 원본 ONNX와 대조한다."""

    def setUp(self):
        torch.set_grad_enabled(False)
        self.addCleanup(torch.set_grad_enabled, True)

    def nets(self, plan):
        yield engine.Half(*plan, Kernels(), "cpu", torch.float32)
        if shutil.which("c++"):
            yield engine.Full(*plan, Kernels(), "cpu")

    def picture(self, *shape):
        coarse = torch.rand((1, 3, shape[0] // 32, shape[1] // 32), generator=torch.Generator().manual_seed(4)) * 255
        smooth = torch.nn.functional.interpolate(coarse, shape, mode="bicubic").clamp(0, 255)
        return smooth.permute(0, 2, 3, 1).round().to(torch.uint8).contiguous()

    def test_detector(self):
        model, pixels = onnx.load(MODELS / "det.onnx"), self.picture(640, 640)
        graph = fused_graph.Graph(model.graph)
        boxes = engine.Boxes(fused_graph.branch(graph), "cpu")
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
        # 나눠 계산해도 같은 값을 낸다. 뒤로 미루는 것은 보폭 8의 출력부(합성곱 네 번)뿐이다. 작은 사람이 1위인 사진이
        # 되도록 보폭 8의 사람 점수를 올린다. 올리지 않으면 보폭 8을 빠뜨려도 답이 같다.
        raised = [dataclasses.replace(s, bias=s.bias + 9 * (np.arange(len(s.bias)) == 0).astype(s.bias.dtype))
                  if s.output == fused_graph.SCORES[0] else s for s in plan[0]]
        net = engine.Half(raised, plan[1], Kernels(), "cpu", torch.float32)
        got, hurried = net(pixels), engine.Hurried(net, boxes)
        scores, features = [got[k] for k in fused_graph.SCORES], [got[k] for k in boxes.names]
        brief, = hurried.first(pixels)
        torch.testing.assert_close(brief[:, :9], engine.summarize([None, *scores[1:]], [None, *features[1:]], boxes),
                                   rtol=0, atol=0)
        self.assertEqual(brief[0, 9], scores[2][0, 0].max())
        whole = engine.summarize(scores, features, boxes)
        self.assertLess(whole[0, 0], engine.STARTS[1])
        torch.testing.assert_close(hurried.rest()[0], whole, rtol=0, atol=0)
        self.assertEqual([s.kind for s in hurried.later], ["conv", "conv", "conv", "head"])

    def test_pose(self):
        model, pixels = onnx.load(MODELS / "pose.onnx"), self.picture(384, 288)
        graph = fused_graph.Graph(model.graph)
        want = run(model, (*fused_graph.MAPS, "x", "y", "z", "indices"), pixels)
        for net in self.nets(fused_graph.lower(graph, fused_graph.MAPS)):
            with self.subTest(net=type(net).__name__):
                axes = engine.Tail(graph, "cpu")(net(pixels))
                for key, value in zip("xyz", axes):
                    np.testing.assert_allclose(value.numpy(), want[key], atol=2e-3)
                np.testing.assert_array_equal(engine.locate(axes).numpy(), want["indices"])
                self.assertEqual(joint_stability.candidates(torch, axes).shape, (1, 133, 3, 3))


if __name__ == "__main__":
    unittest.main()
