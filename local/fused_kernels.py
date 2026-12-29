"""CUDA 커널을 컴파일해 현재 PyTorch 스트림에 올린다. 합성곱 뒤의 계산을 묶은 작은 커널도 여기에 있다.

Bench는 층 모양을 상수로 박은 커널(fused_conv, fused_heads)을 찾아 주고, Kernels는 아래 SOURCE의 커널을 올린다.

cuDNN의 FP16 합성곱은 곱한 값을 FP32로 모두 더한 뒤 FP16으로 한 번만 내린다. 그 뒤의 편향, 활성 함수, 잔차,
이어 붙이기를 PyTorch 연산으로 하나씩 하면 단계마다 GPU 메모리를 읽고 쓰고 FP16으로 반올림한다. 여기서는
메모리를 한 번만 읽고 쓰며 중간 계산은 FP32로 한다. CUDA 그래프를 기록하는 동안에도 그대로 쓸 수 있다.

split·join을 뺀 커널은 채널이 마지막인(NHWC) FP16 텐서를 받고, 한 스레드가 채널 8개(16바이트)를 맡는다.
이름의 c8은 화소당 채널 수 / 8, n8은 전체 원소 수 / 8이다. 결과는 화소당 채널이 p8 * 8개인 버퍼의
o8 * 8번째 채널부터 쓴다. 이어 붙일 버퍼에 바로 쓰기 위한 값이고, 따로 두는 결과는 p8 = c8, o8 = 0이다.
"""
import ctypes
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import zipfile

import torch


SOURCE = r'''
typedef unsigned short u16;
static __device__ __forceinline__ float wide(u16 h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
static __device__ __forceinline__ u16 half(float f) { u16 h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
static __device__ __forceinline__ float power2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
static __device__ __forceinline__ float inverse(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
static __device__ __forceinline__ unsigned int pack(float a, float b) { return (unsigned int)half(a) | ((unsigned int)half(b) << 16); }
// x * sigmoid(x). 시그모이드를 FP16으로 한 번 반올림해야 FP32 결과와의 차이가 한쪽으로 치우치지 않는다(L4 실측).
static __device__ __forceinline__ float silu(float x) {
  return x * wide(half(inverse(1.f + power2(-1.4426950408889634f * x))));
}
#define EACH(count) int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= count) return;
#define PLACE ((long long)(i / c8) * p8 + o8 + i % c8)

// 합성곱 결과 x에 채널별 편향을 더하고 활성 함수를 적용한다. r이 있으면 잔차로 더한다. y는 x와 같은 버퍼여도 된다.
extern "C" __global__ void act(const uint4* x, uint4* y, const float* bias, const uint4* r, int c8, int n8, int p8, int o8) {
  EACH(n8)
  int c = (i % c8) * 8;
  uint4 v = x[i], w = make_uint4(0, 0, 0, 0);
  if (r) w = r[i];
  const unsigned int in[4] = {v.x, v.y, v.z, v.w}, rest[4] = {w.x, w.y, w.z, w.w};
  unsigned int out[4];
  for (int k = 0; k < 4; k++) {
    float a = silu(wide((u16)in[k]) + bias[c + 2 * k]);
    float b = silu(wide((u16)(in[k] >> 16)) + bias[c + 2 * k + 1]);
    if (r) {
      a = wide(half(a)) + wide((u16)rest[k]);
      b = wide(half(b)) + wide((u16)(rest[k] >> 16));
    }
    out[k] = pack(a, b);
  }
  y[PLACE] = make_uint4(out[0], out[1], out[2], out[3]);
}

extern "C" __global__ void copy(const uint4* x, uint4* y, int c8, int n8, int p8, int o8) {
  EACH(n8)
  y[PLACE] = x[i];
}

// 가로세로를 두 배로 늘린다(가장 가까운 화소). i와 n8은 결과 기준이고 w는 원본의 너비다.
extern "C" __global__ void twice(const uint4* x, uint4* y, int c8, int n8, int p8, int o8, int w) {
  EACH(n8)
  int pixel = i / c8, row = pixel / (2 * w), column = pixel - row * 2 * w;
  y[PLACE] = x[((row / 2) * w + column / 2) * c8 + i % c8];
}

// 사진마다 채널별 배율을 곱한다. area는 사진 한 장의 화소 수다. y는 x와 같은 버퍼여도 된다.
extern "C" __global__ void scale(const uint4* x, uint4* y, const float* by, int c8, int n8, int area) {
  EACH(n8)
  int c = (i / (c8 * area)) * c8 * 8 + (i % c8) * 8;
  uint4 v = x[i];
  const unsigned int in[4] = {v.x, v.y, v.z, v.w};
  unsigned int out[4];
  for (int k = 0; k < 4; k++)
    out[k] = pack(wide((u16)in[k]) * by[c + 2 * k], wide((u16)(in[k] >> 16)) * by[c + 2 * k + 1]);
  y[i] = make_uint4(out[0], out[1], out[2], out[3]);
}

// 화소 값(uint8, 3채널)을 정규화한다. n은 원소 수다.
extern "C" __global__ void prepare(const unsigned char* x, u16* y, const float* mean, const float* std, int n) {
  EACH(n)
  y[i] = half(((float)x[i] - mean[i % 3]) / std[i % 3]);
}

// 아래는 FP32이고 채널이 먼저인(NCHW) 사진 한 장을 받는다. 3×3 합성곱(보폭 1, 둘레 1칸)을 Winograd 방식으로 할 때의
// 앞뒤 변환이다. 출력을 M×M칸씩 나누고 칸마다 입력 N×N(N = M + 2)을 변환해 [N*N][채널][칸]에 둔다. 그다음은 앞의
// N*N마다 채널끼리의 행렬 곱 한 번이면 되고(부르는 쪽이 cuBLAS로 한다), 그 결과를 M×M칸으로 되돌린다. 곱셈 수가
// M = 2이면 2.25분의 1, M = 4이면 4분의 1이다. 한 스레드가 채널 하나의 한 칸을 맡는다. 칸은 세로 th개, 가로 tw개다.
template <int M> struct Winograd;
template <> struct Winograd<2> {
  static __device__ __forceinline__ void into(const float* a, int s, float* o) {
    float a0 = a[0], a1 = a[s], a2 = a[2 * s], a3 = a[3 * s];
    o[0] = a0 - a2;
    o[s] = a1 + a2;
    o[2 * s] = a2 - a1;
    o[3 * s] = a1 - a3;
  }
  static __device__ __forceinline__ void back(const float* a, int s, float* o) {
    float a0 = a[0], a1 = a[s], a2 = a[2 * s], a3 = a[3 * s];
    o[0] = a0 + a1 + a2;
    o[s] = a1 - a2 - a3;
  }
};
template <> struct Winograd<4> {
  static __device__ __forceinline__ void into(const float* a, int s, float* o) {
    float a0 = a[0], a1 = a[s], a2 = a[2 * s], a3 = a[3 * s], a4 = a[4 * s], a5 = a[5 * s];
    o[0] = 4.f * a0 - 5.f * a2 + a4;
    o[s] = a3 + a4 - 4.f * (a1 + a2);
    o[2 * s] = a4 - a3 + 4.f * (a1 - a2);
    o[3 * s] = a4 - a2 + 2.f * (a3 - a1);
    o[4 * s] = a4 - a2 + 2.f * (a1 - a3);
    o[5 * s] = 4.f * a1 - 5.f * a3 + a5;
  }
  static __device__ __forceinline__ void back(const float* a, int s, float* o) {
    float p = a[s] + a[2 * s], q = a[s] - a[2 * s], r = a[3 * s] + a[4 * s], t = a[3 * s] - a[4 * s];
    float first = a[0], last = a[5 * s];
    o[0] = first + p + r;
    o[s] = q + 2.f * t;
    o[2 * s] = p + 4.f * r;
    o[3 * s] = q + 8.f * t + last;
  }
};

template <int M> static __device__ __forceinline__ void split(const float* x, float* y, int c, int h, int w, int th, int tw, int i) {
  const int N = M + 2;
  int tiles = th * tw, tile = i % tiles, channel = i / tiles, top = tile / tw * M - 1, left = tile % tw * M - 1;
  const float* from = x + (long long)channel * h * w;
  float a[N * N], b[N * N];
  for (int r = 0; r < N; r++)
    for (int s = 0; s < N; s++) {
      int u = top + r, v = left + s;
      a[r * N + s] = u >= 0 && u < h && v >= 0 && v < w ? from[u * w + v] : 0.f;
    }
  for (int r = 0; r < N; r++) Winograd<M>::into(a + r * N, 1, b + r * N);
  for (int s = 0; s < N; s++) Winograd<M>::into(b + s, N, a + s);
  for (int f = 0; f < N * N; f++) y[((long long)f * c + channel) * tiles + tile] = a[f];
}

// 되돌리면서 편향을 더한다. active이면 활성 함수(SiLU)를 적용하고, rest가 있으면 잔차로 더한다.
template <int M> static __device__ __forceinline__ void join(const float* x, float* y, const float* bias, const float* rest, int active,
                                                              int c, int h, int w, int th, int tw, int i) {
  const int N = M + 2;
  int tiles = th * tw, tile = i % tiles, channel = i / tiles, top = tile / tw * M, left = tile % tw * M;
  long long base = (long long)channel * h * w;
  float a[N * N], b[N * N];
  for (int f = 0; f < N * N; f++) a[f] = x[((long long)f * c + channel) * tiles + tile];
  for (int r = 0; r < N; r++) Winograd<M>::back(a + r * N, 1, b + r * N);
  for (int s = 0; s < M; s++) Winograd<M>::back(b + s, N, a + s);
  for (int r = 0; r < M; r++)
    for (int s = 0; s < M; s++) {
      int u = top + r, v = left + s;
      if (u >= h || v >= w) continue;
      float value = a[r * N + s] + bias[channel];
      if (active) value = value / (1.f + expf(-value));
      if (rest) value += rest[base + u * w + v];
      y[base + u * w + v] = value;
    }
}

extern "C" __global__ void split2(const float* x, float* y, int c, int h, int w, int th, int tw, int n) {
  EACH(n)
  split<2>(x, y, c, h, w, th, tw, i);
}
extern "C" __global__ void split4(const float* x, float* y, int c, int h, int w, int th, int tw, int n) {
  EACH(n)
  split<4>(x, y, c, h, w, th, tw, i);
}
extern "C" __global__ void join2(const float* x, float* y, const float* bias, const float* rest, int active,
                                 int c, int h, int w, int th, int tw, int n) {
  EACH(n)
  join<2>(x, y, bias, rest, active, c, h, w, th, tw, i);
}
extern "C" __global__ void join4(const float* x, float* y, const float* bias, const float* rest, int active,
                                 int c, int h, int w, int th, int tw, int n) {
  EACH(n)
  join<4>(x, y, bias, rest, active, c, h, w, th, tw, i);
}
'''
NAMES = ("act", "copy", "twice", "scale", "prepare", "split2", "split4", "join2", "join4")
# 3×3 가중치를 위 변환에 맞게 미리 바꾸는 행렬. 칸 크기 M마다 하나다.
SPECTRUM = {2: ((1, 0, 0), (1 / 2, 1 / 2, 1 / 2), (1 / 2, -1 / 2, 1 / 2), (0, 0, 1)),
            4: ((1 / 4, 0, 0), (-1 / 6, -1 / 6, -1 / 6), (-1 / 6, 1 / 6, -1 / 6), (1 / 24, 1 / 12, 1 / 6),
                (1 / 24, -1 / 12, 1 / 6), (0, 0, 1))}
BLOCK = 256
ARCHITECTURE = "sm_89"                                       # L4. 미리 컴파일해 두는 커널은 이 구조용이다
# 이미지를 만들 때 Bench의 커널을 모두 컴파일해 둔 파일(fused_image.py --kernels). 없는 커널은 기동할 때 컴파일한다.
PACK = Path(__file__).resolve().with_name("fused_kernels.zip")
_Pointer, _Int, _Size = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t


def _compile(source, architecture):
    """NVRTC로 GPU 코드를 만든다. PyTorch 휠이 함께 설치한 라이브러리를 쓰므로 CUDA 개발 도구가 필요 없다."""
    import nvidia.cuda_nvrtc as package

    rtc = ctypes.CDLL(str(Path(list(package.__path__)[0]) / "lib/libnvrtc.so.12"))
    program = _Pointer()

    def call(name, *args):
        code = getattr(rtc, name)(*args)
        if code:
            raise RuntimeError(f"{name} 실패 {code}")

    call("nvrtcCreateProgram", ctypes.byref(program), source.encode(), b"fused.cu", 0, None, None)
    options = [f"--gpu-architecture={architecture}".encode(), b"-use_fast_math"]
    failed = rtc.nvrtcCompileProgram(program, len(options), (ctypes.c_char_p * len(options))(*options))
    size = _Size()
    if failed:
        call("nvrtcGetProgramLogSize", program, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value)
        call("nvrtcGetProgramLog", program, log)
        raise RuntimeError("커널을 컴파일하지 못했습니다. " + log.value.decode(errors="replace")[:2000])
    call("nvrtcGetCUBINSize", program, ctypes.byref(size))
    binary = ctypes.create_string_buffer(size.value)
    call("nvrtcGetCUBIN", program, binary)
    call("nvrtcDestroyProgram", ctypes.byref(program))
    return binary


def _call(library, name, *args):
    code = getattr(library, name)(*args)
    if code:
        raise RuntimeError(f"{name} 실패 {code}")


def _launch(cuda, function, blocks, threads, args):
    """커널 하나를 현재 스트림에 올린다. args는 텐서(주소로 넘긴다), None(빈 주소), 정수, 실수, ctypes 값이다."""
    values = [_Pointer(a.data_ptr()) if isinstance(a, torch.Tensor) else _Pointer() if a is None
              else ctypes.c_float(a) if isinstance(a, float) else _Int(a) if isinstance(a, int) else a for a in args]
    params = (_Pointer * len(values))(*(ctypes.cast(ctypes.byref(v), _Pointer) for v in values))
    stream = _Pointer(torch.cuda.current_stream().cuda_stream)
    _call(cuda, "cuLaunchKernel", function, blocks, 1, 1, threads, 1, 1, 0, stream, params, None)


def _written(source, constants):
    """상수를 앞에 적은 소스와 그 이름. 같은 소스와 상수면 늘 같다."""
    text = "".join(f"#define {k} {v}\n" for k, v in sorted(constants.items())) + source
    return text, sha256(text.encode()).hexdigest()


def pack(wanted, path=PACK):
    """(소스, 상수) 목록을 모두 컴파일해 파일 하나에 담는다. GPU는 필요 없다."""
    texts = {name: text for text, name in (_written(*kernel) for kernel in wanted)}
    with ThreadPoolExecutor(os.cpu_count()) as pool, zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as out:
        for name, binary in zip(texts, pool.map(lambda text: _compile(text, ARCHITECTURE).raw, texts.values()), strict=True):
            out.writestr(zipfile.ZipInfo(name), binary)
    return len(texts)


class Kernel:
    """상수를 박아 컴파일한 커널 하나. 부르면 현재 PyTorch 스트림에 올린다."""

    def __init__(self, cuda, binary, constants):
        self._cuda, self._binary, self.constants = cuda, binary, constants
        self._module, self._function = _Pointer(), _Pointer()
        _call(cuda, "cuModuleLoadData", ctypes.byref(self._module), binary)
        _call(cuda, "cuModuleGetFunction", ctypes.byref(self._function), self._module, b"run")

    def __call__(self, *args, blocks=None):
        c = self.constants
        _launch(self._cuda, self._function, blocks or c["BLOCKS"], 32 * c["WP"] * c["WN"], args)


class Bench:
    """소스와 상수로 커널을 찾는다. 같은 것은 한 번만 올린다. 기록한 CUDA 그래프는 이 객체가 살아 있어야 다시 쓸 수 있다."""

    def __init__(self):
        torch.zeros(1, device="cuda")                       # 커널을 올릴 CUDA 컨텍스트를 먼저 만든다
        major, minor = torch.cuda.get_device_capability()
        self.cuda, self.architecture, self._made, self._ready = ctypes.CDLL("libcuda.so.1"), f"sm_{major}{minor}", {}, {}
        if PACK.is_file() and self.architecture == ARCHITECTURE:
            with zipfile.ZipFile(PACK) as packed:
                self._ready = {name: packed.read(name) for name in packed.namelist()}

    def binary(self, source, constants):
        """(이름, 컴파일한 것). 이미지를 만들 때 컴파일해 둔 것이 있으면 그것을 쓴다."""
        text, name = _written(source, constants)
        return name, self._ready.get(name) or _compile(text, self.architecture)

    def __call__(self, source, constants):
        _, name = _written(source, constants)
        if name not in self._made:
            self._made[name] = Kernel(self.cuda, self.binary(source, constants)[1], constants)
        return self._made[name]


class Wanted:
    """Bench 대신 넣어 어떤 커널을 쓰는지만 적는다. 엔진을 meta 장치에서 한 번 돌리면 GPU 없이 목록이 나온다."""

    def __init__(self):
        self.kernels = []

    def __call__(self, source, constants):
        self.kernels.append((source, constants))

        def nothing(*_, blocks=None):
            pass
        nothing.constants = constants
        return nothing

    def launch(self, *_):
        """Kernels 대신 넣을 수도 있게 한다. 그 커널은 소스 하나(SOURCE)에 모두 있어 따로 적지 않는다."""


class Kernels:
    """컴파일한 커널을 현재 장치에 올려 둔다. 이 객체가 살아 있는 동안만 기록한 CUDA 그래프를 다시 쓸 수 있다."""

    def __init__(self, bench):
        self._cuda, (_, self._binary) = bench.cuda, bench.binary(SOURCE, {})
        self._module, self._functions = _Pointer(), {}
        _call(self._cuda, "cuModuleLoadData", ctypes.byref(self._module), self._binary)
        for name in NAMES:
            function = _Pointer()
            _call(self._cuda, "cuModuleGetFunction", ctypes.byref(function), self._module, name.encode())
            self._functions[name] = function

    def launch(self, name, count, *args):
        """count개 스레드로 커널을 올린다."""
        _launch(self._cuda, self._functions[name], (count + BLOCK - 1) // BLOCK, BLOCK, args)
