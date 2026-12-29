"""합성곱 밖의 계산을 묶은 커널. 검출의 후보 요약과 상자 한 칸, 사람 잘라내기, 관절 모델의 뒤쪽 전체를 계산한다.

식은 fused_engine의 summarize·Boxes.near·Tail·locate와 joint_stability.candidates 그대로이고 더하는 순서만 다르다.
PyTorch 연산 수십 개를 하나씩 하면 연산마다 GPU 메모리를 읽고 쓰고, 작은 연산이라도 앞 연산이 끝나기를 기다린다.
"""
import ctypes

import numpy as np
import torch

if __package__:
    from . import fused_conv, fused_graph, joint_stability
    from .fused_conv import HEAD, constants
else:
    import fused_conv
    import fused_graph
    import joint_stability
    from fused_conv import HEAD, constants


JOINTS, AXES = 133, (576, 768, 576)                         # 관절 수와 x·y·z 축의 칸 수
CELLS, FIRST = 8400, 6400                                   # 세 레벨의 칸 수와 보폭 8의 칸 수


# ── 검출 요약 ──
# 점수를 크기 순서가 같은 정수로 바꾸고 아래 32비트에 칸 번호를 뒤집어 넣는다. 점수가 같으면 앞 칸이 이긴다.
KEYS = r'''
typedef unsigned long long u64;
#define EACH_BLOCK 160
DEV u64 key_of(float v, int at) {
  u32 u = __float_as_uint(v);
  u = (u >> 31) ? ~u : (u | 0x80000000u);
  return ((u64)u << 32) | (0xffffffffu - (u32)at);
}
DEV float value_of(u64 k) { u32 u = (u32)(k >> 32); return __uint_as_float((u >> 31) ? (u & 0x7fffffffu) : ~u); }
DEV int cell_of(u64 k) { return (int)(0xffffffffu - (u32)k); }
DEV const float* level_of(const float* s0, const float* s1, const float* s2, int cell, int* at) {
  if (cell >= 8000) { *at = cell - 8000; return s2; }
  if (cell >= 6400) { *at = cell - 6400; return s1; }
  *at = cell; return s0;
}
'''
# 사람 점수(분류 0)의 1·2위 칸과 보폭 32의 최고점을 원자 연산으로 모은다. 블록마다 160칸을 본다.
# tally는 [1위, 2위, 보폭 32의 1위, (후보 수, 비유한 값이 있는지)]이다.
TOP = HEAD + KEYS + r'''
extern "C" __global__ void run(const float* s0, const float* s1, const float* s2, u64* tally, int start) {
  __shared__ u64 one[THREADS], two[THREADS];
  int t = threadIdx.x, cell = start + blockIdx.x * EACH_BLOCK + t, at;
  u64 a = 0;
  if (t < EACH_BLOCK && cell < 8400) { const float* s = level_of(s0, s1, s2, cell, &at); a = key_of(s[at * 80], cell); }
  one[t] = a; two[t] = 0;
  for (int step = THREADS / 2; step > 0; step >>= 1) {
    __syncthreads();
    if (t < step) {
      u64 p = one[t], q = one[t + step], r = two[t], s = two[t + step];
      u64 high = p > q ? p : q, low = p > q ? q : p;
      r = r > s ? r : s;
      one[t] = high; two[t] = low > r ? low : r;
    }
  }
  if (t == 0) {
    if (start + (int)blockIdx.x * EACH_BLOCK >= 8000) atomicMax(tally + 2, one[0]);
    u64 old = atomicMax(tally, one[0]);
    u64 lost = old < one[0] ? old : one[0];
    atomicMax(tally + 1, lost > two[0] ? lost : two[0]);
  }
}
'''
# 기준(1위 - 1과 2위 가운데 작은 값, -1~8) 이상인 점수를 모든 분류에서 세고, 비유한 값이 있으면 표시한다.
COUNT = HEAD + KEYS + r'''
extern "C" __global__ void run(const float* s0, const float* s1, const float* s2, u64* tally, float* row, int start) {
  float first = value_of(tally[0]), second = value_of(tally[1]);
  float cutoff = min(max(min(first - 1.f, second), -1.f), 8.f);
  u32 count = 0, bad = 0;
  EACH_UNIT(u, EACH_BLOCK * 20) {
    int cell = start + blockIdx.x * EACH_BLOCK + u / 20, at;
    if (cell >= 8400) continue;
    const float* s = level_of(s0, s1, s2, cell, &at);
    float4 v = ((const float4*)s)[at * 20 + u % 20];
    float q[4] = {v.x, v.y, v.z, v.w};
    for (int i = 0; i < 4; i++) { count += q[i] >= cutoff; bad |= !(fabsf(q[i]) <= 3.4028235e38f); }
  }
  __shared__ u32 sum[2];
  if (threadIdx.x == 0) sum[0] = sum[1] = 0;
  __syncthreads();
  if (count) atomicAdd(sum, count);
  if (bad) atomicOr(sum + 1, 1u);
  __syncthreads();
  if (threadIdx.x == 0) {
    atomicAdd((u32*)(tally + 3), sum[0]);
    if (sum[1]) atomicOr((u32*)(tally + 3) + 1, 1u);
    if (blockIdx.x == 0) {
      row[0] = cell_of(tally[0]); row[1] = cell_of(tally[1]); row[3] = first; row[4] = second;
      row[9] = value_of(tally[2]);
    }
  }
}
'''
# 최고점 칸을 둘러싼 5×5에서 3×3 합성곱 두 번과 1×1 한 번을 FP32로 한다(Boxes.near). 3×3은 (창의 칸 9) × (입력 채널
# 다섯 묶음)으로 나눠 부분합을 만들고 다음 커널이 더해서 쓴다. 가중치는 [레벨 3][창 9][입력 320][출력 320]이다.
WHERE = r'''
#define WHERE \
  int cell = (int)row[0], level = (cell >= 6400) + (cell >= 8000), side = 80 >> level; \
  int at = cell - (level == 0 ? 0 : level == 1 ? 6400 : 8000), y0 = at / side, x0 = at % side;
'''
NEAR1 = HEAD + WHERE + r'''
extern "C" __global__ void run(const u16* f0, const u16* f1, const u16* f2, const float4* weight, const float* row,
                               float4* sums) {
  __shared__ float in[9][64];
  WHERE
  const u16* f = level == 0 ? f0 : level == 1 ? f1 : f2;
  int w = blockIdx.x / 5, part = blockIdx.x % 5, t = threadIdx.x;
  EACH_UNIT(u, 9 * 64) {
    int p = u / 64, c = u % 64, y = y0 + p / 3 + w / 3 - 2, x = x0 + p % 3 + w % 3 - 2;
    bool inside = y >= 0 && y < side && x >= 0 && x < side;
    in[p][c] = inside ? wide(f[(y * side + x) * 320 + part * 64 + c]) : 0.f;
  }
  __syncthreads();
  if (t >= 240) return;
  int g = t % 80, q = t / 80 * 3;
  const float4* W = weight + ((level * 9 + w) * 320 + part * 64) * 80 + g;
  float4 a[3];
  for (int i = 0; i < 3; i++) a[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int k = 0; k < 64; k++) {
    float4 v = W[k * 80];
    for (int i = 0; i < 3; i++) {
      float z = in[q + i][k];
      a[i].x += v.x * z; a[i].y += v.y * z; a[i].z += v.z * z; a[i].w += v.w * z;
    }
  }
  for (int i = 0; i < 3; i++) sums[(blockIdx.x * 9 + q + i) * 80 + g] = a[i];
}
'''
NEAR2 = HEAD + WHERE + r'''
extern "C" __global__ void run(const float* sums, const float* bias, const float4* weight, const float* row, float4* next) {
  __shared__ float in[64];
  WHERE
  int p = blockIdx.x / 5, part = blockIdx.x % 5, t = threadIdx.x, y = y0 + p / 3 - 1, x = x0 + p % 3 - 1;
  if (t < 64) {
    float s = bias[level * 320 + part * 64 + t];
    for (int b = 0; b < 45; b++) s += sums[(b * 9 + p) * 320 + part * 64 + t];
    in[t] = y >= 0 && y < side && x >= 0 && x < side ? silu(s) : 0.f;
  }
  __syncthreads();
  if (t >= 80) return;
  const float4* W = weight + ((level * 9 + p) * 320 + part * 64) * 80 + t;
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int k = 0; k < 64; k++) {
    float4 v = W[k * 80]; float z = in[k];
    a.x += v.x * z; a.y += v.y * z; a.z += v.z * z; a.w += v.w * z;
  }
  next[blockIdx.x * 80 + t] = a;
}
'''
NEAR3 = HEAD + WHERE + r'''
extern "C" __global__ void run(const float* next, const float* bias, const float* weight, const float* shift, float* row,
                               const u32* tally) {
  __shared__ float in[320], sum[64];
  WHERE
  int t = threadIdx.x;
  if (t < 320) {
    float s = bias[level * 320 + t];
    for (int b = 0; b < 45; b++) s += next[b * 320 + t];
    in[t] = silu(s);
  }
  __syncthreads();
  if (t < 64) {
    const float* W = weight + (level * 4 + t % 4) * 320; float s = 0.f;
    for (int c = t / 4; c < 320; c += 16) s += W[c] * in[c];
    sum[t] = s;
  }
  __syncthreads();
  if (t < 4) {
    float s = shift[level * 4 + t];
    for (int i = 0; i < 16; i++) s += sum[i * 4 + t];
    row[5 + t] = expf(s) * (float)(8 << level);
  }
  if (t == 4) row[2] = tally[7] ? -1.f : (float)tally[6];
}
'''

# ── 사람 잘라내기 ──
# 사진에서 사람 상자를 384×288로 잘라 RGB로 쓴다. OpenCV 4.10의 warpAffine(8비트 3채널, 선형, 바깥은 0)과 같은 고정
# 소수점 식이라 결과가 비트까지 같다. 좌표는 FP64로 구해 1/1024 단위로, 섞는 비율은 1/32 단위로 반올림한다. 곱하고
# 더하는 순서와 반올림을 맞추려고 곱셈과 덧셈을 하나로 합치지 않는 함수를 쓴다. m은 결과 화소에서 사진 화소로 가는 변환이다.
CROP = HEAD + r'''
DEV int near_(double v) { int r; asm("cvt.rni.s32.f64 %0, %1;" : "=r"(r) : "d"(v)); return r; }
DEV int clip(int v) { return v < -32768 ? -32768 : v > 32767 ? 32767 : v; }
DEV int place(double a, double b, double c, int x, int y) {
  return (near_(__dmul_rn(__dadd_rn(__dmul_rn(b, y), c), 1024.)) + 16 + near_(__dmul_rn(__dmul_rn(a, x), 1024.))) >> 5;
}
extern "C" __global__ void run(const unsigned char* image, int width, int height, int pitch, double m0, double m1, double m2,
                               double m3, double m4, double m5, unsigned char* out) {
  int x = blockIdx.x % 18 * 16 + threadIdx.x % 16, y = blockIdx.x / 18 * 16 + threadIdx.x / 16;
  int X = place(m0, m1, m2, x, y), Y = place(m3, m4, m5, x, y);
  int sx = clip(X >> 5), sy = clip(Y >> 5), fx = X & 31, fy = Y & 31, sum[3] = {512, 512, 512};
  for (int k = 0; k < 4; k++) {
    int px = sx + (k & 1), py = sy + (k >> 1), by = (k & 1 ? fx : 32 - fx) * (k >> 1 ? fy : 32 - fy);
    if (px < 0 || px >= width || py < 0 || py >= height) continue;
    const unsigned char* at = image + (long long)py * pitch + px * 3;
    for (int c = 0; c < 3; c++) sum[c] += at[c] * by;
  }
  unsigned char* to = out + (y * 288 + x) * 3;
  for (int c = 0; c < 3; c++) to[2 - c] = (unsigned char)(sum[c] >> 10);
}
'''
CROPPED = constants(8, 432)                                 # 384×288을 16×16 화소씩 나눈 블록 수


def backward(matrix):
    """사진 → 입력 변환을 CROP이 받는 입력 → 사진 변환으로 뒤집는다. 계산 순서는 OpenCV가 warpAffine 안에서 하는 것과 같다."""
    a, b, c, d, e, f = np.asarray(matrix, np.float64).reshape(-1).tolist()
    by = a * e - b * d
    by = 1. / by if by != 0 else 0.
    a, b, d, e = e * by, b * -by, d * -by, a * by
    return [ctypes.c_double(v) for v in (a, b, -a * c - b * f, d, e, -d * c - e * f)]

# ── 관절 모델의 뒤쪽 ──
# 줄마다 크기를 맞춘다. y[r] = x[r] · gain / max(‖x[r]‖·unit, 1e-5). 입력은 FP32이고 결과는 다음 행렬 곱에 쓸 FP16이다.
# WIDE까지 0으로 채운다. 워프 하나가 한 줄이다.
EVEN = HEAD + r'''
#define TURNS ((C + 31) / 32)
extern "C" __global__ void run(const float* x, u16* y, float unit, float gain) {
  int lane = threadIdx.x & 31, r = blockIdx.x * WP + (threadIdx.x >> 5);
  if (r >= 133) return;
  float v[TURNS], s = 0.f;
  for (int i = 0; i < TURNS; i++) { int c = i * 32 + lane; v[i] = c < C ? x[r * C + c] : 0.f; s += v[i] * v[i]; }
  for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
  float by = gain / fmaxf(sqrtf(s) * unit, 1e-5f);
  for (int i = 0; i * 32 + lane < WIDE; i++) y[r * WIDE + i * 32 + lane] = i < TURNS ? half(v[i] * by) : 0;
}
'''
# 관절끼리 견줘 섞는다. z(FP32 [관절][1152])의 끝 128개 b로 q = b·γ₀+β₀, k = b·γ₁+β₁을 만들고 A = max(q·kᵀ·over, 0)²,
# y = (A · z[512:1024]) × z[0:512]을 FP16 [관절][512]로 쓴다. 블록마다 관절 16개와 결과 128개를 맡는다. 곱은 FP16이고
# 누산은 FP32다. ROW는 채널 128개(256바이트)에 뱅크 충돌을 피할 32바이트를 더한 줄 간격이다. A는 144칸이라 그대로 288이다.
ATTEND = HEAD + r'''
#define ROW 288
DEV void ldm2(u32* d, u32 p) {
  asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];" : "=r"(d[0]), "=r"(d[1]) : "r"(p));
}
DEV void ldm2t(u32* d, u32 p) {
  asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16.trans {%0, %1}, [%2];" : "=r"(d[0]), "=r"(d[1]) : "r"(p));
}
DEV void put(unsigned char* to, float4 v) { *(uint2*)to = make_uint2(pack(v.x, v.y), pack(v.z, v.w)); }
DEV float4 bend(float4 b, float4 g, float4 s) {
  return make_float4(b.x * g.x + s.x, b.y * g.y + s.y, b.z * g.z + s.z, b.w * g.w + s.w);
}
extern "C" __global__ void run(const float* z, u32* y, const float4* gamma, const float4* shift, float over) {
  __shared__ __align__(16) unsigned char q[16 * ROW], k[136 * ROW], v[144 * ROW], a[16 * ROW];
  const float4 none = make_float4(0.f, 0.f, 0.f, 0.f);
  int t = threadIdx.x, warp = t >> 5, lane = t & 31, top = blockIdx.x / 4 * 16, part = blockIdx.x % 4;
  EACH_UNIT(u, 136 * 32) {
    int j = u / 32, c = u % 32; const float4* b = (const float4*)(z + j * 1152 + 1024);
    put(k + j * ROW + c * 8, j < 133 ? bend(b[c], gamma[32 + c], shift[32 + c]) : none);
  }
  EACH_UNIT(u, 16 * 32) {
    int j = top + u / 32, c = u % 32; const float4* b = (const float4*)(z + j * 1152 + 1024);
    put(q + u / 32 * ROW + c * 8, j < 133 ? bend(b[c], gamma[c], shift[c]) : none);
  }
  EACH_UNIT(u, 144 * 32) {
    int j = u / 32, c = u % 32;
    put(v + j * ROW + c * 8, j < 133 ? ((const float4*)(z + j * 1152 + 512 + part * 128))[c] : none);
  }
  if (t < 16) *(uint4*)(a + t * ROW + 272) = make_uint4(0, 0, 0, 0);
  __syncthreads();
  const u32 at_q = (u32)__cvta_generic_to_shared(q), at_k = (u32)__cvta_generic_to_shared(k);
  const u32 at_v = (u32)__cvta_generic_to_shared(v), at_a = (u32)__cvta_generic_to_shared(a);
  const u32 left = (lane & 15) * ROW + (lane >> 4) * 16;
  for (int g = warp; g < 17; g += THREADS / 32) {
    float d[4] = {0.f, 0.f, 0.f, 0.f}; u32 m[4], n[2];
    for (int s = 0; s < 8; s++) {
      ldm4(m, at_q + left + s * 32); ldm2(n, at_k + (g * 8 + (lane & 7)) * ROW + (lane >> 3 & 1) * 16 + s * 32);
      mma(d, m, n[0], n[1]);
    }
    for (int i = 0; i < 4; i++) { float e = fmaxf(d[i], 0.f) * over; d[i] = e * e; }
    for (int h = 0; h < 2; h++)
      *(u32*)(a + (lane / 4 + 8 * h) * ROW + (g * 8 + 2 * (lane & 3)) * 2) = pack(d[2 * h], d[2 * h + 1]);
  }
  __syncthreads();
  for (int g = warp; g < 16; g += THREADS / 32) {
    float d[4] = {0.f, 0.f, 0.f, 0.f}; u32 m[4], n[2];
    for (int s = 0; s < 9; s++) {
      ldm4(m, at_a + left + s * 32); ldm2t(n, at_v + (s * 16 + (lane & 15)) * ROW + g * 16);
      mma(d, m, n[0], n[1]);
    }
    for (int h = 0; h < 2; h++) {
      int r = top + lane / 4 + 8 * h, c = part * 128 + g * 8 + 2 * (lane & 3);
      if (r >= 133) continue;
      float2 u = ((const float2*)(z + r * 1152))[c / 2];
      y[(r * 512 + c) / 2] = pack(d[2 * h] * u.x, d[2 * h + 1] * u.y);
    }
  }
}
'''
# 관절·축마다 최고점 칸과, signals가 있으면 먼 둘째 봉우리와의 점수 차·거리를 구한다. 워프 하나가 축 하나, 블록이 관절
# 둘을 맡는다. 비유한 점수가 있는 관절은 NaN으로 쓴다. 서비스는 NaN이 하나라도 있으면 그 사진의 답을 쓰지 않는다.
LOCATE = HEAD + r'''
DEV bool broken(float v) { return (__float_as_uint(v) & 0x7f800000u) == 0x7f800000u; }
#define BEST(value, where) \
  for (int d = 16; d; d >>= 1) { \
    float q = __shfl_xor_sync(0xffffffffu, value, d); int j = __shfl_xor_sync(0xffffffffu, where, d); \
    if (q > value || (q == value && j < where)) { value = q; where = j; } \
  }
extern "C" __global__ void run(const float* g, float* cells, float* signals) {
  __shared__ float top[2][3], where[2][3];
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, slot = warp / 3, axis = warp % 3, joint = blockIdx.x * 2 + slot;
  const float nan = __uint_as_float(0x7fc00000u), inf = __uint_as_float(0x7f800000u);
  if (joint < 133) {
    int size = axis == 1 ? 768 : 576; const float* v = g + joint * 1920 + (axis == 0 ? 0 : axis == 1 ? 576 : 1344);
    float best = -inf; int first = 1 << 20, bad = 0;
    for (int i = lane; i < size; i += 32) { float q = v[i]; bad |= broken(q); if (q > best) { best = q; first = i; } }
    for (int d = 16; d; d >>= 1) bad |= __shfl_xor_sync(0xffffffffu, bad, d);
    BEST(best, first)
    if (lane == 0) { top[slot][axis] = bad ? nan : best; where[slot][axis] = (float)first; }
    if (signals) {
      float other = -inf; int second = 1 << 20;
      for (int i = lane; i < size; i += 32) {
        int far = i > first ? i - first : first - i;
        if (far <= FAR) continue;
        float q = v[i]; bool peak = (i == 0 || q > v[i - 1]) && (i + 1 == size || q >= v[i + 1]);
        if (peak && q > other) { other = q; second = i; }
      }
      BEST(other, second)
      if (lane == 0) {
        float* s = signals + (joint * 3 + axis) * 3; bool found = second < size;
        s[0] = found ? best - other : inf;
        s[1] = found ? (float)(first > second ? first - second : second - first) : 0.f;
        s[2] = (float)first;
      }
    }
  }
  __syncthreads();
  if (lane == 0 && joint < 133) {
    bool lost = false;
    for (int i = 0; i < 3; i++) lost |= broken(top[slot][i]);
    bool seen = top[slot][0] > 0.f && top[slot][1] > 0.f;
    cells[joint * 3 + axis] = lost ? nan : seen ? where[slot][axis] : -1.f;
  }
}
'''


class Found:
    """검출의 세 레벨 점수와 특징에서 fused_engine.summarize와 같은 한 줄을 만든다.

    점수는 화소마다 분류 80개가 이어진 FP32, 특징은 채널이 마지막인 FP16이다. levels는 fused_graph.branch의 결과다.
    """

    def __init__(self, levels, bench, device="cuda"):
        self.bench, self.device = bench, device
        # np.stack은 축을 바꾼 배열을 쌓을 때 메모리 순서도 바뀐 채로 둔다. 커널은 주소로 읽으므로 모양과 같은 순서로 맞춘다.
        put = lambda arrays: torch.tensor(np.ascontiguousarray(np.stack(arrays)), dtype=torch.float32, device=device)
        self.weight = [put([np.asarray(pairs[k][0]).transpose(2, 3, 1, 0) for _, pairs in levels]) for k in (0, 1)]
        self.weight.append(put([np.asarray(pairs[2][0]).reshape(4, 320) for _, pairs in levels]))
        self.bias = [put([np.asarray(pairs[k][1]) for _, pairs in levels]) for k in range(3)]

    def __call__(self, scores, features):
        """(사진, 10). 앞의 9개는 summarize의 한 줄이고 마지막은 보폭 32의 가장 높은 사람 점수다."""
        n, start = len(scores[2]), FIRST if scores[0] is None else 0
        rows, blocks = torch.empty((n, 10), device=self.device), -(-(CELLS - start) // 160)
        for t in scores:
            if t is not None and not (t.dtype == torch.float32 and t.is_contiguous(memory_format=torch.channels_last)):
                raise ValueError("점수가 놓인 순서나 정밀도가 커널이 읽는 것과 다릅니다.")
        for i in range(n):
            s, f = ([None if t is None else t[i] for t in part] for part in (scores, features))
            row, tally = rows[i], torch.zeros(4, dtype=torch.int64, device=self.device)
            sums, following = (torch.empty(45 * k * 320, device=self.device) for k in (9, 1))
            self.bench(TOP, constants(8, 53))(*s, tally, start, blocks=blocks)
            self.bench(COUNT, constants(10, 53))(*s, tally, row, start, blocks=blocks)
            self.bench(NEAR1, constants(8, 45))(*f, self.weight[0], row, sums)
            self.bench(NEAR2, constants(3, 45))(sums, self.bias[0], self.weight[1], row, following)
            self.bench(NEAR3, constants(10, 1))(following, self.bias[1], self.weight[2], self.bias[2], row, tally)
        return rows


class Posed:
    """관절 모델의 뒤쪽(fused_engine.Tail)과 locate·candidates를 묶은 커널로 계산한다.

    행렬 곱의 입력은 FP16으로 반올림하고 누산은 FP32로 한다. 가중치는 FP16 둘(윗자리와 나머지)로 나눠 곱해 FP32 수준을
    지킨다. 곱셈이 적은 부분이라 두 번 곱해도 시간이 거의 늘지 않는다.
    """
    # 행렬 곱의 타일: (한 번에 맡는 관절, 결과 채널 묶음, 워프 배치 WP·WN)
    TILES = dict(low=(16, 32, 1, 1), high=(16, 32, 1, 1), mix=(32, 128, 2, 4), back=(16, 64, 1, 2), out=(32, 160, 2, 4))

    def __init__(self, graph, bench, device="cuda"):
        self.bench, self.device = bench, device
        layers = self._read(graph)
        put = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)
        self.gamma, self.shift, self.scale = (put(layers.pop(k)) for k in ("gamma", "shift", "scale"))
        self.root, self.even = layers.pop("root"), {k: layers.pop(k + ".by") for k in ("low", "high", "mix")}
        self.layers = {}
        for name, w in layers.items():
            PH, NT, WP, WN = self.TILES[name]
            # 섞는 곱(mix)만 SiLU를 거친다. 되돌리는 곱(back)은 잔차를 배율과 곱해 더하고 FP16으로 쓴다.
            d = fused_conv.direct(*w.shape, JOINTS, 1, R=1, PH=PH, PW=1, NT=NT, WP=WP, WN=WN, CL=w.shape[0],
                                  RES=2 if name == "back" else 0, ACT=int(name == "mix"), TWO=1, SLIM=int(name == "back"))
            weight = fused_conv.pack_direct(np.ascontiguousarray(w.T, np.float32)[:, :, None, None], d)
            bias = self.scale if name == "back" else torch.zeros(w.shape[1] + 8, device=device)
            self.layers[name] = d, torch.tensor(weight, device=device), bias

    @staticmethod
    def _read(graph):
        """그래프를 거슬러 올라가며 가중치를 읽는다. 연산의 종류나 순서가 아는 것과 다르면 거부한다."""
        nodes, const = graph.nodes, graph.const

        def need(ok):
            if not ok:
                raise ValueError("관절 모델의 뒤쪽이 아는 구조와 다릅니다.")

        def number(name, op):
            """이 연산에 든 FP32 상수 하나."""
            found = [const[k] for k in nodes[name].input if k in const and const[k].dtype == np.float32]
            need(nodes[name].op_type == op and len(found) == 1)
            return found[0]

        def before(name, at=0):
            return nodes[name].input[at]

        def scaled(name):
            """MatMul(x / clip(‖x‖·unit, 1e-5) · gain, W)에서 (x의 이름, W, (unit, gain))을 읽는다."""
            weight, times = number(name, "MatMul"), before(name)
            gain, div = number(times, "Mul"), before(times)
            source, clip = before(div), before(div, 1)
            unit, floor = before(clip), before(clip, 1)
            norm = before(unit)
            need(nodes[div].op_type == "Div" and nodes[clip].op_type == "Clip" and not nodes[clip].input[2]
                 and abs(float(const[floor]) - 1e-5) < 1e-12)
            need(nodes[norm].op_type == "ReduceL2" and before(norm) == source)
            return source, weight, (float(number(unit, "Mul").reshape(-1)[0]), float(gain.reshape(-1)[0]))

        ends = [(number(k, "MatMul"), before(k)) for k in "xyz"]
        added = ends[0][1]
        need(all(k == added for _, k in ends) and nodes[added].op_type == "Add")
        rest, back = before(added), before(added, 1)
        joined, gated = before(rest), before(back)
        u, value = before(gated), before(gated, 1)
        need([nodes[k].op_type for k in (gated, u, value)] == ["Mul", "Split", "MatMul"])
        squared, v = before(value), before(value, 1)
        rectified = before(squared)
        divided = before(rectified)
        need(nodes[squared].op_type == "Mul" and list(nodes[squared].input) == [rectified] * 2)
        need(nodes[rectified].op_type == "Relu" and nodes[divided].op_type == "Div")
        product = before(divided)
        q, k = before(product), nodes[before(product, 1)]
        need(k.op_type == "Transpose" and nodes[q].op_type == nodes[k.input[0]].op_type == "Squeeze")
        halves = nodes[before(q)]
        need(halves.op_type == "Split" and list(halves.output) == [before(q), before(k.input[0])])
        shift, times = number(halves.input[0], "Add"), before(halves.input[0])
        gamma, wide = number(times, "Mul"), before(times)
        split = nodes[before(wide)]
        need(split.op_type == "Split" and list(split.output) == [u, v, before(wide)]
             and const[split.input[1]].tolist() == [512, 512, 128])
        active = nodes[split.input[0]]
        need(active.op_type == "Mul" and nodes[active.input[1]].op_type == "Sigmoid"
             and before(active.input[1]) == active.input[0])
        source, mix, mixed = scaled(active.input[0])
        need(source == joined and nodes[joined].op_type == "Concat")
        low, high = (scaled(name) for name in nodes[joined].input)
        need([before(low[0]), before(high[0])] == list(fused_graph.MAPS))
        out, turn = np.concatenate([w for w, _ in ends], 1), number(back, "MatMul")
        need([w.shape for w in (low[1], high[1], mix, turn, out)]
             == [(108, 128), (432, 128), (256, 1152), (512, 256), (256, sum(AXES))])
        # 입력 채널은 8의 배수여야 한다. 작은 특징맵은 108칸이라 네 칸을 0으로 채운다.
        return {"low": np.pad(low[1], ((0, 4), (0, 0))), "high": high[1], "mix": mix, "back": turn, "out": out,
                "low.by": low[2], "high.by": high[2], "mix.by": mixed, "scale": number(rest, "Mul"),
                "gamma": gamma.reshape(2, 128), "shift": shift.reshape(2, 128),
                "root": float(const[before(divided, 1)].reshape(-1)[0])}

    def _times(self, name, x, y, rest=None, wide=None, at=0):
        """x · W. 결과를 화소당 wide칸인 버퍼 y의 at번째 칸부터 쓴다."""
        d, weight, bias = self.layers[name]
        kernel = self.bench(fused_conv.direct_source(d), d)
        kernel(x, y, weight, bias, rest, (wide or d["N"]) // 8, at // 8)

    def _even(self, name, x, c):
        wide = -(-c // 8) * 8
        y = torch.empty(JOINTS * wide, dtype=torch.half, device=self.device)
        self.bench(EVEN, constants(4, 34, C=c, WIDE=wide))(x, y, *self.even[name])
        return y

    def __call__(self, maps, judged):
        """사진마다 관절의 칸(locate)과, judged이면 joint_stability.candidates의 값."""
        low, high = (maps[k] for k in fused_graph.MAPS)
        n = len(low)
        cells = torch.empty((n, JOINTS, 3), device=self.device)
        signals = torch.empty((n, JOINTS, 3, 3), device=self.device) if judged else None
        kernel = self.bench(LOCATE, constants(6, 67, FAR=joint_stability.FAR))
        for i in range(n):
            # 채널 우선으로 놓인 값은 모양만 바꾸면 메모리의 순서가 그대로라 커널이 잘못 읽는다. 관절마다 한 줄로 다시 놓는다.
            axes = self.axes(*(t[i].float().reshape(JOINTS, -1).contiguous() for t in (low, high)))
            kernel(axes, cells[i], None if signals is None else signals[i])
        return (cells, signals) if judged else (cells,)

    def axes(self, low, high):
        """관절마다 x·y·z 축의 점수를 이어 붙인 (133, 1920)."""
        wide = lambda size, kind=torch.float32: torch.empty((JOINTS, size), dtype=kind, device=self.device)
        joined, mixed, axes = wide(256), wide(1152), wide(sum(AXES))
        gated, back = wide(512, torch.half), wide(256, torch.half)
        self._times("low", self._even("low", low, 108), joined, wide=256)
        self._times("high", self._even("high", high, 432), joined, wide=256, at=128)
        self._times("mix", self._even("mix", joined, 256), mixed)
        self.bench(ATTEND, constants(8, 36))(mixed, gated, self.gamma, self.shift, 1. / self.root)
        self._times("back", gated, back, rest=joined)
        self._times("out", back, axes)
        return axes
