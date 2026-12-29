"""텐서 코어로 직접 만든 합성곱 커널. 합성곱, 편향, 활성 함수, 잔차, 이어 붙일 자리에 쓰기를 커널 하나로 끝낸다.

곱은 FP16, 누산과 활성 함수는 FP32이고 가중치는 원본을 FP16으로 반올림한 값이다. cuDNN의 FP16 합성곱보다 빠른 까닭은
셋이다. 특징맵을 화소 타일로 나눠 창의 9칸이 공유 메모리에 한 번 올린 값을 함께 쓰고, 가중치는 레지스터에 놓일 순서로 미리
바꿔 두어 바로 읽고, 층 모양마다 L4에서 잰 가장 빠른 타일(fused_tiles.json)을 상수로 박아 곱셈 고리를 펼친다.

상수의 이름: C·N은 입력·출력 채널, H·W와 HO·WO는 입력과 출력의 크기, R은 창, S는 보폭이다. 블록 하나가 화소 PH×PW와 출력
채널 NT개를 맡고, 입력 채널은 CL개씩 공유 메모리에 올린다. 워프는 화소 쪽 WP개, 채널 쪽 WN개로 나누고 워프마다 화소
16×MB개와 채널 8×NB개를 누산한다. ACT는 활성 함수, RES는 잔차가 있는지다.
"""
import numpy as np


HEAD = r'''
typedef unsigned short u16; typedef unsigned int u32;
#define DEV static __device__ __forceinline__
DEV float wide(u16 h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
DEV u16 half(float f) { u16 h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
DEV float power2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEV float inverse(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEV u32 pack(float a, float b) { return (u32)half(a) | ((u32)half(b) << 16); }
DEV float silu(float x) { return x * inverse(1.f + power2(-1.4426950408889634f * x)); }
#ifndef ACT
#define ACT 1                                               // 0은 없음, 1은 SiLU, 2는 ReLU
#endif
DEV float active(float x) { return ACT == 1 ? silu(x) : ACT == 2 ? (x > 0.f ? x : 0.f) : x; }
// 활성 함수를 거친 값을 FP16으로 바꾼다. SiLU의 최솟값(-0.2785) 근처에는 값이 몰려 있어, 가장 가까운 쪽으로만 반올림하면
// 모두 같은 쪽으로 어긋나고 그 치우침이 다음 층들에 쌓인다. 그래서 버릴 13자리에 입력의 아랫자리를 더한 뒤 잘라, 올릴지
// 내릴지를 버리는 몫에 비례한 비율로 나눈다(확률적 반올림). 난수를 쓰지 않아 같은 입력에는 늘 같은 답이 나온다. FP16의
// 범위를 넘으면 무한대로 두어 서비스가 알아채게 한다.
DEV u32 settle(float x) {
  float y = active(x); u16 h;
  if (ACT != 1) return half(y);
  y = y < 65504.f ? __uint_as_float(__float_as_uint(y) + (__float_as_uint(x) & 8191)) : __uint_as_float(0x7F800000);
  asm("cvt.rz.f16.f32 %0, %1;" : "=h"(h) : "f"(y));
  return h;
}
DEV u32 settle2(float a, float b) { return settle(a) | settle(b) << 16; }
DEV void ldm4(u32* d, u32 p) {
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];"
    : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(p));
}
// d(16×8, FP32) += a(16×16) × b(16×8). 레인 t는 a의 (t/4, 2(t%4))·(+8행)·(+8열)·(둘 다), b의 (열 t/4, 2(t%4))·(+8),
// d의 (t/4, 2(t%4))·(+8행)을 든다.
DEV void mma(float* d, const u32* a, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}
// 전역 메모리에서 공유 메모리로 레지스터를 거치지 않고 복사한다. commit으로 묶고 wait_all로 기다린다.
DEV void fetch(u32 to, const void* from) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(to), "l"(from));
}
DEV void commit() { asm volatile("cp.async.commit_group;"); }
DEV void wait_all() { asm volatile("cp.async.wait_all;"); }
#define THREADS (32 * WP * WN)
#define EACH_UNIT(u, count) for (int u = threadIdx.x; u < (count); u += THREADS)
#define P (PH * PW)
#define TILES_Y ((HO + PH - 1) / PH)
#define TILES_X ((WO + PW - 1) / PW)
#define GROUPS ((N + NT - 1) / NT)
// 공유 메모리에서 화소 사이의 간격(바이트). ldmatrix 한 번이 읽는 화소 16개가 뱅크 32개(128바이트)에 고르게 흩어지게 한다.
#define RAW (CL * 2)
#define PITCH (RAW % 64 == 0 ? RAW + 32 : RAW)
#define UNITS ((P * (NT / 8) + THREADS - 1) / THREADS)

// 마무리에 쓸 편향은 커널이 시작할 때, 잔차는 계산이 끝나기 전에 미리 읽어 기다리는 시간을 숨긴다.
#define READ_BIAS \
  float2 shift_[NB]; \
  for (int nb = 0; nb < NB; nb++) { \
    int n = nt * NT + (wn * NB + nb) * 8 + (lane & 3) * 2; \
    shift_[nb] = n < N ? ((const float2*)bias)[n / 2] : make_float2(0.f, 0.f); \
  }
#define PLACE_OF(u) \
  int m = (u) / (NT / 8), g = (u) % (NT / 8) + nt * (NT / 8), oy = ty * PH + m / PW, ox = tx * PW + m % PW; \
  bool inside = (u) < P * (NT / 8) && oy < HO && ox < WO && g < N / 8; long long at = (long long)(oy * WO + ox);
#define READ_REST \
  uint4 rest_[UNITS]; \
  if (RES) for (int k = 0; k < UNITS; k++) { \
    PLACE_OF((int)threadIdx.x + k * THREADS) \
    if (inside) rest_[k] = rest[at * (N / 8) + g]; \
  }
#define PLUS(a, b) pack(wide((u16)(a)) + wide((u16)(b)), wide((u16)((a) >> 16)) + wide((u16)((b) >> 16)))
// 공유 메모리에 화소별로 모은 결과에 잔차를 더해 결과 버퍼에 쓴다.
#define EMIT \
  __syncthreads(); \
  for (int k = 0; k < UNITS; k++) { \
    int u = (int)threadIdx.x + k * THREADS; \
    PLACE_OF(u) \
    if (!inside) continue; \
    uint4 v = *(uint4*)(pool + u * 16); \
    if (RES) { uint4 r = rest_[k]; v = make_uint4(PLUS(v.x, r.x), PLUS(v.y, r.y), PLUS(v.z, r.z), PLUS(v.w, r.w)); } \
    y[at * p8 + o8 + g] = v; \
  }
// 합성곱 커널의 인자. 특징맵은 채널이 마지막인 FP16이고, 결과는 화소당 채널이 p8 * 8개인 버퍼의 o8 * 8번째부터 쓴다.
#define ARGUMENTS const char* x, uint4* y, const uint4* weight, const float* bias, const uint4* rest, int p8, int o8
#define WHERE_AM_I \
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wp = warp % WP, wn = warp / WP;
'''

# 창 R×R 합성곱. 곱셈 고리(LOOP)는 direct_source가 펼쳐 넣는다. KSPLIT이면 입력 채널을 블록끼리 나눠 부분합만 쓰고(JOIN이
# 더한다), TWO이면 가중치를 FP16 둘(윗자리와 나머지)로 나눠 곱해 FP32 수준을 지킨다. 그때 결과는 FP32이고 SLIM이면 FP16이다.
# TWO의 RES가 2이면 bias는 잔차에 곱할 배율이다.
DIRECT = HEAD + r'''
#define IH ((PH - 1) * S + R)
#define IW ((PW - 1) * S + R)
#define STEPS (R * ((R * CL + 15) / 16))
#define PAIRS (TWO ? STEPS : (STEPS + 1) / 2)
#define PARTS (KSPLIT ? C / CL : 1)
#define CHUNKS (KSPLIT ? 1 : C / CL)
#define SLOTS (CHUNKS > 1 ? 2 : 1)
#define SPARE (R * CL % 16 ? 16 : 0)      // 마지막 걸음이 넘겨 읽는 8채널 자리. 남은 값이 NaN이면 0을 곱해도 NaN이라 0으로 채운다
#define ISIZE (IH * IW * PITCH + SPARE)
#define CELLS (IH * IW * (CL / 8))
#define PIECES ((CELLS + THREADS - 1) / THREADS)
#define OSIZE (KSPLIT || TWO ? 16 : 16 * WP * MB * NT * 2)
#define POOL (SLOTS * ISIZE + 16 > OSIZE ? SLOTS * ISIZE + 16 : OSIZE)

extern "C" __global__ void run(ARGUMENTS) {
  __shared__ __align__(16) unsigned char pool[POOL];
  const u32 base = (u32)__cvta_generic_to_shared(pool);
  int part = blockIdx.x % PARTS, whole = blockIdx.x / PARTS;
  int tile = whole / GROUPS, nt = whole % GROUPS, ty = tile / TILES_X, tx = tile % TILES_X;
  WHERE_AM_I
  x += part * CL * 2;

  // 이 스레드가 맡은 16바이트(채널 8개)들의 자리. 사진 밖은 처음 한 번만 0으로 채운다.
  int to[PIECES], source[PIECES];
  for (int k = 0; k < PIECES; k++) {
    int u = threadIdx.x + k * THREADS, at = u / (CL / 8), g = u % (CL / 8);
    int iy = ty * PH * S - PAD + at / IW, ix = tx * PW * S - PAD + at % IW;
    bool cell = u < CELLS, inside = cell && iy >= 0 && iy < H && ix >= 0 && ix < W;
    to[k] = at * PITCH + g * 16;
    source[k] = inside ? ((iy * W + ix) * C + g * 8) * 2 : -1;
    if (inside) fetch(base + to[k], x + source[k]);
    else if (cell) for (int s = 0; s < SLOTS; s++) *(uint4*)(pool + s * ISIZE + to[k]) = make_uint4(0, 0, 0, 0);
  }
  commit();
  if (SPARE && threadIdx.x < SLOTS) *(uint4*)(pool + (threadIdx.x + 1) * ISIZE - 16) = make_uint4(0, 0, 0, 0);
  READ_BIAS

  float acc[MB][NB][4];
  for (int i = 0; i < MB; i++) for (int j = 0; j < NB; j++) for (int k = 0; k < 4; k++) acc[i][j][k] = 0.f;
  u32 from[MB];
  for (int i = 0; i < MB; i++) {
    int m = (wp * MB + i) * 16 + (lane & 15);
    from[i] = base + (m < P ? (m / PW * S * IW + m % PW * S) * PITCH : 0) + (lane >> 4) * 16;
  }
  const uint4* w = weight + ((long long)(nt * WN + wn) * (PARTS * CHUNKS) + part) * (PAIRS * NB * 32) + lane;
  uint4 v[3][NB];
  for (int j = 0; j < NB; j++) { v[0][j] = w[j * 32]; v[1][j] = w[(NB + j) * 32]; }

#pragma unroll 1
  for (int chunk = 0; chunk < CHUNKS; chunk++) {
    const char* next = x + (chunk + 1) * CL * 2;
    u32 here = (chunk % SLOTS) * ISIZE, there = base + (1 - chunk % SLOTS) * ISIZE;
    bool more = chunk + 1 < CHUNKS;
    u32 a[2][MB][4];
    wait_all();
    __syncthreads();
    LOOP
    w += PAIRS * NB * 32;
  }
#define EACH_SUM \
  for (int nb = 0; nb < NB; nb++) for (int mb = 0; mb < MB; mb++) for (int h = 0; h < 2; h++)
#define SUM_PLACE \
  int n = (wn * NB + nb) * 8 + (lane & 3) * 2, m = (wp * MB + mb) * 16 + (lane >> 2) + 8 * h; \
  int oy = ty * PH + m / PW, ox = tx * PW + m % PW; \
  float2 sum = make_float2(acc[mb][nb][2 * h], acc[mb][nb][2 * h + 1]);
#if KSPLIT                                                  // 편향 없는 부분합 [조각][화소][채널]
  EACH_SUM {
    SUM_PLACE
    if (m < P && oy < HO && ox < WO)
      ((float2*)y)[((long long)(part * HO * WO + oy * WO + ox) * NT + n) / 2] = sum;
  }
#elif TWO
  EACH_SUM {
    SUM_PLACE
    n += nt * NT;
    if (m >= P || oy >= HO || ox >= WO || n >= N) continue;
    long long at = (long long)(oy * WO + ox);
    float2 b = shift_[nb];
    if (RES == 2) { float2 r = ((const float2*)rest)[(at * N + n) / 2]; b.x *= r.x; b.y *= r.y; }
    sum.x = active(sum.x + b.x); sum.y = active(sum.y + b.y);
    at = (at * p8 + o8) * 8 + n;
    if (SLIM) ((u32*)y)[at / 2] = pack(sum.x, sum.y); else ((float2*)y)[at / 2] = sum;
  }
#else
  READ_REST
  __syncthreads();
  EACH_SUM {
    SUM_PLACE
    *(u32*)(pool + (m * NT + n) * 2) = settle2(sum.x + shift_[nb].x, sum.y + shift_[nb].y);
  }
  EMIT
#endif
}
'''

# 채널마다 따로 하는 R×R 합성곱 + SiLU. 스레드마다 채널 8개를 맡고 곱도 FP32로 한다. 가로로 이웃한 화소 네 개를 함께
# 계산해 읽은 입력과 형 변환을 나눠 쓴다. 가중치는 한 줄씩만 레지스터에 둔다.
THIN = HEAD + r'''
#define G (CL / 8)
#define IH (PH + R - 1)
#define IW (PW + R - 1)
#define K 4
#define CELLS (IH * IW * G)
DEV void split(float* f, uint4 v) {
  f[0] = wide((u16)v.x); f[1] = wide((u16)(v.x >> 16)); f[2] = wide((u16)v.y); f[3] = wide((u16)(v.y >> 16));
  f[4] = wide((u16)v.z); f[5] = wide((u16)(v.z >> 16)); f[6] = wide((u16)v.w); f[7] = wide((u16)(v.w >> 16));
}
extern "C" __global__ void run(ARGUMENTS) {
  __shared__ __align__(16) unsigned char pool[CELLS * 16];
  const u32 base = (u32)__cvta_generic_to_shared(pool);
  int part = blockIdx.x % (C / CL), tile = blockIdx.x / (C / CL), ty = tile / TILES_X, tx = tile % TILES_X;
  EACH_UNIT(u, CELLS) {
    int at = u / G, g = u % G, iy = ty * PH - R / 2 + at / IW, ix = tx * PW - R / 2 + at % IW;
    if (iy >= 0 && iy < H && ix >= 0 && ix < W)
      fetch(base + u * 16, x + (((long long)(iy * W + ix)) * C + part * CL + g * 8) * 2);
    else *(uint4*)(pool + u * 16) = make_uint4(0, 0, 0, 0);
  }
  commit();
  wait_all();
  __syncthreads();
  EACH_UNIT(unit, PH * (PW / K) * G) {
    int g = unit % G, whole = part * G + g, spot = unit / G, row = spot / (PW / K), x0 = spot % (PW / K) * K;
    const uint4* near = (const uint4*)pool + (row * IW + x0) * G + g;
    float a[K][8], w[R][8], f[8];
    for (int k = 0; k < K; k++) for (int e = 0; e < 8; e++) a[k][e] = bias[whole * 8 + e];
    for (int r = 0; r < R; r++) {
      for (int s = 0; s < R; s++) split(w[s], weight[(r * R + s) * (C / 8) + whole]);
      for (int i = 0; i < K + R - 1; i++) {
        split(f, near[(r * IW + i) * G]);
        for (int k = 0; k < K; k++) if (i - k >= 0 && i - k < R) for (int e = 0; e < 8; e++) a[k][e] += w[i - k][e] * f[e];
      }
    }
    int oy = ty * PH + row;
    for (int k = 0; k < K; k++) {
      int ox = tx * PW + x0 + k; const float* q = a[k];
      if (oy < H && ox < W) y[(long long)(oy * W + ox) * p8 + o8 + whole]
        = make_uint4(settle2(q[0], q[1]), settle2(q[2], q[3]), settle2(q[4], q[5]), settle2(q[6], q[7]));
    }
  }
}
'''

# DIRECT의 KSPLIT이 남긴 부분합 [조각][칸][채널 NT]를 더하고 편향과 활성 함수를 적용해 FP32 [채널][칸]으로 쓴다. 관절 특징은
# 뒤에서 관절마다 한 줄로 쓰므로 여기서 뒤집는다. 블록마다 칸 PH개를 맡는다.
JOIN = HEAD + r'''
extern "C" __global__ void run(const float4* sums, float* y, const float4* bias, int parts) {
  EACH_UNIT(u, PH * (NT / 4)) {
    int m = blockIdx.x * PH + u / (NT / 4), n = u % (NT / 4);
    if (m >= HO) continue;
    float4 s = bias[n];
    for (int p = 0; p < parts; p++) {
      float4 v = sums[((long long)p * HO + m) * (NT / 4) + n];
      s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    float q[4] = {s.x, s.y, s.z, s.w};
    for (int e = 0; e < 4; e++) if (n * 4 + e < N) y[(n * 4 + e) * HO + m] = active(q[e]);
  }
}
'''

# 화소(uint8, 3채널)를 정규화하면서 창 27칸을 한 줄로 펴고 3×3 합성곱(보폭 2) + SiLU를 계산한다.
FIRST = HEAD + r'''
#define LINE 64                                             // 한 화소의 창 27칸을 32칸(FP16)으로 채운 줄
extern "C" __global__ void run(const unsigned char* x, uint4* y, const uint4* weight, const float* bias, const float* mean,
                               const float* std) {
  __shared__ __align__(16) unsigned char pool[P * (NT * 2 > LINE ? NT * 2 : LINE)];
  const u32 base = (u32)__cvta_generic_to_shared(pool);
  int ty = blockIdx.x / TILES_X, tx = blockIdx.x % TILES_X, nt = 0, p8 = N / 8, o8 = 0; const uint4* rest = 0;
  const float over[3] = {1.f / std[0], 1.f / std[1], 1.f / std[2]};
  WHERE_AM_I
  EACH_UNIT(u, P * 4) {
    int m = u / 4, q = u % 4, top = (ty * PH + m / PW) * 2 - 1, left = (tx * PW + m % PW) * 2 - 1;
    u32 v[4] = {0, 0, 0, 0};
    for (int e = 0; e < 8; e++) {
      int k = q * 8 + e, r = top + k / 9, c = left + k % 9 / 3, d = k % 3;
      if (k < 27 && r >= 0 && r < H && c >= 0 && c < W)
        v[e / 2] |= (u32)half(((float)x[(r * W + c) * 3 + d] - mean[d]) * over[d]) << (e % 2 * 16);
    }
    *(uint4*)(pool + u * 16) = make_uint4(v[0], v[1], v[2], v[3]);
  }
  READ_BIAS
  uint4 w[NB];
  for (int j = 0; j < NB; j++) w[j] = weight[(wn * NB + j) * 32 + lane];
  float acc[MB][NB][4];
  __syncthreads();
  for (int i = 0; i < MB; i++) {
    u32 a[4], b[4], at = base + ((wp * MB + i) * 16 + (lane & 15)) * LINE + (lane >> 4) * 16;
    ldm4(a, at); ldm4(b, at + 32);
    for (int j = 0; j < NB; j++) {
      for (int k = 0; k < 4; k++) acc[i][j][k] = 0.f;
      mma(acc[i][j], a, w[j].x, w[j].y); mma(acc[i][j], b, w[j].z, w[j].w);
    }
  }
  READ_REST
  __syncthreads();
  for (int nb = 0; nb < NB; nb++) for (int mb = 0; mb < MB; mb++) for (int h = 0; h < 2; h++) {
    int n = (wn * NB + nb) * 8 + (lane & 3) * 2, m = (wp * MB + mb) * 16 + (lane >> 2) + 8 * h;
    float* c = acc[mb][nb] + 2 * h;
    *(u32*)(pool + (m * NT + n) * 2) = settle2(c[0] + shift_[nb].x, c[1] + shift_[nb].y);
  }
  EMIT
}
'''

# 최대 풀링 5를 세 번 거듭한 값(5·9·13)을 원래 값과 함께 이어 붙인다. 고르기만 하므로 원래 방식과 값이 같다. 블록 하나가
# 채널 CL개의 화면 전체를 맡는다.
PYRAMID = HEAD + r'''
#define G (CL / 8)
#define ALL (H * W * G)
DEV u32 most(u32 a, u32 b) { u32 c; asm("max.f16x2 %0, %1, %2;" : "=r"(c) : "r"(a), "r"(b)); return c; }
DEV uint4 most(uint4 a, uint4 b) { return make_uint4(most(a.x, b.x), most(a.y, b.y), most(a.z, b.z), most(a.w, b.w)); }
extern "C" __global__ void run(const uint4* x, uint4* y, int p8) {
  __shared__ uint4 pool[2][ALL];
  int part = blockIdx.x;
#define SPOT int m = u / G, g = u % G, r = m / W, c = m % W; long long at = (long long)m * p8 + part * G + g;
  EACH_UNIT(u, ALL) { SPOT uint4 v = x[(long long)m * (C / 8) + part * G + g]; pool[0][u] = v; y[at] = v; }
  __syncthreads();
  for (int k = 1; k < 4; k++) {
    EACH_UNIT(u, ALL) {
      SPOT uint4 v = pool[0][u];
      for (int d = 1; d < 3; d++) {
        if (c >= d) v = most(v, pool[0][u - d * G]);
        if (c + d < W) v = most(v, pool[0][u + d * G]);
      }
      pool[1][u] = v;
    }
    __syncthreads();
    EACH_UNIT(u, ALL) {
      SPOT uint4 v = pool[1][u];
      for (int d = 1; d < 3; d++) {
        if (r >= d) v = most(v, pool[1][u - d * W * G]);
        if (r + d < H) v = most(v, pool[1][u + d * W * G]);
      }
      pool[0][u] = v; y[at + k * (C / 8)] = v;
    }
    __syncthreads();
  }
}
'''

# 채널 주의: ① 화면 평균(FP32)을 블록마다 나눠 더하고 ② 행렬을 곱해 배율을 만든다. 곱하는 것은 fused_kernels의 scale이다.
# MEAN의 블록은 화소 PW개를, 스레드는 채널 8개를 맡는다. GAIN의 블록은 출력 채널 NT개를 맡고 스레드는 입력 채널을 나눠 더한다.
MEAN = HEAD + r'''
extern "C" __global__ void run(const uint4* x, float* sums) {
  __shared__ float part[8][C];
  int warps = THREADS / (C / 8), g = threadIdx.x % (C / 8), row = threadIdx.x / (C / 8);
  float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int m = blockIdx.x * PW + row; m < min((blockIdx.x + 1) * PW, H * W); m += warps) {
    uint4 v = x[(long long)m * (C / 8) + g];
    a[0] += wide((u16)v.x); a[1] += wide((u16)(v.x >> 16)); a[2] += wide((u16)v.y); a[3] += wide((u16)(v.y >> 16));
    a[4] += wide((u16)v.z); a[5] += wide((u16)(v.z >> 16)); a[6] += wide((u16)v.w); a[7] += wide((u16)(v.w >> 16));
  }
  for (int k = 0; k < 8; k++) part[row][g * 8 + k] = a[k];
  __syncthreads();
  if (row == 0) for (int k = 0; k < 8; k++) {
    float s = 0;
    for (int r = 0; r < warps; r++) s += part[r][g * 8 + k];
    sums[blockIdx.x * C + g * 8 + k] = s;
  }
}
'''
GAIN = HEAD + r'''
extern "C" __global__ void run(const float* sums, float* gain, const float* weight, const float* bias, int parts, float alpha,
                               float beta) {
  __shared__ float mean[C];
  EACH_UNIT(c, C) {
    float s = 0;
    for (int p = 0; p < parts; p++) s += sums[p * C + c];
    mean[c] = s / (float)(H * W);
  }
  __syncthreads();
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int n = warp; n < NT; n += THREADS / 32) {
    int out = blockIdx.x * NT + n;
    if (out >= C) break;
    const float4* w = (const float4*)(weight + (long long)out * C); float s = 0;
    for (int c = lane; c < C / 4; c += 32) {
      float4 q = w[c]; const float* a = mean + c * 4;
      s += q.x * a[0] + q.y * a[1] + q.z * a[2] + q.w * a[3];
    }
    for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
    if (lane == 0) { float g = (s + bias[out]) * alpha + beta; gain[out] = g < 0.f ? 0.f : g > 1.f ? 1.f : g; }
  }
}
'''


def _up(a, b):
    return -(-a // b)


def constants(WP, BLOCKS, **more):
    """타일을 나누지 않는 커널의 상수. 스레드는 WP × 32개이고, HEAD가 쓰는 나머지 이름은 아무 값으로 채운다."""
    return {**dict.fromkeys(("C", "N", "CL", "NT"), 8), **dict.fromkeys(("WN", "PH", "PW", "HO", "WO", "MB", "NB"), 1),
            "WP": WP, "BLOCKS": BLOCKS, **more}


def _checked(d):
    if d["NB"] * 8 * d["WN"] != d["NT"] or d["C"] % d["CL"] or d["CL"] % 8 or d["N"] % 8 and not d.get("KSPLIT"):
        raise ValueError(f"이 층에는 쓸 수 없는 타일입니다. {d}")
    return d


def direct(C, N, H, W=1, R=3, S=1, PH=8, PW=8, NT=64, WP=2, WN=4, CL=None, RES=0, ACT=1, TWO=0, SLIM=0, KSPLIT=0):
    """DIRECT의 상수."""
    pad, CL = R // 2, CL or C
    HO, WO = (H + 2 * pad - R) // S + 1, (W + 2 * pad - R) // S + 1
    NT = _up(N, 8 * WN) * 8 * WN if KSPLIT else NT
    blocks = _up(HO, PH) * _up(WO, PW) * _up(N, NT) * (C // CL if KSPLIT else 1)
    return _checked(dict(C=C, N=N, H=H, W=W, R=R, S=S, PAD=pad, HO=HO, WO=WO, PH=PH, PW=PW, NT=NT, WP=WP, WN=WN, CL=CL,
                         MB=_up(PH * PW, 16 * WP), NB=NT // (8 * WN), RES=RES, ACT=ACT, TWO=TWO, SLIM=SLIM, KSPLIT=KSPLIT,
                         BLOCKS=blocks))


def thin(C, H, W, R, PH, PW, CL, WP):
    """THIN의 상수."""
    if C % CL or PW % 4:
        raise ValueError("이 층에는 쓸 수 없는 타일입니다.")
    return dict(C=C, N=C, H=H, W=W, HO=H, WO=W, R=R, PH=PH, PW=PW, NT=CL, CL=CL, WP=WP, WN=1, MB=1, NB=1, RES=0,
                BLOCKS=_up(H, PH) * _up(W, PW) * (C // CL))


def first(N, H, W, PH, PW, WP):
    """FIRST의 상수."""
    return _checked(dict(C=16, N=N, H=H, W=W, HO=H // 2, WO=W // 2, PH=PH, PW=PW, NT=N, WP=WP, WN=1, MB=_up(PH * PW, 16 * WP),
                         NB=N // 8, CL=16, RES=0, BLOCKS=_up(H // 2, PH) * _up(W // 2, PW)))


def _prefetch(s, steps, pieces, slot, issued):
    """다음 채널 묶음을 다른 자리로 올리는 줄들. 앞쪽 4분의 3 걸음에 고루 나눠, 묶음이 끝날 때는 이미 와 있게 한다."""
    due = min(pieces, _up((s + 1) * pieces, max(1, steps * 3 // 4)))
    lines = [f"if (more && source[{k}] >= 0) fetch({slot} + to[{k}], next + source[{k}]);" for k in range(issued, due)]
    return lines + ["commit();"] * (due == pieces > issued), due


def direct_source(d):
    """DIRECT의 곱셈 고리를 층 모양에 맞춰 펼친다. 걸음마다 입력 채널 16개를 곱하고, 가중치는 두 쌍 앞서 읽는다."""
    R, S, CL, two = d["R"], d["S"], d["CL"], d["TWO"]
    ih, iw, raw = (d["PH"] - 1) * S + R, (d["PW"] - 1) * S + R, CL * 2
    pitch = raw + 32 if raw % 64 == 0 else raw
    row = _up(R * CL, 16)
    steps, chunks = R * row, 1 if d["KSPLIT"] else d["C"] // CL
    pairs, pieces = steps if two else _up(steps, 2), _up(ih * iw * CL // 8, 32 * d["WP"] * d["WN"])

    def off(s):
        """s번째 걸음의 입력이 있는 자리. 채널이 16의 배수가 아니면 창의 한 줄을 이어진 채널로 보고 16개씩 끊는다."""
        r, j = divmod(s, row)
        return r * iw * pitch + j * 32 if CL % 16 else (r * iw + j // (CL // 16)) * pitch + j % (CL // 16) * 32

    each, text, issued = "for (int i = 0; i < MB; i++)", [], 0
    text.append(f"{each} ldm4(a[0][i], from[i] + here + {off(0)});")
    for s in range(steps):
        p, second = (s, 0) if two else divmod(s, 2)
        if s + 1 < steps:
            text.append(f"{each} ldm4(a[{(s + 1) % 2}][i], from[i] + here + {off(s + 1)});")
        if not second:
            text.append(f"for (int j = 0; j < NB; j++) v[{(p + 2) % 3}][j] = w[({p + 2} * NB + j) * 32];")
        if chunks > 1:
            lines, issued = _prefetch(s, steps, pieces, "there", issued)
            text += lines
        for x, y in (("x", "y"), ("z", "w")) if two else ((("z", "w") if second else ("x", "y")),):
            text.append(f"for (int j = 0; j < NB; j++) {each} "
                        f"mma(acc[i][j], a[{s % 2}][i], v[{p % 3}][j].{x}, v[{p % 3}][j].{y});")
    if pairs % 3:                                           # 다음 묶음이 v[0]부터 쓰도록 자리를 맞춘다
        text.append(f"for (int j = 0; j < NB; j++) {{ uint4 q = v[{pairs % 3}][j], r = v[{(pairs + 1) % 3}][j]; "
                    "v[0][j] = q; v[1][j] = r; }")
    return DIRECT.replace("    LOOP\n", "    " + "\n    ".join(text) + "\n")


def _lanes(w):
    """[묶음][NB][8채널][쌍][2][16]을 커널이 읽는 [묶음][쌍][NB][레인][걸음 2][절반 2][2]의 FP16으로 바꾼다.

    두 쌍 앞서 읽는 고리가 배열 끝을 넘겨 읽으므로 두 쌍만큼 0을 덧댄다.
    """
    groups, nb, _, pairs, _, _ = w.shape
    w = w.astype(np.float16).transpose(0, 3, 1, 2, 4, 5).reshape(groups, pairs, nb, 8, 2, 2, 4, 2)
    w = np.ascontiguousarray(w.transpose(0, 1, 2, 3, 6, 4, 5, 7)).reshape(-1)
    return np.concatenate([w, np.zeros(2 * nb * 32 * 8, np.float16)])


def pack_direct(weight, d):
    """[N][C][R][R] 가중치를 DIRECT가 읽는 [출력 채널 묶음][입력 채널 묶음][걸음 쌍] 순서로 바꾼다."""
    N, C, R, CL, NB, WN = (d[k] for k in ("N", "C", "R", "CL", "NB", "WN"))
    weight, row, chunks = np.asarray(weight, np.float32), _up(R * CL, 16), C // CL
    steps, groups = R * row, _up(N, d["NT"]) * WN
    # [출력][입력 채널 묶음][창의 줄][가로 칸 × 채널]을 채널 16개씩 끊는다.
    w = weight.transpose(0, 2, 3, 1).reshape(N, R, R, chunks, CL).transpose(0, 3, 1, 2, 4).reshape(N, chunks, R, R * CL)
    w = np.pad(w, ((0, groups * NB * 8 - N), (0, 0), (0, 0), (0, row * 16 - R * CL)))
    w = w.reshape(groups * NB * 8, chunks, steps, 1, 16)
    if d["TWO"]:
        # 걸음마다 FP16으로 반올림한 값과, 반올림하며 버린 나머지를 한 쌍으로 둔다.
        high = w.astype(np.float16).astype(np.float32)
        w = np.concatenate([high, w - high], 3)
    else:
        w = np.pad(w[:, :, :, 0], ((0, 0), (0, 0), (0, steps % 2), (0, 0))).reshape(groups * NB * 8, chunks, -1, 2, 16)
    return _lanes(w.reshape(groups, NB, 8, -1, 2, 16))


def pack_thin(weight):
    """[C][1][R][R] → [창의 칸][채널] FP16. 이웃한 스레드가 이웃한 채널을 읽는다."""
    weight = np.asarray(weight, np.float32)
    return np.ascontiguousarray(weight.reshape(len(weight), -1).T.astype(np.float16)).reshape(-1)


def pack_first(weight, d):
    """[N][3][3][3]을 창의 27칸(줄, 칸, 채널 순서)에 0을 덧댄 32칸으로 펴서 FIRST가 읽는 순서로 바꾼다."""
    w = np.asarray(weight, np.float32).transpose(0, 2, 3, 1).reshape(d["N"], 27)
    return _lanes(np.pad(w, ((0, 0), (0, 5))).reshape(1, d["NB"], 8, 1, 2, 16))
