// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Both multiplies of a routed expert for up to 48 rows of a prompt chunk in one
// block (Volta, MXFP4 QPN weights, H = 768, I = 1024).
//   - W1's result (96 KiB for 48 rows) stays in shared memory, where W2 reads it.
//     It is never written to the card's memory. W1's input lies in the same place
//     before it, so neither loop needs a barrier.
//   - One block fills an SM: 256 threads of 256 registers. A tensor step takes two
//     issue slots and every other instruction one, and at the card's power limit
//     each of them costs time. So a warp has as many columns as its registers
//     hold: four strips of 32 in W1, three in W2. One read of an input serves all
//     of them, and 48 rows share one unpacking of the weights.
//   - The registers of 16 k of codes are free once they are unpacked. The same
//     16 k of the next step are loaded into them at once.
//   - K order, FP32 sums, both roundings to FP16 and the activation are those of
//     moe_mxfp4_pf_bm128.cuh, so every bit of the result is the same.
#pragma once

#include "moe_mxfp4_pf_bm128.cuh"

namespace onecat::sm70::moe_detail {

constexpr int kWholeRows = 48, kWholeThreads = 256;
// W1's result, [6 groups][128 k8][8 rows] words of 16 bytes: all that a block may have.
constexpr int kWholeSharedBytes = 6 * 128 * 8 * 16;
static_assert(kWholeSharedBytes == 96 * 1024);
// The planner has a thread for each of the 512 experts.
constexpr int kWholePlanThreads = 512;

// A tile in one word: rows - 1, expert, first place in the permutation. At most
// 4,096 rows of ten experts, so a place needs 16 bits.
__host__ __device__ __forceinline__ int whole_tile(int rows, int expert, int pos) {
  return ((rows - 1) << 25) | (expert << 16) | pos;
}

// The most tiles that `slots` routes to `experts` experts can make.
__host__ __device__ __forceinline__ int whole_tiles_max(int slots, int experts) {
  return (slots + (kWholeRows - 1) * min(slots, experts)) / kWholeRows;
}

// The list of tiles. An expert of 48 rows or more keeps its tiles together, the
// rest behind the full ones, so that SMs that run side by side find its weights in
// L2. A smaller expert reads its weights from the card's memory for few rows: these
// are spread evenly between the others, the tall ones first, except for the last 80,
// one for each SM, which end the launch with short blocks.
// Every count of the prefix sum lies in one 64-bit word: the tiles of the large
// experts in 11 bits, the small experts in 10 bits for each of five heights.
__global__ void plan_whole48(const int* __restrict__ goff, const int* __restrict__ gids,
                             int* __restrict__ tiles, int* __restrict__ tile_count) {
  using Counts = unsigned long long;
  constexpr int kWarps = kWholePlanThreads / 32, kLast = 80;
  __shared__ Counts warp_sums[kWarps];
  const int g = threadIdx.x, lane = g & 31, warp = g >> 5;
  const int pos = goff[g], rows = goff[g + 1] - pos;
  const bool large = rows >= kWholeRows;
  const int height = 5 - min((rows + 7) >> 3, 5);
  auto of_large = [](Counts c) { return static_cast<int>(c & 2047); };
  auto of_small = [](Counts c, int h) { return static_cast<int>((c >> (11 + 10 * h)) & 1023); };
  const Counts mine = large  ? static_cast<Counts>((rows + kWholeRows - 1) / kWholeRows)
                      : rows ? Counts{1} << (11 + 10 * height)
                             : Counts{0};
  Counts before = mine;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const Counts left = __shfl_up_sync(~0u, before, off);
    if (lane >= off) before += left;
  }
  if (lane == 31) warp_sums[warp] = before;
  __syncthreads();
  before -= mine;
  Counts all = 0;
#pragma unroll 1
  for (int w = 0; w < kWarps; ++w) {
    if (w < warp) before += warp_sums[w];
    all += warp_sums[w];
  }
  const int larges = of_large(all);
  int smalls = 0, rank = of_small(before, height);
#pragma unroll
  for (int h = 0; h < 5; ++h) {
    if (h < height) rank += of_small(all, h);
    smalls += of_small(all, h);
  }
  // Small tile r of the first `spread` comes behind large tile floor(r * larges / spread).
  const int spread = max(smalls - kLast, 0);
  if (large) {
#pragma unroll 1
    for (int i = 0; i * kWholeRows < rows; ++i) {
      const int at = of_large(before) + i;
      tiles[at + (at * spread + larges - 1) / larges] =
          whole_tile(min(kWholeRows, rows - i * kWholeRows), gids[g], pos + i * kWholeRows);
    }
  } else if (rows) {
    const int ahead = rank < spread ? min(larges, rank * larges / spread + 1) : larges;
    tiles[rank + ahead] = whole_tile(rows, gids[g], pos);
  }
  if (g == 0) *tile_count = larges + smalls;
}

// The codes and scales of one warp's S strips of 32 columns by K, 32 k at a time.
template <int K, int S>
struct WholeStrips {
  static constexpr int kSteps = K / 32;
  const uint2* codes;
  const uint8_t* scales;
  uint2 w[S][2];
  uint32_t s[S];
  __device__ __forceinline__ WholeStrips(const uint8_t* c, const uint8_t* sc, int strip,
                                         int lane)
      : codes(reinterpret_cast<const uint2*>(c) + (strip * (K * 2) + lane)),
        scales(sc + (strip * K + lane)) {
    load_scales(0);
    load_codes(0, 0);
    load_codes(0, 1);
  }
  // `ahead`: 0 this step, 1 the next.
  __device__ __forceinline__ void load_scales(int ahead) {
#pragma unroll
    for (int n = 0; n < S; ++n) s[n] = __ldg(scales + (ahead * 32 + n * K));
  }
  __device__ __forceinline__ void load_codes(int ahead, int half) {
#pragma unroll
    for (int n = 0; n < S; ++n)
      w[n][half] = __ldg(codes + (ahead * 64 + n * K * 2 + half * 32));
  }
  // An E8M0 byte is the exponent of a float. A byte of 255 is a NaN and would become
  // an infinity here; the served experts have none (all 2.9 G bytes were read).
  __device__ __forceinline__ half2 scale(int n) const {
    return __float2half2_rn(__uint_as_float(s[n] << 23));
  }
  __device__ __forceinline__ void unpack(int k8, int n, half2 scale, half2 (&b)[4]) const {
    const uint2 q = w[n][k8 >> 1];
    pf_dequant_pairs((k8 & 1) ? q.y : q.x, scale, b);
  }
  __device__ __forceinline__ void next() {
    codes += 64;
    scales += 32;
  }
};

// 8 rows by 8 columns by 4 k for each of a warp's S strips. `at`: the pair of B.
template <int S>
__device__ __forceinline__ void whole_mma(float (&c)[S][8], uint32_t a0, uint32_t a1,
                                          const half2 (&b)[S][4], int at) {
#pragma unroll
  for (int n = 0; n < S; ++n) {
    const auto* p = reinterpret_cast<const uint32_t*>(b[n]) + at;
    ONECAT_QPN_MMA_8N8K4(c[n], a0, a1, p[0], p[1]);
  }
}

// W1 for G groups of 8 rows. The input lies as [group][96 k8][8 rows], row r of
// k8 at r ^ (k8 & 7). 192 of the registers hold sums, so the input is read in
// halves of 4 k and the next scales are loaded when the last ones are used up.
template <int G>
__device__ __forceinline__ void whole_multiply1(float (&c)[G][4][8], const uint4* a, int frag,
                                                WholeStrips<768, 4>& v) {
  int from = frag;
#pragma unroll 1
  for (int step = 0; step < v.kSteps; ++step) {
    const bool more = step + 1 < v.kSteps;
    const half2 mul[4] = {v.scale(0), v.scale(1), v.scale(2), v.scale(3)};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      half2 b[4][4];
#pragma unroll
      for (int n = 0; n < 4; ++n) v.unpack(k, n, mul[n], b[n]);
      if ((k & 1) && more) v.load_codes(1, k >> 1);
      if (k == 3 && more) v.load_scales(1);
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int g = 0; g < G; ++g) {
          // Volatile: else the compiler joins the halves again and keeps every
          // group's input in registers, which it does not have.
          const auto x = reinterpret_cast<const volatile unsigned long long*>(
              a + (g * 768 + k * 8 + (from ^ k)))[h];
          whole_mma(c[g], static_cast<uint32_t>(x), static_cast<uint32_t>(x >> 32), b, h * 2);
        }
    }
    from = (from + 32) ^ 4;
    v.next();
  }
}

// W2 for G groups of 8 rows. W1's result lies as [group][128 k8][8 rows]. The rows
// are exchanged in pairs in every second pair of k8, and the halves of a word in
// every second k8.
template <int G>
__device__ __forceinline__ void whole_multiply2(float (&c)[G][3][8], const uint4* a, int frag,
                                                WholeStrips<1024, 3>& v) {
#pragma unroll 1
  for (int step = 0; step < v.kSteps; ++step) {
    const bool more = step + 1 < v.kSteps;
    const half2 mul[3] = {v.scale(0), v.scale(1), v.scale(2)};
    if (more) v.load_scales(1);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      half2 b[3][4];
#pragma unroll
      for (int n = 0; n < 3; ++n) v.unpack(k, n, mul[n], b[n]);
      if ((k & 1) && more) v.load_codes(1, k >> 1);
#pragma unroll
      for (int g = 0; g < G; ++g) {
        uint4 x = a[g * 1024 + k * 8 + (frag ^ (k & 2))];
        if (k & 1) x = make_uint4(x.z, x.w, x.x, x.y);
        whole_mma(c[g], x.x, x.y, b, 0);
        whole_mma(c[g], x.z, x.w, b, 2);
      }
    }
    a += 32;
    v.next();
  }
}

template <int G, int S>
__device__ __forceinline__ void whole_clear(float (&c)[G][S][8]) {
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int i = 0; i < S * 8; ++i) c[g][i >> 3][i & 7] = 0.0f;
}

__global__ __launch_bounds__(kWholeThreads, 1) void pf_whole48(
    const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,
    const float* __restrict__ w1_global, const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales, const float* __restrict__ w2_global,
    const half* __restrict__ input, half* __restrict__ output,
    const int* __restrict__ perm, const int* __restrict__ tiles,
    const int* __restrict__ tile_count, const half* __restrict__ activation) {
  constexpr int H = 768, I = 1024;
  extern __shared__ __align__(16) uint4 sm[];
  if (static_cast<int>(blockIdx.x) >= *tile_count) return;
  const int word = tiles[blockIdx.x];
  const int base = word & 65535, expert = (word >> 16) & 511, rows = (word >> 25) + 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // Where the lane stands in a multiply: its row of 8 (the first of two), its
  // quarter of the strip's columns and which pair of that.
  const int frag = (lane & 3) + ((lane & 16) >> 2);
  const int row0 = (lane & 1) + ((lane & 16) >> 2), quad = (lane >> 2) & 3, pair = (lane >> 1) & 1;

  auto run = [&](auto groups) {
    constexpr int G = decltype(groups)::value;
    {
      // The input: a warp 2 rows by 128 k at a time, which are whole cache lines.
      const int row2 = (warp & 3) * 2 + (lane >> 4), k8 = (warp >> 2) * 16 + (lane & 15);
      // The rows that a tile lacks to a multiple of 8 repeat its last one: they
      // are multiplied with the others and never written out.
      uint4 x[G][3];
#pragma unroll
      for (int g = 0; g < G; ++g) {
        const int row = min(g * 8 + row2, rows - 1);
        const uint4* const from = reinterpret_cast<const uint4*>(input) +
            (static_cast<uint32_t>(perm[base + row] / 10) * (H / 8) + k8);
#pragma unroll
        for (int j = 0; j < 3; ++j) x[g][j] = __ldg(from + j * 32);
      }
      WholeStrips<H, 4> v(w1_codes, w1_scales, expert * (I / 32) + warp * 4, lane);
#pragma unroll
      for (int g = 0; g < G; ++g)
#pragma unroll
        for (int j = 0; j < 3; ++j)
          sm[g * 768 + (k8 + j * 32) * 8 + (row2 ^ (k8 & 7))] = x[g][j];
      const float ep = bm16_ep_scale<false>(w1_global, expert);
      float c[G][4][8];
      whole_clear(c);
      __syncthreads();
      whole_multiply1<G>(c, sm, frag, v);
      __syncthreads();
      // W1's result goes where W2 reads it: k8 = column / 8. The 32 pairs of a
      // warp's write lie in 32 different banks, and the 8 words of a warp's read too.
#pragma unroll
      for (int g = 0; g < G; ++g)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float* f = c[g][i >> 1] + 2 * (i & 1);
          half2* dst = reinterpret_cast<half2*>(
              sm + g * 1024 + ((warp * 4 + (i >> 1)) * 4 + quad) * 8 +
              ((row0 + 2 * (i & 1)) ^ (quad & 2)));
          const int at = pair ^ ((quad & 1) * 2);
          dst[at] = __floats2half2_rn(f[0] * ep, f[1] * ep);
          dst[at ^ 2] = __floats2half2_rn(f[4] * ep, f[5] * ep);
        }
    }
    WholeStrips<I, 3> v(w2_codes, w2_scales, expert * (H / 32) + warp * 3, lane);
    const float ep = bm16_ep_scale<false>(w2_global, expert);
    __syncthreads();
    // The activation. Most values are negative and become zero without a look
    // at the table. A NaN takes the table's way.
#pragma unroll 1
    for (int i = tid; i < G * 1024; i += 4 * kWholeThreads) {
      uint4 x[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) x[j] = sm[i + j * kWholeThreads];
      auto* h = reinterpret_cast<unsigned short*>(x);
      half y[32];
#pragma unroll
      for (int p = 0; p < 32; ++p) {
        const uint32_t u = h[p];
        y[p] = __ushort_as_half(0);
        if (u - 0x8000u > 0x7c00u) y[p] = __ldg(activation + u);
      }
#pragma unroll
      for (int p = 0; p < 32; ++p) h[p] = __half_as_ushort(y[p]);
#pragma unroll
      for (int j = 0; j < 4; ++j) sm[i + j * kWholeThreads] = x[j];
    }
    float c[G][3][8];
    whole_clear(c);
    __syncthreads();
    whole_multiply2<G>(c, sm, frag, v);
    __syncthreads();
    // The result, [group][strip][8 rows][32 columns] as pairs. Rows 4..7 swap the
    // halves of every 8 columns, for the banks.
    const int col = quad * 4 + pair, swap = (lane & 16) ? 2 : 0;
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        const float* f = c[g][i >> 1] + 2 * (i & 1);
        half2* dst = reinterpret_cast<half2*>(sm) + (g * 24 + warp * 3 + (i >> 1)) * 128 +
                     (row0 + 2 * (i & 1)) * 16;
        dst[col ^ swap] = __floats2half2_rn(f[0] * ep, f[1] * ep);
        dst[(col + 2) ^ swap] = __floats2half2_rn(f[4] * ep, f[5] * ep);
      }
    __syncthreads();
  };
  switch ((rows + 7) >> 3) {
    case 1: run(std::integral_constant<int, 1>{}); break;
    case 2: run(std::integral_constant<int, 2>{}); break;
    case 3: run(std::integral_constant<int, 3>{}); break;
    case 4: run(std::integral_constant<int, 4>{}); break;
    case 5: run(std::integral_constant<int, 5>{}); break;
    default: run(std::integral_constant<int, 6>{}); break;
  }
#pragma unroll 1
  for (int i = tid; i < rows * (H / 8); i += kWholeThreads) {
    const int r = i / (H / 8), col8 = i % (H / 8);
    uint4 x = sm[((r >> 3) * 24 + (col8 >> 2)) * 32 + (r & 7) * 4 + (col8 & 3)];
    if (r & 4) x = make_uint4(x.z, x.w, x.x, x.y);
    reinterpret_cast<uint4*>(output)[(base + r) * (H / 8) + col8] = x;
  }
}

}  // namespace onecat::sm70::moe_detail
