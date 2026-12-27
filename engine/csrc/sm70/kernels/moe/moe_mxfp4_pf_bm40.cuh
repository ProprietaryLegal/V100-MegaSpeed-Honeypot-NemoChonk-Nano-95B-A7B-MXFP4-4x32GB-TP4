// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once

#include "moe_mxfp4_pf_bm128.cuh"

namespace onecat::sm70::moe_detail {

// Reuse the two 512-word scatter arrays after the permutation is complete.
// M <= 4096, so floor(M * 10 / 40) <= 1024 and the low 16 bits hold a slot.
__global__ void plan_full40(const int* goff, const int* gids, int* full,
                            int* tail_group, int* tail_start, int* totals) {
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
  const int pos = goff[g], rows = goff[g + 1] - pos;
  const int n = rows / 40;
  if (n) {
    const int first = atomicAdd(totals + 1, n);
    for (int i = 0; i < n; ++i)
      full[first + i] = (gids[g] << 16) | (pos + 40 * i);
  }
  if (rows % 40) {
    const int t = atomicAdd(totals, 1);
    tail_group[t] = g;
    tail_start[t] = n * 40;
  }
}

// Each warp owns 40 rows by two 32-column QPN strips. Both strips use the
// same activation fragment. Preserve K order and the FP16 epilogue rounding.
template <bool W1>
__global__ __launch_bounds__(128, 4) void pf_full40(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ input,
    half* __restrict__ output, const int* __restrict__ perm,
    const int* __restrict__ full, const int* __restrict__ totals,
    const half* __restrict__ activation) {
  constexpr int K = W1 ? 768 : 1024, N = W1 ? 1024 : 768;
  if (blockIdx.y >= totals[1]) return;
  const int tile = full[blockIdx.y];
  const int base = tile & 65535, expert = tile >> 16;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int tn = expert * (N / 32) + blockIdx.x * 8 + warp * 2;
  const uint32_t code = tn * (K * 2) + lane, scale = tn * K + lane;
  const uint4* acts = reinterpret_cast<const uint4*>(input);
  auto row = [&](int r) {
    const int pos = base + r;
    return (W1 ? perm[pos] / 10 : pos) * (K / 8) + (lane >> 3);
  };
  const uint32_t a0 = row(warp * 8 + (lane & 7));
  const uint32_t a1 = warp == 0 ? row(32 + (lane & 7)) : 0;
  constexpr int Stage = 5 * 32;
  __shared__ __align__(16) uint4 sm[40 * 256 / 8];
  const int frag = (lane & 3) + ((lane & 16) >> 2);
  float c[5][2][8] = {};
  uint4 x0 = __ldg(acts + a0), x1;
  if (!warp) x1 = __ldg(acts + a1);
#pragma unroll 1
  for (int step = 0; step < K / 32; ++step) {
    const auto* src = reinterpret_cast<const uint2*>(qcodes) + (code + step * 64);
    const auto* sc = qscales + (scale + step * 32);
    uint2 w[2][2];
    uint8_t s[2];
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      w[n][0] = __ldcs(src + n * K * 2);
      w[n][1] = __ldcs(src + n * K * 2 + 32);
      s[n] = __ldg(sc + n * K);
    }
    uint4* stage = sm + (step & 1) * Stage;
    stage[tid] = x0;
    if (!warp) stage[tid + 128] = x1;
    if (step + 1 < K / 32) {
      x0 = __ldg(acts + (a0 + (step + 1) * 4));
      if (!warp) x1 = __ldg(acts + (a1 + (step + 1) * 4));
    }
    __syncthreads();
    half2 mul[2] = {qpn_e8m0_to_half2(s[0]), qpn_e8m0_to_half2(s[1])};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      half2 b[2][4];
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        const uint2 codes = w[n][k / 2];
        pf_dequant_pairs((k & 1) ? codes.y : codes.x, mul[n], b[n]);
      }
#pragma unroll
      for (int g = 0; g < 5; ++g) {
        const uint4 a = stage[g * 32 + k * 8 + frag];
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          const auto* p = reinterpret_cast<const uint32_t*>(b[n]);
          ONECAT_QPN_MMA_8N8K4(c[g][n], a.x, a.y, p[0], p[1]);
          ONECAT_QPN_MMA_8N8K4(c[g][n], a.z, a.w, p[2], p[3]);
        }
      }
    }
  }
  __syncthreads();
  const float ep = bm16_ep_scale<false>(gscales, expert);
  const int col = ((lane >> 2) & 3) * 4 + ((lane & 2) >> 1);
  const int swap = (lane & 16) ? 2 : 0;
#pragma unroll
  for (int g = 0; g < 5; ++g) {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int v = 0; v < 2; ++v) {
        const int r = (lane & 1) + ((lane & 16) >> 2) + 2 * v;
        const float* f = c[g][n] + 2 * v;
        half2* dst = reinterpret_cast<half2*>(sm) +
                     (g * 8 + 2 * warp + n) * 128 + r * 16;
        dst[col ^ swap] = __floats2half2_rn(f[0] * ep, f[1] * ep);
        dst[(col + 2) ^ swap] = __floats2half2_rn(f[4] * ep, f[5] * ep);
      }
    }
  }
  __syncthreads();
#pragma unroll 1
  for (int i = tid; i < 40 * 32; i += 128) {
    const int r = i / 32, col8 = i % 32;
    uint4 v = sm[(r / 8 * 8 + col8 / 4) * 32 + (r & 7) * 4 + (col8 & 3)];
    if (r & 4) v = make_uint4(v.z, v.w, v.x, v.y);
    if constexpr (W1) {
      auto* h = reinterpret_cast<half*>(&v);
#pragma unroll
      for (int p = 0; p < 8; ++p) h[p] = __ldg(activation + __half_as_ushort(h[p]));
    }
    reinterpret_cast<uint4*>(output)[(base + r) * (N / 8) + blockIdx.x * 32 + col8] = v;
  }
}
}  // namespace onecat::sm70::moe_detail
