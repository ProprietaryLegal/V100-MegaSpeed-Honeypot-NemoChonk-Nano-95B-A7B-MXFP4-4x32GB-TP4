// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once

namespace onecat::sm70::gdp_detail {

enum class GdpPath { Standard, Prompt, Recur };

inline OnecatStatus validate_prompt(OnecatSession sess,
                                    const OnecatGdpStepDesc* d, GdpPath path) {
  if (path == GdpPath::Standard) return ONECAT_OK;
  if (!sess || !d || d->num_seqs != 1 || d->out_state_slots ||
      (path == GdpPath::Recur
           ? (d->num_tokens < 65 || d->num_tokens > 4096)
           : (d->num_tokens != 300 && d->num_tokens != 1024 &&
              d->num_tokens != 4096)) ||
      d->num_k_heads != 6 || d->num_v_heads != 6 || d->k_head_dim != 128 ||
      d->v_head_dim != 64 || d->householder_rank != 3 || d->conv_kernel != 4 ||
      d->qkv_row_stride != 4640 || !d->o_f32_scratch ||
      (reinterpret_cast<uintptr_t>(d->ssm_state) & 15u) ||
      (reinterpret_cast<uintptr_t>(d->qkv_conv_scratch) & 7u)) {
    onecat::detail::set_last_error(
        "GDPP requires an aligned Mistral5 TP4 prompt");
    return ONECAT_ERR_INVALID_ARG;
  }
  return ONECAT_OK;
}

inline OnecatStatus missing_workspace() {
  onecat::detail::set_last_error("GDPP requires session WY workspace");
  return ONECAT_ERR_INVALID_ARG;
}

// One sequence. Keep the four FMAs (newest to oldest) and the half
// conversion after SiLU. Unrolling lets the loads for 16 rows issue together.
__global__ __launch_bounds__(128, 4) void gdp_prompt_conv(
    const __half* __restrict__ x, const __half* __restrict__ w,
    const __half* __restrict__ bias, const __half* __restrict__ history,
    const int* __restrict__ slots, const int* __restrict__ starts,
    __half* __restrict__ y, int stride) {
  const int c = blockIdx.x * 128 + threadIdx.x;
  const int slot = slots[0], first = starts[0], end = starts[1];
  const int base = first + blockIdx.y * 16;
  if (slot < 0 || base >= end) return;
  float taps[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) taps[j] = __half2float(w[4 * c + j]);
  float v[19];
#pragma unroll
  for (int j = 0; j < 3; ++j)
    v[j] = __half2float(
        blockIdx.y ? x[(base - 3 + j) * stride + c]
                   : history[(static_cast<int64_t>(slot) * 4224 + c) * 3 + j]);
#pragma unroll
  for (int j = 0; j < 16; ++j)
    v[j + 3] =
        (base + j < end) ? __half2float(x[(base + j) * stride + c]) : 0.f;
  float b = bias ? __half2float(bias[c]) : 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    float z = b;
#pragma unroll
    for (int k = 3; k >= 0; --k) z = fmaf(v[j + k], taps[k], z);
    if (base + j < end) y[(base + j) * 4224 + c] = __float2half_rn(silu_f32(z));
  }
}

inline void launch_prompt_conv(const OnecatGdpStepDesc& d,
                               cudaStream_t stream) {
  const dim3 grid(4224 / 128, ceil_div(d.num_tokens, 16));
  gdp_prompt_conv<<<grid, 128, 0, stream>>>(
      static_cast<const __half*>(d.qkv_raw),
      static_cast<const __half*>(d.conv_weight),
      static_cast<const __half*>(d.conv_bias),
      static_cast<const __half*>(d.conv_state), d.state_slots,
      d.query_start_loc, static_cast<__half*>(d.qkv_conv_scratch),
      d.qkv_row_stride);
}

// The first product uses 48 rows of W followed by 16 rows of Q.
// Load two rows per warp octet in the order HMMA consumes them. The last
// two warps take the second row from Q instead of W.
struct GdpPromptRows {
  uint4 left[4], right[4], u;
  __device__ __forceinline__ void load(const __half* w, const __half* q,
                                       const __half* values, int slot, int v,
                                       int warp, int row, int quad, int tid) {
    int i = (warp * 8 + row) * 128 + quad * 32;
    const __half* a = w + slot * 6144 + i;
    const __half* b = warp < 2 ? a + 4096 : q + slot * 2048 + (i - 2048);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      left[j] = __ldg(reinterpret_cast<const uint4*>(a + j * 8));
      right[j] = __ldg(reinterpret_cast<const uint4*>(b + j * 8));
    }
    if (tid < 48)
      u = __ldg(
          reinterpret_cast<const uint4*>(values + slot * 3072 + tid * 64 + v));
  }
};

__global__ __launch_bounds__(128, 4) void gdp_prompt_recurrent(
    const __half* __restrict__ w, const __half* __restrict__ u,
    const __half* __restrict__ k, const __half* __restrict__ q,
    const __half* __restrict__ mqk, const float* __restrict__ g,
    float* __restrict__ state, const int* __restrict__ slots,
    const int* __restrict__ starts, float* __restrict__ out, int base,
    int count) {
  __shared__ alignas(16) uint32_t scratch[sizeof(GdpRecurrentSmem) / 4];
  auto& sm = *reinterpret_cast<GdpRecurrentSmem*>(scratch);
  const int slot = slots[0], first = starts[0], end = starts[1];
  const int h = blockIdx.x / 8, v = blockIdx.x % 8 * 8;
  const int tid = threadIdx.x, warp = tid / 32, l = tid % 32,
            quad = (l / 4) % 4;
  const int n = min(count, ceil_div(end - first, 16) - base);
  if (n <= 0) return;
  if (slot < 0) {
    for (int t = first + base * 16 + tid / 8;
         t < min(end, first + (base + n) * 16); t += 16)
      out[t * 384 + h * 64 + v + tid % 8] = 0;
    return;
  }
  const int m = (l & 16) / 4, row = m + (l & 3), a = m + (l & 1), b = a + 2,
            col = l & 2;
  const int kb = warp * 32 + quad * 8, sk = kb + col;
  float* st = state + ((static_cast<int64_t>(slot) * 6 + h) * 64 + v) * 128;
  GdpMma8x8 s;
  s.v0 = st[a * 128 + sk];
  s.v1 = st[a * 128 + sk + 1];
  s.v2 = st[b * 128 + sk];
  s.v3 = st[b * 128 + sk + 1];
  s.v4 = st[a * 128 + sk + 4];
  s.v5 = st[a * 128 + sk + 5];
  s.v6 = st[b * 128 + sk + 4];
  s.v7 = st[b * 128 + sk + 5];
  GdpPromptRows rows;
  rows.load(w, q, u, h * count, v, warp, row, quad, tid);
  for (int c = 0; c < n; ++c) {
    const int idx = h * count + c;
    const float decay = __ldg(g + idx);
    uint4 key[6], mask;
#pragma unroll
    for (int i = 0; i < 6; ++i)
      key[i] = __ldg(reinterpret_cast<const uint4*>(k + idx * 6144) +
                     (i * 128 + tid));
    if (tid < 96)
      mask = __ldg(reinterpret_cast<const uint4*>(mqk + idx * 768) + tid);
    float mx = gdp_warp_reduce_max(s.max_abs());
    if (!l) sm.s_max[warp] = mx;
    if (tid < 48) *reinterpret_cast<uint4*>(&sm.s_u[tid][0]) = rows.u;
    __syncthreads();
    auto maximum = [&]() {
      return fmaxf(fmaxf(sm.s_max[0], sm.s_max[1]),
                   fmaxf(sm.s_max[2], sm.s_max[3]));
    };
    float smax = maximum();
    bool live = smax > 1.e-30f;
    float scale = live ? smax * (1.f / 64) : 0.f,
          inv = live ? 64.f / smax : 0.f;
    *reinterpret_cast<half2*>(&sm.s_s[a][sk]) =
        gdp_clamp_f2h2(s.v0 * inv, s.v1 * inv);
    *reinterpret_cast<half2*>(&sm.s_s[b][sk]) =
        gdp_clamp_f2h2(s.v2 * inv, s.v3 * inv);
    *reinterpret_cast<half2*>(&sm.s_s[a][sk + 4]) =
        gdp_clamp_f2h2(s.v4 * inv, s.v5 * inv);
    *reinterpret_cast<half2*>(&sm.s_s[b][sk + 4]) =
        gdp_clamp_f2h2(s.v6 * inv, s.v7 * inv);
    __syncthreads();
    GdpMma8x8 x, y;
    x.zero();
    y.zero();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint4 ss =
          *reinterpret_cast<const uint4*>(&sm.s_s[row][quad * 32 + j * 8]);
      auto mul = [&](GdpMma8x8& acc, uint4 r) {
        acc.mma_rc(r.x, r.y, ss.x, ss.y);
        acc.mma_rc(r.z, r.w, ss.z, ss.w);
      };
      mul(x, rows.left[j]);
      mul(y, rows.right[j]);
    }
    // Keep the next W, Q and U in registers across the whole state update.
    if (c + 1 < n) rows.load(w, q, u, idx + 1, v, warp, row, quad, tid);
#pragma unroll
    for (int i = 0; i < 6; ++i)
      *reinterpret_cast<uint4*>(&sm.wk.s_krev[i * 8 + tid / 16][tid % 16 * 8]) =
          key[i];
    if (tid < 96)
      *reinterpret_cast<uint4*>(&sm.s_mqk[tid / 6][tid % 6 * 8]) = mask;
    x.reduce_quads();
    y.reduce_quads();
    auto save_out = [&](float (*dst)[8], int offset, const GdpMma8x8& acc,
                        float factor) {
      dst[offset + a][col] = acc.v0 * factor;
      dst[offset + a][col + 1] = acc.v1 * factor;
      dst[offset + b][col] = acc.v2 * factor;
      dst[offset + b][col + 1] = acc.v3 * factor;
      dst[offset + a][col + 4] = acc.v4 * factor;
      dst[offset + a][col + 5] = acc.v5 * factor;
      dst[offset + b][col + 4] = acc.v6 * factor;
      dst[offset + b][col + 5] = acc.v7 * factor;
    };
    if (!quad) {
      auto save_v = [&](int offset, const GdpMma8x8& acc) {
        auto put = [&](int i, int j, float z) {
          float val = __half2float(sm.s_u[offset + i][j]);
          sm.s_vnew_f32[offset + i][j] = live ? fmaf(-scale, z, val) : val;
        };
        put(a, col, acc.v0);
        put(a, col + 1, acc.v1);
        put(b, col, acc.v2);
        put(b, col + 1, acc.v3);
        put(a, col + 4, acc.v4);
        put(a, col + 5, acc.v5);
        put(b, col + 4, acc.v6);
        put(b, col + 5, acc.v7);
      };
      save_v(warp * 8, x);
      if (warp < 2)
        save_v(32 + warp * 8, y);
      else
        save_out(sm.s_o_inter, (warp - 2) * 8, y, scale);
    }
    __syncthreads();
    const int r = tid / 8, j = tid % 8;
    float v0 = sm.s_vnew_f32[r][j], v1 = sm.s_vnew_f32[r + 16][j],
          v2 = sm.s_vnew_f32[r + 32][j];
    mx = gdp_warp_reduce_max(fmaxf(fabsf(v0), fmaxf(fabsf(v1), fabsf(v2))));
    if (!l) sm.s_max[warp] = mx;
    __syncthreads();
    float vmax = maximum();
    bool update = vmax > 1.e-30f;
    float factor = update ? vmax * (1.f / 64) : 0.f,
          vi = update ? 64.f / vmax : 0.f;
    auto half_v = [&](float z) {
      return __float2half_rn(update ? fminf(fmaxf(z * vi, -65504.f), 65504.f)
                                    : 0.f);
    };
    sm.s_vnew[r][j] = half_v(v0);
    sm.s_vnew[r + 16][j] = half_v(v1);
    sm.s_vnew[r + 32][j] = half_v(v2);
    __syncthreads();
    if (warp < 2) {
      GdpMma8x8 z;
      z.zero();
#pragma unroll
      for (int i = 0; i < 12; i += 4) {
        int p = quad * 12 + i;
        uint2 ma =
            *reinterpret_cast<const uint2*>(&sm.s_mqk[warp * 8 + row][p]);
        uint2 vb = *reinterpret_cast<const uint2*>(&sm.s_vnew[p + l % 4][m]);
        z.mma_rr(ma.x, ma.y, vb.x, vb.y);
      }
      z.reduce_quads();
      if (!quad) save_out(sm.s_o_intra, warp * 8, z, factor);
    }
    s.scale(decay);
    if (update) {
      GdpMma8x8 ds;
      ds.zero();
#pragma unroll
      for (int i = 0; i < 48; i += 4) {
        auto va = *reinterpret_cast<const uint2*>(&sm.s_vnew[i + l % 4][m]);
        auto kb4 =
            *reinterpret_cast<const uint2*>(&sm.wk.s_krev[i + l % 4][kb + m]);
        ds.mma_cr(va.x, va.y, kb4.x, kb4.y);
      }
      s.fma_add(factor, ds);
    }
    __syncthreads();
    int t = first + (base + c) * 16 + r;
    if (t < end)
      out[t * 384 + h * 64 + v + j] =
          (sm.s_o_inter[r][j] + sm.s_o_intra[r][j]) * kInvSqrt128;
  }
  st[a * 128 + sk] = s.v0;
  st[a * 128 + sk + 1] = s.v1;
  st[b * 128 + sk] = s.v2;
  st[b * 128 + sk + 1] = s.v3;
  st[a * 128 + sk + 4] = s.v4;
  st[a * 128 + sk + 5] = s.v5;
  st[b * 128 + sk + 4] = s.v6;
  st[b * 128 + sk + 5] = s.v7;
}

}  // namespace onecat::sm70::gdp_detail
