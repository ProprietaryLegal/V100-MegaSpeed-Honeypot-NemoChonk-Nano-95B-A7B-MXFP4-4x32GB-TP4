// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Included by mla_indexer_v4.cu after the H4 tile definitions.
#pragma once

namespace {

// Same m8n8k4 fragment order as the large H4 tile. Stream one 64-value
// scale group at a time through the accumulators instead of retaining two
// fully expanded keys per lane. A second pair reuses the same fragments.
__device__ __forceinline__ void idx4_accumulate(float* a, uint4 k, uint4 q) {
  MLA_IDX4_MMA_8N8K4(a, k.x, k.y, q.x, q.y);
  MLA_IDX4_MMA_8N8K4(a, k.z, k.w, q.z, q.w);
}

__device__ __forceinline__ half2 idx4_result(const float* a, float4 w,
                                             int key, int pos) {
  const float x = (fmaxf(a[0], 0.f) * w.x + fmaxf(a[4], 0.f) * w.z) +
                  (fmaxf(a[1], 0.f) * w.y + fmaxf(a[5], 0.f) * w.w);
  const float y = (fmaxf(a[2], 0.f) * w.x + fmaxf(a[6], 0.f) * w.z) +
                  (fmaxf(a[3], 0.f) * w.y + fmaxf(a[7], 0.f) * w.w);
  return __floats2half2_rn(key <= pos ? x : -INFINITY, key < pos ? y : -INFINITY);
}

constexpr int kDecodeThreads = 128;
__global__ __launch_bounds__(kDecodeThreads, 4)
void mla_index_score_decode_kernel(OnecatMlaIndexInt8Desc d, int shift,
                                   int rank_shift) {
  __shared__ uint4 query[16][17];
  __shared__ float4 weight[4];
  __shared__ int pos[4], seq[4];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const auto* q = static_cast<const uint4*>(d.q_idx_fp16);
#pragma unroll
  for (int i = tid; i < 256; i += kDecodeThreads) {
    query[i >> 4][i & 15] = i < d.num_rows * 64 ? __ldg(q + i) : make_uint4(0,0,0,0);
  }
  if (tid < d.num_rows) {
    const auto* w = d.q_weights_fp32 + tid * 4;
    weight[tid] = make_float4(w[0], w[1], w[2], w[3]);
    pos[tid] = d.positions[tid];
    seq[tid] = d.token_to_seq[tid];
  }
  __syncthreads();
  const int i = (lane & 3) + ((lane & 16) >> 2);
  const int quad = ((lane >> 2) & 3) * 8;
  const int in = quad + 2 * (i & 1) + ((i >> 1) & 1) + (i & 4);
  const int out = quad + 2 * (lane & 1) + (i & 4);
  const int head = 4 * ((i >> 1) & 1) + (i & 1) + ((i & 4) >> 1);
  const int page_mask = d.page_size_comp - 1;

  for (int first = 0, end; first < d.num_rows; first = end) {
    const int s = seq[first];
    for (end = first + 1; end < d.num_rows && seq[end] == s; ++end) {}
    if (s < 0) continue;
    const bool four = end - first > 2;
    const int n = min(d.out_owned_counts[s] << shift, d.score_stride);
    const int* blocks = d.out_owned_lb + int64_t(s) * d.max_owned_blocks;
    const int* table = d.block_table + int64_t(s) * d.max_blocks_per_seq;
    // Match the old warp's -INF padding up to the next 64-key boundary.
    const int limit = min((n + 63) & ~63, d.score_stride);
    for (int col = blockIdx.x * kDecodeThreads + (tid & ~31);
         col < limit; col += gridDim.x * kDecodeThreads) {
      const int logical = col + in < n ? blocks[(col + in) >> shift] : -1;
      const int physical = logical < 0 ? -1 : idx_dcp_filter_block(
          table[logical], d.dcp_size - 1, rank_shift, d.dcp_rank,
          d.virtual_dummy_block, d.phys_dummy_block);
      const int row = physical < 0 ? 0 : (physical << shift) + ((col + in) & page_mask);
      const auto* src = static_cast<const uint4*>(d.k_idx_cache_i8) + int64_t(row) * 8;
      const int key = logical < 0 ? INT_MAX : (logical << shift) + ((col + out) & page_mask);
      float a[8] = {}, b[8] = {};
#pragma unroll 1
      for (int group = 0; group < 2; ++group) {
        const float scale = physical < 0 ? 0.f : d.k_idx_scales_fp32[2 * row + group];
        // For an odd final pair the second row's lanes must still issue MMA.
        // Their destination is masked, so use a valid head for the read.
        const auto* qa = query[(4 * first + head) & 15] + 8 * group;
        const auto* qb = query[(4 * (first + 2) + head) & 15] + 8 * group;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const uint4 raw = __ldcs(src + 4 * group + u);
          const uint4 lo = idx_dequant_i8x8_fast(make_uint2(raw.x,raw.y), scale);
          const uint4 hi = idx_dequant_i8x8_fast(make_uint2(raw.z,raw.w), scale);
          idx4_accumulate(a, lo, qa[2*u]);
          idx4_accumulate(a, hi, qa[2*u+1]);
          if (four) {
            idx4_accumulate(b, lo, qb[2*u]);
            idx4_accumulate(b, hi, qb[2*u+1]);
          }
        }
      }
      const int t = first + ((lane >> 1) & 1);
      auto* dst = static_cast<__half*>(d.out_scores_fp16) + col + out;
      if (t < end)
        *reinterpret_cast<half2*>(dst + int64_t(t) * d.score_stride) =
            idx4_result(a, weight[t], key, pos[t]);
      if (t + 2 < end)
        *reinterpret_cast<half2*>(dst + int64_t(t + 2) * d.score_stride) =
            idx4_result(b, weight[t+2], key, pos[t+2]);
    }
  }
}
}  // namespace
