// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Split one (sequence, head) over independent slices of the 64 value rows.
// The last CTA updates shared Q/K histories, even if a snapshot aliases input.
#pragma once
#include "kernels/ssm/gdn_common.cuh"
#include "onecat/ops_ssm.h"
#include <cuda/atomic>

namespace onecat::sm70::gdp_single {
constexpr int heads = 6, channels = 4224, values = 384, stride = 4640;
constexpr int threads = 512, tile = 4, parts = 4, slice = 64 / parts;
constexpr int rows_per_warp = slice / (threads / 32);

__host__ __device__ constexpr int channel(int h, int i) {
  return i < 128 ? h * 128 + i : i < 512 ? 768 + h * 384 + i - 128 : 3072 + h * 192 + i - 512;
}

struct alignas(16) Scratch {
  alignas(16) float conv[tile][704];  // Q, K0..2, V0..2
  float inv[tile][4];
  float factors[tile][4];  // decay, beta0..2
  int last;
};

__device__ __forceinline__ float dot(float4 x, float4 k) {
  return warp_reduce_sum(fmaf(x.x, k.x, fmaf(x.y, k.y, fmaf(x.z, k.z, x.w * k.w))));
}

__device__ __forceinline__ void convolve(const OnecatGdpStepDesc& d, Scratch& sm, int h, int i,
                                         int slot, int bos, int first, int last, int eos) {
  const int c = channel(h, i);
  const auto* raw = static_cast<const half*>(d.qkv_raw) + c;
  const auto* weights = static_cast<const half*>(d.conv_weight) + 4 * c;
  const float2 a = __half22float2(__ldg(reinterpret_cast<const half2*>(weights)));
  const float2 b = __half22float2(__ldg(reinterpret_cast<const half2*>(weights + 2)));
  auto* base = static_cast<half*>(d.conv_state) + c * 3;
  const half* in = base + int64_t(slot) * channels * 3;
  half x0 = first == bos ? in[0] : raw[(first - 3) * stride];
  half x1 = first == bos ? in[1] : raw[(first - 2) * stride];
  half x2 = first == bos ? in[2] : raw[(first - 1) * stride];
#pragma unroll 1
  for (int t = first; t < last; ++t) {
    const half x = raw[t * stride];
    const float y =
        fmaf(float(x0), a.x, fmaf(float(x1), a.y, fmaf(float(x2), b.x, fmaf(float(x), b.y, 0.f))));
    // The old convolution writes FP16 before the recurrence reads it.
    sm.conv[t - first][i] = __half2float(__float2half_rn(silu_f32(y)));
    x0 = x1;
    x1 = x2;
    x2 = x;
    const int dst = d.out_state_slots ? d.out_state_slots[t] : (t + 1 == eos ? slot : -1);
    if (i >= 512 && dst >= 0) {
      half* p = base + int64_t(dst) * channels * 3;
      p[0] = x0;
      p[1] = x1;
      p[2] = x2;
    }
  }
}

__device__ __forceinline__ void commit_qk(const OnecatGdpStepDesc& d, int h, int slot, int bos,
                                          int eos) {
  const int c = channel(h, threadIdx.x);
  const auto* raw = static_cast<const half*>(d.qkv_raw) + c;
  auto* base = static_cast<half*>(d.conv_state) + c * 3;
  const half* in = base + int64_t(slot) * channels * 3;
  half x0 = in[1], x1 = in[2];
  for (int t = bos; t < eos; ++t) {
    const int dst = d.out_state_slots ? d.out_state_slots[t] : (t + 1 == eos ? slot : -1);
    const half x = raw[t * stride];
    if (dst >= 0) {
      half* p = base + int64_t(dst) * channels * 3;
      p[0] = x0;
      p[1] = x1;
      p[2] = x;
    }
    x0 = x1;
    x1 = x;
  }
}

__device__ __forceinline__ void run(const OnecatGdpStepDesc& d, Scratch& sm, int seq, int h,
                                    int part) {
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int bos = d.query_start_loc[seq], eos = d.query_start_loc[seq + 1];
  const int slot = d.state_slots[seq];
  auto* out = static_cast<half*>(d.output) + h * 64;
  // The reference also zeroes tokens outside the packed sequence range.
  if (part == 0 && tid < 64) {
    const int lo = seq == 0 ? 0 : bos;
    const int hi = seq + 1 == d.num_seqs ? d.num_tokens : eos;
    for (int t = lo; t < hi; ++t) {
      if (slot < 0 || t < bos || t >= eos) out[t * values + tid] = __float2half(0.f);
    }
  }
  if (slot < 0 || eos <= bos) return;

  constexpr int pitch = values * 32;
  const int v = part * slice + warp * rows_per_warp;
  auto* base = static_cast<float4*>(d.ssm_state) + (64 * h + v) * 32 + lane;
  float4 state[rows_per_warp];
#pragma unroll
  for (int j = 0; j < rows_per_warp; ++j) state[j] = __ldcs(base + int64_t(slot) * pitch + j * 32);

  for (int first = bos; first < eos; first += tile) {
    const int last = min(first + tile, eos);
    const int count = last - first;
    convolve(d, sm, h, tid, slot, bos, first, last, eos);
    if (tid < slice * 3)
      convolve(d, sm, h, 512 + tid / slice * 64 + part * slice + tid % slice, slot, bos, first,
               last, eos);
    if (tid < count * 4) {
      const int row = tid / 4, r = tid % 4, t = first + row;
      if (r == 0) {
        const float x = float(static_cast<const half*>(d.decay_raw)[t * stride + h]) +
                        static_cast<const float*>(d.dt_bias)[h];
        const float sp = x <= 20.f ? log1pf(expf(x)) : x;
        sm.factors[row][0] = expf(-expf(static_cast<const float*>(d.a_log)[h]) * sp);
      } else {
        const int idx = t * stride + 3 * h + r - 1;
        sm.factors[row][r] = sigmoid_f32(float(static_cast<const half*>(d.beta_raw)[idx]));
      }
    }
    __syncthreads();
    // One warp computes each Q/K norm, with the original float4 grouping.
    if (warp < count * 4) {
      const int row = warp / 4, r = warp % 4;
      const float4 k = reinterpret_cast<const float4*>(sm.conv[row])[r * 32 + lane];
      const float inv = rsqrtf(dot(k, k) + d.qk_l2_eps);
      if (lane == 0) sm.inv[row][r] = inv;
    }
    __syncthreads();
#pragma unroll 1
    for (int row = 0; row < count; ++row) {
      const float decay = sm.factors[row][0];
#pragma unroll
      for (int j = 0; j < rows_per_warp; ++j) {
        float4& x = state[j];
        x.x *= decay;
        x.y *= decay;
        x.z *= decay;
        x.w *= decay;
      }
      const auto* qk = reinterpret_cast<const float4*>(sm.conv[row]) + lane;
#pragma unroll 1
      for (int r = 0; r < 3; ++r) {
        const float4 k = qk[(r + 1) * 32];
        const float inv = sm.inv[row][r + 1], beta = sm.factors[row][r + 1];
#pragma unroll
        for (int j = 0; j < rows_per_warp; ++j) {
          float4& x = state[j];
          const float val = sm.conv[row][512 + r * 64 + v + j];
          const float delta = beta * (val - dot(x, k) * inv) * inv;
          x.x = fmaf(delta, k.x, x.x);
          x.y = fmaf(delta, k.y, x.y);
          x.z = fmaf(delta, k.z, x.z);
          x.w = fmaf(delta, k.w, x.w);
        }
      }
      const int t = first + row;
      const int dst = d.out_state_slots ? d.out_state_slots[t] : (t + 1 == eos ? slot : -1);
#pragma unroll
      for (int j = 0; j < rows_per_warp; ++j) {
        const float z = dot(state[j], *qk) * (sm.inv[row][0] * 0.08838834764831844f);
        if (lane == 0) d.o_f32_scratch[t * values + h * 64 + v + j] = z;
        if (dst >= 0) __stcs(base + int64_t(dst) * pitch + j * 32, state[j]);
      }
    }
    __syncthreads();
  }
  // The block barrier above publishes every readout and finishes all Q/K reads.
  // The release sequence transfers them to the last block. No block spins.
  if (tid == 0) {
    auto* counters = static_cast<unsigned*>(d.qkv_conv_scratch);
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> done(counters[seq * heads + h]);
    sm.last = done.fetch_add(1, cuda::memory_order_acq_rel) == parts - 1;
    if (sm.last) done.store(0, cuda::memory_order_release);
  }
  __syncthreads();
  if (!sm.last) return;
  commit_qk(d, h, slot, bos, eos);
  if (warp < eos - bos) {
    const int t = bos + warp, col = h * 64 + lane * 2;
    const auto* gate = static_cast<const half*>(d.gate_z) + t * stride + col;
    const auto* norm = static_cast<const half*>(d.o_norm_weight) + col;
    const float2 g = __half22float2(*reinterpret_cast<const half2*>(gate));
    const float2 w = __half22float2(*reinterpret_cast<const half2*>(norm));
    const float a = d.o_f32_scratch[t * values + col] * silu_f32(g.x);
    const float b = d.o_f32_scratch[t * values + col + 1] * silu_f32(g.y);
    const float sum = warp_reduce_sum(fmaf(a, a, b * b));
    const float scale = rsqrtf(fmaf(sum, 1.f / 64.f, d.rms_eps));
    reinterpret_cast<half2*>(out + t * values)[lane] =
        __floats2half2_rn((a * scale) * w.x, (b * scale) * w.y);
  }
}
}  // namespace onecat::sm70::gdp_single
