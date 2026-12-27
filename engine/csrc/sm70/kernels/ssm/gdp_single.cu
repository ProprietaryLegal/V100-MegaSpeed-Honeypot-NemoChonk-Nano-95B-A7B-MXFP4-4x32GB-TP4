// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#include "gdp_single.cuh"
#include "runtime/internal.hpp"
#include <cmath>

namespace {
using namespace onecat::sm70::gdp_single;
__global__ __launch_bounds__(threads, 1) void gdp_single_kernel(OnecatGdpStepDesc d) {
  __shared__ Scratch sm;
  run(d, sm, blockIdx.y, blockIdx.x, blockIdx.z);
}

bool aligned(const void* p, uintptr_t n) {
  return p && (reinterpret_cast<uintptr_t>(p) & (n - 1)) == 0;
}

bool supported(const OnecatGdpStepDesc& d) {
  return d.num_tokens > 0 && (d.num_tokens <= 4 || d.num_tokens == 8 || d.num_tokens == 12) &&
         d.num_seqs > 0 && d.num_seqs <= 12 && d.num_k_heads == heads && d.num_v_heads == heads &&
         d.k_head_dim == 128 && d.v_head_dim == 64 && d.householder_rank == 3 &&
         d.conv_kernel == 4 && d.qkv_row_stride == stride && d.z_row_stride == stride &&
         d.decay_row_stride == stride && d.beta_row_stride == stride &&
         d.out_row_stride == values && std::isfinite(d.rms_eps) && d.rms_eps > 0 &&
         std::isfinite(d.qk_l2_eps) && d.qk_l2_eps > 0 && d.decay_lower_bound == 0 &&
         d.dt_bias_fp32 && !d.norm_before_gate && d.per_channel_norm_weight &&
         d.conv_bias == nullptr && d.qkv_raw && d.conv_state && d.state_slots &&
         d.query_start_loc && d.a_log && d.dt_bias && d.decay_raw && d.beta_raw &&
         aligned(d.ssm_state, 16) && aligned(d.gate_z, 4) && aligned(d.conv_weight, 4) &&
         aligned(d.o_norm_weight, 4) && aligned(d.output, 4) && aligned(d.qkv_conv_scratch, 4) &&
         aligned(d.o_f32_scratch, 4);
}
}  // namespace

extern "C" OnecatStatus onecat_gdp_forward_single(OnecatSession sess, const OnecatGdpStepDesc* desc,
                                                  OnecatStream stream) {
  if (desc && desc->num_tokens == 0 && desc->num_seqs >= 0) return ONECAT_OK;
  if (!desc || !supported(*desc)) {
    onecat::detail::set_last_error("onecat_gdp_forward_single: unsupported short GDP descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice guard(onecat::sm70::resolve_device(sess, stream));
  if (guard.err != cudaSuccess) return onecat::detail::check_cuda(guard.err, "GDP device");
  gdp_single_kernel<<<dim3(heads, desc->num_seqs, parts), threads, 0,
                      onecat::detail::unwrap_stream(stream)>>>(*desc);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_gdp_forward_single");
}
