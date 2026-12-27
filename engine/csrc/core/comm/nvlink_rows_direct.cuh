// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Included behind nvlink_wide_direct.cuh (its barrier). The exchanges of a prompt chunk whose rows are dealt out in quarters, four
// ranks: heads across to the ranks that own the rows, the routed rows to everybody, and the latent norm of the own rows. The first
// two store straight into the other ranks' buffers: a barrier that hands over the addresses once every earlier reader is done,
// one trip over the links, a barrier behind the last store.
#pragma once

namespace onecat::comm {
namespace {

constexpr int kRowThreads = 384;
constexpr int kLatentVec = 768 / 8;

static __device__ __forceinline__ void st_cs_word(uint32_t* p, uint32_t v) {
  asm volatile("st.global.cs.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

// Two addresses a sender, for each block of its own, in the receiver's stage_out.
static __device__ __forceinline__ void post_addresses(const P2PDevTable* tbl, int slot, int self, const void* a, const void* b,
                                                      const void* c) {
  const int t = threadIdx.x;
  if (t >= 6) return;
  const int peer = (self + 1 + (t >> 1)) & 3;
  uint4* box = static_cast<uint4*>(tbl->stage_out[slot][peer]) + static_cast<size_t>(blockIdx.x) * 8 + self * 2 + (t & 1);
  const uintptr_t x = reinterpret_cast<uintptr_t>((t & 1) ? c : a), y = reinterpret_cast<uintptr_t>((t & 1) ? nullptr : b);
  st_cs_v4_u32(box, make_uint4(static_cast<uint32_t>(x), static_cast<uint32_t>(x >> 32), static_cast<uint32_t>(y),
                               static_cast<uint32_t>(y >> 32)));
}

static __device__ __forceinline__ uint4 posted(const P2PDevTable* tbl, int slot, int self, int peer, int which) {
  return ld_global_cv_v4_u32(static_cast<const uint4*>(tbl->stage_out[slot][self]) + static_cast<size_t>(blockIdx.x) * 8 + peer * 2 +
                             which);
}

static __device__ __forceinline__ uintptr_t low_half(uint4 v) { return (static_cast<uintptr_t>(v.y) << 32) | v.x; }
static __device__ __forceinline__ uintptr_t high_half(uint4 v) { return (static_cast<uintptr_t>(v.w) << 32) | v.z; }

// src [4 * rows, vec] uint4: this rank's columns of every row. dst [rows, 4 * vec]: every column of this rank's rows. vec <= 384.
__global__ __launch_bounds__(kRowThreads, 2) void p2p_rows_to_cols_direct_kernel(
    const P2PDevTable* tbl, const uint4* __restrict__ src, uint4* __restrict__ dst, int rows, int vec, int self) {
  const int t = threadIdx.x;
  const int lanes = kRowThreads / vec, lane = t / vec, col = t - lane * vec;
  const bool busy = lane < lanes;
  const int start = static_cast<int>(blockIdx.x) * lanes + lane, step = static_cast<int>(gridDim.x) * lanes;
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const int slot = gen & 1;
  post_addresses(tbl, slot, self, dst, nullptr, nullptr);
  if (busy)
    for (int row = start; row < rows; row += step)
      dst[(static_cast<size_t>(row) * 4 + self) * vec + col] = src[(static_cast<size_t>(self) * rows + row) * vec + col];
  wide_barrier(tbl, tbl->ready_flags[slot], self, gen);
  if (busy) {
#pragma unroll
    for (int s = 1; s < 4; ++s) {
      const int peer = (self + s) & 3;
      uint4* to = reinterpret_cast<uint4*>(low_half(posted(tbl, slot, self, peer, 0)));
      for (int row = start; row < rows; row += step)
        st_cs_v4_u32(to + (static_cast<size_t>(row) * 4 + self) * vec + col, src[(static_cast<size_t>(peer) * rows + row) * vec + col]);
    }
  }
  wide_barrier(tbl, tbl->gather_flags[slot], self, gen);
  p2p_commit_generation(tbl, gen);
}

// Rank r has filled rows [r * rows, (r + 1) * rows) of the three arrays; afterwards everybody has all rows.
__global__ __launch_bounds__(kRowThreads, 2) void p2p_gather_routes_direct_kernel(const P2PDevTable* tbl, uint4* latent, uint32_t* ids,
                                                                                  uint32_t* weights, int rows, int vec, int top_k,
                                                                                  int self) {
  const int t = threadIdx.x;
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const int slot = gen & 1;
  post_addresses(tbl, slot, self, latent, ids, weights);
  wide_barrier(tbl, tbl->ready_flags[slot], self, gen);
  uint4* to_latent[3];
  uint32_t *to_ids[3], *to_weights[3];
#pragma unroll
  for (int s = 0; s < 3; ++s) {
    const int peer = (self + 1 + s) & 3;
    const uint4 a = posted(tbl, slot, self, peer, 0);
    to_latent[s] = reinterpret_cast<uint4*>(low_half(a));
    to_ids[s] = reinterpret_cast<uint32_t*>(high_half(a));
    to_weights[s] = reinterpret_cast<uint32_t*>(low_half(posted(tbl, slot, self, peer, 1)));
  }
  const size_t start = static_cast<size_t>(blockIdx.x) * kRowThreads + t, step = static_cast<size_t>(gridDim.x) * kRowThreads;
  const size_t words = static_cast<size_t>(rows) * top_k, base_w = self * words;
  for (size_t i = start; i < words; i += step) {
    const uint32_t id = ids[base_w + i], w = weights[base_w + i];
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      st_cs_word(to_ids[s] + base_w + i, id);
      st_cs_word(to_weights[s] + base_w + i, w);
    }
  }
  const size_t quads = static_cast<size_t>(rows) * vec, base_q = self * quads;
  for (size_t i = start; i < quads; i += step) {
    const uint4 v = latent[base_q + i];
#pragma unroll
    for (int s = 0; s < 3; ++s) st_cs_v4_u32(to_latent[s] + base_q + i, v);
  }
  wide_barrier(tbl, tbl->gather_flags[slot], self, gen);
  p2p_commit_generation(tbl, gen);
}

// hidden [4 * rows, 768]: partial sums of every row. Afterwards this rank's rows hold the sum over the ranks behind the RMS norm; the
// other rows are left as they are. Four rows side by side, 96 threads each; the same order of additions as
// p2p_prefill_push_rs_rms_norm_own_rows_fp16_kernel, so the same bytes. One barrier: the partial sums go to the slot of this turn.
__global__ __launch_bounds__(kRowThreads, 2) void p2p_own_rows_norm_direct_kernel(const P2PDevTable* tbl, uint4* hidden,
                                                                                  const uint4* __restrict__ weight, float eps, int rows,
                                                                                  int self) {
  constexpr int kGroups = kRowThreads / kLatentVec;
  __shared__ float sums[2][kRowThreads / 32];
  const int t = threadIdx.x, group = t / kLatentVec, col = t - group * kLatentVec;
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  const int slot = gen & 1;
  const size_t shard = static_cast<size_t>(rows) * kLatentVec;
  const int first = static_cast<int>(blockIdx.x) * kGroups, step = static_cast<int>(gridDim.x) * kGroups;
  const uint4 w = __ldg(weight + col);
  for (int row = first + group; row < rows; row += step) {
    const size_t i = static_cast<size_t>(row) * kLatentVec + col;
#pragma unroll
    for (int s = 1; s < 4; ++s) {
      const int peer = (self + s) & 3, place = self < peer ? self : self - 1;
      st_cs_v4_u32(static_cast<uint4*>(tbl->stage_in[slot][peer]) + place * shard + i, hidden[peer * shard + i]);
    }
  }
  wide_barrier(tbl, tbl->ready_flags[slot], self, gen);
  const uint4* in = static_cast<const uint4*>(tbl->stage_in[slot][self]);
  int bank = 0;
  for (int base = first; base < rows; base += step, bank ^= 1) {
    const int row = base + group;
    const size_t i = static_cast<size_t>(row) * kLatentVec + col;
    uint4 x = make_uint4(0u, 0u, 0u, 0u);
    float sum = 0.0f;
    if (row < rows) {
      uint4 v[3];
#pragma unroll
      for (int s = 1; s < 4; ++s) {
        const int peer = (self + s) & 3;
        v[s - 1] = ld_global_cv_v4_u32(in + (peer < self ? peer : peer - 1) * shard + i);
      }
      float a0, a1, a2, a3, a4, a5, a6, a7;
      reduce4_sym_fp16_u4(hidden[self * shard + i], v[0], v[1], v[2], a0, a1, a2, a3, a4, a5, a6, a7);
      x = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
      sum = sum_sq_u4(x);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if ((t & 31) == 0) sums[bank][t >> 5] = sum;
    __syncthreads();
    const float* part = &sums[bank][group * (kLatentVec / 32)];
    const float total = (part[0] + part[2]) + part[1];
    if (row < rows)
      hidden[self * shard + i] = norm_scale_u4(x, w, rsqrtf(total / static_cast<float>(kLatentVec * 8) + eps), 0.0f);
  }
  p2p_commit_generation(tbl, gen);
}

OnecatStatus row_exchange_ready(OnecatComm comm, uintptr_t addresses) {
  if (comm->backend != CommBackend::LOCAL_P2P || !comm->p2p_group || !comm->p2p_group->all_p2p || comm->p2p_group->world_size != 4 ||
      (addresses & 15u) != 0u)
    return ONECAT_ERR_UNSUPPORTED;
  return ONECAT_OK;
}

}  // namespace
}  // namespace onecat::comm

extern "C" OnecatStatus onecat_comm_prefill_rows_to_cols_direct(OnecatComm comm, const void* src, void* dst, int32_t rows_each,
                                                                int32_t cols_each, OnecatStream stream) {
  using namespace onecat::comm;
  if (!comm || !src || !dst || src == dst || rows_each < 0 || cols_each <= 0) {
    onecat::detail::set_last_error("onecat_comm_prefill_rows_to_cols_direct: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (rows_each == 0) return ONECAT_OK;
  const OnecatStatus ready = row_exchange_ready(comm, reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst));
  if (ready != ONECAT_OK || (cols_each & 7) != 0 || cols_each / 8 > kRowThreads) return ONECAT_ERR_UNSUPPORTED;
  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  int32_t sms = 0;
  if (const OnecatStatus s = query_onecat_stream_sm_count(comm->device_id, stream, &sms); s != ONECAT_OK) return s;
  const int lanes = kRowThreads / (cols_each / 8);
  const int blocks = std::max(1, std::min((rows_each + lanes - 1) / lanes, std::min(40, sms)));
  p2p_rows_to_cols_direct_kernel<<<blocks, kRowThreads, 0, onecat::detail::unwrap_stream(stream)>>>(
      comm->p2p_group->dev_tables[comm->rank], static_cast<const uint4*>(src), static_cast<uint4*>(dst), rows_each, cols_each / 8,
      comm->rank);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_comm_prefill_gather_routes_direct(OnecatComm comm, void* latent_fp16, int32_t* ids, float* weights,
                                                                 int32_t rows_each, int32_t latent_dim, int32_t top_k,
                                                                 OnecatStream stream) {
  using namespace onecat::comm;
  if (!comm || !latent_fp16 || !ids || !weights || rows_each < 0 || latent_dim <= 0 || top_k <= 0) {
    onecat::detail::set_last_error("onecat_comm_prefill_gather_routes_direct: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (rows_each == 0) return ONECAT_OK;
  const OnecatStatus ready = row_exchange_ready(comm, reinterpret_cast<uintptr_t>(latent_fp16));
  if (ready != ONECAT_OK || (latent_dim & 7) != 0) return ONECAT_ERR_UNSUPPORTED;
  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  int32_t sms = 0;
  if (const OnecatStatus s = query_onecat_stream_sm_count(comm->device_id, stream, &sms); s != ONECAT_OK) return s;
  const int blocks = std::max(1, std::min((rows_each * (latent_dim / 8) + kRowThreads - 1) / kRowThreads, std::min(40, sms)));
  p2p_gather_routes_direct_kernel<<<blocks, kRowThreads, 0, onecat::detail::unwrap_stream(stream)>>>(
      comm->p2p_group->dev_tables[comm->rank], static_cast<uint4*>(latent_fp16), reinterpret_cast<uint32_t*>(ids),
      reinterpret_cast<uint32_t*>(weights), rows_each, latent_dim / 8, top_k, comm->rank);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_comm_prefill_own_rows_norm_direct(OnecatComm comm, const OnecatCommRmsNormDesc* desc, OnecatStream stream) {
  using namespace onecat::comm;
  if (!comm || !desc || !desc->hidden_inout || !desc->norm_weight || desc->residual_inout || desc->gemma_style || desc->num_tokens < 0 ||
      (desc->num_tokens & 3) != 0) {
    onecat::detail::set_last_error("onecat_comm_prefill_own_rows_norm_direct: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int rows = desc->num_tokens / 4;
  if (rows == 0) return ONECAT_OK;
  const OnecatStatus ready =
      row_exchange_ready(comm, reinterpret_cast<uintptr_t>(desc->hidden_inout) | reinterpret_cast<uintptr_t>(desc->norm_weight));
  if (ready != ONECAT_OK || desc->hidden_size != kLatentVec * 8 || 3u * static_cast<size_t>(rows) * kLatentVec * sizeof(uint4) > kStageSlotBytes)
    return ONECAT_ERR_UNSUPPORTED;
  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  int32_t sms = 0;
  if (const OnecatStatus s = query_onecat_stream_sm_count(comm->device_id, stream, &sms); s != ONECAT_OK) return s;
  const int blocks = std::max(1, std::min((rows + 3) / 4, std::min(40, sms)));
  p2p_own_rows_norm_direct_kernel<<<blocks, kRowThreads, 0, onecat::detail::unwrap_stream(stream)>>>(
      comm->p2p_group->dev_tables[comm->rank], static_cast<uint4*>(desc->hidden_inout), static_cast<const uint4*>(desc->norm_weight),
      desc->eps, rows, comm->rank);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}
