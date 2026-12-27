// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Two prompt rows, each with its own causal mask. The K/V tile is loaded once.
#include "dcp_hmma_common.cuh"
#include "comm/comm_internal.hpp"
#include "onecat/comm.h"
#include <cmath>

namespace {
using Desc = OnecatDcpTokenSparseMqaDesc;
using namespace onecat::dcp_detail;
constexpr int Picks = 2048, Words = 2 * Picks + 1, Threads = 256;

// The query owner is also the consumer of this shard's partial answer.
// Publish the addresses every launch, including during graph replay.
struct alignas(16) Peer {
  const uint4* query;
  char* result;
};
static_assert(sizeof(Peer) == 16);

__global__ void publish_peer(Peer* mine, Peer addresses) {
  *mine = addresses;
}

__device__ int chat(const Desc& d, int t) {
  if (t >= d.num_tokens) return -1;
  int s = d.token_to_seq ? d.token_to_seq[t]
                         : (d.max_q_len > 0 ? t / d.max_q_len : t);
  return s >= 0 && s < d.num_seqs ? s : -1;
}

__device__ int slot_for(const Desc& d, int s, int pos, int limit) {
  if (pos < 0 || pos >= limit || pos / 16 >= d.max_blocks_per_seq) return -1;
  int vb = d.block_table[int64_t(s) * d.max_blocks_per_seq + pos / 16];
  if (vb < 0) return -1;
  int pb = d.virtual_dummy_block > 0 && vb == d.virtual_dummy_block
               ? d.phys_dummy_block
               : ((vb & 3) == d.dcp_rank ? vb / 4 : -1);
  return pb >= 0 ? pb * 16 + pos % 16 : -1;
}

// Only the first row enters the table. At most 2048 entries in 4096 slots
// guarantee a vacant slot. Probe the immutable table for the second row.
// Compact by input order, never by arrival order of atomics.
__global__ __launch_bounds__(Threads, 2) void pair_lists(Desc d, int offset,
                                                         int* output) {
  __shared__ int table[4096], packed[4096], prefix[128];
  int t = 2 * (blockIdx.x + offset), tid = threadIdx.x, lane = tid % 32;
  const int a = chat(d, t), b = chat(d, t + 1);
  const bool share = a == b && a >= 0;
  const auto* first = d.topk_tokens + int64_t(t) * Picks;
  for (int j = tid; j < 4096; j += Threads) table[j] = -1;
  __syncthreads();
#pragma unroll
  for (int row = 0; row < 2; ++row) {
    int s = row ? b : a;
    int limit = s >= 0 ? d.seq_lens[s] : 0;
    if (s >= 0 && d.query_positions)
      limit = min(limit, d.query_positions[t + row] + 1);
    for (int j = tid; j < Picks; j += Threads) {
      const int pos = limit > 0 ? first[row * Picks + j] : -1;
      int sl = slot_for(d, s, pos, limit);
      if (share && sl >= 0) {
        unsigned h = (unsigned(pos) * 2654435769u) >> 20;
        if (!row) {
          while (atomicCAS(table + h, -1, j) != -1) h = (h + 1) & 4095;
        } else {
          for (int idx = table[h]; idx >= 0; idx = table[h]) {
            if (first[idx] == pos) {
              atomicOr(packed + idx, 2);
              sl = -1;
              break;
            }
            h = (h + 1) & 4095;
          }
        }
      }
      packed[row * Picks + j] = sl < 0 ? 0 : ((sl << 2) | (1 << row));
    }
    __syncthreads();
  }
  int* dst = output + blockIdx.x * Words;
  for (int j = tid; j < 4096; j += Threads) {
    unsigned bits = __ballot_sync(~0u, packed[j] != 0);
    if (!lane) prefix[j / 32] = __popc(bits);
  }
  __syncthreads();
  if (tid < 32) {
    const int i = tid * 4;
    int x = prefix[i], y = prefix[i + 1], z = prefix[i + 2], w = prefix[i + 3];
    int n = x + y + z + w, end = n;
#pragma unroll
    for (int k = 1; k < 32; k *= 2) {
      int v = __shfl_up_sync(~0u, end, k);
      if (lane >= k) end += v;
    }
    if (lane == 31) dst[0] = end;
    prefix[i] = end - n;
    prefix[i + 1] = end - n + x;
    prefix[i + 2] = end - z - w;
    prefix[i + 3] = end - w;
  }
  __syncthreads();
  for (int j = tid; j < 4096; j += Threads) {
    int v = packed[j];
    unsigned bits = __ballot_sync(~0u, v != 0);
    if (v) dst[1 + prefix[j / 32] + __popc(bits & ((1u << lane) - 1))] = v;
  }
}

struct alignas(16) Shared {
  half q[32][264];
  half kv[32][256];
  float other[32][36];
  half p[2][32][36];
  float ks[32], vs[32], alpha[32], mass[32], peak[32];
  int mask[32];
};
static_assert(sizeof(Shared) <= 48 * 1024);

template <bool FP8>
struct Tile {
  uint4 data[4];
  __device__ __forceinline__ void fetch(const void* source, const int* list,
                                        int count) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int row = tid / 32 + i * 8;
      int slot = row < count ? list[row] >> 2 : -1;
      int64_t index = int64_t(slot) * 32 + tid % 32;
      uint4 val = make_uint4(0, 0, 0, 0);
      if (slot >= 0) {
        if constexpr (FP8) {
          uint2 raw = __ldg(static_cast<const uint2*>(source) + index);
          val.x = raw.x;
          val.y = raw.y;
        } else
          val = __ldg(static_cast<const uint4*>(source) + index);
      }
      data[i] = val;
    }
  }
  __device__ __forceinline__ void publish(Shared& sm) const {
    int tid = threadIdx.x, lane = tid % 32;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int row = tid / 32 + i * 8;
      uint4 x = data[i];
      int col = swizzle_c4(row, lane * 2);
      auto* dst = reinterpret_cast<uint2*>(sm.kv[row]);
      if constexpr (FP8) {
        dst[col] = make_uint2(e4m3x2_to_half2_div256(x.x, 0x4140u),
                              e4m3x2_to_half2_div256(x.x, 0x4342u));
        dst[col ^ 1] = make_uint2(e4m3x2_to_half2_div256(x.y, 0x4140u),
                                  e4m3x2_to_half2_div256(x.y, 0x4342u));
      } else {
        dst[col] = make_uint2(x.x, x.y);
        dst[col ^ 1] = make_uint2(x.z, x.w);
      }
    }
  }
};

// Use the same two 128-wide dot products and HMMA fragments as the one-row
// kernel. Each half sends the four scores owned by its partner through SMEM.
__device__ __forceinline__ void scores(Shared& sm, int half_id, int group,
                                       int re, int ro, int c,
                                       float (&local)[4]) {
  int lane = threadIdx.x % 32, row = (lane & 3) + ((lane & 16) >> 2);
  int key = ((lane >> 2) & 3) * 8 + row;
  auto* q =
      reinterpret_cast<const uint4*>(sm.q[group * 8 + row] + half_id * 128);
  auto* k = reinterpret_cast<const uint2*>(sm.kv[key]);
  int flip = swizzle_c4(key, half_id * 32);
  MmaTile8x32 even, odd;
  even.zero();
  odd.zero();
#pragma unroll 4
  for (int j = 0; j < 16; ++j) {
    auto v = q[j];
    uint2 x = k[flip ^ (j * 2)], y = k[flip ^ (j * 2 + 1)];
    even.mma_rc(v.x, v.y, x.x, x.y);
    odd.mma_rc(v.z, v.w, y.x, y.y);
  }
  float2 a = make_float2(even.v0 + odd.v0, even.v1 + odd.v1);
  float2 b = make_float2(even.v2 + odd.v2, even.v3 + odd.v3);
  float2 u = make_float2(even.v4 + odd.v4, even.v5 + odd.v5);
  float2 v = make_float2(even.v6 + odd.v6, even.v7 + odd.v7);
  float* other = sm.other[half_id ? re : ro] + c;
  *reinterpret_cast<float2*>(other) = half_id ? a : b;
  *reinterpret_cast<float2*>(other + 4) = half_id ? u : v;
  local[0] = half_id ? b.x : a.x;
  local[1] = half_id ? b.y : a.y;
  local[2] = half_id ? v.x : u.x;
  local[3] = half_id ? v.y : u.y;
}

__device__ __forceinline__ void softmax(Shared& sm, int row, int c,
                                        float (&local)[4], float& peak,
                                        float& mass) {
  const int bit = 1 << (row / 16);
  float maxval = -FLT_MAX;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int j = c + (i / 2) * 4 + i % 2;
    float s = (local[i] + sm.other[row][j]) * sm.ks[j];
    local[i] = (sm.mask[j] & bit) ? s : -FLT_MAX;
    maxval = fmaxf(maxval, local[i]);
  }
  const float next = fmaxf(peak, row_reduce_max_8(maxval));
  float factor = next > peak ? fast_exp2(peak - next) : 1.f;
  float sum = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int j = c + (i / 2) * 4 + i % 2;
    float p = local[i] > -FLT_MAX ? fast_exp2(local[i] - next) : 0.f;
    sum += p;
    // Keep the rounding residual. This makes a change in tile boundaries
    // substantially less visible than one FP16 probability per key.
    float scaled = p * sm.vs[j];
    half hi = __float2half_rn(scaled);
    sm.p[0][row][j] = hi;
    sm.p[1][row][j] = __float2half_rn(scaled - float(hi));
  }
  mass = fmaf(mass, factor, row_reduce_sum_8(sum));
  peak = next;
  if ((threadIdx.x & 14) == 0) sm.alpha[row] = factor;
}

__device__ __forceinline__ void values(Shared& sm, int half_id, int group,
                                       int re, int ro, MmaTile8x32 (&out)[4]) {
  int lane = threadIdx.x % 32,
      row = group * 8 + (lane & 3) + ((lane & 16) >> 2);
  int col = half_id * 32 + ((lane >> 2) & 3) * 2 + (lane >> 4);
#pragma unroll
  for (int i = 0; i < 4; ++i) out[i].scale_rows(sm.alpha[re], sm.alpha[ro]);
#pragma unroll 2
  for (int t = 0; t < 32; t += 4) {
    uint2 p = *reinterpret_cast<const uint2*>(sm.p[0][row] + t);
    uint2 lo = *reinterpret_cast<const uint2*>(sm.p[1][row] + t);
    int v = t + (lane & 3);
    auto* base = reinterpret_cast<const uint2*>(sm.kv[v]);
    int k = swizzle_c4(v, col);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      auto b = base[k ^ (i * 8)];
      out[i].mma_rr(p.x, p.y, b.x, b.y);
      out[i].mma_rr(lo.x, lo.y, b.x, b.y);
    }
  }
}

template <bool FP8, bool Direct>
__global__ __launch_bounds__(Threads, 2) void pair_attention(Desc d, int offset,
                                                             const int* lists) {
  __shared__ Shared sm;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int first = 2 * (offset + blockIdx.x);
  const int active = min(2, d.num_tokens - first) * 16;
  const int* list = lists + blockIdx.x * Words;
  const int n = list[0];
  ++list;
  const int group = warp / 2, half_id = warp % 2;
  const int re = group * 8 + ((lane & 16) >> 2) + (lane & 1), ro = re + 2;
  const int my = half_id ? ro : re, col = ((lane >> 2) & 3) * 8 + (lane & 2);
  const float scale = d.softmax_scale * kDcpLog2E;
  const auto* peers = static_cast<const Peer*>(d.workspace) + 1;
#pragma unroll
  for (int j = tid; j < 32 * 32; j += Threads) {
    int h = j / 32;
    const int owner = (h / 4) % 4;
    auto* query = Direct ? peers[owner].query : static_cast<const uint4*>(d.q);
    int64_t row = (first + h / 16) * 4 + h % 4;
    if constexpr (!Direct) row += int64_t(owner) * d.num_tokens * 4;
    auto q =
        h < active ? __ldg(query + row * 32 + lane) : make_uint4(0, 0, 0, 0);
    reinterpret_cast<uint4*>(sm.q[h])[lane] = q;
  }
  MmaTile8x32 out[4];
#pragma unroll
  for (auto& o : out) o.zero();
  float peak = -FLT_MAX, mass = 0.f;
  Tile<FP8> k, v;
  k.fetch(d.k_cache, list, n);
  for (int t = 0; t < n; t += 32) {
    k.publish(sm);
    if (tid < 32) {
      int entry = t + tid < n ? list[t + tid] : 0;
      int sl = entry >> 2;
      sm.mask[tid] = entry & 3;
      sm.ks[tid] = scale * (FP8 && entry ? d.k_scales[sl] * 256.f : 1.f);
      sm.vs[tid] = FP8 && entry ? d.v_scales[sl] * 128.f : 1.f;
    }
    v.fetch(d.v_cache, list + t, n - t);
    __syncthreads();
    float raw[4];
    scores(sm, half_id, group, re, ro, col, raw);
    __syncthreads();
    v.publish(sm);
    if (t + 32 < n) k.fetch(d.k_cache, list + t + 32, n - t - 32);
    softmax(sm, my, col, raw, peak, mass);
    __syncthreads();
    values(sm, half_id, group, re, ro, out);
    __syncthreads();
  }
  if ((lane & 14) == 0) {
    sm.mass[my] = mass;
    sm.peak[my] = peak;
  }
  __syncthreads();
  float a = sm.mass[re], b = sm.mass[ro];
  float ae = a > 0 ? (FP8 ? 2.f : 1.f) / a : 0.f;
  float ao = b > 0 ? (FP8 ? 2.f : 1.f) / b : 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    out[i].store_half_smem(sm.q[0], 264, re, ro, half_id * 128 + i * 32 + col,
                           ae, ao);
  __syncthreads();
#pragma unroll
  for (int j = tid; j < 32 * 32; j += Threads) {
    int h = j / 32;
    if (h < active) {
      int row = (first + h / 16) * 4 + h % 4;
      const int owner = (h / 4) % 4;
      auto peer = (Direct ? d.dcp_rank : owner) * d.peer_stride_bytes;
      auto* op = (Direct ? peers[owner].result : static_cast<char*>(d.out_local)) + peer;
      reinterpret_cast<uint4*>(op)[row * 32 + lane] =
          reinterpret_cast<const uint4*>(sm.q[h])[lane];
      if (!lane) {
        auto* lp = Direct ? op + d.num_tokens * 2048
                          : reinterpret_cast<char*>(d.lse_local) + peer;
        float l = sm.mass[h];
        reinterpret_cast<float*>(lp)[row] =
            l > 0 ? (sm.peak[h] + __log2f(l)) * kDcpLn2 : -INFINITY;
      }
    }
  }
}
template <bool Direct>
OnecatStatus run_pair(OnecatComm comm, const Desc* desc, OnecatStream stream) {
  if (!desc) return ONECAT_ERR_INVALID_ARG;
  const auto& d = *desc;
  const bool fp8 = d.kv_codec == ONECAT_KV_FP8_E4M3;
  constexpr size_t bytes = Words * sizeof(int);
  constexpr size_t header = Direct ? 5 * sizeof(Peer) : 0;
  if (d.num_tokens <= 64 || d.num_seqs <= 0 || d.dcp_size != 4 ||
      d.dcp_rank < 0 || d.dcp_rank >= 4 ||
      (Direct ? d.q_is_ag_layout != 0 : !d.q_is_ag_layout) ||
      d.block_size != 16 || d.num_q_heads != 4 || d.num_kv_heads != 1 ||
      d.head_dim != 256 || d.top_k != Picks || d.topk_stride != Picks ||
      d.max_blocks_per_seq <= 0 || (!fp8 && d.kv_codec != ONECAT_KV_FP16) ||
      (fp8 && (!d.k_scales || !d.v_scales)) || !d.q || !d.block_table ||
      !d.topk_tokens || !d.k_cache || !d.v_cache || !d.seq_lens ||
      !d.out_local || !d.lse_local || !d.workspace ||
      d.workspace_bytes < header + bytes ||
      d.peer_stride_bytes < 2064LL * d.num_tokens || d.peer_stride_bytes % 16 ||
      (reinterpret_cast<uintptr_t>(d.workspace) & 3) ||
      ((reinterpret_cast<uintptr_t>(d.q) |
        reinterpret_cast<uintptr_t>(d.out_local) |
        reinterpret_cast<uintptr_t>(d.k_cache) |
        reinterpret_cast<uintptr_t>(d.v_cache)) &
       15)) {
    onecat::detail::set_last_error(
        "invalid TP4 paired prompt attention descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  if constexpr (Direct) {
    if (!comm || comm->world_size != 4 || comm->rank != d.dcp_rank ||
        !stream || comm->device_id != onecat::detail::unwrap_stream_device(stream) ||
        d.num_tokens > 4096 || d.peer_stride_bytes != 2064LL * d.num_tokens ||
        (reinterpret_cast<uintptr_t>(d.workspace) & 15) ||
        d.q == d.out_local ||
        uintptr_t(d.lse_local) != uintptr_t(d.out_local) + d.num_tokens * 2048u) {
      onecat::detail::set_last_error("invalid TP4 peer attention layout or rank");
      return ONECAT_ERR_INVALID_ARG;
    }
    if (!onecat_comm_has_nvlink_p2p(comm)) {
      onecat::detail::set_last_error("peer attention requires a full NVLink mesh");
      return ONECAT_ERR_UNSUPPORTED;
    }
  }
  onecat::detail::ScopedDevice guard(
      onecat::detail::unwrap_stream_device(stream));
  if (guard.err != cudaSuccess)
    return onecat::detail::check_cuda(guard.err, "pair device");
  auto st = onecat::detail::unwrap_stream(stream);
  if constexpr (Direct) {
    auto* mine = static_cast<Peer*>(d.workspace);
    Peer local{static_cast<const uint4*>(d.q), static_cast<char*>(d.out_local)};
    publish_peer<<<1, 1, 0, st>>>(mine, local);
    auto status = onecat::sm70::check_kernel_launch("publish_peer");
    if (status != ONECAT_OK) return status;
    // Only addresses cross in the collective. The stream has finished
    // producing Q and reading the previous output before publication.
    status = onecat_comm_all_gather(comm, mine, mine + 1, sizeof(Peer),
                                    ONECAT_DTYPE_UINT8, stream);
    if (status != ONECAT_OK) return status;
  }
  int* lists = static_cast<int*>(d.workspace) + header / sizeof(int);
  const int total = d.num_tokens / 2 + d.num_tokens % 2;
  const int cap = int(std::min<size_t>(total, (d.workspace_bytes - header) / bytes));
  for (int offset = 0; offset < total; offset += cap) {
    int count = std::min(cap, total - offset);
    pair_lists<<<count, Threads, 0, st>>>(d, offset, lists);
    auto status = onecat::sm70::check_kernel_launch("pair_lists");
    if (status != ONECAT_OK) return status;
    if (fp8)
      pair_attention<true, Direct><<<count, Threads, 0, st>>>(d, offset, lists);
    else
      pair_attention<false, Direct><<<count, Threads, 0, st>>>(d, offset, lists);
    status = onecat::sm70::check_kernel_launch("pair_attention");
    if (status != ONECAT_OK) return status;
  }
  // No rank can reuse its Q or combine the incoming rows until every
  // rank's last pair kernel has completed on its stream.
  if constexpr (Direct) return onecat_comm_barrier(comm, stream);
  return ONECAT_OK;
}
}  // namespace

extern "C" OnecatStatus onecat_attn_dcp_token_sparse_mqa_pair(
    const OnecatDcpTokenSparseMqaDesc* desc, OnecatStream stream) {
  return run_pair<false>(nullptr, desc, stream);
}

extern "C" OnecatStatus onecat_attn_dcp_token_sparse_mqa_peer(
    OnecatComm comm, const OnecatDcpTokenSparseMqaDesc* desc, OnecatStream stream) {
  return run_pair<true>(comm, desc, stream);
}
