// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Included after the wide-residual arithmetic in nvlink_fused_wide_res.cu.
#pragma once

namespace onecat::comm {
namespace {

constexpr int kWideVec = 3072 / 8;
constexpr int kWideShard = 1024 * kWideVec;
static_assert(2 * kWideShard * sizeof(uint4) <= kStageSlotBytes);
static_assert((kWideShard + 4 * kMaxBarrierBlocks) * sizeof(uint4) <= kStageSlotBytes);

// The CTA barriers order all lanes before the three release stores and
// after their matching acquire loads. Only the signaling warp crosses the
// system-scope fence. Poll local memory without acquiring on every miss.
static __device__ __forceinline__ void wide_barrier(
    const P2PDevTable* tbl, uint32_t* const* flags, int self, uint32_t gen) {
  __syncthreads();
  const int p = threadIdx.x;
  if (p < 4 && p != self) {
    const int base = blockIdx.x * kMaxP2PRanks;
    st_release_sys_u32(flags[p] + base + self, gen);
    const uint32_t* flag = flags[self] + base + p;
    uint32_t misses = 0;
    do {
      uint32_t seen;
      asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(seen) : "l"(flag));
      if (int32_t(seen - gen) >= 0 && int32_t(ld_acquire_sys_u32(flag) - gen) >= 0) break;
      spin_miss(tbl, misses);
    } while (true);
  }
  __syncthreads();
}

static __device__ __forceinline__ uint4 wide_addresses(void* out1, void* out2) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(out1);
  const uintptr_t b = reinterpret_cast<uintptr_t>(out2);
  return make_uint4(a, a >> 32, b, b >> 32);
}

template<bool SECOND>
static __device__ __forceinline__ void wide_send(
    const uint4* destinations, int self, int index, uint4 value) {
#pragma unroll
  for (int s = 1; s <= 3; ++s) {
    const uint4 a = destinations[(self + s) & 3];
    const uintptr_t ptr = SECOND ? (uintptr_t(a.w) << 32) | a.z
                                 : (uintptr_t(a.y) << 32) | a.x;
    st_cs_v4_u32(reinterpret_cast<uint4*>(ptr) + index, value);
  }
}

// Each block owns the same local row indices on all ranks. Two incoming
// partials fit in stage_in, the third in stage_out. The tail of stage_out
// carries one pair of output addresses per block and sender. No all-gather
// staging or second turn is needed even with two reads and 4096 rows.
template<bool R2, bool COMPLETE, bool SEND1, bool SEND2>
__global__ __launch_bounds__(384, 2) void p2p_wide_direct_kernel(
    const P2PDevTable* tbl, OnecatCommWideResDesc d, int self) {
  constexpr bool gather = SEND1 || SEND2;
  constexpr bool links = !COMPLETE || gather;
  __shared__ float w[3], keep[3], f1[3], f2[3], warp[2][64];
  __shared__ uint4 dest[4];
  const int t = threadIdx.x;
  const int share = d.num_tokens / 4;
  const int p1 = (self + 1) & 3, p2 = (self + 2) & 3, p3 = (self + 3) & 3;
  const auto* update = static_cast<const uint4*>(d.update_partial);
  const uint32_t gen = links ? ld_global_cv_u32(tbl->local_gen) + 1u : 0u;
  const int slot = gen & 1;
  const int addr = kWideShard + blockIdx.x * 4;
  if (t < 3) {
    w[t] = 2.f * (1.f / (1.f + expf(-__ldg(d.write_logit + t))));
    keep[t] = fmaf(1.f / (1.f + expf(__ldg(d.retention_logit + t))), -d.max_forget, 1.f);
    f1[t] = __half2float(__float2half_rn(1.f / (1.f + expf(-__ldg(d.read_logit1 + t)))));
    if constexpr (R2)
      f2[t] = __half2float(__float2half_rn(1.f / (1.f + expf(-__ldg(d.read_logit2 + t)))));
    if constexpr (gather) {
      auto* mailbox = static_cast<uint4*>(tbl->stage_out[slot][(self + t + 1) & 3]);
      st_cs_v4_u32(mailbox + addr + self, wide_addresses(d.out1, d.out2));
    }
  }

  if constexpr (!COMPLETE) {
    auto* to1 = static_cast<uint4*>(tbl->stage_out[slot][p1]);
    auto* to2 = static_cast<uint4*>(tbl->stage_in[slot][p2]) + kWideShard;
    auto* to3 = static_cast<uint4*>(tbl->stage_in[slot][p3]);
    for (int row = blockIdx.x; row < share; row += gridDim.x) {
      const int i = row * kWideVec + t;
      const uint4 a = update[p1*share*kWideVec + i];
      const uint4 b = update[p2*share*kWideVec + i];
      const uint4 c = update[p3*share*kWideVec + i];
      st_cs_v4_u32(to1 + i, a);
      st_cs_v4_u32(to2 + i, b);
      st_cs_v4_u32(to3 + i, c);
    }
  }

  if constexpr (links)
    wide_barrier(tbl, tbl->ready_flags[slot], self, gen);
  if constexpr (gather) {
    if (t < 4 && t != self)
      dest[t] = ld_global_cv_v4_u32(static_cast<const uint4*>(tbl->stage_out[slot][self]) + addr + t);
  }
  __syncthreads();

  int bank = 0;
  for (int row = blockIdx.x; row < share; row += gridDim.x) {
    const int i = row * kWideVec + t;
    const int g = (self * share + row) * kWideVec;
    const int idx = g + t;
    const auto* in = static_cast<const uint4*>(d.streams_in) + 3*g + t;
    uint4 a = in[0], b = in[kWideVec], c = in[2*kWideVec];
    uint4 delta = update[idx];
    if constexpr (!COMPLETE) {
      const auto* local = static_cast<const uint4*>(tbl->stage_in[slot][self]);
      const uint4 v1 = ld_global_cv_v4_u32(local + i);
      const uint4 v2 = ld_global_cv_v4_u32(local + kWideShard + i);
      const uint4 v3 = ld_global_cv_v4_u32(static_cast<const uint4*>(tbl->stage_out[slot][self]) + i);
      float x0, x1, x2, x3, x4, x5, x6, x7;
      reduce4_sym_fp16_u4(delta, v1, v2, v3, x0, x1, x2, x3, x4, x5, x6, x7);
      delta = pack_f8_to_u4(x0, x1, x2, x3, x4, x5, x6, x7);
    }

    uint4 m{}, n{};
    wr_s3_pair<true, R2>(a.x, b.x, c.x, delta.x, w, keep, f1, f2, m.x, n.x);
    wr_s3_pair<true, R2>(a.y, b.y, c.y, delta.y, w, keep, f1, f2, m.y, n.y);
    wr_s3_pair<true, R2>(a.z, b.z, c.z, delta.z, w, keep, f1, f2, m.z, n.z);
    wr_s3_pair<true, R2>(a.w, b.w, c.w, delta.w, w, keep, f1, f2, m.w, n.w);
    auto* out = static_cast<uint4*>(d.streams_out) + 3*g + t;
    out[0] = a;
    out[kWideVec] = b;
    out[2*kWideVec] = c;

    // Each thread keeps its eight elements across the RMS reduction. Two
    // scratch banks protect delayed readers until the next row's barrier.
    float s1, s2;
    wr_block_reduce_pair(wr_sum_sq_u4(m), R2 ? wr_sum_sq_u4(n) : 0.f, warp[bank], s1, s2);
    bank ^= 1;
    const uint4 z1 = wr_scale_rms_u4(m, __ldg(static_cast<const uint4*>(d.norm_weight1) + t),
                                     rsqrtf(s1 / float(d.hidden_size) + d.eps1));
    static_cast<uint4*>(d.out1)[idx] = z1;
    if constexpr (SEND1) wide_send<false>(dest, self, idx, z1);
    if constexpr (R2) {
      const uint4 z2 = wr_scale_rms_u4(n, __ldg(static_cast<const uint4*>(d.norm_weight2) + t),
                                       rsqrtf(s2 / float(d.hidden_size) + d.eps2));
      static_cast<uint4*>(d.out2)[idx] = z2;
      if constexpr (SEND2) wide_send<true>(dest, self, idx, z2);
    }
  }
  if constexpr (links) {
    wide_barrier(tbl, tbl->gather_flags[slot], self, gen);
    p2p_commit_generation(tbl, gen);
  }
}

template<bool R2, bool COMPLETE, bool SEND1>
void wide_launch(const P2PDevTable* table, const OnecatCommWideResDesc& d, int rank,
                 bool send2, int blocks, cudaStream_t st) {
  if (R2 && send2)
    p2p_wide_direct_kernel<R2, COMPLETE, SEND1, true><<<blocks,384,0,st>>>(table, d, rank);
  else
    p2p_wide_direct_kernel<R2, COMPLETE, SEND1, false><<<blocks,384,0,st>>>(table, d, rank);
}

template<bool R2, bool COMPLETE>
void wide_reads(const P2PDevTable* table, const OnecatCommWideResDesc& d, int rank,
                int flags, int blocks, cudaStream_t st) {
  if (flags & 2) wide_launch<R2, COMPLETE, false>(table, d, rank, !(flags & 4), blocks, st);
  else wide_launch<R2, COMPLETE, true>(table, d, rank, !(flags & 4), blocks, st);
}

}  // namespace
}  // namespace onecat::comm

extern "C" OnecatStatus onecat_comm_prefill_wide_res_fast_fp16(
    OnecatComm comm, const OnecatCommWideResDesc* d, int32_t flags, OnecatStream stream) {
  using namespace onecat::comm;
  if (!comm || !d || flags < 0 || flags > 7 || d->num_streams != 3 ||
      d->num_tokens <= 0 || (d->num_tokens & 3) || !d->write_logit || !d->retention_logit ||
      !d->read_logit1 || !d->norm_weight1 || !d->out1 || !d->update_partial ||
      !d->streams_in || !d->streams_out ||
      (d->read_logit2 && (!d->norm_weight2 || !d->out2 || d->out1 == d->out2))) {
    onecat::detail::set_last_error("onecat_comm_prefill_wide_res_fast_fp16: bad argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  const bool r2 = d->read_logit2 != nullptr;
  const uintptr_t bits = uintptr_t(d->streams_in) | uintptr_t(d->streams_out) | uintptr_t(d->update_partial) |
      uintptr_t(d->norm_weight1) | uintptr_t(d->out1) | (r2 ? uintptr_t(d->norm_weight2) | uintptr_t(d->out2) : 0);
  if (comm->backend != CommBackend::LOCAL_P2P || !comm->p2p_group || !comm->p2p_group->all_p2p ||
      comm->p2p_group->world_size != 4 || d->hidden_size != 3072 || d->num_tokens > 4096 || (bits & 15u))
    return ONECAT_ERR_UNSUPPORTED;
  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  int sms;
  const auto code = query_onecat_stream_sm_count(comm->device_id, stream, &sms);
  if (code != ONECAT_OK) return code;
  // The two exchanges around a full row-sharded expert layer benefit from
  // more concurrent rows. Smaller chunks spend more time signaling peers.
  const bool split = (!r2 && flags == ONECAT_ROWS_OUT1_OWN) ||
                     (r2 && flags == (ONECAT_ROWS_UPDATE_OWN | ONECAT_ROWS_OUT2_OWN));
  const int cap = split && d->num_tokens == 4096 ? 40 : 32;
  const int blocks = std::min(std::min(cap, sms), d->num_tokens/4);
  const auto* table = comm->p2p_group->dev_tables[comm->rank];
  const auto st = onecat::detail::unwrap_stream(stream);
  if (r2) {
    if (flags & 1) wide_reads<true,true>(table, *d, comm->rank, flags, blocks, st);
    else wide_reads<true,false>(table, *d, comm->rank, flags, blocks, st);
  } else {
    if (flags & 1) wide_reads<false,true>(table, *d, comm->rank, flags, blocks, st);
    else wide_reads<false,false>(table, *d, comm->rank, flags, blocks, st);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}
