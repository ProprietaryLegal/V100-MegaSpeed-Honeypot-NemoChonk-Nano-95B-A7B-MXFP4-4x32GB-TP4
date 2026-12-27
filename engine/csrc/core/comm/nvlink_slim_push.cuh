// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// The two pushes of a Mistral 5 layer in little program (four ranks, `..._slim` in comm.h): the same bytes as
// `p2p_allreduce_push_wide_res_rmsnorm_fp16_kernel` and `p2p_allreduce_push_moe_route_sum_rms_norm_fp16_kernel`.
//
// An SM keeps 128 KB of program and one layer runs more than that, so what a layer does not run twice is fetched
// again from L2. Today's residual push has one program for the half after the mixer (one read) and another for the
// half after the FFN (two reads). Here one program serves both: the number of reads is asked while it runs, each
// read goes through the same instructions, and what the host knows (peer addresses, 1/H) comes with the launch.
//
// Included by nvlink_direct_push.cu inside namespace onecat::comm, after the helpers whose arithmetic it shares.
#pragma once

// What both launches know before they run.
struct SlimBox {
  uint4* tx[2][3];  // by slot: this rank's channel in the mailbox of rank self + 1, + 2, + 3
  uint4* rx[2][3];  // by slot: the channel of rank self + 1, + 2, + 3 in this rank's mailbox
  const uint32_t* push_gen;
  const P2PDevTable* tbl;
};

struct SlimWideResArgs {
  SlimBox box;
  const uint4* update;
  const uint4* streams_in;
  uint4* streams_out;
  const float* logit[4];  // write, retention, first read, second read
  const uint4* norm_weight[2];
  uint4* out[2];
  float eps[2];
  float per_h;
  float max_forget;
  int rows;
  int hidden;
  int reads;  // 0, 1 or 2
};

struct SlimRouteSumArgs {
  SlimBox box;
  const float4* down;
  const int32_t* expert_ids;
  const float* expert_weights;
  const uint4* norm_weight;
  uint4* output;
  float eps;
  float per_h;
  int rows;
  int hidden;
  int num_experts;
};

static __device__ __forceinline__ uint4 slim_send(const SlimBox& box, uint32_t slot, size_t at, uint4 v) {
  if (__builtin_expect((slim_any_empty(v.x) | slim_any_empty(v.y) | slim_any_empty(v.z) | slim_any_empty(v.w)) != 0u, 0)) {
    v = make_uint4(slim_escape(v.x), slim_escape(v.y), slim_escape(v.z), slim_escape(v.w));
  }
#pragma unroll
  for (int p = 0; p < 3; ++p) st_volatile_v4_u32(box.tx[slot][p] + at, v);
  return v;
}

// Waits for the three peers' words, empties their places, returns (own + p2) + (p1 + p3) in FP16.
static __device__ __forceinline__ uint4 slim_receive(const SlimBox& box, uint32_t slot, size_t at, uint4 own) {
  uint4 *const r1 = box.rx[slot][0] + at, *const r2 = box.rx[slot][1] + at, *const r3 = box.rx[slot][2] + at;
  uint4 v1, v2, v3;
  for (uint32_t misses = 0u;;) {
    v1 = ld_volatile_v4_u32(r1);
    v2 = ld_volatile_v4_u32(r2);
    v3 = ld_volatile_v4_u32(r3);
    if ((slim_any_empty(v1.x) | slim_any_empty(v1.y) | slim_any_empty(v1.z) | slim_any_empty(v1.w) |
         slim_any_empty(v2.x) | slim_any_empty(v2.y) | slim_any_empty(v2.z) | slim_any_empty(v2.w) |
         slim_any_empty(v3.x) | slim_any_empty(v3.y) | slim_any_empty(v3.z) | slim_any_empty(v3.w)) == 0u) {
      break;
    }
    spin_miss(box.tbl, misses);
  }
  const uint4 empty = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
  st_cg_v4_u32(r1, empty);
  st_cg_v4_u32(r2, empty);
  st_cg_v4_u32(r3, empty);
  return make_uint4(reduce4_sym_h2_u32(own.x, v1.x, v2.x, v3.x), reduce4_sym_h2_u32(own.y, v1.y, v2.y, v3.y),
                    reduce4_sym_h2_u32(own.z, v1.z, v2.z, v3.z), reduce4_sym_h2_u32(own.w, v1.w, v2.w, v3.w));
}

__global__ __launch_bounds__(768, 1) void slim_push_wide_res_kernel(const __grid_constant__ SlimWideResArgs a) {
  __shared__ float coef[4][4];      // [write, retention, first read, second read][stream]
  __shared__ float warp_sums[2][32];
  const uint32_t gen = ld_global_cv_u32(a.box.push_gen) + 1u;
  const uint32_t slot = gen & 1u;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int warps = (static_cast<int>(blockDim.x) + 31) >> 5;
  const int vec = a.hidden >> 3;
  const bool active = tid < vec;
  int turn = 0;  // warp sums change places at each sum: a warp may still read the last ones

  for (int tok = static_cast<int>(blockIdx.x); tok < a.rows; tok += static_cast<int>(gridDim.x)) {
    const size_t at = static_cast<size_t>(tok) * vec + tid;
    const size_t at_stream = static_cast<size_t>(tok) * 3u * vec + tid;
    uint4 own = make_uint4(0u, 0u, 0u, 0u);
    uint4 x[3] = {own, own, own};
    if (active) {
      own = slim_send(a.box, slot, at, a.update[at]);
#pragma unroll
      for (int s = 0; s < 3; ++s) x[s] = a.streams_in[at_stream + static_cast<size_t>(s) * vec];
    }
    if (tok == static_cast<int>(blockIdx.x)) {
      const int kind = tid >> 2, stream = tid & 3;
      if (kind < 2 + a.reads && stream < 3) {
        const float v = __ldg(a.logit[kind] + stream);
        const float s = 1.0f / (1.0f + expf(kind == 1 ? v : -v));
        coef[kind][stream] = kind == 0   ? 2.0f * s
                             : kind == 1 ? fmaf(s, -a.max_forget, 1.0f)
                                         : __half2float(__float2half_rn(s));
      }
      __syncthreads();
    }
    if (active) {
      const uint4 sum = slim_receive(a.box, slot, at, own);
      const float2 u[4] = {__half22float2(u32_to_half2(sum.x)), __half22float2(u32_to_half2(sum.y)),
                           __half22float2(u32_to_half2(sum.z)), __half22float2(u32_to_half2(sum.w))};
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        const float ws = coef[0][s], rs = coef[1][s];
        uint32_t w[4] = {x[s].x, x[s].y, x[s].z, x[s].w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 old = __half22float2(u32_to_half2(w[j]));
          w[j] = half2_to_u32(__floats2half2_rn(fmaf(u[j].x, ws, old.x * rs), fmaf(u[j].y, ws, old.y * rs)));
        }
        x[s] = make_uint4(w[0], w[1], w[2], w[3]);
        a.streams_out[at_stream + static_cast<size_t>(s) * vec] = x[s];
      }
    }
    if (a.reads == 0) __syncthreads();
#pragma unroll 1
    for (int r = 0; r < a.reads; ++r, turn ^= 1) {
      uint4 mix = make_uint4(0u, 0u, 0u, 0u);
      float sum = 0.0f;
      if (active) {
        const float f[3] = {coef[2 + r][0], coef[2 + r][1], coef[2 + r][2]};
        auto mixed = [&](uint32_t w0, uint32_t w1, uint32_t w2) {
          const float2 v0 = __half22float2(u32_to_half2(w0));
          const float2 v1 = __half22float2(u32_to_half2(w1));
          const float2 v2 = __half22float2(u32_to_half2(w2));
          return half2_to_u32(__floats2half2_rn(fmaf(f[2], v2.x, fmaf(f[1], v1.x, fmaf(f[0], v0.x, 0.0f))),
                                                fmaf(f[2], v2.y, fmaf(f[1], v1.y, fmaf(f[0], v0.y, 0.0f)))));
        };
        mix = make_uint4(mixed(x[0].x, x[1].x, x[2].x), mixed(x[0].y, x[1].y, x[2].y),
                         mixed(x[0].z, x[1].z, x[2].z), mixed(x[0].w, x[1].w, x[2].w));
        sum = wide_res_sum_sq_u4(mix);
      }
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, mask);
      if (lane == 0) warp_sums[turn][warp] = sum;
      __syncthreads();
      sum = lane < warps ? warp_sums[turn][lane] : 0.0f;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, mask);
      if (active) {
        const float inv = rsqrtf(slim_mean(sum, static_cast<float>(a.hidden), a.per_h) + a.eps[r]);
        a.out[r][at] = wide_res_scale_rms_u4(mix, __ldg(a.norm_weight[r] + tid), inv);
      }
    }
    // Every thread of the block has passed a barrier since it emptied its places.
    if (tok + static_cast<int>(gridDim.x) >= a.rows) p2p_commit_push_gen_post_barrier(a.box.tbl, gen);
  }
}

// Ten routes a token, as today's fast path; a route that is not valid is left out one by one. All twenty loads are in
// flight at once, which takes about 110 registers: rows up to 2048 wide (256 threads), Mistral 5's have 768.
constexpr int kSlimRoutes = 10;
constexpr int kSlimRouteWidth = 2048;

__global__ __launch_bounds__(kSlimRouteWidth / 8, 1) void slim_push_route_sum_kernel(const __grid_constant__ SlimRouteSumArgs a) {
  __shared__ float warp_sums[2][32];
  const uint32_t gen = ld_global_cv_u32(a.box.push_gen) + 1u;
  const uint32_t slot = gen & 1u;
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const int warps = (static_cast<int>(blockDim.x) + 31) >> 5;
  const int vec = a.hidden >> 3;
  const bool active = tid < vec;
  int turn = 0;

  for (int tok = static_cast<int>(blockIdx.x); tok < a.rows; tok += static_cast<int>(gridDim.x), turn ^= 1) {
    const size_t at = static_cast<size_t>(tok) * vec + tid;
    float weight = 0.0f;
    bool valid = false;
    if (lane < kSlimRoutes) {
      const int route = tok * kSlimRoutes + lane;
      const int32_t e = __ldg(a.expert_ids + route);
      valid = e >= 0 && e < a.num_experts;
      weight = __ldg(a.expert_weights + route);
    }
    const uint32_t taken = __ballot_sync(0xffffffffu, valid);
    float w[kSlimRoutes];
#pragma unroll
    for (int k = 0; k < kSlimRoutes; ++k) w[k] = __shfl_sync(0xffffffffu, weight, k);

    uint4 out = make_uint4(0u, 0u, 0u, 0u);
    float sum = 0.0f;
    if (active) {
      float4 lo[kSlimRoutes], hi[kSlimRoutes];
      const float4* from = a.down + static_cast<size_t>(tok) * kSlimRoutes * 2u * vec + 2 * tid;
#pragma unroll
      for (int k = 0; k < kSlimRoutes; ++k, from += 2 * vec) {
        lo[k] = __ldg(from);
        hi[k] = __ldg(from + 1);
      }
      float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f), t = s;
#pragma unroll
      for (int k = 0; k < kSlimRoutes; ++k) {
        if ((taken >> k) & 1u) {
          s = make_float4(fmaf(w[k], lo[k].x, s.x), fmaf(w[k], lo[k].y, s.y), fmaf(w[k], lo[k].z, s.z),
                          fmaf(w[k], lo[k].w, s.w));
          t = make_float4(fmaf(w[k], hi[k].x, t.x), fmaf(w[k], hi[k].y, t.y), fmaf(w[k], hi[k].z, t.z),
                          fmaf(w[k], hi[k].w, t.w));
        }
      }
      const uint4 own = slim_send(a.box, slot, at, pack_f8_to_u4(s.x, s.y, s.z, s.w, t.x, t.y, t.z, t.w));
      out = slim_receive(a.box, slot, at, own);
      sum = sum_sq_u4(out);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (lane == 0) warp_sums[turn][warp] = sum;
    __syncthreads();
    sum = lane < warps ? warp_sums[turn][lane] : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    if (tok + static_cast<int>(gridDim.x) >= a.rows) p2p_commit_push_gen_post_barrier(a.box.tbl, gen);
    if (active) {
      const float inv = rsqrtf(slim_mean(sum, static_cast<float>(a.hidden), a.per_h) + a.eps);
      a.output[at] = norm_scale_u4(out, __ldg(a.norm_weight + tid), inv, 0.0f);
    }
  }
}

static SlimBox slim_box(const P2PGroup& g, int self) {
  constexpr size_t kChanStrideU4 = kPushMaxElems >> 3;
  SlimBox box{};
  for (int s = 0; s < 2; ++s) {
    for (int p = 0; p < 3; ++p) {
      const int peer = (self + 1 + p) & 3;
      box.tx[s][p] = static_cast<uint4*>(g.push_buf[s][peer]) + static_cast<size_t>(self) * kChanStrideU4;
      box.rx[s][p] = static_cast<uint4*>(g.push_buf[s][self]) + static_cast<size_t>(peer) * kChanStrideU4;
    }
  }
  box.push_gen = g.push_gen[self];
  box.tbl = g.dev_tables[self];
  return box;
}
