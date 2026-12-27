// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Sampled speculative rounds with laws held as short lists of words (SM70). The rule is word_list_rule.h; here is only
// who reads what.
//   A draft:  project the state, rough scores of the small head (each block keeps its best four words), exact scores of
//             64 words a card sent to every card, the draw.
//   A check:  INT8 scores of every word with proven limits, the best lower limit over the cards, exact scores of the
//             words that may stay sent to every card, the verdict.
// The two loops over the tensor cores follow the generic heads of fp8_lm_head_generic.cuh and qpn8_lm_head_topk.cu.
// Between cards every 16-byte packet carries its turn twice, once in each 8 bytes, and is waited for by itself: no order
// of arrival is assumed, so no fence is needed. One in every thread cost 13 us a row (measured).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero getenv(). LOCAL == 0, STACK == 0 on SM70.

#include "comm/comm_internal.hpp"
#include "kernels/gemm/fp8_gemm_common.cuh"
#include "kernels/spec_decode/word_list_rule.h"
#include "onecat/ops_word_lists.h"

#include <cstring>
#include <memory>
#include <vector>

namespace {

using namespace onecat::word_lists;
using onecat::shared_noise::ask_of;
using onecat::shared_noise::keep_uniform;
using onecat::shared_noise::rest;
using onecat::shared_noise::share_of;
using onecat::shared_noise::under;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::fp8_detail::int8x8_to_u32x4_fast;

constexpr int32_t kPassBlocks = 320;
constexpr int32_t kBest = 4;           // rough words a block of the small head keeps
constexpr int32_t kParts = 8;          // blocks that share out a draft's finalists, eight each
constexpr int32_t kPartWords = kPassBlocks / kParts * kBest;
constexpr int32_t kScanWords = 2048;   // words a block of the exact stage looks at
constexpr int32_t kThreads = 256;
constexpr int32_t kWarps = kThreads / 32;

static_assert(sizeof(OnecatSharedNoiseSeq) == 24 && kPartWords == 160 && kFinalists == kParts * kWarps);

// One card's state, handed to every kernel.
struct Card {
  const half* weight;
  const uint8_t* codes;
  const half* scales;
  float* limits;      // [words]
  half* upper;        // [rows, words] rough score + limit, rounded up
  float* lower;       // [rows, blocks] best of rough score - limit
  float* bars;        // [rows] the same over all cards
  ListWord* rough;    // [seqs, blocks, kBest]
  uint32_t* found;    // [rows] words sent in this turn
  uint32_t* scanned;  // [rows] blocks that are through
  uint32_t* bar_turn;
  uint32_t* check_turn;  // [rows]
  uint32_t* draft_turn;  // [seqs]
  Law* laws;          // [steps, seqs]
  int32_t* status;    // [rows]
  // The mailboxes of all cards: what a card sends lies under its own rank.
  uint64_t* bar_box[kCards];   // [card, rows]
  uint4* head_box[kCards];     // [rows, card]
  uint4* word_box[kCards];     // [rows, card, room]
  uint4* draft_box[kCards];    // [2, seqs, card, kFinalists]
  int32_t rank, words, offset, hidden, rows, seqs, room;
};

// -- between the cards ------------------------------------------------------------------------------------------------

__device__ __forceinline__ uint32_t look(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint4 look(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint64_t look(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void put(uint4* p, uint32_t a, uint32_t b, uint32_t turn) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               : : "l"(p), "r"(a), "r"(turn), "r"(b), "r"(turn) : "memory");
}
__device__ __forceinline__ void put(uint64_t* p, uint64_t v) {
  asm volatile("st.volatile.global.u64 [%0], %1;" : : "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void put(uint32_t* p, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

// Ends the program after half a minute: a card that will never send.
struct Patience {
  long long since;
  uint32_t looks;
  __device__ __forceinline__ void wait() {
    if (looks == 0u) since = clock64();
    if ((++looks & 0xffffu) == 0u && clock64() - since > 45000000000LL) __trap();
  }
};

__device__ __forceinline__ ListWord take(const uint4* p, uint32_t turn) {
  uint4 v = look(p);
  Patience patience{0, 0u};
#pragma unroll 1
  while (v.y != turn || v.w != turn) {
    patience.wait();
    v = look(p);
  }
  return {__uint_as_float(v.x), static_cast<int32_t>(v.z)};
}

// -- a block's sums and bests, known to all its threads afterwards ----------------------------------------------------

struct Shared {
  float top[kWarps];
  int32_t id[kWarps];
  uint64_t sum[kWarps];
};

__device__ __forceinline__ void best_of_block(float& top, int32_t& id, Shared& s) {
#pragma unroll
  for (int32_t d = 16; d > 0; d >>= 1) {
    const float v = __shfl_xor_sync(0xffffffffu, top, d);
    const int32_t i = __shfl_xor_sync(0xffffffffu, id, d);
    if (better(v, i, top, id)) {
      top = v;
      id = i;
    }
  }
  __syncthreads();
  if ((threadIdx.x & 31) == 0) {
    s.top[threadIdx.x >> 5] = top;
    s.id[threadIdx.x >> 5] = id;
  }
  __syncthreads();
#pragma unroll 1
  for (int32_t i = 0; i < kWarps; ++i) {
    if (better(s.top[i], s.id[i], top, id)) {
      top = s.top[i];
      id = s.id[i];
    }
  }
}

__device__ __forceinline__ uint64_t sum_of_block(uint64_t mine, Shared& s) {
#pragma unroll
  for (int32_t d = 16; d > 0; d >>= 1) {
    mine += static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(mine), d));
  }
  __syncthreads();
  if ((threadIdx.x & 31) == 0) s.sum[threadIdx.x >> 5] = mine;
  __syncthreads();
  uint64_t all = 0;
#pragma unroll 1
  for (int32_t i = 0; i < kWarps; ++i) all += s.sum[i];
  return all;
}

// A warp's product of a state and a word, FP32 sums of FP16 numbers in one fixed order.
__device__ __forceinline__ float exact_score(const half* state, const half* word, int32_t hidden) {
  const uint4* x = reinterpret_cast<const uint4*>(state);
  const uint4* w = reinterpret_cast<const uint4*>(word);
  float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
  for (int32_t i = threadIdx.x & 31; i < hidden / 8; i += 32) {
    const uint4 a = __ldg(x + i);
    const uint4 b = __ldcs(w + i);
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      const float2 p = __half22float2(reinterpret_cast<const half2*>(&a)[j]);
      const float2 q = __half22float2(reinterpret_cast<const half2*>(&b)[j]);
      sum[j] = fmaf(p.y, q.y, fmaf(p.x, q.x, sum[j]));
    }
  }
  float all = (sum[0] + sum[1]) + (sum[2] + sum[3]);
#pragma unroll
  for (int32_t d = 16; d > 0; d >>= 1) all += __shfl_xor_sync(0xffffffffu, all, d);
  return all;
}

// -- limits -----------------------------------------------------------------------------------------------------------

// |state . (word - its INT8 form)| <= |state| * |word - its INT8 form|. Added: 2^-15 of the word's own size for the
// rounding of both products, about ten times what 150 FP32 additions can lose.
__global__ __launch_bounds__(128, 8) void word_limits_kernel(Card a) {
  __shared__ double s_error[4];
  __shared__ double s_size[4];
  const int32_t word = blockIdx.x, tid = threadIdx.x, c = word & 31;
  const int32_t lane = (c & 3) | (((c >> 3) & 3) << 2) | (((c >> 2) & 1) << 4);
  const int32_t in = tid & 15, at = (in & 8) + ((in & 7) >> 1) + ((in & 1) << 2);
  double error = 0.0, size = 0.0;
#pragma unroll 1
  for (int32_t g = 0; g < a.hidden / 128; ++g) {
    const size_t step = static_cast<size_t>(word >> 5) * (a.hidden / 16) + g * 8 + (tid >> 4);
    const int32_t code = a.codes[(step * 32 + lane) * 16 + at];
    const double scale = __half2float(a.scales[static_cast<size_t>(g) * a.words + word]);
    const double w = __half2float(a.weight[static_cast<size_t>(word) * a.hidden + g * 128 + tid]);
    const double off = w - (code - 128) * (scale / 128.0);
    error += off * off;
    size += w * w;
  }
#pragma unroll
  for (int32_t d = 16; d > 0; d >>= 1) {
    error += __shfl_xor_sync(0xffffffffu, error, d);
    size += __shfl_xor_sync(0xffffffffu, size, d);
  }
  if ((tid & 31) == 0) {
    s_error[tid >> 5] = error;
    s_size[tid >> 5] = size;
  }
  __syncthreads();
  if (tid == 0) {
    error = (s_error[0] + s_error[1]) + (s_error[2] + s_error[3]);
    size = (s_size[0] + s_size[1]) + (s_size[2] + s_size[3]);
    a.limits[word] = __double2float_ru(sqrt(error) * 1.00001 + sqrt(size) * 3.0517578125e-5);
  }
}

// -- drafts -----------------------------------------------------------------------------------------------------------

// A warp makes one number of the shortened state (as m5_project_draft_kernel does for the small head).
__global__ __launch_bounds__(kThreads, 3) void shorten_kernel(const uint4* __restrict__ input,
                                                              const uint4* __restrict__ matrix,
                                                              half* __restrict__ projected, int32_t width,
                                                              int32_t hidden) {
  const int32_t row = blockIdx.y, col = blockIdx.x * kWarps + (threadIdx.x >> 5), stride = hidden / 8;
  float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 3
  for (int32_t j = threadIdx.x & 31; j < stride; j += 32) {
    const uint4 a = __ldg(input + row * stride + j);
    const uint4 w = __ldcs(matrix + col * stride + j);
#pragma unroll
    for (int32_t p = 0; p < 4; ++p) {
      const float2 x = __half22float2(reinterpret_cast<const half2*>(&a)[p]);
      const float2 y = __half22float2(reinterpret_cast<const half2*>(&w)[p]);
      sum[p] = fmaf(x.y, y.y, fmaf(x.x, y.x, sum[p]));
    }
  }
  float v = (sum[0] + sum[1]) + (sum[2] + sum[3]);
#pragma unroll
  for (int32_t d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
  if ((threadIdx.x & 31) == 0) projected[row * width + col] = __float2half_rn(v);
}

__device__ __forceinline__ half2 halves(uint32_t v) { return *reinterpret_cast<const half2*>(&v); }
__device__ __forceinline__ uint32_t bits(half2 v) { return *reinterpret_cast<const uint32_t*>(&v); }

// Eight codes of four bits, lying so that two masks and a shift open them: half 0x4800 | code << 6 is 8 + code / 2, and
// code 8 stands for 0. By value and by name: an array whose address is taken costs stack.
struct Four {
  uint32_t a, b, c, d;
};
__device__ __forceinline__ Four open_int4(uint32_t q, half2 scale) {
  constexpr uint32_t kMask = 0x03c003c0u, kEight = 0x48004800u;
  const half2 zero = __float2half2_rn(12.0f);
  return {bits(__hmul2(__hsub2(halves(((q << 6) & kMask) | kEight), zero), scale)),
          bits(__hmul2(__hsub2(halves(((q << 2) & kMask) | kEight), zero), scale)),
          bits(__hmul2(__hsub2(halves(((q >> 2) & kMask) | kEight), zero), scale)),
          bits(__hmul2(__hsub2(halves(((q >> 6) & kMask) | kEight), zero), scale))};
}

__device__ __forceinline__ void keep_best(float v, int32_t id, float* top, int32_t* ids) {
#pragma unroll
  for (int32_t i = 0; i < kBest; ++i) {
    if (better(v, id, top[i], ids[i])) {
      const float t = top[i];
      const int32_t j = ids[i];
      top[i] = v;
      ids[i] = id;
      v = t;
      id = j;
    }
  }
}

__device__ __forceinline__ int32_t row_of_fragment(int32_t lane) { return (lane & 3) + ((lane & 16) ? 4 : 0); }

// Rough scores of the small head; each block keeps the best four of its words for every row.
__global__ __launch_bounds__(kThreads, 3) void rough_draft_kernel(const uint8_t* __restrict__ codes,
                                                                  const half* __restrict__ scales,
                                                                  const half* __restrict__ input,
                                                                  ListWord* __restrict__ rough, int32_t words,
                                                                  int32_t rows, int32_t width, int32_t offset) {
  __shared__ float s_part[8][8][33];
  const int32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31, quad = (lane >> 2) & 3;
  const int32_t first = blockIdx.y * 8, row = min(first + row_of_fragment(lane), rows - 1);
  const int32_t col = quad * 8 + row_of_fragment(lane), groups = width / 64;
  const half* x = input + static_cast<size_t>(row) * width;
  float top[kBest];
  int32_t ids[kBest];
#pragma unroll
  for (int32_t i = 0; i < kBest; ++i) {
    top[i] = -INFINITY;
    ids[i] = kNobody;
  }
#pragma unroll 1
  for (int32_t tile = blockIdx.x; tile < words / 32; tile += kPassBlocks) {
    float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint4* code = reinterpret_cast<const uint4*>(codes) + static_cast<size_t>(tile) * (width / 32) * 32 + lane;
#pragma unroll 1
    for (int32_t g = warp; g < groups; g += 8) {
      const half2 scale = __half2half2(__ldg(scales + static_cast<size_t>(g) * words + tile * 32 + col));
      const uint4 q0 = __ldcs(code + g * 64), q1 = __ldcs(code + g * 64 + 32);
#pragma unroll
      for (int32_t step = 0; step < 4; ++step) {
        const Four u = open_int4(step == 0 ? q0.x : step == 1 ? q0.z : step == 2 ? q1.x : q1.z, scale);
        const Four v = open_int4(step == 0 ? q0.y : step == 1 ? q0.w : step == 2 ? q1.y : q1.w, scale);
        const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(x + g * 64 + step * 16));
        const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(x + g * 64 + step * 16 + 8));
        FP16_MMA_8N8K4(sum, a0.x, a0.y, u.a, u.b);
        FP16_MMA_8N8K4(sum, a0.z, a0.w, u.c, u.d);
        FP16_MMA_8N8K4(sum, a1.x, a1.y, v.a, v.b);
        FP16_MMA_8N8K4(sum, a1.z, a1.w, v.c, v.d);
      }
    }
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
      const int32_t c = quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
      s_part[warp][r][c] = sum[i];
    }
    __syncthreads();
    if (first + warp < rows) {
      float v = (s_part[0][warp][lane] + s_part[1][warp][lane]) + (s_part[2][warp][lane] + s_part[3][warp][lane]) +
                ((s_part[4][warp][lane] + s_part[5][warp][lane]) + (s_part[6][warp][lane] + s_part[7][warp][lane]));
      int32_t id = offset + tile * 32 + lane;
#pragma unroll 1
      for (int32_t turn = 0; turn < kBest; ++turn) {
        float high = v;
        int32_t who = id;
#pragma unroll
        for (int32_t d = 16; d > 0; d >>= 1) {
          const float o = __shfl_xor_sync(0xffffffffu, high, d);
          const int32_t i = __shfl_xor_sync(0xffffffffu, who, d);
          if (better(o, i, high, who)) {
            high = o;
            who = i;
          }
        }
        if (!better(high, who, top[kBest - 1], ids[kBest - 1])) break;
        keep_best(high, who, top, ids);
        if (who == id) {
          v = -INFINITY;
          id = kNobody;
        }
      }
    }
    __syncthreads();
  }
  if (lane == 0 && first + warp < rows) {
    ListWord* out = rough + (static_cast<size_t>(first + warp) * kPassBlocks + blockIdx.x) * kBest;
#pragma unroll
    for (int32_t i = 0; i < kBest; ++i) {  // by fixed number: an array read by the lane's number lies on the stack
      out[i].score = top[i];
      out[i].id = ids[i];
    }
  }
}

// Eight blocks a row: each takes the best eight of its share of the rough words, scores them exactly, a warp each, and
// sends them to every card.
__global__ __launch_bounds__(kThreads, 4) void finalists_kernel(Card a, const half* __restrict__ input) {
  __shared__ ListWord s_rough[kPartWords];
  __shared__ int32_t s_pick[kWarps];
  const int32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, row = blockIdx.y, part = blockIdx.x;
  const uint32_t turn = look(a.draft_turn + row) + 1u;
  if (tid < kPartWords) {
    s_rough[tid] = a.rough[(static_cast<size_t>(row) * kPassBlocks + (tid / kBest) * kParts + part) * kBest + tid % kBest];
  }
  if (tid < kWarps) s_pick[tid] = kNobody;
  __syncthreads();
  if (tid < kPartWords && s_rough[tid].id != kNobody) {
    const ListWord mine = s_rough[tid];
    int32_t rank = 0;
#pragma unroll 4
    for (int32_t i = 0; i < kPartWords; ++i) rank += better(s_rough[i].score, s_rough[i].id, mine.score, mine.id) ? 1 : 0;
    if (rank < kWarps) s_pick[rank] = mine.id;
  }
  __syncthreads();
  const int32_t word = s_pick[warp];
  float score = -INFINITY;
  if (word != kNobody) {
    score = exact_score(input + static_cast<size_t>(row) * a.hidden, a.weight + static_cast<size_t>(word - a.offset) * a.hidden, a.hidden);
  }
  if (lane < kCards) {
    uint4* box = a.draft_box[lane] + ((static_cast<size_t>(turn & 1u) * a.seqs + row) * kCards + a.rank) * kFinalists;
    put(box + part * kWarps + warp, __float_as_uint(score), static_cast<uint32_t>(word), turn);
  }
}

// The words of a law in shared memory. A word that a filter leaves out has weight 0.
template <int32_t kRoom>
struct Held {
  float score[kRoom];
  int32_t id[kRoom];
  float weight[kRoom];
  float other[kRoom];
};

// top-k and top-p over `n` held words that passed min-p, and the total of what is left. Each word is compared with
// every other; min-p leaves few.
template <int32_t kRoom>
__device__ __forceinline__ uint64_t filter_ranks(Held<kRoom>& h, int32_t n, const Seq& seq, const Ask& ask, Shared& s) {
  const int32_t tid = threadIdx.x;
  if (ask.top_k) {
    __syncthreads();
#pragma unroll 1
    for (int32_t i = tid; i < n; i += kThreads) {
      int32_t rank = 0;
#pragma unroll 1
      for (int32_t j = 0; j < n; ++j) {
        rank += h.weight[j] > 0.0f && better(h.score[j], h.id[j], h.score[i], h.id[i]) ? 1 : 0;
      }
      h.other[i] = rank < seq.top_k ? h.weight[i] : 0.0f;
    }
    __syncthreads();
#pragma unroll 1
    for (int32_t i = tid; i < n; i += kThreads) h.weight[i] = h.other[i];
  }
  __syncthreads();
  uint64_t total = 0;
#pragma unroll 1
  for (int32_t i = tid; i < n; i += kThreads) total += mass_of(h.weight[i]);
  total = sum_of_block(total, s);
  if (!ask.top_p) return total;
#pragma unroll 1
  for (int32_t i = tid; i < n; i += kThreads) {
    uint64_t before = 0;
#pragma unroll 1
    for (int32_t j = 0; j < n; ++j) {
      if (h.score[j] > h.score[i]) before += mass_of(h.weight[j]);
    }
    h.other[i] = under(before, seq.top_p, total) ? h.weight[i] : 0.0f;
  }
  __syncthreads();
  uint64_t left = 0;
#pragma unroll 1
  for (int32_t i = tid; i < n; i += kThreads) {
    h.weight[i] = h.other[i];
    left += mass_of(h.weight[i]);
  }
  return sum_of_block(left, s);
}

// The draw of one draft a row from the gathered finalists. The law it came from is kept for the check.
__global__ __launch_bounds__(kThreads, 1) void draw_draft_kernel(Card a, OnecatWordDraftDesc d) {
  __shared__ Held<kLawWords> held;
  __shared__ Shared shared;
  const int32_t tid = threadIdx.x, row = blockIdx.x;
  const uint32_t turn = look(a.draft_turn + row) + 1u;
  const Seq seq = d.seqs[row];
  const Ask ask = ask_of(seq);
  const ListWord mine = take(a.draft_box[a.rank] + (static_cast<size_t>(turn & 1u) * a.seqs + row) * kLawWords + tid, turn);
  const bool real = mine.id != kNobody && mine.score > -INFINITY && mine.score < INFINITY;
  float best = real ? mine.score : -INFINITY;
  int32_t best_id = real ? mine.id : kNobody;
  best_of_block(best, best_id, shared);
  held.score[tid] = mine.score;
  held.id[tid] = mine.id;
  held.weight[tid] = real && stays(seq, ask, mine.score, mine.id, best, best_id)
                         ? (ask.best_only ? 1.0f : weight_of(mine.score, best, ask.inv_t))
                         : 0.0f;
  const uint64_t total = filter_ranks(held, kLawWords, seq, ask, shared);
  const int32_t place = d.positions[row * (d.steps + 1) + d.step] + 1;
  const float weight = held.weight[tid];
  float top = -INFINITY;
  int32_t word = kNobody;
  if (weight > 0.0f) {
    top = value_of(mine.score, best, ask, draft_noise(seq, place), mine.id);
    word = mine.id;
  }
  best_of_block(top, word, shared);
  if (word == kNobody) word = 0;  // no finite score: the model's row will not keep it
  Law* law = a.laws + static_cast<size_t>(d.step) * a.seqs + row;
  law->word[tid].weight = weight;
  law->word[tid].id = mine.id;
  if (tid == 0) law->head = LawHead{total, kLawWords, word, place, 0};
  __syncthreads();
  if (tid == 0) {
    d.out[row] = word;
    put(a.draft_turn + row, turn);
  }
}

// -- the check --------------------------------------------------------------------------------------------------------

// INT8 scores of every word for up to 8 * kGroups rows a block, with their limits: the upper ones for all words, the
// best lower one of the block.
template <int32_t kGroups>
__global__ __launch_bounds__(kThreads, kGroups == 1 ? 4 : (kGroups == 2 ? 3 : 2)) void rough_check_kernel(
    Card a, const half* __restrict__ input, int32_t rows) {
  __shared__ float s_part[8][8][33];
  __shared__ float s_size[kGroups * 8];
  __shared__ float s_low[kGroups * 8];
  const int32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31, quad = (lane >> 2) & 3;
  const int32_t first = blockIdx.y * kGroups * 8, half_col = quad * 8 + (((lane >> 1) & 1) << 1);
  const int32_t steps = a.hidden / 16;
#pragma unroll
  for (int32_t g = 0; g < kGroups; ++g) {
    const int32_t r = first + g * 8 + warp;
    if (r < rows) {
      const uint4* x = reinterpret_cast<const uint4*>(input + static_cast<size_t>(r) * a.hidden);
      float sum = 0.0f;
#pragma unroll 1
      for (int32_t i = lane; i < a.hidden / 8; i += 32) {
        const uint4 v = __ldg(x + i);
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
          const float2 p = __half22float2(reinterpret_cast<const half2*>(&v)[j]);
          sum = fmaf(p.y, p.y, fmaf(p.x, p.x, sum));
        }
      }
#pragma unroll
      for (int32_t d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
      if (lane == 0) {
        s_size[g * 8 + warp] = sqrtf(sum) * 1.00002f;
        s_low[g * 8 + warp] = -INFINITY;
      }
    }
  }
  __syncthreads();
#pragma unroll 1
  for (int32_t tile = blockIdx.x; tile < a.words / 32; tile += kPassBlocks) {
    float sum[kGroups][8];
#pragma unroll
    for (int32_t g = 0; g < kGroups; ++g) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) sum[g][i] = 0.0f;
    }
#pragma unroll 1
    for (int32_t block = warp; block < a.hidden / 128; block += 8) {
      const uint4* code = reinterpret_cast<const uint4*>(a.codes) + (static_cast<size_t>(tile) * steps + block * 8) * 32 + lane;
      const float mine = __half2float(__ldg(a.scales + static_cast<size_t>(block) * a.words + tile * 32 + lane));
      const float scale[4] = {__shfl_sync(0xffffffffu, mine, half_col), __shfl_sync(0xffffffffu, mine, half_col + 1),
                              __shfl_sync(0xffffffffu, mine, half_col + 4), __shfl_sync(0xffffffffu, mine, half_col + 5)};
      float part[kGroups][8];
#pragma unroll
      for (int32_t g = 0; g < kGroups; ++g) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) part[g][i] = 0.0f;
      }
#pragma unroll 1
      for (int32_t step = 0; step < 8; ++step) {
        const uint4 q = __ldcs(code + step * 32);
        uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
        int8x8_to_u32x4_fast(make_uint2(q.x, q.y), b0, b1, b2, b3);
        int8x8_to_u32x4_fast(make_uint2(q.z, q.w), b4, b5, b6, b7);
#pragma unroll
        for (int32_t g = 0; g < kGroups; ++g) {
          const int32_t r = min(first + g * 8 + row_of_fragment(lane), rows - 1);
          const half* x = input + static_cast<size_t>(r) * a.hidden + block * 128 + step * 16;
          const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(x));
          const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(x + 8));
          FP16_MMA_8N8K4(part[g], a0.x, a0.y, b0, b1);
          FP16_MMA_8N8K4(part[g], a0.z, a0.w, b2, b3);
          FP16_MMA_8N8K4(part[g], a1.x, a1.y, b4, b5);
          FP16_MMA_8N8K4(part[g], a1.z, a1.w, b6, b7);
        }
      }
#pragma unroll
      for (int32_t g = 0; g < kGroups; ++g) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) sum[g][i] = fmaf(part[g][i], scale[(i & 1) + ((i >> 2) << 1)], sum[g][i]);
      }
    }
    const float limit = a.limits[tile * 32 + lane];
#pragma unroll
    for (int32_t g = 0; g < kGroups; ++g) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
        const int32_t c = quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        s_part[warp][r][c] = sum[g][i];
      }
      __syncthreads();
      const int32_t r = first + g * 8 + warp;
      if (r < rows) {
        const float v = (s_part[0][warp][lane] + s_part[1][warp][lane]) + (s_part[2][warp][lane] + s_part[3][warp][lane]) +
                        ((s_part[4][warp][lane] + s_part[5][warp][lane]) + (s_part[6][warp][lane] + s_part[7][warp][lane]));
        const float off = limit * s_size[g * 8 + warp];
        a.upper[static_cast<size_t>(r) * a.words + tile * 32 + lane] = __float2half_ru(v + off);
        float low = v - off;
#pragma unroll
        for (int32_t d = 16; d > 0; d >>= 1) low = fmaxf(low, __shfl_xor_sync(0xffffffffu, low, d));
        if (lane == 0) s_low[g * 8 + warp] = fmaxf(s_low[g * 8 + warp], low);
      }
      __syncthreads();
    }
  }
  if (threadIdx.x < kGroups * 8 && first + static_cast<int32_t>(threadIdx.x) < rows) {
    a.lower[static_cast<size_t>(first + threadIdx.x) * kPassBlocks + blockIdx.x] = s_low[threadIdx.x];
  }
}

// The best lower limit of each row over all cards. One block; a warp takes a row.
__global__ __launch_bounds__(512, 1) void bar_kernel(Card a, int32_t rows, int32_t parts) {
  const int32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t turn = look(a.bar_turn) + 1u;
  if (parts & ONECAT_WORDS_SEND) {
#pragma unroll 1
    for (int32_t r = warp; r < rows; r += 16) {
      float high = -INFINITY;
#pragma unroll 1
      for (int32_t i = lane; i < kPassBlocks; i += 32) high = fmaxf(high, a.lower[static_cast<size_t>(r) * kPassBlocks + i]);
#pragma unroll
      for (int32_t d = 16; d > 0; d >>= 1) high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, d));
      if (lane < kCards) {
        put(a.bar_box[lane] + a.rank * a.rows + r, static_cast<uint64_t>(turn) << 32 | __float_as_uint(high));
      }
    }
  }
  if (!(parts & ONECAT_WORDS_TAKE)) return;
#pragma unroll 1
  for (int32_t r = warp; r < rows; r += 16) {
    float high = -INFINITY;
    if (lane < kCards) {
      const uint64_t* box = a.bar_box[a.rank] + lane * a.rows + r;
      uint64_t v = look(box);
      Patience patience{0, 0u};
#pragma unroll 1
      while (static_cast<uint32_t>(v >> 32) != turn) {
        patience.wait();
        v = look(box);
      }
      high = __uint_as_float(static_cast<uint32_t>(v));
    }
#pragma unroll
    for (int32_t d = 2; d > 0; d >>= 1) high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, d));
    if (lane == 0) a.bars[r] = high;
  }
  __syncthreads();
  if (threadIdx.x == 0) put(a.bar_turn, turn);
}

// Exact scores of the words whose upper limit reaches the line; they go to every card. The last block of a row sends
// how many there were. The words are dealt out to the blocks and threads in eights, because common words are neighbours:
// in one piece they would all be one warp's. Once the row's room is full nobody goes on, and the count says so: it
// passes the room only if the words do.
__global__ __launch_bounds__(kThreads, 4) void exact_words_kernel(Card a, const half* __restrict__ input,
                                                                  const Seq* __restrict__ seqs, int32_t rows_per_seq) {
  const int32_t lane = threadIdx.x & 31, row = blockIdx.y, blocks = gridDim.x;
  const uint32_t turn = look(a.check_turn + row) + 1u;
  const float line = low_line(a.bars[row], seqs[row / rows_per_seq]);
  const half* state = input + static_cast<size_t>(row) * a.hidden;
  const int32_t from = (threadIdx.x * blocks + blockIdx.x) * 8;
  uint32_t may = 0u;
  if (from < a.words && look(a.found + row) <= static_cast<uint32_t>(a.room)) {
    const uint4 v = *reinterpret_cast<const uint4*>(a.upper + static_cast<size_t>(row) * a.words + from);
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      const float2 p = __half22float2(reinterpret_cast<const half2*>(&v)[i]);
      may |= (p.x >= line ? 1u : 0u) << (2 * i) | (p.y >= line ? 2u : 0u) << (2 * i);
    }
  }
#pragma unroll 1
  for (;;) {
    const uint32_t who = __ballot_sync(0xffffffffu, may != 0u);
    if (who == 0u) break;
    const int32_t leader = __ffs(who) - 1;
    const int32_t word = __shfl_sync(0xffffffffu, from + __ffs(may) - 1, leader);
    if (lane == leader) may &= may - 1u;
    const float score = exact_score(state, a.weight + static_cast<size_t>(word) * a.hidden, a.hidden);
    if (!(score >= line)) continue;
    int32_t at = 0;
    if (lane == 0) at = static_cast<int32_t>(atomicAdd(a.found + row, 1u));
    at = __shfl_sync(0xffffffffu, at, 0);
    if (at >= a.room) break;
    if (lane < kCards) {
      put(a.word_box[lane] + (static_cast<size_t>(row) * kCards + a.rank) * a.room + at, __float_as_uint(score),
          static_cast<uint32_t>(a.offset + word), turn);
    }
  }
  __syncthreads();
  if (threadIdx.x != 0) return;
  __threadfence();  // this block's words are counted before the block is
  if (atomicAdd(a.scanned + row, 1u) + 1u == static_cast<uint32_t>(blocks)) {
    __threadfence();
    const uint32_t n = look(a.found + row);
    put(a.found + row, 0u);
    put(a.scanned + row, 0u);
#pragma unroll 1
    for (int32_t c = 0; c < kCards; ++c) put(a.head_box[c] + row * kCards + a.rank, n, 0u, turn);
  }
}

// The verdict on one row: the draft it checks, or the word in its place.
__global__ __launch_bounds__(kThreads, 1) void judge_kernel(Card a, OnecatWordCheckDesc d) {
  __shared__ Held<kSurvivors> held;
  __shared__ Shared shared;
  __shared__ int32_t s_sent[kCards];
  __shared__ int32_t s_held;
  const int32_t tid = threadIdx.x, row = blockIdx.x, seq_at = row / (d.steps + 1), step = row % (d.steps + 1);
  const uint32_t turn = look(a.check_turn + row) + 1u;
  const Seq seq = d.seqs[seq_at];
  const Ask ask = ask_of(seq);
  const int32_t place = d.positions[row] + 1;
  if (tid < kCards) {
    const ListWord head = take(a.head_box[a.rank] + row * kCards + tid, turn);
    s_sent[tid] = static_cast<int32_t>(__float_as_uint(head.score));
  }
  if (tid == 0) s_held = 0;
  __syncthreads();
  bool whole = true;
#pragma unroll 1
  for (int32_t c = 0; c < kCards; ++c) whole = whole && s_sent[c] <= a.room;

  const uint4* box = a.word_box[a.rank] + static_cast<size_t>(row) * kCards * a.room;
  float best = -INFINITY;
  int32_t best_id = kNobody;
  if (whole) {
#pragma unroll 1
    for (int32_t c = 0; c < kCards; ++c) {
#pragma unroll 1
      for (int32_t i = tid; i < s_sent[c]; i += kThreads) {
        const ListWord w = take(box + c * a.room + i, turn);
        if (better(w.score, w.id, best, best_id)) {
          best = w.score;
          best_id = w.id;
        }
      }
    }
  }
  best_of_block(best, best_id, shared);
  if (whole && best_id != kNobody) {
#pragma unroll 1
    for (int32_t c = 0; c < kCards; ++c) {
#pragma unroll 1
      for (int32_t i = tid; i < s_sent[c]; i += kThreads) {
        const uint4 v = box[c * a.room + i];
        const float score = __uint_as_float(v.x);
        const int32_t id = static_cast<int32_t>(v.z);
        if (!stays(seq, ask, score, id, best, best_id)) continue;
        const int32_t at = atomicAdd(&s_held, 1);
        if (at >= kSurvivors) continue;
        held.score[at] = score;
        held.id[at] = id;
        held.weight[at] = ask.best_only ? 1.0f : weight_of(score, best, ask.inv_t);
      }
    }
  }
  __syncthreads();
  const int32_t n = s_held;
  int32_t word = 0, status = kUndecided;
  if (n > 0 && n <= kSurvivors) {
    status = kDecided;
    const uint64_t total = filter_ranks(held, n, seq, ask, shared);
    // The law the draft was drawn from.
    const bool checks = step < d.steps && !ask.best_only;
    const Law* law = a.laws + static_cast<size_t>(step) * a.seqs + seq_at;
    const int32_t draft = checks ? d.drafts[seq_at * d.steps + step] : kNobody;
    LawHead head{0, 0, kNobody, 0, 0};
    if (checks) head = law->head;
    const bool right = !checks || (head.drawn == draft && head.place == place);
    float p_draft = 0.0f, q_draft = 0.0f;
    __syncthreads();
#pragma unroll 1
    for (int32_t i = tid; i < n; i += kThreads) {
      held.other[i] = 0.0f;
      if (held.id[i] == draft) p_draft = held.weight[i];
    }
    __syncthreads();
    if (checks && right) {
#pragma unroll 1
      for (int32_t i = tid; i < head.words; i += kThreads) {
        const float weight = law->word[i].weight;
        const int32_t id = law->word[i].id;
        if (!(weight > 0.0f)) continue;
        if (id == draft) q_draft = weight;
#pragma unroll 1
        for (int32_t j = 0; j < n; ++j) {
          if (held.id[j] == id) held.other[j] = weight;
        }
      }
    }
    int32_t none = 0;
    best_of_block(p_draft, none, shared);
    none = 0;
    best_of_block(q_draft, none, shared);
    __syncthreads();
    if (!right) {
      status = kWrongLaw;
    } else if (checks && keeps(p_draft, total, q_draft, head.total, keep_uniform(seq.seed, place))) {
      word = draft;
    } else {
      const uint32_t noise = model_noise(seq, place);
      const float share = share_of(total), its_share = share_of(head.total);
      float top = -INFINITY;
      word = kNobody;
#pragma unroll 1
      for (int32_t i = tid; i < n; i += kThreads) {
        if (!(held.weight[i] > 0.0f)) continue;
        const int32_t id = held.id[i];
        const float v = checks ? rest(held.weight[i] * share, held.other[i] * its_share) +
                                     onecat::shared_noise::gumbel(noise, static_cast<uint32_t>(id))
                               : value_of(held.score[i], best, ask, noise, id);
        if (better(v, id, top, word)) {
          top = v;
          word = id;
        }
      }
      best_of_block(top, word, shared);
    }
  }
  __syncthreads();
  if (tid == 0) {
    d.out[row] = word;
    a.status[row] = status;
    put(a.check_turn + row, turn);
  }
}

// -- the host's side --------------------------------------------------------------------------------------------------

struct WordLists {
  Card card{};
  int device = 0;
  int32_t steps = 0;
  size_t head_at = 0, word_at = 0, draft_at = 0, box_bytes = 0;  // inside a mailbox
  unsigned char* box = nullptr;
  bool linked = false;
  std::vector<void*> owned;

  ~WordLists() {
    onecat::detail::ScopedDevice guard(device);
    for (void* p : owned) cudaFree(p);
  }
  template <class T>
  cudaError_t own(T*& p, size_t count) {
    void* raw = nullptr;
    const cudaError_t err = cudaMalloc(&raw, count * sizeof(T));
    if (err != cudaSuccess) return err;
    owned.push_back(raw);
    p = static_cast<T*>(raw);
    return cudaMemset(raw, 0, count * sizeof(T));
  }
  void set_box(int32_t of, unsigned char* at) {
    card.bar_box[of] = reinterpret_cast<uint64_t*>(at);
    card.head_box[of] = reinterpret_cast<uint4*>(at + head_at);
    card.word_box[of] = reinterpret_cast<uint4*>(at + word_at);
    card.draft_box[of] = reinterpret_cast<uint4*>(at + draft_at);
  }
};

OnecatStatus refuse(const char* why) {
  onecat::detail::set_last_error(why);
  return ONECAT_ERR_INVALID_ARG;
}

bool lines_up(const void* p) { return p != nullptr && reinterpret_cast<uintptr_t>(p) % 16 == 0; }

}  // namespace

extern "C" OnecatStatus onecat_word_lists_create(const OnecatWordListsConfig* c, OnecatStream stream, void** out) {
  constexpr const char* name = "onecat_word_lists_create";
  if (c == nullptr || out == nullptr || !lines_up(c->fp16_weight) || !lines_up(c->int8_codes) || c->int8_scales == nullptr ||
      c->vocab_local < 32 * kPassBlocks || c->vocab_local % 32 != 0 || c->hidden_size < 256 || c->hidden_size % 256 != 0 ||
      c->rank < 0 || c->rank >= kCards || c->vocab_offset != c->rank * c->vocab_local || c->max_seqs < 1 || c->max_steps < 1 ||
      c->room < 1) {
    return refuse("onecat_word_lists_create: invalid arguments");
  }
  *out = nullptr;
  const int device = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice guard(device);
  if (guard.err != cudaSuccess) return onecat::detail::check_cuda(guard.err, name);
  auto lists = std::make_unique<WordLists>();
  WordLists& w = *lists;
  w.device = device;
  w.steps = c->max_steps;
  Card& a = w.card;
  a.weight = static_cast<const half*>(c->fp16_weight);
  a.codes = static_cast<const uint8_t*>(c->int8_codes);
  a.scales = static_cast<const half*>(c->int8_scales);
  a.rank = c->rank;
  a.words = c->vocab_local;
  a.offset = c->vocab_offset;
  a.hidden = c->hidden_size;
  a.seqs = c->max_seqs;
  a.rows = c->max_seqs * (c->max_steps + 1);
  a.room = c->room;
  const size_t rows = a.rows, seqs = a.seqs;
  auto after = [](size_t bytes) { return (bytes + 127) / 128 * 128; };
  w.head_at = after(kCards * rows * sizeof(uint64_t));
  w.word_at = w.head_at + after(rows * kCards * sizeof(uint4));
  w.draft_at = w.word_at + rows * kCards * a.room * sizeof(uint4);
  w.box_bytes = w.draft_at + 2 * seqs * kLawWords * sizeof(uint4);
  cudaError_t err = cudaSuccess;
  auto own = [&](auto*& p, size_t count) { if (err == cudaSuccess) err = w.own(p, count); };
  own(a.limits, a.words);
  own(a.upper, rows * a.words);
  own(a.lower, rows * kPassBlocks);
  own(a.bars, rows);
  own(a.rough, seqs * kPassBlocks * kBest);
  own(a.found, rows);
  own(a.scanned, rows);
  own(a.bar_turn, 1);
  own(a.check_turn, rows);
  own(a.draft_turn, seqs);
  own(a.laws, w.steps * seqs);
  own(a.status, rows);
  own(w.box, w.box_bytes);
  if (err != cudaSuccess) return onecat::detail::check_cuda(err, name);
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  word_limits_kernel<<<a.words, 128, 0, cu_stream>>>(a);
  const OnecatStatus status = check_kernel_launch(name);
  if (status != ONECAT_OK) return status;
  err = cudaStreamSynchronize(cu_stream);
  if (err != cudaSuccess) return onecat::detail::check_cuda(err, name);
  *out = lists.release();
  return ONECAT_OK;
}

extern "C" bool onecat_word_lists_takes(const OnecatSharedNoiseSeq* seqs, int32_t count) {
  if (seqs == nullptr) return false;
  for (int32_t i = 0; i < count; ++i) {
    if (!takes(seqs[i])) return false;
  }
  return count > 0;
}

extern "C" void onecat_word_lists_destroy(void* lists) { delete static_cast<WordLists*>(lists); }

extern "C" OnecatStatus onecat_word_lists_link(void* lists, OnecatComm comm) {
  auto* w = static_cast<WordLists*>(lists);
  if (w == nullptr || comm == nullptr || comm->world_size != kCards || comm->rank != w->card.rank || comm->device_id != w->device) {
    return refuse("onecat_word_lists_link: not these four cards");
  }
  const void* boxes[onecat::comm::kMaxP2PRanks] = {};
  void *shapes[onecat::comm::kMaxP2PRanks] = {}, *unused[onecat::comm::kMaxP2PRanks] = {};
  void* shape = reinterpret_cast<void*>(w->box_bytes * 4096 + static_cast<size_t>(w->card.rows));
  if (!onecat::comm::p2p_exchange_3ptrs(comm, w->box, shape, nullptr, boxes, shapes, unused)) {
    return refuse("onecat_word_lists_link: the cards have no direct links");
  }
  for (int32_t r = 0; r < kCards; ++r) {
    if (boxes[r] == nullptr || shapes[r] != shape) return refuse("onecat_word_lists_link: the cards' lists differ in size");
    w->set_box(r, static_cast<unsigned char*>(const_cast<void*>(boxes[r])));
  }
  w->linked = true;
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_word_lists_link_local(void* const* four) {
  if (four == nullptr) return refuse("onecat_word_lists_link_local: invalid arguments");
  for (int32_t r = 0; r < kCards; ++r) {
    auto* w = static_cast<WordLists*>(four[r]);
    if (w == nullptr || w->card.rank != r || w->device != static_cast<WordLists*>(four[0])->device ||
        w->box_bytes != static_cast<WordLists*>(four[0])->box_bytes) {
      return refuse("onecat_word_lists_link_local: not four of one kind on one card");
    }
    for (int32_t c = 0; c < kCards; ++c) w->set_box(c, static_cast<WordLists*>(four[c])->box);
    w->linked = true;
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_word_lists_draft(void* lists, const OnecatWordDraftDesc* d, OnecatStream stream) {
  constexpr const char* name = "onecat_word_lists_draft";
  auto* w = static_cast<WordLists*>(lists);
  if (w == nullptr || d == nullptr || !w->linked || !lines_up(d->input) || !lines_up(d->projection) || !lines_up(d->codes) ||
      d->scales == nullptr || !lines_up(d->projected) || d->seqs == nullptr || d->positions == nullptr || d->out == nullptr ||
      d->width < 128 || d->width % 128 != 0 || d->rows < 1 || d->rows > w->card.seqs ||
      d->steps < 1 || d->steps > w->steps || d->step < 0 || d->step >= d->steps) {
    return refuse("onecat_word_lists_draft: invalid arguments");
  }
  onecat::detail::ScopedDevice guard(w->device);
  if (guard.err != cudaSuccess) return onecat::detail::check_cuda(guard.err, name);
  const cudaStream_t st = onecat::detail::unwrap_stream(stream);
  const Card& a = w->card;
  const int32_t parts = d->parts == 0 ? ONECAT_WORDS_PASS | ONECAT_WORDS_SEND | ONECAT_WORDS_TAKE : d->parts;
  const half* input = static_cast<const half*>(d->input);
  if (parts & ONECAT_WORDS_PASS) {
    shorten_kernel<<<dim3(d->width / kWarps, d->rows), kThreads, 0, st>>>(
        reinterpret_cast<const uint4*>(input), static_cast<const uint4*>(d->projection), static_cast<half*>(d->projected), d->width,
        a.hidden);
    rough_draft_kernel<<<dim3(kPassBlocks, (d->rows + 7) / 8), kThreads, 0, st>>>(
        static_cast<const uint8_t*>(d->codes), static_cast<const half*>(d->scales), static_cast<const half*>(d->projected), a.rough,
        a.words, d->rows, d->width, a.offset);
  }
  if (parts & ONECAT_WORDS_SEND) finalists_kernel<<<dim3(kParts, d->rows), kThreads, 0, st>>>(a, input);
  if (parts & ONECAT_WORDS_TAKE) draw_draft_kernel<<<d->rows, kThreads, 0, st>>>(a, *d);
  return check_kernel_launch(name);
}

extern "C" OnecatStatus onecat_word_lists_check(void* lists, const OnecatWordCheckDesc* d, OnecatStream stream) {
  constexpr const char* name = "onecat_word_lists_check";
  auto* w = static_cast<WordLists*>(lists);
  if (w == nullptr || d == nullptr || !w->linked || !lines_up(d->input) || d->seqs == nullptr || d->positions == nullptr ||
      d->drafts == nullptr || d->out == nullptr || d->num_seqs < 1 || d->num_seqs > w->card.seqs ||
      d->steps < 1 || d->steps > w->steps) {
    return refuse("onecat_word_lists_check: invalid arguments");
  }
  onecat::detail::ScopedDevice guard(w->device);
  if (guard.err != cudaSuccess) return onecat::detail::check_cuda(guard.err, name);
  const cudaStream_t st = onecat::detail::unwrap_stream(stream);
  const Card& a = w->card;
  const int32_t rows = d->num_seqs * (d->steps + 1);
  const int32_t every = ONECAT_WORDS_PASS | ONECAT_WORDS_SEND | ONECAT_WORDS_TAKE | ONECAT_WORDS_EXACT | ONECAT_WORDS_JUDGE;
  const int32_t parts = d->parts == 0 ? every : d->parts;
  const half* input = static_cast<const half*>(d->input);
  if (parts & ONECAT_WORDS_PASS) {
    if (rows <= 8) rough_check_kernel<1><<<kPassBlocks, kThreads, 0, st>>>(a, input, rows);
    else if (rows <= 16) rough_check_kernel<2><<<kPassBlocks, kThreads, 0, st>>>(a, input, rows);
    else rough_check_kernel<4><<<dim3(kPassBlocks, (rows + 31) / 32), kThreads, 0, st>>>(a, input, rows);
  }
  const int32_t exchange = parts & (ONECAT_WORDS_SEND | ONECAT_WORDS_TAKE);
  if (exchange != 0) bar_kernel<<<1, 512, 0, st>>>(a, rows, exchange);
  if (parts & ONECAT_WORDS_EXACT) {
    exact_words_kernel<<<dim3((a.words + kScanWords - 1) / kScanWords, rows), kThreads, 0, st>>>(a, input, d->seqs, d->steps + 1);
  }
  if (parts & ONECAT_WORDS_JUDGE) judge_kernel<<<rows, kThreads, 0, st>>>(a, *d);
  return check_kernel_launch(name);
}

extern "C" const void* onecat_word_lists_at(void* lists, int32_t what, int32_t i, int32_t j) {
  auto* w = static_cast<WordLists*>(lists);
  if (w == nullptr || i < 0 || j < 0) return nullptr;
  const Card& a = w->card;
  switch (what) {
    case ONECAT_WORDS_STATUS: return i < a.rows ? a.status + i : nullptr;
    case ONECAT_WORDS_LAW: return i < w->steps && j < a.seqs ? a.laws + static_cast<size_t>(i) * a.seqs + j : nullptr;
    case ONECAT_WORDS_LIMITS: return a.limits;
    case ONECAT_WORDS_UPPER: return i < a.rows ? a.upper + static_cast<size_t>(i) * a.words : nullptr;
    case ONECAT_WORDS_BARS: return a.bars;
    default: return nullptr;
  }
}
