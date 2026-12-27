// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Shared-noise choice of a token on vocabulary-parallel cards. The rule is shared_noise_rule.h; here is only who
// reads what. Each row is one block of 512 threads, and neighbouring threads read neighbouring words: a warp then
// takes 512 bytes in 4 lines, where a run of words for each thread would take 32.
//   peak:  the row's best key on this card.
//   count: one histogram of 256 boxes, for top-k and top-p only.
//   draw:  the best (score - best) / T + noise among the words that stay.
// For drafts that are checked by their chances, `draw` also keeps the drafter's cut and mass, and the check is
//   weigh: the model's mass on this card, and both laws' keys of the draft if its word is here.
//   judge: the draft again where it is kept, else the best log(p - q) + noise; without a draft, a plain draw.
// Between them the cards exchange the peaks, the histograms and the drawn scores; all go on from the same numbers.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero getenv(). LOCAL == 0, STACK == 0 on SM70.

#include "kernels/common/core_common.cuh"
#include "kernels/spec_decode/shared_noise_rule.h"

#include <cstddef>
#include <cstdint>

namespace {

using namespace onecat::shared_noise;
using onecat::sm70::check_kernel_launch;

constexpr int32_t kThreads = 512;
constexpr int32_t kCopies = 8;

static_assert(sizeof(Seq) == 24 && sizeof(Cut) == 32 && sizeof(Box) == 16);

// Calls f(word, key) for those of this thread's words whose score is at least `low`. Most words fail, so the test is
// one conversion and one compare a word; f looks again (an infinity passes here and has no key).
template <class F>
__device__ __forceinline__ void words_from(const uint16_t* row, int32_t words, float low, F f) {
#pragma unroll 1
  for (int32_t w = threadIdx.x * 8; w < words; w += kThreads * 8) {
    const uint4 q = *reinterpret_cast<const uint4*>(row + w);
    const uint32_t part[4] = {q.x, q.y, q.z, q.w};
    uint32_t pass = 0;
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      const half2 two = *reinterpret_cast<const half2*>(&part[i]);
      pass |= (__half2float(__low2half(two)) >= low ? 1u : 0u) << (2 * i);
      pass |= (__half2float(__high2half(two)) >= low ? 2u : 0u) << (2 * i);
    }
#pragma unroll 1
    while (pass != 0) {
      const int32_t at = __ffs(pass) - 1;
      pass &= pass - 1;
      const uint64_t four = at < 4 ? (static_cast<uint64_t>(q.y) << 32 | q.x) : (static_cast<uint64_t>(q.w) << 32 | q.z);
      f(w + at, score_key(static_cast<uint16_t>(four >> (16 * (at & 3)))));
    }
  }
}

// The score below which no word stays. Nothing stays where no word has a finite score.
__device__ __forceinline__ float lowest_score(int32_t key) { return key == kAll ? INFINITY : key_value(key); }

__global__ __launch_bounds__(kThreads, 1) void shared_noise_peak_kernel(
    const uint16_t* __restrict__ logits, uint2* __restrict__ peaks, int32_t words) {
  const uint16_t* row = logits + static_cast<size_t>(blockIdx.x) * words;
  float high = -INFINITY;
#pragma unroll 1
  for (int32_t w = threadIdx.x * 8; w < words; w += kThreads * 8) {
    const uint4 q = *reinterpret_cast<const uint4*>(row + w);
    const uint32_t part[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {  // fmaxf passes over NaN
      const half2 two = *reinterpret_cast<const half2*>(&part[i]);
      high = fmaxf(high, fmaxf(__half2float(__low2half(two)), __half2float(__high2half(two))));
    }
  }
  int32_t best = kNoKey;
  if (high < INFINITY) {
    best = score_key(__half_as_ushort(__float2half(high)));  // exact: it came from FP16
  } else {
    words_from(row, words, -INFINITY, [&](int32_t, int32_t key) { best = max(best, key); });
  }

  __shared__ int32_t s_best[16];
  const int32_t lane = threadIdx.x & 31;
  for (int32_t d = 16; d > 0; d >>= 1) best = max(best, __shfl_xor_sync(0xffffffffu, best, d));
  if (lane == 0) s_best[threadIdx.x >> 5] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll 1
    for (int32_t i = 1; i < 16; ++i) best = max(best, s_best[i]);
    peaks[blockIdx.x] = make_uint2(static_cast<uint32_t>(best), 0u);
  }
}

__device__ __forceinline__ int32_t best_of_all(const uint2* all_peaks, int32_t shards, int32_t rows) {
  int32_t best = kNoKey;
#pragma unroll 1
  for (int32_t s = 0; s < shards; ++s) {
    best = max(best, static_cast<int32_t>(all_peaks[s * rows + blockIdx.x].x));
  }
  return best;
}

// The histograms of all cards, added up by 256 threads.
__device__ __forceinline__ void add_up(const Box* all, int32_t shards, int32_t rows, int32_t shard, Box* sum,
                                       uint32_t* lower) {
  const int32_t b = threadIdx.x;
  if (b >= kBoxes) return;
  uint64_t count = 0, weight = 0;
  uint32_t below = 0;
#pragma unroll 1
  for (int32_t s = 0; s < shards; ++s) {
    const Box* box = all + (static_cast<size_t>(s) * rows + blockIdx.x) * kBoxes + b;
    const uint64_t n = box->count;
    count += n;
    weight += box->mass;
    if (s < shard) below += static_cast<uint32_t>(n);
  }
  sum[b].count = count;
  sum[b].mass = weight;
  if (lower != nullptr) lower[b] = below;
}

struct Args {
  const uint16_t* logits;
  const Seq* seqs;
  const int32_t* positions;
  const uint2* all_peaks;
  Box* boxes;
  const Box* all_boxes;
  Cut* cuts;
  float* out_scores;
  int32_t* out_ids;
  int32_t rows, rows_per_seq, words, offset, shards, shard, place_ahead, counts;
  // Of the check alone.
  const uint16_t* draft_logits;
  Cut* draft_cuts;
  uint64_t* draft_masses;
  const int32_t* drafts;
  uint64_t* chances;
  const uint64_t* all_chances;
  int32_t width, steps, step;
};

// The row's cut after `counts` histograms, in `cut` for every thread of the block.
__device__ __forceinline__ void settle(const Args& a, const Seq& seq, Cut* cut, Box* wide, Box* narrow,
                                       uint32_t* lower) {
  if (a.counts > 0) {
    add_up(a.all_boxes, a.shards, a.rows, a.shard, wide, nullptr);
    if (a.counts > 1) {
      const size_t one = static_cast<size_t>(a.shards) * a.rows * kBoxes;
      add_up(a.all_boxes + one, a.shards, a.rows, a.shard, narrow, lower);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    if (a.counts == 0) {
      *cut = first_cut(best_of_all(a.all_peaks, a.shards, a.rows), seq);
    } else {
      Cut c = a.cuts[blockIdx.x];
      next_cut(c, seq, wide, narrow, lower);
      *cut = c;
    }
  }
  __syncthreads();
}

__global__ __launch_bounds__(kThreads, 1) void shared_noise_count_kernel(Args a) {
  __shared__ Cut s_cut;
  __shared__ Box s_wide[kBoxes];
  __shared__ Box s_narrow[kBoxes];
  __shared__ uint32_t s_lower[kBoxes];
  const Seq seq = a.seqs[blockIdx.x / a.rows_per_seq];
  settle(a, seq, &s_cut, s_wide, s_narrow, s_lower);
  const int32_t best = s_cut.best, lowest = s_cut.key, step = s_cut.step, box = s_cut.box;
  const float inv_t = ask_of(seq).inv_t, best_score = key_value(best);
  if (threadIdx.x == 0) a.cuts[blockIdx.x] = s_cut;

  // 64-bit adds in shared memory are loops, 32-bit ones are not: a mass of at most 2^40 goes in three parts of 14
  // bits, whose sums over 65,536 words stay under 2^30 (`complete` holds a card to that many). Eight copies of the
  // boxes, one for every eighth lane, because lanes that add to one box wait for each other.
  __shared__ uint32_t s_count[kCopies * kBoxes];
  __shared__ uint32_t s_mass[3][kCopies * kBoxes];
#pragma unroll 1
  for (int32_t i = threadIdx.x; i < kCopies * kBoxes; i += kThreads) {
    s_count[i] = 0u;
    s_mass[0][i] = 0u;
    s_mass[1][i] = 0u;
    s_mass[2][i] = 0u;
  }
  __syncthreads();
  if (step != kDone) {
    const uint16_t* row = a.logits + static_cast<size_t>(blockIdx.x) * a.words;
    const int32_t copy = (threadIdx.x % kCopies) * kBoxes;
    words_from(row, a.words, lowest_score(lowest), [&](int32_t, int32_t key) {
      if (key < lowest) return;
      const int32_t high = wide_box(best, key);
      if (step != kWide && high != box) return;
      const int32_t b = copy + (step == kWide ? high : narrow_box(best, key));
      atomicAdd(&s_count[b], 1u);
      if (step != kWide) return;
      const uint64_t m = mass(key, best_score, inv_t);
      if (m == 0) return;
      atomicAdd(&s_mass[0][b], static_cast<uint32_t>(m) & 0x3fffu);
      atomicAdd(&s_mass[1][b], static_cast<uint32_t>(m >> 14) & 0x3fffu);
      atomicAdd(&s_mass[2][b], static_cast<uint32_t>(m >> 28));
    });
  }
  __syncthreads();
  if (threadIdx.x < kBoxes) {
    const int32_t b = threadIdx.x;
    uint64_t count = 0, weight = 0;
#pragma unroll 1
    for (int32_t i = b; i < kCopies * kBoxes; i += kBoxes) {
      count += s_count[i];
      weight += s_mass[0][i] + (static_cast<uint64_t>(s_mass[1][i]) << 14) + (static_cast<uint64_t>(s_mass[2][i]) << 28);
    }
    // The words of a narrow box all have one score.
    if (step != kWide && count != 0) weight = count * mass(best - box * kBoxes - b, best_score, inv_t);
    Box* out = a.boxes + static_cast<size_t>(blockIdx.x) * kBoxes + b;
    out->count = count;
    out->mass = weight;
  }
}

// Where only the first few words of the cut's own score stay: which is the last of them. Here each thread takes a
// run of neighbouring words, so that the threads' counts add up in the order of the ids.
__device__ __forceinline__ int32_t last_of_cut(const uint16_t* row, int32_t words, const Cut& cut, int32_t* s_before,
                                              int32_t* s_last) {
  if (cut.keep_here == kAll) return kAll;
  const int32_t each = (words + kThreads - 1) / kThreads;
  const int32_t from = min(static_cast<int32_t>(threadIdx.x) * each, words), to = min(from + each, words);
  int32_t here = 0;
#pragma unroll 1
  for (int32_t w = from; w < to; ++w) here += score_key(row[w]) == cut.key ? 1 : 0;
  s_before[threadIdx.x] = here;
  __syncthreads();
  if (threadIdx.x == 0) {
    int32_t sum = 0;
#pragma unroll 1
    for (int32_t t = 0; t < kThreads; ++t) {
      const int32_t n = s_before[t];
      s_before[t] = sum;
      sum += n;
    }
    *s_last = sum <= cut.keep_here ? kAll : -1;  // the card may hold fewer than its share
  }
  __syncthreads();
  int32_t rank = s_before[threadIdx.x];
  if (rank < cut.keep_here && rank + here >= cut.keep_here) {
#pragma unroll 1
    for (int32_t w = from; w < to; ++w) {
      if (score_key(row[w]) == cut.key && ++rank == cut.keep_here) *s_last = w;
    }
  }
  __syncthreads();
  return *s_last;
}

// The best of the block's threads, equal scores by the lower id, left with thread 0.
__device__ __forceinline__ void best_of_block(float& top, int32_t& id, float* s_top, int32_t* s_id) {
  for (int32_t d = 16; d > 0; d >>= 1) {
    const float v = __shfl_xor_sync(0xffffffffu, top, d);
    const int32_t i = __shfl_xor_sync(0xffffffffu, id, d);
    if (v > top || (v == top && i < id)) {
      top = v;
      id = i;
    }
  }
  if ((threadIdx.x & 31) == 0) {
    s_top[threadIdx.x >> 5] = top;
    s_id[threadIdx.x >> 5] = id;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll 1
    for (int32_t i = 1; i < 16; ++i) {
      if (s_top[i] > top || (s_top[i] == top && s_id[i] < id)) {
        top = s_top[i];
        id = s_id[i];
      }
    }
  }
}

// The sum over the block's threads, left with thread 0.
__device__ __forceinline__ uint64_t sum_of_block(uint64_t mine, uint64_t* s_sum) {
  for (int32_t d = 16; d > 0; d >>= 1) {
    mine += static_cast<uint64_t>(__shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(mine), d));
  }
  if ((threadIdx.x & 31) == 0) s_sum[threadIdx.x >> 5] = mine;
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll 1
    for (int32_t i = 1; i < 16; ++i) mine += s_sum[i];
  }
  return mine;
}

template <bool kDraft>
__global__ __launch_bounds__(kThreads, 1) void shared_noise_draw_kernel(Args a) {
  __shared__ Cut s_cut;
  __shared__ Box s_wide[kBoxes];
  __shared__ Box s_narrow[kBoxes];
  __shared__ uint32_t s_lower[kBoxes];
  const Seq seq = a.seqs[blockIdx.x / a.rows_per_seq];
  settle(a, seq, &s_cut, s_wide, s_narrow, s_lower);
  const Cut cut = s_cut;
  const Ask ask = ask_of(seq);
  const uint16_t* row = a.logits + static_cast<size_t>(blockIdx.x) * a.words;

  __shared__ int32_t s_before[kThreads];
  __shared__ int32_t s_last;
  const int32_t last = last_of_cut(row, a.words, cut, s_before, &s_last);

  const int32_t position = kDraft ? a.positions[blockIdx.x * (a.steps + 1) + a.step] : a.positions[blockIdx.x];
  const uint32_t place = place_seed(kDraft ? seq.seed ^ kDraftNoise : seq.seed, position + a.place_ahead);
  __shared__ uint64_t s_sum[16];
  const float best = key_value(cut.best);
  uint64_t mine = 0;
  float top = -INFINITY;
  int32_t id = 0x7fffffff;
  words_from(row, a.words, lowest_score(cut.key), [&](int32_t w, int32_t key) {
    if (!stays(cut, key, w, last)) return;
    if (kDraft) mine += mass(key, best, ask.inv_t);
    const int32_t word = a.offset + w;
    const float v = drawn(cut, ask, place, key, static_cast<uint32_t>(word));
    if (v > top) {
      top = v;
      id = word;
    }
  });

  __shared__ float s_top[16];
  __shared__ int32_t s_id[16];
  best_of_block(top, id, s_top, s_id);
  if (kDraft) mine = sum_of_block(mine, s_sum);
  if (threadIdx.x == 0) {
    a.out_scores[blockIdx.x] = top;
    a.out_ids[blockIdx.x] = id == 0x7fffffff ? a.offset : id;
    if (kDraft) {
      a.draft_cuts[a.step * a.width + blockIdx.x] = s_cut;
      a.draft_masses[a.step * a.width + blockIdx.x] = mine;
    }
  }
}

// The row of the draft that the model's row `row` checks, -1 for a sequence's last row.
__device__ __forceinline__ int32_t draft_row(const Args& a, int32_t row) {
  const int32_t step = row % a.rows_per_seq;
  return step + 1 == a.rows_per_seq ? -1 : step * a.width + row / a.rows_per_seq;
}

__global__ __launch_bounds__(kThreads, 1) void draft_weigh_kernel(Args a) {
  __shared__ Cut s_cut;
  __shared__ Box s_wide[kBoxes];
  __shared__ Box s_narrow[kBoxes];
  __shared__ uint32_t s_lower[kBoxes];
  __shared__ int32_t s_before[kThreads];
  __shared__ int32_t s_last;
  __shared__ uint64_t s_sum[16];
  const Seq seq = a.seqs[blockIdx.x / a.rows_per_seq];
  settle(a, seq, &s_cut, s_wide, s_narrow, s_lower);
  const Cut cut = s_cut;
  const Ask ask = ask_of(seq);
  const uint16_t* row = a.logits + static_cast<size_t>(blockIdx.x) * a.words;
  const int32_t last = last_of_cut(row, a.words, cut, s_before, &s_last);
  uint64_t mine = 0;
  if (!ask.best_only) {
    const float best = key_value(cut.best);
    words_from(row, a.words, lowest_score(cut.key), [&](int32_t w, int32_t key) {
      if (stays(cut, key, w, last)) mine += mass(key, best, ask.inv_t);
    });
  }
  mine = sum_of_block(mine, s_sum);

  const int32_t at = draft_row(a, blockIdx.x);
  int32_t model_key = kNoKey, draft_key = kNoKey;
  if (at >= 0) {
    const Cut theirs = a.draft_cuts[at];
    const uint16_t* draft = a.draft_logits + static_cast<size_t>(at) * a.words;
    const int32_t their_last = last_of_cut(draft, a.words, theirs, s_before, &s_last);
    const int32_t word =
        a.drafts[blockIdx.x / a.rows_per_seq * (a.rows_per_seq - 1) + blockIdx.x % a.rows_per_seq] - a.offset;
    if (word >= 0 && word < a.words) {
      const int32_t p = score_key(row[word]), q = score_key(draft[word]);
      if (stays(cut, p, word, last)) model_key = p;
      if (stays(theirs, q, word, their_last)) draft_key = q;
    }
  }
  if (threadIdx.x == 0) {
    const int32_t r = blockIdx.x;
    a.cuts[r] = cut;
    a.chances[r] = mine;
    a.chances[a.rows + r] = at < 0 ? 0ull : a.draft_masses[at];
    a.chances[2 * a.rows + r] =
        static_cast<uint64_t>(static_cast<uint32_t>(draft_key)) << 32 | static_cast<uint32_t>(model_key);
  }
}

__global__ __launch_bounds__(kThreads, 1) void draft_judge_kernel(Args a) {
  __shared__ int32_t s_before[kThreads];
  __shared__ int32_t s_last;
  __shared__ float s_top[16];
  __shared__ int32_t s_id[16];
  const int32_t r = blockIdx.x;
  const Seq seq = a.seqs[r / a.rows_per_seq];
  const Ask ask = ask_of(seq);
  const Cut cut = a.cuts[r];
  const int32_t place = a.positions[r] + a.place_ahead;
  const int32_t at = ask.best_only ? -1 : draft_row(a, r);

  Cut theirs = cut;
  Chances c{0, 0, kNoKey, kNoKey};
  if (at >= 0) {
    theirs = a.draft_cuts[at];
#pragma unroll 1
    for (int32_t s = 0; s < a.shards; ++s) {
      const uint64_t* one = a.all_chances + s * a.rows + r;
      const int32_t kind = a.shards * a.rows;
      const uint64_t keys = one[2 * kind];
      c.model_total += one[0];
      c.draft_total += one[kind];
      c.model_key = max(c.model_key, static_cast<int32_t>(static_cast<uint32_t>(keys)));
      c.draft_key = max(c.draft_key, static_cast<int32_t>(static_cast<uint32_t>(keys >> 32)));
    }
    if (keeps(c, cut.best, theirs.best, ask.inv_t, keep_uniform(seq.seed, place))) {
      if (threadIdx.x == 0) {
        a.out_scores[r] = 0.0f;  // the same on every card
        a.out_ids[r] = a.drafts[r / a.rows_per_seq * (a.rows_per_seq - 1) + r % a.rows_per_seq];
      }
      return;
    }
  }

  const uint16_t* row = a.logits + static_cast<size_t>(r) * a.words;
  const uint16_t* draft = at < 0 ? nullptr : a.draft_logits + static_cast<size_t>(at) * a.words;
  const int32_t last = last_of_cut(row, a.words, cut, s_before, &s_last);
  const int32_t their_last = at < 0 ? kAll : last_of_cut(draft, a.words, theirs, s_before, &s_last);
  const uint32_t noise = place_seed(seq.seed, place);
  const float best = key_value(cut.best), their_best = key_value(theirs.best);
  const float share = share_of(c.model_total), their_share = share_of(c.draft_total);
  float top = -INFINITY;
  int32_t id = 0x7fffffff;
  words_from(row, a.words, lowest_score(cut.key), [&](int32_t w, int32_t key) {
    if (!stays(cut, key, w, last)) return;
    const int32_t word = a.offset + w;
    float v;
    if (at < 0) {
      v = drawn(cut, ask, noise, key, static_cast<uint32_t>(word));
    } else {
      const int32_t other = score_key(draft[w]);
      const float q = stays(theirs, other, w, their_last) ? weight(other, their_best, ask.inv_t) * their_share : 0.0f;
      v = rest(weight(key, best, ask.inv_t) * share, q) + gumbel(noise, static_cast<uint32_t>(word));
    }
    if (v > top) {
      top = v;
      id = word;
    }
  });
  best_of_block(top, id, s_top, s_id);
  if (threadIdx.x == 0) {
    a.out_scores[r] = top;
    a.out_ids[r] = id == 0x7fffffff ? a.offset : id;
  }
}

enum class Stage { kPeak, kCount, kDraw };

bool complete(const OnecatSharedNoiseDesc* d, Stage stage) {
  if (d == nullptr || d->logits == nullptr || d->num_rows <= 0 || d->vocab_local <= 0 ||
      d->vocab_local % 8 != 0 ||
      (stage == Stage::kCount && d->vocab_local > 65536) || reinterpret_cast<uintptr_t>(d->logits) % 16 != 0) {
    return false;
  }
  if (stage == Stage::kPeak) return d->peaks != nullptr;
  if (d->seqs == nullptr || d->all_peaks == nullptr || d->rows_per_seq <= 0 || d->num_rows % d->rows_per_seq != 0 ||
      d->shards <= 0 || d->shard < 0 || d->shard >= d->shards || d->vocab_offset < 0) {
    return false;
  }
  if (d->counts < 0 || d->counts > (stage == Stage::kCount ? 2 : 3)) return false;
  const bool counting = stage == Stage::kCount || d->counts > 0;
  if (counting && (d->cuts == nullptr || d->all_boxes == nullptr)) return false;
  if (stage == Stage::kCount) return d->boxes != nullptr;
  return d->positions != nullptr && d->out_scores != nullptr && d->out_ids != nullptr;
}

Args args_of(const OnecatSharedNoiseDesc* d) {
  Args a{};
  a.logits = static_cast<const uint16_t*>(d->logits);
  a.seqs = d->seqs;
  a.positions = d->positions;
  a.all_peaks = static_cast<const uint2*>(d->all_peaks);
  a.boxes = static_cast<Box*>(d->boxes);
  a.all_boxes = static_cast<const Box*>(d->all_boxes);
  a.cuts = static_cast<Cut*>(d->cuts);
  a.out_scores = d->out_scores;
  a.out_ids = d->out_ids;
  a.rows = d->num_rows;
  a.rows_per_seq = d->rows_per_seq;
  a.words = d->vocab_local;
  a.offset = d->vocab_offset;
  a.shards = d->shards;
  a.shard = d->shard;
  a.place_ahead = d->place_ahead;
  a.counts = d->counts;
  return a;
}

OnecatStatus run(const OnecatSharedNoiseDesc* d, Stage stage, const char* name, OnecatStream stream) {
  if (!complete(d, stage)) {
    onecat::detail::set_last_error("onecat_shared_noise: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) return onecat::detail::check_cuda(dev_guard.err, name);
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* logits = static_cast<const uint16_t*>(d->logits);
  if (stage == Stage::kPeak) {
    shared_noise_peak_kernel<<<d->num_rows, kThreads, 0, cu_stream>>>(logits, static_cast<uint2*>(d->peaks),
                                                                     d->vocab_local);
    return check_kernel_launch(name);
  }
  const Args a = args_of(d);
  if (stage == Stage::kCount) {
    shared_noise_count_kernel<<<d->num_rows, kThreads, 0, cu_stream>>>(a);
  } else {
    shared_noise_draw_kernel<false><<<d->num_rows, kThreads, 0, cu_stream>>>(a);
  }
  return check_kernel_launch(name);
}

enum class CheckStage { kDraw, kWeigh, kJudge };

bool complete(const OnecatDraftCheckDesc* d, CheckStage stage) {
  if (d == nullptr || !complete(&d->rows, Stage::kDraw) || d->draft_cuts == nullptr || d->width <= 0 || d->steps <= 0) {
    return false;
  }
  if (stage == CheckStage::kDraw) {
    return d->draft_masses != nullptr && d->step >= 0 && d->step < d->steps && d->rows.rows_per_seq == 1 && d->rows.num_rows == d->width;
  }
  if (d->rows.cuts == nullptr || d->rows.rows_per_seq != d->steps + 1 || d->rows.num_rows / d->rows.rows_per_seq > d->width ||
      d->draft_logits == nullptr || d->drafts == nullptr) {
    return false;
  }
  return stage == CheckStage::kWeigh ? d->draft_masses != nullptr && d->chances != nullptr : d->all_chances != nullptr;
}

OnecatStatus run(const OnecatDraftCheckDesc* d, CheckStage stage, const char* name, OnecatStream stream) {
  if (!complete(d, stage)) {
    onecat::detail::set_last_error("onecat_draft_check: invalid arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) return onecat::detail::check_cuda(dev_guard.err, name);
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  Args a = args_of(&d->rows);
  a.draft_logits = static_cast<const uint16_t*>(d->draft_logits);
  a.draft_cuts = static_cast<Cut*>(d->draft_cuts);
  a.draft_masses = static_cast<uint64_t*>(d->draft_masses);
  a.drafts = d->drafts;
  a.chances = static_cast<uint64_t*>(d->chances);
  a.all_chances = static_cast<const uint64_t*>(d->all_chances);
  a.width = d->width;
  a.steps = d->steps;
  a.step = d->step;
  if (stage == CheckStage::kDraw) {
    shared_noise_draw_kernel<true><<<a.rows, kThreads, 0, cu_stream>>>(a);
  } else if (stage == CheckStage::kWeigh) {
    draft_weigh_kernel<<<a.rows, kThreads, 0, cu_stream>>>(a);
  } else {
    draft_judge_kernel<<<a.rows, kThreads, 0, cu_stream>>>(a);
  }
  return check_kernel_launch(name);
}

}  // namespace

extern "C" OnecatStatus onecat_shared_noise_peak(const OnecatSharedNoiseDesc* desc, OnecatStream stream) {
  return run(desc, Stage::kPeak, "shared_noise_peak_kernel", stream);
}

extern "C" OnecatStatus onecat_shared_noise_count(const OnecatSharedNoiseDesc* desc, OnecatStream stream) {
  return run(desc, Stage::kCount, "shared_noise_count_kernel", stream);
}

extern "C" OnecatStatus onecat_shared_noise_draw(const OnecatSharedNoiseDesc* desc, OnecatStream stream) {
  return run(desc, Stage::kDraw, "shared_noise_draw_kernel", stream);
}

extern "C" OnecatStatus onecat_draft_draw(const OnecatDraftCheckDesc* desc, OnecatStream stream) {
  return run(desc, CheckStage::kDraw, "shared_noise_draw_kernel", stream);
}

extern "C" OnecatStatus onecat_draft_weigh(const OnecatDraftCheckDesc* desc, OnecatStream stream) {
  return run(desc, CheckStage::kWeigh, "draft_weigh_kernel", stream);
}

extern "C" OnecatStatus onecat_draft_judge(const OnecatDraftCheckDesc* desc, OnecatStream stream) {
  return run(desc, CheckStage::kJudge, "draft_judge_kernel", stream);
}
