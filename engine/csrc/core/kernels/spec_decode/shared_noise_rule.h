// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Shared-noise choice of a token: the rule itself, compiled by the kernels (shared_noise.cu) and by the
// processor's test of its law (csrc/core/tests/test_shared_noise_law.cpp).
//
// The word at place p is the one with the largest (score - best) / T + gumbel(seed, p, word) among the words
// the filters leave. That is a draw from the filtered softmax. The noise is a number of (seed, place, word) and
// of nothing else, so a drafter that chooses by the same rule mostly names the word the model will choose, and
// a draft is kept when the two are equal. Every word given out is the model's own choice: the drafter has no part
// in the law.
//
// Filters, in the order and with the ties of this server's sampler (sampler/leviathan.rs): min-p (a word stays if
// exp((score - best) / T) >= min_p; the best always stays), top-k (equal scores: the lower id first), top-p over
// what is left (a word stays if the mass before it is under top_p; words equal to a kept one stay).
//
// Drafts may also have noise of their own and be checked by their chances: see the last part of this file.
//
// Several cards each hold a part of the words. FP16 scores have 16-bit keys in the order of their values, so two
// histograms of 256 boxes find any cut exactly, and the masses are whole numbers: no order of adding changes them.
#pragma once

#include "onecat/ops_spec_decode.h"

#include <cmath>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define ONECAT_NOISE_HD __host__ __device__ __forceinline__
#define ONECAT_NOISE_ROLLED _Pragma("unroll 1")  // unrolled, these loops cost registers and then stack memory
#else
#define ONECAT_NOISE_HD inline
#define ONECAT_NOISE_ROLLED
#endif

namespace onecat::shared_noise {

using Seq = OnecatSharedNoiseSeq;

constexpr int32_t kBoxes = 256;
constexpr int32_t kNoKey = -32768;    // NaN and infinities: never chosen
constexpr int32_t kLowestKey = -31743;
constexpr int32_t kAll = 0x7fffffff;  // every word of the cut's own score stays

// -- noise ------------------------------------------------------------------------------------------------------

ONECAT_NOISE_HD uint32_t mix32(uint32_t x) {
  x = (x ^ (x >> 16)) * 0x7FEB352Du;
  x = (x ^ (x >> 15)) * 0x846CA68Bu;
  return x ^ (x >> 16);
}

ONECAT_NOISE_HD uint32_t place_seed(uint64_t seed, int32_t place) {
  const uint32_t high = mix32(static_cast<uint32_t>(seed >> 32) ^ 0x9E3779B9u);
  return mix32(mix32(static_cast<uint32_t>(seed) ^ high) ^ static_cast<uint32_t>(place));
}

// The uniform number is taken near 0, where FP32 still tells 2^-32 apart: the largest noise decides.
ONECAT_NOISE_HD float gumbel(uint32_t place, uint32_t word) {
  const uint32_t h = mix32(mix32(word ^ place) ^ (place + 0x6A09E667u));
  const float u = (static_cast<float>(h) + 0.5f) * 2.3283064365386963e-10f;
  const float below_one = 0.99999994f;
  return -logf(-log1pf(-(u < below_one ? u : below_one)));
}

// -- scores -----------------------------------------------------------------------------------------------------

ONECAT_NOISE_HD int32_t score_key(uint16_t bits) {
  if ((bits & 0x7C00u) == 0x7C00u) return kNoKey;
  const int32_t size = bits & 0x7FFF;
  return (bits & 0x8000u) ? -size : size;
}

ONECAT_NOISE_HD float key_value(int32_t key) {
  const uint32_t size = static_cast<uint32_t>(key < 0 ? -key : key);
  float v;
  if (size < 0x400u) {
    v = static_cast<float>(size) * 5.9604644775390625e-8f;  // 2^-24
  } else {
    const uint32_t bits = (size << 13) + 0x38000000u;
#ifdef __CUDA_ARCH__
    v = __uint_as_float(bits);
#else
    std::memcpy(&v, &bits, 4);
#endif
  }
  return key < 0 ? -v : v;
}

// -- cut --------------------------------------------------------------------------------------------------------

// What a sequence asks of a row, with today's readings of odd values.
struct Ask {
  float inv_t;
  bool best_only;  // temperature 0 (or none, or too small to divide by) and top_k 1
  bool top_k;
  bool top_p;
};

ONECAT_NOISE_HD Ask ask_of(const Seq& s) {
  Ask a;
  a.inv_t = s.temperature > 0.0f ? 1.0f / s.temperature : 0.0f;
  a.best_only = !(a.inv_t > 0.0f && a.inv_t <= 3.402823466e38f) || s.top_k == 1;
  a.top_k = !a.best_only && s.top_k > 0;
  a.top_p = !a.best_only && s.top_p > 0.0f && s.top_p < 1.0f;
  return a;
}

ONECAT_NOISE_HD float weight(int32_t key, float best, float inv_t) {
  return expf((key_value(key) - best) * inv_t);
}

ONECAT_NOISE_HD uint64_t mass(int32_t key, float best, float inv_t) {
  return static_cast<uint64_t>(weight(key, best, inv_t) * 1099511627776.0f + 0.5f);  // 2^40
}

// Lowest key that min-p leaves.
ONECAT_NOISE_HD int32_t min_p_key(int32_t best_key, float inv_t, float min_p) {
  if (!(min_p > 0.0f)) return kLowestKey;
  const float best = key_value(best_key);
  int32_t low = kLowestKey, high = best_key;
  ONECAT_NOISE_ROLLED
  while (low < high) {
    const int32_t mid = low + ((high - low) >> 1);
    if (weight(mid, best, inv_t) >= min_p) {
      high = mid;
    } else {
      low = mid + 1;
    }
  }
  return low;
}

enum Step : int32_t {
  kDone = 0,
  kWide = 1,     // needs the histogram over the high byte of (best - key)
  kNarrowK = 2,  // needs the low byte inside `box`, for top-k
  kNarrowP = 3,  // needs the low byte inside `box`, for top-p
};

// Words with key > `key` stay, and the first `keep` (by id, over all cards) of those with key == `key`.
struct Cut {
  int32_t best;
  int32_t key;
  int32_t keep;
  int32_t keep_here;  // of `keep`, this card's share
  int32_t step;
  int32_t box;
  uint64_t total;  // mass top-p is a share of
};

struct Box {
  uint64_t count;
  uint64_t mass;
};

ONECAT_NOISE_HD int32_t wide_box(int32_t best, int32_t key) { return (best - key) >> 8; }
ONECAT_NOISE_HD int32_t narrow_box(int32_t best, int32_t key) { return (best - key) & 255; }

ONECAT_NOISE_HD Cut first_cut(int32_t best, const Seq& s) {
  const Ask a = ask_of(s);
  Cut c;
  c.best = best;
  c.keep = c.keep_here = kAll;
  c.box = 0;
  c.total = 0;
  c.step = kDone;
  if (best == kNoKey || a.best_only) {
    c.key = best == kNoKey ? kAll : best;
    return c;
  }
  c.key = min_p_key(best, a.inv_t, s.min_p);
  if (a.top_k || a.top_p) c.step = kWide;
  return c;
}

ONECAT_NOISE_HD bool under(uint64_t before, float top_p, uint64_t total) {
  return static_cast<double>(before) < static_cast<double>(top_p) * static_cast<double>(total);
}

// The box in which top-p ends: the last that has words and starts under the share. The box of a top-k cut counts
// as if it were whole, which changes nothing: only what lies before a box is asked.
ONECAT_NOISE_HD int32_t top_p_box(const Box* wide, int32_t last, float top_p, uint64_t total) {
  uint64_t before = 0;
  int32_t found = 0;
  ONECAT_NOISE_ROLLED
  for (int32_t b = 0; b <= last && under(before, top_p, total); ++b) {
    if (wide[b].count != 0) found = b;
    before += wide[b].mass;
  }
  return found;
}

// One step on. `wide` and `narrow` are sums over all cards; `lower[b]` counts the words of narrow box b on the cards
// that hold lower ids. Loops of at most 256 turns, run by one thread.
ONECAT_NOISE_HD void next_cut(Cut& c, const Seq& s, const Box* wide, const Box* narrow, const uint32_t* lower) {
  const Ask a = ask_of(s);
  if (c.step == kDone) return;
  if (c.step == kWide) {
    uint64_t words = 0;
    c.total = 0;
    int32_t at = -1;
    ONECAT_NOISE_ROLLED
    for (int32_t b = 0; b < kBoxes; ++b) {
      words += wide[b].count;
      c.total += wide[b].mass;
      if (at < 0 && a.top_k && words >= static_cast<uint64_t>(s.top_k)) at = b;
    }
    if (a.top_k && words > static_cast<uint64_t>(s.top_k)) {
      c.box = at;
      c.step = kNarrowK;
    } else if (a.top_p) {
      c.box = top_p_box(wide, kBoxes - 1, s.top_p, c.total);
      c.step = kNarrowP;
    } else {
      c.step = kDone;
    }
    return;
  }
  const float best = key_value(c.best);
  uint64_t words = 0, before = 0;
  ONECAT_NOISE_ROLLED
  for (int32_t b = 0; b < c.box; ++b) {
    words += wide[b].count;
    before += wide[b].mass;
  }
  const int32_t first = c.best - c.box * kBoxes;
  if (c.step == kNarrowK) {
    int32_t b = 0;
    ONECAT_NOISE_ROLLED
    for (; b < kBoxes - 1 && words + narrow[b].count < static_cast<uint64_t>(s.top_k); ++b) {
      words += narrow[b].count;
      before += narrow[b].mass;
    }
    const uint64_t keep = static_cast<uint64_t>(s.top_k) - words;
    c.key = first - b;
    c.total = before + keep * mass(c.key, best, a.inv_t);
    if (keep < narrow[b].count) {
      const uint64_t gone = lower[b] < keep ? lower[b] : keep;
      c.keep = static_cast<int32_t>(keep);
      c.keep_here = static_cast<int32_t>(keep - gone);
    }
    c.step = kDone;
    if (!a.top_p) return;
    const int32_t box = top_p_box(wide, c.box, s.top_p, c.total);
    if (box != c.box) {
      c.box = box;
      c.step = kNarrowP;
      return;
    }
    before = 0;
    ONECAT_NOISE_ROLLED
    for (int32_t i = 0; i < c.box; ++i) before += wide[i].mass;
  }
  int32_t found = -1;
  ONECAT_NOISE_ROLLED
  for (int32_t b = 0; b < kBoxes && first - b >= c.key && under(before, s.top_p, c.total); ++b) {
    if (narrow[b].count != 0) found = b;
    before += narrow[b].mass;
  }
  c.step = kDone;
  if (found >= 0 && first - found != c.key) {
    c.key = first - found;
    c.keep = c.keep_here = kAll;
  }
}

// `last` is this card's `keep_here`-th word with the cut's own key, in the order of the ids; kAll if all of them
// stay, -1 if none does.
ONECAT_NOISE_HD bool stays(const Cut& c, int32_t key, int32_t word, int32_t last) {
  return key > c.key || (key == c.key && word <= last);
}

ONECAT_NOISE_HD float drawn(const Cut& c, const Ask& a, uint32_t place, int32_t key, uint32_t word) {
  if (a.best_only) return 0.0f;
  return (key_value(key) - key_value(c.best)) * a.inv_t + gumbel(place, word);
}

// -- drafts with noise of their own, checked by their chances ---------------------------------------------------------
//
// The other way to a round on the cards. A draft d is drawn from the drafter's filtered law q with its own noise, kept
// with chance min(1, p(d) / q(d)), and else replaced by a draw from what p has over q. The word given out has the law p
// whatever q is, and no rule keeps more drafts (Leviathan et al. 2023). Draft, keep and replacement take three noises
// that know nothing of each other; each is a number of the seed and the place.

constexpr uint64_t kDraftNoise = 0xD4AF75EED0000001ull;
constexpr uint64_t kKeepNoise = 0xA55E77109B3C2F1Dull;

ONECAT_NOISE_HD double keep_uniform(uint64_t seed, int32_t place) {
  const uint32_t s = place_seed(seed ^ kKeepNoise, place);
  return (static_cast<double>(mix32(s + 0x6A09E667u)) + 0.5) * 2.3283064365386963e-10;
}

// What the check of one draft knows, the same on every card: masses added up over the cards, and the draft's own two
// keys from the card that holds the word (kNoKey: that law's filters leave it out).
struct Chances {
  uint64_t model_total;
  uint64_t draft_total;
  int32_t model_key;
  int32_t draft_key;
};

ONECAT_NOISE_HD bool keeps(const Chances& c, int32_t model_best, int32_t draft_best, float inv_t, double uniform) {
  if (c.model_key == kNoKey || c.draft_key == kNoKey) return false;
  const double p = static_cast<double>(mass(c.model_key, key_value(model_best), inv_t)) * static_cast<double>(c.draft_total);
  const double q = static_cast<double>(mass(c.draft_key, key_value(draft_best), inv_t)) * static_cast<double>(c.model_total);
  return q > 0.0 && uniform * q < p;
}

// One word's weight becomes its chance by this factor.
ONECAT_NOISE_HD float share_of(uint64_t total) {
  return total == 0 ? 0.0f : static_cast<float>(1099511627776.0 / static_cast<double>(total));
}

// log(p - q) of a word where that is above 0. A draft is refused only where q is over p, so elsewhere p is over q; should
// rounding hide the last such word, the words of p stand far below the others and are drawn from as they are.
ONECAT_NOISE_HD float rest(float model_chance, float draft_chance) {
  const float over = model_chance - draft_chance;
  return over > 0.0f ? logf(over) : logf(model_chance) - 10000.0f;
}

}  // namespace onecat::shared_noise
