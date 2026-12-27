// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Laws as short lists of words: the rule, compiled by the kernels (csrc/sm70/kernels/spec_decode/word_lists.cu) and by
// the processor's test of the law (csrc/core/tests/test_word_lists_law.cpp).
//
// A law is a list of (word, exact score) gathered from all cards. Filters, masses, draws and the check of a draft are
// worked out on that list alone, by every card from the same numbers.
//
//   A draft is drawn from the filtered law of the words its drafter named. That law is q, whatever it leaves out: the
//   check is right for any q the draft was really drawn from. What q leaves out costs drafts, never the law.
//   The check needs the model's own filtered law p, whole. A rough score r(w) with a proven limit
//       |r(w) - s(w)| <= |state| * limit(w)      (Cauchy-Schwarz on what the rough weights rounded away)
//   tells which words may still reach the min-p line under the best word. Those get their exact scores; all others are
//   proved to be cut. So the list holds every word of p, and p is exact.
//
// Drafts, their keeping and the words that replace them take the three noises of shared_noise_rule.h.
#pragma once

#include "kernels/spec_decode/shared_noise_rule.h"

namespace onecat::word_lists {

using shared_noise::Ask;
using shared_noise::Seq;

constexpr int32_t kCards = 4;
constexpr int32_t kNobody = 0x7fffffff;   // no word
constexpr int32_t kFinalists = 64;        // words a card names for one draft
constexpr int32_t kLawWords = kCards * kFinalists;
constexpr int32_t kSurvivors = 1024;      // words of the model's law that a check can hold
constexpr int32_t kDecided = 0;
constexpr int32_t kUndecided = 1;         // a row whose list was cut short: the round is checked again another way
constexpr int32_t kWrongLaw = 2;          // the draft is not the one its law says was drawn: a fault, never a verdict
constexpr float kFarthest = 8.0f;         // the farthest min-p line, in nats of score, that this path takes

struct ListWord {
  float score;
  int32_t id;
};
struct LawWord {
  float weight;  // against the best word's 1; 0: a filter left it out
  int32_t id;
};
struct LawHead {
  uint64_t total;  // of the masses
  int32_t words;
  int32_t drawn;
  int32_t place;
  int32_t unused;
};
struct Law {
  LawHead head;
  LawWord word[kLawWords];
};
static_assert(sizeof(LawHead) == 24 && sizeof(Law) == 24 + 8 * kLawWords);

ONECAT_NOISE_HD bool better(float a, int32_t a_id, float b, int32_t b_id) {
  return a > b || (a == b && a_id < b_id);
}

ONECAT_NOISE_HD float weight_of(float score, float best, float inv_t) { return expf((score - best) * inv_t); }

ONECAT_NOISE_HD uint64_t mass_of(float weight) {
  return static_cast<uint64_t>(weight * 1099511627776.0f + 0.5f);  // 2^40
}

// How far under the best score a word may lie and stay. Only min-p bounds it.
ONECAT_NOISE_HD float reach(const Seq& s) {
  if (shared_noise::ask_of(s).best_only) return 0.0f;
  return s.min_p >= 1.0f ? 0.0f : -logf(s.min_p) * s.temperature;
}

// Whether this path can take the sequence: greedy, or a min-p line that is not too far down.
ONECAT_NOISE_HD bool takes(const Seq& s) {
  return shared_noise::ask_of(s).best_only || (s.min_p > 0.0f && reach(s) <= kFarthest);
}

// Every word that stays scores at least this, if some word scores at least `bar`. The last term covers the rounding of
// this line and of the weights, which the filter compares.
ONECAT_NOISE_HD float low_line(float bar, const Seq& s) { return bar - reach(s) - (0.002f + 1e-6f * fabsf(bar)); }

// The min-p filter, on weights. The best word and its equals always stay.
ONECAT_NOISE_HD bool stays(const Seq& s, const Ask& a, float score, int32_t id, float best, int32_t best_id) {
  if (a.best_only) return id == best_id;
  if (score == best) return true;
  return !(s.min_p > 0.0f) || weight_of(score, best, a.inv_t) >= s.min_p;
}

// A word's drawn value: the largest over the law is a draw from it.
ONECAT_NOISE_HD float value_of(float score, float best, const Ask& a, uint32_t noise, int32_t id) {
  if (a.best_only) return 0.0f;
  return (score - best) * a.inv_t + shared_noise::gumbel(noise, static_cast<uint32_t>(id));
}

// A draft is kept with chance min(1, p / q). The products are exact enough to be the same question on every card; they
// are the same numbers there.
ONECAT_NOISE_HD bool keeps(float p_weight, uint64_t p_total, float q_weight, uint64_t q_total, double uniform) {
  const double p = static_cast<double>(mass_of(p_weight)) * static_cast<double>(q_total);
  const double q = static_cast<double>(mass_of(q_weight)) * static_cast<double>(p_total);
  return q > 0.0 && uniform * q < p;
}

ONECAT_NOISE_HD uint32_t draft_noise(const Seq& s, int32_t place) {
  return shared_noise::place_seed(s.seed ^ shared_noise::kDraftNoise, place);
}
ONECAT_NOISE_HD uint32_t model_noise(const Seq& s, int32_t place) { return shared_noise::place_seed(s.seed, place); }

}  // namespace onecat::word_lists
