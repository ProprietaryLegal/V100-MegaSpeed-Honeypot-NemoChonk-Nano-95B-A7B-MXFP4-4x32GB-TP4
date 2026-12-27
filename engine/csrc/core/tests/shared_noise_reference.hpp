// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// What the shared-noise choice must give, worked out apart from shared_noise_rule.h: FP64, sorted, no keys, no
// histograms, its own hash. The law test and the card test hold the rule and the kernels against it.
#pragma once

#include "onecat/ops_spec_decode.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace shared_noise_reference {

// -- reference ------------------------------------------------------------------------------------------------------

inline double half_to_double(uint16_t h) {
  const int e = (h >> 10) & 31, m = h & 1023;
  const double s = (h & 0x8000) ? -1.0 : 1.0;
  if (e == 31) return m ? std::numeric_limits<double>::quiet_NaN() : s * std::numeric_limits<double>::infinity();
  return e == 0 ? s * std::ldexp(m, -24) : s * std::ldexp(1024 + m, e - 25);
}

inline double value(uint16_t h) { return half_to_double(h); }
inline double value(double v) { return v; }

inline uint16_t to_half(double v) {  // nearest, ties to even; the rows here stay in the normal range or are 0
  if (v == 0.0) return 0;
  const uint16_t s = v < 0 ? 0x8000 : 0;
  int e;
  const double f = std::frexp(std::fabs(v), &e);
  int m = static_cast<int>(std::nearbyint(f * 2048.0));
  if (m == 2048) { m = 1024; ++e; }
  if (e < -13) return s;
  return static_cast<uint16_t>(s | ((e + 14) << 10) | (m - 1024));
}

struct Word {
  int id;
  double chance;
};

// Chances after the filters, by id. `nudge` moves the two real-valued limits, to tell an edge from an error.
template <class Score>
std::vector<Word> exact(const std::vector<Score>& row, const OnecatSharedNoiseSeq& s, double nudge = 0.0) {
  std::vector<std::pair<double, int>> all;
  for (size_t i = 0; i < row.size(); ++i) {
    const double v = value(row[i]);
    if (std::isfinite(v)) all.push_back({v, static_cast<int>(i)});
  }
  if (all.empty()) return {};
  std::sort(all.begin(), all.end(), [](auto& a, auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
  if (!(s.temperature > 0.0f) || s.top_k == 1) return {{all[0].second, 1.0}};
  const double best = all[0].first, t = s.temperature;
  std::vector<double> w;
  for (auto& [v, id] : all) {
    const double x = std::exp((v - best) / t);
    if (s.min_p > 0.0f && v != best && x < s.min_p * (1.0 + nudge)) break;
    w.push_back(x);
  }
  if (s.top_k > 0 && static_cast<size_t>(s.top_k) < w.size()) w.resize(s.top_k);
  double sum = 0.0;
  for (double x : w) sum += x;
  if (s.top_p > 0.0f && s.top_p < 1.0f) {
    double before = 0.0;
    size_t n = 0;
    while (n < w.size() && (n == 0 || before < s.top_p * (1.0 + nudge) * sum || all[n].first == all[n - 1].first)) before += w[n++];
    w.resize(n);
    sum = before;
  }
  std::vector<Word> out;
  for (size_t i = 0; i < w.size(); ++i) out.push_back({all[i].second, w[i] / sum});
  std::sort(out.begin(), out.end(), [](auto& a, auto& b) { return a.id < b.id; });
  return out;
}

inline OnecatSharedNoiseSeq ask(double t, double min_p, double top_p, int top_k) {
  return OnecatSharedNoiseSeq{0, static_cast<float>(t), static_cast<float>(min_p), static_cast<float>(top_p), top_k};
}

// A row with a head of likely words over a wide body, as a language model gives.
inline std::vector<uint16_t> language_row(int words, int head, double top, std::mt19937_64& rng) {
  std::normal_distribution<double> body(-1.0, 2.2);
  std::vector<uint16_t> row(words);
  for (auto& r : row) r = to_half(std::min(body(rng), top - 7.0));
  for (int i = 0; i < head; ++i) row[rng() % words] = to_half(top - 0.9 * std::log(1.0 + i) - 0.3 * std::fabs(body(rng)) / 2.2);
  return row;
}

inline uint32_t mixed(uint64_t x) {
  const uint64_t m = 0xFFFFFFFFull;
  x &= m;
  x = ((x ^ (x >> 16)) * 0x7FEB352Dull) & m;
  x = ((x ^ (x >> 15)) * 0x846CA68Bull) & m;
  return static_cast<uint32_t>(x ^ (x >> 16));
}

inline double noise(uint64_t seed, int place, int word) {
  const uint32_t s = mixed(mixed((seed & 0xFFFFFFFFull) ^ mixed((seed >> 32) ^ 0x9E3779B9ull)) ^ static_cast<uint32_t>(place));
  const uint32_t h = mixed(mixed(static_cast<uint32_t>(word) ^ s) ^ static_cast<uint32_t>(s + 0x6A09E667u));
  return -std::log(-std::log1p(-(h + 0.5) / 4294967296.0));
}

struct Choice {
  int word;
  double margin;  // to the second best
};

template <class Score>
Choice choice(const std::vector<Score>& row, const OnecatSharedNoiseSeq& s, int place) {
  double top = -INFINITY, second = -INFINITY;
  int word = 0;
  for (const Word& w : exact(row, s)) {
    const double v = std::log(w.chance) + noise(s.seed, place, w.id);
    if (v > top) { second = top; top = v; word = w.id; }
    else second = std::max(second, v);
  }
  return {word, top - second};
}

// A draft drawn from the row `theirs` with its own noise.
template <class Score>
Choice draft_choice(const std::vector<Score>& theirs, OnecatSharedNoiseSeq s, int place) {
  s.seed ^= 0xD4AF75EED0000001ull;
  return choice(theirs, s, place);
}

struct Ruling {
  int word;
  bool kept;
  double margin;  // of the closer of the two decisions, as a share or in nats
};

// The verdict on `draft` by the chances of both rows, and the word given out.
template <class Score>
Ruling ruling(const std::vector<Score>& row, const std::vector<Score>& theirs, const OnecatSharedNoiseSeq& s, int draft, int place) {
  if (!(s.temperature > 0.0f) || s.top_k == 1) {
    const Choice c = choice(row, s, place);
    return {c.word, c.word == draft, INFINITY};
  }
  const auto p = exact(row, s), q = exact(theirs, s);
  auto in = [](const std::vector<Word>& all, int id) {
    const auto at = std::lower_bound(all.begin(), all.end(), id, [](const Word& w, int i) { return w.id < i; });
    return at != all.end() && at->id == id ? at->chance : 0.0;
  };
  const uint64_t seed = s.seed ^ 0xA55E77109B3C2F1Dull;
  const uint32_t from = mixed(mixed((seed & 0xFFFFFFFFull) ^ mixed((seed >> 32) ^ 0x9E3779B9ull)) ^ static_cast<uint32_t>(place));
  const double u = (mixed(static_cast<uint32_t>(from + 0x6A09E667u)) + 0.5) / 4294967296.0;
  const double mine = in(p, draft), its = in(q, draft), edge = its > 0 ? std::fabs(mine / its - u) : INFINITY;
  if (its > 0 && u < mine / its) return {draft, true, edge};
  double top = -INFINITY, second = -INFINITY;
  int word = 0;
  for (const Word& w : p) {
    const double over = w.chance - in(q, w.id);
    if (over <= 0) continue;
    const double v = std::log(over) + noise(s.seed, place, w.id);
    if (v > top) { second = top; top = v; word = w.id; }
    else second = std::max(second, v);
  }
  return {word, false, std::min(edge, top - second)};
}

}  // namespace shared_noise_reference
