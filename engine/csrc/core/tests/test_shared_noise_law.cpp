// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The law of the shared-noise choice, on the processor: shared_noise_rule.h run the way four cards run it, against
// exact chances from a separate computation here (FP64, sorted, no keys and no histograms).
//   1. The words the filters leave: equal to the reference's on random rows full of equal scores.
//   2. One row: draws against the exact chances, chi-square.
//   3. Whole rounds of 3 drafts by another model: the first three words given out against the exact chain.
//      The same with drafts that have noise of their own and are checked by their chances; there also one draft on a
//      whole vocabulary, and the share of drafts kept against 1 - distance of the two laws, the most any rule can keep.
//   4. Seeds next to each other (the choices of one request) draw independently.
// No card. Exit 0: every check holds. `--break NAME` runs a build that is wrong on purpose and must exit 1.

#include "kernels/spec_decode/shared_noise_rule.h"
#include "tests/shared_noise_reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace onecat::shared_noise;
using namespace shared_noise_reference;

namespace {

constexpr int kCards = 4;
std::string g_break;
bool broken(const char* name) { return g_break == name; }

// -- the rule, the way the cards run it -----------------------------------------------------------------------------

struct Left {
  int key, word;
};
struct Row {
  Cut cut[kCards];
  Ask ask;
  std::vector<Left> left[kCards];
};

Row cut_row(const std::vector<uint16_t>& row, const Seq& s) {
  const int each = static_cast<int>(row.size()) / kCards;
  Row r;
  r.ask = ask_of(s);
  int peak[kCards], best = kNoKey;
  for (int c = 0; c < kCards; ++c) {
    peak[c] = kNoKey;
    for (int w = 0; w < each; ++w) peak[c] = std::max(peak[c], score_key(row[c * each + w]));
    best = std::max(best, peak[c]);
  }
  for (int c = 0; c < kCards; ++c) r.cut[c] = first_cut(broken("own_peak") ? peak[c] : best, s);
  std::vector<Box> wide(kBoxes), narrow(kBoxes);
  for (int pass = 0; pass < 3; ++pass) {
    std::vector<Box> sum(kBoxes, Box{0, 0});
    std::vector<std::vector<uint32_t>> lower(kCards, std::vector<uint32_t>(kBoxes, 0));
    for (int c = 0; c < kCards; ++c) {
      const Cut& k = r.cut[c];
      if (k.step == kDone) continue;
      for (int w = 0; w < each; ++w) {
        const int key = score_key(row[c * each + w]);
        if (key < k.key) continue;
        const int high = wide_box(k.best, key);
        if (k.step != kWide && high != k.box) continue;
        const int b = k.step == kWide ? high : narrow_box(k.best, key);
        sum[b].count += 1;
        sum[b].mass += mass(key, key_value(k.best), r.ask.inv_t);
        for (int d = c + 1; d < kCards; ++d) lower[d][b] += 1;
      }
    }
    (pass == 0 ? wide : narrow) = sum;
    for (int c = 0; c < kCards; ++c) next_cut(r.cut[c], s, wide.data(), narrow.data(), lower[c].data());
  }
  for (int c = 0; c < kCards; ++c) {
    int last = kAll;
    if (r.cut[c].keep_here != kAll) {
      last = -1;
      for (int w = 0, n = 0; w < each && n < r.cut[c].keep_here; ++w) if (score_key(row[c * each + w]) == r.cut[c].key) { last = w; ++n; }
    }
    for (int w = 0; w < each; ++w) {
      const int key = score_key(row[c * each + w]);
      if (stays(r.cut[c], key, w, last)) r.left[c].push_back({key, (broken("card_ids") ? 0 : c * each) + w});
    }
  }
  return r;
}

int choose(const Row& r, uint64_t seed, int place, int each) {
  const uint32_t p = place_seed(seed, place);
  float top = -INFINITY;
  int id = 0x7fffffff;
  for (int c = 0; c < kCards; ++c) {
    for (const Left& l : r.left[c]) {
      const float v = drawn(r.cut[c], r.ask, p, l.key, static_cast<uint32_t>(l.word));
      const int word = broken("card_ids") ? c * each + l.word : l.word;
      if (v > top || (v == top && word < id)) { top = v; id = word; }
    }
  }
  return id == 0x7fffffff ? 0 : id;
}

int drafted(const Row& q, uint64_t seed, int place, int each) {
  return choose(q, broken("draft_has_models_noise") ? seed : seed ^ kDraftNoise, place, each);
}

uint64_t total_of(const Row& r) {
  uint64_t sum = 0;
  for (int c = 0; c < kCards; ++c) {
    if (broken("own_total") && c > 0) break;
    for (const Left& l : r.left[c]) sum += mass(l.key, key_value(r.cut[c].best), r.ask.inv_t);
  }
  return sum;
}

int key_of(const Row& r, int word) {
  for (int c = 0; c < kCards; ++c) for (const Left& l : r.left[c]) if (l.word == word) return l.key;
  return kNoKey;
}

struct Checked {
  bool kept;
  int word;
};

// The verdict on `draft`, drawn from q, by the model's row p. The totals are the rows' own and are worked out once.
Checked check(const Row& p, const Row& q, uint64_t p_total, uint64_t q_total, int draft, uint64_t seed, int place, int each) {
  if (p.ask.best_only) {
    const int word = choose(p, seed, place, each);
    return {word == draft, word};
  }
  const Chances c{p_total, q_total, key_of(p, draft), key_of(q, draft)};
  const float inv_t = p.ask.inv_t;
  const double u = broken("keep_all_likely") ? 0.5 : keep_uniform(seed, place);
  if (keeps(c, p.cut[0].best, q.cut[0].best, inv_t, u)) return {true, draft};
  if (broken("model_again")) return {false, choose(p, seed, place, each)};
  const uint32_t noise = place_seed(broken("rest_has_drafts_noise") ? seed ^ kDraftNoise : seed, place);
  const float p_share = share_of(p_total), q_share = share_of(q_total);
  std::vector<int> q_key(each * kCards, kNoKey);
  for (int k = 0; k < kCards; ++k) for (const Left& l : q.left[k]) q_key[l.word] = l.key;
  float top = -INFINITY;
  int id = 0x7fffffff;
  for (int k = 0; k < kCards; ++k) for (const Left& l : p.left[k]) {
    const int other = q_key[l.word];
    const float mine = weight(l.key, key_value(p.cut[k].best), inv_t) * p_share;
    const float theirs = other == kNoKey ? 0.0f : weight(other, key_value(q.cut[k].best), inv_t) * q_share;
    const float v = rest(mine, theirs) + gumbel(noise, static_cast<uint32_t>(l.word));
    if (v > top || (v == top && l.word < id)) { top = v; id = l.word; }
  }
  return {false, id == 0x7fffffff ? 0 : id};
}

// -- statistics -----------------------------------------------------------------------------------------------------

double chi_tail(double x, double df) {  // upper tail, regularised incomplete gamma
  const double a = df / 2, z = x / 2;
  if (z <= 0) return 1.0;
  const double front = std::exp(-z + a * std::log(z) - std::lgamma(a));
  if (z < a + 1) {
    double sum = 1 / a, term = sum;
    for (int n = 1; n < 100000 && term > sum * 1e-16; ++n) sum += term *= z / (a + n);
    return std::max(0.0, 1.0 - sum * front);
  }
  double b = z + 1 - a, c = 1e300, d = 1 / b, h = d;
  for (int i = 1; i < 100000; ++i) {
    const double an = -i * (i - a);
    b += 2;
    d = 1 / (an * d + b);
    c = b + an / c;
    const double del = d * c;
    h *= del;
    if (std::fabs(del - 1) < 1e-15) break;
  }
  return front * h;
}

struct Verdict {
  double p, worst_z, distance;
  int boxes;
};

Verdict judge(const std::vector<double>& chance, const std::vector<long>& seen, long n) {
  double chi = 0, rest_e = 0, rest_o = 0, z = 0, tv = 0;
  int boxes = 0;
  auto add = [&](double e, double o) {
    chi += (o - e) * (o - e) / e;
    if (e < n) z = std::max(z, std::fabs(o - e) / std::sqrt(e * (1 - e / n)));
    tv += std::fabs(o - e) / n / 2;
    ++boxes;
  };
  for (size_t i = 0; i < chance.size(); ++i) {
    const double e = chance[i] * n;
    if (chance[i] == 0.0 && seen[i] != 0) return {0.0, INFINITY, 1.0, boxes};  // an impossible word came out
    if (e >= 50) add(e, seen[i]);
    else { rest_e += e; rest_o += seen[i]; }
  }
  if (rest_e >= 50) add(rest_e, rest_o);
  return {boxes > 1 ? chi_tail(chi, boxes - 1) : 1.0, z, tv, boxes};
}

bool g_ok = true;
void report(const char* name, long n, const Verdict& v) {
  const bool ok = v.p > 1e-4;
  g_ok &= ok;
  std::printf("%-44s %8ld draws %5d boxes  p=%-10.3g worst z=%-6.2f distance=%.5f  %s\n", name, n, v.boxes, v.p, v.worst_z,
              v.distance, ok ? "holds" : "FAILS");
}

// -- checks ---------------------------------------------------------------------------------------------------------

void check_words() {
  std::mt19937_64 rng(7);
  const Seq asks[] = {ask(1, .005, 1, -1), ask(.7, .02, .9, 40), ask(1, 0, .9, -1), ask(1.3, 0, 1, 5), ask(.6, 0, .95, 300),
                      ask(2, .3, .5, 7),   ask(1, 0, 1, -1),     ask(0, .1, .5, 3), ask(1, .1, .8, 1), ask(.01, 0, .999, 0),
                      ask(1, 0, .3, 2000), ask(1.5, 1.5, 1, -1)};
  long rows = 0, edges = 0, wrong = 0;
  for (int turn = 0; turn < 400; ++turn) {
    const int words = turn % 40 == 0 ? 262144 : 512;
    std::normal_distribution<double> g(turn % 3 == 0 ? -9 : 3, 1 + turn % 5);
    std::vector<uint16_t> row(words);
    const double grain = turn % 2 ? 0.25 : 1.0 / 64;  // coarse: many equal scores
    for (auto& r : row) r = to_half(std::nearbyint(g(rng) / grain) * grain);
    if (turn % 7 == 0) for (int i = 0; i < words / 8; ++i) row[rng() % words] = i % 2 ? 0xFC00 : 0x7E00;  // -inf, NaN
    if (turn % 50 == 49) std::fill(row.begin(), row.begin() + words / 4, uint16_t{0xFC00});              // a card with none
    for (const Seq& s : asks) {
      const Row r = cut_row(row, s);
      std::vector<int> got;
      for (int c = 0; c < kCards; ++c) for (const Left& l : r.left[c]) got.push_back(l.word);
      if (r.ask.best_only && !got.empty()) got.erase(got.begin() + 1, got.end());  // equal bests: the draw takes the lowest id
      auto same = [&](double nudge) {
        const auto want = exact(row, s, nudge);
        return want.size() == got.size() && std::equal(got.begin(), got.end(), want.begin(), [](int a, const Word& b) { return a == b.id; });
      };
      ++rows;
      if (same(0)) continue;
      if (same(1e-6) || same(-1e-6)) ++edges; else ++wrong;
    }
  }
  const bool ok = wrong == 0 && edges * 1000 <= rows;
  g_ok &= ok;
  std::printf("words left by the filters: %ld rows, %ld within 1e-6 of a limit, %ld wrong  %s\n", rows, edges, wrong, ok ? "holds" : "FAILS");
}

void check_row(const char* name, int words, const Seq& s, long n) {
  std::mt19937_64 rng(11);
  const auto row = language_row(words, words / 64, 17.0, rng);
  const Row r = cut_row(row, s);
  std::vector<double> chance(words, 0.0);
  for (const Word& w : exact(row, s)) chance[w.id] = w.chance;
  std::vector<long> seen(words, 0);
  for (long i = 0; i < n; ++i) ++seen[choose(r, 0x1234567890ull + i / 1000, static_cast<int>(i % 1000), words / kCards)];
  report(name, n, judge(chance, seen, n));
}

void report_kept(const char* name, long n, long kept, double most) {
  const double seen = static_cast<double>(kept) / n, error = std::sqrt(most * (1 - most) / n);
  const bool ok = std::fabs(seen - most) <= 4 * error + 1e-9;
  g_ok &= ok;
  std::printf("%-44s %8ld drafts, %.5f kept, at most %.5f can be, %.2f standard errors  %s\n", name, n, seen, most,
              error > 0 ? (seen - most) / error : 0.0, ok ? "holds" : "FAILS");
}

double most_kept(const std::vector<double>& p, const std::vector<double>& q) {
  double sum = 0;
  for (size_t i = 0; i < p.size(); ++i) sum += std::min(p[i], q[i]);
  return sum;
}

// One draft on a whole vocabulary, drawn by a drafter that is `off` nats away on every word.
void check_checked_row(const char* name, int words, const Seq& s, double off, long n) {
  std::mt19937_64 rng(11), other(12);
  const auto row = language_row(words, words / 64, 17.0, rng);
  std::normal_distribution<double> g(0, off);
  auto near = row;
  for (auto& h : near) h = to_half(half_to_double(h) + g(other));
  const Row p = cut_row(row, s), q = cut_row(near, s);
  std::vector<double> chance(words, 0.0), theirs(words, 0.0);
  for (const Word& w : exact(row, s)) chance[w.id] = w.chance;
  for (const Word& w : exact(near, s)) theirs[w.id] = w.chance;
  const uint64_t p_total = total_of(p), q_total = total_of(q);
  std::vector<long> seen(words, 0);
  long kept = 0;
  for (long i = 0; i < n; ++i) {
    const uint64_t seed = 0x1234567890ull + i / 1000;
    const int place = static_cast<int>(i % 1000), draft = drafted(q, seed, place, words / kCards);
    const Checked c = check(p, q, p_total, q_total, draft, seed, place, words / kCards);
    ++seen[c.word];
    kept += c.kept;
  }
  report(name, n, judge(chance, seen, n));
  report_kept("", n, kept, most_kept(chance, theirs));
}

struct Chain {
  int words;
  std::vector<std::vector<uint16_t>> rows;
  std::vector<Row> cut;
  std::vector<std::vector<double>> chance;
};

Chain chain(const std::vector<std::vector<double>>& scores, const Seq& s) {
  Chain c{static_cast<int>(scores.size()), {}, {}, {}};
  for (const auto& v : scores) {
    std::vector<uint16_t> row;
    for (double x : v) row.push_back(to_half(x));
    c.cut.push_back(cut_row(row, s));
    std::vector<double> p(c.words, 0.0);
    for (const Word& w : exact(row, s)) p[w.id] = w.chance;
    c.chance.push_back(p);
    c.rows.push_back(row);
  }
  return c;
}

void check_rounds(const char* name, const Seq& s, long n, bool checked = false) {
  constexpr int W = 16, K = 3;
  std::mt19937_64 rng(23);
  std::normal_distribution<double> g(0, 1.4), off(0, 0.6);
  std::vector<std::vector<double>> m(W, std::vector<double>(W)), d = m;
  for (int i = 0; i < W; ++i) for (int j = 0; j < W; ++j) d[i][j] = (m[i][j] = g(rng)) + off(rng);
  const Chain model = chain(m, s), drafter = chain(d, s);
  std::vector<double> chance(W * W * W);
  for (int a = 0; a < W; ++a) for (int b = 0; b < W; ++b) for (int c = 0; c < W; ++c)
    chance[(a * W + b) * W + c] = model.chance[0][a] * model.chance[a][b] * model.chance[b][c];
  std::vector<long> seen(W * W * W, 0);
  std::vector<uint64_t> p_total, q_total;
  for (int i = 0; i < W; ++i) { p_total.push_back(total_of(model.cut[i])); q_total.push_back(total_of(drafter.cut[i])); }
  long rounds = 0, kept = 0;
  for (long i = 0; i < n; ++i) {
    std::vector<int> out;
    int last = 0, base = 40 + static_cast<int>(i % 5);  // position of the last word given out
    while (out.size() < 3) {
      int in[K + 1] = {last};
      // Draft step q stands at position base + q - 1 and chooses two places on; row j stands at base + j and chooses the next.
      for (int q = 0; q < K; ++q) in[q + 1] = (checked ? drafted : choose)(drafter.cut[in[q]], i, (base + q - 1) + 2, W / kCards);
      int j = 0;
      for (;; ++j) {
        const int from = in[j], place = broken("one_place") ? base + 1 : (base + j) + 1;
        int word = checked && j < K ? check(model.cut[from], drafter.cut[from], p_total[from], q_total[from], in[j + 1], i, place, W / kCards).word
                                    : choose(model.cut[from], i, place, W / kCards);
        if (broken("draft_out") && j < K) word = in[j + 1];
        out.push_back(word);
        if (j == K || word != in[j + 1]) break;
      }
      ++rounds;
      kept += j;
      base += j + 1;
      last = out.back();
    }
    ++seen[(out[0] * W + out[1]) * W + out[2]];
  }
  report(name, n, judge(chance, seen, n));
  std::printf("%-44s %.3f of 3 drafts kept a round\n", "", static_cast<double>(kept) / rounds);
}

void check_seeds(long n) {
  constexpr int W = 16;
  std::mt19937_64 rng(31);
  const Seq s = ask(1, .005, 1, -1);
  std::normal_distribution<double> g(0, 1.0);
  std::vector<uint16_t> row(W);
  for (auto& r : row) r = to_half(g(rng));
  const Row r = cut_row(row, s);
  std::vector<double> one(W, 0.0), chance(W * W);
  for (const Word& w : exact(row, s)) one[w.id] = w.chance;
  for (int a = 0; a < W; ++a) for (int b = 0; b < W; ++b) chance[a * W + b] = one[a] * one[b];
  std::vector<long> seen(W * W, 0);
  for (long i = 0; i < n; ++i) ++seen[choose(r, 2 * i, 9, W / kCards) * W + choose(r, 2 * i + 1, 9, W / kCards)];
  report("seeds next to each other, pairs", n, judge(chance, seen, n));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "--break") g_break = argv[2];
  check_words();
  check_row("default: T 1, min_p .005", 262144, ask(1, .005, 1, -1), 1000000);
  check_row("harder: T .7, min_p .02, top_k 40, top_p .9", 262144, ask(.7, .02, .9, 40), 1000000);
  check_row("no filter: T 1.3, 2,048 words", 2048, ask(1.3, 0, 1, -1), 200000);
  check_rounds("rounds: T 1, min_p .005", ask(1, .005, 1, -1), 1000000);
  check_rounds("rounds: T .7, min_p .02, top_k 8, top_p .9", ask(.7, .02, .9, 8), 1000000);
  check_checked_row("checked: T 1, min_p .005", 262144, ask(1, .005, 1, -1), 0.4, 300000);
  check_checked_row("checked: T .7, min_p .02, top_k 40, top_p .9", 262144, ask(.7, .02, .9, 40), 0.4, 300000);
  check_checked_row("checked: T 1.3, no filter, 2,048 words", 2048, ask(1.3, 0, 1, -1), 0.8, 200000);
  check_checked_row("checked: drafter 0.02 away", 262144, ask(1, .005, 1, -1), 0.02, 300000);
  check_rounds("checked rounds: T 1, min_p .005", ask(1, .005, 1, -1), 1000000, true);
  check_rounds("checked rounds: T .7, min_p .02, top_k 8, top_p .9", ask(.7, .02, .9, 8), 1000000, true);
  check_seeds(1000000);
  std::puts(g_ok ? "LAW HOLDS" : "LAW FAILS");
  return g_ok ? 0 : 1;
}
