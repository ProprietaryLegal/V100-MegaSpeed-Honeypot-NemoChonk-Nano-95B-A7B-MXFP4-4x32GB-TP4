// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The law of rounds that draw from word lists, on the processor: word_list_rule.h run the way four cards run it,
// against exact chances worked out here in FP64 without lists.
//   1. The words proved cut: on rows of rough scores inside their limits, the list always holds the whole law, for
//      errors as large as the limits allow and turned against us; and the law of the list equals the reference's.
//   2. One draft on a whole vocabulary, from a drafter that names 64 words a card: the word given out against the
//      model's chances, and the share of drafts kept against 1 - distance, the most any rule can keep.
//   3. Whole rounds of 3 drafts and 4 rows by a small Markov model: the first three words given out against the exact
//      chain. The first draft is drawn in the round before, a chat starts with a draft that was not drawn, and some
//      rows overflow, so that the round is checked again by other numbers.
// No card. Exit 0: every check holds. `--break NAME` runs a build that is wrong on purpose and must exit 1.

#include "kernels/spec_decode/word_list_rule.h"
#include "tests/shared_noise_reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace onecat::word_lists;
using onecat::shared_noise::ask_of;
using onecat::shared_noise::keep_uniform;
using onecat::shared_noise::rest;
using onecat::shared_noise::share_of;
using shared_noise_reference::ask;

namespace {

std::string g_break;
uint64_t g_stream = 0;  // added to every request's seed
bool broken(const char* name) { return g_break == name; }
bool g_ok = true;

using Scores = std::vector<float>;

// -- the rule, the way the cards run it -----------------------------------------------------------------------------

struct Filtered {
  std::vector<ListWord> word;
  std::vector<float> weight;
  float best = -INFINITY;
  int32_t best_id = kNobody;
  uint64_t total = 0;
};

// What the draw and the check do with a gathered list.
Filtered filter(const std::vector<ListWord>& list, const Seq& s) {
  Filtered f;
  const Ask a = ask_of(s);
  for (const ListWord& w : list) if (better(w.score, w.id, f.best, f.best_id)) { f.best = w.score; f.best_id = w.id; }
  for (const ListWord& w : list) {
    if (stays(s, a, w.score, w.id, f.best, f.best_id)) {
      f.word.push_back(w);
      f.weight.push_back(a.best_only ? 1.0f : weight_of(w.score, f.best, a.inv_t));
    }
  }
  const size_t n = f.word.size();
  if (a.top_k) {
    std::vector<char> out(n, 0);
    for (size_t i = 0; i < n; ++i) {
      int rank = 0;
      for (size_t j = 0; j < n; ++j) rank += better(f.word[j].score, f.word[j].id, f.word[i].score, f.word[i].id);
      out[i] = rank >= s.top_k;
    }
    for (size_t i = 0; i < n; ++i) if (out[i]) f.weight[i] = 0.0f;
  }
  if (a.top_p) {
    uint64_t total = 0;
    for (float w : f.weight) total += mass_of(w);
    std::vector<char> out(n, 0);
    for (size_t i = 0; i < n; ++i) {
      uint64_t before = 0;
      for (size_t j = 0; j < n; ++j) if (f.word[j].score > f.word[i].score) before += mass_of(f.weight[j]);
      out[i] = !onecat::shared_noise::under(before, s.top_p, total);
    }
    for (size_t i = 0; i < n; ++i) if (out[i]) f.weight[i] = 0.0f;
  }
  for (float w : f.weight) f.total += mass_of(w);
  return f;
}

int32_t best_drawn(const Filtered& f, const Ask& a, uint32_t noise) {
  float top = -INFINITY;
  int32_t id = kNobody;
  for (size_t i = 0; i < f.word.size(); ++i) {
    if (!(f.weight[i] > 0.0f)) continue;
    const float v = value_of(f.word[i].score, f.best, a, noise, f.word[i].id);
    if (better(v, f.word[i].id, top, id)) { top = v; id = f.word[i].id; }
  }
  return id;
}

Law draw(const Filtered& f, const Seq& s, int place) {
  Law law{};
  law.head = {f.total, static_cast<int32_t>(f.word.size()), 0, place, 0};
  for (size_t i = 0; i < f.word.size(); ++i) law.word[i] = {f.weight[i], f.word[i].id};
  const uint32_t noise = broken("draft_has_models_noise") ? model_noise(s, place) : draft_noise(s, place);
  law.head.drawn = best_drawn(f, ask_of(s), noise);
  return law;
}

Law law_of_one(int32_t id, int place) {
  Law law{};
  law.head = {mass_of(1.0f), 1, id, place, 0};
  law.word[0] = {1.0f, id};
  return law;
}

struct Verdict {
  int32_t word;
  bool kept;
};

Verdict check(const Filtered& p, const Seq& s, const Law* q, int32_t draft, int place) {
  const Ask a = ask_of(s);
  if (p.best_id == kNobody) return {-kUndecided, false};
  const uint32_t noise = broken("rest_has_drafts_noise") ? draft_noise(s, place) : model_noise(s, place);
  if (q == nullptr || a.best_only) {
    const int32_t id = best_drawn(p, a, noise);
    return {id, id == draft};
  }
  if (q->head.drawn != draft || (q->head.place != place && !broken("one_place"))) return {-kWrongLaw, false};
  std::vector<float> other(p.word.size(), 0.0f);
  float p_draft = 0.0f, q_draft = 0.0f;
  for (int32_t i = 0; i < q->head.words; ++i) {
    if (q->word[i].id == draft) q_draft = q->word[i].weight;
    for (size_t j = 0; j < p.word.size(); ++j) if (p.word[j].id == q->word[i].id) other[j] = q->word[i].weight;
  }
  for (size_t j = 0; j < p.word.size(); ++j) if (p.word[j].id == draft) p_draft = p.weight[j];
  const double u = broken("keep_all_likely") ? 0.5 : keep_uniform(s.seed, place);
  if (keeps(p_draft, p.total, q_draft, q->head.total, u)) return {draft, true};
  const float p_share = share_of(p.total), q_share = share_of(q->head.total);
  float top = -INFINITY;
  int32_t id = kNobody;
  for (size_t j = 0; j < p.word.size(); ++j) {
    if (!(p.weight[j] > 0.0f)) continue;
    const float theirs = broken("rest_is_all_of_p") ? 0.0f : other[j] * q_share;
    const float v = rest(p.weight[j] * p_share, theirs) + onecat::shared_noise::gumbel(noise, static_cast<uint32_t>(p.word[j].id));
    if (better(v, p.word[j].id, top, id)) { top = v; id = p.word[j].id; }
  }
  return {id, false};
}

// The model's list from rough scores and their limits, in the order the cards work: the best lower limit, the line, the
// exact scores of what reaches it.
std::vector<ListWord> proved_list(const Scores& exact, const Scores& rough, const Scores& limit, const Seq& s) {
  float bar = -INFINITY;
  for (size_t w = 0; w < rough.size(); ++w) bar = std::max(bar, broken("bar_is_rough_best") ? rough[w] + limit[w] : rough[w] - limit[w]);
  const float line = low_line(bar, s);
  std::vector<ListWord> list;
  for (size_t w = 0; w < rough.size(); ++w) {
    if (!(rough[w] + (broken("limit_forgotten") ? 0.0f : limit[w]) >= line)) continue;
    if (exact[w] >= line) list.push_back({exact[w], static_cast<int32_t>(w)});
  }
  return list;
}

// The drafter's list: its best `per` words a card by rough scores, with exact scores.
std::vector<ListWord> named_list(const Scores& exact, const Scores& rough, int per) {
  const int each = static_cast<int>(rough.size()) / kCards;
  std::vector<ListWord> list;
  for (int c = 0; c < kCards; ++c) {
    std::vector<int> at(each);
    for (int i = 0; i < each; ++i) at[i] = c * each + i;
    const int n = std::min(per, each);
    std::partial_sort(at.begin(), at.begin() + n, at.end(), [&](int a, int b) { return better(rough[a], a, rough[b], b); });
    for (int i = 0; i < n; ++i) list.push_back({exact[at[i]], at[i]});
  }
  return list;
}

// -- reference ------------------------------------------------------------------------------------------------------

// Chances after the filters, in FP64, sorted; no lists, no limits.
std::vector<double> chances(const Scores& row, const Seq& s, double nudge = 0.0) {
  std::vector<int> at(row.size());
  for (size_t i = 0; i < at.size(); ++i) at[i] = static_cast<int>(i);
  std::sort(at.begin(), at.end(), [&](int a, int b) { return row[a] != row[b] ? row[a] > row[b] : a < b; });
  std::vector<double> out(row.size(), 0.0);
  if (!(s.temperature > 0.0f) || s.top_k == 1) { out[at[0]] = 1.0; return out; }
  const double best = row[at[0]], t = s.temperature;
  std::vector<double> w;
  for (int i : at) {
    const double x = std::exp((row[i] - best) / t);
    if (s.min_p > 0.0f && row[i] != best && x < s.min_p * (1.0 + nudge)) break;
    w.push_back(x);
  }
  if (s.top_k > 0 && static_cast<size_t>(s.top_k) < w.size()) w.resize(s.top_k);
  double sum = 0.0;
  for (double x : w) sum += x;
  if (s.top_p > 0.0f && s.top_p < 1.0f) {
    double before = 0.0;
    size_t n = 0;
    while (n < w.size() && (n == 0 || before < s.top_p * (1.0 + nudge) * sum || row[at[n]] == row[at[n - 1]])) before += w[n++];
    w.resize(n);
    sum = before;
  }
  for (size_t i = 0; i < w.size(); ++i) out[at[i]] = w[i] / sum;
  return out;
}

double most_kept(const std::vector<double>& p, const std::vector<double>& q) {
  double sum = 0;
  for (size_t i = 0; i < p.size(); ++i) sum += std::min(p[i], q[i]);
  return sum;
}

// -- statistics -----------------------------------------------------------------------------------------------------

double chi_tail(double x, double df) {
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

void report(const char* name, const std::vector<double>& chance, const std::vector<long>& seen, long n) {
  double chi = 0, rest_e = 0, rest_o = 0;
  int boxes = 0;
  bool impossible = false;
  auto add = [&](double e, double o) { chi += (o - e) * (o - e) / e; ++boxes; };
  for (size_t i = 0; i < chance.size(); ++i) {
    const double e = chance[i] * n;
    if (chance[i] == 0.0 && seen[i] != 0) impossible = true;
    if (e >= 50) add(e, seen[i]);
    else { rest_e += e; rest_o += seen[i]; }
  }
  if (rest_e >= 50) add(rest_e, rest_o);
  const double p = impossible ? 0.0 : boxes > 1 ? chi_tail(chi, boxes - 1) : 1.0;
  const bool ok = p > 1e-4;
  g_ok &= ok;
  std::printf("%-58s %8ld draws %5d boxes  p=%-10.3g  %s\n", name, n, boxes, p, ok ? "holds" : "FAILS");
}

void report_kept(long n, long kept, double most) {
  const double seen = static_cast<double>(kept) / n, error = std::sqrt(most * (1 - most) / n);
  const bool ok = std::fabs(seen - most) <= 4 * error + 1e-9;
  g_ok &= ok;
  std::printf("%-58s %8ld drafts, %.5f kept, at most %.5f can be, %.2f standard errors  %s\n", "", n, seen, most,
              error > 0 ? (seen - most) / error : 0.0, ok ? "holds" : "FAILS");
}

// -- checks ---------------------------------------------------------------------------------------------------------

Scores language_row(int words, int head, double top, std::mt19937_64& rng, double grain) {
  std::normal_distribution<double> body(-1.0, 2.2);
  Scores row(words);
  for (auto& r : row) r = static_cast<float>(std::min(body(rng), top - 7.0));
  for (int i = 0; i < head; ++i) row[rng() % words] = static_cast<float>(top - 0.9 * std::log(1.0 + i) - 0.14 * std::fabs(body(rng)));
  if (grain > 0) for (auto& r : row) r = static_cast<float>(std::nearbyint(r / grain) * grain);
  return row;
}

void check_lists() {
  std::mt19937_64 rng(7);
  std::uniform_real_distribution<double> unit(-1, 1);
  const Seq asks[] = {ask(1, .005, 1, -1), ask(.7, .02, .9, 40), ask(1.4, .01, .95, 300), ask(2, .3, .5, 7), ask(0, .1, .5, 3),
                      ask(1, .1, .8, 1),   ask(1.5, 1.5, 1, -1), ask(1, .02, 1, 5),       ask(.2, .001, .99, -1)};
  long rows = 0, wrong = 0, edges = 0, lost = 0;
  double held = 0;
  for (int turn = 0; turn < 600; ++turn) {
    const int words = turn % 60 == 0 ? 262144 : 4096;
    const Scores exact = language_row(words, words / 64, 6.0 + turn % 20, rng, turn % 2 ? 0.25 : 0.0);  // coarse: equal scores
    Scores limit(words), rough(words);
    const float best = *std::max_element(exact.begin(), exact.end());
    for (int w = 0; w < words; ++w) {
      limit[w] = static_cast<float>(0.2 + 1.2 * std::fabs(unit(rng)));
      // Errors as large as the limits allow: good words read low and poor ones high, or at random.
      const double e = turn % 3 == 0 ? (exact[w] > best - 3 ? -1.0 : 1.0) : turn % 3 == 1 ? unit(rng) : (unit(rng) > 0 ? 1.0 : -1.0);
      rough[w] = static_cast<float>(exact[w] + 0.999 * e * limit[w]);
    }
    for (const Seq& s : asks) {
      const auto list = proved_list(exact, rough, limit, s);
      const Filtered f = filter(list, s);
      held += list.size();
      ++rows;
      auto same = [&](double nudge) {
        const auto want = chances(exact, s, nudge);
        size_t left = 0;
        for (double c : want) left += c > 0;
        for (size_t i = 0; i < f.word.size(); ++i) {
          const double mine = f.total ? static_cast<double>(mass_of(f.weight[i])) / f.total : 0.0, its = want[f.word[i].id];
          if ((mine > 0) != (its > 0) || std::fabs(mine - its) > 2e-6) return false;
          left -= mine > 0;
        }
        return left == 0;
      };
      if (same(0)) continue;
      if (same(1e-6) || same(-1e-6)) ++edges; else ++wrong;
    }
  }
  const bool ok = wrong == 0 && lost == 0 && edges * 200 <= rows && rows > 5000;
  g_ok &= ok;
  std::printf("laws of proved lists: %ld rows, %.0f words a list, %ld within 1e-6 of a limit, %ld wrong  %s\n", rows, held / rows, edges, wrong,
              ok ? "holds" : "FAILS");
}

void check_draft(const char* name, int words, const Seq& s, double off, int per, long n) {
  std::mt19937_64 rng(11), other(12);
  const Scores model = language_row(words, words / 64, 17.0, rng, 0.0);
  std::normal_distribution<double> g(0, off), rough_error(0, 1.0);
  Scores drafter = model, named = model;
  for (auto& v : drafter) v = static_cast<float>(v + g(other));
  for (size_t i = 0; i < named.size(); ++i) named[i] = static_cast<float>(drafter[i] + rough_error(other));
  const auto q_list = named_list(drafter, named, per);
  const Filtered p = filter([&] { std::vector<ListWord> all; for (int w = 0; w < words; ++w) all.push_back({model[w], w}); return all; }(), s);
  const Filtered q = filter(q_list, s);
  Scores left(words, -1e9f);
  for (const ListWord& w : q_list) left[w.id] = w.score;
  const auto chance = chances(model, s), theirs = chances(left, s);
  std::vector<long> seen(words, 0);
  long kept = 0;
  for (long i = 0; i < n; ++i) {
    Seq mine = s;
    mine.seed = g_stream + 0x1234567890ull + i / 1000;
    const int place = static_cast<int>(i % 1000);
    const Law law = draw(q, mine, place);
    const Verdict v = check(p, mine, &law, law.head.drawn, place);
    if (v.word < 0) { std::printf("%s: no verdict\n", name); g_ok = false; return; }
    ++seen[v.word];
    kept += v.kept;
  }
  report(name, chance, seen, n);
  report_kept(n, kept, most_kept(chance, theirs));
}

struct Chain {
  std::vector<Scores> rows;
  std::vector<std::vector<double>> chance;
};

// Rounds of K drafts as the engine makes them. `overflow`: rows that stand on these words have lists cut short.
void check_rounds(const char* name, const Seq& s, long n, bool overflow, int per) {
  constexpr int W = 16, K = 3;
  std::mt19937_64 rng(23);
  std::normal_distribution<double> g(0, 1.4), off(0, 0.6), rough_error(0, 0.8);
  std::vector<Scores> m(W, Scores(W)), d = m, r = m;
  for (int i = 0; i < W; ++i) for (int j = 0; j < W; ++j) {
    m[i][j] = static_cast<float>(g(rng));
    d[i][j] = static_cast<float>(m[i][j] + off(rng));
    r[i][j] = static_cast<float>(d[i][j] + rough_error(rng));
  }
  std::vector<std::vector<double>> chance;
  std::vector<Filtered> p, q;
  std::vector<double> most;  // the largest share of drafts that can be kept behind each word
  for (int i = 0; i < W; ++i) {
    chance.push_back(chances(m[i], s));
    std::vector<ListWord> all;
    for (int j = 0; j < W; ++j) all.push_back({m[i][j], j});
    p.push_back(filter(all, s));
    q.push_back(filter(named_list(d[i], r[i], per), s));
    Scores left(W, -1e9f);
    for (const ListWord& w : named_list(d[i], r[i], per)) left[w.id] = w.score;
    most.push_back(most_kept(chance[i], chances(left, s)));
  }
  std::vector<double> want(W * W * W);
  for (int a = 0; a < W; ++a) for (int b = 0; b < W; ++b) for (int c = 0; c < W; ++c) want[(a * W + b) * W + c] = chance[0][a] * chance[a][b] * chance[b][c];
  auto cut_short = [&](int word) { return overflow && word % 5 == 2; };
  std::vector<long> seen(W * W * W, 0);
  std::mt19937_64 again(77 + g_stream);  // the other way's own noise
  long rounds = 0, kept = 0, redone = 0;
  double could = 0, spread = 0;
  for (long i = 0; i < n; ++i) {
    Seq mine = s;
    mine.seed = g_stream + static_cast<uint64_t>(i);
    std::vector<int> out;
    int last = 0, base = 40 + static_cast<int>(i % 5);
    while (out.size() < 3) {
      int in[K + 1] = {last};
      Law law[K];
      for (int k = 0; k < K; ++k) {
        law[k] = draw(q[in[k]], mine, base + k + 1);
        if (broken("law_of_one_word")) law[k] = law_of_one(law[k].head.drawn, base + k + 1);
        in[k + 1] = law[k].head.drawn;
      }
      Verdict v[K + 1];
      bool undecided = false;
      int end = K;
      for (int j = K; j >= 0; --j) {
        const int place = broken("one_place") ? base + 1 : base + j + 1;
        v[j] = check(p[in[j]], mine, j < K ? &law[j] : nullptr, j < K ? in[j + 1] : -9, place);
        if (v[j].word < 0) { std::printf("%s: no verdict\n", name); g_ok = false; return; }
        if (j < K && !v[j].kept) end = j;
      }
      // An overflow is asked of every row, not of the ones up to the end alone.
      for (int j = 0; j <= (broken("overflow_up_to_the_end") ? end : K); ++j) undecided |= cut_short(in[j]);
      if (undecided) {  // the host's check: the same rule, numbers of its own
        ++redone;
        Seq fresh = s;
        fresh.seed = again();
        for (int j = 0; j <= K; ++j) {
          v[j] = check(p[in[j]], fresh, j < K ? &law[j] : nullptr, j < K ? in[j + 1] : -9, base + j + 1);
        }
        end = K;
        for (int j = K - 1; j >= 0; --j) if (!v[j].kept) end = j;
      }
      for (int j = 0; j <= end; ++j) out.push_back(broken("draft_out") && j < K ? in[j + 1] : v[j].word);
      ++rounds;
      kept += end;
      for (int j = 0; j <= std::min(end, K - 1); ++j) {
        const double c = most[in[j]];
        could += c;
        spread += c * (1 - c);
      }
      base += end + 1;
      last = out.back();
    }
    ++seen[(out[0] * W + out[1]) * W + out[2]];
  }
  report(name, want, seen, n);
  // Every draft that was judged had the best chance its drafter allows. Written before the count: within 5 standard errors.
  const double off_by = (kept - could) / std::sqrt(spread);
  const bool full = std::fabs(off_by) <= 5;
  g_ok &= full;
  std::printf("%-58s %.3f of 3 drafts kept a round, %.3f can be, %+.2f standard errors  %s; %.1f %% of the rounds checked again\n", "",
              static_cast<double>(kept) / rounds, could / rounds, off_by, full ? "holds" : "FAILS", 100.0 * redone / rounds);
  if (overflow && redone == 0) g_ok = false;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "--break") g_break = argv[2];
  if (argc == 3 && std::string(argv[1]) == "--stream") g_stream = std::stoull(argv[2]) << 40;  // the same laws, other seeds
  check_lists();
  check_draft("draft: T 1, min_p .005", 262144, ask(1, .005, 1, -1), 0.4, kFinalists, 300000);
  check_draft("draft: T .7, min_p .02, top_k 40, top_p .9", 262144, ask(.7, .02, .9, 40), 0.4, kFinalists, 300000);
  check_draft("draft: only 2 words a card named", 262144, ask(1, .005, 1, -1), 0.4, 2, 300000);
  check_draft("draft: drafter 0.02 away", 262144, ask(1, .005, 1, -1), 0.02, kFinalists, 300000);
  check_rounds("rounds: T 1, min_p .005", ask(1, .005, 1, -1), 1000000, false, 4);
  check_rounds("rounds: T .7, min_p .02, top_k 8, top_p .9", ask(.7, .02, .9, 8), 1000000, false, 4);
  check_rounds("rounds: 1 word a card named", ask(1, .005, 1, -1), 1000000, false, 1);
  check_rounds("rounds with overflows: T 1, min_p .005", ask(1, .005, 1, -1), 1000000, true, 4);
  std::puts(g_ok ? "LAW HOLDS" : "LAW FAILS");
  return g_ok ? 0 : 1;
}
