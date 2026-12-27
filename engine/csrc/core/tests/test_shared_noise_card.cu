// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The shared-noise kernels against the FP64 reference (shared_noise_reference.hpp).
//   --cards 1  one card plays all four shards, and then holds the whole vocabulary alone.
//   --cards 4  four cards with the real exchanges, launched directly and from a captured graph.
//   --bench    times as well.
// 96 rows of 262,144 words: 24 sequences, each with its own seed, temperature and filters, 4 rows each. Rows whose
// first two scores lie within 1e-5 may differ and are counted. Calls that are wrong on purpose must give other words.
// Then the same rows with drafts that have noise of their own: 3 a sequence, drawn from rows that lie near the model's,
// and checked by their chances. Draft, verdict and word against the reference.
// Exit 0: holds; 1: fails; 77: too few cards.

#include "onecat/comm.h"
#include "onecat/runtime.h"
#include "tests/shared_noise_reference.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

using namespace shared_noise_reference;

namespace {

constexpr int kShards = 4, kWords = 262144, kHere = kWords / kShards, kSeqs = 24, kRows = 96, kPer = 4, kSteps = 3;

#define OK(expr)                                                                                     \
  do {                                                                                               \
    if ((expr) != ONECAT_OK) {                                                                       \
      std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #expr, onecat_last_error());         \
      std::exit(1);                                                                                  \
    }                                                                                                \
  } while (0)
#define CU(expr)                                                                                     \
  do {                                                                                               \
    if (const cudaError_t e = (expr); e != cudaSuccess) {                                            \
      std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #expr, cudaGetErrorString(e));       \
      std::exit(1);                                                                                  \
    }                                                                                                \
  } while (0)

struct Case {
  std::vector<std::vector<uint16_t>> rows;
  std::vector<OnecatSharedNoiseSeq> seqs;
  std::vector<int32_t> positions;
  std::vector<Choice> want;
  // [step * kSeqs + sequence]: the drafter's rows, and what it must draw and the check must say.
  std::vector<std::vector<uint16_t>> theirs;
  std::vector<Choice> draft;
  std::vector<Ruling> ruling;
};

Case make_case() {
  const OnecatSharedNoiseSeq asks[] = {ask(1, .005, 1, -1), ask(.7, .02, .9, 40), ask(1, 0, .9, -1), ask(1.3, 0, 1, 50),
                                       ask(.6, 0, .95, 300), ask(0, 0, 1, -1),    ask(1, 0, 1, -1),  ask(1.5, .05, .8, 9)};
  Case c;
  std::mt19937_64 rng(5);
  for (int r = 0; r < kRows; ++r) {
    auto row = language_row(kWords, 2000, 17.0, rng);
    if (r % 3 == 1) for (auto& h : row) h = to_half(std::nearbyint(half_to_double(h) * 2) / 2);   // many equal scores
    if (r % 11 == 5) for (int i = 0; i < kHere; ++i) row[(r % kShards) * kHere + i] = 0xFC00;      // one shard has none
    if (r % 13 == 7) for (int i = 0; i < 5000; ++i) row[rng() % kWords] = 0x7E00;                 // NaN
    // 100 equal bests over all shards: a top-k of 9, 40 or 50 ends among them, and those it drops would often win.
    if (r % kPer == 3) for (int i = 0; i < 100; ++i) row[(i % kShards) * kHere + rng() % kHere] = to_half(17.5);
    c.rows.push_back(std::move(row));
    if (r % kPer == 0) {
      auto s = asks[(r / kPer) % 8];
      s.seed = rng();
      c.seqs.push_back(s);
    }
    c.positions.push_back(static_cast<int32_t>(rng() % 1000000));
    c.want.push_back(choice(c.rows.back(), c.seqs.back(), c.positions.back() + 1));
  }
  std::normal_distribution<double> away(0, 0.4);
  for (int step = 0; step < kSteps; ++step) for (int b = 0; b < kSeqs; ++b) {
    const int r = b * kPer + step;
    auto row = c.rows[r];
    const double grain = r % 3 == 1 ? 0.5 : 0.0;
    for (auto& h : row) {
      const double v = half_to_double(h);
      if (std::isfinite(v)) h = to_half(grain > 0 ? std::nearbyint((v + away(rng)) / grain) * grain : v + away(rng));
    }
    if (b % 12 == 3) for (int i = 0; i < kHere; ++i) row[(b % kShards) * kHere + i] = 0xFC00;
    c.theirs.push_back(std::move(row));
    c.draft.push_back(draft_choice(c.theirs.back(), c.seqs[b], c.positions[r] + 1));
    c.ruling.push_back(ruling(c.rows[r], c.theirs.back(), c.seqs[b], c.draft.back().word, c.positions[r] + 1));
  }
  return c;
}

struct Card {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  OnecatComm comm = nullptr;
  void* ll = nullptr;
  int shard = 0, shards = 1;
  void *logits = nullptr, *seqs = nullptr, *positions = nullptr, *peaks = nullptr, *all_peaks = nullptr, *boxes = nullptr,
       *all_boxes = nullptr, *cuts = nullptr, *scores = nullptr, *ids = nullptr, *out = nullptr;
  void *theirs = nullptr, *their_cuts = nullptr, *their_masses = nullptr, *drafts = nullptr,
       *next = nullptr, *chances = nullptr, *all_chances = nullptr;
};

void* room(OnecatSession sess, size_t bytes) {  // filled with NaN: what a kernel fails to write shows
  void* p = nullptr;
  OK(onecat_vram_alloc(sess, bytes, &p));
  CU(cudaMemset(p, 0xFF, bytes));
  // The default stream does not order itself with the engine's: a fill not waited for can land on a kernel's output.
  CU(cudaDeviceSynchronize());
  return p;
}

// `whole`: the card holds the rows of all shards.
void fill(Card& k, const Case& c, bool whole) {
  OK(onecat_session_bind_thread(k.sess));
  const int from = whole ? 0 : k.shard * kHere, words = whole ? kWords : kHere;
  std::vector<uint16_t> rows(static_cast<size_t>(kRows) * words);
  for (int r = 0; r < kRows; ++r) std::memcpy(&rows[static_cast<size_t>(r) * words], &c.rows[r][from], words * 2);
  k.logits = room(k.sess, rows.size() * 2);
  k.seqs = room(k.sess, sizeof(c.seqs[0]) * kSeqs);
  k.positions = room(k.sess, 4 * kRows);
  k.peaks = room(k.sess, 8 * kRows);
  k.all_peaks = room(k.sess, 8 * kRows * kShards);
  k.boxes = room(k.sess, 4096 * kRows);
  k.all_boxes = room(k.sess, size_t{2} * kShards * 4096 * kRows);
  k.cuts = room(k.sess, 32 * kRows);
  k.scores = room(k.sess, 4 * kRows);
  k.ids = room(k.sess, 4 * kRows);
  k.out = room(k.sess, 4 * kRows);
  CU(cudaMemcpy(k.logits, rows.data(), rows.size() * 2, cudaMemcpyHostToDevice));
  CU(cudaMemcpy(k.seqs, c.seqs.data(), sizeof(c.seqs[0]) * kSeqs, cudaMemcpyHostToDevice));
  CU(cudaMemcpy(k.positions, c.positions.data(), 4 * kRows, cudaMemcpyHostToDevice));
  constexpr int kDrafts = kSteps * kSeqs;
  std::vector<uint16_t> theirs(static_cast<size_t>(kDrafts) * words);
  for (int r = 0; r < kDrafts; ++r) std::memcpy(&theirs[static_cast<size_t>(r) * words], &c.theirs[r][from], words * 2);
  // One row more than is used: the calls that are wrong on purpose look one row on.
  k.theirs = room(k.sess, theirs.size() * 2 + size_t{2} * words);
  k.their_cuts = room(k.sess, 32 * kDrafts);
  k.their_masses = room(k.sess, 8 * (kDrafts + 1));
  k.drafts = room(k.sess, 4 * kDrafts);
  k.next = room(k.sess, 4 * kSeqs);
  k.chances = room(k.sess, 3 * 8 * kRows);
  k.all_chances = room(k.sess, 3 * 8 * kRows * kShards);
  CU(cudaMemcpy(k.theirs, theirs.data(), theirs.size() * 2, cudaMemcpyHostToDevice));
  CU(cudaDeviceSynchronize());
}

OnecatSharedNoiseDesc desc_of(const Card& k, int rows) {
  OnecatSharedNoiseDesc d{};
  d.logits = k.logits;
  d.seqs = static_cast<const OnecatSharedNoiseSeq*>(k.seqs);
  d.positions = static_cast<const int32_t*>(k.positions);
  d.peaks = k.peaks;
  d.all_peaks = k.all_peaks;
  d.boxes = k.boxes;
  d.all_boxes = k.all_boxes;
  d.cuts = k.cuts;
  d.out_scores = static_cast<float*>(k.scores);
  d.out_ids = static_cast<int32_t*>(k.ids);
  d.num_rows = rows;
  d.rows_per_seq = kPer;
  d.vocab_local = k.shards == 1 ? kWords : kHere;
  d.vocab_offset = k.shard * kHere;
  d.shards = k.shards;
  d.shard = k.shard;
  d.place_ahead = 1;
  return d;
}

// The draft rows of one step, one a sequence.
OnecatDraftCheckDesc draft_desc(const Card& k, int step, int seqs) {
  OnecatDraftCheckDesc d{};
  const int words = k.shards == 1 ? kWords : kHere;
  d.rows = desc_of(k, seqs);
  d.rows.rows_per_seq = 1;
  d.rows.logits = static_cast<const uint16_t*>(k.theirs) + static_cast<size_t>(step) * seqs * words;
  d.draft_logits = k.theirs;
  d.draft_cuts = k.their_cuts;
  d.draft_masses = k.their_masses;
  d.width = seqs;
  d.steps = kSteps;
  d.step = step;
  return d;
}

OnecatDraftCheckDesc check_desc(const Card& k, int seqs) {
  OnecatDraftCheckDesc d = draft_desc(k, 0, seqs);
  d.rows = desc_of(k, seqs * kPer);
  d.drafts = static_cast<const int32_t*>(k.drafts);
  d.chances = k.chances;
  d.all_chances = k.all_chances;
  return d;
}

// Where `got` is not what the reference says. A row that follows a draft drawn otherwise is not looked at.
int differ_checked(const std::vector<int32_t>& drafts, const std::vector<int32_t>& got, const Case& c, int* close) {
  int n = 0;
  *close = 0;
  for (int r = 0; r < kRows; ++r) {
    const int b = r / kPer, step = r % kPer, at = step * kSeqs + b;
    double margin = c.want[r].margin;
    int want = c.want[r].word;
    if (step < kSteps) {
      if (drafts[b * kSteps + step] != c.draft[at].word) {
        if (c.draft[at].margin < 1e-5) ++*close; else ++n;
        continue;
      }
      margin = c.ruling[at].margin;
      want = c.ruling[at].word;
    }
    if (got[r] == want) continue;
    if (margin < 1e-5) ++*close; else ++n;
  }
  return n;
}

// -- one card -------------------------------------------------------------------------------------------------------

using Twist = std::function<void(OnecatSharedNoiseDesc&)>;

// The card takes the shards one after the other; the buffers of "all cards" are written in place.
std::vector<int32_t> play(std::vector<Card>& cards, int counts, const Twist& twist, std::vector<float>* scores = nullptr) {
  const int n = static_cast<int>(cards.size());
  Card& first = cards[0];
  auto each = [&](OnecatStatus (*stage)(const OnecatSharedNoiseDesc*, OnecatStream), int count, int pass) {
    for (Card& k : cards) {
      OnecatSharedNoiseDesc d = desc_of(k, kRows);
      d.peaks = static_cast<char*>(first.all_peaks) + size_t{8} * kRows * k.shard;
      d.all_peaks = first.all_peaks;
      d.boxes = static_cast<char*>(first.all_boxes) + (size_t{pass > 0} * n + k.shard) * 4096 * kRows;
      d.all_boxes = first.all_boxes;
      d.counts = count;
      // The third count reads the second's histograms while it writes its own: only a card alone may do that in place.
      if (pass == 2) d.boxes = k.boxes;
      twist(d);
      OK(stage(&d, k.stream));
    }
    if (pass == 2) for (Card& k : cards) {
      OK(onecat_memcpy_d2d_async(static_cast<char*>(first.all_boxes) + static_cast<size_t>(n + k.shard) * 4096 * kRows, k.boxes,
                                 size_t{4096} * kRows, k.stream));
    }
  };
  each(onecat_shared_noise_peak, 0, 0);
  for (int p = 0; p < counts; ++p) each(onecat_shared_noise_count, p, p);
  each(onecat_shared_noise_draw, counts, 0);
  OK(onecat_stream_sync(first.stream));
  std::vector<int32_t> out(kRows, 0x7fffffff);
  std::vector<float> top(kRows, -INFINITY);
  for (Card& k : cards) {
    std::vector<float> v(kRows);
    std::vector<int32_t> id(kRows);
    CU(cudaMemcpy(v.data(), k.scores, 4 * kRows, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(id.data(), k.ids, 4 * kRows, cudaMemcpyDeviceToHost));
    for (int r = 0; r < kRows; ++r) if (v[r] > top[r] || (v[r] == top[r] && id[r] < out[r])) { top[r] = v[r]; out[r] = id[r]; }
  }
  if (scores != nullptr) *scores = top;
  return out;
}

int differ(const std::vector<int32_t>& got, const Case& c, int* close, bool unfiltered = false) {
  int n = 0;
  *close = 0;
  for (int r = 0; r < kRows; ++r) {
    const auto& s = c.seqs[r / kPer];
    if (unfiltered && s.temperature > 0 && (s.top_k > 0 || s.top_p < 1)) continue;
    if (got[r] == c.want[r].word) continue;
    if (c.want[r].margin < 1e-5) ++*close; else ++n;
  }
  return n;
}

using CheckTwist = std::function<void(OnecatDraftCheckDesc&)>;

struct Played {
  std::vector<int32_t> drafts, words;
  bool operator==(const Played&) const = default;
};

Played play_check(std::vector<Card>& cards, int counts, const CheckTwist& twist) {
  Card& first = cards[0];
  const int n = kShards;
  // As `play` does it: every shard writes into the first card's buffers "of all cards".
  auto prepare = [&](const std::function<OnecatDraftCheckDesc(const Card&)>& of, OnecatStatus (*last)(const OnecatDraftCheckDesc*, OnecatStream),
                     int rows) {
    auto each = [&](const std::function<void(OnecatDraftCheckDesc&)>& run, int count, int pass) {
      for (Card& k : cards) {
        OnecatDraftCheckDesc d = of(k);
        d.rows.peaks = static_cast<char*>(first.all_peaks) + size_t{8} * rows * k.shard;
        d.rows.all_peaks = first.all_peaks;
        d.rows.boxes = pass == 2 ? k.boxes : static_cast<char*>(first.all_boxes) + (size_t{pass > 0} * n + k.shard) * 4096 * rows;
        d.rows.all_boxes = first.all_boxes;
        d.rows.counts = count;
        d.drafts = static_cast<const int32_t*>(first.drafts);
        twist(d);
        run(d);
      }
      if (pass == 2) for (Card& k : cards) {
        OK(onecat_memcpy_d2d_async(static_cast<char*>(first.all_boxes) + static_cast<size_t>(n + k.shard) * 4096 * rows, k.boxes,
                                   size_t{4096} * rows, k.stream));
      }
    };
    each([&](auto& d) { OK(onecat_shared_noise_peak(&d.rows, first.stream)); }, 0, 0);
    for (int p = 0; p < counts; ++p) each([&](auto& d) { OK(onecat_shared_noise_count(&d.rows, first.stream)); }, p, p);
    each([&](auto& d) { OK(last(&d, first.stream)); }, counts, 0);
  };
  auto best = [&](int rows) {
    OK(onecat_stream_sync(first.stream));
    std::vector<int32_t> out(rows, 0x7fffffff), id(rows);
    std::vector<float> top(rows, -INFINITY), v(rows);
    for (Card& k : cards) {
      CU(cudaMemcpy(v.data(), k.scores, 4 * rows, cudaMemcpyDeviceToHost));
      CU(cudaMemcpy(id.data(), k.ids, 4 * rows, cudaMemcpyDeviceToHost));
      for (int r = 0; r < rows; ++r) if (v[r] > top[r] || (v[r] == top[r] && id[r] < out[r])) { top[r] = v[r]; out[r] = id[r]; }
    }
    return out;
  };
  Played got{std::vector<int32_t>(kSeqs * kSteps), {}};
  for (int step = 0; step < kSteps; ++step) {
    prepare([&](const Card& k) { return draft_desc(k, step, kSeqs); }, onecat_draft_draw, kSeqs);
    const auto ids = best(kSeqs);
    for (int b = 0; b < kSeqs; ++b) got.drafts[b * kSteps + step] = ids[b];
  }
  CU(cudaMemcpy(first.drafts, got.drafts.data(), 4 * kSeqs * kSteps, cudaMemcpyHostToDevice));
  prepare([&](const Card& k) { return check_desc(k, kSeqs); }, onecat_draft_weigh, kRows);
  for (Card& k : cards) for (int kind = 0; kind < 3; ++kind) {
    OK(onecat_memcpy_d2d_async(static_cast<char*>(first.all_chances) + size_t{8} * kRows * (kind * n + k.shard),
                               static_cast<char*>(k.chances) + size_t{8} * kRows * kind, 8 * kRows, first.stream));
  }
  for (Card& k : cards) {
    OnecatDraftCheckDesc d = check_desc(k, kSeqs);
    d.drafts = static_cast<const int32_t*>(first.drafts);
    d.all_chances = first.all_chances;
    d.rows.all_peaks = first.all_peaks;
    d.rows.all_boxes = first.all_boxes;
    twist(d);
    OK(onecat_draft_judge(&d, first.stream));
  }
  got.words = best(kRows);
  return got;
}

bool one_card_check(std::vector<Card>& four, const Case& c) {
  bool ok = true;
  int close = 0, kept = 0, asked = 0;
  const Played got = play_check(four, 3, [](auto&) {});
  const int wrong = differ_checked(got.drafts, got.words, c, &close);
  for (int b = 0; b < kSeqs; ++b) for (int i = 0; i < kSteps; ++i) { ++asked; kept += got.words[b * kPer + i] == got.drafts[b * kSteps + i]; }
  std::printf("checked drafts, four shards: %d of %d rows wrong, %d within 1e-5; %d of %d drafts kept\n", wrong, kRows, close, kept, asked);
  ok &= wrong == 0 && kept > 0 && kept < asked;
  bool same = true;
  for (int i = 0; i < 3; ++i) same &= play_check(four, 3, [](auto&) {}) == got;
  std::printf("three more runs: %s\n", same ? "the same words" : "DIFFER");
  ok &= same;
  const std::pair<const char*, CheckTwist> wrongs[] = {
      {"the check at another place", [](auto& d) { if (d.rows.rows_per_seq > 1) d.rows.place_ahead = 2; }},
      {"the scores of another sequence's draft", [](auto& d) { if (d.rows.rows_per_seq > 1) d.draft_logits = static_cast<const uint16_t*>(d.draft_logits) + size_t{1} * kHere; }},
      {"the masses of another sequence's draft", [](auto& d) { if (d.rows.rows_per_seq > 1) d.draft_masses = static_cast<char*>(d.draft_masses) + 8; }},
      {"this shard's chances alone", [](auto& d) { if (d.rows.rows_per_seq > 1 && d.all_chances != nullptr) d.rows.shards = 1, d.rows.shard = 0; }}};
  for (auto& [name, twist] : wrongs) {
    const Played bad = play_check(four, 3, twist);
    const int n = differ_checked(bad.drafts, bad.words, c, &close);
    std::printf("wrong on purpose, %s: %d rows differ%s\n", name, n, n > 0 ? "" : "  NOT CAUGHT");
    ok &= n > 0;
  }
  return ok;
}

bool one_card(const Case& c, bool bench) {
  bool ok = true;
  OnecatSession sess;
  OK(onecat_session_create(0, &sess));
  OK(onecat_session_bind_thread(sess));
  const OnecatStream stream = onecat_session_compute_stream(sess);
  std::vector<Card> four(kShards), alone(1);
  for (int i = 0; i < kShards; ++i) { four[i].sess = sess; four[i].stream = stream; four[i].shard = i; four[i].shards = kShards; fill(four[i], c, false); }
  alone[0].sess = sess;
  alone[0].stream = stream;
  fill(alone[0], c, true);
  int close = 0;
  std::vector<float> scores, again;
  const auto got = play(four, 3, [](auto&) {}, &scores);
  const int wrong = differ(got, c, &close);
  std::printf("one card, four shards: %d of %d rows wrong, %d within 1e-5\n", wrong, kRows, close);
  ok &= wrong == 0;
  bool same = true;
  for (int i = 0; i < 3; ++i) same &= play(four, 3, [](auto&) {}, &again) == got && std::memcmp(again.data(), scores.data(), 4 * kRows) == 0;
  std::printf("three more runs: %s\n", same ? "the same bits" : "DIFFER");
  ok &= same;
  const int w2 = differ(play(alone, 0, [](auto&) {}), c, &close, true);
  std::printf("one card, whole vocabulary, sequences without top-k and top-p: %d wrong, %d within 1e-5\n", w2, close);
  ok &= w2 == 0;
  const std::pair<const char*, Twist> wrongs[] = {
      {"place off by one", [](auto& d) { d.place_ahead = 2; }},
      {"another sequence's parameters", [](auto& d) { d.rows_per_seq = 8; }},
      {"ids of the first shard", [](auto& d) { d.vocab_offset = 0; }},
      {"shard always 0", [](auto& d) { d.shard = 0; }},
      {"only this shard's best", [](auto& d) { d.all_peaks = static_cast<const char*>(d.all_peaks) + 8 * kRows * (d.vocab_offset / kHere); d.shards = 1; d.shard = 0; }}};
  for (auto& [name, twist] : wrongs) {
    const int n = differ(play(four, 3, twist), c, &close);
    std::printf("wrong on purpose, %s: %d rows differ%s\n", name, n, n > 0 ? "" : "  NOT CAUGHT");
    ok &= n > 0;
  }
  const int short_run = differ(play(four, 0, [](auto&) {}), c, &close);
  std::printf("wrong on purpose, no histograms: %d rows differ%s\n", short_run, short_run > 0 ? "" : "  NOT CAUGHT");
  ok &= short_run > 0;
  ok &= one_card_check(four, c);
  if (bench) {
    OnecatEvent t0, t1;
    OK(onecat_event_create(sess, true, &t0));
    OK(onecat_event_create(sess, true, &t1));
    for (int rows : {4, 12, 48, 96}) {
      struct { const char* name; OnecatStatus (*stage)(const OnecatSharedNoiseDesc*, OnecatStream); int counts; } stages[] = {
          {"peak", onecat_shared_noise_peak, 0}, {"count", onecat_shared_noise_count, 0}, {"draw", onecat_shared_noise_draw, 0}};
      std::printf("rows %2d:", rows);
      for (auto& s : stages) {
        OnecatSharedNoiseDesc d = desc_of(four[0], rows);
        // Every sequence filtered for the count, the maker's default for the rest.
        const OnecatSharedNoiseSeq one = s.stage == onecat_shared_noise_count ? ask(.7, 0, .9, 40) : ask(1, .005, 1, -1);
        const std::vector<OnecatSharedNoiseSeq> same(kSeqs, one);
        CU(cudaMemcpy(four[0].seqs, same.data(), sizeof(one) * kSeqs, cudaMemcpyHostToDevice));
        d.all_peaks = four[0].all_peaks;
        for (int i = 0; i < 20; ++i) OK(s.stage(&d, stream));
        OK(onecat_event_record(t0, stream));
        for (int i = 0; i < 200; ++i) OK(s.stage(&d, stream));
        OK(onecat_event_record(t1, stream));
        OK(onecat_stream_sync(stream));
        float us = 0;
        OK(onecat_event_elapsed_us(t0, t1, &us));
        std::printf("  %s %.1f us", s.name, us / 200);
      }
      std::puts("");
    }
    onecat_event_destroy(t0);
    onecat_event_destroy(t1);
  }
  onecat_session_destroy(sess);
  return ok;
}

// -- four cards -----------------------------------------------------------------------------------------------------

void choose(Card& k, int rows, int counts) {  // as blocks/shared_noise.rs runs it
  OnecatSharedNoiseDesc d = desc_of(k, rows);
  OK(onecat_shared_noise_peak(&d, k.stream));
  OK(onecat_p2p_ll_top1x(k.ll, k.peaks, nullptr, nullptr, k.all_peaks, rows, k.stream));
  for (int p = 0; p < counts; ++p) {
    d.counts = p;
    OK(onecat_shared_noise_count(&d, k.stream));
    OK(onecat_comm_all_gather(k.comm, k.boxes, static_cast<char*>(k.all_boxes) + (p > 0 ? size_t{kShards} * rows * 4096 : 0),
                              static_cast<size_t>(rows) * 1024, ONECAT_DTYPE_INT32, k.stream));
  }
  d.counts = counts;
  OK(onecat_shared_noise_draw(&d, k.stream));
  OK(onecat_p2p_ll_top1x(k.ll, k.scores, static_cast<const int32_t*>(k.ids), static_cast<int32_t*>(k.out), nullptr, rows, k.stream));
}

void exchange_up_to_counts(Card& k, OnecatSharedNoiseDesc& d, int counts) {
  const int rows = d.num_rows;
  OK(onecat_shared_noise_peak(&d, k.stream));
  OK(onecat_p2p_ll_top1x(k.ll, k.peaks, nullptr, nullptr, k.all_peaks, rows, k.stream));
  for (int p = 0; p < counts; ++p) {
    d.counts = p;
    OK(onecat_shared_noise_count(&d, k.stream));
    OK(onecat_comm_all_gather(k.comm, k.boxes, static_cast<char*>(k.all_boxes) + (p > 0 ? size_t{kShards} * rows * 4096 : 0),
                              static_cast<size_t>(rows) * 1024, ONECAT_DTYPE_INT32, k.stream));
  }
  d.counts = counts;
}

void draw_drafts(Card& k, int seqs, int counts) {
  for (int step = 0; step < kSteps; ++step) {
    OnecatDraftCheckDesc d = draft_desc(k, step, seqs);
    exchange_up_to_counts(k, d.rows, counts);
    OK(onecat_draft_draw(&d, k.stream));
    // [sequence, step] on the card, as the round's own bookkeeping writes it.
    OK(onecat_p2p_ll_top1x(k.ll, k.scores, static_cast<const int32_t*>(k.ids), static_cast<int32_t*>(k.next), nullptr, seqs, k.stream));
    for (int b = 0; b < seqs; ++b) OK(onecat_memcpy_d2d_async(static_cast<int32_t*>(k.drafts) + b * kSteps + step, static_cast<int32_t*>(k.next) + b, 4, k.stream));
  }
}

void check_drafts(Card& k, int seqs, int counts) {
  OnecatDraftCheckDesc d = check_desc(k, seqs);
  const int rows = d.rows.num_rows;
  exchange_up_to_counts(k, d.rows, counts);
  OK(onecat_draft_weigh(&d, k.stream));
  for (int kind = 0; kind < 3; ++kind) {
    OK(onecat_p2p_ll_top1x(k.ll, static_cast<char*>(k.chances) + size_t{8} * rows * kind, nullptr, nullptr,
                           static_cast<char*>(k.all_chances) + size_t{8} * rows * kShards * kind, rows, k.stream));
  }
  OK(onecat_draft_judge(&d, k.stream));
  OK(onecat_p2p_ll_top1x(k.ll, k.scores, static_cast<const int32_t*>(k.ids), static_cast<int32_t*>(k.out), nullptr, rows, k.stream));
}

bool four_cards(const Case& c, bool bench) {
  std::vector<Card> cards(kShards);
  OnecatSession sess[kShards];
  OnecatComm comm[kShards];
  for (int i = 0; i < kShards; ++i) {
    OK(onecat_session_create(i, &sess[i]));
    cards[i].sess = sess[i];
    cards[i].stream = onecat_session_compute_stream(sess[i]);
    cards[i].shard = i;
    cards[i].shards = kShards;
  }
  OK(onecat_comm_create_local_p2p(sess, kShards, comm));
  auto all = [&](const std::function<void(Card&)>& f) {
    std::vector<std::thread> t;
    for (Card& k : cards) t.emplace_back([&] { OK(onecat_session_bind_thread(k.sess)); f(k); });
    for (auto& x : t) x.join();
  };
  for (int i = 0; i < kShards; ++i) cards[i].comm = comm[i];
  all([&](Card& k) { OK(onecat_p2p_ll_init(k.comm, &k.ll)); fill(k, c, false); });
  bool ok = true;
  auto judge = [&](const char* name) {
    std::vector<std::vector<int32_t>> got(kShards, std::vector<int32_t>(kRows));
    all([&](Card& k) {
      OK(onecat_stream_sync(k.stream));
      CU(cudaMemcpy(got[k.shard].data(), k.out, 4 * kRows, cudaMemcpyDeviceToHost));
      CU(cudaMemset(k.out, 0xFF, 4 * kRows));
    });
    int close = 0, apart = 0;
    for (int i = 1; i < kShards; ++i) for (int r = 0; r < kRows; ++r) apart += got[i][r] != got[0][r];
    const int wrong = differ(got[0], c, &close);
    std::printf("%s: %d of %d rows wrong, %d within 1e-5, cards apart on %d\n", name, wrong, kRows, close, apart);
    ok &= wrong == 0 && apart == 0;
  };
  all([&](Card& k) { choose(k, kRows, 3); });
  judge("four cards");
  std::vector<OnecatGraphCache> graph(kShards);
  all([&](Card& k) {
    OK(onecat_graph_cache_create(k.sess, &graph[k.shard]));
    OK(onecat_graph_begin_capture(graph[k.shard], k.stream));
    choose(k, kRows, 3);
    OK(onecat_graph_end_capture(graph[k.shard], 1, k.stream));
    for (int i = 0; i < 5; ++i) OK(onecat_graph_launch(graph[k.shard], 1, k.stream));
  });
  judge("four cards, captured graph, fifth replay");
  auto judge_check = [&](const char* name) {
    std::vector<std::vector<int32_t>> got(kShards, std::vector<int32_t>(kRows)), drafts(kShards, std::vector<int32_t>(kSeqs * kSteps));
    all([&](Card& k) {
      OK(onecat_stream_sync(k.stream));
      CU(cudaMemcpy(got[k.shard].data(), k.out, 4 * kRows, cudaMemcpyDeviceToHost));
      CU(cudaMemcpy(drafts[k.shard].data(), k.drafts, 4 * kSeqs * kSteps, cudaMemcpyDeviceToHost));
      CU(cudaMemset(k.out, 0xFF, 4 * kRows));
      CU(cudaMemset(k.drafts, 0xFF, 4 * kSeqs * kSteps));
    });
    int close = 0, apart = 0;
    for (int i = 1; i < kShards; ++i) apart += got[i] != got[0] || drafts[i] != drafts[0];
    const int wrong = differ_checked(drafts[0], got[0], c, &close);
    std::printf("%s: %d of %d rows wrong, %d within 1e-5, %d cards apart from the first\n", name, wrong, kRows, close, apart);
    ok &= wrong == 0 && apart == 0;
  };
  all([&](Card& k) { draw_drafts(k, kSeqs, 3); check_drafts(k, kSeqs, 3); });
  judge_check("four cards, checked drafts");
  all([&](Card& k) {
    OK(onecat_graph_begin_capture(graph[k.shard], k.stream));
    draw_drafts(k, kSeqs, 3);
    check_drafts(k, kSeqs, 3);
    OK(onecat_graph_end_capture(graph[k.shard], 2, k.stream));
    for (int i = 0; i < 5; ++i) OK(onecat_graph_launch(graph[k.shard], 2, k.stream));
  });
  judge_check("four cards, checked drafts, captured graph, fifth replay");
  if (bench) {
    const std::vector<OnecatSharedNoiseSeq> usual(kSeqs, ask(1, .005, 1, -1));  // the maker's default for the times
    for (const char* what : {"shared noise", "draft step", "check"}) for (int rows : {4, 12, 96}) for (int counts : {0, 2, 3}) {
      float us[kShards];
      const bool draft = what[0] == 'd', check = what[0] == 'c';
      auto choose = [&](Card& k, int n, int hist) {
        if (check) return check_drafts(k, n / kPer, hist);
        if (!draft) return ::choose(k, n, hist);
        OnecatDraftCheckDesc d = draft_desc(k, 1, n / kPer);
        exchange_up_to_counts(k, d.rows, hist);
        OK(onecat_draft_draw(&d, k.stream));
        OK(onecat_p2p_ll_top1x(k.ll, k.scores, static_cast<const int32_t*>(k.ids), static_cast<int32_t*>(k.next), nullptr, n / kPer, k.stream));
      };
      all([&](Card& k) {
        CU(cudaMemcpy(k.seqs, usual.data(), sizeof(usual[0]) * kSeqs, cudaMemcpyHostToDevice));
        OnecatEvent t0, t1;
        OK(onecat_event_create(k.sess, true, &t0));
        OK(onecat_event_create(k.sess, true, &t1));
        for (int i = 0; i < 20; ++i) choose(k, rows, counts);
        OK(onecat_event_record(t0, k.stream));
        for (int i = 0; i < 200; ++i) choose(k, rows, counts);
        OK(onecat_event_record(t1, k.stream));
        OK(onecat_stream_sync(k.stream));
        OK(onecat_event_elapsed_us(t0, t1, &us[k.shard]));
      });
      std::printf("%s, %2d model rows, %d histograms: %.1f us from scores to token on all four\n", what, rows, counts, us[0] / 200);
    }
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  int cards = 1;
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--bench") bench = true;
    if (std::string(argv[i]) == "--cards" && i + 1 < argc) cards = std::atoi(argv[++i]);
  }
  int have = 0;
  if (cudaGetDeviceCount(&have) != cudaSuccess || have < cards) {
    std::printf("SKIP: %d cards needed, %d here\n", cards, have);
    return 77;
  }
  const Case c = make_case();
  const bool ok = cards == 4 ? four_cards(c, bench) : one_card(c, bench);
  std::puts(ok ? "HOLDS" : "FAILS");
  return ok ? 0 : 1;
}
