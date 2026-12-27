// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Sampled rounds with laws held as lists (csrc/sm70/kernels/spec_decode/word_lists.cu) on the model's real output head and
// recorded states, against FP64 scores of all 262,144 words and the choice worked out in shared_noise_reference.hpp.
//   test_word_lists_card WEIGHTS.safetensors SMALL_HEAD_DIR STATES.bin [--cards 4] [--few] [--bench]
//   WEIGHTS: the file of the checkpoint that holds output.weight (BF16). SMALL_HEAD_DIR: rank0.bin to rank3.bin.
//   STATES: records of 8 int32 and 3 FP16 states of 3,072.
//   --cards 1 (the default): one card plays all four. --few: the smallest and the largest call only, for memcheck.
// Written before the first run:
//   Limits: no word's exact score lies above its upper limit or below its lower one, on any row.
//   Drafts: the law names 64 words of each card, the four best of each card by the small head among them; every weight is
//     within 1e-4 of the FP64 one; the word drawn is the reference's, except where the first two lie within 1e-4.
//   Check: every word given out is the reference's, except where a decision lies within 1e-4 (at most 1 row in 50).
//   A row is undecided only if its list may be too long, and always if it is.
//   The same bits on every repeat and for every number of sequences and steps. Wrong calls are caught.
// Exit 0: holds; 1: fails; 77: no files or too few cards.

#include "onecat/comm.h"
#include "onecat/ops.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_word_lists.h"
#include "onecat/runtime.h"
#include "tests/shared_noise_reference.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace shared_noise_reference;

namespace {

constexpr int kShards = 4, kWords = 262144, kHere = kWords / kShards, kHidden = 3072;
constexpr int kSeqs = 12, kSteps = 3, kPer = kSteps + 1, kRows = kSeqs * kPer, kRoom = 2048;
constexpr int kListed = 256, kHeld = 1024;
constexpr double kClose = 1e-4;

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
#define NEED(expr)                                                                                   \
  do {                                                                                               \
    if (!(expr)) { std::fprintf(stderr, "%s:%d not so: %s\n", __FILE__, __LINE__, #expr); std::exit(1); } \
  } while (0)

bool g_ok = true;
void rule(bool ok, const char* format, auto... rest) {
  g_ok &= ok;
  std::printf(format, rest...);
  std::puts(ok ? "  holds" : "  FAILS");
  std::fflush(stdout);
}

// -- the real numbers ------------------------------------------------------------------------------------------------

std::vector<uint16_t> read_head(const char* path, int shard) {
  std::ifstream f(path, std::ios::binary);
  uint64_t header = 0;
  NEED(f.read(reinterpret_cast<char*>(&header), 8));
  std::string names(header, ' ');
  NEED(f.read(names.data(), static_cast<std::streamsize>(header)));
  const size_t at = names.find("\"output.weight\"");
  NEED(at != std::string::npos);
  const std::string entry = names.substr(at, names.find('}', at) - at);
  NEED(entry.find("BF16") != std::string::npos && entry.find("262144") != std::string::npos && entry.find("3072") != std::string::npos);
  const size_t from = std::strtoull(entry.c_str() + entry.find("offsets\":[") + 10, nullptr, 10);
  std::vector<uint16_t> brain(static_cast<size_t>(kHere) * kHidden), out(brain.size());
  f.seekg(static_cast<std::streamoff>(8 + header + from + brain.size() * 2 * shard));
  NEED(f.read(reinterpret_cast<char*>(brain.data()), static_cast<std::streamsize>(brain.size() * 2)));
  for (size_t i = 0; i < brain.size(); ++i) {
    const uint32_t bits = static_cast<uint32_t>(brain[i]) << 16;
    float v;
    std::memcpy(&v, &bits, 4);
    const half h = __float2half(v);
    std::memcpy(&out[i], &h, 2);
  }
  return out;
}

struct SmallHead {
  int width = 0;
  std::vector<uint16_t> projection, table;
};

SmallHead read_small(const std::string& dir, int shard) {
  std::ifstream f(dir + "/rank" + std::to_string(shard) + ".bin", std::ios::binary);
  int32_t h[4];
  NEED(f.read(reinterpret_cast<char*>(h), 16));
  NEED(h[0] == 0x3144484d && h[1] == shard && h[3] == kHidden);
  SmallHead s;
  s.width = h[2];
  s.projection.resize(static_cast<size_t>(s.width) * kHidden);
  s.table.resize(static_cast<size_t>(s.width) * kHere);
  std::vector<uint16_t> first(kHidden);
  NEED(f.read(reinterpret_cast<char*>(s.projection.data()), static_cast<std::streamsize>(s.projection.size() * 2)));
  NEED(f.read(reinterpret_cast<char*>(first.data()), kHidden * 2));
  NEED(f.read(reinterpret_cast<char*>(s.table.data()), static_cast<std::streamsize>(s.table.size() * 2)));
  return s;
}

struct Case {
  std::vector<uint16_t> model, drafter;  // [kRows, kHidden]; the drafter's row of a last step is not used
  std::vector<OnecatSharedNoiseSeq> seqs;
  std::vector<int32_t> positions;
  // All FP64 scores, [row][word].
  std::vector<std::vector<double>> of_model, of_drafter;
};

double nats(const OnecatSharedNoiseSeq& s) {
  if (!(s.temperature > 0) || s.top_k == 1 || s.min_p >= 1) return 0;
  return -std::log(static_cast<double>(s.min_p)) * s.temperature;
}
bool greedy(const OnecatSharedNoiseSeq& s) { return !(s.temperature > 0) || s.top_k == 1; }

Case make_case(const char* states) {
  const OnecatSharedNoiseSeq asks[kSeqs] = {
      ask(1, .005, 1, -1),    ask(1, .005, 1, -1), ask(1, .005, 1, -1),  ask(.7, .02, .9, 40), ask(1.4, .01, .95, 300), ask(0, 0, 1, -1),
      ask(2, .3, .5, 7),      ask(.2, .001, .99, -1), ask(1, .005, 1, -1), ask(1, .005, 1, -1), ask(1, .0005, 1, -1),   ask(1, .1, .8, 1)};
  std::ifstream f(states, std::ios::binary | std::ios::ate);
  NEED(f.good());
  constexpr size_t kRecord = 32 + 3 * kHidden * 2;
  const size_t records = static_cast<size_t>(f.tellg()) / kRecord;
  NEED(records >= 64);
  Case c;
  std::mt19937_64 rng(5);
  std::normal_distribution<double> g(0, 1);
  std::vector<uint16_t> state(kHidden);
  for (int r = 0; r < kRows; ++r) {
    f.seekg(static_cast<std::streamoff>((static_cast<size_t>(r) * 7919 + 13) % records * kRecord + 32 + static_cast<size_t>(r % 3) * kHidden * 2));
    NEED(f.read(reinterpret_cast<char*>(state.data()), kHidden * 2));
    const int b = r / kPer;
    double size = 0;
    for (uint16_t h : state) size += half_to_double(h) * half_to_double(h);
    // The drafter's state is the recorded one; the model's lies 0.15 of its length away. Three sequences are bent:
    // 9 is so flat that lists overflow, 10 is longer than any recorded, 11 ends with a state of zeros.
    const double away = 0.15 * std::sqrt(size / kHidden), scale = b == 9 ? 0.2 : b == 10 ? 1.3 : 1.0;
    for (uint16_t h : state) {
      const double v = half_to_double(h) * scale;
      c.drafter.push_back(to_half(v));
      c.model.push_back(r == kRows - 1 ? 0 : to_half(v + away * scale * g(rng)));
    }
    if (r % kPer == 0) {
      auto s = asks[b];
      s.seed = rng();
      c.seqs.push_back(s);
    }
    c.positions.push_back(r % kPer == 0 ? static_cast<int32_t>(rng() % 1000000) : c.positions.back() + 1);
  }
  // One sequence and one row more than are used: calls that are wrong on purpose look one on.
  c.seqs.push_back(c.seqs[0]);
  c.seqs.back().seed ^= 99;
  c.seqs.back().temperature = 1.5f;
  c.positions.push_back(c.positions.back() + 1);
  return c;
}

// FP64 products, each thread a word, in the order of the inputs: nothing in common with the kernels tested.
__global__ void reference_scores_kernel(const half* weight, const half* states, double* out, int rows) {
  const int word = blockIdx.x * 256 + threadIdx.x, row = blockIdx.y;
  if (word >= kHere) return;
  const uint4* w = reinterpret_cast<const uint4*>(weight + static_cast<size_t>(word) * kHidden);
  const uint4* x = reinterpret_cast<const uint4*>(states + static_cast<size_t>(row) * kHidden);
  double sum = 0.0;
  for (int i = 0; i < kHidden / 8; ++i) {  // eight numbers a load: memcheck counts loads
    const uint4 a = w[i], b = x[i];
    const uint32_t p[4] = {a.x, a.y, a.z, a.w}, q[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 u = __half22float2(*reinterpret_cast<const half2*>(&p[j])), v = __half22float2(*reinterpret_cast<const half2*>(&q[j]));
      sum += static_cast<double>(u.x) * static_cast<double>(v.x);
      sum += static_cast<double>(u.y) * static_cast<double>(v.y);
    }
  }
  out[static_cast<size_t>(row) * kHere + word] = sum;
}

// The default stream does not order itself with the engine's streams, and neither call waits for the card: without these
// waits a fill can land on what a kernel has already written.
void fill(void* p, int value, size_t bytes) {
  CU(cudaMemset(p, value, bytes));
  CU(cudaDeviceSynchronize());
}
void bring_over(void* to, const void* from, size_t bytes) {
  CU(cudaMemcpy(to, from, bytes, cudaMemcpyHostToDevice));
  CU(cudaDeviceSynchronize());
}

// -- one shard --------------------------------------------------------------------------------------------------------

struct Shard {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  OnecatComm comm = nullptr;
  int rank = 0, width = 0;
  void *weight = nullptr, *codes = nullptr, *scales = nullptr, *projection = nullptr, *small_codes = nullptr, *small_scales = nullptr;
  void *model = nullptr, *drafter = nullptr, *drafter_rows = nullptr, *projected = nullptr;
  void *seqs = nullptr, *positions = nullptr, *drafts = nullptr, *next = nullptr, *out = nullptr;
  void* lists = nullptr;
  std::vector<double> of_model, of_drafter;
  std::vector<uint16_t> small_table, small_projection;

  void* room(size_t bytes) {  // filled with NaN: what a kernel fails to write shows
    void* p = nullptr;
    OK(onecat_vram_alloc(sess, bytes, &p));
    fill(p, 0xFF, bytes);
    return p;
  }
  template <class T>
  void* put(const std::vector<T>& v) {
    void* p = room(v.size() * sizeof(T));
    bring_over(p, v.data(), v.size() * sizeof(T));
    return p;
  }
  template <class T>
  std::vector<T> get(const void* p, size_t n) const {
    std::vector<T> v(n);
    CU(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }

  void load(const char* weights, const std::string& dir, const Case& c) {
    OK(onecat_session_bind_thread(sess));
    const auto head = read_head(weights, rank);
    SmallHead small = read_small(dir, rank);
    width = small.width;
    weight = put(head);
    projection = put(small.projection);
    codes = room(static_cast<size_t>(kHere) * kHidden);
    scales = room(static_cast<size_t>(kHere) * kHidden / 128 * 2);
    const int32_t words = kHere;
    OK(onecat_int8_qpn8_quant_pack_fp16(&weight, &words, 1, codes, scales, kHidden, stream));
    void* table = put(small.table);
    small_codes = room(static_cast<size_t>(kHere) * width / 2);
    small_scales = room(static_cast<size_t>(kHere) * width / 64 * 2);
    OK(onecat_int4_qpn4_quant_pack_fp16(table, small_codes, small_scales, kHere, width, stream));
    model = put(c.model);
    drafter = put(c.drafter);
    drafter_rows = room(static_cast<size_t>(kSeqs) * kHidden * 2);
    projected = room(static_cast<size_t>(kSeqs) * width * 2);
    seqs = put(c.seqs);
    positions = put(c.positions);
    drafts = room(4 * (kSeqs * kSteps + 1));
    next = room(4 * kSeqs);
    out = room(4 * kRows);
    OnecatWordListsConfig config{weight, codes, scales, kHere, rank * kHere, kHidden, rank, kSeqs, kSteps, kRoom};
    OK(onecat_word_lists_create(&config, stream, &lists));
    double* scores = nullptr;
    CU(cudaMalloc(reinterpret_cast<void**>(&scores), sizeof(double) * kRows * kHere));
    for (auto [states, to] : {std::pair{model, &of_model}, std::pair{drafter, &of_drafter}}) {
      reference_scores_kernel<<<dim3(kHere / 256, kRows), 256>>>(static_cast<const half*>(weight), static_cast<const half*>(states), scores, kRows);
      CU(cudaDeviceSynchronize());
      *to = get<double>(scores, static_cast<size_t>(kRows) * kHere);
    }
    CU(cudaFree(scores));
    // A few of them again on the processor.
    for (int i = 0; i < 40; ++i) {
      const size_t row = static_cast<size_t>(i * 7 % kRows), word = static_cast<size_t>(i) * 1637 % kHere;
      double sum = 0;
      for (int j = 0; j < kHidden; ++j) sum += half_to_double(head[word * kHidden + j]) * half_to_double(c.model[row * kHidden + j]);
      NEED(std::fabs(sum - of_model[row * kHere + word]) < 1e-9);
    }
    small_table = std::move(small.table);
    small_projection = std::move(small.projection);
  }
};

// -- calls, as the engine makes them ------------------------------------------------------------------------------------

using DraftTwist = std::function<void(OnecatWordDraftDesc&)>;
using CheckTwist = std::function<void(OnecatWordCheckDesc&)>;

// The states and places of the drafts of one step, moved to where the drafter leaves them.
void bring(Shard& k, int step, int seqs) {
  for (int b = 0; b < seqs; ++b) {
    OK(onecat_memcpy_d2d_async(static_cast<char*>(k.drafter_rows) + static_cast<size_t>(b) * kHidden * 2,
                               static_cast<char*>(k.drafter) + static_cast<size_t>(b * kPer + step) * kHidden * 2, kHidden * 2, k.stream));
  }
}

OnecatWordDraftDesc draft_desc(const Shard& k, int step, int seqs, int steps, int parts) {
  OnecatWordDraftDesc d{};
  d.input = k.drafter_rows;
  d.projection = k.projection;
  d.codes = k.small_codes;
  d.scales = k.small_scales;
  d.projected = k.projected;
  d.seqs = static_cast<const OnecatSharedNoiseSeq*>(k.seqs);
  d.positions = static_cast<const int32_t*>(k.positions);
  d.out = static_cast<int32_t*>(k.next);
  d.width = k.width;
  d.rows = seqs;
  d.steps = steps;
  d.step = step;
  d.parts = parts;
  return d;
}

OnecatWordCheckDesc check_desc(const Shard& k, int seqs, int steps, int parts) {
  OnecatWordCheckDesc d{};
  d.input = k.model;
  d.seqs = static_cast<const OnecatSharedNoiseSeq*>(k.seqs);
  d.positions = static_cast<const int32_t*>(k.positions);
  d.drafts = static_cast<const int32_t*>(k.drafts);
  d.out = static_cast<int32_t*>(k.out);
  d.num_seqs = seqs;
  d.steps = steps;
  d.parts = parts;
  return d;
}

void store_drafts(Shard& k, int step, int seqs, int steps) {
  for (int b = 0; b < seqs; ++b) {
    OK(onecat_memcpy_d2d_async(static_cast<int32_t*>(k.drafts) + b * steps + step, static_cast<int32_t*>(k.next) + b, 4, k.stream));
  }
}

struct Law {
  uint64_t total;
  int32_t words, drawn, place, unused;
  struct { float weight; int32_t id; } word[kListed];
};
static_assert(sizeof(Law) == 2072);

Law law_of(const Shard& k, int step, int b) { return k.get<Law>(onecat_word_lists_at(k.lists, ONECAT_WORDS_LAW, step, b), 1)[0]; }

struct Drawn {
  std::vector<int32_t> word;  // [step * kSeqs + b]
  std::vector<Law> law;       // the same
};

// -- what must come out -------------------------------------------------------------------------------------------------

void judge_drafts(const Drawn& got, const Case& c, const std::vector<std::vector<double>>& rough) {
  int bad_words = 0, missing = 0, wrong = 0, close = 0, laws = 0;
  double off = 0, lost = 0;
  int plain = 0;
  for (int step = 0; step < kSteps; ++step) for (int b = 0; b < kSeqs; ++b) {
    const int at = step * kSeqs + b, row = b * kPer + step;
    const Law& law = got.law[at];
    ++laws;
    std::set<int> named;
    for (int i = 0; i < kListed; ++i) {
      const int id = law.word[i].id;
      if (id < i / 64 * kHere || id >= (i / 64 + 1) * kHere || !named.insert(id).second) ++bad_words;
    }
    if (law.words != kListed || law.drawn != got.word[at] || law.place != c.positions[row] + 1) ++bad_words;
    if (bad_words > 0) continue;
    // By the small head, the four best of each card are always named: a block keeps four and a share eight.
    for (int card = 0; card < kShards; ++card) {
      std::vector<std::pair<double, int>> best(kHere);
      for (int w = 0; w < kHere; ++w) best[w] = {rough[at][card * kHere + w], card * kHere + w};
      std::partial_sort(best.begin(), best.begin() + 8, best.end(), std::greater<>());
      for (int i = 0; i < 4; ++i) {
        const bool sure = best[i].first > best[4].first + 0.05;
        if (sure && !named.count(best[i].second)) ++missing;
      }
    }
    std::vector<double> only(kWords, -INFINITY);
    for (int id : named) only[id] = c.of_drafter[row][id];
    const auto want = exact(only, c.seqs[b]);
    double top = 0, sum = 0;
    for (const Word& w : want) top = std::max(top, w.chance);
    for (int i = 0; i < kListed; ++i) sum += law.word[i].weight;
    size_t held = 0;
    for (int i = 0; i < kListed; ++i) {
      if (!(law.word[i].weight > 0)) continue;
      ++held;
      double its = 0;
      for (const Word& w : want) if (w.id == law.word[i].id) its = w.chance;
      off = std::max(off, std::fabs(law.word[i].weight / sum - its));
    }
    off = std::max(off, std::fabs(law.total / 1099511627776.0 / sum - 1));
    if (held != want.size()) ++wrong;
    const Choice ch = draft_choice(only, c.seqs[b], c.positions[row] + 1);
    if (ch.word != law.drawn) { if (ch.margin < kClose) ++close; else ++wrong; }
    if (b < 3 || b == 8) {  // the maker's own settings: how far the law lies from the whole head's
      double d = 0;
      for (const Word& w : exact(c.of_drafter[row], c.seqs[b])) {
        double mine = 0;
        for (const Word& v : want) if (v.id == w.id) mine = v.chance;
        d += std::max(0.0, w.chance - mine);
      }
      lost += d;
      ++plain;
    }
  }
  rule(bad_words == 0 && missing == 0 && wrong == 0 && close <= 1 && off < 1e-4,
       "drafts: %d laws, %d misnamed, %d of the best missing, %d wrong, %d within 1e-4, largest error of a chance %.1e; %.4f of the whole head's law left out on %d rows",
       laws, bad_words, missing, wrong, close, off, lost / plain, plain);
}

struct Expected {
  int word;
  double margin;
  bool may_overflow, must_overflow;
};

Expected expected(const Case& c, const std::vector<int32_t>& drafts, const Drawn& d, int b, int step, int steps, double slack) {
  const int row = b * kPer + step;
  const auto& scores = c.of_model[row];
  const auto& s = c.seqs[b];
  const double best = *std::max_element(scores.begin(), scores.end()), far = nats(s);
  Expected e{};
  int near[kShards] = {}, stay = 0;
  for (int w = 0; w < kWords; ++w) {
    near[w / kHere] += scores[w] >= best - far - slack - 0.01;
    stay += greedy(s) ? 0 : scores[w] >= best - far + 1e-3;
  }
  for (int n : near) e.may_overflow |= n > kRoom;
  int loose = 0;
  for (int w = 0; w < kWords; ++w) loose += greedy(s) ? 0 : scores[w] >= best - far - 1e-3;
  e.may_overflow |= loose > kHeld;
  e.must_overflow = stay > kHeld;
  const int place = c.positions[row] + 1;
  if (step == steps) {
    const Choice ch = choice(scores, s, place);
    e.word = ch.word;
    e.margin = greedy(s) ? INFINITY : ch.margin;
    return e;
  }
  std::vector<double> only(kWords, -INFINITY);
  const Law& law = d.law[step * kSeqs + b];
  for (int i = 0; i < law.words; ++i) only[law.word[i].id] = c.of_drafter[row][law.word[i].id];
  const Ruling r = ruling(scores, only, s, drafts[b * steps + step], place);
  e.word = r.word;
  e.margin = r.margin;
  return e;
}

struct Counts {
  int rows = 0, wrong = 0, close = 0, undecided = 0, kept = 0, asked = 0;
};

// The words of a check and what it says of them.
struct Said {
  std::vector<int32_t> word, status;
  bool operator==(const Said&) const = default;
};

void judge_check(Counts& n, const Said& got, const Case& c, const std::vector<int32_t>& drafts, const Drawn& d, int seqs,
                 int steps, const std::vector<double>& slack) {
  for (int b = 0; b < seqs; ++b) for (int step = 0; step <= steps; ++step) {
    const int mine = got.word[b * (steps + 1) + step], status = got.status[b * (steps + 1) + step];
    const Expected e = expected(c, drafts, d, b, step, steps, slack[b * kPer + step]);
    ++n.rows;
    if (status < 0 || status > 1 || mine < 0 || mine >= kWords) { ++n.wrong; continue; }
    if (status == 1) { if (e.may_overflow) ++n.undecided; else ++n.wrong; continue; }
    if (e.must_overflow) { ++n.wrong; continue; }
    if (step < steps) { ++n.asked; n.kept += mine == drafts[b * steps + step]; }
    if (mine == e.word) continue;
    if (e.margin < kClose) { ++n.close; continue; }
    ++n.wrong;
    std::printf("  sequence %d step %d of %d: %d, the reference says %d, margin %.2e\n", b, step, steps, mine, e.word, e.margin);
  }
}

// -- one card plays all four ---------------------------------------------------------------------------------------------

std::vector<int32_t> play_draft(std::vector<Shard>& four, int step, int seqs, const DraftTwist& twist = {}) {
  for (Shard& k : four) bring(k, step, seqs);
  for (int parts : {ONECAT_WORDS_PASS | ONECAT_WORDS_SEND, ONECAT_WORDS_TAKE}) for (Shard& k : four) {
    OnecatWordDraftDesc d = draft_desc(k, step, seqs, kSteps, parts);
    if (twist) twist(d);
    OK(onecat_word_lists_draft(k.lists, &d, k.stream));
  }
  OK(onecat_stream_sync(four[0].stream));
  const auto out = four[0].get<int32_t>(four[0].next, seqs);
  for (Shard& k : four) NEED(k.get<int32_t>(k.next, seqs) == out);
  return out;
}

Said said_by(const Shard& k, int rows) {
  return {k.get<int32_t>(k.out, rows), k.get<int32_t>(onecat_word_lists_at(k.lists, ONECAT_WORDS_STATUS, 0, 0), rows)};
}

Said play_check(std::vector<Shard>& four, int seqs, int steps, const CheckTwist& twist = {}) {
  for (Shard& k : four) fill(k.out, 0xAA, 4 * kRows);
  for (int parts : {ONECAT_WORDS_PASS | ONECAT_WORDS_SEND, ONECAT_WORDS_TAKE | ONECAT_WORDS_EXACT, int{ONECAT_WORDS_JUDGE}}) for (Shard& k : four) {
    OnecatWordCheckDesc d = check_desc(k, seqs, steps, parts);
    if (twist) twist(d);
    OK(onecat_word_lists_check(k.lists, &d, k.stream));
  }
  OK(onecat_stream_sync(four[0].stream));
  const Said out = said_by(four[0], seqs * (steps + 1));
  for (Shard& k : four) NEED(said_by(k, seqs * (steps + 1)) == out);
  return out;
}

// The rows of the model for a call with fewer sequences or steps, in the order the engine gives them.
void lay_rows(std::vector<Shard>& all, const Case& c, const std::vector<int32_t>& word, int seqs, int steps) {
  std::vector<uint16_t> rows;
  std::vector<int32_t> places, drafts;
  for (int b = 0; b < seqs; ++b) for (int s = 0; s <= steps; ++s) {
    const auto from = c.model.begin() + static_cast<size_t>(b * kPer + s) * kHidden;
    rows.insert(rows.end(), from, from + kHidden);
    places.push_back(c.positions[b * kPer + s]);
    if (s < steps) drafts.push_back(word[s * kSeqs + b]);
  }
  places.push_back(places.back() + 1);
  drafts.push_back(7);
  for (Shard& k : all) {
    OK(onecat_session_bind_thread(k.sess));
    bring_over(k.model, rows.data(), rows.size() * 2);
    bring_over(k.positions, places.data(), places.size() * 4);
    bring_over(k.drafts, drafts.data(), drafts.size() * 4);
  }
}

std::vector<int32_t> flat_drafts(const std::vector<int32_t>& word, int seqs, int steps) {
  std::vector<int32_t> d(seqs * steps);
  for (int b = 0; b < seqs; ++b) for (int s = 0; s < steps; ++s) d[b * steps + s] = word[s * kSeqs + b];
  return d;
}

// The small head's own scores in FP64, quantized here once more: 4 bits, a scale for 64 inputs.
std::vector<std::vector<double>> rough_scores(const std::vector<Shard>& all, const Case& c) {
  const int width = all[0].width;
  std::vector<std::vector<double>> out(kSteps * kSeqs, std::vector<double>(kWords));
  std::vector<std::vector<float>> small(kSteps * kSeqs, std::vector<float>(width));
  for (int step = 0; step < kSteps; ++step) for (int b = 0; b < kSeqs; ++b) for (int i = 0; i < width; ++i) {
    double sum = 0;
    const size_t row = static_cast<size_t>(b * kPer + step) * kHidden;
    for (int j = 0; j < kHidden; ++j) sum += half_to_double(all[0].small_projection[static_cast<size_t>(i) * kHidden + j]) * half_to_double(c.drafter[row + j]);
    small[step * kSeqs + b][i] = static_cast<float>(half_to_double(to_half(sum)));
  }
  std::vector<std::thread> work;
  for (int part = 0; part < 16; ++part) work.emplace_back([&, part] {
    std::vector<float> q(width);
    for (int w = part; w < kWords; w += 16) {
      const uint16_t* t = &all[w / kHere].small_table[static_cast<size_t>(w % kHere) * width];
      for (int g = 0; g < width; g += 64) {
        double top = 0;
        for (int i = 0; i < 64; ++i) top = std::max(top, std::fabs(half_to_double(t[g + i])));
        const double scale = half_to_double(to_half(top / 7));
        for (int i = 0; i < 64; ++i) q[g + i] = scale > 0 ? static_cast<float>(std::clamp(std::nearbyint(half_to_double(t[g + i]) / scale), -7.0, 7.0) * scale) : 0.0f;
      }
      for (size_t r = 0; r < small.size(); ++r) {
        double sum = 0;
        for (int i = 0; i < width; ++i) sum += static_cast<double>(q[i]) * small[r][i];
        out[r][w] = sum;
      }
    }
  });
  for (auto& t : work) t.join();
  return out;
}

void gather_scores(const std::vector<Shard>& all, Case& c) {
  for (auto [from, to] : {std::pair{&Shard::of_model, &c.of_model}, std::pair{&Shard::of_drafter, &c.of_drafter}}) {
    for (int r = 0; r < kRows; ++r) {
      std::vector<double> row;
      for (const Shard& k : all) row.insert(row.end(), (k.*from).begin() + static_cast<size_t>(r) * kHere, (k.*from).begin() + static_cast<size_t>(r + 1) * kHere);
      to->push_back(std::move(row));
    }
  }
}

// How far a card's best lower limit may lie under the best score, by row: twice the largest limit.
std::vector<double> slack_of(const std::vector<Shard>& all, const Case& c, std::vector<double>* sizes) {
  double limit = 0;
  for (const Shard& k : all) for (float v : k.get<float>(onecat_word_lists_at(k.lists, ONECAT_WORDS_LIMITS, 0, 0), kHere)) limit = std::max<double>(limit, v);
  std::vector<double> slack;
  for (int r = 0; r < kRows; ++r) {
    double size = 0;
    for (int j = 0; j < kHidden; ++j) { const double v = half_to_double(c.model[static_cast<size_t>(r) * kHidden + j]); size += v * v; }
    sizes->push_back(std::sqrt(size));
    slack.push_back(2 * limit * std::sqrt(size) * 1.001);
  }
  return slack;
}

// Every word of every row against its limits. After a check of all sequences and steps.
void judge_limits(const std::vector<Shard>& all, const Case& c, const std::vector<double>& sizes) {
  long above = 0, below = 0, bars = 0;
  double worst = 0, largest = 0, usual = 0;
  std::vector<double> error_share;
  for (const Shard& k : all) {
    const auto limits = k.get<float>(onecat_word_lists_at(k.lists, ONECAT_WORDS_LIMITS, 0, 0), kHere);
    const auto bar = k.get<float>(onecat_word_lists_at(k.lists, ONECAT_WORDS_BARS, 0, 0), kRows);
    for (int r = 0; r < kRows; ++r) {
      const auto upper = k.get<uint16_t>(onecat_word_lists_at(k.lists, ONECAT_WORDS_UPPER, r, 0), kHere);
      const auto& s = c.of_model[r];
      const double best = *std::max_element(s.begin(), s.end());
      if (!(bar[r] <= best)) ++bars;
      for (int w = 0; w < kHere; ++w) {
        const double up = half_to_double(upper[w]), off = limits[w] * sizes[r], mine = s[k.rank * kHere + w];
        if (!(up >= mine)) ++above;
        // FP16 rounded the upper limit up by less than one step of its size.
        const double step = std::ldexp(1.0, std::max(-24, std::ilogb(std::fabs(up) + 1e-30) - 10));
        if (!(up - 2.0001 * off - step <= mine)) ++below;
        if (off > 0) worst = std::max(worst, std::fabs(up - off - mine) / (off + step));
        largest = std::max(largest, off);
        usual += off;
      }
    }
  }
  rule(above == 0 && below == 0 && bars == 0 && worst <= 1.0,
       "limits: %.1f million scores, %ld above, %ld below, %ld bars too high; the largest error is %.2f of its limit; limits mean %.2f, largest %.2f",
       1e-6 * kRows * kWords, above, below, bars, worst, usual / kRows / kWords, largest);
}

void one_card(Case& c, const char* weights, const std::string& dir, bool few, bool bench) {
  OnecatSession sess;
  OK(onecat_session_create(0, &sess));
  std::vector<Shard> four(kShards);
  void* lists[kShards];
  for (int i = 0; i < kShards; ++i) {
    four[i].sess = sess;
    four[i].stream = onecat_session_compute_stream(sess);
    four[i].rank = i;
    four[i].load(weights, dir, c);
    lists[i] = four[i].lists;
  }
  OK(onecat_word_lists_link_local(lists));
  gather_scores(four, c);
  std::vector<double> sizes;
  const std::vector<double> slack = slack_of(four, c, &sizes);

  // Drafts, all twelve and then fewer: the same words.
  Drawn d;
  auto draw_all = [&](int seqs) {
    std::vector<int32_t> word(kSteps * kSeqs, -9);
    for (int step = 0; step < kSteps; ++step) {
      const auto got = play_draft(four, step, seqs);
      std::copy(got.begin(), got.end(), word.begin() + step * kSeqs);
    }
    return word;
  };
  auto laws = [&](const Shard& k) {
    std::vector<Law> law(kSteps * kSeqs);
    for (int step = 0; step < kSteps; ++step) for (int b = 0; b < kSeqs; ++b) law[step * kSeqs + b] = law_of(k, step, b);
    return law;
  };
  auto same_laws = [&](const std::vector<Law>& a, const std::vector<Law>& b) { return std::memcmp(a.data(), b.data(), a.size() * sizeof(Law)) == 0; };
  bool same = true;
  d.word = draw_all(kSeqs);
  for (int seqs : few ? std::vector<int>{1} : std::vector<int>{1, 2, 3, 5, 8, 9, 11}) {
    const auto word = draw_all(seqs);
    for (int step = 0; step < kSteps; ++step) for (int b = 0; b < seqs; ++b) same &= word[step * kSeqs + b] == d.word[step * kSeqs + b];
  }
  same &= draw_all(kSeqs) == d.word;
  d.law = laws(four[0]);
  for (Shard& k : four) same &= same_laws(laws(k), d.law);
  if (!few) for (int i = 0; i < 3; ++i) same &= draw_all(kSeqs) == d.word && same_laws(laws(four[i]), d.law);
  rule(same, "drafts: the same bits on repeats, for every number of sequences and in all four laws");
  judge_drafts(d, c, rough_scores(four, c));

  // Checks of every shape.
  Counts n;
  Said whole;
  for (int steps = few ? kSteps : 1; steps <= kSteps; ++steps) for (int seqs = 1; seqs <= kSeqs; seqs += few ? kSeqs - 1 : 1) {
    lay_rows(four, c, d.word, seqs, steps);
    const auto got = play_check(four, seqs, steps);
    judge_check(n, got, c, flat_drafts(d.word, seqs, steps), d, seqs, steps, slack);
    if (steps == kSteps && seqs == kSeqs) whole = got;
  }
  rule(n.wrong == 0 && n.close * 50 <= n.rows && n.undecided > 0 && n.kept > 0 && n.kept < n.asked,
       "checks of every shape: %d rows, %d wrong, %d within 1e-4, %d with lists that were cut short; %d of %d drafts kept", n.rows, n.wrong, n.close, n.undecided,
       n.kept, n.asked);
  judge_limits(four, c, sizes);
  if (!few) {
    same = true;
    for (int i = 0; i < 5; ++i) same &= play_check(four, kSeqs, kSteps) == whole;
    rule(same, "checks: the same words on five repeats");
    const auto drafts = flat_drafts(d.word, kSeqs, kSteps);
    const std::pair<const char*, CheckTwist> wrongs[] = {
        {"the places one on", [](auto& x) { ++x.positions; }},
        {"another sequence's seed and filters", [](auto& x) { ++x.seqs; }},
        {"other drafts than were drawn", [](auto& x) { ++x.drafts; }},
        {"states of the row behind", [](auto& x) { x.input = static_cast<const char*>(x.input) + kHidden * 2; x.num_seqs = kSeqs - 1; }}};
    for (auto& [name, twist] : wrongs) {
      const auto bad = play_check(four, kSeqs, kSteps, twist);
      int differ = 0, refused = 0;
      for (int r = 0; r < (kSeqs - 1) * kPer; ++r) { differ += bad.word[r] != whole.word[r] || bad.status[r] != whole.status[r]; refused += bad.status[r] == 2; }
      rule(differ > 0, "wrong on purpose, %s: %d rows differ, %d of them say that the law is not the draft's", name, differ, refused);
    }
    rule(play_check(four, kSeqs, kSteps) == whole, "and the right call again");
  }
  if (bench) {
    const std::vector<OnecatSharedNoiseSeq> usual(kSeqs + 1, ask(1, .005, 1, -1));
    for (Shard& k : four) bring_over(k.seqs, usual.data(), usual.size() * sizeof(usual[0]));
    OnecatEvent t0, t1;
    OK(onecat_event_create(sess, true, &t0));
    OK(onecat_event_create(sess, true, &t1));
    // One stage at a time, all four shards on this card one behind the other: no card waits for another.
    auto clock = [&](const std::vector<std::function<void(Shard&)>>& stages, std::vector<double>& us) {
      us.assign(stages.size(), 0);
      constexpr int kLaps = 40;
      for (int lap = -3; lap < kLaps; ++lap) for (size_t i = 0; i < stages.size(); ++i) {
        float t = 0;  // of the slowest shard: the others wait for it
        for (Shard& k : four) {
          OK(onecat_event_record(t0, k.stream));
          stages[i](k);
          OK(onecat_event_record(t1, k.stream));
          OK(onecat_stream_sync(k.stream));
          float mine = 0;
          OK(onecat_event_elapsed_us(t0, t1, &mine));
          t = std::max(t, mine);
        }
        if (lap >= 0) us[i] += t / kLaps;
      }
    };
    std::vector<double> us;
    for (int seqs : {1, 2, 4, 12}) {
      lay_rows(four, c, d.word, seqs, kSteps);
      std::vector<std::function<void(Shard&)>> stages;
      for (int part : {ONECAT_WORDS_PASS, ONECAT_WORDS_SEND, ONECAT_WORDS_TAKE}) stages.push_back([=](Shard& k) {
        const auto x = draft_desc(k, 1, seqs, kSteps, part);
        OK(onecat_word_lists_draft(k.lists, &x, k.stream));
      });
      for (int part : {ONECAT_WORDS_PASS, ONECAT_WORDS_SEND, ONECAT_WORDS_TAKE, ONECAT_WORDS_EXACT, ONECAT_WORDS_JUDGE}) stages.push_back([=](Shard& k) {
        const auto x = check_desc(k, seqs, kSteps, part);
        OK(onecat_word_lists_check(k.lists, &x, k.stream));
      });
      void *vals = four[0].room(size_t{4} * 32 * seqs * kPer), *ids = four[0].room(size_t{4} * 32 * seqs * kPer);
      for (int rows : {seqs, seqs * kPer}) stages.push_back([=](Shard& k) {
        OnecatLmHeadQpnDesc x{};
        x.input = k.model;
        x.codes = k.codes;
        x.scales_f16 = k.scales;
        x.fp16_weight = k.weight;
        x.out_vals = static_cast<float*>(vals);
        x.out_ids = static_cast<int32_t*>(ids);
        x.m = std::min(rows, 32);
        x.n = kHere;
        x.k = kHidden;
        x.vocab_offset = k.rank * kHere;
        OK(onecat_lm_head_int8_qpn8_topk_sm70(&x, 32, k.stream));
      });
      // Words the exact stage scores: those whose upper limit reaches the line, on this row's fullest card and in all.
      std::printf("%2d sequences, words to score exactly, fullest card / all cards:", seqs);
      play_check(four, seqs, kSteps);
      for (int r = 0; r < std::min(8, seqs * kPer); ++r) {
        int most = 0, all = 0;
        for (Shard& k : four) {
          const double line = k.get<float>(onecat_word_lists_at(k.lists, ONECAT_WORDS_BARS, 0, 0), kRows)[r] + std::log(.005) - 0.002;
          int n = 0;
          for (uint16_t h : k.get<uint16_t>(onecat_word_lists_at(k.lists, ONECAT_WORDS_UPPER, r, 0), kHere)) n += half_to_double(h) >= line;
          most = std::max(most, n);
          all += n;
        }
        std::printf(" %d/%d", most, all);
      }
      std::puts("");
      clock(stages, us);
      std::printf("%2d sequences, us: draft: rough %.1f, exact and send %.1f, draw %.1f = %.1f | check of %d rows: rough %.1f, bar %.1f + %.1f, exact %.1f, verdict %.1f = %.1f"
                  " | INT8 best 32: %d rows %.1f, %d rows %.1f\n",
                  seqs, us[0], us[1], us[2], us[0] + us[1] + us[2], seqs * kPer, us[3], us[4], us[5], us[6], us[7], us[3] + us[4] + us[5] + us[6] + us[7], seqs,
                  us[8], std::min(32, seqs * kPer), us[9]);
      std::fflush(stdout);
    }
    onecat_event_destroy(t0);
    onecat_event_destroy(t1);
  }
  for (Shard& k : four) onecat_word_lists_destroy(k.lists);
  onecat_session_destroy(sess);
}

// -- four cards ---------------------------------------------------------------------------------------------------------

void whole_round(Shard& k, int seqs, int steps) {
  for (int step = 0; step < steps; ++step) {
    bring(k, step, seqs);
    const auto x = draft_desc(k, step, seqs, steps, 0);
    OK(onecat_word_lists_draft(k.lists, &x, k.stream));
    store_drafts(k, step, seqs, steps);
  }
  const auto y = check_desc(k, seqs, steps, 0);
  OK(onecat_word_lists_check(k.lists, &y, k.stream));
}

void four_cards(Case& c, const char* weights, const std::string& dir, bool bench) {
  std::vector<Shard> cards(kShards);
  OnecatSession sess[kShards];
  OnecatComm comm[kShards];
  for (int i = 0; i < kShards; ++i) {
    OK(onecat_session_create(i, &sess[i]));
    cards[i].sess = sess[i];
    cards[i].stream = onecat_session_compute_stream(sess[i]);
    cards[i].rank = i;
  }
  OK(onecat_comm_create_local_p2p(sess, kShards, comm));
  auto all = [&](const std::function<void(Shard&)>& f) {
    std::vector<std::thread> t;
    for (Shard& k : cards) t.emplace_back([&] { OK(onecat_session_bind_thread(k.sess)); f(k); });
    for (auto& x : t) x.join();
  };
  all([&](Shard& k) {
    k.comm = comm[k.rank];
    k.load(weights, dir, c);
    OK(onecat_word_lists_link(k.lists, k.comm));
  });
  gather_scores(cards, c);
  std::vector<double> sizes;
  const std::vector<double> slack = slack_of(cards, c, &sizes);
  Said earlier;
  auto judge = [&](const char* name) {
    std::vector<Said> got(kShards);
    std::vector<std::vector<int32_t>> drafts(kShards);
    std::vector<std::vector<Law>> laws(kShards, std::vector<Law>(kSteps * kSeqs));
    all([&](Shard& k) {
      OK(onecat_stream_sync(k.stream));
      got[k.rank] = said_by(k, kRows);
      drafts[k.rank] = k.get<int32_t>(k.drafts, kSeqs * kSteps);
      for (int step = 0; step < kSteps; ++step) for (int b = 0; b < kSeqs; ++b) laws[k.rank][step * kSeqs + b] = law_of(k, step, b);
      fill(k.out, 0xAA, 4 * kRows);
      fill(k.drafts, 0xAA, 4 * kSeqs * kSteps);
    });
    int apart = 0;
    for (int i = 1; i < kShards; ++i) apart += !(got[i] == got[0]) || drafts[i] != drafts[0] || std::memcmp(laws[i].data(), laws[0].data(), laws[0].size() * sizeof(Law)) != 0;
    Drawn d{{}, laws[0]};
    for (int step = 0; step < kSteps; ++step) for (int b = 0; b < kSeqs; ++b) d.word.push_back(drafts[0][b * kSteps + step]);
    if (earlier.word.empty()) judge_drafts(d, c, rough_scores(cards, c));
    Counts n;
    judge_check(n, got[0], c, drafts[0], d, kSeqs, kSteps, slack);
    const bool same = earlier.word.empty() || earlier == got[0];
    earlier = got[0];
    rule(n.wrong == 0 && n.close <= 1 && apart == 0 && same, "%s: %d rows, %d wrong, %d within 1e-4, %d cut short, %d of %d drafts kept, %d cards apart%s", name, n.rows,
         n.wrong, n.close, n.undecided, n.kept, n.asked, apart, same ? "" : ", NOT THE WORDS OF THE RUN BEFORE");
  };
  all([&](Shard& k) { whole_round(k, kSeqs, kSteps); });
  judge("four cards");
  judge_limits(cards, c, sizes);
  std::vector<OnecatGraphCache> graph(kShards);
  all([&](Shard& k) {
    OK(onecat_graph_cache_create(k.sess, &graph[k.rank]));
    OK(onecat_graph_begin_capture(graph[k.rank], k.stream));
    whole_round(k, kSeqs, kSteps);
    OK(onecat_graph_end_capture(graph[k.rank], 1, k.stream));
    for (int i = 0; i < 200; ++i) OK(onecat_graph_launch(graph[k.rank], 1, k.stream));
  });
  judge("four cards, captured graph, 200th replay");
  if (bench) {
    const std::vector<OnecatSharedNoiseSeq> usual(kSeqs + 1, ask(1, .005, 1, -1));
    all([&](Shard& k) { bring_over(k.seqs, usual.data(), usual.size() * sizeof(usual[0])); });
    for (int seqs : {1, 2, 4, 12}) for (int lap = 0; lap < 3; ++lap) {
      float draft[kShards], check[kShards];
      all([&](Shard& k) {
        OnecatEvent t0, t1, t2;
        for (OnecatEvent* e : {&t0, &t1, &t2}) OK(onecat_event_create(k.sess, true, e));
        const auto x = draft_desc(k, 1, seqs, kSteps, 0);
        const auto y = check_desc(k, seqs, kSteps, 0);
        for (auto [key, what] : {std::pair{0, 0}, std::pair{1, 1}}) {
          if (lap > 0) break;
          OK(onecat_graph_begin_capture(graph[k.rank], k.stream));
          if (what == 0) OK(onecat_word_lists_draft(k.lists, &x, k.stream)); else OK(onecat_word_lists_check(k.lists, &y, k.stream));
          OK(onecat_graph_end_capture(graph[k.rank], 100 * seqs + key, k.stream));
        }
        for (int i = 0; i < 20; ++i) OK(onecat_graph_launch(graph[k.rank], 100 * seqs, k.stream));
        OK(onecat_event_record(t0, k.stream));
        for (int i = 0; i < 200; ++i) OK(onecat_graph_launch(graph[k.rank], 100 * seqs, k.stream));
        OK(onecat_event_record(t1, k.stream));
        for (int i = 0; i < 200; ++i) OK(onecat_graph_launch(graph[k.rank], 100 * seqs + 1, k.stream));
        OK(onecat_event_record(t2, k.stream));
        OK(onecat_stream_sync(k.stream));
        OK(onecat_event_elapsed_us(t0, t1, &draft[k.rank]));
        OK(onecat_event_elapsed_us(t1, t2, &check[k.rank]));
        for (OnecatEvent e : {t0, t1, t2}) onecat_event_destroy(e);
      });
      std::printf("four cards, %2d sequences, lap %d, slowest card: a draft %.1f us, a check of %d rows %.1f us; three drafts and a check %.1f us\n", seqs, lap,
                  *std::max_element(draft, draft + 4) / 200, seqs * kPer, *std::max_element(check, check + 4) / 200,
                  *std::max_element(draft, draft + 4) * 3 / 200 + *std::max_element(check, check + 4) / 200);
    }
  }
  all([&](Shard& k) { onecat_word_lists_destroy(k.lists); });
}

}  // namespace

int main(int argc, char** argv) {
  int cards = 1;
  bool bench = false, few = false;
  std::vector<const char*> files;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--bench") bench = true;
    else if (a == "--few") few = true;
    else if (a == "--cards" && i + 1 < argc) cards = std::atoi(argv[++i]);
    else files.push_back(argv[i]);
  }
  int have = 0;
  if (files.size() != 3 || cudaGetDeviceCount(&have) != cudaSuccess || have < cards) {
    std::printf("SKIP: the weights, the small head and the recorded states are needed, and %d cards of %d\n", cards, have);
    return 77;
  }
  Case c = make_case(files[2]);
  if (cards == 4) four_cards(c, files[0], files[1], bench); else one_card(c, files[0], files[1], few, bench);
  std::puts(g_ok ? "HOLDS" : "FAILS");
  return g_ok ? 0 : 1;
}
