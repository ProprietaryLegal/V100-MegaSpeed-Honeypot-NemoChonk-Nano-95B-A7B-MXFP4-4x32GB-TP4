// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// TP4 confidence, captured pinned D2H, shrink metadata and greedy sync.
// Build with nvcc -std=c++17 -arch=sm_70 -Icsrc/core/include, link
// lib1cat_sm70.
// ./test_kstop_tp4 PACK OFFSETS small|check|time, offsets via
// kstop_head_offsets.sh. Scale real head rows to exercise each stop. These are
// not recorded activations.
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "onecat/comm.h"
#include "onecat/ops.h"
#include "onecat/runtime.h"

namespace {
constexpr int P = 4, H = 3072, V = 65536, K = 5;
constexpr double threshold[] = {.30, .45, .90, .95};
#define REQUIRE(x)                                        \
  do {                                                    \
    if (!(x)) {                                           \
      std::fprintf(stderr, "FAIL %d %s\n", __LINE__, #x); \
      std::_Exit(1);                                      \
    }                                                     \
  } while (0)
#define OK(x)                                               \
  do {                                                      \
    if ((x) != ONECAT_OK) {                                 \
      std::fprintf(stderr, "FAIL %d %s %s\n", __LINE__, #x, \
                   onecat_last_error());                    \
      std::_Exit(2);                                        \
    }                                                       \
  } while (0)
struct Rank {
  OnecatSession sess;
  OnecatStream st;
  OnecatComm comm;
  void* ll = nullptr;
  OnecatGraphCache graph;
  OnecatEvent start, stop;
  std::vector<void*> owned;
  half *weight, *scales, *input, *scores, *seed;
  unsigned char* codes;
  int *words, *winner, *meta, *sync, *control;
  float *local, *all, *ws, *peak, *host;
  std::vector<half> captured;
  std::vector<float> pairs;
  std::vector<int> baseline, actual;
  int width;
  float us;
  template <class T>
  T* alloc(size_t n) {
    void* p;
    OK(onecat_vram_alloc(sess, n * sizeof(T), &p));
    owned.push_back(p);
    return static_cast<T*>(p);
  }
  template <class T>
  std::vector<T> read(T* p, size_t n) {
    std::vector<T> h(n);
    OK(onecat_memcpy_d2h_async(h.data(), p, n * sizeof(T), st));
    OK(onecat_stream_sync(st));
    return h;
  }
  void init(const std::vector<half>& w) {
    OK(onecat_p2p_ll_init(comm, &ll));
    REQUIRE(ll && onecat_comm_has_nvlink_p2p(comm));
    OK(onecat_graph_cache_create(sess, &graph));
    OK(onecat_event_create(sess, true, &start));
    OK(onecat_event_create(sess, true, &stop));
    weight = alloc<half>(w.size());
    codes = alloc<unsigned char>(w.size() / 2);
    scales = alloc<half>(w.size() / 64);
    input = alloc<half>(K * H);
    seed = alloc<half>(H);
    scores = alloc<half>(K * V);
    words = alloc<int>(2 * (K + 1));
    winner = alloc<int>(1);
    meta = alloc<int>(41);
    control = alloc<int>(40);
    sync = alloc<int>(K + 3);
    local = alloc<float>(2);
    all = alloc<float>(2 * P);
    OK(onecat_pinned_alloc(reinterpret_cast<void**>(&host), 8 * P));
    ws = alloc<float>(256);
    peak = alloc<float>(1);
    OK(onecat_memcpy_h2d_async(weight, w.data(), w.size() * 2, st));
    OK(onecat_int4_qpn4_quant_pack_fp16(weight, codes, scales, V, H, st));
    OK(onecat_stream_sync(st));
  }
  void head(int r, int j, bool use) {
    OnecatLmHeadQpnDesc d{input + j * H, codes, scales, weight, nullptr, peak,
                          winner,        1,     V,      H,      r * V,   P * V};
    if (use)
      OK(onecat_lm_head_int4_qpn4_certify_scores(&d, scores + j * V, st));
    else
      OK(onecat_lm_head_int4_qpn4_certify_fp16_sm70(&d, st));
    int* tok = control + 37;
    OK(onecat_p2p_ll_top1x(ll, peak, winner, tok, nullptr, 1, st));
    if (!j) {
      OnecatMtpPrepRoundDesc q{meta,
                               control,
                               control + 6,
                               control + 12,
                               control + 24,
                               control + 25,
                               control + 27,
                               control + 18,
                               control + 28,
                               control + 29,
                               control + 30,
                               control + 31,
                               control + 32,
                               words,
                               input,
                               tok,
                               seed,
                               1,
                               1,
                               5,
                               H};
      OK(onecat_mtp_prep_round(&q, st));
    } else {
      OnecatMtpAdvanceDesc q{meta,
                             tok,
                             control + 28,
                             control,
                             words,
                             control + 29,
                             control + 30,
                             control + 31,
                             1,
                             1,
                             K,
                             j};
      OK(onecat_mtp_advance_draft(&q, st));
    }
    if (use && j + 1 < K) {
      OK(onecat_mtp_draft_mass(scores + j * V, tok, r * V, ws, local, nullptr,
                               1, st));
      OK(onecat_p2p_ll_top1x(ll, local, nullptr, nullptr, all, 1, st));
      OK(onecat_memcpy_d2h_async(host, all, 8 * P, st));
    }
  }
  void capture(int r) {
    for (int k = 1; k <= K; k++) {
      OK(onecat_graph_begin_capture(graph, st));
      for (int j = 0; j < k; j++) head(r, j, false);
      OK(onecat_graph_end_capture(graph, 10 + k, st));
      OK(onecat_graph_begin_capture(graph, st));
      head(r, k - 1, true);
      OK(onecat_graph_end_capture(graph, k, st));
      OK(onecat_graph_begin_capture(graph, st));
      OK(onecat_memcpy_d2d_async(words + K + 1, words, 4 * k, st));
      OK(onecat_mtp_greedy_prep_sync(meta, words, sync, K + 1, 1, k, st));
      OK(onecat_graph_end_capture(graph, 20 + k, st));
    }
  }
  int choose(bool save) {
    double product = 1;
    for (int k = 1; k <= K; ++k) {
      OK(onecat_graph_launch(graph, k, st));
      if (k == K) break;
      OK(onecat_stream_sync(st));
      if (save) pairs.insert(pairs.end(), host, host + P * 2);
      double chosen = -INFINITY;
      for (int i = 0; i < P; i++)
        chosen = std::max(chosen, double(host[2 * i + 1]));
      double sum = 0;
      for (int i = 0; i < P; i++) sum += std::exp(host[2 * i] - chosen);
      REQUIRE(std::isfinite(sum) && sum >= 1);
      product /= sum;
      if (product < threshold[k - 1]) return k;
    }
    return K;
  }
  void release() {
    onecat_event_destroy(start);
    onecat_event_destroy(stop);
    onecat_graph_cache_destroy(graph);
    OK(onecat_pinned_free(host));
    onecat_p2p_ll_release(ll);
    for (void* p : owned) onecat_vram_free(sess, p);
  }
};
Rank ranks[P];
template <class F>
void each(F f) {
  std::array<std::thread, P> threads;
  for (int r = 0; r < P; ++r)
    threads[r] = std::thread([&, r] {
      OK(onecat_session_bind_thread(ranks[r].sess));
      f(ranks[r], r);
    });
  for (auto& t : threads) t.join();
}

using Examples = std::array<std::vector<half>, P>;
std::vector<half> inputs(const Examples& rows, int k, int cut) {
  std::vector<half> x(k * H);
  for (int j = 0; j < k; ++j) {
    const bool weak = j == k - cut;
    const auto& row = rows[weak ? j % P : 2 * (j % 2)];
    double sum = 0;
    for (auto h : row) sum += std::pow(double(__half2float(h)), 2);
    REQUIRE(std::isfinite(sum) && sum > 0);
    // Use separated peaks for the strong prefix and a weak final proposal.
    double scale = (weak ? .02 : 8.) * std::sqrt(H / sum);
    for (int i = 0; i < H; ++i)
      x.at(j * H + i) = __float2half(__half2float(row.at(i)) * scale);
  }
  return x;
}

void check(const Examples& rows, int k) {
  auto x = inputs(rows, K, k < K ? K - k + 1 : 0);
  std::array<int, 41> m{};
  for (int i = 0; i < 6; i++) {
    m[6 + i] = 4096 + i;
    m[12 + i] = 128 + i;
    m[18 + i] = i + 1;
  }
  m[24] = 4102;
  m[26] = 6;
  m[28] = 0;
  for (int i = 0; i < 4; i++) {
    m[29 + i] = 4096 + i;
    m[33 + i] = 128 + i;
    m[37 + i] = 4097 + i;
  }
  each([&](Rank& a, int) {
    OK(onecat_memcpy_h2d_async(a.input, x.data(), x.size() * 2, a.st));
    OK(onecat_memcpy_h2d_async(a.meta, m.data(), m.size() * 4, a.st));
    OK(onecat_graph_launch(a.graph, 10 + k, a.st));
    a.baseline = a.read(a.words, k);
    a.pairs.clear();
    a.width = a.choose(true);
    if (a.width != k) {
      std::fprintf(stderr, "expected K=%d got K=%d, final logZ and score", k,
                   a.width);
      for (auto f : a.pairs) std::fprintf(stderr, " %.6f", f);
      std::fprintf(stderr, "\n");
    }
    REQUIRE(a.width == k);
    if (k < K) {
      int len = 4097 + k, n = k + 1;
      OK(onecat_memcpy_h2d_async(a.control + 24, &len, 4, a.st));
      OK(onecat_memcpy_h2d_async(a.control + 26, &n, 4, a.st));
      OK(onecat_memcpy_d2d_async(a.meta + 4 * n + 4, a.meta + 28, 4, a.st));
    }
    OK(onecat_graph_launch(a.graph, 20 + k, a.st));
    a.actual = a.read(a.words, k);
    a.captured = a.read(a.scores, k * V);
    auto s = a.read(a.sync, k + 3);
    auto c = a.read(a.control, 28);
    REQUIRE(s[k + 1] == k && s[k + 2] == 0 && c[24] == 4097 + k &&
            c[26] == k + 1);
    REQUIRE(std::equal(c.begin() + 1, c.begin() + k + 1, a.actual.begin()));
    for (int i = 0; i <= k; i++)
      REQUIRE(c[i + 6] == 4096 + i && c[i + 12] == 128 + i &&
              c[i + 18] == i + 1);
    OK(onecat_memcpy_h2d_async(a.meta, m.data(), m.size() * 4, a.st));
    OK(onecat_stream_sync(a.st));
  });
  const auto& ref = ranks[0];
  for (const auto& a : ranks)
    REQUIRE(a.baseline == ref.baseline && a.actual == ref.baseline &&
            a.pairs == ref.pairs);
  double product = 1;
  for (int j = 0; j < k && j < K - 1; j++) {
    int word = ref.baseline[j];
    REQUIRE(word >= 0 && word < P * V);
    double chosen = __half2float(ranks[word / V].captured[j * V + word % V]);
    double sum = 0;
    for (int r = 0; r < P; r++) {
      double z = 0;
      for (int i = 0; i < V; i++)
        z += std::exp(double(__half2float(ranks[r].captured[j * V + i])) -
                      chosen);
      int off = 2 * (P * j + r);
      REQUIRE(z > 0 && std::abs(ref.pairs[off] - chosen - std::log(z)) < .0001);
      REQUIRE(ref.pairs[off + 1] == (word / V == r ? chosen : -INFINITY));
      sum += z;
    }
    product /= sum;
    REQUIRE((product < threshold[j]) == (j + 1 == k));
  }
  printf("PASS all four ranks k=%d cumulative=%.8g rows=%d\n", k, product,
         k + 1);
}
void timing(int k) {
  constexpr int n = 128;
  for (int lap = 0; lap < 4; lap++)
    for (int arm : {lap & 1, 1 - (lap & 1)}) {
      each([&](Rank& a, int) {
        auto invoke = [&]() {
          if (arm)
            REQUIRE(a.choose(false) == k);
          else
            OK(onecat_graph_launch(a.graph, 10 + k, a.st));
        };
        for (int j = 0; j < 12; j++) invoke();
        OK(onecat_event_record(a.start, a.st));
        for (int j = 0; j < n; j++) invoke();
        OK(onecat_event_record(a.stop, a.st));
        OK(onecat_event_sync(a.stop));
        OK(onecat_event_elapsed_us(a.start, a.stop, &a.us));
      });
      float us = 0;
      for (auto& a : ranks) us = std::max(a.us, us);
      printf("k%d lap%d arm%d %.4f us\n", k, lap, arm, us / n);
    }
}
}  // namespace
int main(int argc, char** argv) {
  REQUIRE(argc == 4);
  std::string mode = argv[3];
  bool bench = mode == "time", host = mode == "host";
  REQUIRE(host || bench || mode == "small" || mode == "check");
  std::ifstream offsets(argv[2]);
  Examples examples;
  std::array<std::vector<half>, P> weights;
  for (int r = 0; r < P; ++r) {
    long long off;
    REQUIRE(offsets >> off && off > 0);
    std::ifstream file(
        std::string(argv[1]) + "/rank" + std::to_string(r) + ".1cw",
        std::ios::binary);
    REQUIRE(file.seekg(off + H * 2 * (13761 + r)));
    examples[r].resize(H);
    REQUIRE(file.read(reinterpret_cast<char*>(examples[r].data()), H * 2));
    if (!host) {
      weights[r].resize(H * V);
      REQUIRE(file.seekg(off));
      REQUIRE(file.read(reinterpret_cast<char*>(weights[r].data()), H * V * 2));
    }
  }
  if (host) {
    for (int i = 1; i <= K; i++)
      REQUIRE(inputs(examples, K, K - i).size() == K * H);
    return 0;
  }
  OnecatSession sessions[P];
  OnecatComm comms[P];
  for (int r = 0; r < P; ++r) {
    OK(onecat_session_create(r, &sessions[r]));
    ranks[r].sess = sessions[r];
    ranks[r].st = onecat_session_compute_stream(sessions[r]);
  }
  OK(onecat_comm_create_local_p2p(sessions, P, comms));
  for (int r = 0; r < P; ++r) ranks[r].comm = comms[r];
  each([&](Rank& a, int r) {
    a.init(weights[r]);
    a.capture(r);
  });
  for (int k = 1; k <= K; k++) {
    if (mode == "small" && k != 1 && k != K) continue;
    check(examples, k);
    if (bench) timing(k);
  }
  each([](Rank& a, int) { a.release(); });
  for (auto c : comms) onecat_comm_destroy(c);
  for (auto s : sessions) onecat_session_destroy(s);
}
