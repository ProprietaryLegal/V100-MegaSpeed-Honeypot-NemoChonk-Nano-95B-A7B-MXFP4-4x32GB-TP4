// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <pthread.h>
#include <string>
#include <thread>
#include <vector>

#include "onecat/comm.h"
#include "onecat/ops.h"
#include "onecat/ops_attention_decode.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

namespace {
using H = __half;
constexpr int R = 4, D = 3072, Q = 1024, K = 2048, P = 16;
#define REQUIRE(x)                                              \
  do {                                                          \
    if (!(x)) {                                                 \
      std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); \
      std::fflush(stderr);                                      \
      std::_Exit(1);                                            \
    }                                                           \
  } while (0)
#define CU(x)                                               \
  do {                                                      \
    const auto rc = (x);                                    \
    if (rc != cudaSuccess) {                                \
      std::fprintf(stderr, "%s\n", cudaGetErrorString(rc)); \
      REQUIRE(rc == cudaSuccess);                           \
    }                                                       \
  } while (0)
#define ST(x)                                            \
  do {                                                   \
    const auto rc = (x);                                 \
    if (rc != ONECAT_OK) {                               \
      std::fprintf(stderr, "%s\n", onecat_last_error()); \
      REQUIRE(rc == ONECAT_OK);                          \
    }                                                    \
  } while (0)

struct Pool {
  std::vector<void*> items;
  template <typename T>
  T* alloc(size_t n) {
    T* p;
    CU(cudaMalloc(&p, n * sizeof(T)));
    items.push_back(p);
    CU(cudaMemset(p, 0xff, n * sizeof(T)));
    return p;
  }
  template <typename T>
  T* put(const std::vector<T>& v) {
    auto p = alloc<T>(v.size());
    CU(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
  }
  ~Pool() {
    for (auto p : items) CU(cudaFree(p));
  }
};
template <typename T>
std::vector<T> read(const T* p, size_t n) {
  std::vector<T> v(n);
  CU(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}
struct Board {
  OnecatComm comm[R]{};
  float elapsed[R]{};
  pthread_barrier_t barrier;
  Board() { REQUIRE(!pthread_barrier_init(&barrier, nullptr, R)); }
  ~Board() { REQUIRE(!pthread_barrier_destroy(&barrier)); }
  void meet() {
    const auto rc = pthread_barrier_wait(&barrier);
    REQUIRE(rc == 0 || rc == PTHREAD_BARRIER_SERIAL_THREAD);
  }
};

constexpr int Rows = 4096, Words = K * 2 + 1;
using Ids = std::vector<int>;
using Vec = std::vector<float>;
template <typename T>
std::vector<T> load(const std::string& path, size_t size) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file || file.tellg() != std::streamoff(size * sizeof(T))) {
    std::fprintf(stderr, "Bad tensor %s\n", path.c_str());
    std::exit(2);
  }
  file.seekg(0);
  std::vector<T> data(size);
  REQUIRE(file.read(reinterpret_cast<char*>(data.data()), size * sizeof(T)));
  return data;
}

struct Inputs {
  int rank, m, seqs, pages, slots;
  Ids seq, len, pos, table, picks;
  std::vector<Ids> want;
  Inputs(std::string folder, int r, int n, bool boundary, int prefix = 0)
      : rank(r),
        m(n),
        seqs(boundary ? 2 : 1),
        pages((prefix + n + P - 1) / P),
        slots(((pages + 3) / 4) * P * seqs),
        seq(n),
        len(seqs, prefix + n),
        pos(n),
        table(pages * seqs),
        picks(load<int>(folder + "/32-picks.bin", Rows * K)),
        want(n) {
    std::iota(table.begin(), table.end(), 0);
    std::iota(pos.begin(), pos.end(), prefix);
    if (prefix) {
      REQUIRE(!boundary && prefix + n == Rows);
      picks.erase(picks.begin(), picks.begin() + prefix * K);
    }
    if (boundary) {
      // Split at an odd row. Keep each chat's first picks, exercise a separate
      // prefix page, then give adjacent rows disjoint sets of recorded keys.
      int cut = 53;
      len[0] = cut;
      len[1] = m - cut;
      for (int b = 0; b < pages; ++b)
        table[pages + b] = b + 4 * ((pages + 3) / 4);
      for (int i = cut; i < n; ++i) {
        seq[i] = 1;
        pos[i] = i - cut;
        std::copy_n(picks.data() + pos[i] * K, K, picks.data() + i * K);
      }
      for (int j = 0; j < K; ++j)
        for (int t : {12, 13}) {
          auto& id = picks[t * K + j];
          if (id >= 0 && (id & 1) != (t & 1)) id = -1;
        }
      picks[10 * K] = 12;  // masked by query position
      std::fill_n(picks.begin() + 16 * K, K, -1);
    }
    size_t total = 0, shared = 0;
    for (int i = 0; i < n; ++i) {
      int chat = seq[i];
      if (chat < 0) continue;
      for (int j = 0; j < K; ++j) {
        const int p = picks[i * K + j];
        if (p < 0 || p > pos[i] || p >= len[chat]) continue;
        int b = table.at(chat * pages + p / P);
        REQUIRE(b % R == r);
        int sl = b / R * P + p % P;
        REQUIRE(sl >= 0 && sl < slots);
        want[i].push_back(sl);
      }
      std::sort(want[i].begin(), want[i].end());
      REQUIRE(std::adjacent_find(want[i].begin(), want[i].end()) ==
              want[i].end());
      total += want[i].size();
      if (i % 2 && seq[i - 1] == chat) {
        Ids hit(K);
        shared +=
            std::set_intersection(want[i - 1].begin(), want[i - 1].end(),
                                  want[i].begin(), want[i].end(), hit.begin()) -
            hit.begin();
      }
    }
    REQUIRE(total > 0);
    std::printf("rank=%d rows=%d individual=%zu paired=%zu\n", rank, m, total,
                total - shared);
  }

  bool matches(const Ids& pairs) const {
    for (int t = 0; t < m; t += 2) {
      const int* p = pairs.data() + t / 2 * Words;
      if (p[0] < 0 || p[0] > K * 2) return false;
      Ids a, b;
      for (int j = 1; j <= p[0]; ++j) {
        int flags = p[j] & 3;
        if (!flags || p[j] < 0 ||
            (flags == 3 && (t + 1 >= m || seq[t] != seq[t + 1])))
          return false;
        if (flags & 1) a.push_back(p[j] >> 2);
        if (flags & 2) b.push_back(p[j] >> 2);
      }
      std::sort(a.begin(), a.end());
      std::sort(b.begin(), b.end());
      if (a != want[t] || (t + 1 < m ? b != want[t + 1] : !b.empty()))
        return false;
      if (t + 1 < m && seq[t] == seq[t + 1]) {
        Ids u(2 * K);
        if (std::set_union(a.begin(), a.end(), b.begin(), b.end(), u.begin()) -
                u.begin() !=
            p[0])
          return false;
      }
    }
    return true;
  }
};

Vec unpack(const void* cache, const float* scale, int slots) {
  Vec out(slots * 256);
  if (scale) {
    auto codes = read(static_cast<const unsigned char*>(cache), out.size());
    Vec s = read(scale, slots);
    for (size_t i = 0; i < out.size(); ++i) {
      unsigned a = codes[i], e = (a >> 3) & 15, f = a & 7;
      REQUIRE((a & 127) != 127);
      float x = std::ldexp(float(e ? 8 + f : f), int(e ? e : 1) - 10);
      out[i] = (a & 128 ? -x : x) * s[i / 256];
    }
  } else {
    auto v = read(static_cast<const H*>(cache), out.size());
    std::copy(v.begin(), v.end(), out.begin());
  }
  return out;
}

struct Stats {
  double sq = 0, den = 0;
  float lse = 0;
};
struct Reference {
  const Inputs& in;
  std::vector<H> q;
  Vec k, v;
  Reference(const Inputs& a, const OnecatDcpTokenSparseMqaDesc& d)
      : in(a),
        q(read(static_cast<const H*>(d.q), a.m * Q * R)),
        k(unpack(d.k_cache, d.k_scales, a.slots)),
        v(unpack(d.v_cache, d.v_scales, a.slots)) {}
  double error(const std::vector<unsigned char>& data, int peer,
               int step) const {
    Stats s;
    for (int i = 0; i < in.m; ++i) {
      if (i > 2 && i % step > 1 && i < in.m - 2) continue;
      const auto& ids = in.want[i];
      for (int h = 0; h < 16; ++h) {
        int row = i * 4 + h % 4;
        auto base = data.data() + h / 4 * peer;
        auto y = reinterpret_cast<const H*>(base) + row * 256;
        float lse = reinterpret_cast<const float*>(base + in.m * Q * 2)[row];
        if (ids.empty()) {
          REQUIRE(lse == -INFINITY);
          for (int j = 0; j < 256; ++j) REQUIRE(float(y[j]) == 0);
          continue;
        }
        const H* src = q.data() + ((h / 4) * in.m * 4 + row) * 256;
        float query[256];
        for (int j = 0; j < 256; ++j) query[j] = float(src[j]);
        Vec score;
        score.reserve(ids.size());
        for (int sl : ids) {
          float dot = 0;
          for (int j = 0; j < 256; ++j) dot += query[j] * k[sl * 256 + j];
          score.push_back(dot / 16.f);
        }
        float high = *std::max_element(score.begin(), score.end());
        float den = 0, out[256] = {};
        for (size_t j = 0; j < ids.size(); ++j) {
          float wt = std::exp(score[j] - high);
          den += wt;
          for (int c = 0; c < 256; ++c) out[c] += wt * v[ids[j] * 256 + c];
        }
        REQUIRE(std::isfinite(lse));
        s.lse = std::max(s.lse, std::abs(high + std::log(den) - lse));
        for (int c = 0; c < 256; ++c) {
          double ref = out[c] / den, delta = ref - float(y[c]);
          s.sq += delta * delta;
          s.den += ref * ref;
        }
      }
    }
    double err = std::sqrt(s.sq / s.den);
    std::printf("rank=%d rel_L2=%.9g max_lse=%.7g\n", in.rank, err, s.lse);
    REQUIRE(s.lse <= .002f && std::isfinite(err) && s.den > 0);
    return err;
  }
};
struct Replay {
  Pool pool;
  Board* board;
  OnecatSession sess;
  OnecatStream st;
  Inputs in;
  int r, m, peer;
  H *x, *wq[R]{}, *wkv, *wo, *q, *kv, *gathered, *combined, *projected, *sum;
  unsigned char *local, *recv;
  OnecatDcpTokenSparseMqaDesc desc{};
  OnecatDcpMqaKvWriteDesc write{};
  int* pairs;
  size_t words;
  bool peers;
  H *whole = nullptr, *mine = nullptr;
  size_t output_size() const { return whole ? m / R * D : m * D; }
  Replay(Board* mesh, OnecatSession session, const std::string& dir,
         const std::string& folder, int rank, int rows, bool fp8, bool edge,
         bool peer_test = false, int prefix = 0)
      : board(mesh),
        sess(session),
        st(onecat_session_compute_stream(sess)),
        in(folder, rank, rows, edge, prefix),
        r(rank),
        m(rows),
        peer(m * Q * 2 + 16 * m),
        words((m + 1) / 2 * Words),
        peers(peer_test) {
    auto weights = [&](int i, const char* name, int n) {
      return load<H>(dir + "/" + std::to_string(i) + "." + name, n * D);
    };
    x = pool.put(load<H>(folder + "/32-mix_in.bin", Rows * D));
    for (int i = 0; i < R; ++i)
      if (!board || i == r) wq[i] = pool.put(weights(i, "wq", Q));
    auto b = weights(0, "wk", 256), c = weights(0, "wv", 256);
    b.insert(b.end(), c.begin(), c.end());
    wkv = pool.put(b);
    wo = pool.put(weights(r, "wo", Q));
    if (peers && m >= 256 && m % R == 0) {
      // ROW_MIX gives each rank every column of its own rows.
      std::vector<H> matrix(D * R * Q);
      for (int i = 0; i < R; ++i) {
        auto shard = weights(i, "wo", Q);
        for (int row = 0; row < D; ++row)
          std::copy_n(shard.data() + row * Q, Q,
                      matrix.data() + (row * R + i) * Q);
      }
      whole = pool.put(matrix);
      mine = pool.alloc<H>(m * Q);
    }
    q = pool.alloc<H>(m * Q);
    kv = pool.alloc<H>(m * 512);
    gathered = pool.alloc<H>(R * m * Q);
    // In the engine the LSE combine immediately reuses the local Q buffer.
    combined = peers ? q : pool.alloc<H>(m * Q);
    local = pool.alloc<unsigned char>(R * peer);
    recv = pool.alloc<unsigned char>(R * peer);
    projected = pool.alloc<H>(m * D);
    sum = pool.alloc<H>(m * D);
    int *bt = pool.put(in.table), *seq = pool.put(in.seq),
        *pos = pool.put(in.pos);
    pairs = pool.alloc<int>(words + (peers ? 20 : 0));
    auto cache = [&]() {
      return pool.put(
          std::vector<unsigned char>(in.slots * 256 * (fp8 ? 1 : 2)));
    };
    auto scale = [&]() { return fp8 ? pool.put(Vec(in.slots)) : nullptr; };
    auto *k = cache(), *v = cache();
    auto *ks = scale(), *vs = scale();
    auto codec = fp8 ? ONECAT_KV_FP8_E4M3 : ONECAT_KV_FP16;
    write = {kv,  kv + 256, k,   v,        ks, vs, bt, seq, pos, m,     512,
             512, 1,        256, in.pages, P,  R,  r,  0,   0,   codec, 0.f};
    if (prefix) {
      Ids positions(prefix);
      std::iota(positions.begin(), positions.end(), 0);
      auto saved = write;
      H* history = pool.alloc<H>(prefix * 512);
      saved.k_src_fp16 = history;
      saved.v_src_fp16 = history + 256;
      saved.token_to_seq = pool.put(Ids(prefix, 0));
      saved.positions = pool.put(positions);
      saved.num_tokens = prefix;
      OnecatGemmFp16Desc g{x, wkv, nullptr, history, prefix, 512, D,
                          1.f, 0.f, false, true};
      ST(onecat_gemm_fp16(sess, &g, st));
      ST(onecat_dcp_mqa_kv_write(&saved, st));
      x += prefix * D;
    }
    desc = {gathered,
            k,
            v,
            ks,
            vs,
            bt,
            pool.put(in.picks),
            seq,
            pool.put(in.len),
            pos,
            local,
            reinterpret_cast<float*>(local + m * Q * 2),
            pairs,
            words * 4,
            peer,
            in.seqs,
            m,
            m,
            K,
            K,
            in.pages,
            4,
            1,
            256,
            P,
            R,
            r,
            0,
            0,
            1,
            0.0625f,
            codec};
    CU(cudaDeviceSynchronize());
  }
  void meet() {
    if (board) board->meet();
  }
  void sync() { ST(onecat_stream_sync(st)); }
  void gemm(const H* a, const H* w, H* y, int n, int k) {
    OnecatGemmFp16Desc g{a, w, nullptr, y, m, n, k, 1.f, 0.f, false, true};
    ST(onecat_gemm_fp16(sess, &g, st));
  }
  void layer(bool candidate) {
    if (board)
      gemm(x, wq[r], q, Q, D);
    else
      for (int i = 0; i < R; ++i) gemm(x, wq[i], gathered + i * m * Q, Q, D);
    gemm(x, wkv, kv, 512, D);
    ST(onecat_dcp_mqa_kv_write(&write, st));
    if (peers && candidate) {
      auto direct = desc;
      direct.q = q;
      direct.q_is_ag_layout = 0;
      direct.out_local = recv;
      direct.lse_local = reinterpret_cast<float*>(recv + m * Q * 2);
      direct.workspace_bytes += 80;
      ST(onecat_attn_dcp_token_sparse_mqa_peer(board->comm[r], &direct, st));
    } else {
      if (board)
        ST(onecat_comm_all_gather(board->comm[r], q, gathered, m * Q,
                                  ONECAT_DTYPE_FP16, st));
      if (peers || candidate)
        ST(onecat_attn_dcp_token_sparse_mqa_pair(&desc, st));
      else
        ST(onecat_attn_dcp_token_sparse_mqa(&desc, st));
      if (board)
        ST(onecat_comm_all_to_all(board->comm[r], local, recv, peer / 2,
                                  ONECAT_DTYPE_FP16, st));
    }
    if (board) {
      OnecatDcpLseCombineDesc comb{};
      comb.out_partials = recv;
      comb.lse_partials = reinterpret_cast<float*>(recv + m * Q * 2);
      comb.output = combined;
      comb.peer_stride_bytes = peer;
      comb.num_tokens = m;
      comb.num_q_heads = 4;
      comb.head_dim = 256;
      comb.num_shards = R;
      ST(onecat_attn_dcp_lse_combine(&comb, st));
      if (whole) {
        ST(onecat_comm_prefill_rows_to_cols_direct(board->comm[r], combined,
                                                    mine, m / R, Q, st));
        OnecatGemmFp16Desc g{mine, whole, nullptr, sum, m / R, D, R * Q,
                            1.f, 0.f, false, true};
        ST(onecat_gemm_fp16(sess, &g, st));
        return;
      }
      gemm(combined, wo, projected, D, Q);
      ST(onecat_comm_all_reduce(board->comm[r], projected, sum, m * D,
                                ONECAT_DTYPE_FP16, st));
    }
  }
  void check(bool time, bool smoke, bool full) {
    OnecatGraphCache graphs;
    ST(onecat_graph_cache_create(sess, &graphs));
    for (int arm : {0, 1}) {
      meet();
      layer(arm);
      sync();
      meet();
      ST(onecat_graph_begin_capture(graphs, st));
      layer(arm);
      ST(onecat_graph_end_capture(graphs, arm + 1, st));
    }
    auto launch = [&](int a) { ST(onecat_graph_launch(graphs, a + 1, st)); };
    std::vector<unsigned char> results[2];
    std::vector<H> final[2];
    auto* partials = peers ? recv : local;
    std::vector<unsigned char> reference_local;
    for (int a : {0, 1}) {
      CU(cudaMemset(partials, 0xff, R * peer));
      CU(cudaMemset(pairs, 0xff, words * 4 + (peers ? 80 : 0)));
      CU(cudaMemset(sum, 0xff, output_size() * sizeof(H)));
      CU(cudaDeviceSynchronize());
      meet();
      launch(a);
      sync();
      meet();
      results[a] = read(partials, R * peer);
      if (board) final[a] = read(sum, output_size());
      if (peers && !a) reference_local = read(local, R * peer);
    }
    auto list = read(pairs + (peers ? 20 : 0), words);
    REQUIRE(in.matches(list));
    if (!r && m == 65) {
      for (int fault = 0; fault < 5; ++fault) {
        auto bad = list;
        if (fault == 0) bad[0] = 0;
        if (fault == 1) bad[1] ^= 1;
        if (fault == 2) bad[1] += 4;
        if (fault == 3) bad[Words + 1] = 0;
        if (fault == 4) bad[26 * Words + 1] |= 3;
        REQUIRE(!in.matches(bad));
      }
      std::puts("caught five corrupt lists");
    }
    Reference ref(in, desc);
    int step = (full || m <= 128) ? 1 : smoke ? 2048 : 128;
    double before = ref.error(peers ? reference_local : results[0], peer, step);
    if (peers) {
      // Identical post-exchange bytes on all ranks cover every local partial
      // in the FP32 comparison above, including -infinity for empty shards.
      meet();
      REQUIRE(results[0] == results[1]);
      REQUIRE(final[0] == final[1]);
      std::printf("rank=%d exact peer bytes=%zu projected=%zu\n", r,
                  results[1].size(), final[1].size());
    }
    double after = peers ? before : ref.error(results[1], peer, step);
    std::printf("%s rank=%d n=%d %s old=%.9g pair=%.9g\n",
                after <= before ? "PASS" : "WORSE", r, m,
                desc.kv_codec == ONECAT_KV_FP16 ? "FP16" : "FP8", before,
                after);
    REQUIRE(after <= before);
    if (board) {
      double sq = 0, den = 0;
      for (size_t i = 0; i < final[0].size(); ++i) {
        double a = float(final[0][i]), b = float(final[1][i]);
        sq += (a - b) * (a - b);
        den += a * a;
      }
      std::printf("rank=%d through o_proj and %s rel_L2=%.9g\n", r,
                  whole ? "row exchange" : "reduce",
                  std::sqrt(sq / den));
      REQUIRE(den > 0 && std::sqrt(sq / den) < .002);
    }
    for (int i = 0; i < (smoke ? 1 : 20); ++i) {
      meet();
      launch(1);
      sync();
      meet();
      REQUIRE(read(partials, R * peer) == results[1]);
      if (board) REQUIRE(read(sum, output_size()) == final[1]);
    }
    if (peers && !time && !smoke) {
      // Refill the same graph input with a different recorded row, then
      // queue 32 replays. A stale result cannot pass the first comparison.
      CU(cudaMemcpy(x, x + D, D * sizeof(H), cudaMemcpyDeviceToDevice));
      CU(cudaDeviceSynchronize());
      meet();
      launch(0);
      sync();
      meet();
      auto changed = read(recv, R * peer);
      auto projected_again = read(sum, output_size());
      if (!r) REQUIRE(changed != results[0]);
      CU(cudaMemset(recv, 0xff, R * peer));
      CU(cudaDeviceSynchronize());
      meet();
      for (int i = 0; i < 32; ++i) launch(1);
      sync();
      meet();
      REQUIRE(read(recv, R * peer) == changed);
      REQUIRE(read(sum, output_size()) == projected_again);
    }
    if (time) {
      cudaEvent_t start, end;
      CU(cudaEventCreate(&start));
      CU(cudaEventCreate(&end));
      auto stream = onecat::detail::unwrap_stream(st);
      // Keep shorter chunks on the clock long enough to cover a similar
      // interval to the 4096-row test, including its warmup.
      const int count = m <= 128 ? 4096 : m <= 256 ? 2048 : m <= 1024 ? 1024 : 384;
      meet();
      for (int i = 0; i < 2 * count / 3; ++i) launch(i % 2);
      float low = 1.e9f, high = 0, least = 1.e9f;
      for (int i = 0; i < 4; ++i) {
        float us[2];
        for (int j = 0; j < 2; ++j) {
          int arm = j ^ (i & 1);
          meet();
          for (int w = 0; w < 5; ++w) launch(arm);
          sync();
          meet();
          CU(cudaEventRecord(start, stream));
          for (int rep = 0; rep < count; ++rep) launch(arm);
          CU(cudaEventRecord(end, stream));
          CU(cudaEventSynchronize(end));
          float ms;
          CU(cudaEventElapsedTime(&ms, start, end));
          us[arm] = ms * 1000 / count;
          if (board) {
            board->elapsed[r] = us[arm];
            meet();
            us[arm] = *std::max_element(board->elapsed, board->elapsed + R);
            meet();
            REQUIRE(read(sum, output_size()) == final[arm]);
          }
          REQUIRE(read(partials, R * peer) == results[arm]);
        }
        if (!r)
          std::printf("lap=%d old_us=%.3f new_us=%.3f saving=%.3f\n", i, us[0],
                      us[1], us[0] - us[1]);
        low = std::min(low, us[0]);
        high = std::max(high, us[0]);
        least = std::min(least, us[0] - us[1]);
      }
      if (!r)
        std::printf("min_saving_us=%.3f old_spread_us=%.3f %s\n", least,
                    high - low, least > high - low ? "FASTER" : "NO GAIN");
      CU(cudaEventDestroy(start));
      CU(cudaEventDestroy(end));
      if (peers) REQUIRE(least > high - low);
    }
    meet();
    onecat_graph_cache_destroy(graphs);
  }
};
}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc == 1) {
    OnecatDcpTokenSparseMqaDesc d{};
    REQUIRE(onecat_attn_dcp_token_sparse_mqa_pair(nullptr, nullptr) ==
            ONECAT_ERR_INVALID_ARG);
    d.num_tokens = 64;
    REQUIRE(onecat_attn_dcp_token_sparse_mqa_pair(&d, nullptr) ==
            ONECAT_ERR_INVALID_ARG);
    REQUIRE(onecat_attn_dcp_token_sparse_mqa_peer(nullptr, &d, nullptr) ==
            ONECAT_ERR_INVALID_ARG);
    return 0;
  }
  REQUIRE(argc == 6);
  std::string dir = argv[1], src = argv[2], mode = argv[3], codec = argv[4],
              chunk = argv[5];
  REQUIRE(codec == "fp8" || codec == "fp16");
  REQUIRE(chunk == "0" || chunk == "1");
  auto folder = [&](int r) {
    return src + "/n4096-c" + chunk + "-r" + std::to_string(r);
  };
  if (mode == "cpu") {
    for (int r = 0; r < 4; ++r) Inputs(folder(r), r, Rows, false);
    for (int r = 0; r < 4; ++r) Inputs(folder(r), r, 65, true);
    Inputs(folder(0), 0, 4095, false);
    return 0;
  }
  bool peers = mode.starts_with("peer-");
  if (peers) mode.erase(0, 5);
  bool dist = peers || mode == "board" || mode == "edges" || mode == "full",
       smoke = mode == "edges" || mode == "smoke" || mode == "sync";
  REQUIRE((peers && mode == "sizes") ||
          mode == "board" || mode == "edges" || mode == "full" ||
          smoke || mode == "check" || mode == "local");
  Board board;
  OnecatSession sess[R]{};
  int devices = dist ? R : 1;
  for (int r = 0; r < devices; ++r) {
    ST(onecat_session_create(r, &sess[r]));
    ST(onecat_gemm_fp16_load_code(sess[r],
                                  onecat_session_compute_stream(sess[r])));
  }
  if (dist) {
    ST(onecat_comm_create_local_p2p(sess, R, board.comm));
    for (auto c : board.comm) REQUIRE(onecat_comm_has_nvlink_p2p(c));
  }
  auto run = [&](int r) {
    CU(cudaSetDevice(r));
    const Ids shapes = mode == "sizes" ? Ids{1024, 256, 65}
                       : peers && mode == "check" ? Ids{65, 255, 257, 1024, 4095, 4096}
                                                  : Ids{65, 4095, 4096};
    for (int m : shapes) {
      if ((mode == "sync" && m != 65) ||
          ((mode == "board" || mode == "local" || mode == "full") &&
           m != 4096) ||
          (smoke && m == 4095))
        continue;
      std::printf("recorded %s rank=%d rows=%d codec=%s\n", folder(r).c_str(),
                  r, m, codec.c_str());
      int prefix = peers && (m == 257 || m == 1024 || m == 4095) ? Rows - m : 0;
      Replay pass(dist ? &board : nullptr, sess[r], dir, folder(r), r, m,
                  codec == "fp8", m == 65, peers, prefix);
      pass.check(mode == "board" || mode == "local" || mode == "sizes",
                 smoke, mode == "full");
    }
  };
  std::vector<std::thread> threads;
  for (int r = 0; r < devices; ++r) threads.emplace_back(run, r);
  for (auto& t : threads) t.join();
  for (int r = 0; r < devices; ++r) {
    if (dist) onecat_comm_destroy(board.comm[r]);
    onecat_session_destroy(sess[r]);
  }
}
