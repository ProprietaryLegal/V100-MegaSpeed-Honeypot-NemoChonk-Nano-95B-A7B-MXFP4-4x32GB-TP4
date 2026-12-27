// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Opt-in offline replay with real ONECAT_M5_RECORD_DRAFT records.
// nvcc -O3 -std=c++17 -arch=sm_70 -Icsrc/core/include -Icsrc/sm70/include
//   -Lbuild/cpp csrc/sm70/tests/bench_m5_draft_head.cu -l1cat_sm70 -o eval
// ./eval MODE consolidated-00004-of-00004.safetensors reduced rounds.bin
// mem checks one shard, check all four. time runs graph pairs on rank 0,
// including the unchanged verifier. judge assembles TP4 from four serial
// shards and charges each lost suffix without credit for new hits. Use
// verify-on to compare an enabled server's proposals with the reduced path.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#include "onecat/ops.h"
#include "onecat/ops_draft_head.h"
#include "onecat/runtime.h"
#define OK(x)                                   \
  do {                                          \
    if ((x) != 0) throw std::runtime_error(#x); \
  } while (0)
std::vector<void*> allocs;
OnecatStream st;
OnecatSession sess;
template <class T>
T* buf(size_t n) {
  void* p;
  OK(onecat_vram_alloc(sess, n * sizeof(T), &p));
  allocs.push_back(p);
  return (T*)p;
}
constexpr int H = 3072, V = 65536;
std::vector<half> read_head(const char* path, int rank) {
  std::ifstream f(path, std::ios::binary);
  uint64_t header = 0;
  if (!f.read((char*)&header, 8) || !header || header > 100000000)
    throw std::runtime_error("invalid weights");
  f.seekg(header + 12621312 + size_t(rank) * V * H * 2, std::ios::cur);
  std::vector<half> x(V * H);
  std::vector<unsigned short> y(4096 * H);
  for (int b = 0; b < V; b += 4096) {
    if (!f.read((char*)y.data(), y.size() * 2))
      throw std::runtime_error("BF16 head");
    for (unsigned i = 0; i < y.size(); ++i) {
      unsigned z = unsigned(y[i]) << 16;
      float t;
      std::memcpy(&t, &z, 4);
      x[b * H + i] = __float2half(t);
    }
  }
  return x;
}
#include <algorithm>
#include <stdexcept>
#include <string>
static OnecatGraphCache graphs;
struct Record {
  int32_t pos, p[3], v[4];
  half h[3][H];
};
static_assert(sizeof(Record) == 18464);
#define CHECK(v)                            \
  do {                                      \
    if (!(v)) throw std::runtime_error(#v); \
  } while (0)
template <class T>
void put(T* dst, const T* src, size_t n) {
  OK(onecat_memcpy_h2d_async(dst, src, n * sizeof(T), st));
  OK(onecat_stream_sync(st));
}
template <class T>
std::vector<T> get(T* src, size_t n) {
  std::vector<T> out(n);
  OK(onecat_memcpy_d2h_async(out.data(), src, n * sizeof(T), st));
  OK(onecat_stream_sync(st));
  return out;
}
template <class F>
void capture(int key, F run) {
  run();
  OK(onecat_stream_sync(st));
  OK(onecat_graph_begin_capture(graphs, st));
  run();
  OK(onecat_graph_end_capture(graphs, key, st));
}
float lap(int key, int n) {
  OnecatEvent a, b;
  OK(onecat_event_create(sess, true, &a));
  OK(onecat_event_create(sess, true, &b));
  OK(onecat_event_record(a, st));
  for (int j = 0; j < n; ++j) OK(onecat_graph_launch(graphs, key, st));
  OK(onecat_event_record(b, st));
  OK(onecat_event_sync(b));
  float us;
  OK(onecat_event_elapsed_us(a, b, &us));
  onecat_event_destroy(a);
  onecat_event_destroy(b);
  return us / n;
}
struct Shard {
  int offset, width;
  std::vector<half> host, projection;
  half *weights, *down, *y, *scales, *small_scales;
  uint8_t *codes, *small_codes;
  Shard(int rank, const char* weights_path, const std::string& dir)
      : offset(rank * V), host(read_head(weights_path, rank)) {
    std::ifstream f(dir + "/rank" + std::to_string(rank) + ".bin",
                    std::ios::binary);
    int header[4];
    CHECK(f.read((char*)header, sizeof header));
    width = header[2];
    CHECK(header[0] == 0x3144484d && header[1] == rank && header[3] == H &&
          width >= 128 && width <= H && width % 128 == 0);
    projection.resize(width * H);
    CHECK(f.read((char*)projection.data(), width * H * 2));
    std::vector<half> mark(H);
    CHECK(f.read((char*)mark.data(), H * 2));
    CHECK(std::memcmp(mark.data(), host.data(), H * 2) == 0);
    std::vector<half> table(size_t(width) * V);
    CHECK(f.read((char*)table.data(), table.size() * 2));
    CHECK(f.peek() == EOF);
    auto t = buf<half>(table.size());
    put(t, table.data(), table.size());
    weights = buf<half>(host.size());
    put(weights, host.data(), host.size());
    down = buf<half>(projection.size());
    put(down, projection.data(), projection.size());
    codes = buf<uint8_t>(V * H / 2);
    scales = buf<half>(V * H / 64);
    small_codes = buf<uint8_t>(V * width / 2);
    small_scales = buf<half>(V * width / 64);
    OK(onecat_int4_qpn4_quant_pack_fp16(weights, codes, scales, V, H, st));
    OK(onecat_int4_qpn4_quant_pack_fp16(t, small_codes, small_scales, V, width,
                                        st));
    OK(onecat_stream_sync(st));
    y = buf<half>(width * 12);
  }
  void run(bool small, int m, half* x, float* vals, int* ids) {
    OnecatLmHeadQpnDesc d{x,
                          small ? small_codes : codes,
                          small ? small_scales : scales,
                          weights,
                          nullptr,
                          vals,
                          ids,
                          m,
                          V,
                          H,
                          offset,
                          0};  // UnifiedLmHead uses zero for an unpadded vocabulary.
    if (small) {
      OK(onecat_lm_head_m5_projected(&d, down, y, width, st));
    } else {
      OK(onecat_lm_head_int4_qpn4_certify_fp16_sm70(&d, st));
    }
  }
};
float dot(const half* a, const half* b) {
  float s = 0;
  for (int c = 0; c < H; c++) s = std::fma(float(a[c]), float(b[c]), s);
  return s;
}
int main(int argc, char** argv) try {
  CHECK(argc == 5);
  std::string mode = argv[1];
  std::ifstream f(argv[4], std::ios::binary);
  Record t;
  std::vector<int> expected, verified;
  std::vector<half> states;
  while (f.read((char*)&t, sizeof t)) {
    for (int i = 0; i < 3; i++) {
      expected.push_back(t.p[i]);
      verified.push_back(t.v[i]);
      states.insert(states.end(), t.h[i], t.h[i] + H);
    }
  }
  int n = expected.size();
  CHECK(f.eof() && f.gcount() == 0 && n >= (mode == "time" ? 48 : 12));
  OK(onecat_session_create(0, &sess));
  st = onecat_session_compute_stream(sess);
  OK(onecat_graph_cache_create(sess, &graphs));
  auto x = buf<half>(states.size());
  put(x, states.data(), states.size());
  int slots = 4 * 2 * n;
  auto vals = buf<float>(slots);
  auto ids = buf<int>(slots);
  for (int r = 0; r < (mode == "mem" ? 1 : 4); r++) {
    Shard shard(r, argv[2], argv[3]);
    if (mode == "mem" || mode == "check") {
      for (int m : {1, 2, 3, 4, 8, 12}) {
        auto input = buf<half>(m * H);
        put(input, states.data(), m * H);
        auto vi = buf<int>(m);
        auto vs = buf<float>(m);
        shard.y = buf<half>(m * shard.width);
        shard.run(true, m, input, vs, vi);
        auto v = get(vs, m);
        auto index = get(vi, m);
        auto proj = get(shard.y, m * shard.width);
        double err = 0, ref = 0;
        for (int i = 0; i < m; i++) {
          int word = index[i] - r * V;
          CHECK(word >= 0 && word < V);
          auto h = states.data() + i * H;
          float z = dot(h, shard.host.data() + word * H);
          CHECK(std::abs(v[i] - z) < 0.001f * (1 + std::abs(z)));
          for (int j = 0; j < shard.width; j++) {
            float a = dot(h, shard.projection.data() + j * H);
            err += std::pow(a - float(proj[i * shard.width + j]), 2);
            ref += a * a;
          }
        }
        CHECK(std::sqrt(err / ref) < 0.0005);
        std::cout << "rank " << r << " m " << m << " FP32 projection relL2 "
                  << std::sqrt(err / ref) << std::endl;
      }
    } else if (mode == "time") {
      for (int m : {1, 2, 3, 4, 8, 12}) {
        int key = 1 + 100 * r + 2 * m;
        for (int arm = 0; arm < 2; arm++)
          capture(key + arm, [&] {
            for (int j = 0; j < 3; j++)
              shard.run(arm, m, x + j * m * H, vals, ids);
            shard.run(false, m * 4, x, vals, ids);
          });
        for (int j = 0; j < 4; j++) {
          float v[2];
          for (int i = 0; i < 2; i++) {
            int arm = i ^ (j & 1);
            v[arm] = lap(key + arm, 128);
          }
          std::cout << "timed " << r << " " << m << " " << j << " " << v[0]
                    << " " << v[1] << " " << v[0] - v[1] << std::endl;
        }
      }
      break;
    } else {
      CHECK(mode == "judge" || mode == "verify-on");
      for (int i = 0; i < n; i++)
        for (int arm = 0; arm < 2; arm++) {
          int j = (2 * r + arm) * n + i;
          shard.run(arm, 1, x + i * H, vals + j, ids + j);
        }
      OK(onecat_stream_sync(st));
    }
  }
  if (mode == "judge" || mode == "verify-on") {
    const bool enabled = mode == "verify-on";
    auto id = get(ids, slots);
    auto val = get(vals, slots);
    int delta = 0, loss = 0, old = 0, miss = 0, changed = 0;
    for (int i = 0; i < n; i += 3) {
      int a = 0, b = 0;
      bool same_prefix = true;
      for (int j = 0; j < 3; j++) {
        int word[2] = {};
        for (int arm = 0; arm < 2; arm++) {
          float best = -INFINITY;
          for (int r = 0; r < 4; r++) {
            int k = (2 * r + arm) * n + i + j;
            CHECK(id[k] >= r * V && id[k] < (r + 1) * V &&
                  std::isfinite(val[k]));
            if (val[k] > best) {
              word[arm] = id[k];
              best = val[k];
            }
          }
        }
        CHECK(expected[i + j] >= 0 && expected[i + j] < 4 * V &&
              verified[i + j] >= 0 && verified[i + j] < 4 * V);
        if (word[enabled] != expected[i + j]) miss++;
        if (word[0] != word[1]) changed++;
        a += (a == j && word[0] == verified[i + j]);
        // After a different choice the recorded next state is off-path.
        // Count a recovered token at this position, never later ones.
        b += (same_prefix && b == j && word[1] == verified[i + j]);
        same_prefix = same_prefix && word[0] == word[1];
      }
      old += a;
      delta += a - b;
      loss += std::max(0, a - b);
    }
    std::cout << mode << " rounds " << n / 3 << " replay_mismatch " << miss
              << " changed " << changed;
    if (!enabled) {
      std::cout << " old_accepted " << old << " new_at_least " << old - delta
                << " lost " << loss << " double_cost_us " << loss * 20760. / n;
    }
    std::cout << std::endl;
    CHECK(miss == 0);
  }
  onecat_graph_cache_destroy(graphs);
  for (auto p : allocs) onecat_vram_free(sess, p);
  onecat_session_destroy(sess);
  return 0;
} catch (const std::exception& e) {
  std::cerr << "replay failed on " << e.what() << '\n';
  return 1;
}
