// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//
// Four cards: router scores, expert choice and latent input of a prompt chunk. Today every card computes all rows; with
// ONECAT_M5_SPLIT_ROWS each computes a quarter of the rows and the cards gather the rest. Ids and latents of every card must
// have the bytes of today's, and nothing may be written behind the gathered shares. The weights come from FP32 router scores,
// for which cuBLAS takes another kernel at another number of rows, so their last bits differ (as they do today between a full
// chunk and a shorter one): they must agree to 1e-5 of their value and be the same on all four cards.
//   test_split_rows DIR            the test on DIR/{gate,down,bias,rows}.bin (real weights, recorded rows)
//   test_split_rows DIR --spoil    one value of card 1's input is changed for the new form: must say FAILED
//   test_split_rows DIR --time     old and new in turn, five laps of 100 calls each, at 4,096, 2,048, 1,024, 512 and 256 rows
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "onecat/comm.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_norm_quant.h"
#include "onecat/runtime.h"

#define OK(e)                                                                                                    \
  do {                                                                                                           \
    OnecatStatus s_ = (e);                                                                                       \
    if (s_ != ONECAT_OK) {                                                                                       \
      std::printf("FAILED %s:%d %s: %d %s\n", __FILE__, __LINE__, #e, (int)s_, onecat_last_error());             \
      return 1;                                                                                                  \
    }                                                                                                            \
  } while (0)
#define CU(e)                                                                                                    \
  do {                                                                                                           \
    cudaError_t c_ = (e);                                                                                        \
    if (c_ != cudaSuccess) {                                                                                     \
      std::printf("FAILED %s:%d %s: %s\n", __FILE__, __LINE__, #e, cudaGetErrorString(c_));                      \
      return 1;                                                                                                  \
    }                                                                                                            \
  } while (0)

constexpr int W = 4, H = 3072, E = 512, LAT = 768, K = 10, MAXR = 4096, GUARD = 64;

static std::vector<char> load(const std::string& f, size_t want) {
  std::ifstream s(f, std::ios::binary);
  std::vector<char> v((std::istreambuf_iterator<char>(s)), {});
  if (v.size() < want) {
    std::printf("FAILED %s has %zu bytes, %zu are needed\n", f.c_str(), v.size(), want);
    std::exit(1);
  }
  return v;
}

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  const std::string dir = argv[1];
  const bool three = argc > 2 && !std::strcmp(argv[2], "--three");  // the test with three separate gathers
  const bool spoil = argc > 2 && !std::strcmp(argv[2], "--spoil"), timed = argc > 2 && !std::strcmp(argv[2], "--time");
  int n = 0;
  CU(cudaGetDeviceCount(&n));
  if (n < W) {
    std::printf("COULD NOT RUN: %d cards, four are needed\n", n);
    return 2;
  }
  const auto gate = load(dir + "/gate.bin", (size_t)E * H * 2), down = load(dir + "/down.bin", (size_t)LAT * H * 2),
             bias = load(dir + "/bias.bin", E * 4), rows_in = load(dir + "/rows.bin", (size_t)MAXR * H * 2);
  OnecatSession s[W];
  OnecatComm c[W];
  OnecatStream st[W];
  struct Out {
    char *ids, *w, *lat;
  } old_[W], new_[W];
  char *x[W], *g[W], *d[W], *b[W], *logits[W];
  const size_t sz[3] = {(size_t)(MAXR + GUARD) * K * 4, (size_t)(MAXR + GUARD) * K * 4, (size_t)(MAXR + GUARD) * LAT * 2};
  for (int r = 0; r < W; ++r) OK(onecat_session_create(r, &s[r]));
  OK(onecat_comm_create_local_p2p(s, W, c));
  for (int r = 0; r < W; ++r) {
    st[r] = onecat_session_compute_stream(s[r]);
    CU(cudaSetDevice(r));
    auto put = [&](char** p, const std::vector<char>& v, size_t k) {
      cudaError_t e = cudaMalloc(p, k);
      return e ? e : cudaMemcpy(*p, v.data(), k, cudaMemcpyHostToDevice);
    };
    CU(put(&x[r], rows_in, (size_t)MAXR * H * 2));
    CU(put(&g[r], gate, (size_t)E * H * 2));
    CU(put(&d[r], down, (size_t)LAT * H * 2));
    CU(put(&b[r], bias, E * 4));
    CU(cudaMalloc(&logits[r], (size_t)MAXR * E * 4));
    for (Out* o : {&old_[r], &new_[r]}) {
      CU(cudaMalloc(&o->ids, sz[0]));
      CU(cudaMalloc(&o->w, sz[1]));
      CU(cudaMalloc(&o->lat, sz[2]));
    }
    OK(onecat_gemm_fp16_load_code(s[r], st[r]));
  }
  // rows [first, first + own) of all three results into o
  auto work = [&](int r, const Out& o, int first, int own) {
    OnecatGemmFp16Desc m{};
    m.a = x[r] + (size_t)first * H * 2;
    m.b = g[r];
    m.c = logits[r];
    m.m = own;
    m.n = E;
    m.k = H;
    m.alpha = 1.f;
    m.out_fp32 = true;
    m.accumulate_fp32 = true;
    if (OnecatStatus e = onecat_gemm_fp16(s[r], &m, st[r])) return e;
    OnecatMoeSigmoidTopkDesc t{};
    t.logits_fp32 = (const float*)logits[r];
    t.router_biases = (const float*)b[r];
    t.out_topk_ids = (int32_t*)(o.ids + (size_t)first * K * 4);
    t.out_topk_weights = (float*)(o.w + (size_t)first * K * 4);
    t.num_tokens = own;
    t.hidden_size = H;
    t.num_experts = E;
    t.top_k = K;
    t.routed_scale = 1.f;
    if (OnecatStatus e = onecat_moe_sigmoid_bias_topk_fp32(&t, st[r])) return e;
    m.b = d[r];
    m.c = o.lat + (size_t)first * LAT * 2;
    m.n = LAT;
    m.out_fp32 = false;
    return onecat_gemm_fp16(s[r], &m, st[r]);
  };
  auto today = [&](int r, int rows) { return work(r, old_[r], 0, rows); };
  auto split = [&](int r, int rows) {
    const int share = (rows + W - 1) / W, first = r * share, own = std::max(0, std::min(share, rows - first));
    const Out& o = new_[r];
    if (own > 0)
      if (OnecatStatus e = work(r, o, first, own)) return e;
    if (!three) return onecat_comm_prefill_gather_routes(c[r], o.lat, (int32_t*)o.ids, (float*)o.w, share, LAT, K, st[r]);
    const size_t f = (size_t)first, k = (size_t)share;
    if (OnecatStatus e = onecat_comm_all_gather(c[r], o.ids + f * K * 4, o.ids, k * K, ONECAT_DTYPE_FP32, st[r])) return e;
    if (OnecatStatus e = onecat_comm_all_gather(c[r], o.w + f * K * 4, o.w, k * K, ONECAT_DTYPE_FP32, st[r])) return e;
    return onecat_comm_all_gather(c[r], o.lat + f * LAT * 2, o.lat, k * LAT, ONECAT_DTYPE_FP16, st[r]);
  };
  // every kernel once with nothing waiting behind it: a first launch waits until no card is busy
  for (int rows : {4096, 1024, 512, 256}) {
    for (int r = 0; r < W; ++r) {
      OK(work(r, old_[r], 0, rows));
      OK(onecat_stream_sync(st[r]));
    }
    for (int r = 0; r < W; ++r) OK(work(r, new_[r], 0, rows / W));
    for (int r = 0; r < W; ++r) OK(onecat_stream_sync(st[r]));
    for (int r = 0; r < W; ++r) OK(split(r, rows));
    for (int r = 0; r < W; ++r) OK(onecat_stream_sync(st[r]));
  }
  if (timed) {
    for (int rows : {4096, 2048, 1024, 512, 256})
      for (int lap = 0; lap < 5; ++lap) {
        double us[2];
        for (int form : {lap & 1, 1 - (lap & 1)}) {
          for (int r = 0; r < W; ++r) OK(onecat_stream_sync(st[r]));
          const auto t0 = std::chrono::steady_clock::now();
          for (int i = 0; i < 100; ++i)
            for (int r = 0; r < W; ++r) OK(form ? split(r, rows) : today(r, rows));
          for (int r = 0; r < W; ++r) OK(onecat_stream_sync(st[r]));
          us[form] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100;
        }
        std::printf("%4d rows lap %d: every card all rows %.1f us, quarters and gather %.1f us\n", rows, lap, us[0], us[1]);
      }
    return 0;
  }
  long long bad[3] = {}, outside = 0, cases = 0, bits = 0;
  double far = 0;
  std::vector<char> first_w;
  for (int rows : {256, 257, 258, 259, 300, 511, 512, 1000, 1023, 2047, 3001, 4093, 4096}) {
    for (int r = 0; r < W; ++r) {
      CU(cudaSetDevice(r));
      for (const Out& o : {old_[r], new_[r]}) {
        CU(cudaMemset(o.ids, 0xff, sz[0]));
        CU(cudaMemset(o.w, 0xff, sz[1]));
        CU(cudaMemset(o.lat, 0xff, sz[2]));
      }
      CU(cudaDeviceSynchronize());
    }
    for (int r = 0; r < W; ++r) OK(today(r, rows));
    for (int r = 0; r < W; ++r) OK(onecat_stream_sync(st[r]));
    const int share = (rows + W - 1) / W;
    if (spoil) {
      CU(cudaSetDevice(1));
      CU(cudaMemset(x[1] + ((size_t)share * H + 5) * 2, 0x55, 2));
      CU(cudaDeviceSynchronize());
    }
    for (int r = 0; r < W; ++r) OK(split(r, rows));
    for (int r = 0; r < W; ++r) OK(onecat_stream_sync(st[r]));
    for (int r = 0; r < W; ++r, ++cases) {
      CU(cudaSetDevice(r));
      const char* a[3] = {old_[r].ids, old_[r].w, old_[r].lat};
      const char* q[3] = {new_[r].ids, new_[r].w, new_[r].lat};
      const size_t row[3] = {K * 4, K * 4, LAT * 2};
      for (int f = 0; f < 3; ++f) {
        std::vector<char> u(sz[f]), v(sz[f]);
        CU(cudaMemcpy(u.data(), a[f], sz[f], cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(v.data(), q[f], sz[f], cudaMemcpyDeviceToHost));
        if (f == 1) {
          const float *p = (const float*)u.data(), *q1 = (const float*)v.data();
          for (int i = 0; i < rows * K; ++i) {
            const double e = std::fabs((double)p[i] - q1[i]) / std::fmax(1e-30, std::fabs((double)p[i]));
            far = std::fmax(far, e);
            bits += p[i] != q1[i];
            bad[1] += !(e <= 1e-5);
          }
          if (r == 0) first_w.assign(v.begin(), v.begin() + rows * row[1]);
          bad[1] += std::memcmp(first_w.data(), v.data(), rows * row[1]) != 0;
        } else {
          for (size_t i = 0; i < rows * row[f]; ++i) bad[f] += u[i] != v[i];
        }
        for (size_t i = (size_t)share * W * row[f]; i < sz[f]; ++i) outside += v[i] != (char)0xff;
      }
    }
  }
  std::printf("%lld cases: bytes that differ: ids %lld, latents %lld; weights off by more than 1e-5 or not alike on the cards: %lld "
              "(%lld differ in some bit, farthest %.1e); written outside: %lld\n", cases, bad[0], bad[2], bad[1], bits, far, outside);
  const bool good = !bad[0] && !bad[1] && !bad[2] && !outside;
  std::printf("%s\n", good ? "PASSED" : "FAILED");
  return good ? 0 : 1;
}
