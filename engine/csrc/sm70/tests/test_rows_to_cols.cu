// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//
// Four cards: onecat_comm_prefill_rows_to_cols_fp16 against what the made inputs say must arrive, singly and 40 behind each other
// without a wait; and the residual step on own rows alone against today's exchange with an update that is complete in the own rows.
//   (no word) the test      --spoil  one input value is changed after the expectation was made: must say FAILED
//   --time    five laps of 200 calls, 4,096 and 1,024 rows
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "onecat/comm.h"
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

constexpr int W = 4, H = 3072, S = 3;

// The value in global row t, global column c, of input number `turn`: any 16 bits do, nothing calculates with them.
static uint16_t value(int turn, int t, int c) {
  uint32_t x = (uint32_t)t * 2654435761u ^ (uint32_t)c * 40503u ^ (uint32_t)turn * 977u;
  x ^= x >> 15;
  return (uint16_t)(x * 0x9E37u >> 7);
}

int main(int argc, char** argv) {
  const bool spoil = argc > 1 && !std::strcmp(argv[1], "--spoil"), timed = argc > 1 && !std::strcmp(argv[1], "--time");
  int n = 0;
  CU(cudaGetDeviceCount(&n));
  if (n < W) {
    std::printf("COULD NOT RUN: %d cards, four are needed\n", n);
    return 2;
  }
  OnecatSession s[W];
  OnecatComm c[W];
  OnecatStream st[W];
  for (int r = 0; r < W; ++r) OK(onecat_session_create(r, &s[r]));
  OK(onecat_comm_create_local_p2p(s, W, c));
  for (int r = 0; r < W; ++r) st[r] = onecat_session_compute_stream(s[r]);
  auto drain = [&] {
    for (int r = 0; r < W; ++r) OK(onecat_stream_sync(st[r]));
    return 0;
  };
  constexpr int N = 40;
  const size_t cap = (size_t)4096 * 1024 * 2, tail = 4096;  // bytes of the widest case, and of a guard behind each output
  char *src[N][W], *dst[N][W];
  const int turns = timed ? 1 : N;
  for (int i = 0; i < turns; ++i)
    for (int r = 0; r < W; ++r) {
      CU(cudaSetDevice(r));
      CU(cudaMalloc(&src[i][r], cap));
      CU(cudaMalloc(&dst[i][r], cap + tail));
    }
  struct Shape {
    int rows, cols;
  };
  long long bad = 0, over = 0, cases = 0;
  auto load = [&](int i, Shape q) {
    std::vector<uint16_t> v((size_t)q.rows * W * q.cols);
    for (int r = 0; r < W; ++r) {
      for (int t = 0; t < q.rows * W; ++t)
        for (int k = 0; k < q.cols; ++k) v[(size_t)t * q.cols + k] = value(i, t, r * q.cols + k);
      if (cudaError_t e = cudaSetDevice(r)) return e;
      if (cudaError_t e = cudaMemcpy(src[i][r], v.data(), v.size() * 2, cudaMemcpyHostToDevice)) return e;
      if (cudaError_t e = cudaMemset(dst[i][r], 0x7e, cap + tail)) return e;
      if (cudaError_t e = cudaDeviceSynchronize()) return e;
    }
    return cudaSuccess;
  };
  auto look = [&](int i, Shape q) {
    const size_t width = (size_t)q.cols * W, words = q.rows * width;
    std::vector<uint16_t> v((cap + tail) / 2);
    for (int r = 0; r < W; ++r, ++cases) {
      if (cudaError_t e = cudaSetDevice(r)) return e;
      if (cudaError_t e = cudaMemcpy(v.data(), dst[i][r], cap + tail, cudaMemcpyDeviceToHost)) return e;
      for (size_t x = 0; x < words; ++x) bad += v[x] != value(i, r * q.rows + (int)(x / width), (int)(x % width));
      for (size_t x = words; x < v.size(); ++x) over += v[x] != 0x7e7e;
    }
    return cudaSuccess;
  };
  auto swap = [&](int i, Shape q) {
    for (int r = 0; r < W; ++r) OK(onecat_comm_prefill_rows_to_cols_fp16(c[r], src[i][r], dst[i][r], q.rows, q.cols, st[r]));
    return 0;
  };

  // ---- the residual step
  const int maxr = timed ? 4096 : 1100;
  const size_t uB = (size_t)maxr * H * 2, sB = uB * S;
  std::mt19937 rng(5);
  std::normal_distribution<float> g(0.f, 0.5f);
  std::vector<__half> weight(H), stream0(sB / 2), up(uB / 2);
  for (auto& x : weight) x = __float2half_rn(1.f + 0.2f * g(rng));
  for (auto& x : stream0) x = __float2half_rn(g(rng));
  for (auto& x : up) x = __float2half_rn(g(rng));
  const float logits[9] = {0.3f, -0.4f, 1.1f, 2.0f, 1.5f, 0.7f, 0.2f, -1.0f, 0.9f};
  struct Side {
    char *streams, *out;
  } side[2][W];
  char *update[W], *norm[W], *L[W];
  for (int r = 0; r < W; ++r) {
    CU(cudaSetDevice(r));
    for (int f = 0; f < 2; ++f) {
      CU(cudaMalloc(&side[f][r].streams, sB));
      CU(cudaMalloc(&side[f][r].out, uB));
    }
    CU(cudaMalloc(&update[r], uB));
    CU(cudaMalloc(&norm[r], H * 2));
    CU(cudaMalloc(&L[r], sizeof(logits)));
    CU(cudaMemcpy(norm[r], weight.data(), H * 2, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(L[r], logits, sizeof(logits), cudaMemcpyHostToDevice));
  }
  auto prepare = [&](int rows) {
    const size_t row = (size_t)H * 2, share = rows / W;
    for (int r = 0; r < W; ++r) {
      if (cudaError_t e = cudaSetDevice(r)) return e;
      if (cudaError_t e = cudaMemset(update[r], 0, uB)) return e;
      const size_t at = r * share * row;
      if (cudaError_t e = cudaMemcpy(update[r] + at, (char*)up.data() + at, share * row, cudaMemcpyHostToDevice)) return e;
      for (int f = 0; f < 2; ++f) {
        if (cudaError_t e = cudaMemcpy(side[f][r].streams, stream0.data(), sB, cudaMemcpyHostToDevice)) return e;
        if (cudaError_t e = cudaMemset(side[f][r].out, 0x7e, uB)) return e;
      }
      if (cudaError_t e = cudaDeviceSynchronize()) return e;
    }
    return cudaSuccess;
  };
  auto today = [&](int r, int rows, const Side& b) {
    OnecatCommWideResDesc d{};
    d.streams_in = d.streams_out = b.streams;
    d.update_partial = update[r];
    d.write_logit = (const float*)L[r];
    d.retention_logit = (const float*)L[r] + 3;
    d.read_logit1 = (const float*)L[r] + 6;
    d.norm_weight1 = norm[r];
    d.out1 = b.out;
    d.num_tokens = rows;
    d.num_streams = S;
    d.hidden_size = H;
    d.max_forget = 0.4f;
    d.eps1 = d.eps2 = 1e-5f;
    return onecat_comm_prefill_push_rs_wide_res_rmsnorm_ag_fp16(c[r], &d, st[r]);
  };
  auto alone = [&](int r, int rows, const Side& b) {
    const size_t at = (size_t)r * (rows / W) * H * 2;
    OnecatWideResDesc d{};
    d.streams_in = d.streams_out = b.streams + at * S;
    d.update = update[r] + at;
    d.write_logit = (const float*)L[r];
    d.retention_logit = (const float*)L[r] + 3;
    d.read_logit1 = (const float*)L[r] + 6;
    d.norm_weight1 = norm[r];
    d.out1 = b.out + at;
    d.num_tokens = rows / W;
    d.num_streams = S;
    d.hidden_size = H;
    d.max_forget = 0.4f;
    d.eps1 = d.eps2 = 1e-5f;
    return onecat_wide_res_write_read_rmsnorm_fp16(&d, st[r]);
  };

  // every kernel once with nothing behind it (a first launch waits until no card is busy)
  CU(load(0, {64, 384}));
  if (swap(0, {64, 384}) || drain()) return 1;
  CU(prepare(256));
  for (int r = 0; r < W; ++r) OK(today(r, 256, side[0][r]));
  if (drain()) return 1;
  for (int r = 0; r < W; ++r) OK(alone(r, 256, side[1][r]));
  if (drain()) return 1;

  if (timed) {
    for (int rows : {4096, 1024})
      for (int lap = 0; lap < 5; ++lap) {
        double us[4];
        for (int f = 0; f < 4; ++f) {
          if (drain()) return 1;
          const auto t0 = std::chrono::steady_clock::now();
          for (int i = 0; i < 200; ++i) {
            if (f == 0 && swap(0, {rows / W, 384})) return 1;
            if (f == 1 && swap(0, {rows / W, 1024})) return 1;
            if (f == 2)
              for (int r = 0; r < W; ++r) OK(today(r, rows, side[0][r]));
            if (f == 3)
              for (int r = 0; r < W; ++r) OK(alone(r, rows, side[1][r]));
          }
          if (drain()) return 1;
          us[f] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200;
        }
        std::printf("%4d rows, lap %d: heads across, 384 a card %.1f us, 1,024 a card %.1f us; residual step today %.1f us, own rows %.1f us\n",
                    rows, lap, us[0], us[1], us[2], us[3]);
      }
    return 0;
  }

  const Shape singles[] = {{1, 384},  {17, 384},   {64, 1024},  {75, 384},   {75, 1024},
                           {256, 384}, {275, 1024}, {333, 2048}, {1024, 384}, {1024, 1024}};
  for (const Shape& q : singles) {
    CU(load(0, q));
    if (spoil) {
      CU(cudaSetDevice(1));
      CU(cudaMemset(src[0][1] + ((size_t)(3 * q.rows) * q.cols + 5) * 2, 0x11, 2));  // a value of card 1 that card 3 must get
      CU(cudaDeviceSynchronize());
    }
    if (swap(0, q) || drain()) return 1;
    CU(look(0, q));
  }
  const long long singly = bad;
  Shape plan[N];
  for (int i = 0; i < N; ++i) {
    plan[i] = {(int)(rng() % 1024) + 1, rng() % 4 ? 384 : 1024};
    CU(load(i, plan[i]));
  }
  for (int i = 0; i < N; ++i)
    if (swap(i, plan[i])) return 1;
  if (drain()) return 1;
  for (int i = 0; i < N; ++i) CU(look(i, plan[i]));

  long long steps = 0, other = 0, bits = 0;
  float worst = 0;
  for (int rows : {256, 512, 1024, 1100}) {
    CU(prepare(rows));
    for (int r = 0; r < W; ++r) OK(today(r, rows, side[0][r]));
    if (drain()) return 1;
    for (int r = 0; r < W; ++r) OK(alone(r, rows, side[1][r]));
    if (drain()) return 1;
    const size_t share = rows / W;
    for (int r = 0; r < W; ++r, ++steps) {
      CU(cudaSetDevice(r));
      std::vector<__half> a(sB / 2), b(sB / 2);
      auto differ = [&](const char* x, const char* y, size_t row, size_t bytes) {
        if (cudaMemcpy(a.data(), x, bytes, cudaMemcpyDeviceToHost) || cudaMemcpy(b.data(), y, bytes, cudaMemcpyDeviceToHost)) ++other;
        for (size_t i = r * share * row; i < (r + 1) * share * row; ++i)
          if (std::memcmp(&a[i], &b[i], 2)) {
            ++bits;
            const float p = __half2float(a[i]), q = __half2float(b[i]), d = std::fabs(p - q) / std::fmax(std::fabs(p), 1e-3f);
            worst = std::fmax(worst, d == d ? d : 1e9f);
          }
      };
      differ(side[0][r].streams, side[1][r].streams, (size_t)H * S, sB);
      differ(side[0][r].out, side[1][r].out, H, uB);
    }
  }
  std::printf("%lld exchanges: values that differ %lld singly, %lld in the row of %d; written behind the end %lld\n", cases, singly, bad - singly,
              N, over);
  std::printf("%lld residual steps on own rows: values whose bits differ from today's %lld, at most %.2g of the value\n", steps, bits, worst);
  const bool good = bad == 0 && over == 0 && other == 0 && worst < 2e-3f;  // two units in the last place of an FP16
  std::printf("%s\n", good ? "PASSED" : "FAILED");
  return good ? 0 : 1;
}
