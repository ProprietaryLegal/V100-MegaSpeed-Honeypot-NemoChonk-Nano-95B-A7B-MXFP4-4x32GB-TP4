// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//
// Four cards: the exchanges of nvlink_rows_direct.cuh (heads across, routed rows, latent norm of own rows) against the staged ones
// that test_rows_to_cols, test_split_rows and test_rows_exchange have proven: every byte of every buffer alike, singly at row counts
// from 1 to 1,024 a card, then 60 of them behind each other without a wait, staged and direct mixed, on shared buffers.
//   (no word) the test      --spoil  one input value differs between the two: must say FAILED
//   --time    staged and direct in turn, five laps of 200 calls, 4,096 and 1,024 rows; the routed rows also as three all-gathers
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "onecat/comm.h"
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

constexpr int W = 4, LAT = 768, K = 10, MAXR = 1024;
constexpr size_t kGuard = 4096;
enum Op { kHeads384, kHeads1024, kRoutes, kNorm, kOps };
const char* const kNames[] = {"heads across, 384 a card", "heads across, 1,024 a card", "routed rows", "latent norm, own rows"};
constexpr size_t kHeadBytes = (size_t)MAXR * W * 1024 * 2, kLatBytes = (size_t)MAXR * W * LAT * 2, kIdBytes = (size_t)MAXR * W * K * 4;
struct Set {  // what one form works on, on one card
  char *src, *dst, *latent, *ids, *weights;
};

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
  std::mt19937 rng(23);
  std::normal_distribution<float> g(0.f, 0.7f);
  Set set[2][W];
  char* norm[W];
  const size_t bytes[] = {kHeadBytes, kHeadBytes, kLatBytes, kIdBytes, kIdBytes};
  std::vector<char> start[W][5];
  std::vector<__half> w(LAT);
  for (auto& x : w) x = __float2half_rn(1.f + 0.2f * g(rng));
  for (int r = 0; r < W; ++r) {
    CU(cudaSetDevice(r));
    CU(cudaMalloc(&norm[r], LAT * 2));
    CU(cudaMemcpy(norm[r], w.data(), LAT * 2, cudaMemcpyHostToDevice));
    for (int b = 0; b < 5; ++b) {
      start[r][b].resize(bytes[b] + kGuard);
      if (b == 2) {
        auto* h = reinterpret_cast<__half*>(start[r][b].data());
        for (size_t i = 0; i < start[r][b].size() / 2; ++i) h[i] = __float2half_rn(g(rng));
      } else {
        auto* u = reinterpret_cast<uint32_t*>(start[r][b].data());
        for (size_t i = 0; i < start[r][b].size() / 4; ++i) u[i] = rng();
      }
    }
    for (int f = 0; f < 2; ++f) {
      char** p[] = {&set[f][r].src, &set[f][r].dst, &set[f][r].latent, &set[f][r].ids, &set[f][r].weights};
      for (int b = 0; b < 5; ++b) CU(cudaMalloc(p[b], bytes[b] + kGuard));
    }
  }
  auto reset = [&](int f) {
    for (int r = 0; r < W; ++r) {
      if (cudaError_t e = cudaSetDevice(r)) return e;
      char* p[] = {set[f][r].src, set[f][r].dst, set[f][r].latent, set[f][r].ids, set[f][r].weights};
      for (int b = 0; b < 5; ++b)
        if (cudaError_t e = cudaMemcpy(p[b], start[r][b].data(), bytes[b] + kGuard, cudaMemcpyHostToDevice)) return e;
      if (cudaError_t e = cudaDeviceSynchronize()) return e;
    }
    return cudaSuccess;
  };
  // rows: of one card. gathers: the routed rows by three all-gathers, as the engine did it
  auto run = [&](Op op, bool direct, int f, int rows, bool gathers = false) {
    for (int r = 0; r < W; ++r) {
      const Set& b = set[f][r];
      if (op == kHeads384 || op == kHeads1024) {
        const int cols = op == kHeads384 ? 384 : 1024;
        OK(direct ? onecat_comm_prefill_rows_to_cols_direct(c[r], b.src, b.dst, rows, cols, st[r])
                  : onecat_comm_prefill_rows_to_cols_fp16(c[r], b.src, b.dst, rows, cols, st[r]));
      } else if (op == kRoutes && gathers) {
        const size_t first = (size_t)r * rows;
        OK(onecat_comm_all_gather(c[r], b.ids + first * K * 4, b.ids, (size_t)rows * K, ONECAT_DTYPE_FP32, st[r]));
        OK(onecat_comm_all_gather(c[r], b.weights + first * K * 4, b.weights, (size_t)rows * K, ONECAT_DTYPE_FP32, st[r]));
        OK(onecat_comm_all_gather(c[r], b.latent + first * LAT * 2, b.latent, (size_t)rows * LAT, ONECAT_DTYPE_FP16, st[r]));
      } else if (op == kRoutes) {
        OK(direct ? onecat_comm_prefill_gather_routes_direct(c[r], b.latent, (int32_t*)b.ids, (float*)b.weights, rows, LAT, K, st[r])
                  : onecat_comm_prefill_gather_routes(c[r], b.latent, (int32_t*)b.ids, (float*)b.weights, rows, LAT, K, st[r]));
      } else {
        OnecatCommRmsNormDesc d{};
        d.hidden_inout = b.latent;
        d.norm_weight = norm[r];
        d.num_tokens = rows * W;
        d.hidden_size = LAT;
        d.eps = 1e-5f;
        OK(direct ? onecat_comm_prefill_own_rows_norm_direct(c[r], &d, st[r])
                  : onecat_comm_prefill_push_rs_rms_norm_own_rows_fp16(c[r], &d, st[r]));
      }
    }
    return 0;
  };
  long long differ = 0, buffers = 0;
  auto compare = [&] {
    std::vector<char> x, y;
    for (int r = 0; r < W; ++r) {
      if (cudaError_t e = cudaSetDevice(r)) return e;
      char* p[2][5];
      for (int f = 0; f < 2; ++f) {
        char* q[] = {set[f][r].src, set[f][r].dst, set[f][r].latent, set[f][r].ids, set[f][r].weights};
        std::memcpy(p[f], q, sizeof(q));
      }
      for (int b = 0; b < 5; ++b, ++buffers) {
        x.resize(bytes[b] + kGuard);
        y.resize(bytes[b] + kGuard);
        if (cudaError_t e = cudaMemcpy(x.data(), p[0][b], x.size(), cudaMemcpyDeviceToHost)) return e;
        if (cudaError_t e = cudaMemcpy(y.data(), p[1][b], y.size(), cudaMemcpyDeviceToHost)) return e;
        differ += std::memcmp(x.data(), y.data(), x.size()) != 0;
      }
    }
    return cudaSuccess;
  };
  // every kernel once with nothing behind it (a first launch waits until no card is busy)
  CU(reset(0));
  for (int op = 0; op < kOps; ++op)
    for (int form = 0; form < 3; ++form)
      if (run((Op)op, form == 1, 0, 64, form == 2) || drain()) return 1;

  if (timed) {
    for (int rows : {1024, 256})
      for (int op = 0; op < kOps; ++op)
        for (int lap = 0; lap < 5; ++lap) {
          double us[3] = {0, 0, 0};
          const int forms = op == kRoutes ? 3 : 2;
          for (int k = 0; k < forms; ++k) {
            const int f = (k + lap) % forms;
            if (drain()) return 1;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 200; ++i)
              if (run((Op)op, f == 1, 0, rows, f == 2)) return 1;
            if (drain()) return 1;
            us[f] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200;
          }
          std::printf("%4d rows, %s, lap %d: staged %.1f us, direct %.1f us", rows * W, kNames[op], lap, us[0], us[1]);
          if (forms == 3) std::printf(", three all-gathers %.1f us", us[2]);
          std::printf("\n");
        }
    return 0;
  }

  for (int rows : {1, 3, 17, 64, 75, 256, 333, 1024})
    for (int op = 0; op < kOps; ++op) {
      CU(reset(0));
      CU(reset(1));
      if (run((Op)op, false, 0, rows) || drain()) return 1;
      if (spoil) {
        const int cols = op == kHeads384 ? 384 : 1024;
        char* at = op < kRoutes ? set[1][2].src + ((size_t)rows * cols + 3) * 2 : set[1][2].latent + ((size_t)rows * 2 * LAT + 3) * 2;
        CU(cudaSetDevice(2));
        CU(cudaMemset(at, 0x35, 2));
        CU(cudaDeviceSynchronize());
      }
      if (run((Op)op, true, 1, rows) || drain()) return 1;
      const long long before = differ;
      CU(compare());
      if (differ != before && !spoil) std::printf("%s, %d rows a card: %lld buffers differ\n", kNames[op], rows, differ - before);
    }
  const long long singly = differ;
  for (int round = 0; round < 4; ++round) {
    CU(reset(0));
    CU(reset(1));
    for (int i = 0; i < 60; ++i) {
      const Op op = (Op)(rng() % kOps);
      const int rows = rng() % 3 ? 1024 : (int)(rng() % 1024) + 1;
      if (run(op, false, 0, rows)) return 1;
      if (run(op, rng() % 4 != 0, 1, rows)) return 1;  // the second set: mostly direct, now and then staged between them
    }
    if (drain()) return 1;
    CU(compare());
  }
  std::printf("%lld buffers compared: %lld differ singly, %lld behind rows of 60\n", buffers, singly, differ - singly);
  std::printf("%s\n", differ == 0 ? "PASSED" : "FAILED");
  return differ == 0 ? 0 : 1;
}
