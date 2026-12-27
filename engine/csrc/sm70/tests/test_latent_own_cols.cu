// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//
// Four cards: onecat_comm_prefill_push_rs_rms_norm_own_cols_fp16 against today's pair, the exchange that gathers
// all columns followed by the slice copy. Every byte of every rank's own columns must be equal, and nothing may be
// written outside the output. Both are also held against a sum and norm worked out here in double precision.
//   (no word)  the test            --spoil  one input value is changed between the two: must say FAILED
//   --time     old and new in turn, five laps of 200 calls each, at 4,096 rows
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

constexpr int W = 4, H = 768, L = H / W, MAXR = 4096, GUARD = 4096;  // GUARD: halves behind the output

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
  __half *part[W], *full[W], *ref[W], *out[W], *w[W];
  std::vector<std::vector<__half>> in(W, std::vector<__half>((size_t)MAXR * H));
  std::vector<__half> hw(H);
  std::mt19937 rng(7);
  std::normal_distribution<float> g(0.f, 1.f);
  for (auto& v : in)
    for (auto& x : v) x = __float2half_rn(0.4f * g(rng));
  for (auto& x : hw) x = __float2half_rn(1.f + 0.2f * g(rng));
  for (int r = 0; r < W; ++r) OK(onecat_session_create(r, &s[r]));
  OK(onecat_comm_create_local_p2p(s, W, c));
  for (int r = 0; r < W; ++r) {
    st[r] = onecat_session_compute_stream(s[r]);
    CU(cudaSetDevice(r));
    CU(cudaMalloc(&part[r], in[r].size() * 2));
    CU(cudaMalloc(&full[r], in[r].size() * 2));
    CU(cudaMalloc(&ref[r], (size_t)MAXR * L * 2));
    CU(cudaMalloc(&out[r], ((size_t)MAXR * L + GUARD) * 2));
    CU(cudaMalloc(&w[r], H * 2));
    CU(cudaMemcpy(part[r], in[r].data(), in[r].size() * 2, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(w[r], hw.data(), H * 2, cudaMemcpyHostToDevice));
    CU(cudaDeviceSynchronize());
  }
  // The engine's streams are its own handles, so buffers are filled by blocking calls, only while every stream is drained.
  auto fill = [&](int r) {
    if (cudaError_t e = cudaSetDevice(r)) return e;
    if (cudaError_t e = cudaMemcpy(full[r], part[r], in[r].size() * 2, cudaMemcpyDeviceToDevice)) return e;
    return cudaDeviceSynchronize();
  };
  auto desc = [&](int r, int rows) {
    OnecatCommRmsNormDesc d{};
    d.hidden_inout = full[r];
    d.norm_weight = w[r];
    d.num_tokens = rows;
    d.hidden_size = H;
    d.eps = 1e-5f;
    return d;
  };
  auto old_pair = [&](int r, int rows) {
    OnecatCommRmsNormDesc d = desc(r, rows);
    if (OnecatStatus e = onecat_comm_prefill_push_rs_rms_norm_ag_fp16(c[r], &d, st[r])) return e;
    OnecatSliceCopyDesc k{};
    k.src = full[r];
    k.dst = ref[r];
    k.num_rows = rows;
    k.copy_cols = L;
    k.src_stride = H;
    k.src_col_off = r * L;
    k.dst_stride = L;
    return onecat_tensor_slice_copy_fp16(&k, st[r]);
  };
  auto own = [&](int r, int rows) {
    OnecatCommRmsNormDesc d = desc(r, rows);
    return onecat_comm_prefill_push_rs_rms_norm_own_cols_fp16(c[r], &d, out[r], L, st[r]);
  };

  // A kernel's first launch loads its code and waits until no card is busy, so every kernel runs once with nothing
  // waiting behind it: the cut alone, then each exchange on all ranks (their first launches do not wait for a peer).
  auto cut_only = [&](int r) {
    OnecatSliceCopyDesc k{};
    k.src = full[r];
    k.dst = ref[r];
    k.num_rows = 8;
    k.copy_cols = L;
    k.src_stride = H;
    k.dst_stride = L;
    return onecat_tensor_slice_copy_fp16(&k, st[r]);
  };
  for (int r = 0; r < W; ++r) {
    CU(fill(r));
    OK(cut_only(r));
    OK(onecat_stream_sync(st[r]));
  }

  if (timed) {
    for (int lap = 0; lap < 5; ++lap)
      for (int form = 0; form < 2; ++form) {
        for (int r = 0; r < W; ++r) OK(onecat_stream_sync(st[r]));
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 200; ++i)
          for (int r = 0; r < W; ++r) OK(form ? own(r, MAXR) : old_pair(r, MAXR));
        for (int r = 0; r < W; ++r) OK(onecat_stream_sync(st[r]));
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200;
        std::printf("lap %d %s %.2f us a call\n", lap, form ? "own quarter" : "all columns + cut", us);
      }
    return 0;
  }

  long long bad = 0, outside = 0, cases = 0;
  double worst = 0;
  for (int rows : {68, 100, 128, 1024, 2052, 3000, MAXR})
    for (int rep = 0; rep < 3; ++rep, ++cases) {
      for (int r = 0; r < W; ++r) {
        CU(fill(r));
        CU(cudaMemset(ref[r], 0xff, (size_t)MAXR * L * 2));
        CU(cudaMemset(out[r], 0xff, ((size_t)MAXR * L + GUARD) * 2));
        CU(cudaDeviceSynchronize());
      }
      for (int r = 0; r < W; ++r) OK(old_pair(r, rows));
      for (int r = 0; r < W; ++r) OK(onecat_stream_sync(st[r]));
      for (int r = 0; r < W; ++r) CU(fill(r));
      if (spoil) {
        CU(cudaSetDevice(1));
        CU(cudaMemset(full[1] + (size_t)(rows - 1) * H + 5, 0x3c, 2));
        CU(cudaDeviceSynchronize());
      }
      for (int r = 0; r < W; ++r) OK(own(r, rows));
      for (int r = 0; r < W; ++r) OK(onecat_stream_sync(st[r]));
      for (int r = 0; r < W; ++r) {
        std::vector<uint16_t> a((size_t)MAXR * L), b((size_t)MAXR * L + GUARD);
        CU(cudaSetDevice(r));
        CU(cudaMemcpy(a.data(), ref[r], a.size() * 2, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(b.data(), out[r], b.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < (size_t)rows * L; ++i) bad += a[i] != b[i];
        for (size_t i = (size_t)rows * L; i < b.size(); ++i) outside += b[i] != 0xffff;
        if (rep == 0 && !spoil)
          for (int t : {0, rows / 2, rows - 1}) {
            std::vector<double> x(H);
            double q = 0;
            for (int j = 0; j < H; ++j) {
              for (int p = 0; p < W; ++p) x[j] += __half2float(in[p][(size_t)t * H + j]);
              q += x[j] * x[j];
            }
            for (int j = 0; j < L; ++j) {
              const double e = x[r * L + j] / std::sqrt(q / H + 1e-5) * __half2float(hw[r * L + j]);
              __half h;
              std::memcpy(&h, &b[(size_t)t * L + j], 2);
              worst = std::fmax(worst, std::fabs(e - __half2float(h)));
            }
          }
      }
    }
  std::printf("%lld cases: %lld values differ from today's pair, %lld written outside, largest distance from double precision %.2e\n",
              cases, bad, outside, worst);
  const bool good = bad == 0 && outside == 0 && worst < 4e-3;
  std::printf("%s\n", good ? "PASSED" : "FAILED");
  return good ? 0 : 1;
}
