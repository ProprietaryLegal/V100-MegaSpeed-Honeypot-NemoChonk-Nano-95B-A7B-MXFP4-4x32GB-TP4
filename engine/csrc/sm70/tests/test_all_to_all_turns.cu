// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//
// Four cards: an all-to-all of more than two turns (a slice above 8 MiB) while ONE card is kept full, so that there only the first blocks of the
// exchange start with the others and the rest come later. The barrier orders matching blocks only. With a short last turn packed more tightly
// than the first, the early blocks of the other cards wrote over bytes that the late blocks had still to read: this test then says FAILED.
// A prompt chunk of 4,096 rows sends 8.45 MB a slice: three turns.
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "onecat/comm.h"
#include "onecat/runtime.h"

#define OK(e)                                                                                        \
  do {                                                                                               \
    OnecatStatus s_ = (e);                                                                           \
    if (s_ != ONECAT_OK) {                                                                           \
      std::printf("FAILED %s:%d %s: %d %s\n", __FILE__, __LINE__, #e, (int)s_, onecat_last_error()); \
      return 1;                                                                                      \
    }                                                                                                \
  } while (0)
#define CU(e)                                                                                        \
  do {                                                                                               \
    cudaError_t c_ = (e);                                                                            \
    if (c_ != cudaSuccess) {                                                                         \
      std::printf("FAILED %s:%d %s: %s\n", __FILE__, __LINE__, #e, cudaGetErrorString(c_));          \
      return 1;                                                                                      \
    }                                                                                                \
  } while (0)

// Two blocks fill an SM (2,048 threads). The first `quick` end at once, the others after `ticks`.
__global__ __launch_bounds__(1024, 2) void crowd_kernel(int quick, long long ticks, uint32_t* out) {
  const long long t0 = clock64();
  long long now = t0;
  if (static_cast<int>(blockIdx.x) >= quick)
    while (now - t0 < ticks) now = clock64();
  if (now == 1) *out = 1u;
}

int main() {
  constexpr int W = 4;
  int n = 0;
  CU(cudaGetDeviceCount(&n));
  if (n < W) {
    std::printf("COULD NOT RUN: %d cards, four are needed\n", n);
    return 2;
  }
  OnecatSession s[W];
  OnecatComm c[W];
  OnecatStream st[W];
  cudaStream_t crowd[W];
  for (int r = 0; r < W; ++r) OK(onecat_session_create(r, &s[r]));
  OK(onecat_comm_create_local_p2p(s, W, c));
  constexpr size_t kMost = (12u << 20) + 4096u;
  std::vector<uint32_t> give[W];
  char *send[W], *recv[W];
  std::mt19937 rng(41);
  for (int r = 0; r < W; ++r) {
    st[r] = onecat_session_compute_stream(s[r]);
    CU(cudaSetDevice(r));
    CU(cudaStreamCreateWithFlags(&crowd[r], cudaStreamNonBlocking));
    CU(cudaMalloc(&send[r], kMost * W));
    CU(cudaMalloc(&recv[r], kMost * W));
    give[r].resize(kMost * W / 4);
    for (auto& x : give[r]) x = rng();
    CU(cudaMemcpy(send[r], give[r].data(), kMost * W, cudaMemcpyHostToDevice));
  }
  std::vector<uint32_t> got(kMost / 4);
  long long wrong = 0, words = 0;
  int bad = 0, runs = 0;
  // 4 MiB a turn: two whole turns and a tail of 16 bytes, 64 KiB (4,096 rows of a prompt), 3 MiB; three whole turns and 4 KiB; one turn; two turns
  for (size_t bytes : {(8u << 20) + 16u, (8u << 20) + 65536u, 11u << 20, (12u << 20) + 4096u, 3u << 20, 7u << 20})
    for (int lap = 0; lap < 12; ++lap, ++runs) {
      for (int r = 0; r < W; ++r) {
        CU(cudaSetDevice(r));
        CU(cudaMemset(recv[r], 0xA5, bytes * W));
        CU(cudaDeviceSynchronize());
      }
      const int late = lap % W;
      CU(cudaSetDevice(late));
      int sms = 0;
      CU(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, late));
      crowd_kernel<<<2 * sms, 1024, 0, crowd[late]>>>(1 + lap / W * 3, 3000000LL, reinterpret_cast<uint32_t*>(send[late]));
      CU(cudaGetLastError());
      std::this_thread::sleep_for(std::chrono::microseconds(300));  // until it lies on the card
      for (int r = 0; r < W; ++r) OK(onecat_comm_all_to_all(c[r], send[r], recv[r], bytes / 2, ONECAT_DTYPE_FP16, st[r]));
      long long now = 0;
      for (int r = 0; r < W; ++r) {
        CU(cudaSetDevice(r));
        CU(cudaDeviceSynchronize());
        for (int p = 0; p < W; ++p) {
          CU(cudaMemcpy(got.data(), recv[r] + p * bytes, bytes, cudaMemcpyDeviceToHost));
          const uint32_t* want = give[p].data() + static_cast<size_t>(r) * bytes / 4;
          for (size_t i = 0; i < bytes / 4; ++i) now += got[i] != want[i];
        }
      }
      if (now) std::printf("%zu bytes a slice, lap %d: %lld words wrong\n", bytes, lap, now), ++bad;
      wrong += now;
      words += static_cast<long long>(bytes / 4) * W * W;
    }
  std::printf("%d exchanges, %lld words: %lld wrong in %d exchanges\n%s\n", runs, words, wrong, bad, wrong ? "FAILED" : "PASSED");
  return wrong ? 1 : 0;
}
