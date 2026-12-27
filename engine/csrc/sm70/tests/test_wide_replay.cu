// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//
// tools/v2/extract_wide_replay.sh PACK DIR
// test_wide_replay DIR RECORDINGS edges|bytes|spoil|time|rows
// "rows" times flags 2 and 5 against the row exchange.
// Recorded first mixer partials and streams, real TP4 weights. The two GEMMs
// reproduce projection sizes and traffic, not the computation of a whole FFN.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "onecat/comm.h"
#include "onecat/ops_gemm.h"
#include "onecat/runtime.h"

namespace {
using H = __half;
constexpr int W = 4, D = 3072, K = 1024, N = 4096, Guard = 32, Iter = 32;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAILED line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
#define CU(x) do { auto err_ = (x); if (err_ != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(err_)); CHECK(err_ == cudaSuccess); } } while (0)
#define OK(x) do { auto err_ = (x); if (err_ != ONECAT_OK) { std::fprintf(stderr, "%s\n", onecat_last_error()); CHECK(err_ == ONECAT_OK); } } while (0)

template<class T>
std::vector<T> load(const std::string& path, size_t count) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f || f.tellg() != std::streamoff(count * sizeof(T))) {
    std::fprintf(stderr, "FAILED input %s, expected %zu bytes\n", path.c_str(), count * sizeof(T));
    std::exit(1);
  }
  std::vector<T> blob(count);
  CHECK(f.seekg(0).read(reinterpret_cast<char*>(blob.data()), count * sizeof(T)));
  return blob;
}

struct Outputs {
  H *streams, *a, *b;
};

struct Card {
  OnecatSession session;
  OnecatComm comm;
  OnecatStream st;
  H *streams, *partial, *sum, *q, *o, *hidden, *update, *norm[2];
  float *write, *retain, *read[2];
  Outputs ref, got;
  OnecatEvent events[Iter * 3 + 1];
  std::vector<void*> allocations;

  template<class T> T* alloc(size_t n) {
    T* p;
    CU(cudaMalloc(&p, n * sizeof(T)));
    allocations.push_back(p);
    return p;
  }
  template<class T> T* put(const std::vector<T>& blob) {
    T* p = alloc<T>(blob.size());
    CU(cudaMemcpy(p, blob.data(), blob.size()*sizeof(T), cudaMemcpyHostToDevice));
    return p;
  }

  void exchange(int n, bool second, int flags, Outputs out, H* input, H* up, bool fast) {
    OnecatCommWideResDesc d{};
    d.streams_in = input;
    d.streams_out = out.streams;
    d.update_partial = up;
    d.write_logit = write;
    d.retention_logit = retain;
    d.read_logit1 = read[0];
    d.norm_weight1 = norm[0];
    d.out1 = out.a;
    if (second) {
      d.read_logit2 = read[1];
      d.norm_weight2 = norm[1];
      d.out2 = out.b;
    }
    d.num_tokens = n;
    d.num_streams = 3;
    d.hidden_size = D;
    d.max_forget = 0.1f;
    d.eps1 = d.eps2 = 1e-5f;
    if (fast) {
      OK(onecat_comm_prefill_wide_res_fast_fp16(comm, &d, flags, st));
    } else if (flags) {
      OK(onecat_comm_prefill_wide_res_rows_fp16(comm, &d, flags, st));
    } else {
      OK(onecat_comm_prefill_push_rs_wide_res_rmsnorm_ag_fp16(comm, &d, st));
    }
  }

  void projections(int rank, int n, bool own) {
    int rows = own ? n / W : n, offset = own ? rank * rows * D : 0;
    OnecatGemmFp16Desc m{};
    m.a = got.a + offset;
    m.b = q;
    m.c = hidden;
    m.m = rows;
    m.n = K;
    m.k = D;
    m.alpha = 1.f;
    m.accumulate_fp32 = true;
    OK(onecat_gemm_fp16(session, &m, st));
    m.a = hidden;
    m.b = o;
    m.c = update + offset;
    m.n = D;
    m.k = K;
    OK(onecat_gemm_fp16(session, &m, st));
  }
};

// All bytes, including other ranks' rows and the ends of all three buffers.
__global__ void compare(Outputs ref, Outputs got, const H* original, int n, int r, int mask, int* bad) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n*D + Guard) return;
  const bool own = i < n*D && i / (n*D/W) == r;
  for (int k = 0; k < 2; ++k) {
    const H* a = k ? ref.b : ref.a;
    const H* b = k ? got.b : got.a;
    const unsigned short target = (i < n*D && (own || !(mask & (2 << k)))) ? __half_as_ushort(a[i]) : 0x7e7e;
    if (target != __half_as_ushort(b[i])) atomicMin(bad + k, i);
  }
  for (int j = 3*i; j < 3*i+3 && j < 3*n*D + Guard; ++j) {
    const unsigned short target = j >= 3*n*D ? 0x7e7e : __half_as_ushort(own ? ref.streams[j] : original[j]);
    if (target != __half_as_ushort(got.streams[j])) atomicMin(bad + 2, j);
  }
}

void reset(const Outputs& b, const H* original, int n) {
  CU(cudaMemcpy(b.streams, original, n*3*D*2, cudaMemcpyDeviceToDevice));
  CU(cudaMemset(b.streams+n*3*D, 0x7e, Guard*2));
  CU(cudaMemset(b.a, 0x7e, (n*D+Guard)*2));
  CU(cudaMemset(b.b, 0x7e, (n*D+Guard)*2));
  CU(cudaDeviceSynchronize());
}

// Independent scalar FP32 reference on a full row, with model FP16 rounding
// points. Permit CPU/GPU differences in exp, inverse sqrt and summation only
// here. The full GPU comparison above has no tolerance.
void reference(Card& card, int row, const std::vector<H>& sum, const std::string& dir) {
  auto write = load<float>(dir+"write", 3), retain = load<float>(dir+"retain", 3);
  auto read1 = load<float>(dir+"read1", 3), read2 = load<float>(dir+"read2", 3);
  auto copy = [](const H* src, int length) {
    std::vector<H> values(length);
    CU(cudaMemcpy(values.data(), src, length*2, cudaMemcpyDeviceToHost));
    return values;
  };
  const auto st = copy(card.streams + row*3*D, 3*D);
  const auto updated = copy(card.got.streams + row*3*D, 3*D);
  auto near = [](float actual, float expected) {
    if (!(std::abs(actual-expected) <= 0.0001f + 0.002f * std::abs(expected))) {
      std::fprintf(stderr, "FAILED FP32 actual=%g expected=%g\n", actual, expected);
      std::exit(1);
    }
  };
  for (int k : {0,1}) {
    const auto norm = load<H>(dir + (k ? "norm2" : "norm1"), D);
    const auto out = copy((k ? card.got.b : card.got.a) + row*D, D);
    float mix[D], squares = 0;
    for (int i = 0; i < D; ++i) {
      float x = 0;
      for (int s = 0; s < 3; ++s) {
        const float w = 2.f / (1.f + std::exp(-write[s]));
        const float keep = 1.f - 0.1f / (1.f + std::exp(retain[s]));
        const float read = float(H(1.f / (1.f + std::exp(-(k ? read2 : read1)[s]))));
        const float y = float(H(std::fma(w, float(sum[row*D+i]), keep * float(st[s*D+i]))));
        near(float(updated[s*D+i]), y);
        x = std::fma(read, y, x);
      }
      mix[i] = float(H(x));
      squares += mix[i]*mix[i];
    }
    CHECK(squares > 0 && std::isfinite(squares));
    for (int i = 0; i < D; ++i)
      near(float(out[i]), mix[i] / std::sqrt(squares/D + 1e-5f) * float(norm[i]));
  }
}

using Board = std::array<Card,W>;
void drain(Board& cards) {
  for (auto& c : cards) OK(onecat_stream_sync(c.st));
}

void check_outputs(Board& cards, int n, int flags, bool second) {
  for (int r = 0; r < W; ++r) {
    CU(cudaSetDevice(r));
    Card& c = cards[r];
    int* bad;
    CU(cudaMalloc(&bad, 3*sizeof(int)));
    CU(cudaMemset(bad, 0x7f, 3*sizeof(int)));
    compare<<<(n*D+Guard+255)/256,256>>>(c.ref, c.got, c.streams, n, r, flags, bad);
    CU(cudaGetLastError());
    int errors[3];
    CU(cudaMemcpy(errors, bad, sizeof(errors), cudaMemcpyDeviceToHost));
    CU(cudaFree(bad));
    for (int i = 0; i < 3; ++i) if (errors[i] != 0x7f7f7f7f) {
      std::fprintf(stderr, "FAILED n=%d R%d flags=%d rank=%d %s[%d]\n", n, second+1, flags, r,
                   i == 2 ? "streams" : (i ? "out2" : "out1"), errors[i]);
      std::exit(1);
    }
  }
}

void prepare(Board& cards, int n) {
  for (int r = 0; r < W; ++r) {
    CU(cudaSetDevice(r));
    Card& c = cards[r];
    reset(c.ref, c.streams, n);
    reset(c.got, c.streams, n);
  }
}

void verify(Board& cards, const std::vector<H>& sum, const std::string& dir, int n,
            int flags, bool second, bool spoil) {
  prepare(cards, n);
  for (Card& c : cards) c.exchange(n, second, 0, c.ref, c.ref.streams, c.partial, false);
  drain(cards);
  if (spoil) {
    CU(cudaSetDevice(1));
    H x(42.f);
    CU(cudaMemcpy(cards[1].partial + 1, &x, 2, cudaMemcpyHostToDevice));
  }
  for (Card& c : cards) c.exchange(n, second, flags, c.got, c.got.streams, flags & 1 ? c.sum : c.partial, true);
  drain(cards);
  check_outputs(cards, n, flags, second);
  if (second && !flags && n == N) {
    for (int r = 0; r < W; ++r) {
      CU(cudaSetDevice(r));
      reference(cards[r], r*n/W, sum, dir);
    }
  }
}

void replay(Board& cards, bool own, int n, bool fast, int laps, int lap) {
  for (auto& c : cards) OK(onecat_event_record(c.events[0], c.st));
  for (int t = 0; t < laps; ++t) {
    for (auto& c : cards) {
      c.exchange(n, false, own ? 2 : 0, c.got, c.streams, c.partial, fast);
      OK(onecat_event_record(c.events[3*t+1], c.st));
    }
    for (int r = 0; r < W; ++r) {
      auto& c = cards[r];
      c.projections(r, n, own);
      OK(onecat_event_record(c.events[3*t+2], c.st));
    }
    for (auto& c : cards) {
      c.exchange(n, true, own ? 5 : 0, c.got, c.got.streams, c.update, fast);
      OK(onecat_event_record(c.events[3*t+3], c.st));
    }
  }
  drain(cards);
  if (lap < 0) return;
  float slow = 0, high[3]{};
  for (auto& c : cards) {
    float us;
    OK(onecat_event_elapsed_us(c.events[0], c.events[3*laps], &us));
    slow = std::max(slow, us/laps);
    float times[3]{};
    for (int i = 0; i < 3*laps; ++i) {
      OK(onecat_event_elapsed_us(c.events[i], c.events[i+1], &us));
      times[i%3] += us;
    }
    for (int j = 0; j < 3; ++j) high[j] = std::max(high[j], times[j]/laps);
  }
  std::printf("n=%d own=%d lap=%d fast=%d us=%.2f R1=%.2f pair=%.2f R2=%.2f\n",
              n, own, lap, fast, slow, high[0], high[1], high[2]);
  std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
  CHECK(argc == 4);
  const std::string dir = std::string(argv[1])+"/", data = argv[2], mode = argv[3];
  CHECK(mode == "time" || mode == "rows" || mode == "edges" || mode == "spoil" || mode == "bytes");
  int devices;
  CU(cudaGetDeviceCount(&devices));
  CHECK(devices == W);
  Board cards{};
  OnecatSession sessions[W];
  OnecatComm comms[W];
  for (int r = 0; r < W; ++r) OK(onecat_session_create(r, &sessions[r]));
  OK(onecat_comm_create_local_p2p(sessions, W, comms));
  std::array<std::vector<H>,W> parts;
  auto prefix = [&](int r) { return data + "/n4096-c0-r" + std::to_string(r) + "/00-"; };
  for (int r = 0; r < W; ++r) parts[r] = load<H>(prefix(r)+"mix_part.bin", N*D);
  std::vector<H> sum(N*D);
  for (int i = 0; i < N*D; ++i) {
    const float a = float(parts[0][i]) + float(parts[2][i]);
    const float b = float(parts[1][i]) + float(parts[3][i]);
    sum[i] = H(a+b);
  }
  for (int r = 0; r < W; ++r) {
    CU(cudaSetDevice(r));
    auto& c = cards[r];
    c.session = sessions[r];
    c.comm = comms[r];
    c.st = onecat_session_compute_stream(c.session);
    c.streams = c.put(load<H>(prefix(r)+"streams.bin", N*3*D));
    c.partial = c.put(parts[r]);
    c.sum = c.put(sum);
    c.write = c.put(load<float>(dir+"write", 3));
    c.retain = c.put(load<float>(dir+"retain", 3));
    for (int k : {0,1}) {
      c.read[k] = c.put(load<float>(dir+"read"+std::to_string(k+1), 3));
      c.norm[k] = c.put(load<H>(dir+"norm"+std::to_string(k+1), D));
    }
    for (auto b : {&c.ref,&c.got})
      *b = {c.alloc<H>(N*3*D+Guard), c.alloc<H>(N*D+Guard), c.alloc<H>(N*D+Guard)};
    if (mode == "time" || mode == "rows") {
      c.q = c.put(load<H>(dir+std::to_string(r)+".q", K*D));
      c.o = c.put(load<H>(dir+std::to_string(r)+".o", K*D));
      c.hidden = c.alloc<H>(N*K);
      c.update = c.alloc<H>(N*D);
      OK(onecat_gemm_fp16_load_code(c.session, c.st));
      for (auto& event : c.events) OK(onecat_event_create(c.session, true, &event));
    }
    CU(cudaDeviceSynchronize());
  }
  if (mode == "time" || mode == "rows") {
    const bool own = mode == "rows";
    for (int n : {4096,1024,256}) {
      for (bool fast : {false,true}) replay(cards, own, n, fast, 1, -1);
      prepare(cards, n);
      replay(cards, own, n, false, 5, -1);
      for (auto& c : cards) std::swap(c.got, c.ref);
      replay(cards, own, n, true, 5, -1);
      check_outputs(cards, n, own ? 5 : 0, true);
      for (int lap = 0; lap < 5; ++lap)
        for (int j : {0,1}) replay(cards, own, n, (j+lap)%2, Iter, lap);
      check_outputs(cards, n, own ? 5 : 0, true);
    }
  } else {
    for (int n : {68,4096,72,252,256,320,324,1024,1816,1820,1824,2048,3636,3640,3644,4092}) {
      for (bool second : {false,true}) {
        for (int flags = 0; flags < 8; ++flags) {
          verify(cards, sum, dir, n, flags, second, mode == "spoil");
          CHECK(mode != "spoil");
        }
      }
      std::printf("n=%d both reads x eight masks, streams and guards byte equal\n", n);
      std::fflush(stdout);
      if (mode == "edges" && n == N) break;
    }
  }
  for (int r = 0; r < W; ++r) {
    CU(cudaSetDevice(r));
    for (auto p : cards[r].allocations) CU(cudaFree(p));
    for (auto event : cards[r].events) if (event) onecat_event_destroy(event);
    onecat_comm_destroy(comms[r]);
    onecat_session_destroy(sessions[r]);
  }
  std::puts("PASS");
}
