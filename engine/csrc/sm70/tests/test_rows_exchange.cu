// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//
// Four cards: onecat_comm_prefill_wide_res_rows_fp16 (every combination of flags it serves) and
// onecat_comm_prefill_push_rs_rms_norm_own_rows_fp16 against today's exchanges of the same inputs. What the new ones write must
// have today's bytes; what they leave out must be untouched. Then 40 exchanges of all kinds queued behind each other without a
// wait, so that a stage slot used too early would show.
//   (no word) the test      --spoil  one input value differs between the two: must say FAILED
//   --time    today's and the new form in turn, five laps of 100 calls, 4,096 and 1,024 rows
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

constexpr int W = 4, H = 3072, LAT = 768, S = 3;
struct Kind {
  int flags;     // -1: the latent norm
  bool second;   // second read
};
constexpr Kind kKinds[] = {{1, false}, {2, false}, {1, true}, {4, true}, {5, true}, {-1, false}};

struct Card {
  OnecatSession s;
  OnecatComm c;
  OnecatStream st;
  char *update, *own_update, *streams, *latent, *w1, *w2, *logits;
};
struct Bufs {  // one exchange's in-and-outputs on one card
  char *streams, *out1, *out2;
};

int main(int argc, char** argv) {
  const bool spoil = argc > 1 && !std::strcmp(argv[1], "--spoil"), timed = argc > 1 && !std::strcmp(argv[1], "--time");
  int n = 0;
  CU(cudaGetDeviceCount(&n));
  if (n < W) {
    std::printf("COULD NOT RUN: %d cards, four are needed\n", n);
    return 2;
  }
  const int maxr = timed ? 4096 : 1100;
  const size_t uB = (size_t)maxr * H * 2, sB = uB * S, lB = (size_t)maxr * LAT * 2;
  Card k[W];
  OnecatSession s[W];
  OnecatComm c[W];
  for (int r = 0; r < W; ++r) OK(onecat_session_create(r, &s[r]));
  OK(onecat_comm_create_local_p2p(s, W, c));
  std::mt19937 rng(11);
  std::normal_distribution<float> g(0.f, 0.5f);
  std::vector<__half> one(H), two(H), st0(uB / 2 * S);
  for (auto& x : one) x = __float2half_rn(1.f + 0.2f * g(rng));
  for (auto& x : two) x = __float2half_rn(1.f + 0.2f * g(rng));
  for (auto& x : st0) x = __float2half_rn(g(rng));
  const float logits[12] = {0.3f, -0.4f, 1.1f, 2.0f, 1.5f, 0.7f, 0.2f, -1.0f, 0.9f, -0.3f, 0.8f, 0.1f};
  for (int r = 0; r < W; ++r) {
    k[r].s = s[r];
    k[r].c = c[r];
    k[r].st = onecat_session_compute_stream(s[r]);
    CU(cudaSetDevice(r));
    std::vector<__half> u(uB / 2), l(lB / 2);
    for (auto& x : u) x = __float2half_rn(g(rng));
    for (auto& x : l) x = __float2half_rn(g(rng));
    auto put = [&](char** p, const void* v, size_t b) {
      cudaError_t e = cudaMalloc(p, b);
      return e ? e : cudaMemcpy(*p, v, b, cudaMemcpyHostToDevice);
    };
    CU(put(&k[r].update, u.data(), uB));
    CU(put(&k[r].own_update, u.data(), uB));
    CU(put(&k[r].streams, st0.data(), sB));
    CU(put(&k[r].latent, l.data(), lB));
    CU(put(&k[r].w1, one.data(), H * 2));
    CU(put(&k[r].w2, two.data(), H * 2));
    CU(put(&k[r].logits, logits, sizeof(logits)));
  }
  auto desc = [&](int r, const Kind& q, const Bufs& b, int rows, bool complete) {
    OnecatCommWideResDesc d{};
    d.streams_in = d.streams_out = b.streams;
    d.update_partial = complete ? k[r].own_update : k[r].update;
    const float* L = (const float*)k[r].logits;
    d.write_logit = L;
    d.retention_logit = L + 3;
    d.read_logit1 = L + 6;
    d.norm_weight1 = k[r].w1;
    d.out1 = b.out1;
    if (q.second) {
      d.read_logit2 = L + 9;
      d.norm_weight2 = k[r].w2;
      d.out2 = b.out2;
    }
    d.num_tokens = rows;
    d.num_streams = S;
    d.hidden_size = H;
    d.max_forget = 0.4f;
    d.eps1 = d.eps2 = 1e-5f;
    return d;
  };
  auto norm = [&](int r, const Bufs& b, int rows) {
    OnecatCommRmsNormDesc d{};
    d.hidden_inout = b.out1;
    d.norm_weight = k[r].w1;
    d.num_tokens = rows;
    d.hidden_size = LAT;
    d.eps = 1e-5f;
    return d;
  };
  // fresh: today's form or the new one
  auto run = [&](int r, const Kind& q, const Bufs& b, int rows, bool fresh) {
    if (q.flags < 0) {
      const OnecatCommRmsNormDesc d = norm(r, b, rows);
      return fresh ? onecat_comm_prefill_push_rs_rms_norm_own_rows_fp16(c[r], &d, k[r].st)
                   : onecat_comm_prefill_push_rs_rms_norm_ag_fp16(c[r], &d, k[r].st);
    }
    const OnecatCommWideResDesc d = desc(r, q, b, rows, q.flags & 1);
    return fresh ? onecat_comm_prefill_wide_res_rows_fp16(c[r], &d, q.flags, k[r].st)
                 : onecat_comm_prefill_push_rs_wide_res_rmsnorm_ag_fp16(c[r], &d, k[r].st);
  };
  auto make = [&](Bufs& b, int r) {
    if (cudaError_t e = cudaSetDevice(r)) return e;
    if (cudaError_t e = cudaMalloc(&b.streams, sB)) return e;
    if (cudaError_t e = cudaMalloc(&b.out1, uB)) return e;
    return cudaMalloc(&b.out2, uB);
  };
  auto fill = [&](const Bufs& b, int r, const Kind& q) {
    if (cudaError_t e = cudaSetDevice(r)) return e;
    if (cudaError_t e = cudaMemcpy(b.streams, k[r].streams, sB, cudaMemcpyDeviceToDevice)) return e;
    if (cudaError_t e = cudaMemset(b.out1, 0x7e, uB)) return e;
    if (cudaError_t e = cudaMemset(b.out2, 0x7e, uB)) return e;
    if (q.flags < 0)
      if (cudaError_t e = cudaMemcpy(b.out1, k[r].latent, lB, cudaMemcpyDeviceToDevice)) return e;
    return cudaDeviceSynchronize();
  };
  // an update that is complete for the own rows: the others' partials are zero there, so today's reduction gives the same
  auto complete = [&](int rows) {
    for (int r = 0; r < W; ++r) {
      if (cudaError_t e = cudaSetDevice(r)) return e;
      if (cudaError_t e = cudaMemset(k[r].own_update, 0, uB)) return e;
      const size_t row = (size_t)H * 2, share = rows / W, at = r * share * row;
      if (cudaError_t e = cudaMemcpy(k[r].own_update + at, k[r].update + at, share * row, cudaMemcpyDeviceToDevice)) return e;
      if (cudaError_t e = cudaDeviceSynchronize()) return e;
    }
    return cudaSuccess;
  };
  auto drain = [&] {
    for (int r = 0; r < W; ++r) OK(onecat_stream_sync(k[r].st));
    return 0;
  };
  Bufs old_[W], new_[W];
  for (int r = 0; r < W; ++r) {
    CU(make(old_[r], r));
    CU(make(new_[r], r));
  }
  // every kernel once with nothing behind it (a first launch waits until no card is busy)
  CU(complete(256));
  for (const Kind& q : kKinds)
    for (int fresh = 0; fresh < 2; ++fresh) {
      for (int r = 0; r < W; ++r) CU(fill(new_[r], r, q));
      for (int r = 0; r < W; ++r) OK(run(r, q, new_[r], 256, fresh));
      if (drain()) return 1;
    }

  if (timed) {
    for (int rows : {4096, 1024}) {
      CU(complete(rows));
      for (const Kind& q : kKinds)
        for (int lap = 0; lap < 5; ++lap) {
          double us[2];
          for (int f : {lap & 1, 1 - (lap & 1)}) {
            if (drain()) return 1;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 100; ++i)
              for (int r = 0; r < W; ++r) OK(run(r, q, new_[r], rows, f));
            if (drain()) return 1;
            us[f] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100;
          }
          std::printf("%4d rows, flags %2d, %d reads, lap %d: today %.1f us, new %.1f us\n", rows, q.flags, q.second ? 2 : 1, lap, us[0],
                      us[1]);
        }
    }
    return 0;
  }

  {  // flags the kernel uses for itself, or does not know, are refused
    const OnecatCommWideResDesc d = desc(0, kKinds[0], old_[0], 256, true);
    for (int32_t f : {8, 9, 16, -1})
      if (onecat_comm_prefill_wide_res_rows_fp16(c[0], &d, f, k[0].st) != ONECAT_ERR_INVALID_ARG) {
        std::printf("flags %d were not refused\nFAILED\n", f);
        return 1;
      }
  }
  long long bad = 0, touched = 0, cases = 0;
  auto compare = [&](const Bufs* a, const Bufs* b, const Kind& q, int rows) {
    const size_t share = rows / W;
    std::vector<char> x, y;
    auto look = [&](int r, const char* p, const char* m, size_t row, size_t bytes, bool own_only, bool rest_untouched) {
      x.resize(bytes);
      y.resize(bytes);
      if (cudaMemcpy(x.data(), p, bytes, cudaMemcpyDeviceToHost) || cudaMemcpy(y.data(), m, bytes, cudaMemcpyDeviceToHost)) ++bad;
      for (size_t t = 0; t < (size_t)rows; ++t) {
        const bool own = t / share == (size_t)r;
        if (own || !own_only) {
          bad += std::memcmp(&x[t * row], &y[t * row], row) != 0;
        } else if (rest_untouched) {
          for (size_t i = 0; i < row; ++i) touched += y[t * row + i] != 0x7e;
        }
      }
      for (size_t i = rows * row; i < bytes; ++i) touched += y[i] != x[i];
    };
    for (int r = 0; r < W; ++r, ++cases) {
      cudaSetDevice(r);
      if (q.flags < 0) {
        look(r, a[r].out1, b[r].out1, LAT * 2, lB, true, false);
        continue;
      }
      look(r, a[r].streams, b[r].streams, H * 2 * S, sB, false, false);
      look(r, a[r].out1, b[r].out1, H * 2, uB, q.flags & 2, true);
      if (q.second) look(r, a[r].out2, b[r].out2, H * 2, uB, q.flags & 4, true);
    }
  };
  for (int rows : {68, 256, 300, 512, 1024, 1100})
    for (const Kind& q : kKinds) {
      CU(complete(rows));
      for (int r = 0; r < W; ++r) {
        CU(fill(old_[r], r, q));
        CU(fill(new_[r], r, q));
      }
      for (int r = 0; r < W; ++r) OK(run(r, q, old_[r], rows, false));
      if (drain()) return 1;
      if (spoil) {
        CU(cudaSetDevice(2));
        const size_t at = ((size_t)(rows / 2) * H + 7) * 2;
        CU(cudaMemset(k[2].own_update + at, 0x40, 2));
        CU(cudaMemset(k[2].update + at, 0x40, 2));
        if (q.flags < 0) CU(cudaMemset(new_[2].out1 + ((size_t)(rows / 2) * LAT + 7) * 2, 0x40, 2));
        CU(cudaDeviceSynchronize());
      }
      for (int r = 0; r < W; ++r) OK(run(r, q, new_[r], rows, true));
      if (drain()) return 1;
      compare(old_, new_, q, rows);
    }
  const long long singly = bad;
  // a row of 40, today's and new ones mixed, nothing waits in between; each has buffers of its own
  constexpr int N = 40;
  const int rows = 1024;
  CU(complete(rows));
  std::vector<Kind> plan;
  std::vector<int> form;
  std::vector<std::vector<Bufs>> chain(N, std::vector<Bufs>(W));
  for (int i = 0; i < N; ++i) {
    plan.push_back(kKinds[rng() % 6]);
    form.push_back(rng() % 4 != 0);
    for (int r = 0; r < W; ++r) {
      CU(make(chain[i][r], r));
      CU(fill(chain[i][r], r, plan[i]));
    }
  }
  for (int i = 0; i < N; ++i)
    for (int r = 0; r < W; ++r) OK(run(r, plan[i], chain[i][r], rows, form[i]));
  if (drain()) return 1;
  for (int i = 0; i < N; ++i) {
    if (!form[i]) continue;
    for (int r = 0; r < W; ++r) CU(fill(old_[r], r, plan[i]));
    for (int r = 0; r < W; ++r) OK(run(r, plan[i], old_[r], rows, false));
    if (drain()) return 1;
    compare(old_, chain[i].data(), plan[i], rows);
  }
  std::printf("%lld cases: rows that differ %lld singly, %lld in the row of %d; bytes written that should not be %lld\n", cases, singly,
              bad - singly, N, touched);
  const bool good = bad == 0 && touched == 0;
  std::printf("%s\n", good ? "PASSED" : "FAILED");
  return good ? 0 : 1;
}
