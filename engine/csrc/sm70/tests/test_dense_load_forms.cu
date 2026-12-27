// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// The packed FP16 multiply with its two ways to load a weight (`weight_load` 0: ld.cs, 1: read-only, evict-first).
// One card. Each shape and row count of Mistral 5 on four cards:
//   1. the plain form against sums worked out here on the processor in FP64;
//   2. the second form against the plain one, every bit;
//   3. both again after one weight was changed, which must move exactly that output column (so the test sees weights).
// --spoil: the second form is handed weights one piece off; the test must then say FAILED.
// --time: 32 layers of two multiplies and the residual step behind each, as one recorded graph for either form, in
// turn A B B A; microseconds a layer, and what may be said about them.
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

#define OK(x)                                                                                       \
  do {                                                                                              \
    if (cudaError_t e = (x); e != cudaSuccess) {                                                    \
      std::fprintf(stderr, "cuda: %s, line %d\n", cudaGetErrorString(e), __LINE__);                 \
      std::_Exit(2);                                                                                \
    }                                                                                               \
  } while (0)
#define ST(x)                                                                                       \
  do {                                                                                              \
    if ((x) != ONECAT_OK) {                                                                         \
      std::fprintf(stderr, "%s, line %d\n", onecat_last_error(), __LINE__);                         \
      std::_Exit(2);                                                                                \
    }                                                                                               \
  } while (0)

using Half = unsigned short;
float value(Half h) { return __half2float(__ushort_as_half(h)); }
Half round16(double x) { return __half_as_ushort(__float2half_rn(static_cast<float>(x))); }

template <class T>
T* room(size_t n) {
  T* p;
  OK(cudaMalloc(&p, n * sizeof(T)));
  OK(cudaMemset(p, 0x7F, n * sizeof(T)));  // a word nobody wrote stays visible
  OK(cudaDeviceSynchronize());  // the library's stream does not wait for this one
  return p;
}
template <class T>
T* up(const std::vector<T>& v) {
  T* p = room<T>(v.size());
  OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  OK(cudaDeviceSynchronize());
  return p;
}
template <class T>
std::vector<T> down(const T* p, size_t n) {
  std::vector<T> v(n);
  OK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}

enum class Kind { Plain, Relu2, Fp32, TwoInputs, Split };
struct Shape {
  const char* what;
  int n, k, tile, warps;
  Kind kind;
  int k0 = 0, k1 = 0;       // TwoInputs: inputs of a and a1, the rest of k is padding
  std::vector<int> parts{};  // Split
};

OnecatSession sess;
OnecatStream st;
long failures = 0;
bool spoil = false;

std::vector<Half> drawn(size_t n, float spread, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> d(0.f, spread);
  std::vector<Half> v(n);
  for (auto& x : v) x = round16(d(rng));
  return v;
}

std::vector<float> run(const Shape& s, int m, int load, const Half* a, const Half* a1, const Half* packed) {
  OnecatGemmFp16M8PackedDesc d{};
  d.a = a;
  d.w_packed = packed;
  d.m = m;
  d.n = s.n;
  d.k = s.k;
  d.tile = s.tile;
  d.warps = s.warps;
  d.alpha = 1.f;
  d.weight_load = load;
  if (spoil && load == 1) d.w_packed = packed + 8;
  std::vector<float> out(size_t(m) * s.n);
  if (s.kind == Kind::Split) {
    std::vector<void*> outs;
    for (int p : s.parts) outs.push_back(room<Half>(size_t(m) * p));
    d.outputs = outs.data();
    d.n_list = s.parts.data();
    d.num_outs = int(s.parts.size());
    ST(onecat_gemm_fp16_m8_packed_split(&d, st));
    ST(onecat_stream_sync(st));
    int first = 0;
    for (size_t p = 0; p < s.parts.size(); ++p) {
      const auto got = down(static_cast<const Half*>(outs[p]), size_t(m) * s.parts[p]);
      for (int r = 0; r < m; ++r)
        for (int c = 0; c < s.parts[p]; ++c) out[size_t(r) * s.n + first + c] = value(got[size_t(r) * s.parts[p] + c]);
      first += s.parts[p];
      OK(cudaFree(outs[p]));
    }
    return out;
  }
  if (s.kind == Kind::Relu2) d.clamp_limit = -1.f;
  if (s.kind == Kind::TwoInputs) d.a1 = a1, d.k0 = s.k0, d.k1 = s.k1;
  if (s.kind == Kind::Fp32) {
    d.out_fp32 = 1;
    float* c = room<float>(out.size());
    d.c = c;
    ST(onecat_gemm_fp16_m8_packed(&d, st));
    ST(onecat_stream_sync(st));
    out = down(c, out.size());
    OK(cudaFree(c));
    return out;
  }
  Half* c = room<Half>(out.size());
  d.c = c;
  ST(onecat_gemm_fp16_m8_packed(&d, st));
  ST(onecat_stream_sync(st));
  const auto got = down(c, out.size());
  for (size_t i = 0; i < out.size(); ++i) out[i] = value(got[i]);
  OK(cudaFree(c));
  return out;
}

long different(const std::vector<float>& x, const std::vector<float>& y) {
  long n = 0;
  for (size_t i = 0; i < x.size(); ++i) n += std::memcmp(&x[i], &y[i], 4) != 0;
  return n;
}

void check(const Shape& s) {
  auto w = drawn(size_t(s.n) * s.k, 0.05f, 11);
  const int used = s.kind == Kind::TwoInputs ? s.k0 + s.k1 : s.k;
  for (int c = 0; c < s.n; ++c)
    for (int i = used; i < s.k; ++i) w[size_t(c) * s.k + i] = 0;
  const auto x = drawn(size_t(16) * used, 0.7f, 12);
  // The kernel takes the two inputs of a k-concatenated weight as two arrays.
  std::vector<Half> xa, xb;
  if (s.kind == Kind::TwoInputs) {
    for (int r = 0; r < 16; ++r) {
      xa.insert(xa.end(), x.begin() + size_t(r) * used, x.begin() + size_t(r) * used + s.k0);
      xb.insert(xb.end(), x.begin() + size_t(r) * used + s.k0, x.begin() + size_t(r + 1) * used);
    }
  } else {
    xa = x;
    xb.assign(16, 0);
  }
  Half *d_a = up(xa), *d_b = up(xb), *raw = up(w), *packed = room<Half>(w.size() + 8);
  OK(cudaMemset(packed + w.size(), 0, 16));
  OK(cudaDeviceSynchronize());
  const void* src[1] = {raw};
  const int32_t rows_of[1] = {s.n};
  auto pack = [&] {
    ST(onecat_fp16_pack_m8_concat(src, rows_of, 1, packed, s.k, s.tile, st));
    ST(onecat_stream_sync(st));
  };
  pack();
  // Every 7th column in FP64; the sizes of the sums bound what FP32 partial sums and FP16 rounding may do.
  std::vector<double> want(size_t(16) * s.n, 0), size(want.size(), 0);
  for (int r = 0; r < 16; ++r)
    for (int c = 0; c < s.n; c += 7) {
      double sum = 0, abs = 0;
      for (int i = 0; i < used; ++i) {
        const double p = double(value(x[size_t(r) * used + i])) * value(w[size_t(c) * s.k + i]);
        sum += p;
        abs += std::fabs(p);
      }
      want[size_t(r) * s.n + c] = sum;
      size[size_t(r) * s.n + c] = abs;
    }
  std::vector<std::vector<float>> before;
  for (int m = 1; m <= 16; ++m) {
    const auto plain = run(s, m, 0, d_a, d_b, packed);
    const auto other = run(s, m, 1, d_a, d_b, packed);
    long wrong = 0, seen = 0;
    for (int r = 0; r < m; ++r)
      for (int c = 0; c < s.n; c += 7) {
        const size_t i = size_t(r) * s.n + c;
        double w0 = want[i], room_for = size[i] * 2e-5 + std::fabs(w0) * 1e-3 + 1e-6;
        if (s.kind == Kind::Relu2) {
          room_for = (2 * std::fabs(w0) + room_for) * room_for + w0 * w0 * 1e-3 + 1e-6;
          w0 = w0 > 0 ? w0 * w0 : 0;
        }
        if (s.kind == Kind::Fp32) room_for = size[i] * 2e-5;
        wrong += !(std::fabs(plain[i] - w0) <= room_for);
        seen += std::fabs(w0) > 10 * room_for;
      }
    const long bits = different(plain, other);
    if (wrong || bits || seen < long(m) * (s.n / 7) / 4) {
      ++failures;
      std::printf("FAIL %s, %d rows: %ld of the plain form wrong, %ld words differ between the forms, %ld seen\n",
                  s.what, m, wrong, bits, seen);
    }
    before.push_back(plain);
  }
  // One weight changed: column `col` moves in every row whose input there is not zero, and nothing else.
  const int col = s.n - 2, at = used - 3;
  w[size_t(col) * s.k + at] = round16(30.0);
  OK(cudaMemcpy(raw, w.data(), w.size() * sizeof(Half), cudaMemcpyHostToDevice));
  OK(cudaDeviceSynchronize());
  pack();
  for (int load = 0; load < 2; ++load) {
    const auto now = run(s, 16, load, d_a, d_b, packed);
    long in = 0, outside = 0;
    for (int r = 0; r < 16; ++r)
      for (int c = 0; c < s.n; ++c) {
        const size_t i = size_t(r) * s.n + c;
        if (now[i] != before[15][i]) ++(c == col ? in : outside);
      }
    if (outside || in < (s.kind == Kind::Relu2 ? 4 : 14)) {
      ++failures;
      std::printf("FAIL %s, form %d: one weight changed, %ld outputs of its column moved, %ld others\n", s.what, load, in,
                  outside);
    }
  }
  std::printf("done %s [%d, %d] tile %d warps %d\n", s.what, s.n, s.k, s.tile, s.warps);
  std::fflush(stdout);
  for (void* p : {static_cast<void*>(d_a), static_cast<void*>(d_b), static_cast<void*>(raw), static_cast<void*>(packed)})
    OK(cudaFree(p));
}

// ---- time ----
struct Layers {
  static constexpr int L = 32, H = 3072, Wide = 4640, Narrow = 384, Streams = 3;
  std::vector<Half*> first, last;
  Half *x, *mid, *inner, *update, *streams, *norm;
  float* logits;
  Layers() {
    const auto a = drawn(size_t(Wide) * H, 0.02f, 21), b = drawn(size_t(H) * Narrow, 0.02f, 22);
    for (int l = 0; l < L; ++l) {
      first.push_back(up(a));
      last.push_back(up(b));
    }
    x = up(drawn(size_t(16) * H, 0.5f, 23));
    mid = room<Half>(size_t(16) * Wide);
    inner = up(drawn(size_t(16) * Narrow, 0.5f, 24));
    update = room<Half>(size_t(16) * H);
    streams = up(drawn(size_t(16) * Streams * H, 0.5f, 25));
    norm = up(std::vector<Half>(H, round16(1.0)));
    logits = up(std::vector<float>(Streams, -1.f));
  }
  void launch(int m, int load) {
    for (int l = 0; l < L; ++l) {
      OnecatGemmFp16M8PackedDesc d{};
      d.m = m, d.alpha = 1.f, d.weight_load = load;
      d.a = x, d.w_packed = first[l], d.c = mid, d.n = Wide, d.k = H, d.tile = 16, d.warps = 8;
      ST(onecat_gemm_fp16_m8_packed(&d, st));
      d.a = inner, d.w_packed = last[l], d.c = update, d.n = H, d.k = Narrow, d.tile = 32, d.warps = 8;
      ST(onecat_gemm_fp16_m8_packed(&d, st));
      OnecatWideResDesc w{};
      w.streams_in = streams, w.streams_out = streams, w.update = update;
      w.write_logit = w.retention_logit = w.read_logit1 = logits;
      w.norm_weight1 = norm, w.out1 = x;
      w.num_tokens = m, w.num_streams = Streams, w.hidden_size = H, w.max_forget = 0.1f, w.eps1 = w.eps2 = 1e-5f;
      ST(onecat_wide_res_write_read_rmsnorm_fp16(&w, st));
    }
  }
};

void time_forms() {
  Layers net;
  cudaStream_t cs = onecat::detail::unwrap_stream(st);
  for (int m : {1, 2, 3, 4, 8, 12}) {
    cudaGraphExec_t graph[2];
    for (int load = 0; load < 2; ++load) {
      net.launch(m, load);
      ST(onecat_stream_sync(st));
      cudaGraph_t g;
      OK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
      net.launch(m, load);
      OK(cudaStreamEndCapture(cs, &g));
      OK(cudaGraphInstantiate(&graph[load], g, nullptr, nullptr, 0));
      OK(cudaGraphDestroy(g));
    }
    constexpr int Laps = 6, Rounds = 40;
    std::vector<double> us[2];
    cudaEvent_t e0, e1;
    OK(cudaEventCreate(&e0));
    OK(cudaEventCreate(&e1));
    for (int lap = 0; lap < Laps; ++lap)
      for (int turn = 0; turn < 4; ++turn) {
        const int load = (turn == 1 || turn == 2) ? 1 : 0;
        for (int i = 0; i < 4; ++i) OK(cudaGraphLaunch(graph[load], cs));
        OK(cudaEventRecord(e0, cs));
        for (int i = 0; i < Rounds; ++i) OK(cudaGraphLaunch(graph[load], cs));
        OK(cudaEventRecord(e1, cs));
        OK(cudaEventSynchronize(e1));
        float ms;
        OK(cudaEventElapsedTime(&ms, e0, e1));
        us[load].push_back(ms * 1e3 / Rounds / Layers::L);
      }
    double sum[2] = {}, own = 0, least = 1e9, most = -1e9;
    for (int lap = 0; lap < Laps; ++lap) {
      double a = (us[0][2 * lap] + us[0][2 * lap + 1]) / 2, b = (us[1][2 * lap] + us[1][2 * lap + 1]) / 2;
      sum[0] += a / Laps, sum[1] += b / Laps;
      own = std::max(own, std::fabs(us[0][2 * lap] - us[0][2 * lap + 1]));
      least = std::min(least, a - b), most = std::max(most, a - b);
    }
    const char* verdict = least > own ? "the second form is SHORTER" : most < -own ? "the second form is LONGER" : "not shown";
    std::printf("%2d rows: us a layer %.2f plain, %.2f second; gain by lap %.2f to %.2f, the plain form's own spread %.2f: %s\n",
                m, sum[0], sum[1], least, most, own, verdict);
    std::fflush(stdout);
    for (auto g : graph) OK(cudaGraphExecDestroy(g));
  }
}

}  // namespace

int main(int argc, char** argv) {
  int cards = 0;
  if (cudaGetDeviceCount(&cards) != cudaSuccess || cards < 1) {
    std::puts("SKIPPED: needs a card");
    return 0;
  }
  ST(onecat_session_create(0, &sess));
  st = onecat_session_compute_stream(sess);
  OK(cudaSetDevice(0));
  if (argc > 1 && std::string(argv[1]) == "--time") {
    time_forms();
    return 0;
  }
  spoil = argc > 1 && std::string(argv[1]) == "--spoil";
  const Shape shapes[] = {
      {"state-space input", 4640, 3072, 16, 8, Kind::Plain},
      {"state-space output", 3072, 384, 32, 8, Kind::Plain},
      {"attention output", 3072, 1024, 16, 8, Kind::Plain},
      {"attention input", 1680, 3072, 16, 8, Kind::Split, 0, 0, {1024, 256, 128, 260, 12}},
      {"router, down and shared 1", 2304, 3072, 16, 8, Kind::Split, 0, 0, {512, 768, 1024}},
      {"shared 1", 1024, 3072, 8, 8, Kind::Relu2},
      {"router", 512, 3072, 8, 8, Kind::Fp32},
      {"shared 2 and up", 3072, 1280, 16, 8, Kind::TwoInputs, 1024, 192},
      {"up alone", 3072, 192, 32, 4, Kind::Plain},
      {"a piece of the head", 2048, 3072, 32, 8, Kind::Plain},
  };
  for (const auto& s : shapes) check(s);
  std::printf("%s\n", failures ? "FAILED" : "PASSED");
  return failures != 0;
}
