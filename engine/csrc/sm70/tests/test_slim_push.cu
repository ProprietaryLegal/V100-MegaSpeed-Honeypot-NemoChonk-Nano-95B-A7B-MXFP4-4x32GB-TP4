// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// The small push programs of a Mistral 5 layer (`..._slim`, nvlink_slim_push.cuh) against today's, four cards.
//   1. on the processor alone: the empty-word test and the escape for all 2^32 words, the mean by 1/H for every
//      mantissa (`--host` stops here and needs no card);
//   2. today's program against numbers worked out here: sums in FP32 as IEEE says, sigmoids and roots in FP64;
//   3. the small program against today's, every bit, alone and mixed with it over four rounds with fresh partials,
//      with NaN, infinities, signed zeros, subnormals and the reserved word 0x7F7F among them;
//   4. every mailbox empty again.
// --spoil 1|2|3: the small program is handed something slightly different (two ranks' partials exchanged, so only
// the order of the sum changes; one weight one step up; one route's id made valid). It must then say FAILED.
// --time: both forms as recorded graphs of 40 layers, in turn A B B A; microseconds a layer.
// A run that hangs says HUNG after 50 seconds and ends with 3.
#include "comm/nvlink_slim_math.cuh"
#include "onecat/comm.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

#define OK(x)                                                                       \
  do {                                                                              \
    if (cudaError_t e = (x); e != cudaSuccess) {                                    \
      std::fprintf(stderr, "cuda: %s, line %d\n", cudaGetErrorString(e), __LINE__); \
      std::_Exit(2);                                                                \
    }                                                                               \
  } while (0)
#define ST(x)                                                               \
  do {                                                                      \
    if ((x) != ONECAT_OK) {                                                 \
      std::fprintf(stderr, "%s, line %d\n", onecat_last_error(), __LINE__); \
      std::_Exit(2);                                                        \
    }                                                                       \
  } while (0)

using Half = unsigned short;
constexpr int R = 4, Streams = 3, Routes = 10, Experts = 128;
constexpr Half Reserved = 0x7F7F;
OnecatSession sess[R];
OnecatStream st[R];
OnecatComm comm[R];
long failures = 0;
int spoil = 0;

float value(Half h) { return __half2float(__ushort_as_half(h)); }
Half round16(double x) { return __half_as_ushort(__float2half_rn(static_cast<float>(x))); }
// The step between FP16 numbers at x.
double step16(double x) {
  x = std::fabs(x);
  return x < 6.103515625e-05 ? 5.9604644775390625e-08 : std::ldexp(1.0, std::ilogb(x) - 10);
}

// ---- 1. the processor ----
void host_checks() {
  using namespace onecat::comm;
  std::atomic<long> bad{0};
  std::vector<std::thread> pool;
  for (int t = 0; t < 8; ++t)
    pool.emplace_back([&, t] {
      long wrong = 0;
      for (uint64_t i = t; i < (1ull << 32); i += 8) {
        const uint32_t w = static_cast<uint32_t>(i);
        const uint32_t lo = w & 0xFFFFu, hi = w >> 16;
        const uint32_t want = (lo == Reserved ? 0x7E00u : lo) | ((hi == Reserved ? 0x7E00u : hi) << 16);
        wrong += slim_escape(w) != want;
        wrong += (slim_any_empty(w) != 0u) != (lo == Reserved || hi == Reserved);
      }
      bad += wrong;
    });
  for (auto& x : pool) x.join();
  std::printf("%s empty-word test and escape, all 2^32 words: %ld wrong\n", bad ? "FAIL" : "ok  ", bad.load());
  failures += bad != 0;

  std::atomic<long> off{0};
  const int widths[] = {8, 24, 768, 1024, 1536, 2048, 2560, 3072, 4096, 5120, 5624, 6144};
  pool.clear();
  for (int h : widths)
    pool.emplace_back([&, h] {
      long wrong = 0;
      const float fh = static_cast<float>(h), per = 1.0f / fh;
      auto same = [&](float s) {
        const float want = s / fh, got = slim_mean(s, fh, per);
        wrong += std::memcmp(&want, &got, 4) != 0 && !(std::isnan(want) && std::isnan(got));
      };
      for (uint32_t m = 0; m < (1u << 23); ++m)
        for (int e : {-48, -1, 0, 7, 44}) same(std::ldexp(1.0f + static_cast<float>(m) * 0x1p-23f, e));
      for (float s : {0.0f, INFINITY, NAN, 0x1p-48f}) same(s);
      off += wrong;
    });
  for (auto& x : pool) x.join();
  std::printf("%s mean by 1/H, every mantissa, twelve widths: %ld wrong\n", off ? "FAIL" : "ok  ", off.load());
  failures += off != 0;
}

// ---- memory ----
template <class T>
T* room(int r, size_t n) {
  T* p;
  OK(cudaSetDevice(r));
  OK(cudaMalloc(&p, n * sizeof(T)));
  OK(cudaMemset(p, 0x5A, n * sizeof(T)));
  OK(cudaDeviceSynchronize());  // the library's stream does not wait for this one
  return p;
}
template <class T>
T* up(int r, const std::vector<T>& v) {
  T* p = room<T>(r, v.size());
  OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  OK(cudaDeviceSynchronize());
  return p;
}
template <class T>
std::vector<T> down(int r, const T* p, size_t n) {
  std::vector<T> v(n);
  OK(cudaSetDevice(r));
  OK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}
void sync() {
  for (int r = 0; r < R; ++r) ST(onecat_stream_sync(st[r]));
}
struct Room {  // what a case holds on the cards
  std::vector<std::pair<int, void*>> all;
  template <class T>
  T* keep(int r, T* p) {
    all.push_back({r, p});
    return p;
  }
  ~Room() {
    for (auto [r, p] : all) {
      OK(cudaSetDevice(r));
      OK(cudaFree(p));
    }
  }
};

enum class Data { Plain, Spread, Odd };
const char* name(Data d) { return d == Data::Plain ? "plain" : d == Data::Spread ? "wide spread" : "odd words"; }

// Plain: as a model gives them. Spread: magnitudes over 2^12, so FP32 sums depend on their order.
// Odd: one word in 40 is a special one.
std::vector<Half> drawn(size_t n, float size, Data kind, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> d(0.f, size);
  std::uniform_int_distribution<int> shift(-14, 6);
  const Half odd[] = {Reserved, 0x7E00, 0xFF7F, 0x7C00, 0xFC00, 0x8000, 0x0000, 0x0001, 0x8001, 0x7BFF, 0xFFFF, 0x7F7E};
  std::vector<Half> v(n);
  for (auto& x : v) {
    float f = d(rng);
    if (kind == Data::Spread) f = std::ldexp(f, shift(rng));
    x = round16(f);
    if (kind == Data::Odd && rng() % 40 == 0) x = odd[rng() % std::size(odd)];
  }
  return v;
}
std::vector<float> logits(unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> d(-3.f, 3.f);
  return {d(rng), d(rng), d(rng)};
}

bool agree(const std::vector<Half>& a, const std::vector<Half>& b, const char* what, const std::string& where) {
  long n = 0;
  size_t first = 0;
  for (size_t i = 0; i < a.size(); ++i)
    if (a[i] != b[i] && n++ == 0) first = i;
  if (n) {
    std::printf("FAIL %s: %s: %ld of %zu words differ, first at %zu: %04x, today's %04x\n", where.c_str(), what, n,
                a.size(), first, a[first], b[first]);
    ++failures;
  }
  return n == 0;
}

// (own + p2) + (p1 + p3) in FP32 from FP16, the reserved word sent as 0x7E00; then FP16.
Half sum_of_four(const Half* w) {
  float f[R];
  for (int r = 0; r < R; ++r) f[r] = value(w[r] == Reserved ? 0x7E00 : w[r]);
  volatile float a = f[0] + f[2], b = f[1] + f[3];
  return round16(static_cast<float>(a + b));
}

// got = want within half an FP16 step and `slack`; NaN for NaN, infinity for infinity.
struct Gauge {
  long wrong = 0, seen = 0;
  double worst = 0;
  void operator()(Half got, double want, double slack) {
    ++seen;
    const float g = value(got);
    if (std::isnan(want) || std::isnan(g)) {
      wrong += !(std::isnan(want) && std::isnan(g));
      return;
    }
    if (std::fabs(want) >= 65519.0 || std::isinf(g)) {
      wrong += std::fabs(want) < 65519.0 || std::signbit(want) != std::signbit(g);
      return;
    }
    const double allowed = 0.5 * step16(want) * 1.0001 + slack, err = std::fabs(g - want);
    worst = std::max(worst, err / allowed);
    wrong += err > allowed;
  }
};

// The normalized row from its exact-in-FP16 input `mix` (with `loose` = what each entry may be off by).
void check_norm(Gauge& gauge, const Half* got, const std::vector<double>& mix, const std::vector<double>& loose,
                const Half* weight, double eps) {
  double sum = 0;
  std::vector<double> m(mix.size());
  for (size_t c = 0; c < mix.size(); ++c) {
    m[c] = std::fabs(mix[c]) >= 65519.0 ? std::copysign(INFINITY, mix[c]) : value(round16(mix[c]));
    sum += m[c] * m[c];
  }
  const double inv = 1.0 / std::sqrt(sum / double(mix.size()) + eps);
  for (size_t c = 0; c < mix.size(); ++c) {
    const double want = m[c] * inv * value(weight[c]);
    gauge(got[c], want, std::fabs(want) * 2e-6 + loose[c] * inv * std::fabs(value(weight[c])));
  }
}

using WideResPush = OnecatStatus (*)(OnecatComm, const OnecatCommWideResDesc*, OnecatStream);
using RoutePush = OnecatStatus (*)(OnecatComm, const OnecatCommMoeRouteSumRmsNormDesc*, OnecatStream);
constexpr WideResPush wide_res[2] = {onecat_comm_1stage_push_wide_res_rmsnorm_fp16,
                                     onecat_comm_1stage_push_wide_res_rmsnorm_fp16_slim};
constexpr RoutePush route_sum[2] = {onecat_comm_1stage_push_moe_route_sum_rms_norm_fp16,
                                    onecat_comm_1stage_push_moe_route_sum_rms_norm_fp16_slim};

// ---- 2, 3: the residual push ----
enum class Reads { None, First, Second, Both };
constexpr float Forget = 0.1f, Eps1 = 1e-5f, Eps2 = 3e-5f;
constexpr int Rounds = 4;

void check_wide_res(int rows, int h, Reads reads, Data kind, bool in_place) {
  const bool r1 = reads == Reads::First || reads == Reads::Both, r2 = reads == Reads::Second || reads == Reads::Both;
  const size_t n = size_t(rows) * h;
  const unsigned seed = unsigned(rows * 131 + h * 7 + int(reads) * 3 + int(kind));
  const std::string where = "residual push, " + std::to_string(rows) + " rows of " + std::to_string(h) + ", reads " +
                            std::to_string(int(r1) + int(r2)) + (r2 && !r1 ? " (second only)" : "") + ", " + name(kind) +
                            (in_place ? "" : ", not in place");
  const long before = failures;
  Room keep;
  const auto start = drawn(n * Streams, 1.f, kind, seed);
  std::vector<float> lg[4];
  for (int k = 0; k < 4; ++k) lg[k] = logits(seed + 10 + k);
  const auto nw1 = drawn(h, 0.3f, Data::Plain, seed + 20), nw2 = drawn(h, 0.3f, Data::Plain, seed + 21);
  auto nw1_up = nw1;
  nw1_up[h - 1] ^= 1;
  std::vector<Half> part[Rounds][R];
  Half *d_part[Rounds][R], *d_swapped[Rounds][R], *d_start[R], *d_in[R], *d_out[R], *d_o[2][R], *d_nw[2][R], *d_nw_up[R];
  float* d_lg[4][R];
  for (int i = 0; i < Rounds; ++i)
    for (int r = 0; r < R; ++r) {
      part[i][r] = drawn(n, 0.5f, kind, seed + 100 + i * R + r);
      d_part[i][r] = keep.keep(r, up(r, part[i][r]));
    }
  for (int i = 0; i < Rounds && spoil == 1; ++i)
    for (int r = 0; r < R; ++r) d_swapped[i][r] = keep.keep(r, up(r, part[i][r < 2 ? r ^ 1 : r]));
  for (int r = 0; r < R; ++r) {
    d_start[r] = keep.keep(r, up(r, start));
    d_in[r] = keep.keep(r, room<Half>(r, n * Streams));
    d_out[r] = in_place ? d_in[r] : keep.keep(r, room<Half>(r, n * Streams));
    d_o[0][r] = keep.keep(r, room<Half>(r, n * Rounds));
    d_o[1][r] = keep.keep(r, room<Half>(r, n * Rounds));
    d_nw[0][r] = keep.keep(r, up(r, nw1));
    d_nw[1][r] = keep.keep(r, up(r, nw2));
    d_nw_up[r] = keep.keep(r, up(r, nw1_up));
    for (int k = 0; k < 4; ++k) d_lg[k][r] = keep.keep(r, up(r, lg[k]));
  }
  struct Result {
    std::vector<Half> streams, o1, o2;
  };
  // Rounds one behind the other without a wait, round i by the program forms[i].
  auto run = [&](const int* forms, int rounds) {
    for (int r = 0; r < R; ++r) {
      cudaStream_t cs = onecat::detail::unwrap_stream(st[r]);
      OK(cudaSetDevice(r));
      OK(cudaMemcpyAsync(d_in[r], d_start[r], n * Streams * 2, cudaMemcpyDeviceToDevice, cs));
      for (auto* p : {d_o[0][r], d_o[1][r]}) OK(cudaMemsetAsync(p, 0x5A, n * Rounds * 2, cs));
      if (!in_place) OK(cudaMemsetAsync(d_out[r], 0x5A, n * Streams * 2, cs));
    }
    sync();
    for (int i = 0; i < rounds; ++i)
      for (int r = 0; r < R; ++r) {
        const bool other = spoil && forms[i];
        OnecatCommWideResDesc d{};
        d.streams_in = d_in[r], d.streams_out = d_out[r];
        d.update_partial = other && spoil == 1 ? d_swapped[i][r] : d_part[i][r];
        d.write_logit = d_lg[0][r], d.retention_logit = d_lg[1][r];
        if (r1) d.read_logit1 = d_lg[2][r], d.norm_weight1 = other && spoil == 2 ? d_nw_up[r] : d_nw[0][r], d.out1 = d_o[0][r] + n * i;
        if (r2) d.read_logit2 = d_lg[3][r], d.norm_weight2 = d_nw[1][r], d.out2 = d_o[1][r] + n * i;
        d.num_tokens = rows, d.num_streams = Streams, d.hidden_size = h;
        d.max_forget = Forget, d.eps1 = Eps1, d.eps2 = Eps2;
        ST(wide_res[forms[i]](comm[r], &d, st[r]));
      }
    sync();
    std::vector<Result> all(R);
    for (int r = 0; r < R; ++r) all[r] = {down(r, d_out[r], n * Streams), down(r, d_o[0][r], n * Rounds), down(r, d_o[1][r], n * Rounds)};
    return all;
  };
  const int today[Rounds] = {0, 0, 0, 0}, small[Rounds] = {1, 1, 1, 1}, mixed[Rounds] = {0, 1, 1, 0};
  auto same = [&](const std::vector<Result>& a, const std::vector<Result>& b, const char* how) {
    for (int r = 0; r < R; ++r) {
      const std::string at = where + ", " + how + ", rank " + std::to_string(r);
      if (!agree(a[r].streams, b[r].streams, "streams", at) || !agree(a[r].o1, b[r].o1, "first read", at) ||
          !agree(a[r].o2, b[r].o2, "second read", at))
        return;
    }
  };
  const auto one = run(today, 1);
  same(run(small, 1), one, "one round");
  const auto four = run(today, Rounds);
  same(run(small, Rounds), four, "four rounds");
  same(run(mixed, Rounds), four, "mixed with today's");

  // Today's single round against our own numbers.
  auto sigmoid = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
  Gauge g_streams, g_reads;
  std::vector<double> mix(h), loose(h);
  for (int t = 0; t < rows; ++t) {
    std::vector<double> u(h);
    for (int c = 0; c < h; ++c) {
      Half w[R];
      for (int r = 0; r < R; ++r) w[r] = part[0][r][size_t(t) * h + c];
      u[c] = value(sum_of_four(w));
    }
    auto stream = [&](const std::vector<Half>& v, int s, int c) { return double(value(v[(size_t(t) * Streams + s) * h + c])); };
    for (int s = 0; s < Streams; ++s)
      for (int c = 0; c < h; ++c) {
        const double a = u[c] * 2.0 * sigmoid(lg[0][s]), b = stream(start, s, c) * (1.0 - Forget * sigmoid(-lg[1][s]));
        g_streams(one[0].streams[(size_t(t) * Streams + s) * h + c], a + b, 5e-7 * (std::fabs(a) + std::fabs(b)));
      }
    for (int k = 0; k < 2; ++k) {
      if (!(k ? r2 : r1)) continue;
      for (int c = 0; c < h; ++c) {
        double size = 0;
        mix[c] = 0;
        for (int s = 0; s < Streams; ++s) {
          const double x = value(round16(sigmoid(lg[2 + k][s]))) * stream(one[0].streams, s, c);
          mix[c] += x, size += std::fabs(x);
        }
        const double d = size * 3e-7;
        loose[c] = std::isfinite(size) && round16(mix[c] - d) != round16(mix[c] + d) ? step16(mix[c]) : 0.0;
      }
      check_norm(g_reads, (k ? one[0].o2 : one[0].o1).data() + size_t(t) * h, mix, loose, (k ? nw2 : nw1).data(), k ? Eps2 : Eps1);
    }
  }
  if (g_streams.wrong || g_reads.wrong) {
    std::printf("FAIL %s: today's program against our numbers: %ld of %ld in the streams, %ld of %ld in the reads\n",
                where.c_str(), g_streams.wrong, g_streams.seen, g_reads.wrong, g_reads.seen);
    ++failures;
  }
  if (failures == before)
    std::printf("ok   %s; off by at most %.2f and %.2f of what is allowed\n", where.c_str(), g_streams.worst, g_reads.worst);
  std::fflush(stdout);
}

// ---- 2, 3: the route-sum push ----
void check_route_sum(int rows, int h, Data kind, bool holes) {
  const size_t n = size_t(rows) * h;
  const unsigned seed = unsigned(rows * 17 + h + int(kind) * 5 + holes);
  const std::string where = "route-sum push, " + std::to_string(rows) + " rows of " + std::to_string(h) + ", " + name(kind) +
                            (holes ? ", routes missing" : "");
  const long before = failures;
  Room keep;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> share(0.01f, 0.4f);
  std::vector<int> ids(size_t(rows) * Routes);
  std::vector<float> weights(ids.size());
  for (size_t i = 0; i < ids.size(); ++i) {
    ids[i] = holes && rng() % 4 == 0 ? (rng() % 2 ? -1 : Experts) : int(rng() % Experts);
    weights[i] = share(rng);
  }
  auto ids_spoiled = ids;
  if (auto it = std::find_if(ids_spoiled.begin(), ids_spoiled.end(), [](int e) { return e < 0 || e >= Experts; }); it != ids_spoiled.end()) *it = 1;
  const auto nw = drawn(h, 0.3f, Data::Plain, seed + 1);
  auto nw_up = nw;
  nw_up[h - 1] ^= 1;
  std::vector<float> part[Rounds][R];
  float *d_part[Rounds][R], *d_swapped[Rounds][R], *d_w[R];
  int *d_ids[R], *d_ids_spoiled[R];
  Half *d_nw[R], *d_nw_up[R], *d_out[R];
  for (int r = 0; r < R; ++r) {
    for (int i = 0; i < Rounds; ++i) {
      std::normal_distribution<float> d(0.f, 0.5f);
      std::uniform_int_distribution<int> shift(-14, 6);
      part[i][r].resize(n * Routes);
      for (size_t j = 0; j < part[i][r].size(); ++j) {
        float f = d(rng);
        if (kind == Data::Spread) f = std::ldexp(f, shift(rng));
        if (kind == Data::Odd && rng() % 300 == 0) f = (rng() % 3 == 0) ? NAN : (rng() % 2 ? INFINITY : -1e6f);
        const int e = ids[j / h];
        if ((e < 0 || e >= Experts) && j % 5 == 0) f = NAN;  // a missing route's row must not be looked at
        part[i][r][j] = f;
      }
      d_part[i][r] = keep.keep(r, up(r, part[i][r]));
    }
    d_w[r] = keep.keep(r, up(r, weights));
    d_ids[r] = keep.keep(r, up(r, ids));
    d_ids_spoiled[r] = keep.keep(r, up(r, ids_spoiled));
    d_nw[r] = keep.keep(r, up(r, nw));
    d_nw_up[r] = keep.keep(r, up(r, nw_up));
    d_out[r] = keep.keep(r, room<Half>(r, n * Rounds));
  }
  for (int i = 0; i < Rounds && spoil == 1; ++i)
    for (int r = 0; r < R; ++r) d_swapped[i][r] = keep.keep(r, up(r, part[i][r < 2 ? r ^ 1 : r]));
  auto run = [&](const int* forms) {
    for (int r = 0; r < R; ++r) {
      OK(cudaSetDevice(r));
      OK(cudaMemsetAsync(d_out[r], 0x5A, n * Rounds * 2, onecat::detail::unwrap_stream(st[r])));
    }
    sync();
    for (int i = 0; i < Rounds; ++i)
      for (int r = 0; r < R; ++r) {
        const bool other = spoil && forms[i];
        OnecatCommMoeRouteSumRmsNormDesc d{};
        d.down_f32 = other && spoil == 1 ? d_swapped[i][r] : d_part[i][r];
        d.expert_ids = other && spoil == 3 ? d_ids_spoiled[r] : d_ids[r];
        d.expert_weights = d_w[r];
        d.norm_weight = other && spoil == 2 ? d_nw_up[r] : d_nw[r];
        d.output = d_out[r] + n * i;
        d.num_tokens = rows, d.num_experts = Experts, d.top_k = Routes, d.hidden_size = h, d.eps = Eps1;
        ST(route_sum[forms[i]](comm[r], &d, st[r]));
      }
    sync();
    std::vector<std::vector<Half>> all;
    for (int r = 0; r < R; ++r) all.push_back(down(r, d_out[r], n * Rounds));
    return all;
  };
  const int today[Rounds] = {0, 0, 0, 0}, small[Rounds] = {1, 1, 1, 1}, mixed[Rounds] = {1, 0, 0, 1};
  const auto want = run(today);
  for (int r = 1; r < R; ++r) agree(want[r], want[0], "today's rank against rank 0", where);
  for (const int* forms : {small, mixed}) {
    const auto got = run(forms);
    for (int r = 0; r < R; ++r)
      if (!agree(got[r], want[r], forms == small ? "small program" : "mixed with today's", where + ", rank " + std::to_string(r))) break;
  }
  Gauge gauge;
  std::vector<double> sum(h), loose(h, 0.0);
  for (int i = 0; i < Rounds; ++i)
    for (int t = 0; t < rows; ++t) {
      for (int c = 0; c < h; ++c) {
        Half w[R];
        for (int r = 0; r < R; ++r) {
          float s = 0.f;
          for (int k = 0; k < Routes; ++k) {
            const int e = ids[size_t(t) * Routes + k];
            if (e >= 0 && e < Experts) s = fmaf(weights[size_t(t) * Routes + k], part[i][r][(size_t(t) * Routes + k) * h + c], s);
          }
          w[r] = round16(s);
        }
        sum[c] = value(sum_of_four(w));
      }
      check_norm(gauge, want[0].data() + n * i + size_t(t) * h, sum, loose, nw.data(), Eps1);
    }
  if (gauge.wrong) {
    std::printf("FAIL %s: today's program against our numbers: %ld of %ld\n", where.c_str(), gauge.wrong, gauge.seen);
    ++failures;
  }
  if (failures == before) std::printf("ok   %s; off by at most %.2f of what is allowed\n", where.c_str(), gauge.worst);
  std::fflush(stdout);
}

// ---- 4. every mailbox is empty again ----
void check_boxes() {
  long left = 0;
  for (int r = 0; r < R; ++r) {
    void *slot[2][3];
    uint32_t* gen;
    int32_t world, rank;
    int64_t most;
    ST(onecat_comm_get_direct_push_mailbox(comm[r], slot[0], slot[1], &gen, &world, &rank, &most));
    for (auto& s : slot)
      for (int p = 0; p < 3; ++p)
        for (Half w : down((r + 1 + p) & 3, static_cast<const Half*>(s[p]), 64 * 6144)) left += w != Reserved;
  }
  std::printf("%s mailboxes: %ld words not emptied\n", left ? "FAIL" : "ok  ", left);
  failures += left != 0;
}

// ---- time ----
void time_forms() {
  constexpr int L = 40, H = 3072, Latent = 768, Most = 12;
  Half *streams[R], *x[R], *y[R], *part[R], *nw[R], *latent[R];
  float *lg[R], *down_f32[R], *w[R];
  int* ids[R];
  for (int r = 0; r < R; ++r) {
    streams[r] = up(r, drawn(size_t(Most) * Streams * H, 0.5f, Data::Plain, 1));
    x[r] = room<Half>(r, size_t(Most) * H), y[r] = room<Half>(r, size_t(Most) * H), latent[r] = room<Half>(r, size_t(Most) * Latent);
    part[r] = up(r, drawn(size_t(Most) * H, 0.1f, Data::Plain, 2 + r));
    nw[r] = up(r, drawn(H, 0.3f, Data::Plain, 9));
    lg[r] = up(r, std::vector<float>(Streams, -1.f));
    down_f32[r] = up(r, std::vector<float>(size_t(Most) * Routes * Latent, 0.25f));
    w[r] = up(r, std::vector<float>(size_t(Most) * Routes, 0.1f));
    ids[r] = up(r, std::vector<int>(size_t(Most) * Routes, 3));
  }
  // What a layer sends: the half after the mixer (one read), the routes, the half after the FFN (two reads).
  auto layers = [&](int r, int m, int form) {
    for (int l = 0; l < L; ++l) {
      OnecatCommWideResDesc d{};
      d.streams_in = d.streams_out = streams[r], d.update_partial = part[r];
      d.write_logit = d.retention_logit = d.read_logit1 = lg[r];
      d.norm_weight1 = nw[r], d.out1 = x[r];
      d.num_tokens = m, d.num_streams = Streams, d.hidden_size = H, d.max_forget = Forget, d.eps1 = d.eps2 = Eps1;
      ST(wide_res[form](comm[r], &d, st[r]));
      OnecatCommMoeRouteSumRmsNormDesc q{};
      q.down_f32 = down_f32[r], q.expert_ids = ids[r], q.expert_weights = w[r], q.norm_weight = nw[r], q.output = latent[r];
      q.num_tokens = m, q.num_experts = Experts, q.top_k = Routes, q.hidden_size = Latent, q.eps = Eps1;
      ST(route_sum[form](comm[r], &q, st[r]));
      d.read_logit2 = lg[r], d.norm_weight2 = nw[r], d.out2 = y[r];
      ST(wide_res[form](comm[r], &d, st[r]));
    }
  };
  for (int m : {1, 2, 3, 4, 8, 12}) {
    cudaGraphExec_t graph[2][R];
    for (int form = 0; form < 2; ++form)
      for (int r = 0; r < R; ++r) {
        cudaStream_t cs = onecat::detail::unwrap_stream(st[r]);
        cudaGraph_t g;
        OK(cudaSetDevice(r));
        OK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
        layers(r, m, form);
        OK(cudaStreamEndCapture(cs, &g));
        OK(cudaGraphInstantiate(&graph[form][r], g, nullptr, nullptr, 0));
        OK(cudaGraphDestroy(g));
      }
    auto go = [&](int form, int times) {
      std::vector<std::thread> pool;
      for (int r = 0; r < R; ++r)
        pool.emplace_back([&, r] {
          OK(cudaSetDevice(r));
          for (int i = 0; i < times; ++i) OK(cudaGraphLaunch(graph[form][r], onecat::detail::unwrap_stream(st[r])));
        });
      for (auto& t : pool) t.join();
    };
    constexpr int Laps = 6, Times = 40;
    cudaEvent_t e0, e1;
    OK(cudaSetDevice(0));
    OK(cudaEventCreate(&e0));
    OK(cudaEventCreate(&e1));
    std::vector<double> us[2];
    cudaStream_t cs = onecat::detail::unwrap_stream(st[0]);
    for (int lap = 0; lap < Laps; ++lap)
      for (int turn = 0; turn < 4; ++turn) {
        const int form = (turn == 1 || turn == 2) ? 1 : 0;
        go(form, 4);
        sync();
        OK(cudaSetDevice(0));
        OK(cudaEventRecord(e0, cs));
        go(form, Times);
        OK(cudaSetDevice(0));
        OK(cudaEventRecord(e1, cs));
        sync();
        float ms;
        OK(cudaEventElapsedTime(&ms, e0, e1));
        us[form].push_back(ms * 1e3 / Times / L);
      }
    double sum[2] = {}, own = 0, least = 1e9, most = -1e9;
    for (int lap = 0; lap < Laps; ++lap) {
      const double a = (us[0][2 * lap] + us[0][2 * lap + 1]) / 2, b = (us[1][2 * lap] + us[1][2 * lap + 1]) / 2;
      sum[0] += a / Laps, sum[1] += b / Laps;
      own = std::max(own, std::fabs(us[0][2 * lap] - us[0][2 * lap + 1]));
      least = std::min(least, a - b), most = std::max(most, a - b);
    }
    const char* verdict = least > own ? "the small form is SHORTER" : most < -own ? "the small form is LONGER" : "no difference shown";
    std::printf("%2d rows: us a layer (three pushes) %.2f today, %.2f small; gain by lap %.2f to %.2f, today's own spread %.2f: %s\n",
                m, sum[0], sum[1], least, most, own, verdict);
    std::fflush(stdout);
    for (auto& f : graph)
      for (int r = 0; r < R; ++r) OK(cudaGraphExecDestroy(f[r]));
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  spoil = mode == "--spoil" && argc > 2 ? std::atoi(argv[2]) : 0;
  if (mode != "--time" && !spoil) host_checks();
  if (mode == "--host") {
    std::printf("%s\n", failures ? "FAILED" : "PASSED (processor only)");
    return failures != 0;
  }
  setenv("CUDA_MODULE_LOADING", "EAGER", 1);
  std::thread([] {
    std::this_thread::sleep_for(std::chrono::seconds(50));
    std::puts("HUNG");
    std::fflush(stdout);
    std::_Exit(3);
  }).detach();
  int cards = 0;
  if (cudaGetDeviceCount(&cards) != cudaSuccess || cards < R) {
    std::puts("SKIPPED: needs four cards");
    return 77;
  }
  for (int r = 0; r < R; ++r) {
    ST(onecat_session_create(r, &sess[r]));
    st[r] = onecat_session_compute_stream(sess[r]);
  }
  ST(onecat_comm_create_local_p2p(sess, R, comm));
  if (!onecat_comm_has_nvlink_p2p(comm[0])) {
    std::puts("SKIPPED: no NVLink");
    return 77;
  }
  if (mode == "--time") {
    time_forms();
    std::fflush(stdout);
    std::_Exit(0);
  }
  for (Data kind : {Data::Plain, Data::Spread, Data::Odd}) {
    for (int rows : {1, 2, 3, 4, 5, 8, 12, 16, 33, 64})
      for (Reads reads : {Reads::First, Reads::Both}) check_wide_res(rows, 3072, reads, kind, true);
    check_wide_res(4, 3072, Reads::None, kind, true);
    check_wide_res(4, 3072, Reads::Second, kind, true);
    check_wide_res(4, 3072, Reads::Both, kind, false);
    for (int h : {8, 1000, 2048, 4096, 6144}) check_wide_res(3, h, Reads::Both, kind, true);
    check_wide_res(64, 6144, Reads::Both, kind, true);  // more rows than blocks: two rows a block
    check_wide_res(33, 6144, Reads::First, kind, true);
    for (int rows : {1, 2, 3, 4, 5, 8, 12, 16, 33, 64})
      for (bool holes : {false, true}) check_route_sum(rows, 768, kind, holes);
    for (int h : {8, 1000, 2048}) check_route_sum(3, h, kind, true);
  }
  check_boxes();
  std::printf("%s\n", failures ? "FAILED" : "PASSED");
  std::fflush(stdout);
  std::_Exit(failures != 0);
}
