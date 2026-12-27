// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Card test of ONECAT_M5_DENSE8: the maker's rounding at load (onecat_mxfp8_round_fp16) and the 8-bit read of the
// rounded matrices (onecat_gemm_fp8 with one scale for 32 inputs of a row), at Mistral 5's shapes on four cards.
//
//   test_mxfp8_rows [DIR]          bytes and errors; DIR holds real matrices (extract_dense.py), else drawn ones only
//   test_mxfp8_rows --time [DIR]   microseconds against the packed FP16 kernel that serves today, in laps
//
// The expected weight comes from a search over the E4M3 numbers in double precision, the expected result from a double
// precision sum over those weights. Bound: half a step of the FP16 result and a floor of 1e-5 of the results' size,
// twice, as in test_fp8_dense_decode. RULE: every case inside the bound, every rounded weight and code equal, and each
// of the four calls damaged on purpose outside the bound.
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
OnecatSession g_sess;
OnecatStream g_stream;

#define MUST(expr)                                                        \
  do {                                                                    \
    const OnecatStatus st_ = (expr);                                      \
    if (st_ != ONECAT_OK) {                                               \
      std::fprintf(stderr, "[FAIL] line %d: %s: %s\n", __LINE__, #expr,   \
                   onecat_last_error());                                  \
      std::exit(2);                                                       \
    }                                                                     \
  } while (0)
#define CU(expr)                                                          \
  do {                                                                    \
    const cudaError_t e_ = (expr);                                        \
    if (e_ != cudaSuccess) {                                              \
      std::fprintf(stderr, "[FAIL] line %d: %s: %s\n", __LINE__, #expr,   \
                   cudaGetErrorString(e_));                               \
      std::exit(2);                                                       \
    }                                                                     \
  } while (0)

template <typename T>
struct Card {
  T* p = nullptr;
  size_t n;
  explicit Card(size_t count) : n(count) { CU(cudaMalloc(&p, n * sizeof(T))); }
  explicit Card(const std::vector<T>& v) : Card(v.size()) { put(v); }
  Card(const Card&) = delete;
  ~Card() { cudaFree(p); }
  void put(const std::vector<T>& v) {
    CU(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    CU(cudaDeviceSynchronize());  // the copy may return before its last piece is on the card
  }
  std::vector<T> get() const {
    std::vector<T> v(n);
    MUST(onecat_stream_sync(g_stream));
    CU(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }
};

struct Matrix {
  std::string name;
  int n, k;
  std::vector<uint16_t> stored;  // FP16 as the pack holds it
  std::vector<float> scales;     // [n, k / 32]
  std::vector<uint8_t> codes;    // expected
  std::vector<double> rounded;   // expected
};

double half_value(uint16_t h) {
  const int e = (h >> 10) & 31, m = h & 1023;
  const double v = e == 0 ? std::ldexp(m, -24) : std::ldexp(1024 + m, e - 25);
  return (h & 0x8000) ? -v : v;
}
double e4m3(int c) {
  const int e = (c >> 3) & 15, m = c & 7;
  const double v = e == 0 ? std::ldexp(m, -9) : std::ldexp(8 + m, e - 10);
  return (c & 128) ? -v : v;
}

void expect(Matrix& w) {
  double number[127];
  for (int c = 0; c < 127; ++c) number[c] = e4m3(c);
  w.codes.resize(w.stored.size());
  w.rounded.resize(w.stored.size());
  for (size_t i = 0; i < w.stored.size(); ++i) {
    const double v = half_value(w.stored[i]), s = w.scales[i / 32];
    const double a = std::fabs(v) / s;
    int c = static_cast<int>(std::lower_bound(number, number + 127, a) - number);
    if (c == 127) {
      c = 126;
    } else if (c > 0) {
      const double up = number[c] - a, down = a - number[c - 1];
      if (down < up || (down == up && (c & 1))) --c;
    }
    w.codes[i] = static_cast<uint8_t>(c | (v < 0 ? 128 : 0));
    w.rounded[i] = (v < 0 ? -1 : 1) * number[c] * s;
  }
}

// Weights as the checkpoint has them: bell-shaped, rows of different size, each block's scale the power of two that
// brings its largest weight to at most 448. One row in 16 is dead: its scale is 2^-71 and FP16 made it zero.
Matrix drawn(const char* name, int n, int k, std::mt19937_64& rng) {
  Matrix w{name, n, k, {}, {}, {}, {}};
  std::normal_distribution<float> bell(0.0f, 1.0f);
  std::uniform_real_distribution<float> size(-9.0f, -5.0f);
  w.stored.resize(static_cast<size_t>(n) * k);
  w.scales.resize(w.stored.size() / 32);
  for (int r = 0; r < n; ++r) {
    const bool dead = r % 16 == 7;
    const float row = std::exp2(size(rng));
    for (int b = 0; b < k / 32; ++b) {
      float top = 0.0f, v[32];
      for (float& x : v) top = std::max(top, std::fabs(x = bell(rng) * row));
      const size_t at = static_cast<size_t>(r) * (k / 32) + b;
      w.scales[at] = dead ? 0x1p-71f : std::exp2(std::ceil(std::log2(top / 448.0f)));
      for (int i = 0; i < 32; ++i) {
        const __half h = __float2half_rn(dead ? 0.0f : v[i]);
        std::memcpy(&w.stored[at * 32 + i], &h, 2);
      }
    }
  }
  expect(w);
  return w;
}

Matrix from_file(const std::string& dir, const char* name, int n, int k) {
  Matrix w{name, n, k, {}, {}, {}, {}};
  w.stored.resize(static_cast<size_t>(n) * k);
  w.scales.resize(w.stored.size() / 32);
  auto fill = [&](const std::string& path, void* to, size_t bytes) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr || std::fread(to, 1, bytes, f) != bytes || std::fgetc(f) != EOF) {
      std::fprintf(stderr, "[FAIL] %s is not there or not %zu bytes\n", path.c_str(), bytes);
      std::exit(2);
    }
    std::fclose(f);
  };
  fill(dir + "/" + name + ".fp16", w.stored.data(), w.stored.size() * 2);
  fill(dir + "/" + name + ".scale", w.scales.data(), w.scales.size() * 4);
  expect(w);
  return w;
}

struct Rounded {
  Card<uint16_t> fp16;
  Card<float> scales;
  Card<uint8_t> codes;
};

void check_rounding(const Matrix& w, Rounded& r) {
  Card<unsigned int> bad(std::vector<unsigned int>{0});
  // Twice: rounding a rounded weight must change nothing.
  for (int turn = 0; turn < 2; ++turn) {
    MUST(onecat_mxfp8_round_fp16(r.fp16.p, r.scales.p, turn ? r.codes.p : nullptr, bad.p, w.n, w.k, g_stream));
  }
  const std::vector<uint16_t> got = r.fp16.get();
  const std::vector<uint8_t> codes = r.codes.get();
  size_t wrong = 0, wrong_codes = 0, moved = 0, live = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const __half want = __float2half_rn(static_cast<float>(w.rounded[i]));
    wrong += half_value(got[i]) != static_cast<double>(__half2float(want));
    wrong_codes += (codes[i] & 127) != (w.codes[i] & 127) || ((codes[i] ^ w.codes[i]) & 128 && (codes[i] & 127));
    moved += w.stored[i] != got[i];
    live += (w.codes[i] & 127) != 0;
  }
  const bool ok = wrong == 0 && wrong_codes == 0 && bad.get()[0] == 0 && moved > got.size() / 2;
  std::printf("rounding %-22s %d x %d: %zu weights, %zu not zero, %zu moved, %zu wrong, %zu codes wrong%s\n",
              w.name.c_str(), w.n, w.k, got.size(), live, moved, wrong, wrong_codes, ok ? "" : "  FAIL");
  g_failures += !ok;
}

std::vector<uint16_t> rows(int m, int k, std::mt19937_64& rng, bool relu2) {
  std::normal_distribution<float> bell(0.0f, 1.0f);
  std::vector<uint16_t> x(static_cast<size_t>(m) * k);
  for (uint16_t& v : x) {
    float f = bell(rng);
    if (relu2) f = f > 0 ? f * f : 0.0f;  // what the closing matrices read
    const __half h = __float2half_rn(f);
    std::memcpy(&v, &h, 2);
  }
  return x;
}

// Largest error over its bound, over every `step`-th output.
double worst(const Matrix& w, const std::vector<uint16_t>& x, const std::vector<uint16_t>& out, int m) {
  const int step = std::max(1, static_cast<int>(static_cast<double>(m) * w.n * w.k / 4e7)) | 1;
  std::vector<double> in(x.size()), want;
  for (size_t i = 0; i < x.size(); ++i) in[i] = half_value(x[i]);
  double squares = 0;
  for (int c = 0; c < w.n; c += step)
    for (int r = 0; r < m; ++r) {
      double s = 0;
      for (int i = 0; i < w.k; ++i)
        s += w.rounded[static_cast<size_t>(c) * w.k + i] * in[static_cast<size_t>(r) * w.k + i];
      want.push_back(s);
      squares += s * s;
    }
  const double rms = std::sqrt(squares / want.size());
  if (!(rms > 0)) return HUGE_VAL;
  double top = 0;
  size_t at = 0;
  for (int c = 0; c < w.n; c += step)
    for (int r = 0; r < m; ++r, ++at) {
      const uint16_t h = out[static_cast<size_t>(r) * w.n + c];
      if ((h & 0x7C00) == 0x7C00) return HUGE_VAL;
      top = std::max(top, std::fabs(half_value(h) - want[at]) / (4.9e-4 * std::fabs(want[at]) + 1e-5 * rms));
    }
  return top;
}

OnecatGemmFp8Desc call(const Matrix& w, const Rounded& r, const void* x, void* out, int m) {
  OnecatGemmFp8Desc d{};
  d.input = x;
  d.weight_codes = r.codes.p;
  d.weight_scales = r.scales.p;
  d.output = out;
  d.m = m, d.n = w.n, d.k = w.k;
  d.block_n = 1, d.block_k = 32;
  d.layout = ONECAT_LAYOUT_ROW_MAJOR;
  return d;
}

double run(const Matrix& w, OnecatGemmFp8Desc d, const std::vector<uint16_t>& x, Card<uint16_t>& out, int m) {
  out.put(std::vector<uint16_t>(out.n, 0x7FFF));
  MUST(onecat_gemm_fp8(g_sess, &d, g_stream));
  return worst(w, x, out.get(), m);
}

void check_multiply(const Matrix& w, Rounded& r, std::mt19937_64& rng) {
  for (int m : {2, 3, 4, 7, 8, 9, 12, 16}) {
    const std::vector<uint16_t> x = rows(m, w.k, rng, w.n < w.k || m == 4);
    Card<uint16_t> in(x), out(static_cast<size_t>(m) * w.n);
    const double e = run(w, call(w, r, in.p, out.p, m), x, out, m);
    const bool ok = e <= 2.0;
    std::printf("multiply %-22s %2d rows: worst %.2f of the bound%s\n", w.name.c_str(), m, e, ok ? "" : "  FAIL");
    g_failures += !ok;
    if (m != 4) continue;
    // The same call damaged. Every one must be seen.
    std::vector<float> s = w.scales;
    std::rotate(s.begin(), s.begin() + 1, s.end());
    std::vector<uint8_t> c = w.codes;
    for (size_t i = 5; i < c.size(); i += 64) c[i] ^= 128;
    Card<float> scales(s);
    Card<uint8_t> codes(c);
    OnecatGemmFp8Desc bad[4];
    for (auto& d : bad) d = call(w, r, in.p, out.p, m);
    bad[0].weight_scales = scales.p;          // each block with its neighbour's scale
    bad[1].weight_codes = codes.p;            // one weight in 64 with the wrong sign
    bad[2].m = m - 1;                         // the last row left out
    bad[3].weight_codes = r.codes.p + w.k;    // the rows moved up by one
    bad[3].n = w.n - 1;
    const char* what[] = {"scales moved by a block", "signs turned", "last row left out", "rows moved"};
    for (int i = 0; i < 4; ++i) {
      const double b = run(w, bad[i], x, out, m);
      std::printf("  damaged, %s: %.3g of the bound, %s\n", what[i], b, b > 2.0 ? "found" : "NOT FOUND  FAIL");
      g_failures += !(b > 2.0);
    }
  }
}

// Old and new in turn; before each launch 16 MB are written, so that both find the cache cold. A lap is 40 launches, queued at once, so that a busy host does not show.
void time_it(const Matrix& w, Rounded& r, std::mt19937_64& rng) {
  const int tile = w.n > 1024 ? 16 : 8;
  Card<uint16_t> packed(static_cast<size_t>(w.n) * w.k);
  const void* src[] = {r.fp16.p};
  const int32_t rows_of[] = {w.n};
  MUST(onecat_fp16_pack_m8_concat(src, rows_of, 1, packed.p, w.k, tile, g_stream));
  Card<uint8_t> wash(16 << 20);
  const cudaStream_t cs = onecat::detail::unwrap_stream(g_stream);
  cudaEvent_t at[80];
  for (cudaEvent_t& e : at) CU(cudaEventCreate(&e));
  for (int m : {1, 2, 4, 8, 12, 16}) {
    Card<uint16_t> in(rows(m, w.k, rng, false)), out(static_cast<size_t>(m) * w.n);
    OnecatGemmFp16M8PackedDesc p{};
    p.a = in.p, p.w_packed = packed.p, p.c = out.p;
    p.m = m, p.n = w.n, p.k = w.k, p.tile = tile, p.warps = 8, p.alpha = 1.0f;
    const OnecatGemmFp8Desc q = call(w, r, in.p, out.p, m);
    double lap[2][4];
    for (int l = -1; l < 4; ++l)
      for (int turn = 0; turn < 2; ++turn) {
        const int form = (l + 1 + turn) & 1;
        double us = 0;
        for (int i = 0; i < 40; ++i) {
          CU(cudaMemsetAsync(wash.p, i, wash.n, cs));
          CU(cudaEventRecord(at[2 * i], cs));
          MUST(form ? onecat_gemm_fp8(g_sess, &q, g_stream) : onecat_gemm_fp16_m8_packed(&p, g_stream));
          CU(cudaEventRecord(at[2 * i + 1], cs));
        }
        CU(cudaEventSynchronize(at[79]));
        for (int i = 0; i < 40; ++i) {
          float ms;
          CU(cudaEventElapsedTime(&ms, at[2 * i], at[2 * i + 1]));
          us += ms * 1e3;
        }
        if (l >= 0) lap[form][l] = us / 40;
      }
    std::printf("%-22s %2d rows  16 bit", w.name.c_str(), m);
    for (double t : lap[0]) std::printf(" %6.1f", t);
    std::printf("  8 bit");
    for (double t : lap[1]) std::printf(" %6.1f", t);
    const double old_best = *std::min_element(lap[0], lap[0] + 4), new_worst = *std::max_element(lap[1], lap[1] + 4);
    std::printf("  us  %s\n", new_worst < old_best ? "8 bit faster in every lap" : "not shown");
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool timing = false;
  std::string dir;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--time") timing = true;
    else dir = argv[i];
  }
  MUST(onecat_session_create(0, &g_sess));
  g_stream = onecat_session_compute_stream(g_sess);
  std::mt19937_64 rng(1226);
  std::vector<Matrix> all;
  // Mistral 5 on four cards: attention out, index query, dense layer up and down, drafter input.
  all.push_back(drawn("attention out", 3072, 1024, rng));
  all.push_back(drawn("index query", 512, 3072, rng));
  all.push_back(drawn("dense layer", 3072, 3072, rng));
  all.push_back(drawn("drafter input", 3072, 6144, rng));
  if (!dir.empty()) {
    all.push_back(from_file(dir, "layers.1.ffn.w1", 3072, 3072));
    all.push_back(from_file(dir, "layers.1.ffn.w2", 3072, 3072));
    all.push_back(from_file(dir, "layers.12.shared_experts.w1", 1024, 3072));
    all.push_back(from_file(dir, "layers.12.attention.wo", 3072, 1024));
  }
  for (const Matrix& w : all) {
    Rounded r{Card<uint16_t>(w.stored), Card<float>(w.scales), Card<uint8_t>(w.stored.size())};
    check_rounding(w, r);
    timing ? time_it(w, r, rng) : check_multiply(w, r, rng);
  }
  MUST(onecat_session_sync(g_sess));
  onecat_session_destroy(g_sess);
  std::printf("test_mxfp8_rows: %s\n", g_failures ? "FAIL" : "PASS");
  return g_failures != 0;
}
