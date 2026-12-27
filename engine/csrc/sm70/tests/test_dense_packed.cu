// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Card test of the dense weights packed at 16, 12 and 8 bits (dense_packed.cu), at Mistral 5's shapes on four cards.
//
//   test_dense_packed [DIR]          bytes and errors; DIR holds real matrices (extract_dense.py), else drawn ones only
//   test_dense_packed --time [DIR]   microseconds against the packed FP16 kernels that serve today, in laps
//
// Two references. The first is the FP16 kernel that serves today, on the same weights (16 and 12 bits) or on weights
// rounded here to the maker's MXFP8 by a search over the E4M3 numbers (8 bits). The second is a double precision sum
// over those weights, so that both kernels cannot be wrong together.
// RULE, written before any data: at every row count from the list every output buffer, with the guard behind it, has
// the same bytes as the FP16 kernel's; every result lies within twice (half an FP16 step + 1e-5 of the results' size)
// of the double precision one (squared ReLU: the rounding before the square is allowed for); every damage is found; a matrix the formats cannot hold is refused.
// Timing: a gain counts only if the new kernel is shorter in every lap.
#include "kernels/gemm/dense_packed.h"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace dp = onecat::sm70::dense_packed;

int g_failures = 0;
OnecatSession g_sess;
OnecatStream g_stream;
constexpr size_t kGuard = 256;  // bytes behind every output

#define MUST(expr)                                                                                \
  do {                                                                                            \
    if ((expr) != ONECAT_OK) {                                                                    \
      std::fprintf(stderr, "[FAIL] line %d: %s: %s\n", __LINE__, #expr, onecat_last_error());     \
      std::exit(2);                                                                               \
    }                                                                                             \
  } while (0)
#define CU(expr)                                                                                  \
  do {                                                                                            \
    const cudaError_t e_ = (expr);                                                                \
    if (e_ != cudaSuccess) {                                                                      \
      std::fprintf(stderr, "[FAIL] line %d: %s: %s\n", __LINE__, #expr, cudaGetErrorString(e_));  \
      std::exit(2);                                                                               \
    }                                                                                             \
  } while (0)

template <typename T>
struct Card {
  T* p = nullptr;
  size_t n;
  explicit Card(size_t count) : n(count) { CU(cudaMalloc(&p, n * sizeof(T))); }
  explicit Card(const std::vector<T>& v) : Card(v.size()) { put(v); }
  Card(const Card&) = delete;
  ~Card() { cudaFree(p); }
  // The copy may return before its last piece is on the card, and the kernels run in another stream: wait for it.
  void put(const std::vector<T>& v) {
    CU(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    CU(cudaDeviceSynchronize());
  }
  std::vector<T> get() const {
    std::vector<T> v(n);
    MUST(onecat_stream_sync(g_stream));
    CU(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }
};

double half_slow(uint16_t h) {
  const int e = (h >> 10) & 31, m = h & 1023;
  const double v = e == 0 ? std::ldexp(m, -24) : (e == 31 ? NAN : std::ldexp(1024 + m, e - 25));
  return (h & 0x8000) ? -v : v;
}
const std::vector<double> g_half = [] {
  std::vector<double> t(65536);
  for (int h = 0; h < 65536; ++h) t[h] = half_slow(static_cast<uint16_t>(h));
  return t;
}();
double half_value(uint16_t h) { return g_half[h]; }
uint16_t to_half(float f) {
  const _Float16 h = static_cast<_Float16>(f);
  uint16_t r;
  std::memcpy(&r, &h, 2);
  return r;
}
float as_bf16(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  b &= 0xFFFF0000u;
  std::memcpy(&f, &b, 4);
  return f;
}

// One stored matrix. `scale` is empty where the maker rounds nothing.
struct Matrix {
  int n, k;
  std::vector<uint16_t> stored;
  std::vector<float> scale;
  std::vector<uint16_t> read;  // what the kernel must multiply by: `stored`, or its rounding
};

void round_as_the_maker(Matrix& w) {
  w.read = w.stored;
  if (w.scale.empty()) return;
  double number[127];
  for (int c = 0; c < 127; ++c) number[c] = (c >> 3) == 0 ? std::ldexp(c & 7, -9) : std::ldexp(8 + (c & 7), (c >> 3) - 10);
  for (size_t i = 0; i < w.stored.size(); ++i) {
    const double v = half_value(w.stored[i]), s = w.scale[i / 32], a = std::fabs(v) / s;
    int c = static_cast<int>(std::lower_bound(number, number + 127, a) - number);
    if (c == 127) {
      c = 126;
    } else if (c > 0) {
      const double up = number[c] - a, down = a - number[c - 1];
      if (down < up || (down == up && (c & 1))) --c;
    }
    w.read[i] = to_half(static_cast<float>((v < 0 ? -1 : 1) * number[c] * s));
  }
}

// Weights as the checkpoint has them: BF16, bell-shaped, rows of different size. With scales, one row in 16 is dead
// (scale 2^-71, zero in FP16). Without, about one step in 300 holds a number that needs all of FP16's bits.
Matrix drawn(int n, int k, bool scales, std::mt19937_64& rng) {
  Matrix w{n, k, {}, {}, {}};
  std::normal_distribution<float> bell(0.0f, 1.0f);
  std::uniform_real_distribution<float> size(-9.0f, -5.0f);
  w.stored.resize(static_cast<size_t>(n) * k);
  if (scales) w.scale.resize(w.stored.size() / 32);
  for (int r = 0; r < n; ++r) {
    const bool dead = scales && r % 16 == 7;
    const float row = std::exp2(size(rng));
    for (int b = 0; b < k / 32; ++b) {
      const size_t at = static_cast<size_t>(r) * (k / 32) + b;
      float top = 0.0f;
      for (int i = 0; i < 32; ++i) {
        const float v = as_bf16(bell(rng) * row);
        top = std::max(top, std::fabs(v));
        w.stored[at * 32 + i] = to_half(dead ? 0.0f : v);
      }
      if (scales) w.scale[at] = dead ? 0x1p-71f : std::exp2(std::ceil(std::log2(top / 448.0f)));
      if (!scales && rng() % 150 == 0) w.stored[at * 32 + rng() % 32] = to_half(1.0009765625f * std::exp2(std::floor(std::log2(row))));
    }
  }
  round_as_the_maker(w);
  return w;
}

Matrix from_file(const std::string& dir, const char* name, int n, int k, bool scales) {
  Matrix w{n, k, {}, {}, {}};
  auto fill = [&](const std::string& path, void* to, size_t bytes) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr || std::fread(to, 1, bytes, f) != bytes || std::fgetc(f) != EOF) {
      std::fprintf(stderr, "[FAIL] %s is not there or not %zu bytes\n", path.c_str(), bytes);
      std::exit(2);
    }
    std::fclose(f);
  };
  w.stored.resize(static_cast<size_t>(n) * k);
  fill(dir + "/" + name + ".fp16", w.stored.data(), w.stored.size() * 2);
  if (scales) {
    w.scale.resize(w.stored.size() / 32);
    fill(dir + "/" + name + ".scale", w.scale.data(), w.scale.size() * 4);
  }
  round_as_the_maker(w);
  return w;
}

// A launch of the model: what is packed together, at which bits, and where the results go.
struct Case {
  std::string name;
  std::vector<Matrix> parts;
  bool by_k;
  int n, k, tile;
  int split, format[2];       // rows (inputs if by_k) below `split` have format[0]
  std::vector<int> outs;      // rows of each output
  int fp32_mask;
  float clamp;                // of the rows from `second_from` on (all if there is no second input)
  int second_from;            // rows from here on read the second input; 0: none
  bool squared_input;         // the input is a squared ReLU
};

// The matrix as the tensor cores must see it, in row order.
std::vector<uint16_t> whole(const Case& c, bool rounded) {
  std::vector<uint16_t> w(static_cast<size_t>(c.n) * c.k, 0);
  int at = 0;
  for (const Matrix& p : c.parts) {
    const std::vector<uint16_t>& from = rounded ? p.read : p.stored;
    for (int r = 0; r < p.n; ++r) {
      std::copy_n(from.begin() + static_cast<size_t>(r) * p.k, p.k,
                  w.begin() + (c.by_k ? static_cast<size_t>(r) * c.k + at : static_cast<size_t>(at + r) * c.k));
    }
    at += c.by_k ? p.k : p.n;
  }
  return w;
}

// Both packings of a case on the card.
struct Packed {
  std::vector<std::unique_ptr<Card<uint16_t>>> weights;
  std::vector<std::unique_ptr<Card<float>>> scales;
  std::vector<const void*> weight_ptrs, scale_ptrs;
  std::vector<int32_t> counts;
  OnecatDensePackedSpec spec{};
  std::unique_ptr<Card<uint8_t>> fewer;
  std::unique_ptr<Card<uint16_t>> fp16;
  uint32_t records = 0, refused = 0;
};

void open_spec(const Case& c, Packed& p) {
  for (const Matrix& m : c.parts) {
    p.weights.push_back(std::make_unique<Card<uint16_t>>(m.stored));
    p.weight_ptrs.push_back(p.weights.back()->p);
    p.scales.push_back(m.scale.empty() ? nullptr : std::make_unique<Card<float>>(m.scale));
    p.scale_ptrs.push_back(p.scales.back() ? p.scales.back()->p : nullptr);
    p.counts.push_back(c.by_k ? m.k : m.n);
  }
  OnecatDensePackedSpec& s = p.spec;
  s.weights = p.weight_ptrs.data(), s.scales = p.scale_ptrs.data(), s.counts = p.counts.data();
  s.num_srcs = static_cast<int32_t>(c.parts.size());
  s.by_k = c.by_k;
  s.n = c.n, s.k = c.k, s.tile = c.tile;
  s.split_n = c.by_k ? c.n : c.split, s.split_k = c.by_k ? c.split : c.k;
  s.format0 = c.format[0], s.format1 = c.format[1];
}

// The records the matrix needs, counted by the processors.
uint32_t records_of(const Case& c, const OnecatDensePackedSpec& d) {
  const dp::Shape s{d.n, d.k, d.tile, d.split_n, d.split_k, {d.format0, d.format1}};
  dp::Sources from{};
  from.count = static_cast<int>(c.parts.size());
  from.by_k = c.by_k;
  int end = 0;
  for (int i = 0; i < from.count; ++i) {
    end += c.by_k ? c.parts[i].k : c.parts[i].n;
    from.part[i] = {c.parts[i].stored.data(), c.parts[i].scale.empty() ? nullptr : c.parts[i].scale.data(), end};
  }
  uint32_t records = 0;
  for (int t = 0; t < s.n / s.tile; ++t) {
    int below, above;
    dp::tile_formats(s, t, below, above);
    if (below != 12) continue;
    for (int slot = 0; slot < s.tile; ++slot) {
      const int e = dp::row_factor(s, from, t * s.tile + dp::slot_row(slot, s.tile)).e;
      for (int split = 0; split < dp::splits(s); ++split) {
        const dp::Path path = dp::pack_path(s, from, t, split, slot, e, [](size_t, const uint32_t*, int) {}, [](int, const uint32_t*) {});
        if (path.records > 0) records += dp::kMaxRecords;
      }
    }
  }
  return records;
}

void pack(const Case& c, Packed& p) {
  open_spec(c, p);
  Card<int> factors(c.n);
  Card<unsigned int> totals(2);
  MUST(onecat_dense_packed_measure(&p.spec, factors.p, totals.p, g_stream));
  const std::vector<unsigned int> t = totals.get();
  p.records = t[0], p.refused = t[1];
  if (p.refused) return;
  int64_t bytes = 0;
  MUST(onecat_dense_packed_bytes(&p.spec, p.records, &bytes));
  p.fewer = std::make_unique<Card<uint8_t>>(static_cast<size_t>(bytes));
  MUST(onecat_dense_packed_pack(&p.spec, factors.p, totals.p, p.fewer->p, bytes, p.records, g_stream));
  const std::vector<unsigned int> again = totals.get();
  const uint32_t expected = records_of(c, p.spec);
  if (again != t || t[0] != expected) {
    std::printf("%s: packing counts %u records, %u refused; measured %u, %u; the processors %u  FAIL\n", c.name.c_str(), again[0],
                again[1], t[0], t[1], expected);
    std::exit(1);  // nothing may read such a matrix
  }
  const Card<uint16_t> rows(whole(c, true));
  p.fp16 = std::make_unique<Card<uint16_t>>(rows.n);
  const void* src[] = {rows.p};
  const int32_t n[] = {c.n};
  MUST(onecat_fp16_pack_m8_concat(src, n, 1, p.fp16->p, c.k, c.tile, g_stream));
  MUST(onecat_stream_sync(g_stream));
}

// Inputs of a launch and room for its outputs.
struct Call {
  const Case& c;
  int m;
  std::vector<uint16_t> x0, x1;
  Card<uint16_t> a0, a1;
  std::vector<std::unique_ptr<Card<uint8_t>>> outs;
  std::vector<void*> out_ptrs;
  std::vector<int32_t> n_list;

  static int width(const Case& c, int which) { return c.by_k ? c.parts[which].k : c.k; }
  static std::vector<uint16_t> rows(size_t count, bool squared, std::mt19937_64& rng) {
    std::normal_distribution<float> bell(0.0f, 1.0f);
    std::vector<uint16_t> x(count);
    for (uint16_t& v : x) {
      float f = bell(rng);
      if (squared) f = f > 0 ? f * f : 0.0f;
      v = to_half(f);
    }
    return x;
  }
  Call(const Case& c_, int m_, std::mt19937_64& rng)
      : c(c_), m(m_), x0(rows(static_cast<size_t>(m) * width(c, 0), c.squared_input, rng)),
        x1(rows(static_cast<size_t>(m) * width(c, c.by_k ? 1 : 0), false, rng)), a0(x0), a1(x1) {
    for (size_t i = 0; i < c.outs.size(); ++i) {
      const size_t each = (c.fp32_mask >> i) & 1 ? 4 : 2;
      outs.push_back(std::make_unique<Card<uint8_t>>(static_cast<size_t>(m) * c.outs[i] * each + kGuard));
      out_ptrs.push_back(outs.back()->p);
      n_list.push_back(c.outs[i]);
    }
  }
  OnecatGemmFp16M8PackedDesc desc(const void* packed) {
    OnecatGemmFp16M8PackedDesc d{};
    d.a = a0.p, d.w_packed = packed;
    d.m = m, d.n = c.n, d.k = c.k, d.tile = c.tile, d.warps = 8, d.alpha = 1.0f;
    d.clamp_limit = c.clamp;
    if (c.outs.size() > 1) {
      d.outputs = out_ptrs.data(), d.n_list = n_list.data(), d.num_outs = static_cast<int32_t>(n_list.size());
      d.out_fp32 = c.fp32_mask;
      if (c.second_from) d.a1 = a1.p, d.k0 = c.second_from;
    } else {
      d.c = out_ptrs[0];
      d.out_fp32 = c.fp32_mask;
      if (c.by_k) d.a1 = a1.p, d.k0 = width(c, 0), d.k1 = width(c, 1);
    }
    return d;
  }
  // Results of a launch, every output pre-filled with NaN, guards behind them.
  std::vector<std::vector<uint8_t>> run(const Packed& p, bool fewer, const OnecatGemmFp16M8PackedDesc* changed = nullptr) {
    for (auto& o : outs) CU(cudaMemset(o->p, 0x7F, o->n));
    CU(cudaDeviceSynchronize());
    const OnecatGemmFp16M8PackedDesc d = changed ? *changed : desc(fewer ? static_cast<void*>(p.fewer->p) : p.fp16->p);
    if (fewer) MUST(onecat_gemm_dense_packed(&p.spec, &d, g_stream));
    else if (c.outs.size() > 1) MUST(onecat_gemm_fp16_m8_packed_split(&d, g_stream));
    else MUST(onecat_gemm_fp16_m8_packed(&d, g_stream));
    std::vector<std::vector<uint8_t>> r;
    for (auto& o : outs) r.push_back(o->get());
    return r;
  }
};

// Largest error over its bound, on every `step`-th row of W.
double worst(const Call& q, const std::vector<uint16_t>& w, const std::vector<std::vector<uint8_t>>& out) {
  const Case& c = q.c;
  const int step = std::max(1, static_cast<int>(static_cast<double>(q.m) * c.n * c.k / 2e7)) | 1;
  double top = 0;
  int from = 0;
  for (size_t o = 0; o < c.outs.size(); from += c.outs[o++]) {
    const bool fp32 = (c.fp32_mask >> o) & 1;
    std::vector<double> want, got;
    double squares = 0;
    for (int i = 0; i < c.outs[o]; i += step) {
      const uint16_t* row = w.data() + static_cast<size_t>(from + i) * c.k;
      const bool second = c.second_from && from + i >= c.second_from;
      for (int r = 0; r < q.m; ++r) {
        double s = 0;
        for (int k = 0; k < c.k; ++k) {
          double x = 0;
          if (c.by_k) {
            const int k0 = Call::width(c, 0), k1 = Call::width(c, 1);
            if (k < k0) x = half_value(q.x0[static_cast<size_t>(r) * k0 + k]);
            else if (k < k0 + k1) x = half_value(q.x1[static_cast<size_t>(r) * k1 + k - k0]);
          } else {
            x = half_value((second ? q.x1 : q.x0)[static_cast<size_t>(r) * c.k + k]);
          }
          s += half_value(row[k]) * x;
        }
        squares += s * s;
        want.push_back(s);
        const size_t at = static_cast<size_t>(r) * c.outs[o] + i;
        if (fp32) {
          float f;
          std::memcpy(&f, out[o].data() + at * 4, 4);
          got.push_back(f);
        } else {
          uint16_t h;
          std::memcpy(&h, out[o].data() + at * 2, 2);
          got.push_back(half_value(h));
        }
      }
    }
    const double noise = 1e-5 * std::sqrt(squares / want.size());
    const bool relu2 = c.clamp != 0.0f && from >= c.second_from && !fp32;
    for (size_t i = 0; i < want.size(); ++i) {
      double v = want[i], slack = noise;
      if (relu2) {
        // max(x, 0), then limit * tanh(x / limit) if there is one, each rounded to FP16, then squared.
        v = v > 0 ? v : 0;
        if (c.clamp > 0) v = c.clamp * std::tanh(v / c.clamp);
        const double off = noise + (c.clamp > 0 ? 2 : 1) * 4.9e-4 * v;
        slack = 2 * (v + noise) * off + 6e-8;
        v *= v;
      }
      const double bound = (fp32 ? 0.0 : 4.9e-4 * std::fabs(v)) + slack;
      // Rows of zeros have no room for an error.
      const double e = got[i] == v ? 0.0 : std::fabs(got[i] - v) / bound;
      top = e <= top ? top : (std::isnan(e) ? HUGE_VAL : e);
    }
  }
  return top;
}

void check(const Case& c, std::mt19937_64& rng) {
  Packed p;
  pack(c, p);
  if (p.refused) {
    std::printf("%s: refused, %u  FAIL\n", c.name.c_str(), p.refused);
    ++g_failures;
    return;
  }
  const std::vector<uint16_t> w = whole(c, true);
  std::printf("%-24s %5d x %d, %d and %d bits: %.2f bits a weight, %u records\n", c.name.c_str(), c.n, c.k, c.format[0], c.format[1],
              8.0 * p.fewer->n / (static_cast<double>(c.n) * c.k), p.records);
  std::string bytes;
  double error = 0;
  for (int m : {1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 23, 24, 25, 31, 32}) {
    Call q(c, m, rng);
    const auto old = q.run(p, false), got = q.run(p, true);
    if (old != got) bytes += " " + std::to_string(m);
    if (m == 8 || m == 9 || m == 32)
      for (int i = 0; i < 3; ++i)
        if (q.run(p, true) != got) bytes += " again:" + std::to_string(m);
    if (m == 1 || m == 4 || m == 12 || m == 32) error = std::max(error, worst(q, w, got));
    if (m != 4 && m != 12 && m != 32) continue;
    // Damage, each found by the bytes.
    const dp::Shape s{c.n, c.k, c.tile, p.spec.split_n, p.spec.split_k, {c.format[0], c.format[1]}};
    const std::vector<uint8_t> good = p.fewer->get();
    auto damaged = [&](const char* what, size_t at, std::vector<uint32_t> flip) {
      std::vector<uint8_t> b = good;
      for (size_t i = 0; i < flip.size() * 4; ++i) b[at + i] ^= reinterpret_cast<const uint8_t*>(flip.data())[i];
      p.fewer->put(b);
      const bool found = q.run(p, true) != old;
      p.fewer->put(good);
      if (!found) {
        std::printf("  %d rows, %s: NOT FOUND  FAIL; results of the last output's last 16 columns:", m, what);
        for (int r = 0; r < m; ++r)
          for (int i = c.outs.back() - 16; i < c.outs.back(); ++i) {
            uint16_t h;
            std::memcpy(&h, old.back().data() + (static_cast<size_t>(r) * c.outs.back() + i) * 2, 2);
            std::printf("%s%.3g", i == c.outs.back() - 16 ? " | " : " ", half_value(h));
          }
        std::printf("\n");
      }
      g_failures += !found;
    };
    const uint32_t sign = 0x80008000u;
    const int last = s.n / s.tile - 1;
    // Of every row of the tile: behind a squared ReLU one row alone may have nothing but zeros to show.
    const std::vector<uint32_t> signs(4 * s.tile, sign);
    damaged("signs of one step in the first tile", 0, signs);
    damaged("signs of one step in the last tile", dp::tile_offset(s, last), signs);
    damaged("a row's factor", dp::header_offset(s), {1u});
    if (c.format[0] == 8) damaged("the scale of 32 weights", dp::header_offset(s) + 4, {1u});
    if (p.records > 0) {
      // The first path with a record: another number in it.
      size_t path = 0;
      const uint32_t* h = reinterpret_cast<const uint32_t*>(good.data() + dp::header_offset(s));
      const size_t paths = static_cast<size_t>(s.n) * dp::splits(s);
      for (; path < paths; ++path) {
        int below, above;
        dp::tile_formats(s, static_cast<int>(path / (dp::splits(s) * s.tile)), below, above);
        if (below == 12 && (h[2 * path + 1] & 255u) != 255u) break;
      }
      const uint32_t whole_step = 0x80008000u;
      damaged("a step kept whole", dp::record_offset(s) + static_cast<size_t>(h[2 * path] >> 8) * 32, std::vector<uint32_t>(8, whole_step));
      damaged("the place of a step kept whole", dp::header_offset(s) + path * 8 + 4, {1u});
    }
    OnecatGemmFp16M8PackedDesc d = q.desc(p.fewer->p);
    d.m = m - 1;
    if (q.run(p, true, &d) == old) {
      std::printf("  %d rows, the last one left out: NOT FOUND  FAIL\n", m);
      ++g_failures;
    }
  }
  const bool ok = bytes.empty() && error <= 2.0;
  std::printf("  bytes %s%s, worst error %.2f of the bound%s\n", bytes.empty() ? "equal at every row count" : "DIFFER at rows", bytes.c_str(), error, ok ? "" : "  FAIL");
  g_failures += !ok;
}

// A matrix with five steps of one path that 12 bits cannot hold, one with an infinity, and one with a scale that is no
// power of two must all be refused.
void check_refusals(std::mt19937_64& rng) {
  auto refused = [&](const char* what, const Case& c) {
    Packed p;
    pack(c, p);
    if (!p.refused) std::printf("refusal of %s: NOT REFUSED  FAIL\n", what);
    g_failures += p.refused == 0;
  };
  auto one = [](Matrix m, int bits) {
    const int n = m.n, k = m.k;
    return Case{"", {std::move(m)}, false, n, k, 16, n, {bits, bits}, {n}, 0, 0.0f, 0, false};
  };
  Matrix plain = drawn(2048, 3072, false, rng), eight = drawn(2048, 3072, true, rng);
  Matrix five = plain, infinite = plain, odd = eight;
  for (int i = 0; i < 5; ++i) five.stored[static_cast<size_t>(33) * 3072 + 192 + 16 * i] = 0x3C01;
  infinite.stored[5 * 3072 + 7] = 0x7C00;
  odd.scale[40] *= 1.5f;
  refused("five whole steps in a path", one(five, 12));
  refused("an infinity", one(infinite, 12));
  refused("a scale that is no power of two", one(odd, 8));
}

// Old and new in turn; before each launch 16 MB are written, so that both find the cache cold. A lap is 40 launches, queued at once, so that a busy host does not show.
void time_it(const Case& c, std::mt19937_64& rng) {
  Packed p;
  pack(c, p);
  if (p.refused) {
    std::printf("%s: refused, %u  FAIL\n", c.name.c_str(), p.refused);
    ++g_failures;
    return;
  }
  Card<uint8_t> wash(16 << 20);
  const cudaStream_t cs = onecat::detail::unwrap_stream(g_stream);
  cudaEvent_t at[80];
  for (cudaEvent_t& e : at) CU(cudaEventCreate(&e));
  for (int m : {1, 4, 8, 12, 24}) {
    Call q(c, m, rng);
    const OnecatGemmFp16M8PackedDesc call[2] = {q.desc(p.fp16->p), q.desc(p.fewer->p)};
    double lap[2][4];
    for (int l = -1; l < 4; ++l)
      for (int turn = 0; turn < 2; ++turn) {
        const int fewer = (l + 1 + turn) & 1;
        double us = 0;
        for (int i = 0; i < 40; ++i) {
          CU(cudaMemsetAsync(wash.p, i, wash.n, cs));
          CU(cudaEventRecord(at[2 * i], cs));
          if (fewer) MUST(onecat_gemm_dense_packed(&p.spec, &call[1], g_stream));
          else if (c.outs.size() > 1) MUST(onecat_gemm_fp16_m8_packed_split(&call[0], g_stream));
          else MUST(onecat_gemm_fp16_m8_packed(&call[0], g_stream));
          CU(cudaEventRecord(at[2 * i + 1], cs));
        }
        CU(cudaEventSynchronize(at[79]));
        for (int i = 0; i < 40; ++i) {
          float ms;
          CU(cudaEventElapsedTime(&ms, at[2 * i], at[2 * i + 1]));
          us += ms * 1e3;
        }
        if (l >= 0) lap[fewer][l] = us / 40;
      }
    std::printf("%-24s %2d+%-2d bits %2d rows  today", c.name.c_str(), c.format[0], c.format[1], m);
    for (double t : lap[0]) std::printf(" %6.1f", t);
    std::printf("  new");
    for (double t : lap[1]) std::printf(" %6.1f", t);
    const double best = *std::min_element(lap[0], lap[0] + 4), slowest = *std::max_element(lap[1], lap[1] + 4);
    std::printf("  us  %s\n", slowest < best ? "faster in every lap" : "not shown");
  }
}

// The launches of the model on four cards. `get(name, n, k, scales)` gives the matrix.
template <class Get>
std::vector<Case> cases(Get get) {
  std::vector<Case> all;
  auto add = [&](Case c) { all.push_back(std::move(c)); };
  add({"state-space in", {get("layers.0.wqkv_gate", 4640, 3072, false)}, false, 4640, 3072, 16, 4640, {12, 12}, {4640}, 0, 0.0f, 0, false});
  add({"state-space out", {get("layers.0.attention.wo", 3072, 384, false)}, false, 3072, 384, 32, 3072, {12, 12}, {3072}, 0, 0.0f, 0, false});
  for (auto [upper, bits] : std::vector<std::pair<int, int>>{{12, 8}, {12, 16}, {16, 8}}) {
    // Router and down above the shared experts' first matrix, which reads an input of its own: both switches, 12 bits
    // alone, 8 bits alone.
    add({"down, router, shared 1", {get("layers.12.down", 768, 3072, false), get("layers.12.gate", 512, 3072, false),
         get("layers.12.shared_experts.w1", 1024, 3072, bits == 8)},
         false, 2304, 3072, 16, 1280, {upper, bits}, {768, 512, 1024}, 2, -1.0f, 1280, false});
  }
  add({"shared 2, up", {get("layers.12.shared_experts.w2", 3072, 1024, true), get("layers.12.up", 3072, 192, false)},
       true, 3072, 1280, 16, 1024, {8, 16}, {3072}, 0, 0.0f, 0, true});
  add({"attention out", {get("layers.12.attention.wo", 3072, 1024, true)}, false, 3072, 1024, 16, 3072, {8, 8}, {3072}, 0, 0.0f, 0, false});
  add({"dense layer up", {get("layers.1.ffn.w1", 3072, 3072, true)}, false, 3072, 3072, 16, 3072, {8, 8}, {3072}, 0, -1.0f, 0, false});
  add({"dense layer down", {get("layers.1.ffn.w2", 3072, 3072, true)}, false, 3072, 3072, 16, 3072, {8, 8}, {3072}, 0, 0.0f, 0, true});
  add({"head, 8,192 rows", {get("head8192", 8192, 3072, false)}, false, 8192, 3072, 32, 8192, {12, 12}, {8192}, 0, 0.0f, 0, false});
  return all;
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
  std::vector<Case> all;
  auto draw = [&](const char*, int n, int k, bool scales) { return drawn(n, k, scales, rng); };
  if (dir.empty() || !timing) {
    all = cases(draw);
    // Shapes that have no real matrix in DIR: the attention's fused inputs (query 1024, key and value 256 each at 8
    // bits, index key 128, index weights 4 and 12 rows of zeros at 12), the index query, the drafter's input, clamping,
    // a tile of 32 with 8 bits, and 16 bits alone with one FP32 output.
    Matrix zeros{12, 3072, std::vector<uint16_t>(12 * 3072, 0), {}, {}};
    zeros.read = zeros.stored;
    for (int rest : {12, 16}) {
      all.push_back({"attention in", {drawn(1024, 3072, true, rng), drawn(256, 3072, true, rng), drawn(256, 3072, true, rng),
                     drawn(128, 3072, false, rng), drawn(4, 3072, false, rng), zeros},
                     false, 1680, 3072, 16, 1536, {8, rest}, {1024, 512, 128, 4, 12}, 0, 0.0f, 0, false});
    }
    all.push_back({"index query", {drawn(512, 3072, true, rng)}, false, 512, 3072, 8, 512, {8, 8}, {512}, 0, 0.0f, 0, false});
    all.push_back({"drafter input", {drawn(3072, 6144, true, rng)}, false, 3072, 6144, 16, 3072, {8, 8}, {3072}, 0, 0.0f, 0, false});
    all.push_back({"clamped", {drawn(2048, 3072, true, rng)}, false, 2048, 3072, 16, 2048, {8, 8}, {2048}, 0, 0.75f, 0, false});
    all.push_back({"tile of 32", {drawn(3072, 384, true, rng)}, false, 3072, 384, 32, 3072, {8, 8}, {3072}, 0, 0.0f, 0, false});
    all.push_back({"small tile, 12 bits", {drawn(512, 3072, false, rng)}, false, 512, 3072, 8, 512, {12, 12}, {512}, 0, 0.0f, 0, false});
    all.push_back({"16 bits, FP32 results", {drawn(2048, 3072, false, rng)}, false, 2048, 3072, 16, 2048, {16, 16}, {2048}, 1, 0.0f, 0, false});
  }
  if (!dir.empty()) {
    for (Case& c : cases([&](const char* name, int n, int k, bool scales) { return from_file(dir, name, n, k, scales); })) {
      c.name += " (real)";
      all.push_back(std::move(c));
    }
  }
  if (timing) {
    for (int rest : {12, 16}) {
      all.push_back({"attention in", {drawn(1536, 3072, true, rng), drawn(144, 3072, false, rng)},
                     false, 1680, 3072, 16, 1536, {8, rest}, {1024, 512, 128, 4, 12}, 0, 0.0f, 0, false});
    }
    // The whole head: 65,536 rows, in tiles of 32.
    all.push_back({"head", {drawn(65536, 3072, false, rng)}, false, 65536, 3072, 32, 65536, {12, 12}, {65536}, 0, 0.0f, 0, false});
  } else {
    check_refusals(rng);
  }
  for (const Case& c : all) timing ? time_it(c, rng) : check(c, rng);
  MUST(onecat_session_sync(g_sess));
  onecat_session_destroy(g_sess);
  std::printf("test_dense_packed: %s\n", g_failures ? "FAIL" : "PASS");
  return g_failures != 0;
}
