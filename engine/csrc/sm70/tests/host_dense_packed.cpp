// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Processor test of dense_packed.h, with buffers of exact size:
//   g++ -O2 -std=c++20 -fsanitize=address,undefined -I csrc/sm70 csrc/sm70/tests/host_dense_packed.cpp
//   ./a.out [DIR]      DIR holds real matrices (extract_dense.py)
// Every path is packed and read back by the code the card runs. What a lane hands to the tensor cores, times the row's
// factor, must be the FP16 weight itself (16 and 12 bits) or the maker's rounding of it (8 bits); that is looked up in a
// table of the E4M3 numbers written here from the format's description. The place of a weight is worked out here from
// the row-major index, not from the header under test.
#include "kernels/gemm/dense_packed.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace onecat::sm70::dense_packed;

static long g_bad = 0;

static double half_value(uint32_t h) {
  const int e = (h >> 10) & 31, m = h & 1023;
  const double v = e == 0 ? std::ldexp(m, -24) : (e == 31 ? NAN : std::ldexp(1024 + m, e - 25));
  return (h & 0x8000) ? -v : v;
}
static double table(int c) {
  const int e = c >> 3, m = c & 7;
  return e == 0 ? std::ldexp(m, -9) : std::ldexp(8 + m, e - 10);
}
static double maker(double v, double s) {
  const double a = std::fabs(v) / s;
  int lo = 0, hi = 126;
  while (lo < hi) {
    const int mid = (lo + hi + 1) / 2;
    if (table(mid) <= a) lo = mid; else hi = mid - 1;
  }
  if (lo < 126) {
    const double down = a - table(lo), up = table(lo + 1) - a;
    if (up < down || (up == down && (lo & 1))) ++lo;
  }
  return (v < 0 ? -1 : 1) * table(lo) * s;
}

struct Matrix {
  int n, k;
  std::vector<uint16_t> w;
  std::vector<float> s;
};

static uint16_t bf16_as_half(float f) {  // what 1Cat's packer makes of a stored weight
  uint32_t b;
  std::memcpy(&b, &f, 4);
  b &= 0xFFFF0000u;
  std::memcpy(&f, &b, 4);
  const _Float16 h = static_cast<_Float16>(f);
  uint16_t r;
  std::memcpy(&r, &h, 2);
  return r;
}

static Matrix drawn(int n, int k, std::mt19937_64& rng) {
  Matrix m{n, k, {}, {}};
  m.w.resize(static_cast<size_t>(n) * k);
  m.s.resize(m.w.size() / 32);
  std::normal_distribution<float> bell(0.0f, 1.0f);
  std::uniform_real_distribution<float> size(-9.0f, -4.0f), block(-3.0f, 0.0f);
  for (int r = 0; r < n; ++r) {
    // FP16 ends at 2^-24, so 12 bits lose something only beside a weight of 0.25 or more (31 * 2^-24 below).
    const bool tall = r % 8 == 2;
    const float row = tall ? 0.2f : std::exp2(size(rng));
    for (int b = 0; b < k / 32; ++b) {
      const float g = row * std::exp2(block(rng));
      float top = 0;
      for (int i = 0; i < 32; ++i) {
        float v = bell(rng) * g;
        if (r % 16 == 7) v = 0;                         // a dead row
        if (tall && i == 3) v = b == 0 ? 0.625f : ((b == 1 || b == k / 32 - 1) ? 31 * 0x1p-24f : v);
        if (r % 8 == 5 && i == 9) v = 0;
        top = std::max(top, std::fabs(v));
        m.w[(static_cast<size_t>(r) * (k / 32) + b) * 32 + i] = bf16_as_half(v);
      }
      m.s[static_cast<size_t>(r) * (k / 32) + b] = r % 16 == 7 ? 0x1p-71f : std::exp2(std::ceil(std::log2(top / 448.0f)));
    }
  }
  return m;
}

struct Result {
  long numbers = 0, live = 0, records = 0, wrong = 0;
  bool refused = false;
  size_t bytes = 0;
};

static Result round_trip(const Shape& s, const std::vector<Matrix>& parts, bool by_k) {
  Result res;
  if (!shape_ok(s)) return res.refused = true, res;
  Sources from{};
  from.by_k = by_k;
  int end = 0;
  for (const Matrix& m : parts) {
    end += by_k ? m.k : m.n;
    from.part[from.count++] = {m.w.data(), m.s.empty() ? nullptr : m.s.data(), end};
  }
  std::vector<int> e(s.n);
  for (int r = 0; r < s.n; ++r) {
    const RowFactor f = row_factor(s, from, r);
    e[r] = f.e;
    res.refused |= f.refused;
  }
  // Count the records first, then pack, as the card does.
  std::vector<uint8_t> packed;
  for (int turn = 0; turn < 2; ++turn) {
    long next = 0;
    for (int t = 0; t < s.n / s.tile; ++t)
      for (int p = 0; p < splits(s); ++p)
        for (int slot = 0; slot < s.tile; ++slot) {
          const long first = next;
          const Path path = pack_path(
              s, from, t, p, slot, e[t * s.tile + slot_row(slot, s.tile)],
              [&](size_t at, const uint32_t* w, int count) {
                if (turn) std::memcpy(&packed.at(at), w, 4 * count), (void)packed.at(at + 4 * count - 1);
              },
              [&](int i, const uint32_t* w) {
                if (turn) std::memcpy(&packed.at(record_offset(s) + (first + i) * 32), w, 32);
              });
          next += path.records;
          res.refused |= path.refused;
          if (turn) {
            uint32_t h[2] = {path.header[0], path.header[1]};
            int below, above;
            tile_formats(s, t, below, above);
            if (below == 12) h[0] |= static_cast<uint32_t>(first) << 8;
            std::memcpy(&packed.at(header_offset(s) + header_index(s, t, p, slot) * 8), h, 8);
          }
        }
    if (res.refused) return res;
    res.records = next;
    if (!turn) packed.assign(packed_bytes(s, static_cast<unsigned>(next)), 0xAB);
  }
  res.bytes = packed.size();
  std::vector<int> seen(static_cast<size_t>(s.n) * s.k, 0);
  const int width = s.k / splits(s);
  for (int t = 0; t < s.n / s.tile; ++t)
    for (int p = 0; p < splits(s); ++p)
      for (int slot = 0; slot < s.tile; ++slot) {
        Reader r;
        r.open(s, packed.data(), t, p, slot);
        const int row = t * s.tile + slot_row(slot, s.tile);
        const double factor = r.factor();
        for (int i = 0; i < steps(s); ++i) {
          Raw raw;
          Word4 a, b;
          r.fetch(i, s.tile, raw);
          r.unpack(i, raw, a, b);
          const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
          for (int j = 0; j < 16; ++j) {
            const int k = p * width + i * 16 + j;
            ++seen[static_cast<size_t>(row) * s.k + k];
            // Whose weight is it, and in which format?
            int from_part = 0, lr = row, lk = k;
            int& along = by_k ? lk : lr;
            while (from_part < static_cast<int>(parts.size()) &&
                   along >= (by_k ? parts[from_part].k : parts[from_part].n))
              along -= by_k ? parts[from_part].k : parts[from_part].n, ++from_part;
            const int f = (row < s.split_n && k < s.split_k) ? s.format[0] : s.format[1];
            double want = 0;
            if (from_part < static_cast<int>(parts.size())) {
              const Matrix& m = parts[from_part];
              const size_t at = static_cast<size_t>(lr) * m.k + lk;
              want = half_value(m.w[at]);
              if (f == 8) want = maker(want, m.s[at / 32]);
            }
            const double got = half_value((w[j / 2] >> (16 * (j & 1))) & 0xFFFF) * factor;
            ++res.numbers;
            res.live += want != 0;
            if (!(got == want) && res.wrong++ < 2)
              std::printf("  row %d k %d format %d: %a, expected %a\n", row, k, f, got, want);
          }
        }
      }
  for (int c : seen) res.wrong += c != 1;
  return res;
}

static void check(const char* name, Shape s, const std::vector<Matrix>& parts, bool by_k, bool want_records) {
  const Result r = round_trip(s, parts, by_k);
  const bool ok = !r.refused && r.wrong == 0 && r.live > r.numbers / 2 && (!want_records || r.records > 0);
  std::printf("%-34s %5d x %-5d tile %-2d %2d|%-2d bits: %ld numbers, %ld not zero, %ld whole steps, %.2f bits a weight, "
              "%ld wrong%s%s\n",
              name, s.n, s.k, s.tile, s.format[0], s.format[1], r.numbers, r.live, r.records,
              r.bytes * 8.0 / (static_cast<double>(s.n) * s.k), r.wrong, r.refused ? ", REFUSED" : "", ok ? "" : "  FAIL");
  g_bad += !ok;
}
static void check_refused(const char* name, Shape s, const std::vector<Matrix>& parts, bool by_k) {
  const bool ok = round_trip(s, parts, by_k).refused;
  std::printf("%-34s %s\n", name, ok ? "refused, as it must be" : "NOT REFUSED  FAIL");
  g_bad += !ok;
}

static Matrix from_file(const std::string& path, int n, int k, bool scales) {
  Matrix m{n, k, {}, {}};
  m.w.resize(static_cast<size_t>(n) * k);
  if (scales) m.s.resize(m.w.size() / 32);
  auto read = [](const std::string& p, void* to, size_t bytes) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f || std::fread(to, 1, bytes, f) != bytes || std::fgetc(f) != EOF) {
      std::printf("%s is not there or not %zu bytes\n", p.c_str(), bytes);
      std::exit(2);
    }
    std::fclose(f);
  };
  read(path + ".fp16", m.w.data(), m.w.size() * 2);
  if (scales) read(path + ".scale", m.s.data(), m.s.size() * 4);
  return m;
}

int main(int argc, char** argv) {
  std::mt19937_64 rng(1226);
  // Every FP16 number survives the helpers.
  for (uint32_t h = 0; h < 65536; ++h) {
    if (((h >> 10) & 31) == 31) continue;
    bool lost = false;
    if (float_half(half_float(h), lost) != h || lost || static_cast<double>(half_float(h)) != half_value(h)) ++g_bad;
  }
  // One format, every tile, at the shapes of the model cut down in rows; K of 384 gives a path three steps, 6144 24.
  for (int tile : {8, 16, 32})
    for (int f : {16, 12, 8})
      for (int k : {tile == 32 ? 384 : (tile == 8 ? 512 : 256), 3072, 6144})
        if (!(tile == 32 && k == 6144 && f == 8))  // 24 scales a path are more than a header holds
          check("one format", {tile * 3, k, tile, tile * 3, k, {f, f}}, {drawn(tile * 3, k, rng)}, false, f == 12);
  // Router + down (12 or 16) above the shared expert's first matrix (8 or 16), and attention above the index.
  for (int f0 : {12, 16, 8})
    for (int f1 : {8, 16, 12})
      if (f0 != f1)
        check("two formats below each other", {64, 3072, 16, 32, 3072, {f0, f1}},
              {drawn(20, 3072, rng), drawn(12, 3072, rng), drawn(32, 3072, rng)}, false, f0 == 12 || f1 == 12);
  // Shared expert's second matrix (8) beside up (16), zeros to 1,280: five steps a path, so formats meet in one.
  check("two formats side by side", {48, 1280, 16, 48, 1024, {8, 16}}, {drawn(48, 1024, rng), drawn(48, 192, rng)}, true,
        false);
  {
    // Weights and scales the formats cannot hold must be refused, never bent.
    Matrix m = drawn(16, 3072, rng);
    m.s[5] *= 1.5f;
    check_refused("a scale that is no power of two", {16, 3072, 16, 16, 3072, {8, 8}}, {m}, false);
    m = drawn(16, 3072, rng);
    m.s[5] = std::ldexp(m.s[4], -20);
    check_refused("scales 2^20 apart in a row", {16, 3072, 16, 16, 3072, {8, 8}}, {m}, false);
    m = drawn(16, 3072, rng);
    m.w[100] = 0x7E00;
    check_refused("a weight that is no number", {16, 3072, 16, 16, 3072, {12, 12}}, {m}, false);
    m = drawn(16, 3072, rng);
    for (int i = 0; i < 192; i += 16) m.w[i] = 31;
    m.w[1] = bf16_as_half(0.5f);
    check_refused("more than four whole steps a path", {16, 3072, 16, 16, 3072, {12, 12}}, {m}, false);
    m = drawn(16, 3072, rng);
    std::fill(m.w.begin(), m.w.end(), uint16_t{0});  // so that nothing else refuses it
    m.w[1] = bf16_as_half(4.0f), m.w[2] = 1;
    check_refused("4 beside 2^-24, more than FP16 spans", {16, 3072, 16, 16, 3072, {12, 12}}, {m}, false);
    check_refused("more scales a path than a header", {32, 6144, 32, 32, 6144, {8, 8}}, {drawn(32, 6144, rng)}, false);
    check_refused("12 bits beside 8 in a path", {16, 1280, 16, 16, 1024, {8, 12}},
                  {drawn(16, 1024, rng), drawn(16, 192, rng)}, true);
  }
  if (argc > 1) {
    const std::string d = std::string(argv[1]) + "/";
    check("REAL state-space in, layer 0", {4640, 3072, 16, 4640, 3072, {12, 12}},
          {from_file(d + "layers.0.wqkv_gate", 4640, 3072, false)}, false, false);
    check("REAL state-space out, layer 0", {3072, 384, 32, 3072, 384, {12, 12}},
          {from_file(d + "layers.0.attention.wo", 3072, 384, false)}, false, false);
    check("REAL router + down + shared, 12", {2304, 3072, 16, 1280, 3072, {12, 8}},
          {from_file(d + "layers.12.down", 768, 3072, false), from_file(d + "layers.12.gate", 512, 3072, false),
           from_file(d + "layers.12.shared_experts.w1", 1024, 3072, true)},
          false, false);
    check("REAL shared 2 + up, layer 12", {3072, 1280, 16, 3072, 1024, {8, 16}},
          {from_file(d + "layers.12.shared_experts.w2", 3072, 1024, true),
           from_file(d + "layers.12.up", 3072, 192, false)},
          true, false);
    check("REAL dense layer 1, first", {3072, 3072, 16, 3072, 3072, {8, 8}},
          {from_file(d + "layers.1.ffn.w1", 3072, 3072, true)}, false, false);
    check("REAL head, first 8,192 rows", {8192, 3072, 32, 8192, 3072, {12, 12}},
          {from_file(d + "head8192", 8192, 3072, false)}, false, false);
  }
  std::puts(g_bad ? "FAIL" : "PASS");
  return g_bad != 0;
}
