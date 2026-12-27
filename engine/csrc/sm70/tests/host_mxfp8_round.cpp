// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Processor test of mxfp8_round.h. g++ -O2 -std=c++20 -I csrc/sm70 csrc/sm70/tests/host_mxfp8_round.cpp && ./a.out
// The expected number comes from a search over all 127 E4M3 magnitudes in double precision, written from the OCP format
// description (bias 7, no infinity, 0x7F is NaN), not from the code under test.
#include "kernels/gemm/mxfp8_round.h"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

using namespace onecat::sm70::mxfp8;

static double table(int c) {
  const int e = c >> 3, m = c & 7;
  return e == 0 ? std::ldexp(m, -9) : std::ldexp(8 + m, e - 10);
}
static int nearest(double a) {
  int best = 0;
  for (int c = 1; c < 127; ++c) {
    const double d = std::fabs(table(c) - a), b = std::fabs(table(best) - a);
    if (d < b || (d == b && (c & 1) == 0)) best = c;
  }
  return best;
}

int main() {
  long seen = 0, bad = 0, ties = 0, changed = 0;
  auto one = [&](float w, float s) {
    const double a = std::fabs(static_cast<double>(w)) / s;
    const int c = nearest(a);
    const double v = (w < 0 ? -1.0 : 1.0) * table(c) * s;
    const Rounded r = round_weight(w, s);
    ++seen;
    changed += v != static_cast<double>(w);
    if (c > 0 && c < 126 && (a == (table(c) + table(c - 1)) / 2 || a == (table(c) + table(c + 1)) / 2)) ++ties;
    if ((r.code & 0x7F) != c || static_cast<double>(r.value) != v || ((r.code >> 7) != 0) != (w < 0)) {
      if (bad++ < 5) std::printf("w %a scale %a: code %02x value %a, expected %02x %a\n", w, s, r.code, r.value, c, v);
    }
  };
  // Every finite BF16 number near the format's range, at every scale of the checkpoint's live rows and three beyond.
  for (int k = -18; k <= -3; ++k) {
    const float s = std::ldexp(1.0f, k);
    for (uint32_t hi = 0; hi < 0x7F80u; ++hi) {
      uint32_t bits = hi << 16;
      float w;
      std::memcpy(&w, &bits, 4);
      const double a = w / s;
      if (a > 1000.0 || (a < 1e-5 && a != 0)) continue;
      one(w, s);
      one(-w, s);
    }
  }
  // Ties and their neighbours, exactly.
  for (int c = 0; c < 126; ++c) {
    const float mid = static_cast<float>((table(c) + table(c + 1)) / 2);
    for (float a : {std::nextafterf(mid, 0.0f), mid, std::nextafterf(mid, 1e9f)}) one(a * 0x1p-12f, 0x1p-12f);
  }
  one(0.0f, 0x1p-71f);  // a dead row
  bool scales = scale_ok(0x1p-71f) && scale_ok(0x1p-6f) && !scale_ok(0.0f) && !scale_ok(3.0f) && !scale_ok(-1.0f) &&
                !scale_ok(INFINITY) && !scale_ok(NAN);
  std::printf("%ld weights, %ld on a tie, %ld moved by the rounding, %ld wrong, scales %s\n", seen, ties, changed, bad,
              scales ? "ok" : "WRONG");
  if (bad || !scales || seen < 100000 || ties < 250 || changed < seen / 4) return std::puts("FAIL"), 1;
  return std::puts("PASS"), 0;
}
