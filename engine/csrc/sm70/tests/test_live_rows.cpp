// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Host test for the same prefix rule used by the captured GPU round.
#include "kernels/spec_decode/live_rows.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
  int checks = 0;
  // A vocabulary split four ways. Every word in a shard has the same score
  // except the chosen word. Compute its probability independently in FP64.
  for (int k = 1; k <= 3; ++k) {
    for (int owner = 0; owner < 4; ++owner) {
      for (int mask = 0; mask < (1 << k); ++mask) {
        std::vector<float> pairs(4 * k * 2);
        std::vector<int> drafts(k), verify(k + 1);
        int want = k;
        for (int j = 0; j < k; ++j) {
          drafts[j] = verify[j] = owner * 65536 + j;
          double mass = 0;
          const double score = mask & (1 << j) ? 8 : 12;
          for (int r = 0; r < 4; ++r) {
            double local = (65536 - (r == owner)) * std::exp(0.25 * r);
            if (r == owner) local += std::exp(score);
            mass += local;
            pairs[2 * (r * k + j)] = std::log(local);
            pairs[2 * (r * k + j) + 1] = r == owner ? score : -INFINITY;
          }
          if (std::exp(score) / mass < 0.04) want = std::min(want, j);
        }
        for (bool observe : {true, false}) {
          auto out = drafts;
          int count = live::decide(pairs.data(), out.data(), k, 0.04f, observe);
          int accepted = 0;
          while (accepted < k && out[accepted] == verify[accepted]) ++accepted;
          if (accepted != (observe ? k : want) || count != k - want) {
            std::fprintf(stderr, "bad verdict k=%d mask=%d owner=%d accepted=%d drops=%d\n",
                         k, mask, owner, accepted, count);
            return 1;
          }
          for (int j = 0; j < k; ++j) {
            int expected = observe || j < want ? drafts[j] : ~drafts[j];
            if (out[j] != expected) return 2;
          }
          ++checks;
        }
      }
    }
  }
  for (int n : {1, 2, 3, 4}) {
    for (int cut = 0; cut < n; ++cut) {
      if (live::plan_rows(n, cut) != n - cut) return 3;
    }
  }
  // Equality keeps a row. Test both sides of each legal endpoint, too.
  for (float t : {0.03f, 0.04f, 0.05f}) {
    if (live::doubt(t, t) || !live::doubt(std::nextafter(t, 0.f), t) ||
        live::doubt(std::nextafter(t, 1.f), t)) return 4;
  }
  std::printf("PASS %d forced matches, 10 prefix shapes and 9 threshold cases\n", checks);
}
