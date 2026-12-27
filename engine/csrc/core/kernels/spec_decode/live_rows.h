// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define LIVE_INLINE __host__ __device__ __forceinline__
#else
#define LIVE_INLINE inline
#endif

namespace live {
// Invalid plans fail closed on the work side: never omit the anchor.
LIVE_INLINE int plan_rows(int rows, int dropped) {
  return dropped >= 0 && dropped < rows ? rows - dropped : rows;
}

LIVE_INLINE bool doubt(float p, float threshold) { return p < threshold; }

// Each shard contributes (log normalizer, score of the chosen ID or -inf).
// Sum in physical rank order everywhere. No local threshold decisions.
// Only the match buffer is marked, never an input to an embedding or KV op.
LIVE_INLINE int decide(const float* pairs, int32_t* drafts, int k, float threshold,
                       bool observe) {
  for (int i = 0; i < k; ++i) {
    float best = -INFINITY, chosen = -INFINITY;
    for (int r = 0; r < 4; ++r) {
      const float* p = pairs + 2 * (r*k+i);
      best = fmaxf(best, p[0]);
      chosen = fmaxf(chosen, p[1]);
    }
    float sum = 0;
    for (int r = 0; r < 4; ++r) sum += expf(pairs[2*(r*k+i)] - best);
    if (doubt(expf(chosen - best) / sum, threshold)) {
      if (!observe) {
        for (int j = i; j < k; ++j) drafts[j] = ~drafts[j];
      }
      return k - i;
    }
  }
  return 0;
}
} // namespace live
#undef LIVE_INLINE
