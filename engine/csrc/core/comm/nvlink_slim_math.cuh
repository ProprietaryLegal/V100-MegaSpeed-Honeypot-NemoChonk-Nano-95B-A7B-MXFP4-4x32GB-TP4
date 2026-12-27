// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// The arithmetic of nvlink_slim_push.cuh that differs in form from today's programs and must not differ in value.
// Host and device, so that test_slim_push proves it on the processor for every input.
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace onecat::comm {

// 0x8000 in some half of the result if a half of `w` is the empty word 0x7F7F; zero if none is.
__host__ __device__ inline uint32_t slim_any_empty(uint32_t w) {
  const uint32_t x = w ^ 0x7F7F7F7Fu;
  return (x - 0x00010001u) & ~x & 0x80008000u;
}

// 0x7F7F -> 0x7E00 in each half of its own, every other half as it is (`push_escape_u32`).
__host__ __device__ inline uint32_t slim_escape(uint32_t w) {
  const uint32_t x = w ^ 0x7F7F7F7Fu;
  const uint32_t hit = ~(((x & 0x7FFF7FFFu) + 0x7FFF7FFFu) | x) & 0x80008000u;
  return w ^ ((hit >> 15) * 0x017Fu);
}

// sum / h, correctly rounded, for h a whole number up to 6144, per_h = 1.0f / h, and a sum of FP16 squares
// (zero, 2^-48 to 2^44, infinity or NaN).
__host__ __device__ inline float slim_mean(float sum, float h, float per_h) {
  const float q = sum * per_h;
  const float better = fmaf(fmaf(-h, q, sum), per_h, q);
  return q <= 3.0e38f ? better : q;
}

}  // namespace onecat::comm
