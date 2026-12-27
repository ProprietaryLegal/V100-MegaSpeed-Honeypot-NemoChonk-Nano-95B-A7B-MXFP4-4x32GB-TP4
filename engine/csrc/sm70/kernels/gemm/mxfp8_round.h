// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// MXFP8 (E4M3 codes, one scale for 32 inputs of a row): the rounding of the checkpoint's maker, who stores such a
// matrix in BF16 beside its `qscale_weight` and rounds it when the model is loaded: divide by the scale, stay inside
// +-448, take the nearest E4M3 number, ties to the even code. Compiles for the card and for the processor.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define ONECAT_MXFP8_HD __host__ __device__ inline
#else
#define ONECAT_MXFP8_HD inline
#endif

namespace onecat::sm70::mxfp8 {

inline constexpr int kBlockK = 32;          // inputs of a row that share a scale
inline constexpr float kLargest = 448.0f;   // code 0x7E
inline constexpr float kSmallestNormal = 0.015625f;  // 2^-6, code 0x08

// The magnitude code (bits 0 to 6) of a >= 0.
ONECAT_MXFP8_HD uint8_t e4m3_code(float a) {
  if (a != a) return 0x7F;
  if (a >= kLargest) return 0x7E;
  // Below 2^-6 the numbers lie 2^-9 apart; 8 steps are the first normal number, code 8.
  if (a < kSmallestNormal) return static_cast<uint8_t>(rintf(a * 512.0f));
  uint32_t bits;
  memcpy(&bits, &a, sizeof(bits));
  // Keep three bits of the fraction. Adding half a step less one, plus the last kept bit, rounds ties to even; a carry
  // moves on into the exponent by itself.
  bits += 0x0007FFFFu + ((bits >> 20) & 1u);
  return static_cast<uint8_t>((bits >> 20) - (120u << 3));  // 120 = 127 - 7
}

// The number a magnitude code stands for.
ONECAT_MXFP8_HD float e4m3_value(uint8_t code) {
  const uint32_t c = code & 0x7Fu;
  if (c < 8u) return static_cast<float>(c) * 0.001953125f;  // 2^-9
  const uint32_t bits = (c + (120u << 3)) << 20;
  float v;
  memcpy(&v, &bits, sizeof(v));
  return v;
}

struct Rounded {
  uint8_t code;  // with the sign in bit 7
  float value;   // code's number times the scale
};

// `scale` is a power of two (the loader checks that), so the division is exact.
ONECAT_MXFP8_HD Rounded round_weight(float w, float scale) {
  const uint8_t c = e4m3_code(fabsf(w) / scale);
  const bool minus = w < 0.0f;
  const float v = e4m3_value(c) * scale;
  return {static_cast<uint8_t>(c | (minus ? 0x80u : 0u)), minus ? -v : v};
}

// A scale the format allows: a finite power of two above zero.
ONECAT_MXFP8_HD bool scale_ok(float s) {
  uint32_t bits;
  memcpy(&bits, &s, sizeof(bits));
  return (bits & 0x807FFFFFu) == 0u && bits != 0u && bits != 0x7F800000u;
}

}  // namespace onecat::sm70::mxfp8
