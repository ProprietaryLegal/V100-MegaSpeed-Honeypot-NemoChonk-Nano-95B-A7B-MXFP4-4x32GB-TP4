// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Dense weights at 16, 12 or 8 bits for the packed kernels of up to 32 rows: how they lie in memory, how they are
// packed, and how a lane of the kernel reads them. Compiles for the card and for the processor, whose test
// (host_dense_packed.cpp) runs this same code.
//
// The order of the work is that of fp16_m8_packed.cu: a block owns `tile` rows of W, eight warps cut K into `splits`
// parts, and a lane reads 16 inputs of one row a step ("group"). Its path is (tile, split, slot). What a lane hands to
// the tensor cores are FP16 numbers whatever the format, so the sums are formed in the same order as at 16 bits.
//
// Every row is multiplied by a power of two, 2^-E, taken back in FP32 when the sums are done. That changes no bit of a
// sum: neither the FP16 weights nor the FP32 sums lose anything by it.
//   16 bits  FP16, 32 bytes a step.
//   12 bits  sign, four bits of exponent, seven of fraction: the FP16 number without its top exponent bit and its last
//            three bits, 24 bytes a step. The row's largest weight lies in [1, 2). A step that holds a number which does
//            not fit (its last three bits are not zero) is kept whole beside the matrix, as a record of 32 bytes, and
//            read from there. BF16 weights fit unless they are smaller than about 2^-14 of the row's largest.
//   8 bits   E4M3 codes with a power-of-two scale for 32 inputs, 16 bytes a step; the scales, four bits each relative
//            to the row's largest, lie in the header of the path.
// The numbers of a 12- or 8-bit word are laid so that few instructions open them.
//
// A matrix may have two formats: rows below `split_n` and the others, or inputs below `split_k` and the others.
//
//   [tile][group][head: 16 bytes a slot, then tail: 8 or 16 bytes a slot]   the weights
//   [tile][split][slot] 8 bytes                                            the headers
//   [record] 32 bytes                                                      the steps kept whole
// Header, word 0: bits 0 to 7 E + 128; bits 8 to 31 the path's first record (12 bits), or the scales of blocks 8 to 13
// (8 bits). Word 1: the steps that have a record, one byte each, 255 for none (12 bits); the scales of blocks 0 to 7.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

#include "mxfp8_round.h"

namespace onecat::sm70::dense_packed {

#define ONECAT_DP_HD ONECAT_MXFP8_HD

inline constexpr int kWarps = 8;
inline constexpr int kGroup = 16;       // inputs of a step
inline constexpr int kMaxRecords = 4;   // steps of a path that may be kept whole
inline constexpr int kMaxBlocks = 14;   // scales a header holds
inline constexpr int kRecordBytes = 32;
inline constexpr uint32_t kNoSteps = 0xFFFFFFFFu;

struct Word4 {
  uint32_t x, y, z, w;
};

struct Shape {
  int n, k, tile;
  int split_n, split_k;  // n and k if all is one format
  int format[2];         // below the split, and from it on
};

ONECAT_DP_HD int splits_per_warp(int tile) { return tile == 8 ? 4 : (tile == 16 ? 2 : 1); }
ONECAT_DP_HD int splits(const Shape& s) { return kWarps * splits_per_warp(s.tile); }
ONECAT_DP_HD int groups(const Shape& s) { return s.k / kGroup; }
ONECAT_DP_HD int steps(const Shape& s) { return groups(s) / splits(s); }
ONECAT_DP_HD int slot_bytes(int format) { return format * kGroup / 8; }

// The tile's row that a slot holds (fp16_m8_packed.cu, m8_slot_to_col).
ONECAT_DP_HD int slot_row(int slot, int tile) {
  if (tile == 32) return (slot & 3) | ((slot & 12) << 1) | ((slot & 16) >> 2);
  if (tile == 16) return (slot & 3) | ((slot & 4) << 1) | ((slot & 8) >> 1);
  return slot;
}

inline bool format_ok(int f) { return f == 16 || f == 12 || f == 8; }

inline bool shape_ok(const Shape& s) {
  if (s.n <= 0 || s.k <= 0 || (s.tile != 8 && s.tile != 16 && s.tile != 32)) return false;
  if (s.n % s.tile != 0 || s.k % (kGroup * splits(s)) != 0 || steps(s) > 254) return false;
  if (!format_ok(s.format[0]) || !format_ok(s.format[1])) return false;
  const bool by_n = s.split_n != s.n, by_k = s.split_k != s.k;
  if (by_n && by_k) return false;
  if (s.split_n <= 0 || s.split_n > s.n || s.split_n % s.tile != 0) return false;
  if (s.split_k <= 0 || s.split_k > s.k || s.split_k % 32 != 0) return false;
  // Steps of 8 and of 12 bits in one path would both need the header.
  if (by_k && (s.format[0] == 12 || s.format[1] == 12)) return false;
  const bool eight = s.format[0] == 8 || s.format[1] == 8;
  return !eight || steps(s) / 2 + 1 <= kMaxBlocks;
}

// The formats of a tile's inputs below and from `split_k` on.
ONECAT_DP_HD void tile_formats(const Shape& s, int t, int& below, int& above) {
  if (s.split_n != s.n) {
    below = above = (t * s.tile < s.split_n) ? s.format[0] : s.format[1];
  } else {
    below = s.format[0];
    above = s.split_k == s.k ? s.format[0] : s.format[1];
  }
}

ONECAT_DP_HD size_t tile_offset(const Shape& s, int t) {
  const int gk = s.split_k / kGroup, g = groups(s);
  if (s.split_n != s.n) {
    const int first = s.split_n / s.tile, below = t < first ? t : first;
    return static_cast<size_t>(g) * s.tile *
           (static_cast<size_t>(below) * slot_bytes(s.format[0]) +
            static_cast<size_t>(t - below) * slot_bytes(s.format[1]));
  }
  return static_cast<size_t>(t) * s.tile *
         (static_cast<size_t>(gk) * slot_bytes(s.format[0]) + static_cast<size_t>(g - gk) * slot_bytes(s.format[1]));
}
ONECAT_DP_HD size_t header_offset(const Shape& s) { return tile_offset(s, s.n / s.tile); }
ONECAT_DP_HD size_t header_index(const Shape& s, int t, int split, int slot) {
  return (static_cast<size_t>(t) * splits(s) + split) * s.tile + slot;
}
ONECAT_DP_HD size_t record_offset(const Shape& s) {
  return header_offset(s) + static_cast<size_t>(s.n) * splits(s) * 8;
}
ONECAT_DP_HD size_t packed_bytes(const Shape& s, unsigned int records) {
  return record_offset(s) + static_cast<size_t>(records) * kRecordBytes;
}

// ---- numbers -----------------------------------------------------------------

ONECAT_DP_HD float bits_float(uint32_t b) {
  float f;
  memcpy(&f, &b, 4);
  return f;
}
ONECAT_DP_HD uint32_t float_bits(float f) {
  uint32_t b;
  memcpy(&b, &f, 4);
  return b;
}
ONECAT_DP_HD float power_of_two(int e) { return bits_float(static_cast<uint32_t>(e + 127) << 23); }  // -126 to 127
ONECAT_DP_HD int exponent_of(float f) { return static_cast<int>((float_bits(f) >> 23) & 255u) - 127; }

ONECAT_DP_HD float half_float(uint32_t h) {
  const uint32_t e = (h >> 10) & 31u, m = h & 1023u, sign = (h & 0x8000u) << 16;
  if (e == 0) {
    const float v = static_cast<float>(m) * 0x1p-24f;
    return bits_float(float_bits(v) | sign);
  }
  return bits_float(sign | ((e == 31 ? 255u : e + 112u) << 23) | (m << 13));
}
// Sets `lost` if f is no FP16 number.
ONECAT_DP_HD uint32_t float_half(float f, bool& lost) {
  const uint32_t b = float_bits(f), sign = (b >> 16) & 0x8000u;
  const float a = fabsf(f);
  if (!(a < 65536.0f)) {
    lost = true;
    return sign | 0x7C00u;
  }
  if (a < 0x1p-14f) {
    const float scaled = a * 0x1p24f;
    const uint32_t m = static_cast<uint32_t>(scaled);
    lost |= static_cast<float>(m) != scaled;
    return sign | m;
  }
  lost |= (b & 0x1FFFu) != 0;
  return sign | (((b >> 13) & 0x3FFFFu) - (112u << 10));
}

// ---- 12 bits (Inkling 2's dense kernel, inkling2_dense/tile.cuh, Apache-2.0) ---

inline constexpr uint32_t kKept12 = 0xBFF8BFF8u;
inline constexpr uint32_t kLost12 = 0x40074007u;

// Four pairs of FP16 numbers in three words; the fourth pair lies in the bits the others leave free.
ONECAT_DP_HD void close12(const uint32_t* p, uint32_t& a, uint32_t& b, uint32_t& c) {
  const uint32_t d = p[3];
  a = p[0] | ((d >> 3) & 0x00070007u) | ((d << 1) & 0x40004000u);
  b = p[1] | ((d >> 6) & 0x00070007u) | ((d << 2) & 0x40004000u);
  c = p[2] | ((d >> 9) & 0x00070007u) | ((d >> 1) & 0x40004000u);
}
ONECAT_DP_HD void open12(uint32_t a, uint32_t b, uint32_t c, Word4& p) {
  p.x = a & kKept12, p.y = b & kKept12, p.z = c & kKept12;
  p.w = ((a << 3) & 0x00380038u) | ((b << 6) & 0x01C001C0u) | ((c << 9) & 0x0E000E00u) | ((a >> 1) & 0x20002000u) |
        ((b >> 2) & 0x10001000u) | ((c << 1) & 0x80008000u);
}

// ---- 8 bits ------------------------------------------------------------------

// An E4M3 code in the place of FP16's sign, exponent and first three bits of fraction is its number divided by 256.
// The first pair of a word lies there already, the second in the bits left free.
inline constexpr uint32_t kFirst8 = 0xBF80BF80u;

ONECAT_DP_HD uint32_t code_half(uint8_t c) { return ((c & 128u) << 8) | ((c & 127u) << 7); }
ONECAT_DP_HD uint32_t close8(const uint8_t* c) {
  const uint32_t p = code_half(c[0]) | (code_half(c[1]) << 16), q = code_half(c[2]) | (code_half(c[3]) << 16);
  return p | ((q >> 7) & 0x007F007Fu) | ((q >> 1) & 0x40004000u);
}
// FP16 2^(14 - scale), twice: the lane's numbers become code * 2^(6 - scale), all exact down to the smallest code.
ONECAT_DP_HD uint32_t scale_pair(uint32_t scale) { return (29u - scale) * 0x04000400u; }

ONECAT_DP_HD uint32_t times(uint32_t pair, uint32_t factor) {
#if defined(__CUDA_ARCH__)
  const half2 r = __hmul2(*reinterpret_cast<const half2*>(&pair), *reinterpret_cast<const half2*>(&factor));
  return *reinterpret_cast<const uint32_t*>(&r);
#else
  bool lost = false;
  const float f = half_float(factor & 0xFFFFu);
  const uint32_t lo = float_half(half_float(pair & 0xFFFFu) * f, lost);
  const uint32_t hi = float_half(half_float(pair >> 16) * f, lost);
  return lost ? 0x7E007E00u : (lo | (hi << 16));
#endif
}
ONECAT_DP_HD void open8(uint32_t w, uint32_t factor, uint32_t& p, uint32_t& q) {
  p = times(w & kFirst8, factor);
  q = times(((w & 0x007F007Fu) << 7) | ((w << 1) & 0x80008000u), factor);
}

// ---- packing -----------------------------------------------------------------

// Where the rows come from: up to six matrices below each other, or two beside each other (`by_k`) with zeros behind.
// FP16 in row order; `scale` is the maker's FP32 scale for 32 inputs, needed where the format is 8 bits.
struct Source {
  const uint16_t* weight;
  const float* scale;
  int end;  // first row (input) behind it
};
struct Sources {
  Source part[6];
  int count;
  bool by_k;
};

struct Cell {
  uint32_t half;
  float scale;  // 0 where there is none
};
ONECAT_DP_HD Cell cell(const Shape& s, const Sources& from, int row, int k) {
  const int at = from.by_k ? k : row;
  int i = 0, begin = 0;
  while (i < from.count && at >= from.part[i].end) begin = from.part[i++].end;
  if (i == from.count || from.part[i].weight == nullptr) return {0u, 0.0f};
  const Source& p = from.part[i];
  const int r = from.by_k ? row : row - begin, c = from.by_k ? k - begin : k;
  const int width = from.by_k ? p.end - begin : s.k;
  const size_t index = static_cast<size_t>(r) * width + c;
  return {p.weight[index], p.scale == nullptr ? 0.0f : p.scale[index / 32]};
}

struct RowFactor {
  int e;         // E
  bool refused;  // a weight or a scale the formats cannot hold
};
// The factor of a row.
ONECAT_DP_HD RowFactor row_factor(const Shape& s, const Sources& from, int row) {
  int below, above;
  tile_formats(s, row / s.tile, below, above);
  const int none = -1000;
  int e16 = none, e12 = none, e8 = none;
  bool refused = false;
  for (int k = 0; k < s.k; ++k) {
    const int f = k < s.split_k ? below : above;
    const Cell c = cell(s, from, row, k);
    const float a = fabsf(half_float(c.half));
    if (!(a <= 65504.0f)) refused = true;
    if (f == 8 && !mxfp8::scale_ok(c.scale)) refused = true;
    if (a == 0.0f || refused) continue;
    if (f == 8) {
      const int e = exponent_of(c.scale) - 6;
      e8 = e > e8 ? e : e8;
    } else {
      const int e = exponent_of(a);
      int& top = f == 12 ? e12 : e16;
      top = e > top ? e : top;
    }
  }
  // 16 bits alone stay as they are. Beside 8 bits they take that factor, or a larger one if they would grow past FP16.
  int e = 0;
  if (e12 != none) e = e12;
  if (below == 8 || above == 8) {
    e = e8 != none ? e8 : (e16 != none ? e16 : 0);
    if (e16 != none && e16 - 14 > e) e = e16 - 14;
  }
  if (e < -120 || e > 100) refused = true, e = 0;
  return {e, refused};
}

struct Path {
  uint32_t header[2];
  int records;
  bool refused;
};

// Packs one path. `put(offset, words, count)` writes 32-bit words at a byte offset of the packed matrix;
// `record(i, words)` keeps the path's i-th whole step; the caller sets the header's record index itself.
template <class Put, class Record>
ONECAT_DP_HD Path pack_path(const Shape& s, const Sources& from, int t, int split, int slot, int e, Put put,
                            Record record) {
  Path path{{static_cast<uint32_t>(e + 128), kNoSteps}, 0, false};
  int below, above;
  tile_formats(s, t, below, above);
  const bool scales = below == 8 || above == 8;
  if (scales) path.header[1] = 0;
  const int row = t * s.tile + slot_row(slot, s.tile);
  const int count = steps(s), begin = split * count, gk = s.split_k / kGroup;
  const size_t base = tile_offset(s, t);
  const float up = power_of_two(-e);
  for (int i = 0; i < count; ++i) {
    const int g = begin + i, f = g < gk ? below : above;
    const size_t group =
        base + static_cast<size_t>(s.tile) *
                   (g < gk ? static_cast<size_t>(g) * slot_bytes(below)
                           : static_cast<size_t>(gk) * slot_bytes(below) + static_cast<size_t>(g - gk) * slot_bytes(above));
    if (f == 8) {
      uint8_t code[16];
      float scale = 0.0f;
      bool any = false;
      for (int j = 0; j < kGroup; ++j) {
        const Cell c = cell(s, from, row, g * kGroup + j);
        scale = c.scale;
        code[j] = mxfp8::round_weight(half_float(c.half), c.scale).code;
        any |= (code[j] & 127) != 0;
      }
      uint32_t words[4];
      for (int j = 0; j < 4; ++j) words[j] = close8(code + 4 * j);
      put(group + static_cast<size_t>(slot) * 16, words, 4);
      if (any) {
        const int down = e + 6 - exponent_of(scale), block = (g >> 1) - (begin >> 1);
        path.refused |= down < 0 || down > 15;
        const uint32_t v = static_cast<uint32_t>(down & 15);
        // The block's two steps give the same four bits.
        if (block < 8) {
          path.header[1] = (path.header[1] & ~(15u << (4 * block))) | (v << (4 * block));
        } else {
          path.header[0] = (path.header[0] & ~(15u << (4 * block - 24))) | (v << (4 * block - 24));
        }
      }
      continue;
    }
    uint32_t pair[8];
    bool lost = false, whole = false;
    for (int j = 0; j < 8; ++j) {
      const uint32_t lo = float_half(half_float(cell(s, from, row, g * kGroup + 2 * j).half) * up, lost);
      const uint32_t hi = float_half(half_float(cell(s, from, row, g * kGroup + 2 * j + 1).half) * up, lost);
      pair[j] = lo | (hi << 16);
      whole |= (pair[j] & kLost12) != 0;
    }
    path.refused |= lost;
    if (f == 16) {
      put(group + static_cast<size_t>(slot) * 16, pair, 4);
      put(group + static_cast<size_t>(s.tile) * 16 + static_cast<size_t>(slot) * 16, pair + 4, 4);
      continue;
    }
    if (whole) {
      if (path.records == kMaxRecords) {
        path.refused = true;
        return path;
      }
      path.header[1] = (path.header[1] & ~(255u << (8 * path.records))) | (static_cast<uint32_t>(i) << (8 * path.records));
      record(path.records++, pair);
      for (uint32_t& p : pair) p &= kKept12;  // never read
    }
    uint32_t w[6];
    close12(pair, w[0], w[1], w[2]);
    close12(pair + 4, w[3], w[4], w[5]);
    put(group + static_cast<size_t>(slot) * 16, w, 4);
    put(group + static_cast<size_t>(s.tile) * 16 + static_cast<size_t>(slot) * 8, w + 4, 2);
  }
  return path;
}

// ---- reading -----------------------------------------------------------------

ONECAT_DP_HD Word4 load16(const uint8_t* p) {
#if defined(__CUDA_ARCH__)
  const uint4 v = __ldcs(reinterpret_cast<const uint4*>(p));
  return {v.x, v.y, v.z, v.w};
#else
  Word4 v;
  memcpy(&v, p, 16);
  return v;
#endif
}
ONECAT_DP_HD void load8(const uint8_t* p, uint32_t& x, uint32_t& y) {
#if defined(__CUDA_ARCH__)
  const uint2 v = __ldcs(reinterpret_cast<const uint2*>(p));
  x = v.x, y = v.y;
#else
  memcpy(&x, p, 4);
  memcpy(&y, p + 4, 4);
#endif
}

// A step as it comes from memory.
struct Raw {
  Word4 head, tail;
  int format;
};

// Few registers: the kernel wants room for more blocks on a multiprocessor.
struct Reader {
  const uint8_t* at;  // the lane's next step
  const uint8_t* record;
  uint32_t header[2];
  int low_steps;  // steps of the path below split_k
  int formats;    // of those steps, of the others (<< 8), and whether the path begins in the middle of 32 inputs (<< 16)
  int tail_from;  // from a step to its tail at 12 bits

  ONECAT_DP_HD void open(const Shape& s, const uint8_t* packed, int t, int split, int slot) {
    int below, above;
    tile_formats(s, t, below, above);
    const int begin = split * steps(s), gk = s.split_k / kGroup;
    low_steps = gk - begin;
    formats = below | (above << 8) | ((begin & 1) << 16);
    at = packed + tile_offset(s, t) + static_cast<size_t>(slot) * 16 +
         static_cast<size_t>(s.tile * (begin < gk ? begin * slot_bytes(below)
                                                  : gk * slot_bytes(below) + (begin - gk) * slot_bytes(above)));
    tail_from = s.tile * 16 - slot * 8;
    load8(packed + header_offset(s) + header_index(s, t, split, slot) * 8, header[0], header[1]);
    record = packed + record_offset(s);
    if (below == 12) record += static_cast<size_t>(header[0] >> 8) * kRecordBytes;
  }
  ONECAT_DP_HD float factor() const { return power_of_two(static_cast<int>(header[0] & 255u) - 128); }

  // Step i must be fetched in order, each once. `tile` is s.tile.
  ONECAT_DP_HD void fetch(int i, int tile, Raw& r) {
    const int f = (i < low_steps ? formats : formats >> 8) & 255;
    const uint8_t* p = at;
    at += tile * slot_bytes(f);
    r.format = f;
    r.tail = {0u, 0u, 0u, 0u};
    if (f == 12 && (header[1] & 255u) == static_cast<uint32_t>(i)) {
      header[1] = (header[1] >> 8) | 0xFF000000u;
      p = record;
      record += kRecordBytes;
      r.format = 16;
      r.head = load16(p);
      r.tail = load16(p + 16);
      return;
    }
    r.head = load16(p);
    if (f == 12) load8(p + tail_from, r.tail.x, r.tail.y);
    if (f == 16) r.tail = load16(p + tile * 16);
  }
  // The step's sixteen FP16 numbers in order, two a word.
  ONECAT_DP_HD void unpack(int i, const Raw& r, Word4& a, Word4& b) const {
    if (r.format == 12) {
      open12(r.head.x, r.head.y, r.head.z, a);
      open12(r.head.w, r.tail.x, r.tail.y, b);
    } else if (r.format == 8) {
      const int block = (i + (formats >> 16)) >> 1;
      const uint32_t nibbles = block < 8 ? header[1] >> (4 * block) : header[0] >> (4 * block - 24);
      const uint32_t f = scale_pair(nibbles & 15u);
      open8(r.head.x, f, a.x, a.y);
      open8(r.head.y, f, a.z, a.w);
      open8(r.head.z, f, b.x, b.y);
      open8(r.head.w, f, b.z, b.w);
    } else {
      a = r.head;
      b = r.tail;
    }
  }
};

}  // namespace onecat::sm70::dense_packed
