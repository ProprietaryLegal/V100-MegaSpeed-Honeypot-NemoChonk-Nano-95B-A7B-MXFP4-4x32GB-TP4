// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Multiply of 1 to 32 rows by dense weights packed at 16, 12 or 8 bits (dense_packed.h), and the packing.
//
// The sums are those of the FP16 kernels that serve these shapes (fp16_m8_packed.cu to 8 rows, fp16_m16_packed.cuh to
// 16, fp16_m32_packed.cuh to 32), product for product in the same order: with 16 or 12 bits the results are the same
// bytes, with 8 bits they are what those kernels give on weights rounded beforehand. One program a tile size and row
// range serves every format and every fused form (two inputs beside or below each other, up to five outputs, FP32
// outputs, clamped squared ReLU), so that a layer's launches share it in the instruction cache.
#include "dense_packed.h"

#include "fp16_gemm_common.cuh"
#include "fp8_gemm_common.cuh"

namespace {

using namespace onecat::sm70::dense_packed;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::fp8_detail::SplitOutPod;

// fp16_m16_packed.cuh
__device__ __forceinline__ float m8_clamped_relu2(float x, float lim) {
  const float xf = __half2float(__float2half_rn(x));
  if (isnan(xf)) return xf;
  if (xf <= 0.0f) return 0.0f;
  const float c = (lim > 0.0f) ? (lim * tanhf(xf / lim)) : xf;
  if (isnan(c)) return c;
  const float r = fmaxf(0.0f, __half2float(__float2half_rn(c)));
  return r * r;
}

struct Call {
  const uint8_t* packed;
  const half* a;   // [m, k0] or [m, k]
  const half* a1;  // the second input: [m, k1] beside the first, or [m, k] for the rows from a1_from_n on
  SplitOutPod out;
  int m, a_stride, a1_stride;
  int a1_from_n;      // n if there is none
  int k0, k1;         // k and 0 if the inputs do not lie beside each other
  float clamp;        // > 0 clamped squared ReLU, < 0 squared ReLU, 0 none
  int clamp_from_n;   // rows of W it applies to
  int fp32_mask;      // outputs written in FP32
};

template <int Tile, int RowGroups>
__global__ __launch_bounds__(kWarps * 32, RowGroups == 4 ? 3 : 4)
void dense_packed_kernel(const Shape s, const Call c) {
  constexpr int kPerWarp = Tile == 8 ? 4 : (Tile == 16 ? 2 : 1);
  constexpr int kSplits = kWarps * kPerWarp;
  constexpr int kPhaseGroups = RowGroups == 1 ? 1 : 2;
  constexpr int kPhaseRows = 8 * kPhaseGroups;
  // One group of rows adds its even and odd pairs of products apart (fp16_m8_packed.cu); the wider forms do not.
  constexpr int kSums = RowGroups == 1 ? 2 : RowGroups;
  __shared__ float partials[kSplits][kPhaseRows * Tile];
  __shared__ float factors[Tile];

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int quad = (lane >> 2) & 3;
  const int split = warp * kPerWarp + (Tile == 8 ? quad : (Tile == 16 ? (quad >> 1) : 0));
  const int slot = Tile == 8 ? ((lane & 3) | ((lane & 16) >> 2)) : (Tile == 16 ? ((lane & 7) | ((lane & 16) >> 1)) : lane);
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int t = static_cast<int>(blockIdx.x);
  const int count = (s.k >> 4) / kSplits;
  const int begin = split * count;

  Reader reader;
  reader.open(s, c.packed, t, split, slot);

  const bool second = t * Tile >= c.a1_from_n;
  const half* base = second ? c.a1 : c.a;
  const int stride = second ? c.a1_stride : c.a_stride;
  const int g0 = c.k0 >> 4, g01 = (c.k0 + c.k1) >> 4;
  auto load_input = [&](int r, int g, uint4& lo, uint4& hi) {
    lo = hi = make_uint4(0u, 0u, 0u, 0u);
    if (r >= c.m || g >= g01) return;
    const half* p = g < g0 ? base + static_cast<size_t>(r) * stride + g * 16
                           : c.a1 + static_cast<size_t>(r) * c.a1_stride + (g - g0) * 16;
    lo = __ldg(reinterpret_cast<const uint4*>(p));
    hi = __ldg(reinterpret_cast<const uint4*>(p + 8));
  };

  float acc[kSums][8];
#pragma unroll
  for (int j = 0; j < kSums; ++j) {
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[j][i] = 0.0f;
  }

  Raw now;
  uint4 lo, hi;
#pragma unroll 1
  for (int i = 0; i < count; ++i) {
    reader.fetch(i, Tile, now);
    if constexpr (RowGroups == 1) load_input(row, begin + i, lo, hi);
    Word4 w0, w1;
    reader.unpack(i, now, w0, w1);
    if constexpr (RowGroups == 1) {
      FP16_MMA_8N8K4(acc[0], lo.x, lo.y, w0.x, w0.y);
      FP16_MMA_8N8K4(acc[1], lo.z, lo.w, w0.z, w0.w);
      FP16_MMA_8N8K4(acc[0], hi.x, hi.y, w1.x, w1.y);
      FP16_MMA_8N8K4(acc[1], hi.z, hi.w, w1.z, w1.w);
    } else {
#pragma unroll
      for (int g = 0; g < RowGroups; ++g) {
        load_input(8 * g + row, begin + i, lo, hi);
        FP16_MMA_8N8K4(acc[g], lo.x, lo.y, w0.x, w0.y);
        FP16_MMA_8N8K4(acc[g], lo.z, lo.w, w0.z, w0.w);
        FP16_MMA_8N8K4(acc[g], hi.x, hi.y, w1.x, w1.y);
        FP16_MMA_8N8K4(acc[g], hi.z, hi.w, w1.z, w1.w);
      }
    }
  }

  if (split == 0) factors[slot_row(slot, Tile)] = reader.factor();
  const int tile_quad = Tile == 8 ? 0 : (Tile == 16 ? (quad & 1) : quad);
#pragma unroll 1
  for (int phase = 0; phase * kPhaseGroups < RowGroups; ++phase) {
    const int first = phase * kPhaseRows;
    const int rows = min(kPhaseRows, c.m - first);
    if (rows <= 0) break;
    if (phase > 0) __syncthreads();
#pragma unroll
    for (int g = 0; g < kPhaseGroups; ++g) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int out_row = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1) + 8 * g;
        const int out_col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        float v;
        if constexpr (RowGroups == 1) {
          v = acc[0][i] + acc[1][i];
        } else if constexpr (RowGroups == 2) {
          v = acc[g][i];
        } else {
          v = phase == 0 ? acc[g][i] : acc[g + 2][i];
        }
        partials[split][out_row * Tile + tile_quad * 8 + out_col] = v;
      }
    }
    __syncthreads();
#pragma unroll 1
    for (int e = static_cast<int>(threadIdx.x); e < rows * Tile; e += static_cast<int>(blockDim.x)) {
      float v = 0.0f;
#pragma unroll
      for (int p = 0; p < kSplits; ++p) v += partials[p][e];
      const int out_row = first + e / Tile, col = e % Tile, w_row = t * Tile + col;
      v *= factors[col];
      void* to = c.out.o4;
      int width = c.out.n4, from = c.out.e3, which = 4;
      if (w_row < c.out.e0) {
        to = c.out.o0, width = c.out.n0, from = 0, which = 0;
      } else if (w_row < c.out.e1) {
        to = c.out.o1, width = c.out.n1, from = c.out.e0, which = 1;
      } else if (w_row < c.out.e2) {
        to = c.out.o2, width = c.out.n2, from = c.out.e1, which = 2;
      } else if (w_row < c.out.e3) {
        to = c.out.o3, width = c.out.n3, from = c.out.e2, which = 3;
      }
      const size_t at = static_cast<size_t>(out_row) * width + (w_row - from);
      if ((c.fp32_mask >> which) & 1) {
        static_cast<float*>(to)[at] = v;
      } else {
        if (c.clamp != 0.0f && w_row >= c.clamp_from_n) v = m8_clamped_relu2(v, c.clamp);
        static_cast<half*>(to)[at] = __float2half_rn(v);
      }
    }
  }
}

// ---- packing -----------------------------------------------------------------

__global__ __launch_bounds__(128) void dense_packed_rows_kernel(const Shape s, const Sources from, int* __restrict__ rows,
                                                                unsigned int* __restrict__ totals) {
  const int r = static_cast<int>(blockIdx.x) * 128 + threadIdx.x;
  if (r >= s.n) return;
  const RowFactor f = row_factor(s, from, r);
  rows[r] = f.e;
  if (f.refused) atomicAdd(totals + 1, 1u);
}

// Without `packed` it only counts. Records are handed out in the order the paths ask for them; what a path reads does
// not depend on that order.
__global__ __launch_bounds__(128) void dense_packed_paths_kernel(const Shape s, const Sources from,
                                                                 const int* __restrict__ rows,
                                                                 unsigned int* __restrict__ totals, uint8_t* packed,
                                                                 unsigned int capacity) {
  const long long at = static_cast<long long>(blockIdx.x) * 128 + threadIdx.x;
  if (at >= static_cast<long long>(s.n) * splits(s)) return;
  const int slot = static_cast<int>(at % s.tile), split = static_cast<int>(at / s.tile % splits(s)),
            t = static_cast<int>(at / s.tile / splits(s));
  const int e = rows[t * s.tile + slot_row(slot, s.tile)];
  uint32_t first = 0;
  const Path path = pack_path(
      s, from, t, split, slot, e,
      [&](size_t to, const uint32_t* w, int n) {
        if (packed == nullptr) return;
        for (int i = 0; i < n; ++i) reinterpret_cast<uint32_t*>(packed + to)[i] = w[i];
      },
      [&](int i, const uint32_t* w) {
        if (packed == nullptr) return;
        // A path's records follow each other: it takes room for as many as it may have with its first one.
        if (i == 0) first = atomicAdd(totals, static_cast<unsigned int>(kMaxRecords));
        if (first + i >= capacity) return;
        uint32_t* to = reinterpret_cast<uint32_t*>(packed + record_offset(s) + static_cast<size_t>(first + i) * kRecordBytes);
        for (int j = 0; j < 8; ++j) to[j] = w[j];
      });
  if (path.refused) atomicAdd(totals + 1, 1u);
  if (packed == nullptr) {
    if (path.records > 0) atomicAdd(totals, static_cast<unsigned int>(kMaxRecords));
    return;
  }
  int below, above;
  tile_formats(s, t, below, above);
  uint32_t* header = reinterpret_cast<uint32_t*>(packed + header_offset(s)) + 2 * header_index(s, t, split, slot);
  header[0] = path.header[0] | (below == 12 ? first << 8 : 0u);
  header[1] = path.header[1];
}

bool read_spec(const OnecatDensePackedSpec* d, Shape& s) {
  if (d == nullptr) return false;
  s = {d->n, d->k, d->tile, d->split_n, d->split_k, {d->format0, d->format1}};
  return shape_ok(s);
}

bool read_sources(const OnecatDensePackedSpec* d, const Shape& s, Sources& from) {
  if (d->weights == nullptr || d->counts == nullptr || d->num_srcs <= 0 || d->num_srcs > 6 ||
      (d->by_k && d->num_srcs > 2)) {
    return false;
  }
  from = {};
  from.count = d->num_srcs;
  from.by_k = d->by_k != 0;
  int end = 0;
  for (int i = 0; i < d->num_srcs; ++i) {
    if (d->counts[i] <= 0 || (d->counts[i] % 32 != 0 && from.by_k)) return false;
    const int begin = end;
    end += d->counts[i];
    // Eight bits need the maker's scales. (A source of nothing but zeros has none, and no eight bits.)
    const bool eight = from.by_k ? s.format[begin >= s.split_k ? 1 : 0] == 8
                                 : (s.split_k == s.k && s.format[begin >= s.split_n ? 1 : 0] == 8);
    const float* scale = d->scales == nullptr ? nullptr : static_cast<const float*>(d->scales[i]);
    if (d->weights[i] == nullptr || (eight && scale == nullptr)) return false;
    from.part[i] = {static_cast<const uint16_t*>(d->weights[i]), scale, end};
  }
  return from.by_k ? end <= s.k && s.split_n == s.n : end == s.n;
}

OnecatStatus bad_args(const char* who) {
  onecat::detail::set_last_error(who);
  return ONECAT_ERR_INVALID_ARG;
}

unsigned int path_blocks(const Shape& s) {
  return static_cast<unsigned int>((static_cast<long long>(s.n) * splits(s) + 127) / 128);
}

}  // namespace

extern "C" OnecatStatus onecat_dense_packed_measure(const OnecatDensePackedSpec* spec, void* row_factors_i32,
                                                    void* totals_u32, OnecatStream stream) {
  Shape s;
  Sources from;
  if (!read_spec(spec, s) || !read_sources(spec, s, from) || row_factors_i32 == nullptr || totals_u32 == nullptr) {
    return bad_args("onecat_dense_packed_measure: invalid args");
  }
  onecat::detail::ScopedDevice dev(onecat::detail::unwrap_stream_device(stream));
  if (dev.err != cudaSuccess) return onecat::detail::check_cuda(dev.err, "onecat_dense_packed_measure");
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  auto* rows = static_cast<int*>(row_factors_i32);
  auto* totals = static_cast<unsigned int*>(totals_u32);
  if (const cudaError_t e = cudaMemsetAsync(totals, 0, 8, cs); e != cudaSuccess) {
    return onecat::detail::check_cuda(e, "onecat_dense_packed_measure");
  }
  dense_packed_rows_kernel<<<static_cast<unsigned int>((s.n + 127) / 128), 128, 0, cs>>>(s, from, rows, totals);
  if (const OnecatStatus st = check_kernel_launch("dense_packed_rows_kernel"); st != ONECAT_OK) return st;
  dense_packed_paths_kernel<<<path_blocks(s), 128, 0, cs>>>(s, from, rows, totals, nullptr, 0u);
  return check_kernel_launch("dense_packed_paths_kernel");
}

extern "C" OnecatStatus onecat_dense_packed_bytes(const OnecatDensePackedSpec* spec, uint32_t records, int64_t* bytes) {
  Shape s;
  if (!read_spec(spec, s) || bytes == nullptr) return bad_args("onecat_dense_packed_bytes: these formats do not fit this shape");
  *bytes = static_cast<int64_t>(packed_bytes(s, records));
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_dense_packed_pack(const OnecatDensePackedSpec* spec, const void* row_factors_i32,
                                                 void* totals_u32, void* packed, int64_t bytes, uint32_t records,
                                                 OnecatStream stream) {
  Shape s;
  Sources from;
  if (!read_spec(spec, s) || !read_sources(spec, s, from) || row_factors_i32 == nullptr || totals_u32 == nullptr ||
      packed == nullptr || (reinterpret_cast<uintptr_t>(packed) & 15u) != 0u ||
      bytes != static_cast<int64_t>(packed_bytes(s, records)) || records >= (1u << 24)) {
    return bad_args("onecat_dense_packed_pack: invalid args");
  }
  onecat::detail::ScopedDevice dev(onecat::detail::unwrap_stream_device(stream));
  if (dev.err != cudaSuccess) return onecat::detail::check_cuda(dev.err, "onecat_dense_packed_pack");
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  if (const cudaError_t e = cudaMemsetAsync(totals_u32, 0, 8, cs); e != cudaSuccess) {
    return onecat::detail::check_cuda(e, "onecat_dense_packed_pack");
  }
  dense_packed_paths_kernel<<<path_blocks(s), 128, 0, cs>>>(s, from, static_cast<const int*>(row_factors_i32),
                                                            static_cast<unsigned int*>(totals_u32),
                                                            static_cast<uint8_t*>(packed), records);
  return check_kernel_launch("dense_packed_paths_kernel");
}

extern "C" OnecatStatus onecat_gemm_dense_packed(const OnecatDensePackedSpec* spec,
                                                 const OnecatGemmFp16M8PackedDesc* d, OnecatStream stream) {
  Shape s;
  if (!read_spec(spec, s) || d == nullptr) return bad_args("onecat_gemm_dense_packed: invalid spec");
  if (d->m == 0) return ONECAT_OK;
  const bool split_out = d->outputs != nullptr;
  const bool below = split_out && d->a1 != nullptr;    // the second input serves the lower rows of W
  const bool beside = !split_out && d->a1 != nullptr;  // it lies beside the first
  if (d->a == nullptr || d->w_packed == nullptr || d->m < 0 || d->m > 32 || d->beta != 0.0f || d->alpha != 1.0f ||
      (split_out ? (d->n_list == nullptr || d->num_outs <= 0 || d->num_outs > 5) : d->c == nullptr) ||
      ((reinterpret_cast<uintptr_t>(d->a) | reinterpret_cast<uintptr_t>(d->a1) |
        reinterpret_cast<uintptr_t>(d->w_packed)) & 15u) != 0u) {
    return bad_args("onecat_gemm_dense_packed: invalid args");
  }
  Call c{};
  c.packed = static_cast<const uint8_t*>(d->w_packed);
  c.a = static_cast<const half*>(d->a);
  c.a1 = static_cast<const half*>(d->a1);
  c.m = d->m;
  c.k0 = beside ? d->k0 : s.k;
  c.k1 = beside ? d->k1 : 0;
  c.a_stride = d->a_row_stride > 0 ? d->a_row_stride : c.k0;
  c.a1_stride = d->a1_row_stride > 0 ? d->a1_row_stride : (beside ? c.k1 : s.k);
  c.a1_from_n = below ? d->k0 : s.n;
  c.clamp = d->clamp_limit;
  c.clamp_from_n = below ? d->k0 : 0;
  c.fp32_mask = split_out ? d->out_fp32 : (d->out_fp32 != 0 ? 1 : 0);
  if (c.k0 <= 0 || c.k1 < 0 || c.k0 % 16 != 0 || c.k1 % 16 != 0 || c.k0 + c.k1 > s.k || c.a_stride < c.k0 ||
      c.a_stride % 8 != 0 || (d->a1 != nullptr && (c.a1_stride < (beside ? c.k1 : s.k) || c.a1_stride % 8 != 0)) ||
      (below && (d->k0 <= 0 || d->k0 >= s.n || d->k0 % s.tile != 0))) {
    return bad_args("onecat_gemm_dense_packed: invalid inputs");
  }
  half** to[] = {&c.out.o0, &c.out.o1, &c.out.o2, &c.out.o3, &c.out.o4};
  int* width[] = {&c.out.n0, &c.out.n1, &c.out.n2, &c.out.n3, &c.out.n4};
  int* end[] = {&c.out.e0, &c.out.e1, &c.out.e2, &c.out.e3, &c.out.e4};
  const int outs = split_out ? d->num_outs : 1;
  int total = 0;
  for (int i = 0; i < 5; ++i) {
    if (i < outs) {
      void* o = split_out ? d->outputs[i] : d->c;
      const int n = split_out ? d->n_list[i] : s.n;
      const uintptr_t align = ((c.fp32_mask >> i) & 1) ? 3u : 1u;
      if (o == nullptr || n <= 0 || (reinterpret_cast<uintptr_t>(o) & align) != 0u) {
        return bad_args("onecat_gemm_dense_packed: invalid output");
      }
      total += n;
      *to[i] = static_cast<half*>(o);
      *width[i] = n;
    }
    *end[i] = total;
  }
  if (total != s.n) return bad_args("onecat_gemm_dense_packed: the outputs do not add up to n");

  onecat::detail::ScopedDevice dev(onecat::detail::unwrap_stream_device(stream));
  if (dev.err != cudaSuccess) return onecat::detail::check_cuda(dev.err, "onecat_gemm_dense_packed");
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  const unsigned int tiles = static_cast<unsigned int>(s.n / s.tile);
#define ONECAT_DP_LAUNCH(T, G) dense_packed_kernel<T, G><<<tiles, kWarps * 32, 0, cs>>>(s, c)
#define ONECAT_DP_ROWS(T)                       \
  do {                                          \
    if (c.m <= 8) ONECAT_DP_LAUNCH(T, 1);       \
    else if (c.m <= 16) ONECAT_DP_LAUNCH(T, 2); \
    else ONECAT_DP_LAUNCH(T, 4);                \
  } while (0)
  if (s.tile == 8) ONECAT_DP_ROWS(8);
  else if (s.tile == 16) ONECAT_DP_ROWS(16);
  else ONECAT_DP_ROWS(32);
#undef ONECAT_DP_ROWS
#undef ONECAT_DP_LAUNCH
  return check_kernel_launch("dense_packed_kernel");
}
