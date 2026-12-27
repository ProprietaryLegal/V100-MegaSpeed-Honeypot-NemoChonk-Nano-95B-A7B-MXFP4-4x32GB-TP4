// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Rounds an FP16 matrix to MXFP8 where it lies, and writes the codes beside it if asked: see mxfp8_round.h.
// Runs once a matrix when a model is loaded. A rounded weight is exact in FP16 wherever its scale is 2^-15 or more
// (counted on Mistral 5: all but rows whose scale is near 2^-70, which are zeros in FP16 before and after).
#include "mxfp8_round.h"

#include "../common/sm70_common.cuh"
#include "fp16_gemm_common.cuh"

namespace {

using namespace onecat::sm70::mxfp8;

// 256 threads take eight blocks of 32 inputs. `bad` counts scales the format does not allow and weights that are no
// finite numbers.
__global__ __launch_bounds__(256) void mxfp8_round_fp16_kernel(
    half* __restrict__ weight, const float* __restrict__ scales,
    uint8_t* __restrict__ codes, unsigned int* __restrict__ bad,
    long long total) {
  const long long at = static_cast<long long>(blockIdx.x) * 256 + threadIdx.x;
  if (at >= total) return;
  const float s = __ldg(scales + at / kBlockK);
  const float w = __half2float(weight[at]);
  if (!scale_ok(s) || !(fabsf(w) <= 65504.0f)) {
    atomicAdd(bad, 1u);
    return;
  }
  const Rounded r = round_weight(w, s);
  weight[at] = __float2half_rn(r.value);
  if (codes != nullptr) codes[at] = r.code;
}

}  // namespace

extern "C" OnecatStatus onecat_mxfp8_round_fp16(void* weight_fp16,
                                                const void* scales_fp32,
                                                void* codes_out, void* bad_u32,
                                                int32_t n, int32_t k,
                                                OnecatStream stream) {
  if (weight_fp16 == nullptr || scales_fp32 == nullptr || bad_u32 == nullptr ||
      n <= 0 || k <= 0 || (k % kBlockK) != 0) {
    onecat::detail::set_last_error("onecat_mxfp8_round_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_mxfp8_round_fp16");
  }
  const long long total = static_cast<long long>(n) * k;
  mxfp8_round_fp16_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256,
                            0, onecat::detail::unwrap_stream(stream)>>>(
      static_cast<half*>(weight_fp16), static_cast<const float*>(scales_fp32),
      static_cast<uint8_t*>(codes_out), static_cast<unsigned int*>(bad_u32),
      total);
  return onecat::sm70::check_kernel_launch("mxfp8_round_fp16_kernel");
}
