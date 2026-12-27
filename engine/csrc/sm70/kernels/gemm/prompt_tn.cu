// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#include "kernels/common/core_common.cuh"
#include "prompt_tn.cuh"

extern "C" OnecatStatus onecat_gemm_fp16_prompt_router(
    OnecatSession sess, const OnecatGemmFp16Desc* d, OnecatStream stream) {
  if (!sess || !d || !d->a || !d->b || !d->c || d->bias || d->m!=4096 ||
      d->n!=512 || d->k!=3072 || d->alpha!=1.f || d->beta!=0.f || !d->out_fp32 ||
      ((reinterpret_cast<uintptr_t>(d->a) | reinterpret_cast<uintptr_t>(d->b)) & 15u) ||
      (reinterpret_cast<uintptr_t>(d->c) & 7u)) {
    onecat::detail::set_last_error("invalid 4096x512x3072 FP32 prompt router");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice guard(onecat::sm70::resolve_device(sess,stream));
  if (guard.err!=cudaSuccess)
    return onecat::detail::check_cuda(guard.err,"prompt_router");
  const auto status=prompt_tn::run<128,128,64,64>(
      static_cast<const half*>(d->a),static_cast<const half*>(d->b),d->c,
      d->m,d->n,d->k,true,false,onecat::detail::unwrap_stream(stream));
  return onecat::detail::check_cuda(status,"prompt_router");
}
