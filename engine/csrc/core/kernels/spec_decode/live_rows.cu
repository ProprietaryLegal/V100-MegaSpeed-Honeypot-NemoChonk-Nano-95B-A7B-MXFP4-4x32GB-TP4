// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#include "kernels/common/core_common.cuh"
#include "live_rows.h"

namespace {
using onecat::sm70::check_kernel_launch;
using onecat::detail::ScopedDevice;
using onecat::detail::unwrap_stream;
using onecat::detail::unwrap_stream_device;

constexpr int tiles = 128;
constexpr int cols = 65536;

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int d=16; d; d>>=1) v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,d));
  return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int d=16; d; d>>=1) v+=__shfl_xor_sync(0xffffffffu,v,d);
  return v;
}

// Each warp contributes a partial mass scaled by its own maximum.
template<int Warps>
__device__ __forceinline__ float2 reduce_mass(float peak, float mass) {
  __shared__ float2 parts[Warps];
  int tid=threadIdx.x;
  if ((tid&31)==0) parts[tid>>5]=make_float2(peak,mass);
  __syncthreads();
  if (tid<32) {
    float2 p = tid<Warps ? parts[tid] : make_float2(-INFINITY,0.f);
    float mx=warp_max(p.x);
    return make_float2(mx,warp_sum(p.y*expf(p.x-mx)));
  }
  return make_float2(0.f,0.f);
}

__global__ __launch_bounds__(256,4) void draft_tiles(const half2* scores, float2* ws) {
  const int tid=threadIdx.x;
  const float2 v=__half22float2(scores[blockIdx.x*256+tid]);
  float mx=warp_max(fmaxf(v.x,v.y));
  float sum=warp_sum(expf(v.x-mx)+expf(v.y-mx));
  float2 p=reduce_mass<8>(mx,sum);
  if (!tid) ws[blockIdx.x]=p;
}

__global__ __launch_bounds__(128,4) void draft_mass(
    const half* scores, const int32_t* token, int offset, const float2* ws,
    float2* out, const int32_t* slot, int slots) {
  const int tid=threadIdx.x;
  float2 p=ws[tid];
  float mx=warp_max(p.x);
  float2 total=reduce_mass<4>(mx,warp_sum(p.y*expf(p.x-mx)));
  if (!tid) {
    int dst=slot ? *slot : 0;
    if (dst<0 || dst>=slots) return; // padding during graph capture
    int id=*token-offset;
    float value=id>=0 && id<cols ? __half2float(scores[id]) : -INFINITY;
    out[dst]=make_float2(total.x+logf(total.y),value);
  }
}

__global__ __launch_bounds__(32,1) void live_prefix(
    const float* pairs, int32_t* drafts, int32_t* drops, int k, float threshold, bool observe) {
  if (!threadIdx.x) *drops=live::decide(pairs,drafts,k,threshold,observe);
}
} // namespace

extern "C" OnecatStatus onecat_mtp_draft_mass(
    const void* scores, const int32_t* token, int32_t offset, void* workspace,
    void* out, const int32_t* slot, int32_t slots, OnecatStream stream) {
  if (!scores || !token || !workspace || !out || slots<1 || offset<0 || offset>3*cols) {
    onecat::detail::set_last_error("invalid draft mass arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  ScopedDevice dg(unwrap_stream_device(stream));
  if (dg.err!=cudaSuccess) return onecat::detail::check_cuda(dg.err,"draft_mass");
  auto* ws=static_cast<float2*>(workspace);
  auto cu=unwrap_stream(stream);
  draft_tiles<<<tiles,256,0,cu>>>(static_cast<const half2*>(scores),ws);
  auto status=check_kernel_launch("draft_tiles");
  if (status!=ONECAT_OK) return status;
  draft_mass<<<1,128,0,cu>>>(static_cast<const half*>(scores),token,offset,ws,
                             static_cast<float2*>(out),slot,slots);
  return check_kernel_launch("draft_mass");
}

extern "C" OnecatStatus onecat_mtp_live_prefix(
    const float* pairs, int32_t* drafts, int32_t* drops, int32_t k,
    float threshold, bool observe, OnecatStream stream) {
  if (!pairs || !drafts || !drops || k<1 || k>3 || !(threshold>=.03f && threshold<=.05f)) {
    onecat::detail::set_last_error("invalid live prefix arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  ScopedDevice dg(unwrap_stream_device(stream));
  if (dg.err!=cudaSuccess) return onecat::detail::check_cuda(dg.err,"live_prefix");
  live_prefix<<<1,32,0,unwrap_stream(stream)>>>(pairs,drafts,drops,k,threshold,observe);
  return check_kernel_launch("live_prefix");
}
