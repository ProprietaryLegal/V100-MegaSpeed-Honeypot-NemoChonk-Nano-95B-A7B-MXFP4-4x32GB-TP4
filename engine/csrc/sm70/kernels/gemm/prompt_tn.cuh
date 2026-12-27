// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// FP16 inputs, FP32 accumulation. Each warp covers a rectangle of 16x16
// fragments. Each of the four lane groups owns an 8x8 quadrant.
namespace prompt_tn {
__device__ __forceinline__ void dot(float* v,unsigned a,unsigned b,unsigned c,unsigned d) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9},{%10,%11},{%0,%1,%2,%3,%4,%5,%6,%7};"
      :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3]),"+f"(v[4]),"+f"(v[5]),"+f"(v[6]),"+f"(v[7])
      :"r"(a),"r"(b),"r"(c),"r"(d));
}
__device__ __forceinline__ int swizzle(int r) {
  return r*4+((r&2)>>1)+((r&8)>>2);
}

template<int BM,int BN,int WM,int WN>
__global__ __launch_bounds__(32*(BM/WM)*(BN/WN))
void prompt_kernel(const half* __restrict__ a,const half* __restrict__ b,void* __restrict__ dst,
                   int n,int k,bool fp32,bool add) {
  constexpr int T=32*(BM/WM)*(BN/WN), A=4*BM/T, B=4*BN/T, S=4*(BM+BN);
  constexpr int R=WM/16,F=WN/16;
  static_assert(A*T==4*BM && B*T==4*BN && T%64==0);
  __shared__ uint4 tile[2*S];
  const int t=threadIdx.x,w=t>>5,l=t&31;
  int m0=blockIdx.x*BM, n0=blockIdx.y*BN;
  int row=t/4,col=t%4;
  int ar=m0+row, br=n0+row;
  const uint4* x=reinterpret_cast<const uint4*>(a+ar*k)+col;
  int sw=swizzle(row)^col;
  auto* y=reinterpret_cast<const uint4*>(b)+col;
  const int am=(w/(BN/WN))*WM, bn=(w%(BN/WN))*WN;
  const int lane=(l&3)+((l&16)>>2);
  const int ai=swizzle(am+lane+((l&4)<<1)), bi=4*BM+swizzle(bn+lane+(l&8));
  float acc[R][F][8]{};
  uint4 xa[A],yb[B];
  // Vector reads never cross rows, including the state projection's 32-column tail.
  auto fetch=[&](int d) {
#pragma unroll
    for(int i=0;i<A;++i) xa[i]=x[i*(T/4)*(k/8)+d];
#pragma unroll
    for(int j=0;j<B;++j) {
      int r=br+j*(T/4);
      yb[j]=r<n ? y[r*(k/8)+d] : make_uint4(0,0,0,0);
    }
  };
  auto deposit=[&](int d) {
#pragma unroll
    for(int i=0;i<A;++i) tile[d+i*T+sw]=xa[i];
#pragma unroll
    for(int j=0;j<B;++j) tile[d+4*BM+j*T+sw]=yb[j];
  };
  fetch(0);
  deposit(0);
  __syncthreads();
  int phase=0;
#pragma unroll 1
  for(int kk=0;kk<k;kk+=32) {
    bool next=kk+32<k;
    if(next) fetch(kk/8+4);
#pragma unroll
    for(int q=0;q<4;++q) {
      uint4 av[R],bv[F];
#pragma unroll
      for(int i=0;i<R;++i) av[i]=tile[phase+i*64+(ai^q)];
#pragma unroll
      for(int j=0;j<F;++j) bv[j]=tile[phase+j*64+(bi^q)];
#pragma unroll
      for(int i=0;i<R;++i) {
#pragma unroll
        for(int j=0;j<F;++j)
          dot(acc[i][j],av[i].x,av[i].y,bv[j].x,bv[j].y);
      }
#pragma unroll
      for(int i=0;i<R;++i) {
#pragma unroll
        for(int j=0;j<F;++j)
          dot(acc[i][j],av[i].z,av[i].w,bv[j].z,bv[j].w);
      }
    }
    phase=S-phase;
    if(next) deposit(phase);
    __syncthreads();
  }
  int rr=m0+am+((l&4)<<1)+((l&16)>>2)+(l&1);
  int cc=n0+bn+(l&8)+(l&2);
#pragma unroll
  for(int i=0;i<R;++i) {
#pragma unroll
    for(int j=0;j<F;++j) if(cc+j*16<n) {
#pragma unroll
      for(int h=0;h<8;h+=2) {
        int offset=(rr+i*16+(h&2))*n+cc+j*16+(h&4);
        float2 v=make_float2(acc[i][j][h],acc[i][j][h+1]);
        if(fp32) *reinterpret_cast<float2*>(static_cast<float*>(dst)+offset)=v;
        else {
          auto out=reinterpret_cast<half2*>(static_cast<half*>(dst)+offset);
          if(add) {
            float2 old=__half22float2(*out);
            v.x+=old.x; v.y+=old.y;
          }
          *out=__floats2half2_rn(v.x,v.y);
        }
      }
    }
  }
}
template<int BM,int BN,int WM,int WN>
cudaError_t run(const half* a,const half* b,void* dst,int m,int n,int k,bool fp32,bool add,
                cudaStream_t stream) {
  if(m%BM || n%16 || k%32 || (add && fp32)) return cudaErrorInvalidValue;
  prompt_kernel<BM,BN,WM,WN><<<dim3(m/BM,(n+BN-1)/BN),32*(BM/WM)*(BN/WN),0,stream>>>(
      a,b,dst,n,k,fp32,add);
  return cudaGetLastError();
}
} // namespace prompt_tn
