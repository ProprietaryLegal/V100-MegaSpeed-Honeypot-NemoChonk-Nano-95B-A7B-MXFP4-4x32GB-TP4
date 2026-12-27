// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Replay the local work of one recorded TP4 GDP + shortcut MoE block.
// The recorded inputs replace the outputs of other ranks at collective boundaries.
#include "onecat/ops.h"
#include "runtime/internal.hpp"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <nvml.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
#include "kernels/gemm/prompt_tn.cuh"
namespace prompt_tn {
inline cudaError_t launch(const half* a,const half* b,void* dst,int m,int n,int k,bool fp32,
                          bool add,int variant,cudaStream_t st) {
  switch(variant) {
    case 1: return run<128,128,64,64>(a,b,dst,m,n,k,fp32,add,st);
    case 2: return run<128,64,64,32>(a,b,dst,m,n,k,fp32,add,st);
    case 3: return run<64,64,32,32>(a,b,dst,m,n,k,fp32,add,st);
    default: return cudaErrorInvalidValue;
  }
}
}
#define CHECK(e) do { if (!(e)) throw std::runtime_error(#e); } while (0)
void ok(cudaError_t e) { if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
void ok(OnecatStatus e) { if (e!=ONECAT_OK) throw std::runtime_error(onecat_last_error()); }
void ok(cublasStatus_t e) { if (e!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(e)); }
void ok(nvmlReturn_t e) { if (e!=NVML_SUCCESS) throw std::runtime_error(nvmlErrorString(e)); }
constexpr int M=4096, H=3072, I=1024, L=768, U=192, E=512, C=4224, O=384, P=4640;
OnecatSession sess;
OnecatStream st;
cudaStream_t stream;
nvmlDevice_t meter;
std::vector<void*> allocations;
template<typename T> T* alloc(size_t count) {
  T* p;
  ok(cudaMalloc(&p,count*sizeof(T)));
  allocations.push_back(p);
  return p;
}
template<typename T=half> T* load(const std::string& path,size_t count) {
  std::vector<T> b(count);
  std::ifstream f(path,std::ios::binary);
  if (!f.read(reinterpret_cast<char*>(b.data()),sizeof(T)*count) || f.peek()!=EOF)
    throw std::runtime_error(path);
  auto p=alloc<T>(count);
  ok(cudaMemcpy(p,b.data(),count*sizeof(T),cudaMemcpyHostToDevice));
  return p;
}
struct Product {
  const char* name;
  const half *a,*b;
  int n,k;
  void* dst;
  bool fp32=false, add=false;
  void run(int m,int variant,void* out) const {
    if (variant && variant!=4) {
      ok(prompt_tn::launch(a,b,out,m,n,k,fp32,add,variant,stream));
    } else {
      OnecatGemmFp16Desc d{};
      d.a=a; d.b=b; d.c=out; d.m=m; d.n=n; d.k=k; d.alpha=1.f;
      d.out_fp32=fp32; d.accumulate_fp32=true; d.beta=add?1.f:0.f;
      if(variant==4 && m==4096) ok(onecat_gemm_fp16_prompt_router(sess,&d,st));
      else ok(onecat_gemm_fp16(sess,&d,st));
    }
  }
  size_t bytes(int m) const { return size_t(m)*n*(fp32?4:2); }
};
__global__ void expand(const half* a,double* y,int count) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<count) y[i]=__half2float(a[i]);
}
__global__ void errors(const void* old,const void* now,const double* ref,double4* result,
                       int count,bool fp32) {
  double4 v{};
  for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=gridDim.x*blockDim.x) {
    double a=fp32?static_cast<const float*>(old)[i]:__half2float(static_cast<const half*>(old)[i]);
    double b=fp32?static_cast<const float*>(now)[i]:__half2float(static_cast<const half*>(now)[i]);
    double r=ref[i];
    v.x+=r*r;
    v.y+=(a-r)*(a-r);
    v.z+=(b-r)*(b-r);
    v.w+=a!=b;
  }
  result[blockIdx.x*blockDim.x+threadIdx.x]=v;
}
struct Judge {
  cublasHandle_t blas;
  double *a=alloc<double>(M*H), *b=alloc<double>(P*H), *c=alloc<double>(M*P);
  static constexpr int groups=16384;
  double4 *err=alloc<double4>(groups);
  half *old=alloc<half>(M*P), *now=alloc<half>(M*P), *sub=alloc<half>(M*P);
  Judge() { ok(cublasCreate(&blas)); ok(cublasSetStream(blas,stream)); }
  bool evaluate(const Product& p,int v) {
    bool eligible=true;
    expand<<<M*p.k/256,256,0,stream>>>(p.a,a,M*p.k);
    expand<<<p.n*p.k/256,256,0,stream>>>(p.b,b,p.n*p.k);
    if (p.add) expand<<<M*p.n/256,256,0,stream>>>(static_cast<half*>(p.dst),c,M*p.n);
    const double alpha=1, beta=p.add?1:0;
    ok(cublasDgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,p.n,M,p.k,&alpha,b,p.k,a,p.k,&beta,c,p.n));
    for (int m : {4096,1024,256}) {
      void* test=m==M?now:sub;
      for (void* out:{static_cast<void*>(old),test}) {
        if (p.add) ok(cudaMemcpyAsync(out,p.dst,p.bytes(m),cudaMemcpyDeviceToDevice,stream));
        else ok(cudaMemsetAsync(out,0xff,p.bytes(m),stream));
        p.run(m,out==old?0:v,out);
      }
      errors<<<groups/256,256,0,stream>>>(old,test,c,err,m*p.n,p.fp32);
      std::vector<double4> h(groups);
      ok(cudaMemcpyAsync(h.data(),err,sizeof(double4)*groups,cudaMemcpyDeviceToHost,stream));
      ok(cudaStreamSynchronize(stream));
      double4 t{};
      for(auto q:h){ t.x+=q.x; t.y+=q.y; t.z+=q.z; t.w+=q.w; }
      CHECK(t.x>0 && std::isfinite(t.x+t.y+t.z));
      std::printf("numeric %s m=%d v=%d old=%.10g new=%.10g diff=%.0f eligible=%d\n",
                  p.name,m,v,std::sqrt(t.y/t.x),std::sqrt(t.z/t.x),t.w,t.z<=t.y);
      CHECK(t.z/t.x<1.e-6);
      eligible &= t.z<=t.y;
      if (v==4) CHECK(t.w==0 && t.z<=t.y);
      // v4 is the deployment dispatch. Smaller shapes use original cuBLAS,
      // whose FP32 reduction order varies with M. v1 tests the kernel itself.
      if (m!=M && v!=4) {
        std::vector<char> all(p.bytes(m)), part(p.bytes(m));
        ok(cudaMemcpy(all.data(),now,all.size(),cudaMemcpyDeviceToHost));
        ok(cudaMemcpy(part.data(),test,part.size(),cudaMemcpyDeviceToHost));
        CHECK(all==part);
      }
    }
    return eligible;
  }
};

struct Pair {
  const std::string w,r;
  half *mix=load(r+"mix_in.bin",M*H), *ffn=load(r+"ffn_in.bin",M*H);
  half *moe=load(r+"moe_in.bin",M*H), *latent=load(r+"latent_out.bin",M*L);
  half *up=alloc<half>(M*U), *qkv=alloc<half>(M*P), *post=alloc<half>(M*O);
  half *inner=alloc<half>(M*I), *output=alloc<half>(M*H), *down=alloc<half>(M*L);
  float *router=alloc<float>(M*E);
  int *bound=alloc<int>(2),*slot=alloc<int>(1), *ids=alloc<int>(M*10);
  float *weights=alloc<float>(M*10);
  OnecatGdpStepDesc state{};
  OnecatMoeSigmoidTopkDesc top{};
  OnecatMoeMxfp4LatentDesc expert{};
  std::array<Product,7> products{{
    {"state",mix,load(w+"gdp",P*H),P,H,qkv},
    {"out",post,load(w+"attention.wo.weight",H*O),H,O,alloc<half>(M*H)},
    {"router",moe,load(w+"gate.weight",E*H),E,H,router,true},
    {"down",moe,load(w+"down",H*L),L,H,down},
    {"w1",ffn,load(w+"shared_experts.w1.weight",I*H),I,H,inner},
    {"w2",inner,load(w+"shared_experts.w2.weight",I*H),H,I,output},
    {"up",up,load(w+"routed_expert_up_proj.weight",H*U),H,U,output,false,true}
  }};
  Pair(const char* dir,const char* rec):w(std::string(dir)+"/"),r(std::string(rec)+"/08-") {
    auto& d=state;
    d.qkv_raw=qkv; d.gate_z=qkv+C; d.decay_raw=qkv+C+O; d.beta_raw=qkv+C+O+6;
    d.conv_weight=load(w+"conv",4*C); d.a_log=load<float>(w+"attention.decay.A_log",6);
    d.dt_bias=load<float>(w+"attention.decay.dt_bias",6);
    d.o_norm_weight=load(w+"attention.o_norm.weight",O);
    d.conv_state=alloc<half>(C*3); d.ssm_state=alloc<float>(O*128);
    d.state_slots=slot; d.query_start_loc=bound;
    d.qkv_conv_scratch=alloc<half>(M*C); d.o_f32_scratch=alloc<float>(M*O);
    d.output=post; d.num_seqs=1; d.num_k_heads=d.num_v_heads=6;
    d.k_head_dim=128; d.v_head_dim=64; d.householder_rank=3; d.conv_kernel=4;
    d.qkv_row_stride=d.z_row_stride=d.decay_row_stride=d.beta_row_stride=P; d.out_row_stride=O;
    d.rms_eps=1.e-5f; d.qk_l2_eps=1.e-6f; d.dt_bias_fp32=true; d.per_channel_norm_weight=true;
    ok(cudaMemset(slot,0,sizeof(int)));
    top.logits_fp32=router; top.router_biases=load<float>(w+"router_biases",E);
    top.out_topk_ids=ids; top.out_topk_weights=weights;
    top.hidden_size=H; top.num_experts=E; top.top_k=10; top.routed_scale=3.16f;
    expert.hidden_states=down; expert.expert_ids=ids; expert.expert_weights=weights;
    expert.workspace_bytes=192u<<20; expert.workspace=alloc<char>(expert.workspace_bytes);
    expert.output=alloc<half>(M*L); expert.num_experts=E; expert.top_k=10;
    expert.hidden_size=L; expert.intermediate_size=I; expert.clamp_limit=16;
    size_t size=E*L*I/2, tmp=size+size/16+2048;
    auto scratch=alloc<char>(tmp);
    for(int t=1;t<=2;++t) {
      auto path=w+"experts.w"+std::to_string(t)+".weight";
      auto codes=load<unsigned char>(path,size), scales=load<unsigned char>(path+"_scale",size/16);
      auto global=alloc<float>(E);
      OnecatMoeMxfp4PrepackDesc p{codes,scales,global,scratch,tmp,E,t==1?I:L,t==1?L:I};
      ok(onecat_moe_mxfp4_qpn_prepack(sess,&p,st));
      ok(cudaStreamSynchronize(stream));
      if (t==1) {
        expert.w1_qcodes=codes; expert.w1_qscales=scales; expert.w1_gscales=global;
      } else {
        expert.w2_qcodes=codes; expert.w2_qscales=scales; expert.w2_gscales=global;
      }
    }
    // The recorder ran with the all-gather enabled. Take rank zero's 192 columns.
    ok(cudaMemcpy2D(up,U*2,latent,L*2,U*2,M,cudaMemcpyDeviceToDevice));
  }
  void rows(int m) {
    const int range[]={0,m};
    ok(cudaMemcpy(bound,range,sizeof(range),cudaMemcpyHostToDevice));
    state.num_tokens=top.num_tokens=expert.num_tokens=m;
  }
  void replay(const std::string& recipe,bool before_up=false) {
    int m=state.num_tokens;
    // Each graph starts at the same empty prefix.
    ok(cudaMemsetAsync(state.conv_state,0,C*3*2,stream));
    ok(cudaMemsetAsync(state.ssm_state,0,O*128*4,stream));
    for(int i=0;i<7;++i) {
      if (i==6 && before_up) return;
      auto& p=products[i];
      p.run(m,recipe.at(i)-'0',p.dst);
      if (i==0) ok(onecat_gdp_forward(sess,&state,st));
      if (i==2) ok(onecat_moe_sigmoid_bias_topk_fp32(&top,st));
      if (i==3) ok(onecat_moe_mxfp4_qpn_latent_forward(&expert,st));
      if (i==4) ok(onecat_clamped_relu2_fp16(inner,inner,m*I,16.f,st));
    }
  }
  void verify_outputs() {
    auto compare=[&](void* actual,std::string name,int count) {
      std::vector<char> a(count),b(count);
      ok(cudaMemcpy(a.data(),actual,count,cudaMemcpyDeviceToHost));
      CHECK(std::ifstream(r+name+".bin",std::ios::binary).read(b.data(),count));
      int diff=0;
      for(int i=0;i<count;++i) diff+=a[i]!=b[i];
      std::printf("recorded %s byte_diff=%d/%d\n",name.c_str(),diff,count);
      CHECK(!diff);
    };
    ok(cudaStreamSynchronize(stream));
    compare(products[1].dst,"mix_part",2*M*H);
    compare(ids,"top_ids",4*M*10);
    compare(down,"latent_in",2*M*L);
    compare(output,"ffn_part",2*M*H);
  }
};

struct Graph {
  cudaGraphExec_t exec;
  cudaEvent_t begin,end;
  template<class F> explicit Graph(F f) {
    f(); ok(cudaStreamSynchronize(stream));
    cudaGraph_t g;
    ok(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    f(); ok(cudaStreamEndCapture(stream,&g));
    ok(cudaGraphInstantiate(&exec,g,nullptr,nullptr,0)); ok(cudaGraphDestroy(g));
    ok(cudaEventCreate(&begin)); ok(cudaEventCreate(&end));
  }
  ~Graph() { cudaEventDestroy(begin); cudaEventDestroy(end); cudaGraphExecDestroy(exec); }
  float time(int n) {
    ok(cudaEventRecord(begin,stream));
    for(int i=0;i<n;++i) ok(cudaGraphLaunch(exec,stream));
    ok(cudaEventRecord(end,stream)); ok(cudaEventSynchronize(end));
    float ms;
    ok(cudaEventElapsedTime(&ms,begin,end));
    return ms*1000;
  }
  float lap(int m,int i,const char* name,double min_us) {
    float estimate=time(8)/8;
    CHECK(estimate>0.f);
    int n=0;
    double us=0;
    while(us<min_us) {
      int count=std::ceil((min_us+150000.-us)/estimate);
      us+=time(count); n+=count;
    }
    unsigned clock,power,temp;
    ok(nvmlDeviceGetClockInfo(meter,NVML_CLOCK_SM,&clock));
    ok(nvmlDeviceGetPowerUsage(meter,&power));
    ok(nvmlDeviceGetTemperature(meter,NVML_TEMPERATURE_GPU,&temp));
    std::printf("pair m=%d lap=%d %s n=%d ms=%.1f us=%.3f MHz=%u mW=%u C=%u\n",
                m,i,name,n,us/1000,us/n,clock,power,temp);
    return us/n;
  }
};
// The serving entry point and a separately computed host FP64 product.
// Record the graph once. Change the contents at the original device address.
void proof(Pair& p,const std::string& second) {
  auto& gate=p.products[2];
  auto old=alloc<float>(M*E);
  auto next=load(second+"/08-moe_in.bin",M*H);
  Graph captured([&]{gate.run(M,4,p.router);});
  std::vector<float> want(M*E),actual(M*E);
  std::vector<double> ref(M*E);
  for(int chunk:{0,1}) {
    if(chunk) ok(cudaMemcpyAsync(p.moe,next,M*H*2,cudaMemcpyDeviceToDevice,stream));
    gate.run(M,0,old);
    ok(cudaStreamSynchronize(stream));
    ok(cudaMemcpy(want.data(),old,M*E*4,cudaMemcpyDeviceToHost));
    std::ifstream file(p.w+"fp64_"+std::to_string(chunk),std::ios::binary);
    CHECK(file.read(reinterpret_cast<char*>(ref.data()),M*E*8));
    CHECK(file.peek()==EOF);
    double sq=0,diff=0;
    size_t live=0;
    for(size_t i=0;i<want.size();++i) {
      sq+=ref[i]*ref[i]; diff+=std::pow(want[i]-ref[i],2);
      live+=want[i]!=0;
    }
    CHECK(live && sq>0 && std::sqrt(diff/sq)<.00001);
    for(int it=0;it<20;++it) {
      ok(cudaMemsetAsync(p.router,0xff,M*E*4,stream));
      ok(cudaGraphLaunch(captured.exec,stream));
      ok(cudaStreamSynchronize(stream));
      ok(cudaMemcpy(actual.data(),p.router,M*E*4,cudaMemcpyDeviceToHost));
      CHECK(!std::memcmp(want.data(),actual.data(),M*E*4));
    }
    std::printf("graph chunk=%d exact repeats=20 nonzero=%zu/%zu CPU_FP64_relative_L2=%.9g\n",
                chunk,live,want.size(),std::sqrt(diff/sq));
  }
}
void test(Pair& p,const std::string& mode,const std::string& recipe,int m) {
  CHECK(recipe.size()==7);
  const std::string base="0000000";
  if(mode=="check") {
    p.rows(M);
    p.replay(base);
    p.verify_outputs();
    p.replay(recipe);
    p.verify_outputs();
    p.replay(base,true);
    Judge judge;
    bool pass=true;
    for(int i=0;i<7;++i) if(recipe[i]!='0') pass &= judge.evaluate(p.products[i],recipe[i]-'0');
    ok(cublasDestroy(judge.blas));
    CHECK(pass);
    return;
  }
  if(mode=="mem") {
    for(int rows:{256,M}) {
      p.rows(rows);
      p.replay(recipe);
      ok(cudaStreamSynchronize(stream));
      std::printf("mem m=%d OK\n",rows);
    }
    return;
  }
  p.rows(m);
  if(mode=="pair" || mode=="soak") {
    Graph a([&]{p.replay(base);}), b([&]{p.replay(recipe);});
    const double min_us=mode=="soak"?4000000.:2000000.;
    if(mode=="soak") {
      a.lap(m,-1,"warm-old",min_us);
      b.lap(m,-1,"warm-new",min_us);
    }
    for(int i=0;i<5;++i) {
      auto run=[&](bool on){
        float us=(on?b:a).lap(m,i,on?"new":"old",min_us);
        if(m==M) p.verify_outputs();
        return us;
      };
      float x=run(i%2),y=run(!(i%2));
      std::printf("delta m=%d lap=%d old=%.3f new=%.3f\n",m,i,i%2?y:x,i%2?x:y);
    }
    return;
  }
  CHECK(mode=="screen");
  p.replay(base,true);
  auto tmp=alloc<half>(m*P);
  ok(cudaMemsetAsync(tmp,0,m*P*2,stream));
  for(int i=0;i<7;++i) if(recipe[i]!='0') {
    auto& q=p.products[i];
    Graph a([&]{q.run(m,0,tmp);}), b([&]{q.run(m,recipe[i]-'0',tmp);});
    for(int lap=0;lap<3;++lap) {
      int n=80;
      float before=(lap%2?b:a).time(n)/n, after=(lap%2?a:b).time(n)/n;
      std::printf("screen %s m=%d v=%c lap=%d old=%.2f new=%.2f\n",q.name,m,recipe[i],lap,
                  lap%2?after:before,lap%2?before:after);
    }
  }
}
}
int main(int argc,char** argv) try {
  std::setvbuf(stdout,nullptr,_IOLBF,0);
  CHECK(argc==6 || (argc==7 && std::string(argv[3])=="proof"));
  int m=std::stoi(argv[5]);
  CHECK(m==256 || m==1024 || m==4096);
  ok(onecat_session_create(0,&sess));
  st=onecat_session_compute_stream(sess);
  stream=st->stream;
  ok(nvmlInit_v2());
  char pci[32];
  ok(cudaDeviceGetPCIBusId(pci,sizeof(pci),0));
  ok(nvmlDeviceGetHandleByPciBusId_v2(pci,&meter));
  std::printf("board=%s weights=%s capture=%s variant=%s\n",pci,argv[1],argv[2],argv[4]);
  Pair pair(argv[1],argv[2]);
  if(argc==7) proof(pair,argv[6]);
  else test(pair,argv[3],argv[4],m);
  ok(cudaStreamSynchronize(stream));
  for(auto p:allocations) ok(cudaFree(p));
  onecat_session_destroy(sess);
  ok(nvmlShutdown());
  return 0;
} catch(const std::exception& e) {
  std::fprintf(stderr,"FAIL %s\n",e.what());
  return 1;
}
