// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// One TP shard of a complete shortcut MoE layer. The other ranks' reductions
// are not simulated. Input is made from the model's own embedding rows.
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <nvml.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)
#define OK(x) do { if ((x) != ONECAT_OK) throw std::runtime_error(std::string(#x) + " " + onecat_last_error()); } while (0)

namespace {
constexpr int H = 3072, L = 768, I = 1024, E = 512, V = 65536, K = 10;
OnecatSession sess;
OnecatStream st;
OnecatGraphCache graphs;
nvmlDevice_t meter;
std::vector<void*> allocs;
template <class T> T* buf(size_t n) {
  void* p;
  OK(onecat_vram_alloc(sess, n * sizeof(T), &p));
  allocs.push_back(p);
  return static_cast<T*>(p);
}
template <class T> void put(T* dst, const std::vector<T>& src) {
  OK(onecat_memcpy_h2d_async(dst, src.data(), src.size()*sizeof(T), st));
  OK(onecat_stream_sync(st));
}
template <class T> std::vector<T> get(const T* src, size_t n) {
  std::vector<T> out(n);
  OK(onecat_memcpy_d2h_async(out.data(), src, n*sizeof(T), st));
  OK(onecat_stream_sync(st));
  return out;
}
template <class T> T* load(const std::string& dir, const char* name, size_t n) {
  std::ifstream f(dir + "/" + name, std::ios::binary);
  std::vector<T> data(n);
  CHECK(f.read(reinterpret_cast<char*>(data.data()), n*sizeof(T)));
  CHECK(f.peek() == EOF);
  auto p = buf<T>(n);
  put(p, data);
  return p;
}
template <class F> void capture(int key, F run) {
  run();
  OK(onecat_stream_sync(st));
  OK(onecat_graph_begin_capture(graphs, st));
  run();
  OK(onecat_graph_end_capture(graphs, key, st));
}
float lap(int key, int n) {
  OnecatEvent a,b;
  OK(onecat_event_create(sess, true, &a));
  OK(onecat_event_create(sess, true, &b));
  OK(onecat_event_record(a,st));
  for (int j=0;j<n;++j) OK(onecat_graph_launch(graphs,key,st));
  OK(onecat_event_record(b,st));
  OK(onecat_event_sync(b));
  float us;
  OK(onecat_event_elapsed_us(a,b,&us));
  onecat_event_destroy(a);
  onecat_event_destroy(b);
  return us/n;
}
void timing(int old, int now, const char* what, int m, int drop) {
  float a[4], b[4];
  const int replays = std::strcmp(what,"head")==0 ? 2000 : 1000;
  lap(old, 500);
  lap(now, 500);
  for (int j=0;j<4;++j) {
    unsigned clocks[2];
    for (int rev=0;rev<2;++rev) {
      bool on = (rev ^ (j&1)) != 0;
      (on ? b : a)[j] = lap(on ? now : old, replays);
      CHECK(nvmlDeviceGetClockInfo(meter,NVML_CLOCK_SM,&clocks[on])==NVML_SUCCESS);
    }
    std::printf("%s rows=%d drop=%d lap=%d off_us=%.4f on_us=%.4f MHz=%u/%u n=%d\n",
                what,m,drop,j,a[j],b[j],clocks[0],clocks[1],replays);
    std::fflush(stdout);
  }
}
void head(const std::string& dir, half* input, bool bench) {
  auto weights = load<half>(dir,"head",size_t(V)*H);
  auto codes = buf<unsigned char>(size_t(V)*H/2);
  auto scales = buf<half>(size_t(V)*H/64);
  auto scores = buf<half>(V);
  auto mass = buf<float>(2);
  auto ws = buf<float>(512);
  auto peak = buf<float>(1);
  auto word = buf<int>(1);
  OK(onecat_int4_qpn4_quant_pack_fp16(weights,codes,scales,V,H,st));
  OnecatLmHeadQpnDesc d{input,codes,scales,weights,nullptr,peak,word,1,V,H,0,4*V};
  capture(1,[&]{ OK(onecat_lm_head_int4_qpn4_certify_fp16_sm70(&d,st)); });
  int token = get(word,1)[0];
  float val = get(peak,1)[0];
  CHECK(token >= 0 && token < V && std::isfinite(val));
  capture(2,[&]{
    OK(onecat_lm_head_int4_qpn4_certify_scores(&d,scores,st));
    OK(onecat_mtp_draft_mass(scores,word,0,ws,mass,nullptr,1,st));
  });
  CHECK(token == get(word,1)[0] && val == get(peak,1)[0]);
  auto logits = get(scores,V);
  auto pair = get(mass,2);
  double z = 0;
  for (auto s: logits) z += std::exp(double(__half2float(s))-val);
  CHECK(std::abs(pair[0] - (val + std::log(z))) < 0.00005);
  CHECK(pair[1] == __half2float(logits[token]));
  auto slot=buf<int>(1);
  auto saved=buf<float>(6);
  put(saved,{1,2,3,4,5,6});
  put(slot,{-1});
  OK(onecat_mtp_draft_mass(scores,word,V,ws,saved,slot,3,st));
  CHECK(get(saved,6)==std::vector<float>({1,2,3,4,5,6}));
  put(slot,{2});
  OK(onecat_mtp_draft_mass(scores,word,V,ws,saved,slot,3,st));
  CHECK(get(saved,6)==std::vector<float>({1,2,3,4,pair[0],-INFINITY}));
  put(word,{token+3*V});
  OK(onecat_mtp_draft_mass(scores,word,3*V,ws,saved,slot,3,st));
  CHECK(get(saved,6)==std::vector<float>({1,2,3,4,pair[0],pair[1]}));
  std::printf("head token=%d peak=%f p_local=%g logZ error=%g\n",token,val,
              std::exp(pair[1]-pair[0]),pair[0]-val-std::log(z));
  if (bench) timing(1,2,"head",1,0);
}

void layer(const std::string& dir, half* input, bool bench, bool small) {
  auto reference = get(load<float>(dir,"reference",12*L),12*L);
  const void* front[] = {load<half>(dir,"down",L*H),load<half>(dir,"gate",E*H),
                         load<half>(dir,"sharedw1",I*H)};
  const int widths[] = {L,E,I};
  auto first = buf<half>((L+E+I)*H);
  auto shared = load<half>(dir,"sharedw2",H*I);
  auto up = load<half>(dir,"up",H*192);
  auto tmp = buf<half>(H*1280);
  auto last = buf<half>(H*1280);
  OK(onecat_stream_sync(st));
  CHECK(cudaMemset(tmp,0,H*1280*2)==cudaSuccess);
  CHECK(cudaMemcpy2D(tmp,2560,shared,2048,2048,H,cudaMemcpyDeviceToDevice)==cudaSuccess);
  CHECK(cudaMemcpy2D(tmp+I,2560,up,384,384,H,cudaMemcpyDeviceToDevice)==cudaSuccess);
  CHECK(cudaDeviceSynchronize()==cudaSuccess);
  OK(onecat_fp16_pack_m8_concat(front,widths,3,first,H,16,st));
  const void* src = tmp;
  int n = H;
  OK(onecat_fp16_pack_m8_concat(&src,&n,1,last,1280,16,st));
  auto norm = load<half>(dir,"norm",L);
  auto bias = load<float>(dir,"bias",E);
  auto wb = 16u<<20;
  auto ws = buf<unsigned char>(wb);
  auto pack = [&](const char* name, int rows, int cols) {
    auto codes = load<unsigned char>(dir,name,E*L*I/2);
    auto scales = load<unsigned char>(dir,(std::string(name)+".scale").c_str(),E*L*I/32);
    OnecatMoeMxfp4PrepackDesc d{codes,scales,buf<float>(E),ws,wb,E,rows,cols};
    OK(onecat_moe_mxfp4_qpn_prepack(sess,&d,st));
    return d;
  };
  auto w1 = pack("w1",I,L), w2 = pack("w2",L,I);
  auto drops = buf<int>(1);
  int key = 3;
  for (int m : {1,2,3,4,8,12}) {
    if (small && m!=1 && m!=4 && m!=12) continue;
    auto latent = buf<half>(m*L);
    auto router = buf<float>(m*E);
    auto mid = buf<half>(m*I);
    auto routed = buf<half>(m*L);
    auto normalized = buf<half>(m*L);
    auto ids = buf<int>(m*K);
    auto weights = buf<float>(m*K);
    auto output = buf<half>(m*H);
    auto run = [&](bool live, float* partials=nullptr) {
      void* outs[] = {latent,router,mid};
      OnecatGemmFp16M8PackedDesc a{};
      a.a=input; a.a1=input; a.k0=L+E; a.w_packed=first;
      a.outputs=outs; a.n_list=widths; a.num_outs=3;
      a.m=m; a.n=L+E+I; a.k=H; a.tile=16; a.warps=8;
      a.alpha=1; a.out_fp32=2; a.clamp_limit=16;
      OK(onecat_gemm_fp16_m8_packed_split(&a,st));
      OnecatMoeMxfp4LatentDesc d{};
      d.hidden_states=latent;
      d.w1_qcodes=w1.codes_inout; d.w1_qscales=w1.scales_inout; d.w1_gscales=w1.gscales_out;
      d.w2_qcodes=w2.codes_inout; d.w2_qscales=w2.scales_inout; d.w2_gscales=w2.gscales_out;
      d.output=routed; d.workspace=ws; d.workspace_bytes=wb;
      d.num_tokens=m; d.num_experts=E; d.top_k=K; d.hidden_size=L; d.intermediate_size=I;
      d.clamp_limit=16; d.router_logits_fp32=router; d.router_biases=bias;
      d.out_expert_ids=ids; d.out_expert_weights=weights; d.routed_scale=3.16f;
      if (partials) {
        d.output=partials;
        d.defer_route_sum=true;
      }
      if (live && m<=4) OK(onecat_moe_mxfp4_qpn_latent_prefix(&d,drops,st));
      else OK(onecat_moe_mxfp4_qpn_latent_forward(&d,st));
      if (partials) return;
      OnecatRmsNormDesc r{};
      r.input=routed; r.weight=norm; r.output=normalized;
      r.num_tokens=m; r.hidden_size=L; r.eps=1e-5f;
      OK(onecat_rms_norm_fp16(&r,st));
      OnecatGemmFp16M8PackedDesc b{};
      b.a=mid; b.a1=normalized; b.k0=I; b.k1=192; b.a1_row_stride=L;
      b.w_packed=last; b.c=output; b.m=m; b.n=H; b.k=1280;
      b.tile=16; b.warps=8; b.alpha=1;
      OK(onecat_gemm_fp16_m8_packed(&b,st));
    };
    put(drops,{0});
    const int off=key++, on=key++;
    capture(off,[&]{run(false);});
    OK(onecat_graph_launch(graphs,off,st));
    auto ref = get(output,m*H);
    auto rid = get(ids,m*K);
    auto rw = get(weights,m*K);
    auto rr = get(routed,m*L);
    for (int t=0;t<m;++t) {
      double error=0, norm2=0;
      for (int i=t*L;i<(t+1)*L;++i) {
        double expected=reference[i];
        error+=std::pow(__half2float(rr[i])-expected,2);
        norm2+=expected*expected;
      }
      double relative=std::sqrt(error/norm2);
      std::printf("oracle rows=%d t=%d rel_L2=%.6g\n",m,t,relative);
      CHECK(relative<=.01);
    }
    capture(on,[&]{run(true);});
    auto logits = get(router,m*E);
    auto biases = get(bias,E);
    auto all = std::set<int>(rid.begin(),rid.end()).size();
    for (int t=0;t<m;++t) {
      std::vector<float> score(E);
      std::vector<int> order(E);
      std::iota(order.begin(),order.end(),0);
      for (int e=0;e<E;++e) score[e]=biases[e]+1.f/(1.f+std::exp(-logits[t*E+e]));
      std::stable_sort(order.begin(),order.end(),[&](int a,int b){return score[a]>score[b];});
      CHECK(std::equal(order.begin(),order.begin()+K,rid.begin()+t*K));
    }
    auto pairs=buf<float>(8*std::max(1,m-1));
    auto round=buf<int>(2*m);
    auto meta=buf<int>(4*m+5);
    auto sync=buf<int>(m+2);
    for (int cut=0;cut<(m<=4?m:1);++cut) {
      const int keep = m-cut;
      if (m>1 && m<=4) {
        int k=m-1;
        std::vector<float> data(8*k);
        for (int r=0;r<4;++r) for (int j=0;j<k;++j) {
          data[(r*k+j)*2]=4;
          data[(r*k+j)*2+1]=(r!=j ? -INFINITY : (j==keep-1 ? 0.f : 3.f));
        }
        put(pairs,data);
        std::vector<int> host(2*m,42);
        put(round,host);
        put(meta,std::vector<int>(4*m+5,0));
        OK(onecat_mtp_live_prefix(pairs,round,drops,k,.04f,true,st));
        CHECK(get(drops,1)[0]==cut && get(round,2*m)==host);
        OK(onecat_mtp_live_prefix(pairs,round,drops,k,.04f,false,st));
        OK(onecat_mtp_greedy_prep_sync(meta,round,sync,m,1,k,st));
        CHECK(get(sync,m+2)[m]==keep-1);
        CHECK(get(drops,1)[0]==cut);
      }
      // One graph reads every different cut. Start each case from poisoned scratch.
      int nonzero=0;
      for (int rep=0;rep<(small?1:20);++rep) {
        OK(onecat_memset_async(output,255,m*H*2,st));
        OK(onecat_memset_async(ws,255,wb,st));
        OK(onecat_memset_async(routed,255,m*L*2,st));
        OK(onecat_graph_launch(graphs,on,st));
        auto got=get(output,m*H);
        CHECK(!std::memcmp(got.data(),ref.data(),keep*H*2));
        CHECK(!std::memcmp(get(routed,m*L).data(),rr.data(),keep*L*2));
        CHECK(!std::memcmp(get(weights,m*K).data(),rw.data(),keep*K*4));
        auto actual=get(ids,m*K);
        for (int t=0;t<m*K;++t) CHECK(actual[t]==(t<keep*K?rid[t]:-1));
        for (int j=0;j<keep*H;++j) {
          CHECK(std::isfinite(__half2float(got[j])));
          nonzero += __half2float(got[j])!=0.f;
        }
        CHECK(nonzero>0);
      }
      auto used = std::set<int>(rid.begin(),rid.begin()+keep*K).size();
      std::printf("PASS rows=%d drop=%d words=%d nonzero=%d groups=%zu -> %zu saved_bytes=%zu\n",
                  m,cut,keep*H,nonzero,all,used,(all-used)*(L*I*17/16));
      if (bench) timing(off,on,"layer",m,cut);
    }
    if (m==4) {
      // Repeat a real embedding on the two sides of every cut. Also compare
      // the exact FP32 W2 slots passed to TP4's fused route-sum + allreduce.
      auto original=get(input,4*H);
      auto repeated=original;
      std::copy_n(original.begin(),H,repeated.begin()+3*H);
      put(input,repeated);
      OK(onecat_graph_launch(graphs,off,st));
      auto expected=get(output,4*H);
      auto experts=get(ids,4*K);
      CHECK(std::equal(experts.begin(),experts.begin()+K,experts.begin()+3*K));
      auto partials=buf<float>(4*K*L);
      run(false,partials);
      auto full=get(partials,4*K*L);
      CHECK(std::all_of(full.begin(),full.end(),[](float v){return std::isfinite(v);}));
      for (int cut=0;cut<=3;++cut) {
        put(drops,{cut});
        OK(onecat_graph_launch(graphs,on,st));
        CHECK(!std::memcmp(get(output,4*H).data(),expected.data(),(4-cut)*H*2));
        OK(onecat_memset_async(partials,255,4*K*L*4,st));
        run(true,partials);
        auto current=get(partials,4*K*L);
        CHECK(!std::memcmp(current.data(),full.data(),(4-cut)*K*L*4));
        CHECK(std::all_of(current.begin()+(4-cut)*K*L,current.end(),
                          [](float v){return std::isnan(v);}));
      }
      put(input,original);
      std::puts("PASS ten shared experts, all four cuts, intact deferred FP32 slots and untouched suffix");
    }
  }
}
} // namespace

int main(int argc,char** argv) try {
  CHECK(argc==3);
  std::string mode=argv[2];
  CHECK(mode=="check" || mode=="bench" || mode=="small");
  OK(onecat_session_create(0,&sess));
  if (mode=="bench") {
    char pci[32];
    CHECK(cudaDeviceGetPCIBusId(pci,sizeof(pci),0)==cudaSuccess);
    CHECK(nvmlInit_v2()==NVML_SUCCESS);
    CHECK(nvmlDeviceGetHandleByPciBusId_v2(pci,&meter)==NVML_SUCCESS);
    std::printf("Timing on PCI %s\n",pci);
  }
  st=onecat_session_compute_stream(sess);
  OK(onecat_graph_cache_create(sess,&graphs));
  auto input=load<half>(argv[1],"input",12*H);
  auto x=get(input,12*H);
  for (int j=0;j<12;++j) {
    double norm=0;
    for (int i=0;i<H;++i) norm+=std::pow(__half2float(x[j*H+i]),2);
    CHECK(norm>0);
    for (int i=0;i<H;++i) x[j*H+i]=__float2half(__half2float(x[j*H+i])*std::sqrt(H/norm));
  }
  put(input,x);
  head(argv[1],input,mode=="bench");
  layer(argv[1],input,mode=="bench",mode=="small");
  onecat_graph_cache_destroy(graphs);
  for (void* p:allocs) onecat_vram_free(sess,p);
  onecat_session_destroy(sess);
  if (mode=="bench") CHECK(nvmlShutdown()==NVML_SUCCESS);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr,"FAIL %s\n",e.what());
  return 1;
}
