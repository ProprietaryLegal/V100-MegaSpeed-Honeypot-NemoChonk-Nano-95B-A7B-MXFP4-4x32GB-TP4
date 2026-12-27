// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Replay on four GPUs with the engine collectives (board-edges, board-bytes, board-time,
// board-time-one, board-time-fp16-wide for recorded trunk rows 8 and 12)
// or on one GPU with serial shards, rank-major buffers and local top-k + merge.
// tools/v2/extract_dsa_replay.sh PACK DIR, then test_dsa_decode_replay DIR MODE [03-mix_in.bin].
// An optional raw FP16 recording selects layer 5 for both codecs, never the drafter.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <pthread.h>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "onecat/comm.h"
#include "onecat/ops.h"
#include "onecat/ops_attention_decode.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

namespace {
using H = __half;
constexpr int R = 4, D = 3072, Q = 1024, K = 2048, P = 16;
constexpr int contexts[] = {100, 2047, 2048, 2049, 8192, 131072, 262144};
constexpr int batches[] = {1, 2, 3, 4, 8, 12};
#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
#define CU(x) do { const auto rc = (x); if (rc != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(rc)); REQUIRE(rc == cudaSuccess); } } while (0)
#define ST(x) do { const auto rc = (x); if (rc != ONECAT_OK) { std::fprintf(stderr, "%s\n", onecat_last_error()); REQUIRE(rc == ONECAT_OK); } } while (0)

struct Pool {
  std::vector<void*> items;
  template<typename T> T* alloc(size_t n) {
    T* p;
    CU(cudaMalloc(&p, n * sizeof(T)));
    items.push_back(p);
    CU(cudaMemset(p, 0xff, n * sizeof(T)));
    return p;
  }
  template<typename T> T* put(const std::vector<T>& v) {
    auto p = alloc<T>(v.size());
    CU(cudaMemcpy(p, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice));
    return p;
  }
  ~Pool() { for (auto p : items) CU(cudaFree(p)); }
};
template<typename T> std::vector<T> read(const T* p, size_t n) {
  std::vector<T> v(n);
  CU(cudaMemcpy(v.data(), p, n*sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}

std::vector<H> tensor(const std::string& dir, bool draft, int r, const char* name, size_t n) {
  const auto file = dir + "/" + std::to_string(r) +
      (draft ? ".mtp.layers.0.attention." : ".layers.5.attention.") + name;
  std::ifstream in(file, std::ios::binary | std::ios::ate);
  if (!in || in.tellg() != std::streamoff(n*sizeof(H))) {
    std::fprintf(stderr, "Missing or mis-sized %s\n", file.c_str());
    std::exit(3);
  }
  std::vector<H> v(n);
  in.seekg(0);
  REQUIRE(in.read(reinterpret_cast<char*>(v.data()), n*sizeof(H)));
  return v;
}

// Independent FP32 reference, using the checkpoint's norm parameters.
std::vector<float> norm(const std::vector<H>& x, const std::vector<H>& w,
                        const std::vector<H>& b) {
  const int d = int(w.size());
  REQUIRE(!x.empty() && x.size() % d == 0 && w.size() == b.size());
  std::vector<float> y(x.size());
  for (size_t row = 0; row < x.size(); row += d) {
    float mu = 0, var = 0;
    for (int i = 0; i < d; ++i) mu += __half2float(x[row+i]);
    mu /= d;
    for (int i = 0; i < d; ++i) {
      const float v = __half2float(x[row+i]) - mu;
      var += v*v;
    }
    const float inv = 1.f / std::sqrt(var/d + 1.e-6f);
    for (int i = 0; i < d; ++i)
      y[row+i] = (__half2float(x[row+i])-mu)*inv*__half2float(w[i]) + __half2float(b[i]);
  }
  return y;
}

struct Shape {
  int m, ctx, seqs, pages, slots, stride;
  std::vector<int> bt, seq, pos, len;
  Shape(int rows, int n) : m(rows), ctx(n), seqs((rows+3)/4), pages((n+P-1)/P),
      slots(((pages+R-1)/R + 2*seqs)*P), stride((n+63)/64*64),
      bt(seqs*pages), seq(m), pos(m), len(seqs,n) {
    for (int s=0; s<seqs; ++s) {
      for (int b=0; b<pages; ++b)
        bt[s*pages+b] = b + (b >= pages-2 ? s*R*2 : 0);
    }
    for (int t=0; t<m; ++t) {
      seq[t]=t/4;
      pos[t]=n-std::min(m,4)+t%4;
    }
  }
  int block(int t) const { return bt.at(seq.at(t)*pages + pos.at(t)/P); }
  int slot(int t) const { return block(t)/R*P + pos.at(t)%P; }
};

// Exercise page ownership, lane permutations, odd pairs and partial final warps
// before using a GPU. Each score pair must be written once inside the live range.
void check_addresses(const Shape& a) {
  for (int t=0; t<a.m; ++t) REQUIRE(a.slot(t)>=0 && a.slot(t)<a.slots);
  for (int s=0; s<a.seqs; ++s) for (int r=0; r<R; ++r) {
    std::vector<int> lb;
    for (int b=0; b<a.pages; ++b)
      if (a.bt.at(s*a.pages+b)%R==r) lb.push_back(b);
    const int n = int(lb.size())*P, rows=std::min(4,a.m-s*4);
    std::vector<int> hit(rows*n);
    for (int c=0; c<n; c+=32) for (int lane=0; lane<32; ++lane) {
      const int i=(lane&3)+((lane&16)>>2), q=(lane>>2)&3;
      const int in=c+q*8+2*(i&1)+((i>>1)&1)+(i&4);
      const int out=c+q*8+2*(lane&1)+((lane&16)>>2);
      if (in<n) REQUIRE(a.bt.at(s*a.pages+lb.at(in/P))/R*P+in%P < a.slots);
      if (out<n) for (int t=(lane>>1)&1; t<rows; t+=2) {
        ++hit.at(t*n+out);
        ++hit.at(t*n+out+1);
      }
    }
    REQUIRE(std::all_of(hit.begin(),hit.end(),[](int x){return x==1;}));
  }
}

struct Weights {
  Pool pool;
  H *input[R], *output[R], *query, *qw, *qb, *kw, *kb;
  std::vector<H> hw, hb;
  Weights(const std::string& dir, bool draft, OnecatStream st, int rank=-1) {
    auto get = [&](const char* name, size_t n, int rank=0) {
      return pool.put(tensor(dir,draft,rank,name,n));
    };
    hw=tensor(dir,draft,0,"indexer.q_input_norm.weight",D);
    hb=tensor(dir,draft,0,"indexer.q_input_norm.bias",D);
    qw=pool.put(hw); qb=pool.put(hb);
    kw=get("indexer.k_norm.weight",128); kb=get("indexer.k_norm.bias",128);
    auto pack = [&](const void** src, const int* sizes, int count, int k, int tile) {
      const int n = std::accumulate(sizes, sizes + count, 0);
      auto p=pool.alloc<H>(n*k);
      // Poison, upload and D2D concatenation use the default stream. The
      // engine's nonblocking compute stream has no implicit dependency on it.
      CU(cudaStreamSynchronize(nullptr));
      ST(onecat_fp16_pack_m8_concat(src,sizes,count,p,k,tile,st));
      ST(onecat_stream_sync(st));
      const auto packed=read(p,n*k);
      constexpr int lanes[16]={0,1,2,3,8,9,10,11,4,5,6,7,12,13,14,15};
      for (int part=0, row=0;part<count;++part) {
        auto original=read(static_cast<const H*>(src[part]),sizes[part]*k);
        for (int i=0;i<sizes[part];++i,++row) {
          const int slot=tile==8 ? row%8 : lanes[row%16];
          for(int j=0;j<k;j+=16) {
            const int offset=(row/tile*k+j)*tile+slot*16;
            REQUIRE(!std::memcmp(&packed[offset],&original[i*k+j],16*sizeof(H)));
          }
        }
      }
      return p;
    };
    const void* query_src=get("indexer.wq_b.weight",512*D);
    const int width=512;
    query=pack(&query_src,&width,1,D,8);
    auto wk=get("wk.weight",256*D), wv=get("wv.weight",256*D);
    auto ik=get("indexer.wk.weight",128*D), iw=get("indexer.weights_proj.weight",4*D);
    auto pad=pool.put(std::vector<H>(12*D,__float2half(0.f)));
    for (int r=0; r<R; ++r) {
      if(rank>=0 && r!=rank) continue;
      auto qkv=pool.alloc<H>((Q+512)*D);
      auto q=get("wq.weight",Q*D,r);
      CU(cudaMemcpy(qkv,q,Q*D*2,cudaMemcpyDeviceToDevice));
      CU(cudaMemcpy(qkv+Q*D,wk,256*D*2,cudaMemcpyDeviceToDevice));
      CU(cudaMemcpy(qkv+(Q+256)*D,wv,256*D*2,cudaMemcpyDeviceToDevice));
      const void* parts[]={qkv,qkv+Q*D,ik,iw,pad};
      const int sizes[]={Q,512,128,4,12};
      input[r]=pack(parts,sizes,5,D,16);
      const void* wo=get("wo.weight",D*Q,r);
      output[r]=pack(&wo,&D,1,Q,16);
    }
    ST(onecat_stream_sync(st));
  }
};

struct Cache {
  int8_t* codes;
  float *scale, *ks, *vs;
  uint8_t *k,*v;
  void init(Pool& pool, int slots, bool fp8, std::mt19937& gen) {
    std::vector<int8_t> c(slots*128);
    for (auto& v : c) v=int(gen()%255)-127;
    codes=pool.put(c);
    std::vector<float> sc(slots*2);
    for (auto& v:sc) v=(gen()%199==0 ? 9.e-8f : (10+gen()%90)*0.0002f);
    scale=pool.put(sc);
    ks=vs=nullptr;
    if (fp8) {
      ks=pool.put(std::vector<float>(slots,1.f/64));
      vs=pool.put(std::vector<float>(slots,1.f/128));
    }
    auto history=[&](){
      std::vector<uint8_t> v(slots*256*(fp8?1:2));
      for(size_t i=0; i<v.size(); i+=4) {
        const unsigned bits=gen() & (fp8 ? 0xf7f7f7f7u : 0xbbffbbffu);
        std::memcpy(v.data()+i,&bits,4);
      }
      return pool.put(v);
    };
    k=history(); v=history();
  }
};

struct Board {
  OnecatComm comm[R]{};
  std::vector<int> ids[R];
  float elapsed[R]{};
  pthread_barrier_t barrier;
  Board() { REQUIRE(!pthread_barrier_init(&barrier,nullptr,R)); }
  ~Board() { REQUIRE(!pthread_barrier_destroy(&barrier)); }
  void meet() {
    const auto rc=pthread_barrier_wait(&barrier);
    REQUIRE(rc==0 || rc==PTHREAD_BARRIER_SERIAL_THREAD);
  }
};

struct Replay {
  Pool pool;
  Board* const board;
  const int first, ranks;
  OnecatSession sess;
  OnecatStream st;
  const Weights& w;
  const Shape a;
  const bool fp8, dense;
  const int m, peer, bytes;
  Cache cache[R];
  int *bt,*seq,*pos,*len,*lb,*count,*picks;
  H *x,*q,*gathered,*kv,*ik,*pad,*qn,*iq,*scores,*attn,*out;
  float* weights;
  uint64_t* pairs;
  uint8_t *parts,*received,*scratch;
  static constexpr int workspace = 2*1024*1024;

  Replay(OnecatSession s, const Weights& wt, int rows, int n, bool use_fp8, bool causal,
         Board* mesh, int rank)
      : board(mesh), first(rank), ranks(mesh?1:R),
        sess(s), st(onecat_session_compute_stream(s)), w(wt), a(rows,n),
        fp8(use_fp8), dense(causal), m(rows), peer(m*(Q*2+4*4)), bytes(fp8?256:512) {
    std::mt19937 gen(n+rows+first);
    for(int r=first;r<first+ranks;++r) cache[r].init(pool,a.slots,fp8,gen);
    bt=pool.put(a.bt); seq=pool.put(a.seq); pos=pool.put(a.pos); len=pool.put(a.len);
    lb=pool.alloc<int>(a.bt.size()); count=pool.alloc<int>(a.seqs);
    x=pool.alloc<H>(m*D); q=pool.alloc<H>(R*m*Q);
    gathered=board?pool.alloc<H>(R*m*Q):q;
    kv=pool.alloc<H>(m*512); ik=pool.alloc<H>(m*132); pad=pool.alloc<H>(m*12);
    qn=pool.alloc<H>(m*D); iq=pool.alloc<H>(m*512); weights=pool.alloc<float>(m*4);
    scores=pool.alloc<H>(R*m*a.stride); pairs=pool.alloc<uint64_t>(R*m*K);
    picks=pool.alloc<int>(m*K); parts=pool.alloc<uint8_t>(R*R*peer);
    received=board?pool.alloc<uint8_t>(R*peer):nullptr;
    attn=pool.alloc<H>(R*m*Q); out=pool.alloc<H>(R*m*D);
    scratch=pool.alloc<uint8_t>(workspace);
    CU(cudaDeviceSynchronize());
  }
  void meet() const { if(board) board->meet(); }
  bool owns(int t) const { return !board || a.block(t)%R==first; }
  void activate(const std::vector<H>& recorded, bool capture) {
    std::vector<H> made;
    if (recorded.empty()) {
      std::mt19937 gen(capture ? 734 : 981);
      std::normal_distribution<float> normal;
      made.resize(m*D);
      for(auto& v:made) v=__float2half(normal(gen));
    }
    const auto& src=recorded.empty()?made:recorded;
    REQUIRE(src.size()>=size_t(m*D));
    const auto offset=capture ? 0 : src.size()-m*D;
    CU(cudaMemcpy(x,src.data()+offset,m*D*sizeof(H),cudaMemcpyHostToDevice));
    CU(cudaStreamSynchronize(nullptr));
  }
  void project(const H* src,const H* mat,H* dst,int n,int k,int tile) {
    OnecatGemmFp16M8PackedDesc g{};
    g.a=src; g.w_packed=mat; g.c=dst; g.m=m; g.n=n; g.k=k;
    g.tile=tile; g.warps=8; g.alpha=1.f;
    ST(onecat_gemm_fp16_m8_packed(&g,st));
  }

  void layer(bool slim) {
    const auto codec=fp8 ? ONECAT_KV_FP8_E4M3 : ONECAT_KV_FP16;
    for (int r=first; r<first+ranks; ++r) {
      void* dst[]={q+r*m*Q,kv,ik,ik+m*128,pad};
      const int sizes[]={Q,512,128,4,12};
      OnecatGemmFp16M8PackedDesc g{};
      g.a=x; g.w_packed=w.input[r]; g.outputs=dst; g.n_list=sizes;
      g.num_outs=5; g.m=m; g.n=1680; g.k=D; g.tile=16; g.warps=8; g.alpha=1.f;
      ST(onecat_gemm_fp16_m8_packed_split(&g,st));
      auto& c=cache[r];
      OnecatDcpMqaKvWriteDesc v{kv,kv+256,c.k,c.v,c.ks,c.vs,bt,seq,pos,
                               m,512,512,1,256,a.pages,P,R,r,0,0,codec,0.f};
      OnecatLayerNormDesc l{x,w.qw,w.qb,qn,m,D,1.e-6f};
      OnecatDsaIndexerPrepDesc p{ik,w.kw,w.kb,dense?nullptr:ik+128*m,
        c.codes,c.scale,dense?nullptr:weights,bt,seq,pos,m,dense?0:4,a.pages,P,
        R,r,0,0,1.e-6f,dense?0.f:std::pow(512.f,-0.5f)};
      if (slim) {
        ST(onecat_dsa_decode_prep(&v,&p,dense?nullptr:&l,st));
      } else {
        ST(onecat_dcp_mqa_kv_write(&v,st));
        if (!dense) ST(onecat_layernorm_fp16(&l,st));
      }
      if (!dense) project(qn,w.query,iq,512,D,8);
      if (!slim) ST(onecat_dsa_indexer_prep_int8(&p,st));
      if (dense) continue;
      OnecatMlaIndexInt8Desc d{};
      d.q_idx_fp16=iq; d.k_idx_cache_i8=c.codes; d.k_idx_scales_fp32=c.scale;
      d.q_weights_fp32=weights; d.block_table=bt; d.token_to_seq=seq; d.positions=pos;
      d.out_scores_fp16=scores+r*m*a.stride; d.out_owned_lb=lb; d.out_owned_counts=count;
      d.num_seqs=a.seqs; d.num_rows=m; d.idx_heads=4; d.page_size_comp=P;
      d.max_blocks_per_seq=d.max_owned_blocks=a.pages;
      d.ratio=1; d.max_comp_len=a.ctx; d.score_stride=a.stride; d.dcp_size=R; d.dcp_rank=r;
      d.q_is_ag_layout=slim && m<=4 ? ONECAT_MLA_INDEX_SLIM : 0;
      ST(onecat_attn_mla_index_score_int8_dcp(sess,&d,st));
      OnecatMlaTopkLocalDesc t{d.out_scores_fp16,seq,pos,lb,count,nullptr,nullptr,
                              pairs+r*m*K,m,a.stride,a.pages,P,1,1,0,K};
      if (board) {
        t.out_pairs_u64=nullptr;
        t.out_topk_i32=picks;
        ST(onecat_attn_mla_index_topk_direct(board->comm[r],&t,st));
      } else {
        ST(onecat_attn_mla_index_topk_local(&t,st));
      }
    }
    if (board) {
      ST(onecat_comm_all_gather(board->comm[first],q+first*m*Q,gathered,m*Q,ONECAT_DTYPE_FP16,st));
    } else if (!dense) {
      OnecatMlaTopkMergeDesc merged{pairs,picks,m,R,K,0};
      ST(onecat_attn_mla_index_topk_merge(&merged,st));
    }
    for (int r=first; r<first+ranks; ++r) {
      auto& c=cache[r];
      auto dst=parts+r*R*peer;
      OnecatDcpTokenSparseMqaDesc d{gathered,c.k,c.v,c.ks,c.vs,bt,dense?nullptr:picks,seq,len,pos,
        dst,reinterpret_cast<float*>(dst+m*Q*2),scratch,workspace,peer,a.seqs,m,
        std::min(m,4),K,dense?-1:K,a.pages,4,1,256,P,R,r,0,0,1,0.0625f,codec};
      ST(onecat_attn_dcp_token_sparse_mqa(&d,st));
      if (board)
        ST(onecat_comm_all_to_all(board->comm[r],dst,received,peer/2,ONECAT_DTYPE_FP16,st));
    }
    for (int r=first; r<first+ranks; ++r) {
      auto src=board?received:parts+r*peer;
      OnecatDcpLseCombineDesc comb{};
      comb.out_partials=src; comb.lse_partials=reinterpret_cast<float*>(src+m*Q*2);
      comb.output=attn+r*m*Q; comb.peer_stride_bytes=ranks*peer; comb.num_tokens=m;
      comb.num_q_heads=4; comb.head_dim=256; comb.num_shards=R;
      ST(onecat_attn_dcp_lse_combine(&comb,st));
      project(attn+r*m*Q,w.output[r],out+r*m*D,D,Q,16);
    }
  }

  // Poison all changed outputs before each arm. The two graphs use the very same buffers.
  void poison() {
    ST(onecat_stream_sync(st));
    for (int t=0;t<m;++t) {
      if(!owns(t)) continue;
      auto& c=cache[a.block(t)%R];
      const int s=a.slot(t);
      CU(cudaMemset(c.k+s*bytes,0xff,bytes));
      CU(cudaMemset(c.v+s*bytes,0xff,bytes));
      CU(cudaMemset(c.codes+s*128,0xff,128));
      CU(cudaMemset(c.scale+s*2,0xff,8));
      if (fp8) { CU(cudaMemset(c.ks+s,0xff,4)); CU(cudaMemset(c.vs+s,0xff,4)); }
    }
    CU(cudaMemset(qn,0xff,m*D*2)); CU(cudaMemset(weights,0xff,m*4*4));
    CU(cudaMemset(scores,0xff,R*m*a.stride*2)); CU(cudaMemset(picks,0xff,m*K*4));
    CU(cudaMemset(out,0xff,R*m*D*2));
    CU(cudaDeviceSynchronize());
    meet();
  }
  using Snapshot = std::array<std::vector<uint8_t>,7>;
  void check_keys() {
    // The index projection is replicated, so the final rank's raw keys
    // are also the input for every other rank's cache entry.
    const auto ref=norm(read(ik,m*128),read(w.kw,128),read(w.kb,128));
    for (int t=0;t<m;++t) {
      if(!owns(t)) continue;
      const auto& c=cache[a.block(t)%R];
      const int slot=a.slot(t);
      const auto code=read(c.codes+slot*128,128);
      const auto scale=read(c.scale+slot*2,2);
      for(int i=0;i<128;++i) {
        const float s=scale[i/64], v=ref[t*128+i];
        REQUIRE(s>0 && std::isfinite(s));
        // Half a quantization step plus FP16 rounding and FP32 summation.
        REQUIRE(std::abs(code[i]*s-v) <= 0.501f*s+0.001f*std::abs(v)+2.e-5f);
      }
    }
  }
  Snapshot snapshot() {
    ST(onecat_stream_sync(st));
    Snapshot b;
    auto save = [&](int i,const void* ptr,size_t size) {
      auto v=read(static_cast<const uint8_t*>(ptr),size);
      b[i].insert(b[i].end(),v.begin(),v.end());
    };
    for (int t=0;t<m;++t) {
      if(!owns(t)) continue;
      auto& c=cache[a.block(t)%R];
      const int s=a.slot(t);
      save(0,c.k+s*bytes,bytes); save(0,c.v+s*bytes,bytes);
      if (fp8) { save(0,c.ks+s,4); save(0,c.vs+s,4); }
      save(1,c.codes+s*128,128); save(1,c.scale+s*2,8);
    }
    if (!dense) {
      const auto ref=norm(read(x,m*D),w.hw,w.hb);
      const auto result=read(qn,m*D);
      for (int i=0;i<m*D;++i)
        REQUIRE(std::abs(__half2float(result[i])-ref[i]) <= 0.001f*std::abs(ref[i])+2.e-5f);
      save(2,qn,m*D*2); save(2,weights,m*4*4);
      save(3,scores+first*m*a.stride,ranks*m*a.stride*2);
      const auto ids=read(picks,m*K);
      if(board) board->ids[first]=ids;
      meet();
      for (int t=0;t<m;++t) {
        std::vector<bool> seen(a.ctx);
        int live=0;
        for(int r=0;r<(board?R:1);++r) for(int j=0;j<K;++j) {
          const int id=(board?board->ids[r]:ids)[t*K+j];
          if (id==-1) continue;
          REQUIRE(id>=0 && id<=a.pos[t] && !seen.at(id));
          if(board) REQUIRE(a.bt[a.seq[t]*a.pages+id/P]%R==r);
          seen[id]=true; ++live;
        }
        REQUIRE(live==std::min(K,a.pos[t]+1));
      }
      meet();
      save(4,picks,m*K*4);
    }
    save(5,attn+first*m*Q,ranks*m*Q*2); save(6,out+first*m*D,ranks*m*D*2);
    const auto y=read(out+first*m*D,ranks*m*D);
    int nonzero=0;
    for(auto v:y) { REQUIRE(std::isfinite(__half2float(v))); nonzero+=__half2float(v)!=0; }
    REQUIRE(nonzero>0);
    return b;
  }
};

int mismatch(const Replay::Snapshot& a, const Replay::Snapshot& b) {
  for (size_t i=0;i<a.size();++i) if (a[i]!=b[i]) return int(i);
  return -1;
}

enum class Timing { Off, Sweep, SingleRow, WideFp16 };

void run(Replay& b, Timing timing, bool small, bool spoil, const std::vector<H>& recorded) {
  const bool time = timing != Timing::Off;
  OnecatGraphCache graphs;
  ST(onecat_graph_cache_create(b.sess,&graphs));
  size_t nodes[2]={};
  b.activate(recorded,true);
  for (int arm : {0,1}) {
    b.meet();
    b.layer(arm);
    ST(onecat_stream_sync(b.st));
    b.meet();
    ST(onecat_graph_begin_capture(graphs,b.st));
    b.layer(arm);
    cudaGraph_t graph=nullptr;
    cudaStreamCaptureStatus status;
    CU(cudaStreamGetCaptureInfo(onecat::detail::unwrap_stream(b.st),&status,nullptr,&graph));
    REQUIRE(status==cudaStreamCaptureStatusActive && graph);
    CU(cudaGraphGetNodes(graph,nullptr,&nodes[arm]));
    ST(onecat_graph_end_capture(graphs,arm+1,b.st));
  }
  REQUIRE(nodes[0]==nodes[1]+b.ranks*(b.dense?1:2));
  auto launch=[&](int arm) { ST(onecat_graph_launch(graphs,arm+1,b.st)); };
  b.activate(recorded,false);
  b.poison(); launch(0);
  const auto expected=b.snapshot();
  b.check_keys();
  size_t compared=0, nonzero=0;
  for(auto& v:expected) {
    compared+=v.size();
    nonzero+=std::count_if(v.begin(),v.end(),[](uint8_t x){return x!=0;});
  }
  REQUIRE(compared && nonzero);
  if (spoil) {
    // Five distinct wrong writes, in bounds. Each must fail the ordinary comparison.
    for(int i=0;i<5;++i) {
      b.poison(); launch(1); ST(onecat_stream_sync(b.st));
      const int t=b.m-1, s=b.a.slot(t);
      auto& c=b.cache[b.a.block(t)%R];
      switch(i) {
        case 0: CU(cudaMemset(c.v+s*b.bytes,0,b.bytes)); break;
        case 1: CU(cudaMemset(c.scale+2*s+1,0,4)); break;
        case 2: CU(cudaMemset(b.weights+t*4,0,16)); break;
        case 3: CU(cudaMemset(b.scores,0,128)); break;
        case 4: CU(cudaMemset(b.out,0,R*b.m*D*2-2)); break;
      }
      REQUIRE(mismatch(expected,b.snapshot())==(i==4?6:i));
    }
    std::puts("rejected 5/5 damaged writes");
  }
  for (int rep=0;rep<(small||time?1:20);++rep) {
    b.poison(); launch(1);
    const int diff=mismatch(expected,b.snapshot());
    if(diff>=0) {
      std::fprintf(stderr,"changed group %d (KV, index, norm, scores, picks, attention, out)\n",diff);
      std::exit(1);
    }
  }
  std::printf("PASS rows=%d ctx=%d %s %s bytes=%zu nonzero=%zu nodes=%zu->%zu first=%d\n",b.m,b.a.ctx,
              b.fp8?"FP8":"FP16",b.dense?"dense":"sparse",compared,nonzero,nodes[0],nodes[1],b.first);
  if (time) {
    cudaEvent_t begin,end;
    CU(cudaEventCreate(&begin)); CU(cudaEventCreate(&end));
    // The first one-row measurement can include the card leaving its idle clock.
    const int iters = timing == Timing::WideFp16 ? 8192 :
                      timing == Timing::SingleRow ? 4096 : b.board ? 1536 : 512;
    const int warmup = b.board || timing == Timing::SingleRow ? 4096 : 256;
    if (!b.first) std::printf("warmup=%d replays/arm=%d\n", warmup, iters);
    b.meet();
    for (int i=0;i<warmup;++i) launch(i&1);
    for (int lap=0;lap<3;++lap) {
      float us[2];
      for (int side=0;side<2;++side) {
        const int arm=side^(lap&1);
        for(int i=0;i<8;++i) launch(arm);
        ST(onecat_stream_sync(b.st));
        b.meet();
        CU(cudaEventRecord(begin,onecat::detail::unwrap_stream(b.st)));
        for(int i=0;i<iters;++i) launch(arm);
        CU(cudaEventRecord(end,onecat::detail::unwrap_stream(b.st))); CU(cudaEventSynchronize(end));
        float ms;
        CU(cudaEventElapsedTime(&ms,begin,end));
        us[arm]=ms*1000/(iters*b.ranks);
        if(b.board) {
          b.board->elapsed[b.first]=us[arm];
          b.meet();
          us[arm]=*std::max_element(b.board->elapsed,b.board->elapsed+R);
        }
        REQUIRE(mismatch(expected,b.snapshot())==-1);
      }
      if(!b.first) std::printf("lap %s %d %d %.4f %.4f us/%s\n",b.fp8?"FP8":"FP16",b.m,lap,us[0],us[1],b.board?"layer":"shard");
    }
    CU(cudaEventDestroy(begin)); CU(cudaEventDestroy(end));
  }
  b.meet();
  onecat_graph_cache_destroy(graphs);
}
} // namespace

int main(int argc,char** argv) {
  std::setvbuf(stdout,nullptr,_IOLBF,0);
  for(int m:batches) for(int n:contexts) check_addresses(Shape(m,n));
  std::puts("CPU checked 42 page and fragment shapes");
  if (argc==1) return 0;
  REQUIRE(argc==3 || argc==4);
  const std::string arg=argv[2];
  const bool distributed=arg.rfind("board-",0)==0;
  const auto mode=distributed?arg.substr(6):arg;
  const bool small=mode=="edges", sync=mode=="sync";
  const auto timing = mode=="time-fp16-wide" ? Timing::WideFp16 :
                      mode=="time-one" ? Timing::SingleRow :
                      mode=="time" ? Timing::Sweep : Timing::Off;
  REQUIRE(small || timing!=Timing::Off || sync || mode=="bytes");
  if(timing==Timing::WideFp16) REQUIRE(distributed && argc==4);
  std::vector<H> recorded;
  if (argc==4) {
    std::ifstream input(argv[3],std::ios::binary|std::ios::ate);
    REQUIRE(input);
    const std::streamoff bytes=input.tellg();
    constexpr std::streamoff row=D*sizeof(H);
    REQUIRE(bytes>=12*row && bytes%row==0);
    recorded.resize(bytes/sizeof(H));
    input.seekg(0);
    REQUIRE(input.read(reinterpret_cast<char*>(recorded.data()),bytes));
    for (auto v:recorded) REQUIRE(std::isfinite(__half2float(v)));
    std::printf("Recorded layer 5 FP8 and FP16, last M of %zu rows from %s\n",recorded.size()/D,argv[3]);
  } else {
    std::puts("Made activations, real layer 5 FP8 and MTP FP16 weights");
  }
  std::printf("TP4 %s, made cache history\n",distributed?"NVLink direct top-k":"shards serial");
  OnecatSession sess[R]{};
  Board board;
  const int devices=distributed?R:1;
  for(int r=0;r<devices;++r) ST(onecat_session_create(r,&sess[r]));
  if(distributed) {
    ST(onecat_comm_create_local_p2p(sess,R,board.comm));
    for(auto c:board.comm) REQUIRE(onecat_comm_has_nvlink_p2p(c));
  }
  auto worker=[&](int rank) {
    CU(cudaSetDevice(rank));
    for (int layer=0;layer<(mode=="bytes" || !recorded.empty()?3:2);++layer) {
      if (layer==1 && !recorded.empty()) continue;
      if (timing==Timing::WideFp16 && layer!=2) continue;
      const bool fp8=layer==0;
      if (!rank && layer==2) std::puts("Additional FP16 trunk cases");
      Weights w(argv[1],layer==1,onecat_session_compute_stream(sess[rank]),distributed?rank:-1);
      for(int m:batches) for(int n:contexts) {
        if(timing!=Timing::Off && n!=131072) continue;
        if(timing==Timing::SingleRow && m!=1) continue;
        if(timing==Timing::WideFp16 && m!=8 && m!=12) continue;
        if(small && !((m==1 && n==100) || ((m==4 || m==12) && n==262144))) continue;
        if(sync && !(m==3 && n==2049)) continue;
        for(bool dense:{true,false}) {
          if (dense && n>K) continue;
          Replay replay(sess[rank],w,m,n,fp8,dense,distributed?&board:nullptr,rank);
          run(replay,timing,small||sync,!distributed && mode=="bytes" && fp8 && m==4 && n==8192,recorded);
        }
      }
    }
  };
  if(distributed) {
    std::vector<std::thread> threads;
    for(int r=0;r<R;++r) threads.emplace_back(worker,r);
    for(auto& thread:threads) thread.join();
    for(auto c:board.comm) onecat_comm_destroy(c);
  } else {
    worker(0);
  }
  for(int r=0;r<devices;++r) onecat_session_destroy(sess[r]);
  std::puts("PASS replay complete");
}
