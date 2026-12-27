// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Two consecutive GDP + latent MoE blocks on one V100 or a TP4 board.
// Build against the same SM70 library and CUDA headers as the engine.
// bash beside_index.sh PACK > offsets.tsv
// bench_moe_beside PACK offsets.tsv cpu   # creates offsets.tsv.fp32
// bench_moe_beside PACK offsets.tsv check|bytes|laps|long
// bench_moe_beside PACK offsets.tsv tp-check|tp-bytes|tp-laps
// ONECAT_M5_STATE_ONE and ONECAT_M5_SLIM_PUSH select the same kernels in both TP4 arms.
#include "onecat/comm.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"
#include "onecat/ops_norm_quant.h"
#include "onecat/ops_ssm.h"
#include "../../core/runtime/internal.hpp"
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using Words = std::vector<uint16_t>;
constexpr int H = 3072, L = 768, E = 512, I = 1024, Top = 10, Max = 12;
constexpr int Conv = 4224, Gate = 384, Stride = 4640, State = 6 * 64 * 128;
constexpr int InputSlots = Max / 4;
constexpr int Rows[] = {1, 2, 3, 4, 8, 12};

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

struct Pack {
  struct Range { size_t offset, bytes; };
  std::array<std::ifstream, 4> ranks;
  std::map<std::pair<int, std::string>, Range> index;
  int local = 0;
  Pack(const std::string& folder, const char* manifest) {
    for (int r = 0; r < 4; ++r) {
      ranks[r].open(folder + "/rank" + std::to_string(r) + ".1cw", std::ios::binary);
      ranks[r].exceptions(std::ios::badbit | std::ios::failbit);
    }
    std::ifstream in(manifest);
    int rank;
    std::string name;
    Range range{};
    while (in >> rank >> name >> range.offset >> range.bytes) {
      require(index.emplace(std::make_pair(rank, name), range).second, "duplicate " + name);
    }
    require(in.eof() && !index.empty(), "invalid pack manifest");
  }

  void read(const std::string& name, void* dst, size_t bytes, int rank = -1, size_t skip = 0) {
    if (rank < 0) {
      const bool shard = name.find(".attention.") != std::string::npos ||
                         name.find(".experts.") != std::string::npos ||
                         name.find(".shared_experts.") != std::string::npos ||
                         name.ends_with(".routed_expert_up_proj.weight");
      rank = shard ? local : 0;
    }
    const auto& range = index.at({rank, name});
    require(skip <= range.bytes && bytes <= range.bytes - skip, "bounds " + name);
    auto& input = ranks.at(rank);
    input.seekg(range.offset + skip);
    input.read(static_cast<char*>(dst), bytes);
  }

  Words embeddings(int first) {
    Words values(Max * H);
    read("embed_tokens.weight", values.data(), values.size() * 2, 0, first * H * 2);
    return values;
  }
};

bool identical(const Words& expected, const Words& result) {
  return !expected.empty() && expected == result &&
         std::any_of(expected.begin(), expected.end(), [](uint16_t x) { return x != 0; });
}

void check_judge(const Words& expected, const Words& stale, size_t last_row) {
  auto dropped = expected, flipped = expected, missing = expected;
  std::fill(dropped.end() - last_row, dropped.end(), 0);
  flipped.at(expected.size() / 2) ^= 1;
  missing.pop_back();
  require(identical(expected, expected) && !identical(expected, stale) &&
          !identical(expected, dropped) && !identical(expected, flipped) &&
          !identical(expected, missing) && !identical(expected, Words(expected.size())) &&
          !identical({}, {}), "inconclusive byte judge");
}

float fp32(uint16_t x) { return __half2float(__ushort_as_half(x)); }
float round16(float x) { return __half2float(__float2half_rn(x)); }
using Projection = std::array<float, L + E>;
using Reference = std::array<Projection, 2 * Max>;

// In the first read, all three residual streams hold the same embedding.
// Use row-major weights from disk and ordinary FP32 dot products, independent
// of the packed layout and of the GPU's reduction tree.
void cpu_projection(Pack& pack, const Words& matrix, const std::string& file) {
  Words norm(H);
  float gains[3]{};
  pack.read("layers.14.shortcut_moe_reader.read_logit", gains, sizeof(gains));
  pack.read("layers.14.shortcut_moe_pre_norm.weight", norm.data(), H * 2);
  for (auto& g : gains) g = round16(1.f / (1.f + std::exp(-g)));
  Reference ref{};
  for (int batch = 0; batch < 2; ++batch) {
    auto tokens = pack.embeddings(4096 + batch * Max);
    for (int r = 0; r < Max; ++r) {
      float ss = 0;
      std::array<float, H> x{};
      for (int j = 0; j < H; ++j) {
        for (float g : gains) x[j] += g * fp32(tokens[r * H + j]);
        x[j] = round16(x[j]);
        ss += x[j] * x[j];
      }
      const float rms = std::sqrt(ss / H + 1e-5f);
      for (int j = 0; j < H; ++j) x[j] = round16(x[j] / rms * fp32(norm[j]));
      auto& out = ref[batch * Max + r];
      for (int col = 0; col < L + E; ++col) {
        for (int j = 0; j < H; ++j) out[col] += x[j] * fp32(matrix[col * H + j]);
        require(std::isfinite(out[col]), "nonfinite CPU result");
      }
    }
  }
  std::ofstream save(file, std::ios::binary);
  save.exceptions(std::ios::badbit | std::ios::failbit);
  save.write(reinterpret_cast<const char*>(&ref), sizeof(ref));
  save.close();
  std::printf("FP32 reference %zu bytes\n", sizeof(ref));
}

void cpu(Pack& pack, const std::string& file) {
  check_judge(pack.embeddings(4096), pack.embeddings(4096 + Max), H);
  for (int layer : {14, 16}) {
    const auto key = "layers." + std::to_string(layer) + ".";
    Words weights((L + E + I) * H);
    for (int r = 0; r < 4; ++r)
      pack.read(key + "routed_expert_down_proj.weight", &weights.at(r * L/4 * H), L/4 * H * 2, r);
    pack.read(key + "gate.weight", &weights.at(L * H), E * H * 2);
    pack.read(key + "shared_experts.w1.weight", &weights.at((L + E) * H), I * H * 2);
    if (layer == 14) cpu_projection(pack, weights, file);
    // Every 16x16 packed tile belongs entirely to one of the two launches.
    for (int split : {0, L + E}) {
      int width = split ? I : L + E;
      for (int row = 0; row < width; ++row)
        for (int col = 0; col < H; col += 16) {
          const int tile = (row / 16) * H * 16 + col * 16 + (row % 16) * 16;
          require(tile + 16 <= width * H &&
                  tile + split * H == ((split + row) / 16) * H * 16 + col * 16 + row % 16 * 16,
                  "split crosses packed tile");
        }
    }
  }
  for (int n : Rows) {
    require((n - 1) * Stride + Conv + Gate + 6 + 18 <= n * Stride, "projection row");
    require(n * Top * (2 * I + 4 * L) + 3 * 512 < (1 << 20), "expert workspace");
    require(n <= 4 || n % 4 == 0, "verify group");
  }
  std::puts("CPU OK packed slices, shapes and byte judge (stale, last row, bit, length, zero, empty)");
}

void ok(cudaError_t err, int line) {
  if (err != cudaSuccess)
    throw std::runtime_error(std::to_string(line) + " " + cudaGetErrorString(err));
}
void ok(OnecatStatus err, int line) {
  if (err != ONECAT_OK)
    throw std::runtime_error(std::to_string(line) + " " + onecat_last_error());
}
#define CHECK(call) ok((call), __LINE__)

bool flag(const char* name) {
  const char* v = std::getenv(name);
  if (!v || !std::strcmp(v, "0")) return false;
  require(!std::strcmp(v, "1"), std::string(name) + " must be 0 or 1");
  return true;
}

struct Options {
  bool single, slim;
};

struct Device {
  const Options options;
  int rank;
  OnecatComm comm{};
  OnecatSession session{};
  OnecatStream main{}, side{};
  OnecatEvent fork{}, join{};
  std::vector<void*> buffers;
  explicit Device(int r = 0, Options opts = {}) : options(opts), rank(r) {
    CHECK(cudaSetDevice(rank));
    require(onecat_abi_version() == ONECAT_ABI_VERSION, "library ABI");
    CHECK(onecat_session_create(rank, &session));
    main = onecat_session_compute_stream(session);
    CHECK(onecat_stream_create(session, 0, &side));
    CHECK(onecat_event_create(session, false, &fork));
    CHECK(onecat_event_create(session, false, &join));
  }
  ~Device() {
    cudaSetDevice(rank);
    if (comm) onecat_comm_destroy(comm);
    for (auto p : buffers) cudaFree(p);
    onecat_event_destroy(fork);
    onecat_event_destroy(join);
    onecat_stream_destroy(side);
    onecat_session_destroy(session);
  }
  template<class T = uint16_t>
  T* alloc(size_t n) {
    T* p{};
    CHECK(cudaMalloc(reinterpret_cast<void**>(&p), sizeof(T) * n));
    buffers.push_back(p);
    CHECK(cudaMemsetAsync(p, 0, sizeof(T) * n, main->stream));
    return p;
  }
  template<class T>
  T* upload(const std::vector<T>& data) {
    auto p = alloc<T>(data.size());
    CHECK(cudaMemcpyAsync(p, data.data(), sizeof(T) * data.size(), cudaMemcpyHostToDevice, main->stream));
    CHECK(onecat_stream_sync(main));
    return p;
  }
  void signal(OnecatStream src, OnecatStream dst, OnecatEvent event) {
    CHECK(onecat_event_record(event, src));
    CHECK(onecat_stream_wait_event(dst, event));
  }
};

struct Matrix {
  uint16_t* data;
  int n, k, tile;
  OnecatGemmFp16M8PackedDesc desc(const void* a, void* out, int m) const {
    OnecatGemmFp16M8PackedDesc d{};
    d.a = a;
    d.w_packed = data;
    d.c = out;
    d.m = m;
    d.n = n;
    d.k = k;
    d.tile = tile;
    d.warps = 8;
    d.alpha = 1;
    return d;
  }
  void linear(const void* a, void* out, int m, OnecatStream stream) const {
    auto d = desc(a, out, m);
    CHECK(onecat_gemm_fp16_m8_packed(&d, stream));
  }
};

struct Loader {
  Device& gpu;
  Pack& pack;
  std::string key;
  template<class T = uint16_t>
  T* get(const std::string& name, size_t n) {
    std::vector<T> host(n);
    pack.read(key + name, host.data(), n * sizeof(T));
    return gpu.upload(host);
  }
  Matrix packed(const Words& words, int n, int k, int tile = 16) {
    require(words.size() == size_t(n * k), "matrix shape");
    const void* src = gpu.upload(words);
    auto dst = gpu.alloc(words.size());
    CHECK(onecat_fp16_pack_m8_concat(&src, &n, 1, dst, k, tile, gpu.main));
    return {dst, n, k, tile};
  }
  Matrix projection() {
    Words host(Stride * H);
    int offset = 0;
    for (auto [part, width] : std::initializer_list<std::pair<const char*, int>>{
        {"wq",768}, {"wk",2304}, {"wv",1152}, {"wo_gate",384}, {"w_decay",6}, {"w_beta",18}}) {
      pack.read(key + "attention." + part + ".weight", &host.at(offset * H), width * H * 2);
      offset += width;
    }
    return packed(host, Stride, H);
  }
  Matrix output() {
    Words host(H * Gate);
    pack.read(key + "attention.wo.weight", host.data(), host.size() * 2);
    return packed(host, H, Gate, 32);
  }
  Matrix router() {
    Words host((L + E + I) * H);
    for (int r = 0; r < 4; ++r)
      pack.read(key + "routed_expert_down_proj.weight", &host.at(r * L/4 * H), L/4 * H * 2, r);
    pack.read(key + "gate.weight", &host.at(L * H), E * H * 2);
    pack.read(key + "shared_experts.w1.weight", &host.at((L + E) * H), I * H * 2);
    return packed(host, L + E + I, H);
  }
  Matrix close() {
    Words host(H * 1280), shared(H * I), up(H * L/4);
    pack.read(key + "shared_experts.w2.weight", shared.data(), shared.size() * 2);
    pack.read(key + "routed_expert_up_proj.weight", up.data(), up.size() * 2);
    for (int i = 0; i < H; ++i) {
      std::copy_n(&shared.at(i * I), I, &host.at(i * 1280));
      std::copy_n(&up.at(i * L/4), L/4, &host.at(i * 1280 + I));
    }
    return packed(host, H, 1280);
  }
  OnecatMoeMxfp4PrepackDesc experts(const std::string& w, int n, int k, void* scratch) {
    auto codes = get<uint8_t>("experts." + w + ".weight", E * n * k / 2);
    auto scales = get<uint8_t>("experts." + w + ".weight_scale", E * n * k / 32);
    OnecatMoeMxfp4PrepackDesc d{codes, scales, gpu.alloc<float>(E), scratch,
                                64u << 20, E, n, k};
    CHECK(onecat_moe_mxfp4_qpn_prepack(gpu.session, &d, gpu.main));
    return d;
  }
};

struct Read {
  float* logit;
  uint16_t* norm;
  Read(Loader l, bool shortcut) :
      logit(l.get<float>(shortcut ? "shortcut_moe_reader.read_logit" :
                                    "attention_connection.reader.read_logit", 3)),
      norm(l.get(shortcut ? "shortcut_moe_pre_norm.weight" : "attention_norm.weight", H)) {}
};

struct Input {
  Read norm, shortcut;
  explicit Input(Loader l) : norm(l, false), shortcut(l, true) {}
};

struct Scratch {
  Device& gpu;
  uint16_t* input = gpu.alloc(Max * H);
  uint16_t* streams = gpu.alloc(Max * 3 * H);
  uint16_t* n1 = gpu.alloc(Max * H);
  uint16_t* n2 = gpu.alloc(Max * H);
  uint16_t* update = gpu.alloc(Max * H);
  uint16_t* qkv = gpu.alloc(Max * Stride);
  uint16_t* conv = gpu.alloc(Max * Conv);
  float* tmp = gpu.alloc<float>(Max * Gate);
  uint16_t* out = gpu.alloc(Max * Gate);
  int* slots = gpu.alloc<int>(Max);
  int* dest = gpu.alloc<int>(Max);
  int* starts = gpu.alloc<int>(Max + 1);
  void* prepack = gpu.alloc<uint8_t>(64u << 20);
  unsigned* done = gpu.alloc<unsigned>(InputSlots * 6);
  int* drops = gpu.alloc<int>(1);
  int seqs = 0;
  bool prefix = false;
  int states = 0, residuals = 0, routes = 0;
  void wide(const OnecatWideResDesc& d) {
    if (gpu.comm && d.update) {
      OnecatCommWideResDesc push{
          d.streams_in, d.streams_out, d.update, d.write_logit, d.retention_logit,
          d.read_logit1, d.norm_weight1, d.out1, d.read_logit2, d.norm_weight2,
          d.out2, d.num_tokens, d.num_streams, d.hidden_size, d.max_forget, d.eps1, d.eps2};
      if (gpu.options.slim) {
        CHECK(onecat_comm_1stage_push_wide_res_rmsnorm_fp16_slim(gpu.comm, &push, gpu.main));
        ++residuals;
      } else {
        CHECK(onecat_comm_1stage_push_wide_res_rmsnorm_fp16(gpu.comm, &push, gpu.main));
      }
    } else {
      CHECK(onecat_wide_res_write_read_rmsnorm_fp16(&d, gpu.main));
    }
  }
  void shape(int n) {
    seqs = (n + 3) / 4;
    int s[Max]{}, d[Max]{}, q[Max + 1]{};
    for (int i = 0; i < seqs; ++i) s[i] = i;
    // A shorter preceding shape must never seed a later sequence's input.
    for (int i = 0; i < n; ++i) d[i] = InputSlots + i;
    for (int i = 0; i <= seqs; ++i) q[i] = i * n / seqs;
    CHECK(cudaMemcpy(slots, s, sizeof(s), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dest, d, sizeof(d), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(starts, q, sizeof(q), cudaMemcpyHostToDevice));
    CHECK(cudaDeviceSynchronize());
  }
  void read(int n, const Input& inputs, const void* upd = nullptr,
            const float* w = nullptr, const float* ret = nullptr) {
    OnecatWideResDesc d{streams, upd ? streams : nullptr, upd, nullptr, w, ret,
                        inputs.norm.logit, inputs.norm.norm, n1, inputs.shortcut.logit,
                        inputs.shortcut.norm, n2, n, 3, H, .1f, 1e-5f, 1e-5f};
    wide(d);
  }
};

enum class Order { Serial, RouteFirst, MixerFirst, AfterProjection };
constexpr const char* Names[] = {"serial", "route", "mixer", "after_projection"};
enum class Fault { None, Shortcut, Mixer, Shared, LastRow, Routed };

struct Block {
  Scratch& s;
  Device& gpu;
  Input input;
  Matrix qkv, out, router, close;
  OnecatGdpStepDesc gdp{};
  OnecatMoeMxfp4LatentDesc moe{};
  OnecatWideResDesc shared_read{};
  OnecatRmsNormDesc norm{};
  float *write, *ret;
  uint16_t* shared;
  float* deferred = nullptr;
  cudaGraphNode_t sum{};

  Block(Scratch& sc, Loader l)
      : s(sc), gpu(sc.gpu), input(l), qkv(l.projection()), out(l.output()), router(l.router()),
        close(l.close()), write(l.get<float>("ffn_connection.writer.write_logit", 3)),
        ret(l.get<float>("ffn_connection.writer.discount.retention_logit", 3)),
        shared(gpu.alloc(Max * I)) {
    if (gpu.comm) deferred = gpu.alloc<float>(Max * Top * L);
    Words conv(Conv * 4);
    l.pack.read(l.key + "attention.q_conv1d.weight", conv.data(), 768 * 8);
    l.pack.read(l.key + "attention.k_conv1d.weight", &conv.at(768 * 4), 2304 * 8);
    l.pack.read(l.key + "attention.v_conv1d.weight", &conv.at(3072 * 4), 1152 * 8);
    gdp = {s.qkv, s.qkv + Conv, s.qkv + Conv + Gate, s.qkv + Conv + Gate + 6,
           gpu.upload(conv), nullptr, l.get<float>("attention.decay.A_log", 6),
           l.get<float>("attention.decay.dt_bias", 6), l.get("attention.o_norm.weight", Gate),
           gpu.alloc((Max + InputSlots) * Conv * 3), gpu.alloc<float>((Max + InputSlots) * State),
           s.slots, s.dest, s.starts, s.conv, s.tmp, s.out,
           0, 0, 6, 6, 128, 64, 3, 4, Stride, Stride, Stride, Stride, Gate,
           1e-5f, 1e-6f, 0.f, true, false, true};
    auto w1 = l.experts("w1", I, L, s.prepack);
    auto w2 = l.experts("w2", L, I, s.prepack);
    auto ids = gpu.alloc<int>(Max * Top);
    auto weights = gpu.alloc<float>(Max * Top);
    moe = {gpu.alloc(Max * L), w1.codes_inout, w1.scales_inout, w1.gscales_out,
           w2.codes_inout, w2.scales_inout, w2.gscales_out, ids, weights,
           gpu.alloc(Max * L), gpu.alloc<uint8_t>(1u << 20), 1u << 20, 0, E, Top, L, I,
           16.f, 0, false, false, gpu.alloc<float>(Max * E), l.get<float>("router_biases", E),
           ids, weights, 3.16f};
    shared_read = {s.streams, s.streams, s.update, nullptr,
        l.get<float>("attention_connection.writer.write_logit", 3),
        l.get<float>("attention_connection.writer.discount.retention_logit", 3),
        l.get<float>("ffn_connection.reader.read_logit", 3), l.get("ffn_norm.weight", H),
        s.n1, nullptr, nullptr, nullptr, 0, 3, H, .1f, 1e-5f, 1e-5f};
    norm = {moe.output, nullptr, nullptr, nullptr, l.get("routed_expert_norm.weight", L),
            gpu.alloc(Max * L), 0, 0, L, 1e-5f, false};
  }

  // The local decode path writes FP32 W2 to the aligned region right after
  // W1. Use exactly that address for the deferred path (I * sizeof(half)
  // is a multiple of 256). The original sum then reads the same slots.
  float* partials(int n) const {
    if (deferred) return deferred;
    return reinterpret_cast<float*>(static_cast<uint16_t*>(moe.workspace) + n * Top * I);
  }

  void route(int n, OnecatStream stream, bool fused) {
    auto d = router.desc(s.n2, nullptr, n);
    void* outputs[] = {const_cast<void*>(moe.hidden_states),
                       const_cast<float*>(moe.router_logits_fp32), shared};
    const int widths[] = {L, E, I};
    d.outputs = outputs;
    d.n_list = widths;
    d.num_outs = fused ? 3 : 2;
    d.n = fused ? L + E + I : L + E;
    d.out_fp32 = 2;
    if (fused) {
      d.a1 = s.n1;
      d.k0 = L + E;
      d.clamp_limit = 16.f;
    }
    CHECK(onecat_gemm_fp16_m8_packed_split(&d, stream));
    auto m = moe;
    m.num_tokens = n;
    m.defer_route_sum = gpu.comm || !fused;
    if (m.defer_route_sum) m.output = partials(n);
    if (s.prefix)
      CHECK(onecat_moe_mxfp4_qpn_latent_prefix(&m, s.drops, stream));
    else
      CHECK(onecat_moe_mxfp4_qpn_latent_forward(&m, stream));
  }

  // The library exposes its one-card sum only as the last kernel of the
  // non-deferred call. Reuse that very node's parameters on the main stream
  // after the join. No sum or peer operation is submitted to the side.
  void local_sum(bool serial, int n) {
    cudaStreamCaptureStatus status{};
    cudaGraph_t graph{};
    const cudaGraphNode_t* deps{};
    size_t count{};
    auto stream = gpu.main->stream;
    CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &deps, &count));
    require(status == cudaStreamCaptureStatusActive && count == (serial ? 1u : 2u),
            "unexpected capture dependencies");
    if (serial) sum = deps[0];
    cudaKernelNodeParams p{};
    CHECK(cudaGraphKernelNodeGetParams(sum, &p));
    require(p.gridDim.x == L / 32 && p.gridDim.y == unsigned(n) && p.blockDim.x == 32 &&
            p.kernelParams && *static_cast<float**>(p.kernelParams[0]) == partials(n),
            "expected local route sum and W2 layout");
    if (!serial) {
      cudaGraphNode_t node{};
      CHECK(cudaGraphAddKernelNode(&node, graph, deps, count, &p));
      CHECK(cudaStreamUpdateCaptureDependencies(stream, &node, 1, cudaStreamSetCaptureDependencies));
    }
  }

  void run(int n, Order order, const Input& next, Fault fault = Fault::None) {
    auto main = gpu.main;
    const bool serial = order == Order::Serial;
    if (fault == Fault::Shortcut) CHECK(cudaMemsetAsync(s.n2, 0, n * H * 2, main->stream));
    if (order == Order::AfterProjection) qkv.linear(s.n1, s.qkv, n, main);
    if (!serial) gpu.signal(main, gpu.side, gpu.fork);
    if (order == Order::RouteFirst) route(n, gpu.side, false);
    if (order != Order::AfterProjection) qkv.linear(s.n1, s.qkv, n, main);
    gdp.num_tokens = n;
    gdp.num_seqs = s.seqs;
    if (gpu.options.single) {
      auto step = gdp;
      step.qkv_conv_scratch = s.done;
      CHECK(onecat_gdp_forward_single(gpu.session, &step, main));
      ++s.states;
    } else {
      CHECK(onecat_gdp_forward(gpu.session, &gdp, main));
    }
    out.linear(s.out, s.update, n, main);
    if (fault == Fault::Mixer) CHECK(cudaMemsetAsync(s.update, 0, n * H * 2, main->stream));
    shared_read.num_tokens = n;
    s.wide(shared_read);
    if (serial) {
      route(n, main, true);
    } else {
      // Same Tile=16 and eight warps as the triple, even with N=1024.
      Matrix sw1{router.data + (L + E) * H, I, H, router.tile};
      auto d = sw1.desc(s.n1, shared, n);
      d.clamp_limit = 16.f;
      CHECK(onecat_gemm_fp16_m8_packed(&d, main));
      if (order != Order::RouteFirst) route(n, gpu.side, false);
      if (fault == Fault::Shared) CHECK(cudaMemsetAsync(shared, 0, n * I * 2, main->stream));
      if (fault == Fault::LastRow)
        CHECK(cudaMemsetAsync(shared + (n-1) * I, 0, I * 2, main->stream));
      if (fault == Fault::Routed)
        CHECK(cudaMemsetAsync(partials(n), 0, n * Top * L * 4, gpu.side->stream));
      gpu.signal(gpu.side, main, gpu.join);
    }
    if (gpu.comm) {
      OnecatCommMoeRouteSumRmsNormDesc push{
          deferred, moe.expert_ids, moe.expert_weights, norm.weight, norm.output, n, E, Top, L, 1e-5f};
      if (gpu.options.slim) {
        CHECK(onecat_comm_1stage_push_moe_route_sum_rms_norm_fp16_slim(gpu.comm, &push, main));
        ++s.routes;
      } else {
        CHECK(onecat_comm_1stage_push_moe_route_sum_rms_norm_fp16(gpu.comm, &push, main));
      }
    } else {
      local_sum(serial, n);
      norm.num_tokens = n;
      CHECK(onecat_rms_norm_fp16(&norm, main));
    }
    auto d = close.desc(shared, s.update, n);
    d.a1 = static_cast<uint16_t*>(norm.output) + gpu.rank * L/4;
    d.k0 = I;
    d.k1 = L/4;
    d.a1_row_stride = L;
    CHECK(onecat_gemm_fp16_m8_packed(&d, main));
    s.read(n, next, s.update, write, ret);
  }
};

struct Graph {
  cudaGraph_t graph{};
  cudaGraphExec_t exec{};
  ~Graph() {
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
  }
  void capture(Scratch& s, Block& a, Block& b, const Input& last, int n, Order order,
               Fault fault = Fault::None) {
    auto main = s.gpu.main;
    s.states = s.residuals = s.routes = 0;
    CHECK(cudaStreamBeginCapture(main->stream, cudaStreamCaptureModeRelaxed));
    CHECK(onecat_wide_res_init_fp16(s.input, s.streams, n, 3, H, main));
    s.read(n, a.input);
    a.run(n, order, b.input, fault);
    b.run(n, order, last);
    CHECK(cudaStreamEndCapture(main->stream, &graph));
    require(s.states == (s.gpu.options.single ? 2 : 0) &&
            s.residuals == (s.gpu.options.slim ? 4 : 0) &&
            s.routes == (s.gpu.options.slim ? 2 : 0), "wrong pair of kernels captured");
    CHECK(cudaGraphInstantiateWithFlags(&exec, graph, 0));
  }
  float time(cudaStream_t stream, int rounds) const {
    cudaEvent_t start{}, stop{};
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaEventRecord(start, stream));
    for (int j = 0; j < rounds; ++j) CHECK(cudaGraphLaunch(exec, stream));
    CHECK(cudaEventRecord(stop, stream));
    CHECK(cudaEventSynchronize(stop));
    float ms{};
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return ms * 1000 / rounds;
  }
};

template<class T>
std::vector<T> fetch(const void* ptr, size_t n) {
  std::vector<T> data(n);
  CHECK(cudaMemcpy(data.data(), ptr, sizeof(T) * n, cudaMemcpyDeviceToHost));
  return data;
}

void reference(const Block& b, int n) {
  auto weights = fetch<float>(b.moe.expert_weights, n * Top);
  auto ids = fetch<int>(b.moe.expert_ids, n * Top);
  auto down = fetch<float>(b.partials(n), n * Top * L);
  auto out = fetch<uint16_t>(b.moe.output, n * L);
  for (int i = 0; i < n; ++i) {
    std::array<bool, E> seen{};
    float total = 0;
    for (int k = 0; k < Top; ++k) {
      const int pos = i * Top + k;
      int id = ids[pos];
      require(id >= 0 && id < E && !seen[id] && weights[pos] > 0, "top 10");
      seen[id] = true;
      total += weights[pos];
    }
    require(std::abs(total - 3.16f) < 1e-4f, "routed scale");
    for (int j = 0; j < L; ++j) {
      float val = 0;
      for (int k = 0; k < Top; ++k) {
        int slot = i * Top + k;
        val = std::fma(weights[slot], down[slot * L + j], val);
      }
      require(std::isfinite(val) && __half_as_ushort(__float2half_rn(val)) == out[i * L + j],
              "FP32 route sum");
    }
  }
}

Words snapshot(Scratch& s, Block& a, Block& b, int n, int cut = 0) {
  if (s.gpu.options.single) {
    auto counters = fetch<unsigned>(s.done, InputSlots * 6);
    require(std::all_of(counters.begin(), counters.end(), [](auto x) { return x == 0; }),
            "state counters were not released");
  }
  Words result;
  auto append = [&](const void* p, int size, bool fp16 = true) {
    auto w = fetch<uint16_t>(p, size);
    if (fp16) {
      require(std::none_of(w.begin(), w.end(), [](auto x) { return (x & 0x7c00) == 0x7c00; }),
              "NaN/Inf in output");
      require(std::any_of(w.begin(), w.end(), [](auto x) { return (x & 0x7fff) != 0; }),
              "all zero output");
    }
    result.insert(result.end(), w.begin(), w.end());
  };
  for (auto bptr : {&a, &b}) {
    const auto& block = *bptr;
    append(block.moe.hidden_states, n * L);
    append(block.moe.router_logits_fp32, n * E * 2, false);
    append(block.moe.expert_ids, n * Top * 2, false);
    append(block.moe.expert_weights, n * Top * 2, false);
    // Only live routes have W1 and W2 results. Invalid IDs must mask poisoned partials.
    int keep = n - cut;
    append(block.moe.workspace, keep * Top * I);
    append(block.partials(n), keep * Top * L * 2, false);
    if (s.prefix) {
      auto ids = fetch<int>(block.moe.expert_ids, n * Top);
      auto weights = fetch<float>(block.moe.expert_weights, n * Top);
      auto norm = fetch<uint16_t>(block.norm.output, n * L);
      for (int i = 0; i < keep * Top; ++i)
        require(ids[i] >= 0 && ids[i] < E && weights[i] > 0, "lost live route");
      for (int i = keep * Top; i < n * Top; ++i)
        require(ids[i] == -1 && weights[i] == 0, "dropped route still active");
      for (int i = keep * L; i < n * L; ++i)
        require((norm[i] & 0x7fff) == 0, "dropped route contributed to output");
    }
    if (!s.gpu.comm) append(block.moe.output, n * L);
    append(block.norm.output, n * L);
    append(block.shared, n * I);
    append(static_cast<uint16_t*>(block.gdp.conv_state) + InputSlots * Conv * 3, n * Conv * 3);
    append(static_cast<float*>(block.gdp.ssm_state) + InputSlots * State, n * State * 2, false);
  }
  append(s.streams, 3 * n * H);
  append(s.n1, n * H);
  append(s.n2, n * H);
  return result;
}

void verify_projection(const Block& b, int n, const Projection* ref) {
  auto hidden = fetch<uint16_t>(b.moe.hidden_states, n * L);
  auto logits = fetch<float>(b.moe.router_logits_fp32, n * E);
  for (int start : {0, L}) {
    double err = 0, scale = 0;
    for (int r = 0; r < n; ++r) {
      for (int j = 0; j < (start ? E : L); ++j) {
        const double value = start ? logits[r * E + j] : fp32(hidden[r * L + j]);
        const double want = ref[r][start + j];
        err += (value - want) * (value - want);
        scale += want * want;
      }
    }
    double rel = std::sqrt(err / scale);
    std::printf("FP32 rows=%d cols=%d relative_l2=%.7g\n", n, start ? E : L, rel);
    require(scale > 0 && rel <= .003, "FP32 projection");
  }
}

void validate(const std::array<Graph,4>& graphs, Scratch& s, Block& a, Block& b,
              int n, int repeats, const Words& inputs, const Words& changed, const Reference& ref) {
  Words previous;
  for (const auto* batch : {&inputs, &changed}) {
    auto stream = s.gpu.main->stream;
    CHECK(cudaMemcpyAsync(s.input, batch->data(), n * H * 2, cudaMemcpyHostToDevice, stream));
    Words expected;
    for (int g = 0; g < 4; ++g) {
      for (int j = 0; j < repeats; ++j) {
        CHECK(cudaMemsetAsync(s.n2, 255, n * H * 2, stream));
        CHECK(cudaMemsetAsync(s.streams, 255, 6 * n * H, stream));
        for (auto block : {&a, &b}) {
          CHECK(cudaMemsetAsync(block->shared, 255, n * I * 2, stream));
          CHECK(cudaMemsetAsync(block->moe.output, 255, n * L * 2, stream));
          CHECK(cudaMemsetAsync(block->moe.workspace, 255, n * Top * (2 * I + 4 * L), stream));
        }
        CHECK(cudaGraphLaunch(graphs[g].exec, stream));
        CHECK(cudaStreamSynchronize(stream));
        auto got = snapshot(s, a, b, n);
        if (!g && !j) {
          verify_projection(a, n, &ref[batch == &inputs ? 0 : Max]);
          reference(a, n);
          reference(b, n);
          expected = std::move(got);
          if (!previous.empty()) check_judge(expected, previous, H);
        } else if (!identical(expected, got)) {
          auto it = std::mismatch(expected.begin(), expected.end(), got.begin(), got.end());
          throw std::runtime_error("mismatch " + std::string(Names[g]) +
                                   " word " + std::to_string(it.first - expected.begin()));
        }
      }
    }
    previous = std::move(expected);
  }
  auto nonzero = std::count_if(previous.begin(), previous.end(), [](auto x){ return x != 0; });
  std::printf("BYTES rows=%d words16=%zu nonzero=%zu repeats=%d inputs=2 orders=3 FP32-sums=ok\n",
              n, previous.size(), size_t(nonzero), repeats);
}

void check_faults(Scratch& s, Block& a, Block& b, const Input& last, int n) {
  auto stream = s.gpu.main->stream;
  const auto expected = fetch<uint16_t>(s.n1, n * H);
  for (auto fault : {Fault::Shortcut, Fault::Mixer, Fault::Shared, Fault::LastRow, Fault::Routed}) {
    Graph bad;
    bad.capture(s, a, b, last, n, Order::RouteFirst, fault);
    CHECK(cudaGraphLaunch(bad.exec, stream));
    CHECK(cudaStreamSynchronize(stream));
    require(!identical(expected, fetch<uint16_t>(s.n1, n * H)),
            "inconclusive: undetected graph fault " + std::to_string(int(fault)));
  }
  std::puts("5/5 faulty graphs changed the next block input");
}

void measure(const std::array<Graph,4>& graphs, Scratch& s, Block& a, Block& b, int n,
             int rounds) {
  constexpr int Laps = 4;
  auto stream = s.gpu.main->stream;
  auto expected = snapshot(s, a, b, n);
  for (int g = 1; g < 4; ++g) {
    float min_old = INFINITY, max_old = 0, min_gain = INFINITY;
    for (int lap = 0; lap < Laps; ++lap) {
      float times[2]{};
      for (int turn = 0; turn < 2; ++turn) {
        const int arm = (lap + turn) % 2;
        const auto& graph = graphs[arm ? g : 0];
        graph.time(stream, 16);
        times[arm] = graph.time(stream, rounds);
        require(times[arm] > 0 && std::isfinite(times[arm]) &&
                identical(expected, snapshot(s, a, b, n)), "timed output");
      }
      float gain = times[0] - times[1];
      min_gain = std::min(gain, min_gain);
      min_old = std::min(min_old, times[0]);
      max_old = std::max(max_old, times[0]);
      std::printf("PAIR rows=%d fork=%s lap=%d rounds=%d old_us=%.3f new_us=%.3f gain_us=%.3f\n",
                  n, Names[g], lap+1, rounds, times[0], times[1], gain);
    }
    std::printf("BAND rows=%d fork=%s worst_gain=%.3f spread=%.3f %s\n",
                n, Names[g], min_gain, max_old - min_old,
                min_gain > max_old - min_old ? "WIN" : "NOT_SHOWN");
  }
}

// One graph per schedule and rank. The six pushes in each graph all stay
// on the main stream. Each rank waits only on local events at the two joins.
struct RankPair {
  Device& gpu;
  Scratch s;
  Block a, b;
  Input last;
  std::array<Graph,2> graphs;
  Words expected;
  RankPair(Device& dev, Pack& p) : gpu(dev), s{dev},
      a(s, {dev, p, "layers.14."}), b(s, {dev, p, "layers.16."}),
      last({dev, p, "layers.18."}) {}
  ~RankPair() { cudaSetDevice(gpu.rank); }

  void capture(int n, bool prefix) {
    CHECK(cudaSetDevice(gpu.rank));
    for (auto& g : graphs) {
      if (g.exec) CHECK(cudaGraphExecDestroy(g.exec));
      if (g.graph) CHECK(cudaGraphDestroy(g.graph));
      g.exec = nullptr;
      g.graph = nullptr;
    }
    s.prefix = prefix;
    s.shape(n);
    graphs[0].capture(s, a, b, last, n, Order::Serial);
    graphs[1].capture(s, a, b, last, n, n <= 4 ? Order::RouteFirst : Order::MixerFirst);
  }

  void reset(int n, const Words& batch, int cut) {
    CHECK(cudaSetDevice(gpu.rank));
    auto stream = gpu.main->stream;
    CHECK(cudaMemcpyAsync(s.input, batch.data(), n * H * 2, cudaMemcpyHostToDevice, stream));
    if (s.prefix) CHECK(cudaMemcpyAsync(s.drops, &cut, sizeof(cut), cudaMemcpyHostToDevice, stream));
    for (auto block : {&a, &b}) {
      CHECK(cudaMemsetAsync(block->deferred, 255, n * Top * L * 4, stream));
      CHECK(cudaMemsetAsync(block->shared, 255, n * I * 2, stream));
      CHECK(cudaMemsetAsync(block->norm.output, 255, n * L * 2, stream));
    }
    CHECK(cudaStreamSynchronize(stream));
  }
};

void board(Pack& p, const Reference& ref, const std::string& mode, Options options) {
  std::puts("TP4 GDP 14+16, full NVLink, inputs made from embeddings 4096..4119");
  std::array<std::unique_ptr<Device>,4> cards;
  OnecatSession sessions[4]{};
  OnecatComm comms[4]{};
  for (int r = 0; r < 4; ++r) {
    cards[r] = std::make_unique<Device>(r, options);
    sessions[r] = cards[r]->session;
  }
  CHECK(onecat_comm_create_local_p2p(sessions, 4, comms));
  for (int r = 0; r < 4; ++r) {
    cards[r]->comm = comms[r];
    require(onecat_comm_has_nvlink_p2p(comms[r]), "TP4 requires NVLink");
  }
  const auto one = p.embeddings(4096), two = p.embeddings(4096 + Max);
  std::array<std::unique_ptr<RankPair>,4> ranks;
  for (int r = 0; r < 4; ++r) {
    CHECK(cudaSetDevice(r));
    p.local = r;
    ranks[r] = std::make_unique<RankPair>(*cards[r], p);
    CHECK(onecat_stream_sync(cards[r]->main));
  }
  for (int n : Rows) {
    if (mode == "tp-check" && n != 1 && n != 4 && n != Max) continue;
    for (auto& rank : ranks) rank->capture(n, false);
    Words untrimmed;
    auto run = [&](int arm, int reps, const Words& batch, bool reference_run, int cut = 0) {
      for (auto& rank : ranks) rank->reset(n, batch, cut);
      std::array<std::thread,4> workers;
      std::array<float,4> times{};
      std::barrier ready(4);
      for (int r = 0; r < 4; ++r) {
        workers[r] = std::thread([&, r] {
          CHECK(cudaSetDevice(r));
          ready.arrive_and_wait();
          times[r] = ranks[r]->graphs[arm].time(cards[r]->main->stream, reps);
        });
      }
      for (auto& w : workers) w.join();
      Words first;
      for (auto& rank : ranks) {
        CHECK(cudaSetDevice(rank->gpu.rank));
        auto got = snapshot(rank->s, rank->a, rank->b, n, cut);
        if (reference_run) {
          verify_projection(rank->a, n, &ref[&batch == &one ? 0 : Max]);
          rank->expected = std::move(got);
        } else {
          require(identical(rank->expected, got), "TP4 byte mismatch at rank " +
                  std::to_string(rank->gpu.rank));
        }
        auto next = fetch<uint16_t>(rank->s.n1, n * H);
        if (first.empty()) first = std::move(next);
        else require(identical(first, next), "inconsistent next input between ranks");
      }
      if (ranks[0]->s.prefix) {
        require(untrimmed.size() == first.size() &&
                std::equal(first.begin(), first.begin() + (n-cut)*H, untrimmed.begin()),
                "live rows differ from the untrimmed serial result");
      } else if (reference_run) {
        untrimmed = std::move(first);
      }
      return *std::max_element(times.begin(), times.end());
    };
    for (auto batch : {&one, &two}) {
      run(0, 1, *batch, true);
      run(1, mode == "tp-bytes" ? 20 : 1, *batch, false);
    }
    std::printf("TP4 rows=%d words16_per_rank=%zu two inputs matched all ranks\n",
                n, ranks[0]->expected.size());
    if (mode == "tp-bytes" && n == 4) {
      run(1, 1000, two, false);
      std::puts("TP4 rows=4 matched after 1000 consecutive replays");
    }
    if (n == 4 && mode != "tp-laps") {
      for (auto& rank : ranks) rank->capture(n, true);
      for (int cut : {0, 3, 1, 2}) {
        run(0, 1, two, true, cut);
        run(1, mode == "tp-bytes" ? 20 : 1, two, false, cut);
        std::printf("TP4 rows=4 dropped=%d live prefix matched untrimmed, all ranks\n", cut);
      }
    }
    if (mode != "tp-laps") continue;
    run(0, 32, two, false);
    run(1, 32, two, false);
    float fastest = INFINITY, slowest = 0, gain = INFINITY;
    for (int lap = 0; lap < 4; ++lap) {
      float t[2]{};
      for (int turn = 0; turn < 2; ++turn) {
        int arm = (lap + turn) % 2;
        t[arm] = run(arm, 160, two, false);
        require(t[arm] > 0 && std::isfinite(t[arm]), "invalid TP4 time");
      }
      std::printf("TP4 rows=%d lap=%d rounds=160 old_us=%.3f new_us=%.3f gain_us=%.3f\n",
                  n, lap + 1, t[0], t[1], t[0]-t[1]);
      fastest = std::min(fastest, t[0]);
      slowest = std::max(slowest, t[0]);
      gain = std::min(gain, t[0]-t[1]);
    }
    std::printf("TP4 rows=%d worst_gain=%.3f spread=%.3f %s\n",
                n, gain, slowest-fastest, gain > slowest-fastest ? "WIN" : "NOT_SHOWN");
  }
}
}  // namespace

int main(int argc, char** argv) try {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  require(argc == 4, "expected PACK offsets.tsv cpu|join-cpu|check|bytes|laps|long|tp-check|tp-bytes|tp-laps");
  Pack pack(argv[1], argv[2]);
  const std::string mode = argv[3];
  const std::string file = std::string(argv[2]) + ".fp32";
  const Options options{flag("ONECAT_M5_STATE_ONE"), flag("ONECAT_M5_SLIM_PUSH")};
  if (mode == "join-cpu" || mode.starts_with("tp-"))
    std::printf("Both arms STATE_ONE=%d SLIM_PUSH=%d\n", options.single, options.slim);
  if (mode == "join-cpu") require(options.single && options.slim, "JOIN requires both switches");
  if (mode == "cpu" || mode == "join-cpu") {
    cpu(pack, file);
    return 0;
  }
  const bool tp = mode == "tp-check" || mode == "tp-bytes" || mode == "tp-laps";
  require(tp || mode == "check" || mode == "bytes" || mode == "laps" || mode == "long", "mode");
  Reference ref{};
  std::ifstream input(file, std::ios::binary);
  require(bool(input.read(reinterpret_cast<char*>(&ref), sizeof(ref))) && input.peek() == EOF,
          "missing or incomplete CPU reference");
  if (tp) {
    board(pack, ref, mode, options);
    return 0;
  }
  Device gpu;
  Scratch scratch{gpu};
  Block a(scratch, {gpu, pack, "layers.14."});
  Block b(scratch, {gpu, pack, "layers.16."});
  Input last({gpu, pack, "layers.18."});
  auto first = pack.embeddings(4096), second = pack.embeddings(4096 + Max);
  CHECK(onecat_stream_sync(gpu.main));
  std::puts("TP4 rank0 weights, local sums, GDP 14+16, made from embeddings 4096..4119");
  for (int n : Rows) {
    if (mode == "check" && n != 1 && n != Max) continue;
    scratch.shape(n);
    std::array<Graph,4> graphs;
    for (int g = 0; g < 4; ++g)
      graphs[g].capture(scratch, a, b, last, n, static_cast<Order>(g));
    validate(graphs, scratch, a, b, n, mode == "bytes" ? 20 : 1, first, second, ref);
    if (n == 4 && mode == "bytes") check_faults(scratch, a, b, last, n);
    if (mode == "laps" || mode == "long")
      measure(graphs, scratch, a, b, n, mode == "long" ? 512 : 160);
  }
  CHECK(cudaDeviceSynchronize());
  return 0;
} catch (const std::exception& err) {
  std::fprintf(stderr, "FAIL %s\n", err.what());
  return 1;
}
