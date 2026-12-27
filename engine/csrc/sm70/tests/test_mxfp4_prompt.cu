// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// No arguments: check the descriptor and the exact-size sweep on the CPU.
// With a TP4 rank's raw MXFP4 layer in real.bin (concatenate W1, W1 scales,
// W2, W2 scales from the .1cw arena, before QPN packing), run --ref on a CPU,
// then --mem, --check and --time with the same file and fp32.bin on the GPU.
#include "moe_nvfp4_fixture.cuh"

#include <algorithm>
#include <array>
#include <barrier>
#include <cmath>
#include <memory>
#include <thread>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {
constexpr int H = 768, I = 1024, M = 4096, E = 512, K = 10;
constexpr size_t Matrix = size_t(E) * I * H / 2;
constexpr int SharedScale = 2, OneBlock = 6;
using Ids = std::vector<int32_t>;
using Words = std::vector<half>;

void require(bool ok, const char* why) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", why);
    std::exit(1);
  }
}

template <class T>
std::vector<T> read_file(const char* path, size_t n) {
  std::ifstream f(path, std::ios::binary);
  std::vector<T> v(n);
  require(f.read(reinterpret_cast<char*>(v.data()), n * sizeof(T)).good() &&
              f.peek() == EOF, path);
  return v;
}

struct Inputs {
  int rows, top;
  Words x;
  Ids ids;
  std::vector<float> prob;
  Inputs(int m, Words acts, Ids choices, std::vector<float> weights)
      : rows(m), top(K), x(std::move(acts)), ids(std::move(choices)), prob(std::move(weights)) {}
  Inputs(int m, int k) : rows(m), top(k), x(m * H), ids(m * k), prob(m * k) {
    // Reproducible, exactly representable dense FP16 activations.
    unsigned seed = 1;
    for (auto& a : x) {
      seed = seed * 1664525u + 1013904223u;
      a = __float2half(float(int(seed >> 21) - 1024) / 1024.f);
    }
    for (int t = 0; t < m; ++t) {
      // Quadratic bias toward lower ids. All choices are distinct.
      for (int j = 0; j < k; ++j) {
        seed = seed * 1664525u + 1013904223u;
        const int u = seed >> 23;
        int e = u * u / E;
        const auto start = ids.begin() + t * k;
        while (std::find(start, start + j, e) != start + j) e = (e + 1) % E;
        ids[t * k + j] = e;
        prob[t * k + j] = 3.16f * (k - j) * 2 / (k * (k + 1));
      }
    }
  }

  // Ten pairs per call. Each expert sees n or exactly 4096-n different
  // tokens. Rotating the slots gives different weights to different experts.
  void split(int first) {
    for (int t = 0; t < M; ++t) {
      for (int j = 0; j < K; ++j) {
        const int p = (j + t) % K;
        ids[t * K + j] = 2 * p + (((t * 73) % M) >= first + p);
      }
    }
  }
};

void cpu_checks() {
  OnecatMoeMxfp4LatentDesc d{};
  d.hidden_size = H;
  d.intermediate_size = I;
  d.num_experts = E;
  d.top_k = K;
  for (int mode : {0, SharedScale}) {
    d.scale_mode = mode;
    CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&d, nullptr));
  }
  Inputs in(M, K);
  std::array<bool, M + 1> seen{};
  for (int n = 0; n <= M / 2; n += K) {
    in.split(n);
    std::array<int, 2 * K> counts{};
    for (auto e : in.ids) ++counts.at(e);
    for (int count : counts) seen.at(count) = true;
  }
  require(std::all_of(seen.begin(), seen.end(), [](bool v) { return v; }),
          "incomplete row sweep");
  // Each last tile's valid rows must land inside the unpadded allocation.
  for (int m = 1; m <= M; ++m) {
    for (int width : {H, I}) {
      Words a(m * width);
      const int base = ((m - 1) / 128) * 128;
      for (int row = base; row < m; ++row) {
        for (int step = 0; step < width / 32; ++step) {
          for (int lane = 0; lane < 4; ++lane) {
            const size_t idx = row * (width / 8) + lane + step * 4;
            a.at(idx * 8 + 7) = __float2half(1.f);
          }
        }
      }
      require(__half2float(a.back()) == 1.f, "tail not reached");
    }
  }
  std::puts("CPU: covered 0..4096 rows and exact H/I tails");
}

// Independent FP32 dots on the original row-major E2M1 matrix. No QPN
// permutation, rebasing, HMMA fragments or references to the device code.
float dot(const uint8_t* matrix, int row, int width, const half* x) {
  constexpr float value[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  float acc = 0;
  for (int j = 0; j < width; j += 32) {
    const int offset = row * width + j;
    const int b = matrix[Matrix + offset / 32];
    require(b > 0 && b < 255, "invalid raw scale in FP32 sample");
    const float s = std::ldexp(1.f, b - 127);
    for (int k = 0; k < 32; ++k) {
      const int q = (matrix[(offset + k) / 2] >> (4 * (k & 1))) & 15;
      acc = std::fma((q & 8 ? -s : s) * value[q & 7], __half2float(x[j + k]), acc);
    }
  }
  return acc;
}

constexpr int Samples[] = {0, 1, 64, 127, 128, M / 2, M - 2, M - 1};
void reference(const std::vector<uint8_t>& raw, const Inputs& in) {
  std::ofstream f("fp32.bin", std::ios::binary);
  for (int t : Samples) {
    std::array<float, H> sum{};
    for (int j = 0; j < K; ++j) {
      const int slot = t * K + j, e = in.ids.at(slot);
      Words a(I);
      for (int i = 0; i < I; ++i) {
        const half v = __float2half(dot(raw.data(), e * I + i, H, &in.x.at(t * H)));
        const half c = __float2half(16.f * std::tanh(std::max(0.f, __half2float(v)) / 16.f));
        a[i] = __float2half(__half2float(c) * __half2float(c));
      }
      for (int i = 0; i < H; ++i) {
        const half v = __float2half(dot(raw.data() + Matrix + Matrix / 16,
                                       e * H + i, I, a.data()));
        sum[i] = std::fma(in.prob.at(slot), __half2float(v), sum[i]);
      }
    }
    f.write(reinterpret_cast<const char*>(sum.data()), sizeof(sum));
  }
  f.close();
  require(f.good(), "writing fp32.bin");
  std::printf("FP32: %zu words from raw MXFP4\n", std::size(Samples) * H);
}

bool matches_fp32(const Words& out, const std::vector<float>& ref) {
  size_t i = 0;
  double err = 0, norm = 0;
  for (int t : Samples) {
    for (int c = 0; c < H; ++c) {
      const double v = ref.at(i++), dif = v - __half2float(out.at(t * H + c));
      err += dif * dif;
      norm += v * v;
    }
  }
  const double ratio = std::sqrt(err / norm);
  std::printf("FP32 sample: relative L2 %.8g\n", ratio);
  return norm > 0 && std::isfinite(ratio) && ratio <= .005;
}

template <typename T>
struct Buffer {
  T* ptr;
  size_t count;
  explicit Buffer(size_t n) : count(n) { CHECK_CU(cudaMalloc(&ptr, n * sizeof(T))); }
  ~Buffer() { CHECK_CU(cudaFree(ptr)); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void upload(const T* src) {
    CHECK_CU(cudaMemcpy(ptr, src, count * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> read() const {
    std::vector<T> v(count);
    CHECK_CU(cudaMemcpy(v.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }
  void poison() { CHECK_CU(cudaMemset(ptr, 0xff, count * sizeof(T))); }
};

struct Packed {
  Buffer<uint8_t> codes, scales;
  Buffer<float> global;
  Packed(const uint8_t* raw, int n, int k, int experts, OnecatSession sess,
         OnecatStream stream)
      : codes(Matrix / E * experts), scales(codes.count / 16), global(experts) {
    codes.upload(raw);
    scales.upload(raw + Matrix);
    CHECK_CU(cudaDeviceSynchronize());
    Buffer<uint8_t> scratch(codes.count + scales.count + 256 * ((experts + 63) / 64));
    OnecatMoeMxfp4PrepackDesc p{codes.ptr, scales.ptr, global.ptr, scratch.ptr,
                                 scratch.count, experts, n, k};
    CHECK_OK(onecat_moe_mxfp4_qpn_prepack(sess, &p, stream));
    CHECK_OK(onecat_stream_sync(stream));
  }
};

size_t aligned(size_t n) { return (n + 255) & ~size_t(255); }

struct Layout {
  int slots, groups;
  size_t down, inverse, bytes;
  Layout(int m, int k, int experts) : slots(m * k), groups(std::min(slots, experts)) {
    down = aligned(slots * I * 2);
    inverse = down + aligned(slots * H * 2) + aligned(groups * 4) +
              aligned((groups + 1) * 4) + aligned(slots * 4) + 2 * aligned(experts * 4);
    bytes = inverse + aligned(slots * 4) +
            2 * aligned(((slots + 127) / 128 + groups) * 4) + 256;
  }
};

// The scatter uses atomics. Compare by original slot, not scatter order. Columns
// before `first` (W1's result) are left out: a one-block kernel never writes them.
__global__ void compare_words(const uint8_t* a, const uint8_t* b, Layout l, int first,
                              const half* y, const half* z, int n, unsigned* tally) {
  unsigned bad = 0, live = 0;
  const int stride = gridDim.x * blockDim.x;
  for (int i = blockDim.x * blockIdx.x + threadIdx.x;
       i < l.slots * (I + H); i += stride) {
    const int s = i / (I + H), col = i % (I + H);
    if (col < first) continue;
    const int p = reinterpret_cast<const int*>(a + l.inverse)[s];
    const int q = reinterpret_cast<const int*>(b + l.inverse)[s];
    if (unsigned(p) >= unsigned(l.slots) || unsigned(q) >= unsigned(l.slots)) {
      ++bad;
      continue;
    }
    const int width = col < I ? I : H;
    const size_t off = col < I ? col : l.down / 2 + col - I;
    const auto v = reinterpret_cast<const uint16_t*>(a)[p * width + off];
    const auto w = reinterpret_cast<const uint16_t*>(b)[q * width + off];
    bad += v != w || (v & 0x7c00) == 0x7c00;
    live += (v & 0x7fff) != 0;
  }
  for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < n; i += stride) {
    const auto v = __half_as_ushort(y[i]), w = __half_as_ushort(z[i]);
    bad += v != w || (v & 0x7c00) == 0x7c00;
    live += (v & 0x7fff) != 0;
  }
  if (bad) atomicAdd(tally, bad);
  if (live) atomicAdd(tally + 1, live);
}

struct Replay {
  Layout layout;
  Buffer<half> x, y, z;
  Buffer<int> ids;
  Buffer<float> prob;
  Buffer<uint8_t> a, b;
  Buffer<unsigned> tally{2};
  OnecatMoeMxfp4LatentDesc d{};
  OnecatStream stream;
  size_t words = 0, live = 0;
  std::array<int, 2> modes{0, SharedScale};
  Replay(const Inputs& in, const Packed& w1, const Packed& w2, OnecatStream st)
      : layout(in.rows, in.top, w1.global.count), x(in.x.size()), y(x.count), z(x.count),
        ids(in.ids.size()), prob(ids.count), a(layout.bytes), b(a.count), stream(st) {
    x.upload(in.x.data());
    ids.upload(in.ids.data());
    prob.upload(in.prob.data());
    d.hidden_states = x.ptr;
    d.w1_qcodes = w1.codes.ptr;
    d.w1_qscales = w1.scales.ptr;
    d.w1_gscales = w1.global.ptr;
    d.w2_qcodes = w2.codes.ptr;
    d.w2_qscales = w2.scales.ptr;
    d.w2_gscales = w2.global.ptr;
    d.expert_ids = ids.ptr;
    d.expert_weights = prob.ptr;
    d.workspace_bytes = a.count;
    d.num_tokens = in.rows;
    d.num_experts = w1.global.count;
    d.top_k = in.top;
    d.hidden_size = H;
    d.intermediate_size = I;
    d.clamp_limit = 16;
  }

  void run(bool lean) {
    d.output = lean ? z.ptr : y.ptr;
    d.workspace = lean ? b.ptr : a.ptr;
    d.scale_mode = modes[lean];
    CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&d, stream));
  }

  void compare() {
    CHECK_OK(onecat_stream_sync(stream));
    CHECK_CU(cudaMemset(tally.ptr, 0, 2 * sizeof(unsigned)));
    const int first = modes[0] == OneBlock || modes[1] == OneBlock ? I : 0;
    compare_words<<<1024, 256>>>(a.ptr, b.ptr, layout, first, y.ptr, z.ptr, x.count, tally.ptr);
    CHECK_CU(cudaGetLastError());
    auto t = tally.read();
    if (t[0]) std::fprintf(stderr, "%u wrong or nonfinite words\n", t[0]);
    require(!t[0] && t[1], "bitwise equality or nonzero coverage");
    words += layout.slots * (I + H - first) + x.count;
    live += t[1];
  }

  void pair() {
    y.poison();
    a.poison();
    z.poison();
    b.poison();
    CHECK_CU(cudaDeviceSynchronize());
    run(false);
    run(true);
    compare();
  }

  float lap(OnecatSession sess, bool lean, int reps) {
    OnecatEvent beg, end;
    CHECK_OK(onecat_event_create(sess, true, &beg));
    CHECK_OK(onecat_event_create(sess, true, &end));
    CHECK_OK(onecat_event_record(beg, stream));
    for (int i = 0; i < reps; ++i) run(lean);
    CHECK_OK(onecat_event_record(end, stream));
    CHECK_OK(onecat_event_sync(end));
    float us;
    CHECK_OK(onecat_event_elapsed_us(beg, end, &us));
    onecat_event_destroy(beg);
    onecat_event_destroy(end);
    require(std::isfinite(us) && us > 0, "timer");
    return us / reps;
  }
};

#include "xpp_replay.cuh"

void check(OnecatSession sess, Replay& r, Inputs& in) {
  const auto ref = read_file<float>("fp32.bin", std::size(Samples) * H);
  r.pair();
  const auto original = r.y.read();
  require(matches_fp32(original, ref), "current implementation vs FP32");
  require(matches_fp32(r.z.read(), ref), "shared scale vs FP32");

  // Keep the addresses valid when faulting the inputs of a real call.
  const auto saved = r.d;
  for (int fault = 0; fault < 5; ++fault) {
    r.d = saved;
    switch (fault) {
      case 0: CHECK_CU(cudaMemset(r.x.ptr, 0, r.x.count * 2)); break;
      case 1: r.d.w1_qcodes = saved.w2_qcodes; break;
      case 2: r.d.w2_qscales = saved.w1_qscales; break;
      case 3: r.d.w2_qcodes = saved.w1_qcodes; break;
      case 4: CHECK_CU(cudaMemset(r.prob.ptr + (M - 1) * K, 0, K * 4)); break;
    }
    CHECK_CU(cudaDeviceSynchronize());
    r.run(true);
    CHECK_OK(onecat_stream_sync(r.stream));
    require(!matches_fp32(r.z.read(), ref), "missed faulty output");
    if (fault == 0) r.x.upload(in.x.data());
    if (fault == 4) r.prob.upload(in.prob.data());
  }
  r.d = saved;
  std::puts("caught 5/5 faults");
  OnecatGraphCache cache;
  CHECK_OK(onecat_graph_cache_create(sess, &cache));
  CHECK_OK(onecat_graph_begin_capture(cache, r.stream));
  r.run(true);
  CHECK_OK(onecat_graph_end_capture(cache, 1, r.stream));
  std::reverse(in.x.begin(), in.x.end());
  r.x.upload(in.x.data());
  r.z.poison();
  r.b.poison();
  CHECK_CU(cudaDeviceSynchronize());
  r.run(false);
  CHECK_OK(onecat_graph_launch(cache, 1, r.stream));
  r.compare();
  require(std::memcmp(original.data(), r.z.read().data(), original.size() * 2),
          "graph ignored changed input");
  onecat_graph_cache_destroy(cache);
  std::reverse(in.x.begin(), in.x.end());
  r.x.upload(in.x.data());
  for (int i = 0; i < 20; ++i) {
    r.pair();
    require(!std::memcmp(original.data(), r.z.read().data(), original.size() * 2),
            "nonrepeating output");
  }
  for (int n = 0; n <= M / 2; n += K) {
    in.split(n);
    r.ids.upload(in.ids.data());
    r.pair();
  }
  std::printf("1..4096 rows, 20 repeats, %zu FP16 words, %zu nonzero\n", r.words, r.live);
}

void time_laps(OnecatSession sess, Replay& r, int reps) {
  r.pair();
  for (int i = 0; i < 20; ++i) {
    r.run(false);
    r.run(true);
  }
  r.compare();
  float lo = INFINITY, hi = 0, least = INFINITY;
  for (int i = 0; i < 4; ++i) {
    float us[2];
    for (int j : {i & 1, 1 - (i & 1)}) us[j] = r.lap(sess, j, reps);
    r.compare();
    lo = std::min(lo, us[0]);
    hi = std::max(hi, us[0]);
    least = std::min(least, us[0] - us[1]);
    std::printf("lap %d x%d old %.3f new %.3f us gain %.3f%%\n", i + 1, reps,
                us[0], us[1], 100.f * (1 - us[1] / us[0]));
  }
  std::printf("min saving %.3f us, spread %.3f us\n", least, hi - lo);
  require(hi > lo && least > hi - lo, "gain not shown");
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 1) {
    cpu_checks();
    return 0;
  }
  const std::string task = argv[1];
  if (task == "--xpp" || task == "--xpp40" || task == "--xpp-all" || task == "--experts")
    return xpp::main_run(argc, argv);
  require(argc == 2 && (task == "--ref" || task == "--check" || task == "--mem" ||
                        task == "--sync" || task == "--time" || task == "--long"),
          "expected --ref, --check, --mem, --sync, --time or --long");
  auto raw = read_file<uint8_t>("real.bin", 2 * (Matrix + Matrix / 16));
  Inputs in(M, K);
  std::array<int, E> histogram{};
  for (int e : in.ids) ++histogram.at(e);
  std::sort(histogram.begin(), histogram.end());
  std::printf("real TP4 MXFP4 weights, generated FP16 activations and skewed "
              "routes, min/median/max %d/%d/%d\n", histogram.front(),
              histogram[E / 2], histogram.back());
  if (task == "--ref") {
    reference(raw, in);
    return 0;
  }
  OnecatSession sess;
  CHECK_OK(onecat_session_create(0, &sess));
  auto stream = onecat_session_compute_stream(sess);
  {
    const bool edges = task == "--mem" || task == "--sync";
    const int experts = edges ? 2 : E;
    Packed w1(raw.data(), I, H, experts, sess, stream);
    Packed w2(raw.data() + Matrix + Matrix / 16, H, I, experts, sess, stream);
    if (edges) {
      for (int rows : {65, task == "--mem" ? M : 128}) {
        Inputs edge(rows, 1);
        std::fill(edge.ids.begin(), edge.ids.end(), experts - 1);
        if (rows == 65) edge.ids[0] = 0;
        Replay r(edge, w1, w2, stream);
        r.pair();
        std::printf("M=%d compared %zu words, %zu nonzero\n", rows, r.words, r.live);
      }
    } else {
      Replay r(in, w1, w2, stream);
      if (task == "--check") check(sess, r, in);
      else time_laps(sess, r, task == "--long" ? 512 : 128);
    }
  }
  onecat_session_destroy(sess);
  std::puts("PASS");
}
