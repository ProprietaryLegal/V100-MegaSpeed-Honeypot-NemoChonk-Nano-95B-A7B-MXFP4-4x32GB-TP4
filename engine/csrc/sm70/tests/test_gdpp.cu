// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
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
#include <string>
#include <thread>
#include <vector>

#include "onecat/comm.h"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

namespace {
using H = __half;
constexpr int R = 4, D = 3072, C = 4224, O = 384, P = 4640, S = O * 128;
bool gdpp_shape(int rows) {
  return rows == 300 || rows == 1024 || rows == 4096;
}
#define REQUIRE(x)                                              \
  do {                                                          \
    if (!(x)) {                                                 \
      std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); \
      std::exit(1);                                             \
    }                                                           \
  } while (0)
#define CU(x)                                               \
  do {                                                      \
    const auto rc = (x);                                    \
    if (rc != cudaSuccess) {                                \
      std::fprintf(stderr, "%s\n", cudaGetErrorString(rc)); \
      REQUIRE(rc == cudaSuccess);                           \
    }                                                       \
  } while (0)
#define ST(x)                                            \
  do {                                                   \
    const auto rc = (x);                                 \
    if (rc != ONECAT_OK) {                               \
      std::fprintf(stderr, "%s\n", onecat_last_error()); \
      REQUIRE(rc == ONECAT_OK);                          \
    }                                                    \
  } while (0)

struct Pool {
  std::vector<void*> items;
  template <typename T>
  T* alloc(size_t n) {
    T* p;
    CU(cudaMalloc(&p, n * sizeof(T)));
    items.push_back(p);
    CU(cudaMemset(p, 0xff, n * sizeof(T)));
    return p;
  }
  template <typename T>
  T* put(const std::vector<T>& v) {
    auto p = alloc<T>(v.size());
    CU(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
  }
  ~Pool() {
    for (auto p : items) CU(cudaFree(p));
  }
};
template <typename T>
std::vector<T> read(const T* p, size_t n) {
  std::vector<T> v(n);
  CU(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}
struct Board {
  OnecatComm comm[R]{};
  float elapsed[R]{};
  pthread_barrier_t barrier;
  Board() { REQUIRE(!pthread_barrier_init(&barrier, nullptr, R)); }
  ~Board() { REQUIRE(!pthread_barrier_destroy(&barrier)); }
  void meet() {
    const auto rc = pthread_barrier_wait(&barrier);
    REQUIRE(rc == 0 || rc == PTHREAD_BARRIER_SERIAL_THREAD);
  }
};

// Independent token-at-a-time reference. No WY, no block scaling, and no
// half rounding after the real FP16 input projection.
__device__ double sigmoid(double x) { return 1. / (1. + exp(-x)); }
__device__ double sum32(double x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x += __shfl_xor_sync(0xffffffffu, x, i);
  return x;
}
__global__ void convolution(const H* raw, int previous_rows, const H* taps,
                            double* qkv) {
  int t = blockIdx.y, c = blockIdx.x * 128 + threadIdx.x;
  double x = 0;
  for (int i = 0; i < 4; ++i) {
    int u = t + i - 3;
    if (u < 0) u += previous_rows;
    if (u >= 0) x += double(float(taps[4 * c + i])) * float(raw[u * P + c]);
  }
  qkv[t * C + c] = x * sigmoid(x);
}
__global__ void scalar(const H* raw, const double* qkv, const float* a,
                       const float* dt, int m, double* state, double* out) {
  int col = blockIdx.x, l = threadIdx.x, h = col / 64;
  double s[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) s[i] = state[col * 128 + l + 32 * i];
  for (int t = 0; t < m; ++t) {
    const H* y = raw + t * P;
    const double* x = qkv + t * C;
    double decay = exp(-exp(double(a[h])) *
                       log1p(exp(double(float(y[C + O + h])) + dt[h])));
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] *= decay;
    for (int r = 0; r < 4; ++r) {
      const int j = h * 3 + r;
      const double* key = x + (r == 3 ? h * 128 : 768 + j * 128);
      double k[4], dot = 0, len = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        k[i] = key[l + 32 * i];
        dot += s[i] * k[i];
        len += k[i] * k[i];
      }
      double inv = 1. / sqrt(sum32(len) + 1.e-6);
      dot = sum32(dot) * inv;
      if (r < 3) {
        const double delta = sigmoid(float(y[C + O + 6 + j])) *
                             (x[3072 + j * 64 + col % 64] - dot);
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] += delta * (k[i] * inv);
      } else if (!l) {
        double z = float(y[C + col]);
        out[t * O + col] = dot / sqrt(128.) * z * sigmoid(z);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) state[col * 128 + l + 32 * i] = s[i];
}
__global__ void normalize(double* out, const H* norm) {
  const int l = threadIdx.x, b = blockIdx.x * 64;
  double u = out[b + l], v = out[b + l + 32];
  double rms = sqrt(sum32(u * u + v * v) / 64. + 1.e-5);
  out[b + l] = (u / rms) * float(norm[b % O + l]);
  out[b + l + 32] = (v / rms) * float(norm[b % O + l + 32]);
}
template <class T>
std::vector<T> load(std::istream& f, int n) {
  std::vector<T> x(n);
  REQUIRE(bool(f.read(reinterpret_cast<char*>(x.data()), n * sizeof(T))));
  return x;
}
template <class T>
void equal(const T* a, const T* b, int n, const char* name) {
  auto x = read(a, n), y = read(b, n);
  if (std::memcmp(x.data(), y.data(), sizeof(T) * n) != 0) {
    for (int i = 0; i < n; ++i)
      if (std::memcmp(&x[i], &y[i], sizeof(T))) {
        std::fprintf(stderr, "%s[%d] old=%g new=%g\n", name, i, float(x[i]),
                     float(y[i]));
        std::exit(1);
      }
  }
}
template <class T>
double error(const T* actual, const std::vector<double>& ref) {
  int n = ref.size();
  auto v = read(actual, n);
  double e = 0, den = 0;
  for (int i = 0; i < n; ++i) {
    double d = double(float(v[i])) - ref[i];
    e += d * d;
    den += ref[i] * ref[i];
  }
  REQUIRE(den > 0 && std::isfinite(den) && std::isfinite(e));
  return std::sqrt(e / den);
}

struct Layer {
  Pool pool;
  int m;
  H *input, *wi, *wo, *qkv, *taps, *norm, *hist[2], *out[2], *proj[2], *sum[2],
      *conv[2];
  float *a, *dt, *state[2], *raw[2];
  double *dp_state, *dp_out, *dp_conv;
  OnecatGdpStepDesc step[2]{};
  Layer(int rows, int r, int layer, const std::string& dir,
        const std::string& src)
      : m(rows) {
    std::string id = std::to_string(layer);
    std::ifstream f(dir + "/" + std::to_string(r) + "." + id + ".bin",
                    std::ios::binary);
    wi = pool.put(load<H>(f, P * D));
    wo = pool.put(load<H>(f, D * O));
    taps = pool.put(load<H>(f, C * 4));
    norm = pool.put(load<H>(f, O));
    a = pool.put(load<float>(f, 6));
    dt = pool.put(load<float>(f, 6));
    REQUIRE(f.peek() == EOF);
    std::vector<H> x;
    for (int i = 0; i < m; i += 512) {
      std::ifstream in(src + "/n512-c" + std::to_string(i / 512 % 2) + "-r" +
                           std::to_string(r) + "/0" + id + "-mix_in.bin",
                       std::ios::binary);
      auto chunk = load<H>(in, 512 * D);
      REQUIRE(in.peek() == EOF);
      x.insert(x.end(), chunk.begin(),
               chunk.begin() + std::min(512, m - i) * D);
    }
    input = pool.put(x);
    qkv = pool.alloc<H>(m * P);
    dp_state = pool.alloc<double>(S);
    dp_out = pool.alloc<double>(m * O);
    dp_conv = pool.alloc<double>(m * C);
    CU(cudaMemset(dp_state, 0, S * 8));
    auto slots = pool.put(std::vector<int>{0}),
         starts = pool.put(std::vector<int>{0, m});
    for (int i = 0; i < 2; ++i) {
      hist[i] = pool.alloc<H>(3 * C);
      out[i] = pool.alloc<H>(m * O);
      conv[i] = pool.alloc<H>(m * C);
      proj[i] = pool.alloc<H>(m * D);
      sum[i] = pool.alloc<H>(m * D);
      state[i] = pool.alloc<float>(S);
      raw[i] = pool.alloc<float>(m * O);
      step[i] = {qkv,     qkv + C, qkv + C + O, qkv + C + O + 6,
                 taps,    nullptr, a,           dt,
                 norm,    hist[i], state[i],    slots,
                 nullptr, starts,  conv[i],     raw[i],
                 out[i],  1,       m,           6,
                 6,       128,     64,          3,
                 4,       P,       P,           P,
                 P,       O,       1.e-5f,      1.e-6f,
                 0.f,     true,    false,       true};
    }
    clear();
  }
  void clear() {
    for (int i = 0; i < 2; ++i) {
      CU(cudaMemset(hist[i], 0, 3 * C * 2));
      CU(cudaMemset(state[i], 0, S * 4));
    }
    CU(cudaDeviceSynchronize());
  }
  void reference(cudaStream_t s, int chunk, int rank, int id,
                 const std::string& dir, bool save) {
    // Both arms have already advanced. At a chunk boundary history equals
    // the last three projected rows of the preceding (repeated) input.
    const auto name = dir + "/fp64." + std::to_string(m) + "." +
                      std::to_string(rank) + "." + std::to_string(id) + "." +
                      std::to_string(chunk);
    if (save) {
      convolution<<<dim3(C / 128, m), 128, 0, s>>>(qkv, chunk ? m : 0, taps,
                                                   dp_conv);
      scalar<<<O, 32, 0, s>>>(qkv, dp_conv, a, dt, m, dp_state, dp_out);
      normalize<<<m * 6, 32, 0, s>>>(dp_out, norm);
      CU(cudaGetLastError());
      CU(cudaStreamSynchronize(s));
      std::ofstream file(name, std::ios::binary);
      for (auto& vec : {read(dp_out, m * O), read(dp_state, S)})
        REQUIRE(bool(file.write(reinterpret_cast<const char*>(vec.data()),
                                vec.size() * sizeof(double))));
      file.close();
      REQUIRE(bool(file));
    }
    std::ifstream ref(name, std::ios::binary);
    auto expected = load<double>(ref, m * O), end = load<double>(ref, S);
    REQUIRE(ref.peek() == EOF);
    auto tail = read(qkv + (m - 3) * P, 3 * P);
    auto history = read(hist[0], 3 * C);
    for (int c = 0; c < C; ++c)
      for (int j = 0; j < 3; ++j)
        REQUIRE(float(history[3 * c + j]) == float(tail[j * P + c]));
    auto actual = read(out[1], m * O);
    auto nz = std::count_if(actual.begin(), actual.end(),
                            [](H v) { return float(v) != 0; });
    REQUIRE(nz > 0);
    if (!chunk) {
      std::printf("layer=%d rank=%d output nonzero=%zu/%d state=%d\n", id, rank,
                  size_t(nz), m * O, S);
      auto projected = read(qkv, m * P);
      auto logs = read(a, 6), bias = read(dt, 6);
      double lo = 1., hi = 0.;
      for (int t = 0; t < m; ++t)
        for (int h = 0; h < 6; ++h) {
          double x = double(float(projected[t * P + C + O + h])) + bias[h];
          double decay = std::exp(-std::exp(double(logs[h])) *
                                  std::log1p(std::exp(x)));
          REQUIRE(std::isfinite(decay));
          lo = std::min(lo, decay);
          hi = std::max(hi, decay);
        }
      std::printf("layer=%d rank=%d decay=[%.10g,%.10g]\n", id, rank, lo, hi);
    }
    // Comparing both against the same reference after a bitwise check.
    for (int i = 0; i < 2; ++i) {
      double so = error(out[i], expected), ss = error(state[i], end);
      std::printf(
          "rank=%d layer=%d n=%d chunk=%d arm=%d FP64 output=%.9g state=%.9g\n",
          rank, id, m, chunk + 1, i, so, ss);
      REQUIRE(so < .1 && ss < .1);
    }
  }
  void check(bool dist) {
    equal(hist[0], hist[1], 3 * C, "conv_state");
    equal(conv[0], conv[1], m * C, "conv");
    equal(state[0], state[1], S, "state");
    equal(raw[0], raw[1], m * O, "raw");
    equal(out[0], out[1], m * O, "out");
    equal(proj[0], proj[1], m * D, "proj");
    if (dist) equal(sum[0], sum[1], m * D, "sum");
  }
};

void replay(OnecatSession session, Board* board, int r, int m,
            const std::string& dir, const std::string& src,
            const std::string& mode, bool recur) {
  Layer first(m, r, 0, dir, src), second(m, r, 2, dir, src);
  auto stream = onecat_session_compute_stream(session);
  auto cu = onecat::detail::unwrap_stream(stream);
  auto sync = [&]() { ST(onecat_stream_sync(stream)); };
  auto meet = [&]() {
    if (board) board->meet();
  };
  auto pair = [&](int i) {
    auto gemm = [&](H* x, H* w, H* y, int n, int k) {
      OnecatGemmFp16Desc g{x, w, nullptr, y, m, n, k, 1.f, 0.f, false, true};
      ST(onecat_gemm_fp16(session, &g, stream));
    };
    for (Layer* layer : {&first, &second}) {
      auto& b = *layer;
      gemm(b.input, b.wi, b.qkv, P, D);
      // Compare RECUR against the path serving this length with GDPP on.
      // The original invocation continues to compare GDPP against plain GDP.
      if (recur && i && mode != "save")
        ST(onecat_gdp_forward_recur(session, &b.step[i], stream));
      else if (recur ? gdpp_shape(m) : (i && mode != "save"))
        ST(onecat_gdp_forward_prompt(session, &b.step[i], stream));
      else
        ST(onecat_gdp_forward(session, &b.step[i], stream));
      gemm(b.out[i], b.wo, b.proj[i], D, O);
      if (board)
        ST(onecat_comm_all_reduce(board->comm[r], b.proj[i], b.sum[i], m * D,
                                  ONECAT_DTYPE_FP16, stream));
    }
  };
  OnecatGraphCache graphs;
  ST(onecat_graph_cache_create(session, &graphs));
  for (int i : {0, 1}) {
    meet();
    pair(i);
    sync();
    meet();
    ST(onecat_graph_begin_capture(graphs, stream));
    pair(i);
    ST(onecat_graph_end_capture(graphs, 1 + i, stream));
  }
  first.clear();
  second.clear();
  auto launch = [&](int i) { ST(onecat_graph_launch(graphs, i + 1, stream)); };
  auto check = [&]() {
    first.check(board);
    second.check(board);
  };
  for (int c = 0; c < (mode == "drift" || mode == "save" ? 30 : 1); ++c) {
    meet();
    launch(0);
    launch(1);
    sync();
    meet();
    check();
    if (mode != "mem") {
      first.reference(cu, c, r, 0, dir, mode == "save");
      second.reference(cu, c, r, 2, dir, mode == "save");
    }
  }
  std::printf("bitwise PASS rank=%d n=%d mode=%s\n", r, m, mode.c_str());
  if (mode == "board" || mode == "local") {
    cudaEvent_t start, end;
    CU(cudaEventCreate(&start));
    CU(cudaEventCreate(&end));
    auto time = [&](int arm, int n) {
      meet();
      CU(cudaEventRecord(start, cu));
      for (int i = 0; i < n; ++i) launch(arm);
      CU(cudaEventRecord(end, cu));
      CU(cudaEventSynchronize(end));
      float ms;
      CU(cudaEventElapsedTime(&ms, start, end));
      if (board) {
        board->elapsed[r] = ms;
        meet();
        ms = *std::max_element(board->elapsed, board->elapsed + R);
        meet();
      }
      REQUIRE(ms > 0 && std::isfinite(ms));
      return ms;
    };
    const int batch = (m >= 2048 ? 32 : m >= 1024 ? 96 : 256);
    time(0, batch);
    time(1, batch);
    float calibration = std::min(time(0, batch), time(1, batch));
    const int rounds =
        int(std::ceil((board ? 2550.f : 200.f) * batch / calibration));
    float low = 1.e9f, high = 0, least = 1.e9f;
    for (int lap = 0; lap < (board ? 5 : 3); ++lap) {
      float us[2];
      first.clear();
      second.clear();
      for (int j = 0; j < 2; ++j) {
        int arm = j ^ (lap % 2);
        time(arm, 8);
        float ms = time(arm, rounds);
        us[arm] = ms * 1000 / rounds;
        if (!r)
          std::printf("n=%d lap=%d arm=%d rounds=%d ms=%.3f\n", m, lap, arm,
                      rounds, ms);
        REQUIRE(!board || ms >= 2000);
      }
      check();
      if (!r)
        std::printf(
            "n=%d lap=%d pair_old_us=%.3f pair_new_us=%.3f saving=%.3f\n", m,
            lap, us[0], us[1], us[0] - us[1]);
      low = std::min(low, us[0]);
      high = std::max(high, us[0]);
      least = std::min(least, us[0] - us[1]);
    }
    if (!r)
      std::printf("n=%d min_gain_us=%.3f old_spread_us=%.3f %s\n", m, least,
                  high - low, least > high - low ? "FASTER" : "NO GAIN");
    CU(cudaEventDestroy(start));
    CU(cudaEventDestroy(end));
  }
  meet();
  onecat_graph_cache_destroy(graphs);
}
// CPU walk of the address maps, including the incomplete final 16-row tile.
void addresses() {
  for (int n : {65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
                80, 300, 1024, 1500, 4095, 4096}) {
    std::vector<unsigned char> output(n * O), conv(n * C), state(S);
    for (int h = 0; h < 6; ++h)
      for (int v = 0; v < 64; v += 8) {
        std::vector<int> w(48 * 128), q(16 * 128), k(48 * 128), u(48 * 8),
            mask(16 * 48), vn(48 * 8), inter(16 * 8), intra(16 * 8);
        for (int t = 0; t < 128; ++t) {
          int warp = t / 32, l = t % 32, quad = (l / 4) % 4, m = (l & 16) / 4,
              row = m + (l & 3);
          int a = m + (l & 1), col = l & 2, sk = warp * 32 + quad * 8 + col;
          for (int i = 0; i < 32; ++i) {
            int p = (warp * 8 + row) * 128 + quad * 32 + i;
            ++w.at(p);
            if (warp < 2)
              ++w.at(p + 4096);
            else
              ++q.at(p - 2048);
          }
          for (int i = 0; i < 8; ++i) {
            if (t < 48) ++u.at(t * 8 + i);
            if (t < 96) ++mask.at(t * 8 + i);
            for (int z = 0; z < 6; ++z)
              ++k.at((z * 8 + t / 16) * 128 + t % 16 * 8 + i);
          }
          for (int r : {a, a + 2})
            for (int d : {0, 1, 4, 5}) {
              ++state.at(((h * 64 + v + r) * 128) + sk + d);
              if (!quad) {
                int p = (warp * 8 + r) * 8 + col + d;
                ++vn.at(p);
                if (warp < 2) {
                  ++vn.at(p + 256);
                  ++intra.at(p);
                } else
                  ++inter.at(p - 128);
              }
            }
          for (int i = t / 8; i < n; i += 16)
            ++output.at(i * O + h * 64 + v + t % 8);
        }
        for (auto z : {&w, &q, &k, &u, &mask, &vn, &inter, &intra})
          REQUIRE(
              std::all_of(z->begin(), z->end(), [](int i) { return i == 1; }));
      }
    for (int start = 0; start < n; start += 16)
      for (int c = 0; c < C; ++c) {
        for (int j = 0; j < 16; ++j)
          if (start + j < n) ++conv.at((start + j) * C + c);
        for (int j = -3; j < 16 && start + j < n; ++j) {
          if (start + j < 0)
            REQUIRE(3 * c + j + 3 >= 0 && 3 * c + j + 3 < 3 * C);
          else
            REQUIRE((start + j) * P + c < n * P);
        }
      }
    for (auto z : {&conv, &output, &state})
      REQUIRE(std::all_of(z->begin(), z->end(), [](int i) { return i == 1; }));
    std::printf("rows=%d thread maps PASS\n", n);
  }
}
}  // namespace
int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc == 1) {
    addresses();
    OnecatGdpStepDesc d{};
    REQUIRE(onecat_gdp_forward_prompt(nullptr, nullptr, nullptr) ==
            ONECAT_ERR_INVALID_ARG);
    REQUIRE(onecat_gdp_forward_prompt(nullptr, &d, nullptr) ==
            ONECAT_ERR_INVALID_ARG);
    REQUIRE(onecat_gdp_forward_recur(nullptr, &d, nullptr) ==
            ONECAT_ERR_INVALID_ARG);
    return 0;
  }
  const bool recur = argc == 6 && std::string(argv[5]) == "recur";
  REQUIRE(argc == 5 || recur);
  const std::string mode = argv[3];
  const int m = std::stoi(argv[4]);
  REQUIRE(recur ? (m >= 65 && m <= 4096) : gdpp_shape(m));
  const bool dist = mode == "board" || mode == "drift" || mode == "save";
  REQUIRE(dist || mode == "mem" || mode == "local" || mode == "check");
  Board board;
  OnecatSession sess[R]{};
  int devices = dist ? R : 1;
  for (int r = 0; r < devices; ++r) {
    ST(onecat_session_create(r, &sess[r]));
    ST(onecat_gemm_fp16_load_code(sess[r],
                                  onecat_session_compute_stream(sess[r])));
  }
  if (dist) {
    ST(onecat_comm_create_local_p2p(sess, R, board.comm));
    for (auto c : board.comm) REQUIRE(onecat_comm_has_nvlink_p2p(c));
  }
  std::vector<std::thread> threads;
  for (int r = 0; r < devices; ++r)
    threads.emplace_back([&, r]() {
      CU(cudaSetDevice(r));
      replay(sess[r], dist ? &board : nullptr, r, m, argv[1], argv[2], mode,
             recur);
    });
  for (auto& t : threads) t.join();
  for (int r = 0; r < devices; ++r) {
    if (dist) onecat_comm_destroy(board.comm[r]);
    onecat_session_destroy(sess[r]);
  }
}
