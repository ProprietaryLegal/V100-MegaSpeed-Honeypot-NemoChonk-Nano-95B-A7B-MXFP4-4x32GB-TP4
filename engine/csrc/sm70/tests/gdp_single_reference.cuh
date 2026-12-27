// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Scalar reference for one TP4 shard. Independent of CUDA thread layout.
#pragma once

#include <cuda_fp16.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace reference {
using Half = __half;
template <class T>
using Vec = std::vector<T>;
constexpr int H = 3072, Q = 768, C = 4224, O = 384, P = 4640, S = O * 128;
constexpr int Rows[] = {1, 2, 3, 4, 8, 12};
inline void require(bool good, const char* why) {
  if (!good) {
    std::fprintf(stderr, "FAIL: %s\n", why);
    std::exit(1);
  }
}
template <class T>
Vec<T> read(std::istream& f, size_t n) {
  Vec<T> v(n);
  require(bool(f.read(reinterpret_cast<char*>(v.data()), n * sizeof(T))),
          "short input");
  return v;
}
template <class T>
void write(std::ostream& f, const Vec<T>& v) {
  require(bool(f.write(reinterpret_cast<const char*>(v.data()),
                       v.size() * sizeof(T))),
          "write");
}

struct Layer {
  Vec<Half> input, output, taps, norm;
  Vec<float> a, dt;
  Vec<Half> pre;
  Vec<float> reader, writer, retention, next;
  Vec<Half> post, tokens;
  explicit Layer(std::istream& f)
      : input(read<Half>(f, H * P)),
        output(read<Half>(f, O * H)),
        taps(read<Half>(f, C * 4)),
        norm(read<Half>(f, O)),
        a(read<float>(f, 6)),
        dt(read<float>(f, 6)),
        pre(read<Half>(f, H)),
        reader(read<float>(f, 3)),
        writer(read<float>(f, 3)),
        retention(read<float>(f, 3)),
        next(read<float>(f, 3)),
        post(read<Half>(f, H)),
        tokens(read<Half>(f, 256 * H)) {
    require(f.peek() == EOF, "extra input");
  }
};

inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
inline float dot(const float* a, const float* b, int n) {
  float sum = 0;
  for (int i = 0; i < n; ++i) sum = std::fma(a[i], b[i], sum);
  return sum;
}
inline Vec<Half> project(const Layer& w) {
  Vec<Half> y(4 * P);
  for (int t = 0; t < 4; ++t) {
    Vec<float> x(H);
    for (int j = 0; j < H; ++j) x[j] = w.tokens.at(t * H + j);
    const float scale =
        1.f / std::sqrt(dot(x.data(), x.data(), H) / H + 1.e-5f);
    for (int j = 0; j < H; ++j)
      x[j] = __half2float(__float2half((x[j] * scale) * float(w.pre.at(j))));
    for (int i = 0; i < P; ++i) {
      float sum = 0;
      for (int j = 0; j < H; ++j)
        sum = std::fma(x[j], float(w.input.at(i * H + j)), sum);
      y.at(t * P + i) = __float2half(sum);
    }
  }
  return y;
}

struct Answer {
  Vec<Half> history = Vec<Half>(4 * C * 3);
  Vec<float> state = Vec<float>(4 * S);
  Vec<float> out = Vec<float>(4 * O);
};
inline Answer calculate(const Layer& w, const Vec<Half>& y) {
  Answer result;
  Vec<float> s(S), qkv(C);
  for (int t = 0; t < 4; ++t) {
    const auto row = [&](int c) { return float(y.at(t * P + c)); };
    for (int c = 0; c < C; ++c) {
      float a = 0;
      for (int j = 3; j >= 0; --j) {
        const int r = t + j - 3;
        a = std::fma(r < 0 ? 0.f : float(y.at(r * P + c)),
                     float(w.taps.at(c * 4 + j)), a);
        if (j > 0 && r >= 0)
          result.history.at((t * C + c) * 3 + j - 1) = y.at(r * P + c);
      }
      qkv.at(c) = __half2float(__float2half(a * sigmoid(a)));
    }
    for (int h = 0; h < 6; ++h) {
      float* q = qkv.data() + 128 * h;
      const float decay =
          std::exp(-std::exp(w.a.at(h)) *
                   std::log1p(std::exp(row(C + O + h) + w.dt.at(h))));
      const float qinv = 1.f / std::sqrt(128.f * (dot(q, q, 128) + 1.e-6f));
      float* out = result.out.data() + t * O + h * 64;
      for (int v = 0; v < 64; ++v) {
        const int col = h * 64 + v;
        float* state = s.data() + col * 128;
        for (int j = 0; j < 128; ++j) state[j] *= decay;
        for (int r = 0; r < 3; ++r) {
          const int i = h * 3 + r;
          const float* k = qkv.data() + Q + i * 128;
          const float inv = 1.f / std::sqrt(dot(k, k, 128) + 1.e-6f);
          const float beta = sigmoid(row(C + O + 6 + i));
          // Keep the same reference with both hardware and software FMA.
          const float val = qkv.at(4 * Q + i * 64 + v);
          const float update = beta * std::fma(-dot(state, k, 128), inv, val);
          for (int j = 0; j < 128; ++j)
            state[j] = std::fma(update, k[j] * inv, state[j]);
        }
        const float z = row(C + col);
        out[v] = (dot(state, q, 128) * qinv) * (z * sigmoid(z));
      }
      const float rms = std::sqrt(dot(out, out, 64) / 64.f + 1.e-5f);
      for (int v = 0; v < 64; ++v)
        out[v] = (out[v] / rms) * float(w.norm.at(h * 64 + v));
    }
    std::copy(s.begin(), s.end(), result.state.begin() + t * S);
  }
  return result;
}

template <class T>
bool close(const Vec<float>& expected, const Vec<T>& actual) {
  require(expected.size() == actual.size() && !actual.empty(),
          "empty or unequal count");
  double d = 0, e = 0;
  size_t nonzero = 0;
  for (size_t i = 0; i < actual.size(); ++i) {
    double diff = double(float(actual[i])) - expected[i];
    d += diff * diff;
    e += double(expected[i]) * expected[i];
    nonzero += float(actual[i]) != 0.f;
  }
  std::printf("FP32 n=%zu nonzero=%zu relative_L2=%.9g\n", actual.size(),
              nonzero, std::sqrt(d / e));
  return e > 0 && nonzero && std::isfinite(e) && std::sqrt(d / e) <= 0.002;
}

inline void save(const Layer& w, const std::string& file) {
  auto y = project(w);
  const auto a = calculate(w, y);
  const auto valid = [](const Vec<float>& data) {
    return std::all_of(data.begin(), data.end(),
                       [](float x) { return std::isfinite(x); }) &&
           std::any_of(data.begin(), data.end(),
                       [](float x) { return x != 0.f; });
  };
  require(valid(a.out) && valid(a.state), "non-finite or empty FP32 reference");
  // A zero update, the previous row, dead gates, missing keys and missing
  // values must all be visible using this particular slice of real data.
  for (int fault = 0; fault < 5; ++fault) {
    auto bad = y;
    for (int t = 0; t < 4; ++t) {
      Half* b = bad.data() + t * P;
      if (fault == 0) std::fill_n(b, P, __float2half(0));
      if (fault == 1 && t == 3) std::copy_n(b - P, P, b);
      if (fault == 2) std::fill_n(b + C, O, __float2half(0));
      if (fault == 3) std::fill_n(b + Q, 3 * Q, __float2half(0));
      if (fault == 4) std::fill_n(b + 4 * Q, C - 4 * Q, __float2half(0));
    }
    require(!close(a.out, calculate(w, bad).out),
            "undetected fault in FP32 judge");
  }
  std::ofstream f(file, std::ios::binary);
  write(f, y);
  write(f, a.history);
  write(f, a.state);
  write(f, a.out);
  f.close();
  require(bool(f), "close reference");
}
}  // namespace reference
