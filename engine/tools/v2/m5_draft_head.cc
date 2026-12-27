// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Offline TP4 head builder for NemoChonk's original four-file BF16 release.
// Build with g++ -O3 -std=c++17 m5_draft_head.cc -lopenblas -o head
// Run in a scratch directory with 2 GiB free. Use separate fit and test chats.
// ./head basis consolidated-00004-of-00004.safetensors
// mkdir reduced
// ./head fit 768 train.bin reduced
// train.bin consists of whole ONECAT_M5_RECORD_DRAFT records. At runtime set
// ONECAT_M5_DRAFT_HEAD=1 and ONECAT_M5_DRAFT_HEAD_DIR to the reduced folder.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using Vec = std::vector<float>;
extern "C" void cblas_sgemm(int, int, int, int, int, int, float, const float*,
                            int, const float*, int, float, float*, int);
extern "C" void cblas_ssyrk(int, int, int, int, int, float, const float*, int,
                            float, float*, int);
extern "C" void ssyevd_(const char*, const char*, int*, float*, int*, float*,
                        float*, int*, int*, int*, int*);
constexpr int H = 3072, V = 262144, B = 4096, S = H * H;
static void req(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}
template <class T>
void put(std::ofstream& f, const std::vector<T>& a) {
  req(bool(f.write((char*)a.data(), a.size() * sizeof(T))), "write");
}
template <class T>
void get(std::ifstream& f, std::vector<T>& a) {
  req(bool(f.read((char*)a.data(), a.size() * sizeof(T))), "read");
}
Vec eig(Vec& a) {
  int n = H, l = 2 * S + 6 * H + 1, j = 5 * H + 3, ok;
  Vec t(l), w(n);
  std::vector<int> k(j);
  ssyevd_("V", "U", &n, a.data(), &n, w.data(), t.data(), &l, k.data(), &j,
          &ok);
  req(ok == 0, "eigensolver failed");
  std::cerr << "eigenvalues " << w.front() << " ... " << w.back() << std::endl;
  return w;
}
void compute_basis(const char* path) {
  std::ifstream in(path, std::ios::binary);
  uint64_t len = 0;
  req(bool(in.read((char*)&len, 8)) && len > 0 && len < 100000000,
      "invalid file");
  std::string header(len, 0);
  req(bool(in.read(header.data(), len)), "read header");
  req(header.find(
          R"("output.weight":{"dtype":"BF16","shape":[262144,3072],"data_offsets":[12621312,1623234048]})") !=
          std::string::npos,
      "wrong NemoChonk head");
  in.seekg(12621312, std::ios::cur);
  Vec cov(S), mu(H), a(B * H);
  std::vector<double> accum(H);
  std::vector<uint16_t> q(B * H);
  std::vector<_Float16> half(B * H);
  std::ofstream f("head.f16", std::ios::binary);
  for (int block = 0; block < V; block += B) {
    get(in, q);
    for (int j = 0; j < B * H; j++) {
      uint32_t u = uint32_t(q[j]) << 16;
      float t;
      std::memcpy(&t, &u, 4);
      half[j] = static_cast<_Float16>(t);
      a[j] = half[j];
      accum[j % H] += a[j];
      req(std::isfinite(a[j]), "bad weight");
    }
    put(f, half);
    cblas_ssyrk(102, 121, 111, H, B, 1.f / V, a.data(), H, 1, cov.data(), H);
  }
  for (int i = 0; i < H; i++) {
    mu[i] = accum[i] / V;
    for (int j = 0; j <= i; j++) cov[i * H + j] -= mu[j] * mu[i];
  }
  auto val = eig(cov);
  std::ofstream o("basis.f32", std::ios::binary);
  put(o, mu);
  put(o, val);
  put(o, cov);
  f.close();
  o.close();
  req(bool(f) && bool(o), "failed to write basis");
}
extern "C" void sgeqrf_(int*, int*, float*, int*, float*, float*, int*, int*);
extern "C" void sorgqr_(int*, int*, int*, float*, int*, float*, float*, int*,
                        int*);
struct Record {
  int32_t pos, proposal[3], verify[4];
  _Float16 h[3][H];
};
static_assert(sizeof(Record) == 18464);
void multiply(const float* a, const float* b, float* c, int m, int n, int k,
              bool t = false) {
  cblas_sgemm(102, t ? 112 : 111, 111, m, n, k, 1, a, t ? k : m, b, k, 0, c, m);
}
std::vector<_Float16> halves(const Vec& v) {
  std::vector<_Float16> out(v.size());
  for (size_t j = 0; j < v.size(); j++) {
    req(std::isfinite(v[j]) && std::abs(v[j]) < 65504.f,
        "bad projection value");
    out[j] = static_cast<_Float16>(v[j]);
  }
  return out;
}
void fit(int d, const char* input, const std::string& dir) {
  req(d % 128 == 0 && d >= 128 && d <= H, "bad rank");
  Vec mu(H), sigma(H), base(S);
  std::ifstream basis("basis.f32", std::ios::binary);
  get(basis, mu);
  get(basis, sigma);
  get(basis, base);
  Vec x;
  std::ifstream rows(input, std::ios::binary);
  Record r;
  while (rows.read((char*)&r, sizeof(r)))
    for (auto& h : r.h)
      for (float f : h) x.push_back(f);
  int n = x.size() / H;
  req(rows.eof() && !rows.gcount() && n >= 3, "missing rows");
  std::cerr << "Fitting on " << n << " states\n";
  // Center the word weights but do not center the recorded inputs. In the
  // whitened word coordinates use 90% empirical second moment plus 10%
  // isotropic mass. Retain the directions with greatest score energy.
  double trace = std::inner_product(x.begin(), x.end(), x.begin(), 0.);
  Vec y(x.size()), cov(S);
  float floor = 0.1 * trace / (n * H);
  for (int i = 0; i < H; i++) {
    sigma[i] = std::max(sigma[i], sigma.back() * 1e-9f);
    for (int j = 0; j < H; j++) base[H * i + j] *= std::sqrt(sigma[i]);
  }
  multiply(base.data(), x.data(), y.data(), H, n, H, true);
  cblas_ssyrk(102, 121, 111, H, n, 0.9f / n, y.data(), H, 0, cov.data(), H);
  for (int i = 0; i < H; i++) cov[i * H + i] += floor * sigma[i];
  auto eval = eig(cov);
  std::cerr << "energy fraction "
            << std::accumulate(eval.end() - d, eval.end(), 0.) /
                   std::accumulate(eval.begin(), eval.end(), 0.)
            << "\n";
  // A common rotation preserves the low-rank product and spreads outlier
  // channels across quantization groups. Scale both factors reciprocally.
  Vec rotation(d * d), tmp(d * H), z(d * H), down(d * H), up(d * H), tau(d);
  std::mt19937 gen(1);
  std::normal_distribution<float> normal;
  for (auto& v : rotation) v = normal(gen);
  int scratch = tmp.size(), ok;
  sgeqrf_(&d, &d, rotation.data(), &d, tau.data(), tmp.data(), &scratch, &ok);
  req(ok == 0, "QR");
  sorgqr_(&d, &d, &d, rotation.data(), &d, tau.data(), tmp.data(), &scratch,
          &ok);
  req(ok == 0, "orthogonal rotation");
  multiply(cov.data() + H * (H - d), rotation.data(), z.data(), H, d, d);
  multiply(base.data(), z.data(), down.data(), H, d, H);
  for (int c = 0; c < H; c++)
    for (int j = 0; j < H; j++) base[c * H + j] /= sigma[c];
  multiply(base.data(), z.data(), up.data(), H, d, H);
  multiply(down.data(), x.data(), y.data(), d, n, H, true);
  double rms = std::sqrt(
      std::inner_product(y.begin(), y.begin() + d * n, y.begin(), 0.) /
      (d * n));
  req(rms > 0, "empty state");
  for (auto& v : down) v *= 8 / rms;
  for (auto& v : up) v *= rms / 8;
  auto mat = halves(down);
  Vec a(H * B), table(d * B);
  std::vector<_Float16> w(H * B);
  std::ifstream weights("head.f16", std::ios::binary);
  for (int rank = 0; rank < 4; rank++) {
    std::ofstream out(dir + "/rank" + std::to_string(rank) + ".bin",
                      std::ios::binary);
    put(out, std::vector<int>{0x3144484d, rank, d, H});
    put(out, mat);
    for (int i = 0; i < V / 4; i += B) {
      get(weights, w);
      if (!i) put(out, std::vector<_Float16>(w.begin(), w.begin() + H));
      for (int j = 0; j < H * B; j++) a[j] = float(w[j]) - mu[j % H];
      multiply(up.data(), a.data(), table.data(), d, B, H, true);
      put(out, halves(table));
    }
    out.close();
    req(bool(out), "save failed");
  }
}
int main(int argc, char** argv) try {
  if (argc == 3 && std::string(argv[1]) == "basis")
    compute_basis(argv[2]);
  else if (argc == 5 && std::string(argv[1]) == "fit") {
    size_t end = 0;
    int width = std::stoi(argv[2], &end);
    req(end == std::strlen(argv[2]), "invalid width");
    fit(width, argv[3], argv[4]);
  } else
    throw std::runtime_error(
        "expected basis SHARD or fit WIDTH TRAIN_FILE EXISTING_DIR");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
