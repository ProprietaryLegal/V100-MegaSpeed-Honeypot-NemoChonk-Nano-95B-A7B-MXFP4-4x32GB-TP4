// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// State snapshots must match onecat_gdp_forward even after a rejected suffix.
#include "gdp_single_reference.cuh"
#include "kernels/ssm/gdp_single.cuh"
#include "onecat/ops.h"
#include "runtime/internal.hpp"
#include <cstring>

namespace {
using namespace reference;
void status(OnecatStatus e) {
  if (e != ONECAT_OK) require(false, onecat_last_error());
}
void status(cudaError_t e) {
  if (e != cudaSuccess) require(false, cudaGetErrorString(e));
}
void launch(OnecatSession sess, OnecatGdpStepDesc& d, OnecatStream st, bool single) {
  if (single)
    status(onecat_gdp_forward_single(sess, &d, st));
  else
    status(onecat_gdp_forward(sess, &d, st));
}
// Walk the actual per-thread channel map on exact-sized arrays before a GPU
// launch. Each destination, including each history tap, needs one writer.
void addresses() {
  namespace impl = onecat::sm70::gdp_single;
  for (const int rows : Rows) {
    Vec<int> hist(rows * C * 3), state(rows * S / 4), out(rows * O / 2);
    for (int t = 0; t < rows; ++t) {
      for (int h = 0; h < 6; ++h) {
        for (int part = 0; part < impl::parts; ++part)
          for (int tid = 0; tid < impl::threads; ++tid) {
            for (int i : {part == 0 ? tid : -1, tid < impl::slice * 3
                                                    ? 512 + tid / impl::slice * 64 +
                                                          part * impl::slice + tid % impl::slice
                                                    : -1}) {
              if (i < 0) continue;
              const int c = impl::channel(h, i);
              for (int j = 0; j < 3; ++j) ++hist.at((t * C + c) * 3 + j);
            }
            for (int j = 0; j < impl::rows_per_warp; ++j) {
              int v = part * impl::slice + (tid / 32) * impl::rows_per_warp + j;
              ++state.at(((t * O + h * 64 + v) * 32) + tid % 32);
            }
            if (part == 0 && tid < 32) ++out.at((t * 6 + h) * 32 + tid);
          }
      }
    }
    for (const auto* counts : {&hist, &state, &out})
      require(std::all_of(counts->begin(), counts->end(), [](int n) { return n == 1; }),
              "writer map");
    std::printf("rows=%d: %zu history, %zu state and %zu output words covered once\n", rows,
                hist.size(), state.size() * 4, out.size() * 2);
  }
}

template <class T>
struct Buffer {
  T* p;
  size_t n;
  explicit Buffer(size_t count) : n(count) {
    status(cudaMalloc(&p, n * sizeof(T)));
    clear();
  }
  explicit Buffer(const Vec<T>& x) : Buffer(x.size()) { upload(x); }
  Buffer(const Buffer&) = delete;
  ~Buffer() { status(cudaFree(p)); }
  void clear(int byte = 0) { status(cudaMemset(p, byte, n * sizeof(T))); }
  void upload(const Vec<T>& x) {
    require(n == x.size(), "upload length");
    status(cudaMemcpy(p, x.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  }
  Vec<T> host() const {
    Vec<T> x(n);
    status(cudaMemcpy(x.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return x;
  }
};

template <class T>
bool same(const Buffer<T>& a, const Buffer<T>& b, const char* name, bool expect_diff = false) {
  auto x = a.host(), y = b.host();
  require(x.size() == y.size() && !x.empty(), "empty comparison");
  if (std::memcmp(x.data(), y.data(), x.size() * sizeof(T)) == 0) return true;
  if (!expect_diff) {
    for (size_t i = 0; i < x.size(); ++i) {
      if (std::memcmp(&x[i], &y[i], sizeof(T)) != 0) {
        std::fprintf(stderr, "%s[%zu] old %.10g new %.10g\n", name, i, float(x[i]), float(y[i]));
        break;
      }
    }
  }
  return false;
}
template <class T>
void check_values(const Buffer<T>& b) {
  size_t nz = 0;
  for (T v : b.host()) {
    require(std::isfinite(float(v)), "non-finite");
    nz += float(v) != 0;
  }
  require(nz > 0, "all zero");
  std::printf(" %zu/%zu nonzero", nz, b.n);
}

struct Weights {
  Buffer<Half> input{H * P}, output{O * H}, taps, norm, pre, post, tokens;
  Buffer<float> a, dt, reader, writer, retention, next;
  Weights(const Layer& w, OnecatStream st)
      : taps(w.taps),
        norm(w.norm),
        pre(w.pre),
        post(w.post),
        tokens(w.tokens),
        a(w.a),
        dt(w.dt),
        reader(w.reader),
        writer(w.writer),
        retention(w.retention),
        next(w.next) {
    auto pack = [&](Buffer<Half>& dst, const Vec<Half>& src, int n, int k, int tile) {
      Buffer<Half> raw(src);
      status(cudaDeviceSynchronize());
      const void* p = raw.p;
      status(onecat_fp16_pack_m8_concat(&p, &n, 1, dst.p, k, tile, st));
      status(onecat_stream_sync(st));
    };
    pack(input, w.input, P, H, 16);
    pack(output, w.output, H, O, 32);
  }
};

struct Arm {
  const int rows, seqs;
  const bool single;
  OnecatSession sess;
  OnecatStream stream;
  Weights& w;
  Buffer<Half> qkv{size_t(rows) * P}, postconv{size_t(rows) * C}, history{size_t(rows) * C * 3},
      out{size_t(rows) * O};
  Buffer<Half> x{size_t(rows) * H}, update{size_t(rows) * H}, residual{size_t(rows) * 3 * H},
      hidden{size_t(rows) * H};
  Buffer<float> state{size_t(rows) * S}, raw{size_t(rows) * O};
  Buffer<int> starts{size_t(seqs) + 1}, slot{size_t(seqs)}, snap{size_t(rows)};
  Buffer<unsigned> done{size_t(seqs) * 6};
  OnecatGdpStepDesc d{};
  cudaGraphExec_t graph = nullptr;
  Arm(int count, int batch, bool fused, bool verify, OnecatSession s, Weights& weights)
      : rows(count),
        seqs(batch),
        single(fused),
        sess(s),
        stream(onecat_session_compute_stream(s)),
        w(weights) {
    Vec<int> begin(seqs + 1), dst(rows);
    for (int i = 0; i <= seqs; ++i) begin[i] = i * rows / seqs;
    for (int i = 0; i < rows; ++i) dst[i] = i;
    starts.upload(begin);
    begin.pop_back();
    slot.upload(begin);
    snap.upload(dst);
    d.qkv_raw = qkv.p;
    d.gate_z = qkv.p + C;
    d.decay_raw = qkv.p + C + O;
    d.beta_raw = qkv.p + C + O + 6;
    d.conv_weight = w.taps.p;
    d.a_log = w.a.p;
    d.dt_bias = w.dt.p;
    d.o_norm_weight = w.norm.p;
    d.conv_state = history.p;
    d.ssm_state = state.p;
    d.state_slots = slot.p;
    d.out_state_slots = verify ? snap.p : nullptr;
    d.query_start_loc = starts.p;
    d.qkv_conv_scratch = single ? static_cast<void*>(done.p) : static_cast<void*>(postconv.p);
    d.o_f32_scratch = raw.p;
    d.output = out.p;
    d.num_tokens = rows;
    d.num_seqs = seqs;
    d.num_k_heads = d.num_v_heads = 6;
    d.k_head_dim = 128;
    d.v_head_dim = 64;
    d.householder_rank = 3;
    d.conv_kernel = 4;
    d.qkv_row_stride = d.z_row_stride = d.decay_row_stride = d.beta_row_stride = P;
    d.out_row_stride = O;
    d.rms_eps = 1.e-5f;
    d.qk_l2_eps = 1.e-6f;
    d.dt_bias_fp32 = true;
    d.per_channel_norm_weight = true;
    status(cudaDeviceSynchronize());
  }
  ~Arm() {
    if (graph) status(cudaGraphExecDestroy(graph));
  }
  void multiply(const Half* src, const Half* mat, Half* dst, int n, int k, int tile) {
    OnecatGemmFp16M8PackedDesc g{};
    g.a = src;
    g.w_packed = mat;
    g.c = dst;
    g.m = rows;
    g.k = k;
    g.n = n;
    g.tile = tile;
    g.warps = 8;
    g.alpha = 1.f;
    status(onecat_gemm_fp16_m8_packed(&g, stream));
  }
  void layer() {
    multiply(x.p, w.input.p, qkv.p, P, H, 16);
    launch(sess, d, stream, single);
    multiply(out.p, w.output.p, update.p, H, O, 32);
    OnecatWideResDesc r{};
    r.streams_in = r.streams_out = residual.p;
    r.update = update.p;
    r.write_logit = w.writer.p;
    r.retention_logit = w.retention.p;
    r.read_logit1 = w.next.p;
    r.norm_weight1 = w.post.p;
    r.out1 = hidden.p;
    r.num_tokens = rows;
    r.num_streams = 3;
    r.hidden_size = H;
    r.max_forget = .1f;
    r.eps1 = r.eps2 = 1.e-5f;
    status(onecat_wide_res_write_read_rmsnorm_fp16(&r, stream));
  }
  void init(int offset) {
    status(onecat_wide_res_init_fp16(w.tokens.p + offset * H, residual.p, rows, 3, H, stream));
    OnecatWideResDesc r{};
    r.streams_in = residual.p;
    r.read_logit1 = w.reader.p;
    r.norm_weight1 = w.pre.p;
    r.out1 = x.p;
    r.num_tokens = rows;
    r.num_streams = 3;
    r.hidden_size = H;
    r.max_forget = .1f;
    r.eps1 = r.eps2 = 1.e-5f;
    status(onecat_wide_res_write_read_rmsnorm_fp16(&r, stream));
  }
  void capture() {
    init(0);
    layer();
    status(onecat_stream_sync(stream));
    cudaGraph_t recorded;
    status(cudaStreamBeginCapture(stream->stream, cudaStreamCaptureModeThreadLocal));
    layer();
    status(cudaStreamEndCapture(stream->stream, &recorded));
    size_t nodes = 0;
    status(cudaGraphGetNodes(recorded, nullptr, &nodes));
    std::printf("rows=%d seqs=%d single=%d nodes=%zu\n", rows, seqs, single, nodes);
    require(nodes == size_t(single ? 4 : 6), "unexpected graph node count");
    status(cudaGraphInstantiate(&graph, recorded, 0));
    status(cudaGraphDestroy(recorded));
  }
  void replay() { status(cudaGraphLaunch(graph, stream->stream)); }
  void reset() {
    history.clear();
    state.clear();
    out.clear(0xff);
    status(cudaDeviceSynchronize());
  }
  void compare(const Arm& b, bool inspect) const {
    require(same(out, b.out, "output") && same(history, b.history, "history") &&
                same(state, b.state, "state") && same(hidden, b.hidden, "next input") &&
                same(residual, b.residual, "wide residual"),
            "byte mismatch");
    if (inspect) {
      for (auto count : b.done.host()) require(count == 0, "stale head counter");
      check_values(out);
      check_values(history);
      check_values(state);
      check_values(hidden);
      std::puts("");
    }
  }
};

void verify_reference(OnecatSession sess, Weights& w, const std::string& dir) {
  std::ifstream f(dir + "/fp32.bin", std::ios::binary);
  auto input = read<Half>(f, 4 * P);
  auto history = read<Half>(f, 4 * C * 3);
  auto state = read<float>(f, 4 * S);
  auto output = read<float>(f, 4 * O);
  Arm old(4, 1, false, true, sess, w), single(4, 1, true, true, sess, w);
  auto run = [&](Arm& arm, const Vec<Half>& x) {
    arm.qkv.upload(x);
    arm.reset();
    launch(sess, arm.d, arm.stream, arm.single);
    status(onecat_stream_sync(arm.stream));
  };
  run(old, input);
  require(close(output, old.out.host()) && close(state, old.state.host()) &&
              !std::memcmp(history.data(), old.history.host().data(), history.size() * 2),
          "reference");
  for (int fault = 0; fault < 5; ++fault) {
    auto bad = input;
    for (int t = 0; t < 4; ++t) {
      Half* b = bad.data() + t * P;
      if (fault == 0) std::fill_n(b, P, __float2half(0));
      if (fault == 1 && t == 3) std::copy_n(b - P, P, b);
      if (fault == 2) std::fill_n(b + C, O, __float2half(0));
      if (fault == 3) std::fill_n(b + Q, 3 * Q, __float2half(0));
      if (fault == 4) std::fill_n(b + 4 * Q, C - 4 * Q, __float2half(0));
    }
    run(single, bad);
    require(!same(old.out, single.out, "fault", true), "undetected GPU fault");
  }
  run(single, input);
  require(close(output, single.out.host()) && close(state, single.state.host()),
          "single reference");
  old.compare(single, false);
  std::puts("five altered GPU calls detected");
}

void compare_graphs(Arm& old, Arm& single, int steps) {
  Vec<Half> first;
  for (int i = 0; i < steps; ++i) {
    if (i <= 20) {
      old.reset();
      single.reset();
    }
    const int offset = i < 20 ? 0 : ((i * 37) % (257 - old.rows));
    for (auto* arm : {&old, &single}) {
      if (arm->d.out_state_slots) {
        // Each group keeps its base token plus 0..3 drafts. Rotate the
        // physical destinations so the read slot aliases every write position.
        const int k = arm->rows / arm->seqs;
        Vec<int> src(arm->seqs), dst(arm->rows);
        for (int j = 0; j < arm->seqs; ++j) {
          const int prior = i <= 20 ? 0 : (i - 21 + j) % k;
          src[j] = j * k + (i <= 20 ? 0 : (prior + (i - 21) / k) % k);
          for (int v = 0; v < k; ++v)
            dst[j * k + v] = j * k + (v + (i <= 20 ? 0 : (i - 20) / k)) % k;
        }
        arm->slot.upload(src);
        arm->snap.upload(dst);
      }
      arm->init(offset);
      status(cudaMemsetAsync(arm->out.p, 0xff, arm->out.n * 2, arm->stream->stream));
      arm->replay();
      status(onecat_stream_sync(arm->stream));
    }
    old.compare(single, i == 0 || i == steps - 1);
    if (i == 0) first = single.out.host();
    if (i > 0 && i < 20)
      require(!std::memcmp(first.data(), single.out.host().data(), first.size() * 2),
              "repeated graph changed output");
  }
  std::printf("equal rows=%d seqs=%d steps=%d compared_bytes=%zu\n", old.rows, old.seqs, steps,
              steps * (old.out.n * 2 + old.history.n * 2 + old.state.n * 4 + old.hidden.n * 2 +
                       old.residual.n * 2));
}

void edges(OnecatSession sess, Weights& w) {
  for (int rows : {1, 12}) {
    Arm old(rows, (rows + 3) / 4, false, rows > 1, sess, w),
        single(rows, (rows + 3) / 4, true, rows > 1, sess, w);
    for (auto* arm : {&old, &single}) {
      arm->init(0);
      arm->layer();
      status(onecat_stream_sync(arm->stream));
    }
    old.compare(single, true);
    if (rows == 12) {
      for (auto* arm : {&old, &single}) {
        arm->starts.upload({1, 5, 5, 9});
        arm->slot.upload({4, 6, -1});
        arm->snap.upload({-1, 2, -1, 4, 0, -1, -1, -1, -1, -1, -1, -1});
        arm->out.clear(0xff);
        status(cudaDeviceSynchronize());
        launch(sess, arm->d, arm->stream, arm->single);
        status(onecat_stream_sync(arm->stream));
      }
      old.compare(single, true);
    }
  }
}

void time_laps(Arm& old, Arm& single, int reps) {
  constexpr int laps = 4;
  cudaEvent_t start, end;
  status(cudaEventCreate(&start));
  status(cudaEventCreate(&end));
  // The card can start at its idle clock. Exercise both complete graphs before the first pair.
  for (int i = 0; i < 4096; ++i) {
    old.replay();
    single.replay();
  }
  status(onecat_stream_sync(old.stream));
  auto time = [&](Arm& arm, int i) {
    arm.reset();
    arm.init(i * 13);
    const auto st = arm.stream->stream;
    for (int j = 0; j < 100; ++j) arm.replay();
    status(cudaEventRecord(start, st));
    for (int j = 0; j < reps; ++j) arm.replay();
    status(cudaEventRecord(end, st));
    status(cudaEventSynchronize(end));
    float ms;
    status(cudaEventElapsedTime(&ms, start, end));
    return ms * 1000 / reps;
  };
  float low = 1.e10f, high = 0, least = 1.e10f;
  for (int i = 0; i < laps; ++i) {
    float a, b;
    if (i % 2 == 0) {
      a = time(old, i);
      b = time(single, i);
    } else {
      b = time(single, i);
      a = time(old, i);
    }
    old.compare(single, i == 0);
    std::printf("rows=%d seqs=%d lap=%d old_us=%.5f one_us=%.5f saving_us=%.5f\n", old.rows,
                old.seqs, i, a, b, a - b);
    low = std::min(low, a);
    high = std::max(high, a);
    least = std::min(least, a - b);
  }
  std::printf("rows=%d seqs=%d spread_us=%.5f min_saving_us=%.5f %s\n", old.rows, old.seqs,
              high - low, least, least > high - low ? "FASTER" : "NO GAIN SHOWN");
  status(cudaEventDestroy(start));
  status(cudaEventDestroy(end));
}
}  // namespace

int main(int argc, char** argv) {
  using namespace reference;
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc == 1) {
    addresses();
    OnecatGdpStepDesc d{};
    require(onecat_gdp_forward_single(nullptr, nullptr, nullptr) == ONECAT_ERR_INVALID_ARG, "null");
    require(onecat_gdp_forward_single(nullptr, &d, nullptr) == ONECAT_OK, "empty");
    d.num_seqs = 1;
    d.num_tokens = 13;
    require(onecat_gdp_forward_single(nullptr, &d, nullptr) == ONECAT_ERR_INVALID_ARG,
            "unsupported");
    return 0;
  }
  require(argc == 3, "test_gdp_single --smoke|--check|--large|--time|--time-one DIR");
  const std::string mode = argv[1], dir = argv[2];
  require(mode == "--smoke" || mode == "--check" || mode == "--large" || mode == "--time" ||
              mode == "--time-one",
          "unknown mode");
  std::ifstream f(dir + "/layer.bin", std::ios::binary);
  Layer layer(f);
  OnecatSession sess;
  status(onecat_session_create(0, &sess));
  {
    Weights w(layer, onecat_session_compute_stream(sess));
    if (mode == "--smoke")
      edges(sess, w);
    else {
      if (mode == "--check") verify_reference(sess, w, dir);
      for (int rows : Rows) {
        if (mode == "--time-one" && rows != 1) continue;
        if ((mode == "--check" && rows > 4) || (mode == "--large" && rows <= 4)) continue;
        const int batch = (rows + 3) / 4;
        Arm old(rows, batch, false, rows > 1, sess, w),
            single(rows, batch, true, rows > 1, sess, w);
        old.capture();
        single.capture();
        if (mode == "--check" || mode == "--large")
          compare_graphs(old, single, 4116);
        else
          time_laps(old, single, mode == "--time-one" ? 8192 : 1536);
      }
    }
  }
  onecat_session_destroy(sess);
  std::puts("completed");
}
