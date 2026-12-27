// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Recorded TP4 replays for test_mxfp4_prompt. Both arms use the same real QPN
// weights and top-10 routes. Include after the shared prompt test fixture.
#pragma once

namespace xpp {
constexpr int Cached = 4, TwoStrips = 5;
constexpr int Blocks[] = {8, 24, 32}, Layers[] = {14, 43, 57};

struct Files {
  std::string pack, recordings, refs, index;
  int rank;
  std::array<int, 2> modes;

  std::vector<uint8_t> layer(int layer) const {
    std::ifstream manifest(index);
    std::ifstream arena(pack + "/rank" + std::to_string(rank) + ".1cw", std::ios::binary);
    require(manifest.good() && arena.good(), "missing manifest or TP4 rank");
    const std::string key = "layers." + std::to_string(layer) + ".experts.";
    std::vector<uint8_t> raw(2 * (Matrix + Matrix / 16));
    int r;
    std::string name;
    size_t offset, bytes;
    unsigned seen = 0;
    while (manifest >> r >> name >> offset >> bytes) {
      if (r != rank) continue;
      for (int part = 0; part < 4; ++part) {
        const bool scales = part & 1;
        if (name != key + (part < 2 ? "w1" : "w2") + (scales ? ".weight_scale" : ".weight"))
          continue;
        require(!(seen & (1u << part)) && bytes == (scales ? Matrix / 16 : Matrix), "tensor range");
        seen |= 1u << part;
        size_t pos = (part / 2) * (Matrix + Matrix / 16) + (scales ? Matrix : 0);
        arena.seekg(offset);
        require(arena.read(reinterpret_cast<char*>(raw.data() + pos), bytes).good(), "short tensor");
      }
    }
    require(manifest.eof() && seen == 15, "incomplete raw layer");
    return raw;
  }

  Inputs recorded(int block, int chunk, int n) const {
    auto path = recordings + "/n4096-c" + std::to_string(chunk) + "-r" +
                std::to_string(rank) + "/" + (block < 10 ? "0" : "") + std::to_string(block);
    auto x = read_file<half>((path + "-latent_in.bin").c_str(), M * H);
    auto ids = read_file<int>((path + "-top_ids.bin").c_str(), M * K);
    auto prob = read_file<float>((path + "-top_weights.bin").c_str(), M * K);
    x.resize(n * H);
    ids.resize(n * K);
    prob.resize(n * K);
    for (int i = 0; i < n * K; ++i)
      require(unsigned(ids[i]) < E && prob[i] > 0 && std::isfinite(prob[i]), "invalid recorded route");
    return Inputs(n, std::move(x), std::move(ids), std::move(prob));
  }

  void check_reference(Replay& r, int block, int chunk) const {
    auto path = refs + "/r" + std::to_string(rank) + "-b" + (block < 10 ? "0" : "") +
                std::to_string(block) + "-c" + std::to_string(chunk) + ".f32";
    const auto ref = read_file<float>(path.c_str(), M * H);
    auto error = [&](const Words& got) {
      double err = 0, den = 0;
      for (size_t i = 0; i < got.size(); ++i) {
        const double d = __half2float(got[i]) - ref[i];
        err += d * d;
        den += double(ref[i]) * ref[i];
      }
      require(den > 0 && std::isfinite(den), "invalid FP32 reference");
      return std::sqrt(err / den);
    };
    const double before = error(r.y.read()), after = error(r.z.read());
    std::printf("REFERENCE rank=%d block=%d chunk=%d rows=%d old=%.8g new=%.8g words=%zu\n",
                rank, block, chunk, r.d.num_tokens, before, after, r.words);
    require(before <= .005 && after <= before, "FP32 relative L2");
  }
};

struct Batch {
  std::vector<std::unique_ptr<Packed>> weights;
  std::vector<std::unique_ptr<Replay>> tests;
  OnecatSession session;
  OnecatStream stream;
  Batch(OnecatSession s, const Files& files, int rows, bool small, bool verify)
      : session(s), stream(onecat_session_compute_stream(s)) {
    for (int layer = 0; layer < (small ? 1 : 3); ++layer) {
      auto raw = files.layer(Layers[layer]);
      auto& first = *weights.emplace_back(std::make_unique<Packed>(raw.data(), I, H, E, s, stream));
      auto& second = *weights.emplace_back(std::make_unique<Packed>(
          raw.data() + Matrix + Matrix / 16, H, I, E, s, stream));
      for (int c = 0; c < (small ? 1 : 2); ++c) {
        auto in = files.recorded(Blocks[layer], c, rows);
        auto& test = *tests.emplace_back(std::make_unique<Replay>(in, first, second, stream));
        test.modes = files.modes;
        test.pair();
        if (test.modes[1] == TwoStrips) {
          int counts[E]{}, tiles[2]{};
          for (int id : in.ids) ++counts[id];
          for (int n : counts) {
            tiles[0] += n % 40 != 0;
            tiles[1] += n / 40;
          }
          int plan[2]{};
          CHECK_CU(cudaMemcpy(plan, test.b.ptr + test.b.count - 256, sizeof(plan),
                              cudaMemcpyDeviceToHost));
          std::printf("PARTITION rank=%d rows=%d full=%d tails=%d live=%zu\n",
                      files.rank, rows, plan[1], plan[0], test.live);
          require(plan[0] == tiles[0] && plan[1] == tiles[1], "wrong two-strip partition");
        }
        files.check_reference(test, Blocks[layer], c);
        if (verify && rows == M) {
          // Change every neighbour after the prefix. Every retained row must
          // agree with the long prompt even if its expert uses another tile.
          auto full = test.z.read();
          for (int count : {300, 1024}) {
            auto prefix = files.recorded(Blocks[layer], c, count);
            Replay shorter(prefix, first, second, stream);
            shorter.modes = test.modes;
            shorter.pair();
            files.check_reference(shorter, Blocks[layer], c);
            auto got = shorter.z.read();
            require(!std::memcmp(full.data(), got.data(), got.size() * 2), "depends on neighbours");
          }
        }
      }
    }
  }
  double measure(int arm, int reps) {
    OnecatEvent start, end;
    CHECK_OK(onecat_event_create(session, true, &start));
    CHECK_OK(onecat_event_create(session, true, &end));
    CHECK_OK(onecat_event_record(start, stream));
    for (int i = 0; i < reps; ++i)
      for (auto& r : tests) r->run(arm == 1);
    CHECK_OK(onecat_event_record(end, stream));
    CHECK_OK(onecat_event_sync(end));
    float us = 0;
    CHECK_OK(onecat_event_elapsed_us(start, end, &us));
    onecat_event_destroy(start);
    onecat_event_destroy(end);
    require(us > 0 && std::isfinite(us), "timer");
    return us;
  }
};

void time_all(const Files& files, int rows, bool quick) {
  const int ranks = quick ? 1 : 4;
  std::barrier sync(ranks);
  double times[2][4]{};
  int reps = 0;
  std::array<std::thread, 4> workers;
  int wins = 0;
  for (int rank = 0; rank < ranks; ++rank) {
    workers[rank] = std::thread([&,rank] {
      auto f = files;
      f.rank = rank;
      CHECK_CU(cudaSetDevice(rank));
      OnecatSession session;
      CHECK_OK(onecat_session_create(rank, &session));
      {
        Batch tests(session, f, rows, false, false);
        auto slowest = [&](int arm) {
          return *std::max_element(times[arm], times[arm] + ranks);
        };
        auto lap = [&](int arm, int n) {
          sync.arrive_and_wait();
          times[arm][rank] = tests.measure(arm, n);
          sync.arrive_and_wait();
        };
        const int warm = rows == M ? 24 : 80;
        lap(0, warm);
        lap(1, warm);
        if (rank == 0) {
          auto target = quick ? 200000. : 2500000.;
          reps = int(std::ceil(target * warm / std::min(slowest(0), slowest(1))));
        }
        sync.arrive_and_wait();
        for (int i = 0; i < (quick ? 3 : 5); ++i) {
          lap(i & 1, reps);
          lap(1 - (i & 1), reps);
          if (rank == 0) {
            const double a = slowest(0), b = slowest(1);
            const auto count = reps * tests.tests.size();
            std::printf("LAP rows=%d lap=%d ranks=%d layers=%zu old_us=%.3f new_us=%.3f "
                        "gain_pct=%.3f old_s=%.4f new_s=%.4f\n",
                        rows, i + 1, ranks, count, a / count, b / count,
                        100 * (1 - b / a), a * 1e-6, b * 1e-6);
            require(quick || std::min(a, b) >= 2e6, "short lap");
            wins += b < a;
          }
          for (auto& r : tests.tests) r->compare();
        }
      }
      onecat_session_destroy(session);
    });
  }
  for (int r = 0; r < ranks; ++r) workers[r].join();
  std::printf("RESULT rows=%d wins=%d/%d\n", rows, wins, quick ? 3 : 5);
}

struct Digest {
  uint64_t hash = 14695981039346656037ull;
  size_t live = 0, bad = 0;
  explicit Digest(const Words& v) {
    std::vector<uint16_t> bits(v.size());
    std::memcpy(bits.data(), v.data(), v.size() * sizeof(uint16_t));
    for (uint16_t b : bits) {
      bad += (b & 0x7c00) == 0x7c00;
      live += (b & 0x7fff) != 0;
      hash = (hash ^ b) * 1099511628211ull;
    }
  }
};

// Tiles of one size, on both sides of every number of 8-row groups. The halves
// of a tall tile are unequal at 65-72, 81-88, 97-104 and 113-120 rows. Every row
// takes the ten experts of one recorded row, so each of them gets one tile (or
// one full tile and one of 65). The digests compare two builds of the library.
void tails(OnecatSession session, const Files& files) {
  auto stream = onecat_session_compute_stream(session);
  auto raw = files.layer(Layers[0]);
  const uint8_t* second = raw.data() + Matrix + Matrix / 16;
  Packed w1(raw.data(), I, H, E, session, stream), w2(second, H, I, E, session, stream);
  // NVFP4 has a scale (E4M3) for 16 weights and here no global one. Made values,
  // 1/16 to 15/64, so that nothing leaves the range of FP16.
  Buffer<uint8_t> fine(Matrix / 8);
  std::vector<uint8_t> made(fine.count);
  for (size_t i = 0; i < made.size(); ++i) made[i] = 0x18 + (i * 7 + i / 32) % 16;
  fine.upload(made.data());
  auto fingerprint = [](const Buffer<half>& b) {
    const Digest d(b.read());
    if (d.bad || d.live <= b.count / 2)
      std::fprintf(stderr, "%zu of %zu output words are not zero, %zu not finite\n", d.live,
                   b.count, d.bad);
    require(!d.bad && d.live > b.count / 2, "output has nothing to compare");
    return d.hash;
  };
  for (int rows : {65, 66, 72, 73, 80, 81, 88, 89, 96, 97, 104, 105, 112, 113, 120, 121, 127,
                   128, 193, 241}) {
    auto in = files.recorded(Blocks[0], 0, rows);
    const auto route = files.recorded(Blocks[0], 0, 38).ids;
    for (int i = 0; i < rows * K; ++i) in.ids[i] = route[37 * K + i % K];
    Replay r(in, w1, w2, stream);
    uint64_t hash[3];
    for (int mode : {SharedScale, Cached}) {
      r.modes = {0, mode};
      r.pair();
      hash[mode == Cached] = fingerprint(r.y);
    }
    require(hash[0] == hash[1], "mode 0 differs from itself");
    r.d.w1_qscales = r.d.w2_qscales = fine.ptr;
    r.d.w1_gscales = r.d.w2_gscales = nullptr;
    r.modes = {1, 1};
    r.pair();
    hash[2] = fingerprint(r.z);
    std::printf("TAIL rows=%d mxfp4=%016llx nvfp4=%016llx words=%zu live=%zu\n", rows,
                (unsigned long long)hash[0], (unsigned long long)hash[2], r.words, r.live);
  }
}

// What serves today at this size with every earlier switch on.
int served_mode(int rows) {
  return rows == M ? TwoStrips : rows >= 1024 ? Cached : SharedScale;
}

// The one-block kernel where its tiles have edges: every number of rows one
// expert can get from 1 to 4,096, small chunks with one crowded route, a chunk
// cut by a small workspace, and a recorded graph whose input changes.
void edges(OnecatSession session, const Files& files, bool all) {
  auto stream = onecat_session_compute_stream(session);
  auto raw = files.layer(Layers[0]);
  Packed w1(raw.data(), I, H, E, session, stream);
  Packed w2(raw.data() + Matrix + Matrix / 16, H, I, E, session, stream);
  const auto route = files.recorded(Blocks[0], 0, 38).ids;
  size_t words = 0, live = 0;
  auto done = [&](const Replay& r) {
    words += r.words;
    live += r.live;
  };
  for (int rows = 65; rows <= (all ? 128 : 81); rows += all ? 1 : 8) {
    auto in = files.recorded(Blocks[0], 0, rows);
    for (int i = 0; i < rows * K; ++i) in.ids[i] = route[37 * K + i % K];
    Replay r(in, w1, w2, stream);
    r.modes = {0, OneBlock};
    r.pair();
    done(r);
  }
  for (int rows : {65, 66, 100, 299, 511, 1023, 1025, 2049, 4095}) {
    Replay r(files.recorded(Blocks[0], 1, rows), w1, w2, stream);
    r.modes = {served_mode(rows), OneBlock};
    r.pair();
    done(r);
  }
  std::printf("SIZES words=%zu live=%zu\n", words, live);
  auto in = files.recorded(Blocks[0], 0, M);
  Replay r(in, w1, w2, stream);
  r.modes = {0, OneBlock};
  {
    // A graph of the new kernel must see new inputs, and a workspace for 1,000
    // rows must give the same 4,096 rows.
    r.pair();
    const auto before = r.z.read();
    OnecatGraphCache cache;
    CHECK_OK(onecat_graph_cache_create(session, &cache));
    CHECK_OK(onecat_graph_begin_capture(cache, stream));
    r.run(true);
    CHECK_OK(onecat_graph_end_capture(cache, 1, stream));
    std::reverse(in.x.begin(), in.x.end());
    r.x.upload(in.x.data());
    r.z.poison();
    r.b.poison();
    CHECK_CU(cudaDeviceSynchronize());
    r.run(false);
    CHECK_OK(onecat_graph_launch(cache, 1, stream));
    r.compare();
    const auto after = r.z.read();
    require(std::memcmp(before.data(), after.data(), before.size() * 2), "graph kept its input");
    onecat_graph_cache_destroy(cache);
    const Layout small(1000, K, E);
    r.z.poison();
    CHECK_CU(cudaDeviceSynchronize());
    r.d.workspace_bytes = small.bytes;
    r.run(true);
    CHECK_OK(onecat_stream_sync(stream));
    r.d.workspace_bytes = r.b.count;
    const auto cut = r.z.read();
    require(!std::memcmp(after.data(), cut.data(), after.size() * 2), "small workspace");
    std::puts("GRAPH and small workspace equal");
  }
  for (int i = 0; i < (all ? 20 : 1); ++i) r.pair();
  if (all) {
    for (int n = 0; n <= M / 2; n += K) {
      in.split(n);
      r.ids.upload(in.ids.data());
      r.pair();
    }
  }
  std::printf("SWEEP words=%zu live=%zu\n", r.words, r.live);
}

int main_run(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  require(argc >= 3, "expected --xpp|--experts cpu|mem|tails|few|edges|verify|quick|time");
  std::string action(argv[2]);
  OnecatMoeMxfp4LatentDesc d{};
  d.num_experts = E;
  d.top_k = K;
  d.hidden_size = H;
  d.intermediate_size = I;
  for (int mode : {SharedScale, Cached, TwoStrips, OneBlock}) {
    d.scale_mode = mode;
    CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&d, nullptr));
  }
  if (action == "cpu") {
    Words made(1000);
    for (int i = 0; i < 1000; ++i) made[i] = __float2half(i * .01f - 3.f);
    const Digest d(made);
    made[7] = __float2half(1.f);
    require(d.live == 999 && !d.bad && d.hash != Digest(made).hash, "digest");
    return 0;
  }
  require(argc == 8, "--xpp ACTION PACK RECORDINGS REFS INDEX ROWS");
  const std::string task = argv[1];
  Files files{argv[3], argv[4], argv[5], argv[6], 0,
              {task == "--xpp40" ? Cached : SharedScale, task == "--xpp" ? Cached : TwoStrips}};
  int rows = std::stoi(argv[7]);
  if (task == "--experts") {
    require(rows > 64 && rows <= M, "row count");
    files.modes = {served_mode(rows), OneBlock};
  } else {
    require(rows == 300 || rows == 1024 || rows == M, "row count");
  }
  std::printf("Recorded TP4 latent_in/top_ids/top_weights, full expert layers, modes %d versus %d\n",
              files.modes[0], files.modes[1]);
  if (action == "quick" || action == "time") {
    time_all(files, rows, action == "quick");
  } else {
    require(action == "mem" || action == "verify" || action == "tails" || action == "edges" ||
                action == "few",
            "unknown XPP action");
    for (int rank = 0; rank < (action == "verify" ? 4 : 1); ++rank) {
      files.rank = rank;
      CHECK_CU(cudaSetDevice(rank));
      OnecatSession session;
      CHECK_OK(onecat_session_create(rank, &session));
      {
        if (action == "tails") {
          tails(session, files);
        } else if (action == "edges" || action == "few") {
          edges(session, files, action == "edges");
        } else if (action == "mem") {
          Batch small(session, files, 300, true, false);
          Batch large(session, files, M, true, false);
        } else {
          Batch verify(session, files, M, false, true);
        }
      }
      onecat_session_destroy(session);
    }
  }
  std::puts("PASS");
  return 0;
}
}  // namespace xpp
