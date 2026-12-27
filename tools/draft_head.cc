// draft_head MODEL_SHARD PROJECTION FOLDER : makes the drafter's small word table, once, from the model's own head.
//
// The drafter ranks 262,144 words for every draft. With all 3,072 columns of the head that is most of its time. This
// writes the same words with 768 columns: table = (head - mean word) * up. The engine multiplies a hidden state by
// `down` first, ranks with the table, and scores the best words again with the full head. Drafts are proposals; the
// model's own full head checks every one of them.
//
// PROJECTION holds `down` and then `up`, each 768 x 3,072 in FP16. engine/tools/v2/m5_draft_head.cc fitted them on the
// drafter's states while the model answered config/draft-head-prompts.txt.
// Out: FOLDER/rank0.bin to rank3.bin, 105 MB each: four int32 (mark, card, 768, 3072), `down`, the first word of the
// card's quarter of the head (the engine compares it with the model it loaded), the table.
#include <immintrin.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {
constexpr int kColumns = 3072, kWidth = 768, kWords = 262144, kCards = 4, kBlock = 64, kTile = 64;

[[noreturn]] void stop(const std::string& why) {
  std::fprintf(stderr, "draft_head: %s\n", why.c_str());
  std::exit(1);
}

template <class T>
void read(std::ifstream& f, T* to, size_t n, const char* what) {
  if (!f.read(reinterpret_cast<char*>(to), static_cast<std::streamsize>(n * sizeof(T)))) stop(std::string("cannot read ") + what);
}

template <class T>
void write(std::ofstream& f, const T* from, size_t n) {
  if (!f.write(reinterpret_cast<const char*>(from), static_cast<std::streamsize>(n * sizeof(T)))) stop("cannot write: is the disk full?");
}

void to_half(const float* from, uint16_t* to, size_t n) {
  for (size_t i = 0; i < n; i += 8) _mm_storeu_si128(reinterpret_cast<__m128i*>(to + i), _mm256_cvtps_ph(_mm256_loadu_ps(from + i), _MM_FROUND_TO_NEAREST_INT));
}

float from_bfloat(uint16_t v) {
  const uint32_t bits = uint32_t(v) << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

/// Where the bytes of `output.weight` begin in the shard.
size_t find_head(std::ifstream& shard) {
  uint64_t length = 0;
  read(shard, &length, 1, "the shard's header");
  if (length == 0 || length > 100'000'000) stop("that is no safetensors file");
  std::string header(length, '\0');
  read(shard, header.data(), length, "the shard's header");
  const std::string want = "\"output.weight\":{\"dtype\":\"BF16\",\"shape\":[262144,3072],\"data_offsets\":[";
  const size_t at = header.find(want);
  if (at == std::string::npos) stop("no BF16 head of 262,144 words and 3,072 columns in that shard");
  return 8 + length + std::strtoull(header.c_str() + at + want.size(), nullptr, 10);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) stop("usage: draft_head MODEL_SHARD PROJECTION FOLDER");
  std::vector<uint16_t> down(size_t(kWidth) * kColumns), up16(down.size());
  std::ifstream projection(argv[2], std::ios::binary);
  read(projection, down.data(), down.size(), "the projection");
  read(projection, up16.data(), up16.size(), "the projection");
  std::vector<float> up(up16.size());  // turned: a row for every column of the head
  for (int w = 0; w < kWidth; ++w)
    for (int c = 0; c < kColumns; ++c) up[size_t(c) * kWidth + w] = _cvtsh_ss(up16[size_t(w) * kColumns + c]);

  std::ifstream shard(argv[1], std::ios::binary);
  const size_t begin = find_head(shard);
  std::vector<uint16_t> head(size_t(kWords) * kColumns);
  shard.seekg(static_cast<std::streamoff>(begin));
  read(shard, head.data(), head.size(), "the head");
  std::vector<double> sum(kColumns);
  for (size_t i = 0; i < head.size(); ++i) sum[i % kColumns] += from_bfloat(head[i]);
  std::vector<float> mean(kColumns);
  for (int c = 0; c < kColumns; ++c) mean[c] = float(sum[c] / kWords);

  std::vector<uint16_t> table(size_t(kWords) * kWidth);
#pragma omp parallel for schedule(dynamic, 4)
  for (int block = 0; block < kWords / kBlock; ++block) {
    std::vector<float> in(size_t(kBlock) * kColumns), out(size_t(kBlock) * kWidth, 0.f);
    const uint16_t* words = head.data() + size_t(block) * kBlock * kColumns;
    for (size_t i = 0; i < in.size(); ++i) in[i] = from_bfloat(words[i]) - mean[i % kColumns];
    for (int tile = 0; tile < kColumns; tile += kTile)
      for (int w = 0; w < kBlock; ++w) {
        float* o = out.data() + size_t(w) * kWidth;
        for (int c = tile; c < tile + kTile; c += 4) {
          const float* x = in.data() + size_t(w) * kColumns + c;
          const float* u = up.data() + size_t(c) * kWidth;
#pragma omp simd
          for (int j = 0; j < kWidth; ++j) o[j] += x[0] * u[j] + x[1] * u[kWidth + j] + x[2] * u[2 * kWidth + j] + x[3] * u[3 * kWidth + j];
        }
      }
    to_half(out.data(), table.data() + size_t(block) * kBlock * kWidth, out.size());
  }

  const size_t mine = size_t(kWords) / kCards;
  for (int card = 0; card < kCards; ++card) {
    std::ofstream file(std::string(argv[3]) + "/rank" + std::to_string(card) + ".bin", std::ios::binary);
    const int32_t mark[4] = {0x3144484d, card, kWidth, kColumns};
    write(file, mark, 4);
    write(file, down.data(), down.size());
    float first[kColumns];
    uint16_t first16[kColumns];
    for (int c = 0; c < kColumns; ++c) first[c] = from_bfloat(head[card * mine * kColumns + c]);
    to_half(first, first16, kColumns);
    write(file, first16, kColumns);
    write(file, table.data() + card * mine * kWidth, mine * kWidth);
    file.close();
    if (!file) stop("cannot write: is the disk full?");
  }
}
