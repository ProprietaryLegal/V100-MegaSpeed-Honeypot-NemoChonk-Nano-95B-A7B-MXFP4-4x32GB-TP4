// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Independent CPU FP64 oracle for the 4096x512x3072 prompt router.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
constexpr int M=4096, N=512, K=3072;
std::vector<double> read_rows(const char* path, int rows) {
  std::ifstream f(path,std::ios::binary);
  std::vector<_Float16> h(rows*K);
  if (!f.read(reinterpret_cast<char*>(h.data()),h.size()*sizeof(_Float16)) || f.peek()!=EOF)
    throw std::runtime_error(path);
  return {h.begin(),h.end()};
}
void check_maps(int columns) {
  // One CTA covers 128 rows by 128 columns. Each lane owns two rows
  // and four columns of an 8x8 quadrant in each of 16 fragments.
  std::vector<int> owners(128*columns), writes(512);
  for(int t=0;t<128;++t) {
    int lane=t%32, w=t/32;
    int x=(t/4)*4+((t/4&2)>>1)+((t/4&8)>>2);
    for(int group=0;group<4;++group) ++writes.at(group*128+(x^(t%4)));
    for(int i=0;i<4;++i) for(int j=0;j<4;++j) for(int f=0;f<8;++f) {
      int row=(w/2)*64+i*16+((lane&4)*2)+((lane&16)/4)+(lane&1)+(f&2);
      int base=(w%2)*64+j*16+(lane&8)+(lane&2);
      if(base>=columns) continue;
      int col=base+(f&4)+(f&1);
      if(col>=columns) throw std::runtime_error("column");
      ++owners.at(row*columns+col);
    }
  }
  for(int count:owners) if(count!=1) throw std::runtime_error("output ownership");
  for(int count:writes) if(count!=1) throw std::runtime_error("shared ownership");
}
}
int main(int argc,char** argv) {
  check_maps(128);
  check_maps(4640%128);  // Last tile of the state projection in the replay.
  if(argc==2 && std::string_view(argv[1])=="--maps") return 0;
  if(argc!=4) return 2;
  auto a=read_rows(argv[1],M), b=read_rows(argv[2],N);
  std::vector<double> ref(M*N);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for(int m=0;m<M;++m) for(int n=0;n<N;++n) {
    double sum=0;
#ifdef _OPENMP
#pragma omp simd reduction(+:sum)
#endif
    for(int k=0;k<K;++k) sum+=a[m*K+k]*b[n*K+k];
    ref[m*N+n]=sum;
  }
  double norm=0;
  for(double v:ref) norm+=v*v;
  if(!(std::isfinite(norm) && norm>0)) return 3;
  std::ofstream f(argv[3],std::ios::binary);
  f.write(reinterpret_cast<const char*>(ref.data()),ref.size()*sizeof(double));
  f.close();
  if(!f) return 4;
  std::printf("PASS 16384 output, 512 shared destinations. %s %zu FP64 logits norm %.10g\n",
              argv[1],ref.size(),std::sqrt(norm));
}
