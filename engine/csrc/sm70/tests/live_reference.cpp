// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Independent FP32 oracle. Reads the packed file's original row-major weights,
// never the kernel's QPN layout or its routing decisions.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int H=3072, L=768, I=1024, E=512, K=10;
template<typename T> std::vector<T> load(const char* name, size_t n) {
  std::vector<T> data(n);
  std::ifstream f(name,std::ios::binary);
  if (!f.read(reinterpret_cast<char*>(data.data()),n*sizeof(T)) || f.peek()!=EOF)
    throw std::runtime_error(name);
  return data;
}
using Matrix = std::vector<_Float16>;
float dot(const Matrix& w,int r,const std::vector<float>& x) {
  float v=0;
  for (size_t c=0;c<x.size();++c) v+=float(w[r*x.size()+c])*x[c];
  return v;
}
struct Experts {
  std::vector<unsigned char> codes,scales;
  Experts(const char* w,const char* s):codes(load<unsigned char>(w,E*L*I/2)),
      scales(load<unsigned char>(s,E*L*I/32)) {}
  float row(int index,const std::vector<float>& x) const {
    constexpr float fp4[]={0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6};
    float y=0;
    for (size_t c=0;c<x.size();c+=32) {
      const auto base=index*x.size()+c;
      float partial=0;
      for (size_t j=0;j<32;j+=2) {
        auto b=codes[(base+j)/2];
        partial+=x[c+j]*fp4[b&15]+x[c+j+1]*fp4[b>>4];
      }
      y+=std::ldexp(partial,scales[base/32]-127);
    }
    return y;
  }
};
}

int main() {
  auto embed=load<_Float16>("input",12*H);
  auto gate=load<_Float16>("gate",E*H);
  auto down=load<_Float16>("down",L*H);
  auto bias=load<float>("bias",E);
  Experts w1("w1","w1.scale"), w2("w2","w2.scale");
  std::ofstream file("reference",std::ios::binary);
  file.exceptions(std::ios::failbit|std::ios::badbit);
  for (int t=0;t<12;++t) {
    std::vector<float> x(H),z(L),s(E),a(I),out(L);
    double norm=0;
    for (int j=0;j<H;++j) {
      x[j]=embed[t*H+j];
      norm+=double(x[j])*x[j];
    }
    for (auto& v:x) v=_Float16(float(v*std::sqrt(H/norm)));
    for (int j=0;j<L;++j) z[j]=_Float16(dot(down,j,x));
    std::vector<int> ids(E);
    std::iota(ids.begin(),ids.end(),0);
    for (int j=0;j<E;++j) s[j]=1.f/(1.f+std::exp(-dot(gate,j,x)));
    std::stable_sort(ids.begin(),ids.end(),[&](int i,int j){return s[i]+bias[i]>s[j]+bias[j];});
    float sum=0;
    for (int j=0;j<K;++j) sum+=s[ids[j]];
    for (int j=0;j<K;++j) {
      int e=ids[j];
      for (int i=0;i<I;++i) {
        float v=std::max(0.f,16.f*std::tanh(w1.row(e*I+i,z)/16.f));
        a[i]=v*v;
      }
      for (int i=0;i<L;++i) out[i]+=3.16f*s[e]/sum*w2.row(e*L+i,a);
    }
    double sq=std::inner_product(out.begin(),out.end(),out.begin(),0.);
    if (!(sq>0 && std::isfinite(sq))) return 1;
    std::printf("row=%d rms=%g first=%d last=%d\n",t,std::sqrt(sq/L),ids[0],ids[K-1]);
    file.write(reinterpret_cast<const char*>(out.data()),L*sizeof(float));
  }
}
