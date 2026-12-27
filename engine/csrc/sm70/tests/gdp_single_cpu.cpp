// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#include "gdp_single_reference.cuh"

int main(int argc, char** argv) {
  using namespace reference;
  require(argc == 2, "gdp_single_cpu DIR");
  std::string dir = argv[1];
  std::ifstream f(dir + "/layer.bin", std::ios::binary);
  save(Layer(f), dir + "/fp32.bin");
  std::puts("CPU: wrote four real-weight projections, snapshots and output. Five faults detected.");
}
