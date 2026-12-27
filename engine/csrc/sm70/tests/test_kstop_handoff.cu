// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Compare a plain graph, pinned host choice and a CUDA conditional node.
// Build with nvcc -O3 --std=c++17 -arch=sm_70. Run with "weights" containing
// the 20 observed bin counts for place 3, separated by whitespace.
#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#define CU(op)                                                                \
  do {                                                                        \
    cudaError_t err = (op);                                                   \
    if (err != cudaSuccess) {                                                 \
      fprintf(stderr, "%d %s: %s\n", __LINE__, #op, cudaGetErrorString(err)); \
      exit(2);                                                                \
    }                                                                         \
  } while (0)
struct Data {
  unsigned mass[20];
  unsigned i, total;
};
__global__ void count(Data* p) { p->total += p->mass[p->i % 20]; }
__global__ void advance(Data* p) { ++p->i; }
__global__ void choose(Data* p, cudaGraphConditionalHandle h) {
  cudaGraphSetConditional(h, p->i % 20 >= 7);
}
__global__ void plain(Data* p) {
  if (p->i % 20 >= 7) p->total += p->mass[p->i % 20];
  ++p->i;
}
int main(int argc, char** argv) {
  if (!freopen("weights", "r", stdin)) return 3;
  Data init = {};
  unsigned want = 0;
  for (int i = 0; i < 20; i++) {
    if (scanf("%u", &init.mass[i]) != 1) return 4;
    if (i >= 7) want += init.mass[i];
  }
  if (want == 0) return 5;
  cudaStream_t st;
  CU(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  Data* p;
  CU(cudaMalloc(&p, sizeof(Data)));
  unsigned* host;
  CU(cudaMallocHost(&host, 32));
  cudaGraph_t g[4];
  cudaGraphExec_t e[4];
  for (int a = 0; a < 4; a++) {
    CU(cudaGraphCreate(g + a, 0));
    if (a == 3) {
      cudaGraphConditionalHandle h;
      CU(cudaGraphConditionalHandleCreate(&h, g[a], 0, 0));
      cudaGraphNode_t set, branch, done, inner;
      cudaKernelNodeParams node{};
      node.func = (void*)choose;
      node.gridDim = dim3(1);
      node.blockDim = dim3(1);
      void* inputs[] = {&p, &h};
      node.kernelParams = inputs;
      CU(cudaGraphAddKernelNode(&set, g[a], nullptr, 0, &node));
      cudaGraphNodeParams cond{};
      cond.type = cudaGraphNodeTypeConditional;
      cond.conditional.handle = h;
      cond.conditional.type = cudaGraphCondTypeIf;
      cond.conditional.size = 1;
      CU(cudaGraphAddNode(&branch, g[a], &set, 1, &cond));
      node.func = (void*)count;
      CU(cudaGraphAddKernelNode(&inner, cond.conditional.phGraph_out[0],
                                nullptr, 0, &node));
      node.func = (void*)advance;
      CU(cudaGraphAddKernelNode(&done, g[a], &branch, 1, &node));
    } else {
      CU(cudaGraphDestroy(g[a]));
      CU(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
      if (a == 0)
        plain<<<1, 1, 0, st>>>(p);
      else {
        if (a == 2) count<<<1, 1, 0, st>>>(p);
        advance<<<1, 1, 0, st>>>(p);
        CU(cudaMemcpyAsync(host, &p->mass[13], 32, cudaMemcpyDeviceToHost, st));
      }
      CU(cudaStreamEndCapture(st, g + a));
    }
    CU(cudaGraphInstantiate(e + a, g[a], 0));
    CU(cudaGraphUpload(e[a], st));
  }
  CU(cudaStreamSynchronize(st));
  int rounds = argc > 1 ? 1 : 150;
  for (int lap = -1; lap < 4; lap++)
    for (int arm : {0, 1 + (lap & 1), 2 - (lap & 1)}) {
      CU(cudaMemcpy(p, &init, sizeof(init), cudaMemcpyHostToDevice));
      auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < rounds * 20; i++) {
        if (arm == 1) {
          int idx = i == 0 ? 0 : host[7] % 20;
          CU(cudaGraphLaunch(e[idx >= 7 ? 2 : 1], st));
          CU(cudaStreamSynchronize(st));
        } else
          CU(cudaGraphLaunch(e[arm == 0 ? 0 : 3], st));
      }
      CU(cudaStreamSynchronize(st));
      double us = std::chrono::duration<double, std::micro>(
                      std::chrono::steady_clock::now() - start)
                      .count() /
                  (20 * rounds);
      Data result;
      CU(cudaMemcpy(&result, p, sizeof(result), cudaMemcpyDeviceToHost));
      if (result.total != want * rounds || result.i != 20 * rounds) {
        fprintf(stderr, "wrong sum %u expected %u\n", result.total,
                want * rounds);
        return 6;
      }
      printf("lap %d arm %d steps %u sum %u us %.4f\n", lap, arm, result.i,
             result.total, us);
    }
  for (int a = 0; a < 4; a++) {
    CU(cudaGraphExecDestroy(e[a]));
    CU(cudaGraphDestroy(g[a]));
  }
  CU(cudaFreeHost(host));
  CU(cudaFree(p));
  CU(cudaStreamDestroy(st));
}
