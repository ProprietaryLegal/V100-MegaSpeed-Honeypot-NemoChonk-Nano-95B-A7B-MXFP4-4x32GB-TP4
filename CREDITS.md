# Credits

- **[1CatAI and the contributors to 1CatRT](https://github.com/1CatAI/1CatRT)** wrote the engine: the Rust server, the scheduler, the kernels for this model and nearly everything this build stands on. `engine/` is their tree at `dda0dd0ef416697d28b19a355f2cc60cf89420aa` with our changes. Their licence, notices and history of third-party parts are kept in `engine/LICENSE`, `engine/NOTICE` and `engine/LICENSES`.
- **[Jozkah](https://github.com/Jozkah)** wrote two changes that we took from open pull requests before 1CatRT had merged them: [#2275](https://github.com/1CatAI/1CatRT/pull/2275), the cards agree on the cut of the attention index instead of merging candidates, and [#2231](https://github.com/1CatAI/1CatRT/pull/2231), every card draws a sampled round's verdict.
- **[pcie16](https://github.com/pcie16)** wrote [#2249](https://github.com/1CatAI/1CatRT/pull/2249), which lets a follow-up find its chat again when the header of an answer crosses the edge of a block. It is 1CatRT's own since December 27.
- **[Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** made the model and the MXFP4 weights we serve unchanged. They come from Mistral's page and are under the Mistral 5 Ecosystem Open Weight License.
- **[sglang-V100](https://github.com/haohervchb/sglang-V100)**'s engine for this model gave us the idea for a state layer in one launch. No code of it is here.
- **[NVIDIA](https://developer.nvidia.com/cuda-toolkit)** makes the CUDA toolkit and cuBLAS.

The prompts of the speed test are cut from the source files of Python's standard library on the machine that runs it.
