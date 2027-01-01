# V100 Megaspeed Honeypot V-4: Mistral 5 Nano (NemoChonk 95B)

![V100 Megaspeed Honeypot V-4, Mistral 5 Nano (NemoChonk 95B) on four V100s: it reads 15,271 tokens a second, writes 324 on code in one chat and 1,583 in 24, and begins to answer a next turn after 0.13 seconds](docs/img/banner.png)

**NemoChonk-Nano 95B on four Tesla V100s from 2018** · Nick Mermiges, Esq., [PLI Labs](https://proprietarylegal.com/labs.html)

[Mistral 5 Nano "NemoChonk" 95B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) in Mistral's own MXFP4 weights on one board of four 32 GB cards, held at 200 W each. It reads text and pictures, calls tools, keeps 1,214,784 tokens of chat on the cards, and speaks the OpenAI and Anthropic APIs. 18 kernels of ours run on top of an open server ([whose](#credits-and-licence)).

## Run it

```bash
git clone https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-NemoChonk-Nano-95B-A7B-MXFP4-4x32GB-TP4.git honeypot
cd honeypot
scripts/install.sh
```

It checks the cards, builds the server, fetches the model (63 GB), starts and asks itself three questions. It answers on 127.0.0.1:18047; [RUNNING.md](RUNNING.md) has the single steps, the settings and what to do when something fails.

You need Linux on x86-64, four Tesla V100 with 32 GB that are all linked by NVLink, 32 GB of free memory, 130 GB of disk, NVIDIA driver 525 to 580, the [CUDA 12.8 toolkit](https://developer.nvidia.com/cuda-12-8-0-download-archive), CMake, Ninja, g++ and Rust.

<a id="measurements"></a>
## Speed

| Prompt | Reads | Writes code | Writes prose | First word after |
|---|---:|---:|---:|---:|
| 1K | 11,323 | 324 | 295 | 0.09 s |
| 60K | 14,909 | 309 | 295 | 3.76 s |
| 120K | 14,478 | 319 | 294 | 8.00 s |

Tokens a second, one chat, temperature 0, December 27, 2026. It reads fastest at 15K, 15,271. 24 chats write 1,583 of code together (December 29). In a chat of 175K tokens the next turn begins after 0.13 s. [Every figure, and how it was measured](docs/details.md#measurements).

## Good to know

- Measured on one machine. Other V100 boards are not tried.
- The model is a preview, and we did not test its answers for quality.
- No login and no TLS. It listens on this machine only, unless you set `HOST`.

## More

[Details](docs/details.md) · [What we changed and what it gained](docs/kernels.md) · [What is left to do](ROADMAP.md) · [Changes](CHANGELOG.md)

## Credits and licence

The server is [1CatRT](https://github.com/1CatAI/1CatRT) by 1CatAI and its contributors, as of 34 commits after v2.1.0, with our kernels and changes; its tree is in [`engine/`](engine). It is under the [MIT + NO CLAUDE License](LICENSE) (MITNC-1.0), and so is this repository. Read Section 2 before you pass it on. We reported two faults we found in it ([#2291](https://github.com/1CatAI/1CatRT/issues/2291), [#2292](https://github.com/1CatAI/1CatRT/issues/2292)). The model is Mistral's, under the [Mistral 5 Ecosystem Open Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md). Thanks to [Jozkah](https://github.com/Jozkah), [pcie16](https://github.com/pcie16), [sglang-V100](https://github.com/haohervchb/sglang-V100) and NVIDIA. Who wrote what: [CREDITS.md](CREDITS.md), [NOTICE](NOTICE).
