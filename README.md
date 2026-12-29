# V100 Megaspeed Honeypot V-4: Mistral 5 Nano (NemoChonk 95B)

![V100 Megaspeed Honeypot V-4, Mistral 5 Nano (NemoChonk 95B) on four V100s: it reads 15,271 tokens a second, writes 324 on code in one chat and 1,583 in 24, and begins to answer a next turn after 0.13 seconds](docs/img/banner.png)

**NemoChonk-Nano 95B on four Tesla V100s from 2018** · Nick Mermiges, Esq., [PLI Labs](https://proprietarylegal.com/labs.html)

The number is the number of cards. Until December 28, 2026 its name had no number. Old links lead here.

**Up to 15,300 tokens a second reading a prompt. 270 to 380 writing in one chat. 1,550 across 24 chats.** One board of four 32 GB cards, held at 200 W each.

This is [Mistral 5 Nano "NemoChonk" 95B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) in Mistral's own MXFP4 weights, served by [1CatRT](https://github.com/1CatAI/1CatRT) with 18 kernels of ours on top. It reads text and pictures, calls tools, and keeps 1,214,784 tokens of chat on the cards. On the same four cards 1CatRT v2.1.0 reads up to 10,000 tokens a second.

[Run it](RUNNING.md) · [What we changed and what it gained](docs/kernels.md) · [What is left to do](ROADMAP.md) · [Credits](CREDITS.md)

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/img/reading-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/img/reading-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/reading-dark.svg">
  <img alt="Tokens a second reading a new prompt of 1K to 585K tokens, this build and 1CatRT v2.1.0 on the same cards" src="docs/img/reading-light.svg">
</picture>

## Run it

You need Linux on x86-64, four Tesla V100 with 32 GB that are all linked by NVLink, 32 GB of free memory, 130 GB of disk, NVIDIA driver 525 to 580, the CUDA 12.8 toolkit, CMake, Ninja, g++ and Rust.

```bash
git clone https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-NemoChonk-Nano-95B-A7B-MXFP4-4x32GB-TP4.git honeypot
cd honeypot
scripts/install.sh
```

It checks the cards, builds the engine, fetches the model (63 GB), starts the server and asks it three questions. Then:

```bash
curl http://127.0.0.1:18047/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk-nano","messages":[{"role":"user","content":"Why is the sky blue? One sentence."}]}'
```

[RUNNING.md](RUNNING.md) has the single steps, the settings and what to do when something fails.

## What makes it faster

- **Each card takes a quarter of the rows of a prompt, not a quarter of the columns**, wherever that saves an exchange between the cards.
- **The experts run beside the rest of their block**, on a second stream, when reading and when writing.
- **An expert is one program.** Its two multiplies share a block, and the result between them never leaves the chip.
- **Exchanges store straight into the place where the other card needs the data**, without a staging buffer.
- **Words at a temperature above 0 are drawn on the cards.** The law of the answer is the model's own.

[docs/kernels.md](docs/kernels.md) has all of them with their gains, and the ones that did not work. On the way we found that an exchange of 1CatRT could deliver wrong bytes. That is mended here and [reported to 1CatAI](https://github.com/1CatAI/1CatRT/issues/2291).

## Measurements

One machine, December 27, 2026, nothing else running: four V100-SXM2-32GB at a power limit of 200 W, memory at 1,053 MHz. Every figure is the mean of two runs, all of them are in [docs/results](docs/results), and 1CatRT v2.1.0 ran the same questions on the same four cards. The prompts are source files of Python's standard library; none was read twice. `scripts/bench.sh` repeats it.

### Reading a new prompt

| Prompt, tokens | Tokens a second | First word after | 1CatRT v2.1.0 | Gain |
|---|---:|---:|---:|---:|
| 984 | **11,323** | 0.09 s | 7,725 | +47 % |
| 3,718 | **14,937** | 0.25 s | 9,952 | +50 % |
| 15,040 | **15,271** | 0.98 s | 9,916 | +54 % |
| 56,020 | **14,909** | 3.76 s | 9,770 | +53 % |
| 115,808 | **14,478** | 8.00 s | 9,582 | +51 % |
| 224,470 | **13,651** | 16.4 s | 9,138 | +49 % |
| 584,851 | **10,976** | 54.2 s | 7,708 | +42 % |

### Writing in one chat

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/img/writing-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/img/writing-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/writing-dark.svg">
  <img alt="Tokens a second writing prose, law, code and reasoning in one chat, after prompts of three lengths, at temperature 0 and 1" src="docs/img/writing-light.svg">
</picture>

Answers of 800 tokens. Over all of these, the mean is 321 tokens a second at temperature 0 and 321 at temperature 1; 1CatRT v2.1.0 has 280 and 251. A round, three drafts and their check, takes 6.61 and 6.53 ms, against 7.65 and 8.19. How many drafts are kept depends on the text.

<details><summary>The figures</summary>

| Text | Prompt, tokens | Temperature 0 | 1CatRT | Temperature 1 | 1CatRT |
|---|---:|---:|---:|---:|---:|
| Prose | 955 | **295** | 261 | **292** | 236 |
|  | 60,048 | **295** | 245 | **285** | 227 |
|  | 121,676 | **294** | 255 | **273** | 232 |
| Law | 948 | **295** | 265 | **290** | 236 |
|  | 56,654 | **305** | 259 | **318** | 236 |
|  | 119,510 | **308** | 279 | **306** | 230 |
| Code | 958 | **324** | 283 | **305** | 268 |
|  | 56,868 | **309** | 277 | **315** | 247 |
|  | 123,734 | **319** | 277 | **349** | 248 |
| Reasoning | 1,048 | **379** | 321 | **378** | 288 |
|  | 56,073 | **376** | 324 | **373** | 282 |
|  | 111,236 | **358** | 321 | **362** | 286 |

</details>

### Several chats

Each has 8,000 tokens before it writes.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/img/chats-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/img/chats-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/chats-dark.svg">
  <img alt="Tokens a second of 1 to 24 chats together, this build and 1CatRT v2.1.0 on the same cards" src="docs/img/chats-light.svg">
</picture>

<details><summary>The figures</summary>

| Chats at once | Together | Slowest chat | 1CatRT together | Gain |
|---|---:|---:|---:|---:|
| 1 | **291** | 291 | 249 | +17 % |
| 2 | **469** | 233 | 420 | +12 % |
| 4 | **755** | 171 | 691 | +9 % |
| 8 | **1,027** | 115 | 949 | +8 % |
| 16 | **1,349** | 78 | 1,294 | +4 % |
| 24 | **1,552** | 61 | 1,217 | +28 % |

They write prose, law, code and reasoning by turns.

</details>

When all of them write code, at temperature 0 (December 29, 2026):

| Chats at once | 1 | 2 | 4 | 8 | 16 | 24 |
|---|---:|---:|---:|---:|---:|---:|
| Tokens a second together | 314 | 533 | 772 | 1,064 | 1,404 | **1,583** |

### The next turn of a long chat

| New tokens | In a chat of | First word after | 1CatRT v2.1.0 |
|---|---:|---:|---:|
| 1,200 | 174,526 | **0.129 s** | 0.182 s |
| 4,240 | 170,580 | **0.370 s** | 0.547 s |

### The same next word

After 300 public texts of 60 to 10,603 tokens, this build and 1CatRT v2.1.0 name the same next word 298 times. In the other two, the release's own two best words were within 0.1 of each other (natural logarithm of the probability). Over all texts the scores of the two best words differ by 0.007 in the middle and by 0.135 at the 95th percentile.

## Limits

- One machine, December 27 and 29, 2026. We have not run it on other V100 boards.
- Dense matrices are multiplied in 16 bits, attention history is 16-bit, experts are Mistral's MXFP4. Nothing is rounded further than in 1CatRT.
- The model is a preview, and we did not test its answers for quality.
- There is no login and no TLS. It listens on this machine only, unless you set `HOST`.

## License

1CatRT is under the [MIT + NO CLAUDE License](LICENSE) (MITNC-1.0), and so is this repository. Read Section 2 before you pass it on. The model is Mistral's, under the [Mistral 5 Ecosystem Open Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md). See [NOTICE](NOTICE) and [CREDITS](CREDITS.md).
