# Run NemoChonk-Nano 95B on four V100s

## What you need

- **Four Tesla V100 with 32 GB, each linked to the other three by NVLink.** `nvidia-smi topo -m` must show `NV1` or `NV2` between all four. Boards with two pairs joined by PCIe do not work: the kernels store straight into the other cards.
- Linux on x86-64 (we use Ubuntu 24.04), NVIDIA driver 525 to 580 (we use 580, the last branch for these cards), 32 GB of free memory.
- 130 GB of disk: 63 GB for the model and as much for the weights packed for the cards.
- To build: the [CUDA toolkit 12.8](https://developer.nvidia.com/cuda-12-8-0-download-archive), CMake 3.20 or newer, Ninja, g++ (we use 13) and Rust with `rustup` (it fetches version 1.95.0 by itself). Python 3.10 or newer for the checks and the speed test; the server does not need it.

## The steps

`scripts/install.sh` runs these. Go on with the one that failed.

| Step | What it does |
|---|---|
| `scripts/check.sh --hardware` | Looks at the cards, the links, the disk and the port. Changes nothing. |
| `scripts/build.sh` | Builds the kernels and the server. About three minutes on 24 cores. |
| `scripts/model.sh` | Fetches Mistral's files at a fixed revision and checks each against `config/model.sha256`. Goes on where it stopped. |
| `scripts/start.sh` | Starts the server and waits until it answers. The first start packs the weights for the cards (two minutes on our machine, 59 GB); later starts take 13 seconds. |
| `scripts/check.sh` | Asks a sum, a tool call and a name hidden in front of 60,000 tokens. |
| `scripts/status.sh`, `scripts/stop.sh` | Is it running; end it. |

## Settings

Set them in the shell, the same for every step.

| Name | Default | |
|---|---|---|
| `CUDA_VISIBLE_DEVICES` | `0,1,2,3` | the four cards, by PCI order |
| `HONEYPOT_HOME` | `~/.local/share/v100-honeypot` | model, packed weights, build, logs |
| `MODEL_DIR`, `PACK_DIR`, `BUILD_DIR` | below it | to put them on other disks |
| `CUDA_HOME` | `/usr/local/cuda-12.8` | the toolkit |
| `PORT`, `HOST` | `18047`, `127.0.0.1` | where it listens |

Words after `scripts/start.sh` go to the server. Useful ones: `--default-greedy`, `--max-concurrency 24`, `--kv-codec fp8`, `--decode-rounds-per-chunk 8` (other chats keep writing while a long prompt is read), `--mtp-steps 0` (no drafts). `onecat serve --help` lists them all.

## Memory

The start script lets the server use 96 % of each card. That leaves room for 1,214,784 tokens of chat and 114 saved chat states, which is what makes a follow-up fast. The engine's own default of 90 % leaves none with our kernels, and every follow-up would then read its chat again; the script warns if that happens. If something else needs the cards as well, use `--max-concurrency 16`, or take `ONECAT_M5_ROW_FFN` and `ONECAT_M5_ROW_MIX` out of `config/switches`: that frees 2.65 GB a card and makes reading slower.

## Talking to it

The server speaks the OpenAI protocol (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) and Anthropic's (`/v1/messages`). The model's name is `nemochonk-nano`. Without a temperature in the request it samples at 1.0, as Mistral recommends for this model.

## When something fails

- **`Card 2 is in use`**: another program holds it. The scripts never stop anything that they did not start.
- **`Cards 0 and 1 have no NVLink between them`**: choose four cards of one board.
- **The build stops**: the first error is in the output; `scripts/build.sh` goes on where it stopped.
- **The server ends while starting**: the script shows the last lines of its log, `$HONEYPOT_HOME/run/server.log`.
- **An `Xid` line in `dmesg`**: note the number, end the server, and look at the card before you start again.
