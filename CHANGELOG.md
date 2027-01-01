# Changes

## January 1, 2027: a shorter front page

- The front page says what the build is, how to run it and how fast it is. The rest is in [docs/details.md](docs/details.md), with our own figures. The comparison with the server as published stays [in the last commit before this one](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-NemoChonk-Nano-95B-A7B-MXFP4-4x32GB-TP4/tree/10d0f55ee273c0f6780276be62f16951211c2287#measurements). The build is the same.

## December 29, 2026: a download that came out wrong

- `scripts/model.sh` says what to do when a file does not match its checksum: delete it and run the script again. Before, it stopped at the same file every time without a word about the way out. `tools/test_model.py` tests it.

## December 29, 2026: several chats on code

- The README has the speed of 1 to 24 chats that all write code. The head picture shows the speeds on code. The build is the same.
- `tools/bench.py run --chat-kinds code` measures it.

## December 28, 2026: new name

This build is now the **V100 Megaspeed Honeypot V-4**; the number is the number of cards. GitHub leads old links and old clones to the new address. The code and the settings are the same.

## December 27, 2026, first release

- The server underneath at `dda0dd0ef4` with our prompt and writing kernels. [docs/kernels.md](docs/kernels.md) lists each with its switch, its gain and its file.
- The all-to-all exchange keeps a sender's place in every turn. Before, a late block could read bytes that were already overwritten.
- One set of barriers for a whole block in the prompt expert kernel.
- Scripts to check the machine, build, fetch the model, start, stop, test and measure.
