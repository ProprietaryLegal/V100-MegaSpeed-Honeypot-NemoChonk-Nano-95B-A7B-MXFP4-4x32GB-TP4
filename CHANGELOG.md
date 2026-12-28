# Changes

## December 28, 2026: new name

This build is now the **V100 Mega Speed Honeypot V-4**; the number is the number of cards. GitHub leads old links and old clones to the new address. The code and the settings are the same.

## December 27, 2026, first release

- 1CatRT at `dda0dd0ef4` with our prompt and writing kernels. [docs/kernels.md](docs/kernels.md) lists each with its switch, its gain and its file.
- The all-to-all exchange keeps a sender's place in every turn. Before, a late block could read bytes that were already overwritten.
- One set of barriers for a whole block in the prompt expert kernel.
- Scripts to check the machine, build, fetch the model, start, stop, test and measure.
