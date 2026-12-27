# Changes

## December 27, 2026, first release

- 1CatRT at `dda0dd0ef4` with our prompt and writing kernels. [docs/kernels.md](docs/kernels.md) lists each with its switch, its gain and its file.
- The all-to-all exchange keeps a sender's place in every turn. Before, a late block could read bytes that were already overwritten.
- One set of barriers for a whole block in the prompt expert kernel.
- Scripts to check the machine, build, fetch the model, start, stop, test and measure.
