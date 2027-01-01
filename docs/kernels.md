# What we changed in the engine, and what it gained

The base is an open server for these cards ([whose](../README.md#credits-and-licence)) at `dda0dd0ef4`, 34 commits after its v2.1.0, which already runs this model well. Everything below lies in `engine/` on top of it; `git diff` between the first two commits of this repository shows it whole. Each kernel is a switch and off by default. `config/switches` turns on the ones the measured build uses.

A chunk is 4,096 prompt tokens. A round is one step of writing: three drafts and one check. Times for parts are from replays on four cards with the model's real weights and recorded inputs, old and new in turn in one process, the slowest card counted. "Server" means two starts with the switch and two without, on one board. Cards ran at 185 or 200 W, so a kernel that uses less energy also gets a higher clock.

**What stays the same.** Thirteen of the eighteen return the same bytes as the path they replace, tested on recorded inputs. In the whole server, with those thirteen off and on, 300 texts of 60 to 10,603 tokens gave the same five likeliest next words with the same scores, to the last digit. The other five: `ROW_FFN` and `ROW_MIX` add the same products in another order. `PATT_SHARE` sums attention in another order too and lies nearer to an FP32 reference. `DRAFT_HEAD` proposes another draft now and then, and the model checks it as before. `SAMPLED` draws other words from the same law. What that does to the next word is measured in [the details](details.md#the-same-next-word).

## Reading

| Switch | What it does | Measured | Where |
|---|---|---|---|
| `ROW_FFN`, `ROW_MIX` | The base gives each card a quarter of every matrix, so every multiply of a chunk ends in a sum across cards. We give each card a quarter of the *rows* where that saves an exchange: router, choice of experts, shared expert, output projections, dense layers. It keeps those matrices whole on each card (2.65 GB). | Server, `ROW_FFN` with `PATT_SHARE`: 100,000 tokens 9.05 → 8.38 s | `mistral5/moe.rs`, `mistral5/warmup.rs` |
| direct row exchanges (no switch, part of `ROW_*`) | The rows go straight into the other cards' buffers, not through a staging slot. | Attention heads across 170 → 63 µs a layer, routed rows 75 → 59, latent norm 113 → 69 | `core/comm/nvlink_rows_direct.cuh` |
| `ROW_BESIDE` | The routed experts of a chunk need only the shortcut input, so they run beside the mixer, the residual and the shared expert of their block, on a second stream with a workspace of its own. | One start each: 16K prompts 7.60 → 7.25 s for 100,000 tokens, 62K 7.85 → 7.51 | `mistral5/row_beside.rs` |
| `EXPERTS` | Both multiplies of an expert in one block that fills a multiprocessor: 48 rows, 256 threads. The middle result never leaves shared memory, and 84 MB a layer are neither written nor read again. | Expert layer 3,075 → 2,365 µs at 4,096 rows, 1,102 → 849 at 1,024, 574 → 451 at 300. Server, 100,000 tokens in 62K prompts: a first form with 40 rows a block 7.41 → 7.22 s, this one instead of it 7.01 → 6.77 on another board | `moe/moe_mxfp4_pf_whole.cuh` |
| `PEXP`, `XPP` | The two steps before it: one scale for a block of weights and weights unpacked in pairs; one activation load for two strips. Still used where `EXPERTS` does not reach. | 3,309 → 3,091 µs at 4,096 rows | `moe/moe_mxfp4_pf_bm40.cuh` |
| `WIDE` | The three-stream residual is written into the other cards' outputs without a second pass. | Pair of exchanges with the multiplies between them 2,517 → 1,462 µs | `core/comm/nvlink_wide_direct.cuh` |
| `GDPP`, `RECUR` | The recurrence of a state layer as a pipeline: heads follow one another through the chunk, and no row waits for a whole block. | Pair of layers 8,058 → 7,476 µs at 4,096 rows, 2,270 → 2,142 at 1,024, 3,153 → 2,945 at 1,500 | `ssm/gdp_prompt.cuh` |
| `PATT_SHARE`, `PATTN` | Two neighbouring rows of a sparse prompt pick nearly the same places, so they share the reads. Queries and results cross the links directly. | Attention half 4.67 → 4.13 ms, then 3.85 → 3.08 | `attention/dcp_prompt_pair.cu` |
| `OWN_COLS` | Each card gets only the columns of the latent sum that it uses. | 214 to 223 → 185 to 203 µs a layer | `mistral5/moe.rs` |

## Writing

| Switch | What it does | Measured | Where |
|---|---|---|---|
| `MOE_BESIDE` | The same idea for a round of writing: the routed experts of a block run beside that block's state mixer. | Server: greedy round 7.02 → 6.77 ms, behind 61K 7.22 → 6.92 | `mistral5/beside.rs` |
| `STATE_ONE`, `ATTN_SLIM`, `SLIM_PUSH` | Fewer and smaller programs: a state layer in one launch, attention in 12 launches instead of 14, pushes without unused branches. | Server, together with `OWN_COLS` and `PEXP`: greedy round 7.37 → 7.07 ms, behind 61K 7.53 → 7.19 | `ssm/gdp_single.cu`, `mistral5/dsa_prep.rs`, `core/comm/nvlink_slim_push.cuh` |
| `DRAFT_HEAD` | The drafter ranks 262,144 words three times a round. It does so with 768 columns instead of 3,072 and scores the best again with the full head. `scripts/start.sh` makes the small table from the model, in seconds. | Three drafts and the final head 715 → 428 µs. Server: greedy round 6.76 → 6.53 ms, behind 61K 6.94 → 6.68 | `mistral5/draft_head.rs`, `tools/draft_head.cc` |
| `SAMPLED` | At a temperature above 0 the engine drew drafts and words on the host. Now the drafts and the verdict stay on the cards. The law of a row is a short list of words with exact scores: an INT8 pass over all words, with a proven limit for its error, rules out every word that min-p cuts, and the rest is scored in FP32. A draft is kept with chance min(1, p/q), otherwise a word is drawn from what is left of p. The law of the answer is the model's own; the words for a seed are others than before. A row with more than 2,048 words left goes back to the host: none did in 9,809 rounds at min-p 0.005. | Server, both together against `SHARED_NOISE=2` (see below): sampled round 6.92 → 6.47 ms and 3.44 → 3.14 ms a token, behind 61K 7.08 → 6.57 and 3.50 → 3.19 | `sm70/kernels/spec_decode/word_lists.cu` |
| `--decode-rounds-per-chunk N` (a flag, 1 by default) | More rounds for the other chats between two chunks of a long prompt. | Not timed | `onecat-engine` scheduler |

## Mended

- **The all-to-all exchange could deliver wrong bytes.** It works in turns of 4 MB a neighbour through two slots. A short last turn was packed more tightly in its slot, and an early block could write over bytes that a late block of another card had still to read. One prompt chunk of this model takes three turns. `csrc/sm70/tests/test_all_to_all_turns.cu` keeps one card busy and shows it: 854,016 wrong words in 72 exchanges before, none after. The same code is in the base's v2.1.0. [Reported to its authors](../README.md#credits-and-licence), #2291.
- **Two halves of a block used different barriers** in the prompt expert kernel when a tile had an odd number of row groups. The results were right on our cards; the CUDA rules do not promise it. One set of barriers now. [Reported as well](../README.md#credits-and-licence), #2292.

## Built, measured and left off

| Switch | What it was | Why it is off |
|---|---|---|
| `DENSE8`, `DENSE12` | Dense matrices read at 8 or 12 bits when writing | Shorter alone, level in the server |
| `SHARED_NOISE=2` | Drafts and words drawn on the cards from the whole vocabulary, without word lists | Server: sampled round 7.34 → 7.06 ms against the host. `SAMPLED` is faster again |
| `KSTOP` | Three to five drafts, by the drafter's confidence | About 3 % less time a token at temperature 1, but it cannot run together with `SAMPLED` and holds pages it does not need |
| `LIVE_ROWS` | Drafts in doubt give up their experts | 7 rows in 1,000 rounds were dropped: nothing to gain |
| `NC_LOAD`, `PUSH_MUL` | Another load for packed weights; the closing multiply sends its own sums | Level |
| `OWN_GEMM` | A tensor-core router multiply | 23 to 29 % shorter alone, not used once rows are dealt out |

Tried and taken out again: an expert layer and the next state layer in one launch (0.7 % slower at four rows), skipping expert columns that are exactly zero (faster at four rows, prompt experts a third slower), one launch for the three gathers of the routed rows (nearly 40 % slower), copy engines for the residual (level).
