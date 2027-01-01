# For an agent that works on this build

The engine is in `engine/`: an open server ([whose](README.md#credits-and-licence)) with our changes on top. The first commit of this repository is that server as published, so `git diff $(git rev-list --max-parents=0 HEAD) HEAD -- engine` shows all that we changed. Upstream's own rules for the code are in `engine/AGENTS.md` and `engine/docs/contributing/`.

## The model in one paragraph

Hidden size 3,072, 40 blocks: 20 state mixers with experts, 8 sparse attentions with experts, 4 state mixers with a dense layer, 8 state mixers alone. The residual has three streams. Each expert layer picks 10 of 512 experts, which work in 768 latent columns with 4,096 inside, in MXFP4; dense matrices are MXFP8 in the checkpoint and FP16 on the cards. A drafter with one layer proposes three words a round. Tensor parallel over four cards; attention history is spread over the four cards by context (DCP).

## Where a switch is read and what it reaches

Paths are under `engine/crates/onecat-models/src/` and `engine/csrc/`.

| Switch | Read in | Kernel | Test in `sm70/tests/` |
|---|---|---|---|
| `ONECAT_M5_ROW_FFN`, `ROW_MIX` | `mistral5/moe.rs`, matrices kept whole in `mistral5/warmup.rs`, memory counted in `mistral5/mod.rs` | `core/comm/nvlink_fused_norm.cu`, `nvlink_rows_direct.cuh` | `test_split_rows`, `test_rows_exchange`, `test_rows_to_cols`, `test_rows_direct` |
| `ONECAT_M5_ROW_BESIDE` | `mistral5/mod.rs`, `row_beside.rs`, `moe.rs` (`forward_beside_rows`) | none of its own | the first word's scores against the serial path |
| `ONECAT_M5_EXPERTS`, `XPP`, `PEXP` | `onecat-plan/src/config.rs`, `mistral5/routed.rs` | `sm70/kernels/moe/moe_mxfp4_pf_whole.cuh`, `moe_mxfp4_pf_bm40.cuh`, `moe_mxfp4_pf_bm128.cuh` | `test_mxfp4_prompt` |
| `ONECAT_M5_WIDE` | `mistral5/mod.rs` | `core/comm/nvlink_wide_direct.cuh` | `test_wide_replay` |
| `ONECAT_M5_GDPP`, `RECUR` | `onecat-plan/src/config.rs` | `sm70/kernels/ssm/gdp_prompt.cuh` | `test_gdpp` |
| `ONECAT_M5_PATT_SHARE`, `PATTN` | `onecat-plan/src/config.rs`, `mistral5/dsa.rs` | `sm70/kernels/attention/dcp_prompt_pair.cu` | `test_patt` |
| `ONECAT_M5_OWN_COLS` | `mistral5/moe.rs` | `core/comm/nvlink_fused_norm.cu` | `test_latent_own_cols` |
| `ONECAT_M5_MOE_BESIDE` | `onecat-plan/src/config.rs`, `mistral5/beside.rs` | none of its own | `bench_moe_beside` |
| `ONECAT_M5_STATE_ONE` | `onecat-plan/src/config.rs` | `sm70/kernels/ssm/gdp_single.cu` | `test_gdp_single` |
| `ONECAT_M5_ATTN_SLIM` | `onecat-plan/src/config.rs`, `mistral5/dsa_prep.rs` | `sm70/kernels/attention/mla_indexer_decode.cuh` | `test_dsa_decode_replay` |
| `ONECAT_M5_SLIM_PUSH` | `mistral5/packed_switches.rs` | `core/comm/nvlink_slim_push.cuh` | `test_slim_push` |
| `ONECAT_M5_DRAFT_HEAD` | `mistral5/draft_head.rs`; its table is made by `tools/draft_head.cc` | `sm70/kernels/gemm/fp8_lm_head.cu` | `bench_m5_draft_head` |
| `ONECAT_M5_SAMPLED` | `mistral5/word_lists.rs`, `onecat-engine/src/engine/shared_noise.rs`; needs `DRAFT_HEAD` | `sm70/kernels/spec_decode/word_lists.cu`, the rule in `core/kernels/spec_decode/word_list_rule.h` | `core/tests/test_word_lists_law.cpp` (no card), `test_word_lists_card.cu` |
| `ONECAT_M5_SHARED_NOISE` (off) | `mistral5/buffers.rs`, `onecat-engine/src/engine/shared_noise.rs` | `core/kernels/spec_decode/shared_noise.cu` | `core/tests/test_shared_noise_law.cpp` (no card), `test_shared_noise_card.cu` |

A value that is not allowed stops the start with a sentence. All ranks read the same switches; a card that chose another exchange than its neighbours would stand still.

## Rules that cost us something

- **Every exchange between the cards has a place in one order.** All of them share two staging slots and one turn counter. Two streams may compute at once, but only one may exchange, and the order must be the same on every card. `row_beside.rs` joins before each exchange for that reason.
- **The barrier between the cards orders matching blocks only.** Block 7 waits for block 7 of the other cards, not for block 8. Whatever a block writes into a slot must be read by the same block number. `test_all_to_all_turns` shows what happens otherwise; it needs one card kept full, or every block starts at once and nothing goes wrong.
- **Memory.** `--gpu-memory-util` is a promise that the engine keeps: at the default 0.90 a tenth of every card stays unused, and with our row copies no room is left for saved chat states. Then every follow-up reads its whole chat again. The start script uses 0.96 and warns. Look for `prefix_gdn_slots` in the log.
- **A draft may come from any law, the answer may not.** A draft is kept with chance min(1, p/q), so q must be the law it was really drawn from, and what decides about sending a round back to the host must not look at the draws. `test_word_lists_law.cpp` breaks each of these rules on purpose, 18 ways.
- **A round that goes back to the host uses its FP16 scores**, as the server always does; the cards use FP32. At a cut-off (top-k, top-p) two nearly equal words can fall the other way. It happens when a list outgrows its 2,048 words; the log counts these rounds as `given_back`.
- **A chunk of up to 4,096 rows takes the fast paths.** `--prefill-chunk 8192` works and leaves most of them.
- **Greedy answers are not repeatable word for word**, already in the server as published: rows are grouped by what else runs, and the sums end in other last bits. Compare the scores of the first word, or bytes in a kernel test.
- **Power is the limit, not the clock.** At 185 W the cards run near 1,150 to 1,300 MHz of 1,530. A kernel that moves less data gains twice.

## Tests

`scripts/test.sh` runs the engine's Rust tests without a card. `scripts/test.sh --cards` runs the exchange tests on four idle cards. The replays (`test_mxfp4_prompt`, `test_gdpp`, `test_patt`, `test_wide_replay`, `test_dsa_decode_replay`) need inputs recorded from the running model: start the server with `ONECAT_M5_RECORD=<folder>`, see `mistral5/record.rs` and the extractors in `engine/tools/v2/`. Each test has a mode that breaks its input or its kernel on purpose and must then fail.
