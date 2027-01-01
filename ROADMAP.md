# What is left to do

Sizes are estimates from parts measured alone, for a chunk of 4,096 prompt tokens (about 280 ms) or a round of one chat (about 7 ms), unless a line says otherwise. "The base" is the server underneath ([whose](README.md#credits-and-licence)); #2277, #2274 and #2279 are pull requests there.

## Reading

- **Picks of the sparse attention in larger batches.** The index scores 512 rows at a time. 4,096 at once took 0.36 to 0.50 ms less a layer in a replay, 3 to 4 ms a chunk. `mistral5/dsa.rs`.
- **The gather of the residual beside the multiply that follows it.** About 4 ms a chunk. `mistral5/layers.rs`.
- **Chunks of 8,192 tokens.** The experts' workspace stops at 192 MB and the direct residual at 4,096 rows. Fewer exchanges a token; not sized.
- **State layers: the next block prepared beside the running experts.** Up to 4 ms a chunk. `ssm/gdp_chunk_prefill.cuh`.
- **Experts: two short tiles of different experts in one block.** Short tiles take a quarter of the card's time for 17 % of the rows. At most 2.5 ms a chunk, for many more forms to compile. `moe/moe_mxfp4_pf_whole.cuh`, `plan_whole48`.
- **Experts: hidden units in the order in which they fire together.** 30 % of the middle results could then be skipped in whole pieces, against 15 % as they are stored; about 1.4 ms a chunk. Without the new order the skip loses 49 to 84 µs a layer.
- **Experts: a faster activation pass** (about 1 ms a chunk) and its table built once a chunk instead of once a layer (under 0.2 ms). `pf_whole48`, `build_clamped_relu2`.
- **Four neighbouring rows instead of two share their attention reads.** 0.07 to 0.12 ms a layer.

## Writing

- **As many drafts as the drafter is sure of** (`KSTOP`): about 3 % less time a token in an earlier form. It has to learn to run with `SAMPLED` and `DRAFT_HEAD` and to give back the pages of drafts it did not write.
- **Drafts drawn a little sharper or flatter than the request asks.** The law of the answer stays exact with any draft law; the right shape would keep more drafts. Not sized: it needs recorded states of the drafter and the model at the same places. `word_lists.cu`.
- **The check of many chats.** With 12 chats, drawing drafts and checking them takes 1.7 ms a round, 1.2 of it the INT8 pass over 48 rows. `word_lists.cu`, `rough_check_kernel`.
- **Fewer launches in the check.** 10 to 25 µs a round.
- **The choice of experts with one warp a row**, from #2277 by [Jozkah](https://github.com/Jozkah): 2 to 4 % less a round with 2 to 8 chats by the figures there. Not tried with our kernels.
- **Drafts copied from the chat itself**, for answers that quote. The base does it for other models.
- **8-bit instead of 16-bit attention history.** Half the memory for the same context. Its speed has to be measured here.

## Server

- **An error on one card leaves the other three waiting.** The other ranks stand in the cancel gate until the server is ended. As in the base.
- **The plan the server prints counts too little memory.** It leaves out the row copies (2.65 GB a card) and more. `scripts/start.sh` therefore sets the share of the memory itself and warns when no room is left for saved chats.
- **The newest main of the base.** We are 34 commits after its v2.1.0. Twelve more came on December 27, with better handling of pictures under little memory.
- **More room for chats, from open work of [Jozkah](https://github.com/Jozkah).** #2274 keeps the dense matrices once instead of twice and #2279 one embedding table for all cards. By the figures there, with 8-bit attention history, that is 0.8 and 1 million tokens more. Not tried with our kernels.
