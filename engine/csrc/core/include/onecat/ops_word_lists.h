// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Sampled speculative rounds on four vocabulary-parallel cards, with laws held as short lists of words. The rule and why
// the text keeps the model's own law: csrc/core/kernels/spec_decode/word_list_rule.h.
#pragma once

#include "onecat/comm.h"
#include "onecat/ops_spec_decode.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OnecatWordListsConfig {
  const void* fp16_weight;  // [vocab_local, hidden_size] this card's words of the exact head
  const void* int8_codes;   // the same words as onecat_int8_qpn8_quant_pack_fp16 packs them
  const void* int8_scales;
  int32_t vocab_local;
  int32_t vocab_offset;
  int32_t hidden_size;
  int32_t rank;             // 0 to 3
  int32_t max_seqs;
  int32_t max_steps;        // drafts a sequence
  int32_t room;             // words a card may send for one row of the check
} OnecatWordListsConfig;

// Whether this way can take a round of these sequences: each is greedy, or its min-p line lies at most 8 nats of score
// under the best word. Without a min-p nothing bounds how many words a law holds.
bool onecat_word_lists_takes(const OnecatSharedNoiseSeq* seqs, int32_t count);

// Allocates and measures the limits of the INT8 words. Then every card links, all at once.
OnecatStatus onecat_word_lists_create(const OnecatWordListsConfig* config, OnecatStream stream, void** out);
OnecatStatus onecat_word_lists_link(void* lists, OnecatComm comm);
// Four of them on one card, for tests.
OnecatStatus onecat_word_lists_link_local(void* const* four);
void onecat_word_lists_destroy(void* lists);

// Launches of one call; 0 means all, in this order.
#define ONECAT_WORDS_PASS 1  // rough scores of every word
#define ONECAT_WORDS_SEND 2  // draft: this card's words to the others. Check: its best lower limit
#define ONECAT_WORDS_TAKE 4  // draft: the draw. Check: the others' lower limits
#define ONECAT_WORDS_EXACT 8 // check: exact scores of what may stay, to the others
#define ONECAT_WORDS_JUDGE 16

typedef struct OnecatWordDraftDesc {
  const void* input;        // [rows, hidden_size] FP16
  const void* projection;   // the small head: FP16 [width, hidden_size], and its words at 4 bits
  const void* codes;
  const void* scales;
  void* projected;          // [rows, width] FP16
  const OnecatSharedNoiseSeq* seqs;  // [rows]
  const int32_t* positions; // [rows, steps + 1] of the model's rows: a draft is for the place behind the row that checks it
  int32_t* out;             // [rows]
  int32_t width;
  int32_t rows;
  int32_t steps;            // drafts a sequence in this round
  int32_t step;             // from 0
  int32_t parts;
} OnecatWordDraftDesc;

typedef struct OnecatWordCheckDesc {
  const void* input;        // [seqs * (steps + 1), hidden_size] FP16
  const OnecatSharedNoiseSeq* seqs;
  const int32_t* positions; // [seqs, steps + 1]
  const int32_t* drafts;    // [seqs, steps]
  int32_t* out;             // [seqs, steps + 1]: the draft where it is kept, else the word in its place. Always a word of
                            // the vocabulary; it counts only if ONECAT_WORDS_STATUS says so for every row of the round
  int32_t num_seqs;
  int32_t steps;
  int32_t parts;
} OnecatWordCheckDesc;

OnecatStatus onecat_word_lists_draft(void* lists, const OnecatWordDraftDesc* desc, OnecatStream stream);
OnecatStatus onecat_word_lists_check(void* lists, const OnecatWordCheckDesc* desc, OnecatStream stream);

// Where things lie on the card.
#define ONECAT_WORDS_STATUS 0  // i: the row. [rows] int32 of the last check: 0 decided; 1 its list was cut short, so the
                               // whole round must be checked another way; 2 the draft is not the one its law was drawn
                               // for, which is a fault
#define ONECAT_WORDS_LAW 1     // i: the step, j: the sequence of the round. 2,072 bytes: u64 total of the masses, then
                               // int32 words, drawn, place and one unused, then 256 times float weight and int32 word
#define ONECAT_WORDS_LIMITS 2  // [vocab_local] float: the INT8 score is off by no more than this times |state|
#define ONECAT_WORDS_UPPER 3   // i: the row of the last check. [vocab_local] FP16
#define ONECAT_WORDS_BARS 4    // [rows] float: on every card, some word's exact score is at least this
const void* onecat_word_lists_at(void* lists, int32_t what, int32_t i, int32_t j);

#ifdef __cplusplus
}
#endif
