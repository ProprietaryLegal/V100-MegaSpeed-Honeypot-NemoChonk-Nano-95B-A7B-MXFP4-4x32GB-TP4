// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Tests for `--decode-rounds-per-chunk`: how many decode rounds follow a prefill chunk while another
// request is generating. The expected orders of steps are written out by hand from that sentence.

use std::num::NonZeroU32;

use onecat_kv::PagedKvPool;
use onecat_plan::{ModelFamily, SchedulerPolicyConfig};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::{ContinuousScheduler, ScheduledWork};
use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};

const BLOCK: usize = 16;
const CHUNK: usize = 64;
const EOS: i32 = 63;
const DRAFTS: usize = 3;

fn tokenizer() -> Tokenizer {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

/// A scheduler and everything its steps did: `P` a prefill chunk, `D` a decode step or a
/// speculative round.
struct Bench {
    sched: ContinuousScheduler,
    tok: Tokenizer,
    rxs: Vec<mpsc::UnboundedReceiver<TokenOutput>>,
    order: String,
    chunks: Vec<usize>,
}

impl Bench {
    /// `rounds: None` leaves the policy as the constructor made it.
    fn new(rounds: Option<u32>, blocks: usize, speculative: bool) -> Self {
        let kv = PagedKvPool::new(blocks, BLOCK, false);
        let steps = if speculative { DRAFTS } else { 0 };
        let mut sched = ContinuousScheduler::new(kv, 8, 4, CHUNK, 4096, false, steps, 4, vec![EOS])
            .with_model_family(ModelFamily::Mistral5)
            .with_spec_dynamic(false);
        if let Some(n) = rounds {
            sched = sched.with_scheduler_policy_config(&SchedulerPolicyConfig {
                decode_rounds_per_chunk: NonZeroU32::new(n).unwrap(),
                ..SchedulerPolicyConfig::default()
            });
        }
        Self {
            sched,
            tok: tokenizer(),
            rxs: Vec::new(),
            order: String::new(),
            chunks: Vec::new(),
        }
    }

    fn ask(&mut self, id: u64, prompt: usize, answer: usize) {
        let (tx, rx) = mpsc::unbounded_channel();
        self.rxs.push(rx);
        self.sched.enqueue(GenerateRequest {
            lora_adapter: None,
            id,
            prompt_tokens: vec![id as i32; prompt],
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens: answer,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            cancel: CancellationToken::new(),
            tx,
        });
    }

    /// Schedules and commits one step; false when nothing is left to do.
    fn step(&mut self) -> bool {
        match self.sched.schedule_next() {
            None => return false,
            Some(ScheduledWork::Standard(step)) => {
                if step.input.is_pure_decode {
                    self.order.push('D');
                } else {
                    self.order.push('P');
                    self.chunks.push(step.input.num_tokens as usize);
                }
                let tokens = vec![7; step.seqs.len()];
                self.sched.commit_step(&step, &tokens, &self.tok);
            }
            Some(ScheduledWork::MtpRound(round)) => {
                self.order.push('D');
                let rows = round.seq_ids.len();
                let k = round.round.mtp_steps as usize;
                // Every draft is right: a round brings k + 1 tokens.
                self.sched.commit_mtp_round(
                    &round,
                    &vec![7; rows * k],
                    &vec![7; rows * (k + 1)],
                    Some(rows),
                    &self.tok,
                );
            }
        }
        true
    }

    fn steps(&mut self, n: usize) -> &str {
        let from = self.order.len();
        for _ in 0..n {
            assert!(self.step(), "nothing to do after {}", self.order);
        }
        &self.order[from..]
    }

    fn finish(&mut self) {
        for _ in 0..5_000 {
            if !self.step() {
                return;
            }
        }
        panic!("still busy after 5,000 steps");
    }

    /// Tokens each request had been given at its last message, in the order they asked.
    fn answers(&mut self) -> Vec<usize> {
        self.rxs
            .iter_mut()
            .map(|rx| {
                let mut n = 0;
                while let Ok(out) = rx.try_recv() {
                    n = out.completion_tokens;
                }
                n
            })
            .collect()
    }
}

/// One chat writes, then a prompt of six chunks arrives.
fn writer_then_long_prompt(rounds: Option<u32>, speculative: bool) -> Bench {
    let mut b = Bench::new(rounds, 1024, speculative);
    b.ask(1, 32, 2_000);
    assert_eq!(b.steps(3), "PDD");
    b.ask(2, 6 * CHUNK, 8);
    b
}

#[test]
fn without_the_flag_one_round_follows_each_chunk_as_before() {
    for rounds in [None, Some(1)] {
        for speculative in [false, true] {
            let mut b = writer_then_long_prompt(rounds, speculative);
            assert_eq!(
                b.steps(14),
                "PDPDPDPDPDPDDD",
                "{rounds:?}, drafts {speculative}"
            );
        }
    }
}

#[test]
fn n_rounds_follow_each_chunk_while_another_chat_writes() {
    for speculative in [false, true] {
        let mut b = writer_then_long_prompt(Some(3), speculative);
        assert_eq!(b.steps(24), "PDDDPDDDPDDDPDDDPDDDPDDD");
        assert_eq!(b.chunks, [32, 64, 64, 64, 64, 64, 64]);

        let mut b = writer_then_long_prompt(Some(8), speculative);
        assert_eq!(b.steps(27), "PDDDDDDDDPDDDDDDDDPDDDDDDDD");
    }
}

#[test]
fn a_prompt_alone_is_read_without_pauses() {
    for rounds in [1, 3, 64] {
        let mut b = Bench::new(Some(rounds), 1024, true);
        b.ask(1, 6 * CHUNK, 1);
        b.finish();
        assert_eq!(b.order, "PPPPPP", "{rounds} rounds");
        assert_eq!(b.chunks, [64; 6]);
    }
}

#[test]
fn two_prompts_and_no_writer_are_read_without_pauses() {
    let mut b = Bench::new(Some(8), 1024, true);
    b.ask(1, 3 * CHUNK, 1);
    b.ask(2, 3 * CHUNK, 1);
    b.finish();
    assert_eq!(b.order, "PPPPPP");
}

#[test]
fn rounds_left_over_end_with_the_writer_and_do_not_pile_up() {
    // The writer gets one token from its prompt and six more, one a round.
    let mut b = Bench::new(Some(4), 1024, false);
    b.ask(1, 32, 7);
    assert_eq!(b.steps(1), "P");
    b.ask(2, 5 * CHUNK, 1);
    b.finish();
    assert_eq!(b.order, "PPDDDDPDDPPP");

    // A new writer starts again at a whole count.
    b.order.clear();
    b.ask(3, 32, 100);
    assert_eq!(b.steps(2), "PD");
    b.ask(4, 3 * CHUNK, 1);
    assert_eq!(b.steps(10), "PDDDDPDDDD");
}

#[test]
fn a_full_pool_neither_stands_still_nor_loses_tokens() {
    // 23 blocks of 16 tokens. At their ends the two chats need 21 and 19, so each fits alone and one
    // has to give way; at 64 rounds a chunk that happens in the middle of the second prompt.
    for speculative in [false, true] {
        let mut asked = Vec::new();
        for rounds in [1, 2, 8, 64] {
            let mut b = Bench::new(Some(rounds), 23, speculative);
            b.ask(1, 32, 300);
            b.steps(2);
            b.ask(2, 4 * CHUNK, 40);
            b.finish();
            // The pool really ran out while both were at work.
            let preempted = b.sched.scheduler_telemetry().preemptions_total;
            assert!(preempted > 0, "{rounds} rounds: {}", b.order);
            asked.push(b.answers());
        }
        assert_eq!(asked, vec![vec![300, 40]; 4], "drafts {speculative}");
    }
}
