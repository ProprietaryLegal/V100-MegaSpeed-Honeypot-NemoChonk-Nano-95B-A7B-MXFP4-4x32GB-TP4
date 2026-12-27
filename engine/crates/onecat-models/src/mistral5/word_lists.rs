// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! `ONECAT_M5_SAMPLED`: sampled rounds stay on the cards, with every law held as a short list of words and their exact
//! scores. A draft is drawn from the words the small draft head names, 64 a card. The model's rows check it: the INT8
//! head's scores and a proven limit on their error name every word that can pass min-p, and those get their exact
//! scores. The rule and why the text keeps the model's own law: `csrc/core/kernels/spec_decode/word_list_rule.h`.
//!
//! A list has room for a fixed number of words. When one is too short for its row, every card sees it, and the whole
//! round goes to the host's sampler with the laws its drafts were drawn from.

use anyhow::{Context, Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::word_lists::{DECIDED, LAW_WORDS, UNDECIDED, WordLaw, WordLists};
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatSharedNoiseSeq, OnecatStream,
    OnecatWordCheckDesc, OnecatWordDraftDesc, OnecatWordListsConfig, PinnedBuf, Session,
};

use crate::DraftTopKDist;
use crate::blocks::{BEST_WORD, SharedNoise};

use super::draft_head::DraftHead;
use super::types::Mistral5Rank;

/// Words one card may send for one row of the check. Of 2,226 recorded states none needed more than 1,616 of one card.
const ROOM: i32 = 2048;

/// `ONECAT_M5_SAMPLED_ROOM`, for tests of the way back to the host's sampler: with room for a few words only, many rounds
/// take it. The law of the text is the same with any room.
pub(super) fn room_of(value: Option<&str>) -> Result<i32> {
    let Some(value) = value else {
        return Ok(ROOM);
    };
    let room = value.parse().ok().filter(|room| (1..=ROOM).contains(room));
    room.with_context(|| format!("ONECAT_M5_SAMPLED_ROOM is '{value}': 1 to {ROOM}"))
}

/// The rows of one round.
#[derive(Debug, Clone, Copy)]
pub(super) struct ListRound {
    /// Sequences: with the graph's padding for a draft, without it for the check.
    pub(super) seqs: usize,
    pub(super) steps: usize,
    /// `[seqs, steps + 1]` INT32, the positions of the model's rows.
    pub(super) positions: DevicePtr,
}

pub(super) struct SampledLists {
    lists: WordLists,
    max_seqs: usize,
    max_steps: usize,
    room: i32,
    d_seqs: DeviceBuffer,
    d_projected: DeviceBuffer,
    h_status: PinnedBuf<i32>,
    checked: Event,
}

impl SampledLists {
    /// This card's part. [`Self::link`] joins the four.
    fn create(rank: &Mistral5Rank, sess: &Session, stream: OnecatStream) -> Result<Self> {
        let head = &rank.lm_head;
        SharedNoise::check_head(head)?;
        let small = rank.draft_head.as_ref().context(
            "ONECAT_M5_SAMPLED needs the small draft head: set ONECAT_M5_DRAFT_HEAD=1 and its folder",
        )?;
        let int8 = head.qpn8_target().context("the INT8 head is gone")?;
        let exact = head.weight.as_fp16_ptr();
        let exact = exact.context("ONECAT_M5_SAMPLED needs the FP16 head for its exact scores")?;
        ensure!(
            int8.n == head.vocab_local && int8.k == head.hidden_size,
            "ONECAT_M5_SAMPLED: the INT8 head has {} words of {}",
            int8.n,
            int8.k
        );
        let mtp = rank.mtp_ref()?;
        let room = room_of(std::env::var("ONECAT_M5_SAMPLED_ROOM").ok().as_deref())?;
        let config = OnecatWordListsConfig {
            fp16_weight: exact.as_ptr(),
            int8_codes: int8.codes.as_ptr(),
            int8_scales: int8.scales_f16.as_ptr(),
            vocab_local: head.vocab_local,
            vocab_offset: head.vocab_offset,
            hidden_size: head.hidden_size,
            rank: head.rank as i32,
            max_seqs: mtp.max_batch as i32,
            max_steps: mtp.steps as i32,
            room,
        };
        Ok(Self {
            lists: WordLists::create(&config, stream)?,
            max_seqs: mtp.max_batch,
            max_steps: mtp.steps,
            room,
            d_seqs: sess.alloc_buffer(mtp.max_batch * size_of::<OnecatSharedNoiseSeq>())?,
            d_projected: sess.alloc_buffer(mtp.max_batch * small.width as usize * 2)?,
            h_status: PinnedBuf::filled(mtp.max_batch * (mtp.steps + 1), DECIDED)?,
            checked: Event::new(sess, false)?,
        })
    }

    /// The round's sequences, padded to the graph's width. They hold until the next round's.
    pub(super) fn set_seqs(
        &self,
        seqs: &[OnecatSharedNoiseSeq],
        width: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        ensure!(
            seqs.len() <= width && width <= self.max_seqs,
            "word lists: {} sequences in a round of {width}, room for {}",
            seqs.len(),
            self.max_seqs
        );
        let mut padded = seqs.to_vec();
        padded.resize(width, BEST_WORD);
        self.d_seqs.copy_from_host_slice(&padded, stream)?;
        Ok(())
    }

    fn fits(&self, of: ListRound) -> Result<()> {
        ensure!(
            (1..=self.max_seqs).contains(&of.seqs) && (1..=self.max_steps).contains(&of.steps),
            "word lists: {} sequences of {} drafts, room for {} of {}",
            of.seqs,
            of.steps,
            self.max_seqs,
            self.max_steps
        );
        Ok(())
    }

    /// Draws draft `step` of every sequence into `out` (`[seqs]` INT32), the same on every card, and keeps its law for
    /// the check. No allocation and no host read: may be captured in a graph.
    pub(super) fn draw_draft(
        &self,
        small: &DraftHead,
        states: DevicePtr,
        of: ListRound,
        step: usize,
        out: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        self.fits(of)?;
        let desc = OnecatWordDraftDesc {
            input: states.as_ptr(),
            projection: small.projection.as_ptr(),
            codes: small.codes.as_ptr(),
            scales: small.scales.as_ptr(),
            projected: self.d_projected.as_mut_ptr(),
            seqs: DevicePtr::from_buf(&self.d_seqs).as_typed_ptr::<OnecatSharedNoiseSeq>(),
            positions: of.positions.as_typed_ptr::<i32>(),
            out: out.as_typed_mut_ptr::<i32>(),
            width: small.width,
            rows: of.seqs as i32,
            steps: of.steps as i32,
            step: step as i32,
            parts: 0,
        };
        self.lists.draft(&desc, stream)
    }

    /// Checks the round's `drafts` (`[seqs, steps]` INT32) by the model's `states`, `steps + 1` a sequence. A row's word
    /// in `out` is the draft where it is kept, else the word that takes its place; the last row's is a draw of its own.
    /// They count only if [`Self::undecided`] says no.
    pub(super) fn check(
        &self,
        states: DevicePtr,
        of: ListRound,
        drafts: DevicePtr,
        out: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        self.fits(of)?;
        let desc = OnecatWordCheckDesc {
            input: states.as_ptr(),
            seqs: DevicePtr::from_buf(&self.d_seqs).as_typed_ptr::<OnecatSharedNoiseSeq>(),
            positions: of.positions.as_typed_ptr::<i32>(),
            drafts: drafts.as_typed_ptr::<i32>(),
            out: out.as_typed_mut_ptr::<i32>(),
            num_seqs: of.seqs as i32,
            steps: of.steps as i32,
            parts: 0,
        };
        self.lists.check(&desc, stream)?;
        Ok(self.checked.record(stream)?)
    }

    /// Waits for the check on `copies` and says whether some row of the round had too short a list. Every card gives
    /// the same answer. It is asked of all rows, never of those before the first refused draft alone: which drafts are
    /// kept must not decide who checks them.
    pub(super) fn undecided(&mut self, of: ListRound, copies: OnecatStream) -> Result<bool> {
        let rows = of.seqs * (of.steps + 1);
        ops_mem::stream_wait_event(copies, &self.checked)?;
        ops_mem::memcpy_d2h_slice_async(&mut self.h_status[..rows], self.lists.status()?, copies)?;
        ops_mem::stream_sync(copies)?;
        any_undecided(&self.h_status[..rows])
    }

    /// The laws this round's drafts were drawn from, as the host's sampler takes them.
    pub(super) fn laws(&self, of: ListRound, stream: OnecatStream) -> Result<DraftTopKDist> {
        let mut laws = Vec::with_capacity(of.seqs * of.steps);
        for seq in 0..of.seqs {
            for step in 0..of.steps {
                let mut law = [WordLaw::EMPTY];
                ops_mem::memcpy_d2h_slice_async(&mut law, self.lists.law(step, seq)?, stream)?;
                ops_mem::stream_sync(stream)?;
                laws.extend(law);
            }
        }
        dist_of(&laws)
    }
}

fn any_undecided(status: &[i32]) -> Result<bool> {
    if let Some((row, s)) = status
        .iter()
        .enumerate()
        .find(|&(_, &s)| s != DECIDED && s != UNDECIDED)
    {
        anyhow::bail!(
            "word lists: row {row} was checked against a law that is not its draft's ({s})"
        );
    }
    Ok(status.contains(&UNDECIDED))
}

/// `[sequence, step]` laws. A word that a filter left out has no place in the list.
fn dist_of(laws: &[WordLaw]) -> Result<DraftTopKDist> {
    let mut dist = DraftTopKDist {
        draft_tokens: Vec::with_capacity(laws.len()),
        ids: vec![-1; laws.len() * LAW_WORDS],
        probs: vec![0.0; laws.len() * LAW_WORDS],
        top_k: LAW_WORDS,
    };
    let rows = dist.ids.chunks_exact_mut(LAW_WORDS);
    for (law, (ids, probs)) in laws
        .iter()
        .zip(rows.zip(dist.probs.chunks_exact_mut(LAW_WORDS)))
    {
        let words = law.word.get(..law.words as usize);
        let words = words.context("word lists: a law of an impossible length")?;
        let sum: f64 = words.iter().map(|&(weight, _)| f64::from(weight)).sum();
        ensure!(
            sum > 0.0 && words.iter().any(|&(w, id)| id == law.drawn && w > 0.0),
            "word lists: a law that cannot have given its draft {}",
            law.drawn
        );
        let held = words.iter().filter(|&&(weight, _)| weight > 0.0);
        for ((id, prob), &(weight, word)) in ids.iter_mut().zip(probs).zip(held) {
            *id = word;
            *prob = (f64::from(weight) / sum) as f32;
        }
        dist.draft_tokens.push(law.drawn);
    }
    Ok(dist)
}

impl Mistral5Rank {
    /// First half of the start: this card's lists.
    pub(super) fn create_sampled_lists(
        &mut self,
        sess: &Session,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.mtp.as_ref().is_some_and(|m| m.wants_lists) {
            let lists = SampledLists::create(self, sess, stream)?;
            self.mtp_mut()?.sampled_lists = Some(lists);
        }
        Ok(())
    }

    /// Second half, once every card has its lists.
    pub(super) fn link_sampled_lists(&self, comm: &Comm) -> Result<()> {
        let Some(lists) = self.mtp.as_ref().and_then(|m| m.sampled_lists.as_ref()) else {
            return Ok(());
        };
        lists.lists.link(comm)?;
        if self.shared.ctx.rank == 0 {
            tracing::info!(
                sequences = lists.max_seqs,
                drafts = lists.max_steps,
                room = lists.room,
                "ONECAT_M5_SAMPLED is on: sampled rounds draw their drafts and tokens on the cards, from lists of words"
            );
        }
        Ok(())
    }

    pub(super) fn sampled_lists(&self) -> Result<&SampledLists> {
        let lists = self.mtp_ref()?.sampled_lists.as_ref();
        lists.context("a round with word lists, but they are off")
    }

    /// Hands a round that the lists left open to the host's sampler: the exact scores of all its rows, and the laws of
    /// its drafts. The sync that went ahead wrote words that may not stand; the one behind the host's verdict writes
    /// the same places again.
    pub(super) fn hand_round_to_host(
        &mut self,
        sess: &Session,
        of: ListRound,
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        ops_mem::stream_sync(stream)?;
        let dist = self.sampled_lists()?.laws(of, stream)?;
        self.run_mtp_verify_scores(sess, (of.seqs * (of.steps + 1)) as i32, stream)?;
        let drafts = dist.draft_tokens.clone();
        let mtp = self.mtp_mut()?;
        mtp.sync_launched_in_round = false;
        mtp.last_draft_dist = Some(dist);
        Ok(drafts)
    }
}

#[cfg(test)]
mod tests {
    use super::{DECIDED, LAW_WORDS, ROOM, UNDECIDED, WordLaw, any_undecided, dist_of, room_of};

    #[test]
    fn the_room_is_full_size_unless_a_test_asks_for_less() {
        assert_eq!(room_of(None).expect("unset"), ROOM);
        assert_eq!(room_of(Some("4")).expect("a small room"), 4);
        for wrong in ["0", "-1", "2049", "", "many"] {
            assert!(room_of(Some(wrong)).is_err(), "{wrong}");
        }
    }

    #[test]
    fn one_open_row_opens_the_round_and_a_wrong_law_is_a_fault() {
        assert!(!any_undecided(&[DECIDED; 4]).expect("all rows are decided"));
        // The last row is behind every draft and still counts.
        let last = [DECIDED, DECIDED, DECIDED, UNDECIDED];
        assert!(any_undecided(&last).expect("an open row is no fault"));
        assert!(any_undecided(&[UNDECIDED, 2]).is_err());
        assert!(any_undecided(&[-1]).is_err());
    }

    #[test]
    fn the_host_gets_the_law_a_draft_was_drawn_from() {
        let mut law = WordLaw::EMPTY;
        law.words = 4;
        law.drawn = 70_000;
        law.word[..4].copy_from_slice(&[(0.5, 9), (0.0, 8), (1.0, 70_000), (0.5, 200_000)]);
        let dist = dist_of(&[law, law]).expect("a sound law");
        assert_eq!(dist.draft_tokens, [70_000, 70_000]);
        assert_eq!((dist.top_k, dist.ids.len()), (LAW_WORDS, 2 * LAW_WORDS));
        for row in 0..2 {
            let at = row * LAW_WORDS;
            assert_eq!(dist.ids[at..at + 4], [9, 70_000, 200_000, -1]);
            assert_eq!(dist.probs[at..at + 4], [0.25, 0.5, 0.25, 0.0]);
        }
        // A draft its law gives no chance was not drawn from it.
        law.drawn = 8;
        assert!(dist_of(&[law]).is_err());
        law.words = 257;
        assert!(dist_of(&[law]).is_err());
    }
}
