// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Shared-noise choice of tokens on four vocabulary-parallel cards: drafter and model draw with the same noise, a
//! number of (seed, place, word), so a sampled round is checked and accepted as a greedy one is. The rule and why its
//! law is the model's own: `csrc/core/kernels/spec_decode/shared_noise_rule.h`.
//!
//! With [`Drafts`] the drafts have noise of their own instead, and are kept by their chances, `min(1, p / q)`: as many
//! as any rule can keep, for one more exchange between the cards.

use anyhow::{Result, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDraftCheckDesc, OnecatDtype,
    OnecatSharedNoiseDesc, OnecatSharedNoiseSeq, OnecatStream, Session,
};

use super::UnifiedLmHead;

const CARDS: usize = 4;
const PEAK_BYTES: usize = 8;
const BOXES_BYTES: usize = 256 * 16;
const CUT_BYTES: usize = 32;
const MASS_BYTES: usize = 8;
/// Both laws' masses, and the two keys of the draft.
const CHANCE_KINDS: usize = 3;
/// Rows of one `p2p_ll_top1x`.
const MAX_ROWS: usize = 512;

/// A padding row of a graph: the best word, no noise.
pub const BEST_WORD: OnecatSharedNoiseSeq = OnecatSharedNoiseSeq {
    seed: 0,
    temperature: 0.0,
    min_p: 0.0,
    top_p: 1.0,
    top_k: -1,
};

/// The place whose word a row chooses, counted from the row's own position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Chooses {
    /// A row of the model: the word behind the one it reads.
    NextPlace = 1,
    /// A row of the drafter. It stands at the position of its hidden state and reads the word behind that.
    PlaceAfterNext = 2,
}

/// Histograms exchanged for the exact cuts of top-k and top-p.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Histograms {
    /// Temperature and min-p need none. A drafter with shared noise always uses this: a filter it leaves out costs
    /// drafts, not law.
    None = 0,
    /// top-k or top-p.
    Two = 2,
    /// Both on one sequence.
    Three = 3,
}

impl Histograms {
    #[must_use]
    pub fn needed(seqs: &[OnecatSharedNoiseSeq]) -> Self {
        let of = |s: &OnecatSharedNoiseSeq| {
            let draws = s.temperature > 0.0 && s.top_k != 1;
            match (
                draws && s.top_k > 0,
                draws && s.top_p > 0.0 && s.top_p < 1.0,
            ) {
                (false, false) => Self::None,
                (true, true) => Self::Three,
                _ => Self::Two,
            }
        };
        seqs.iter().map(of).max().unwrap_or(Self::None)
    }
}

/// Rows of `UnifiedLmHead::d_logits` to choose from.
#[derive(Debug, Clone, Copy)]
pub struct NoiseRows {
    pub rows: usize,
    pub rows_per_seq: usize,
    /// `[rows]` INT32 on the card.
    pub positions: DevicePtr,
    pub chooses: Chooses,
    pub histograms: Histograms,
}

/// What the drafts of one round were drawn from, until the model's rows check them.
struct Drafts {
    steps: usize,
    words: usize,
    /// `[steps, sequences, words]` FP16, this card's words.
    d_scores: DeviceBuffer,
    d_cuts: DeviceBuffer,
    d_masses: DeviceBuffer,
    d_chances: DeviceBuffer,
    d_all_chances: DeviceBuffer,
}

/// A round's drafts in the order of the round's own bookkeeping.
#[derive(Debug, Clone, Copy)]
pub struct DraftRows {
    /// Sequences of a draft step, padding included.
    pub width: usize,
    pub steps: usize,
    /// `[width, steps + 1]` INT32, the positions of the model's rows.
    pub positions: DevicePtr,
    pub histograms: Histograms,
}

pub struct SharedNoise {
    max_seqs: usize,
    max_rows: usize,
    d_seqs: DeviceBuffer,
    d_peaks: DeviceBuffer,
    d_all_peaks: DeviceBuffer,
    d_boxes: DeviceBuffer,
    d_all_boxes: DeviceBuffer,
    d_cuts: DeviceBuffer,
    drafts: Option<Drafts>,
}

impl SharedNoise {
    pub fn new(sess: &Session, max_seqs: usize, max_rows: usize) -> Result<Self> {
        ensure!(
            max_rows <= MAX_ROWS,
            "shared noise: {max_rows} rows a round, at most {MAX_ROWS}"
        );
        Ok(Self {
            max_seqs,
            max_rows,
            d_seqs: sess.alloc_buffer(max_seqs * std::mem::size_of::<OnecatSharedNoiseSeq>())?,
            d_peaks: sess.alloc_buffer(max_rows * PEAK_BYTES)?,
            d_all_peaks: sess.alloc_buffer(CARDS * max_rows * PEAK_BYTES)?,
            d_boxes: sess.alloc_buffer(max_rows * BOXES_BYTES)?,
            d_all_boxes: sess.alloc_buffer(2 * CARDS * max_rows * BOXES_BYTES)?,
            d_cuts: sess.alloc_buffer(max_rows * CUT_BYTES)?,
            drafts: None,
        })
    }

    /// Gives the drafts noise of their own: rounds go through [`Self::draw_draft`] and [`Self::check_drafts`].
    /// `words` is this card's part of the vocabulary.
    pub fn with_checked_drafts(
        mut self,
        sess: &Session,
        steps: usize,
        words: usize,
    ) -> Result<Self> {
        let rows = steps * self.max_seqs;
        self.drafts = Some(Drafts {
            steps,
            words,
            d_scores: sess.alloc_buffer(rows * words * 2)?,
            d_cuts: sess.alloc_buffer(rows * CUT_BYTES)?,
            d_masses: sess.alloc_buffer(rows * MASS_BYTES)?,
            d_chances: sess.alloc_buffer(CHANCE_KINDS * self.max_rows * MASS_BYTES)?,
            d_all_chances: sess.alloc_buffer(CHANCE_KINDS * CARDS * self.max_rows * MASS_BYTES)?,
        });
        Ok(self)
    }

    #[must_use]
    pub fn checks_drafts(&self) -> bool {
        self.drafts.is_some()
    }

    /// Fails unless `head` has all that a round needs, on every card alike.
    pub fn check_head(head: &UnifiedLmHead) -> Result<()> {
        ensure!(
            head.is_sharded() && head.tp_size == CARDS,
            "shared noise needs the vocabulary split over {CARDS} cards"
        );
        ensure!(
            head.vocab_local % 8 == 0
                && (head.unpadded_vocab_size == 0 || head.unpadded_vocab_size == head.vocab_size),
            "shared noise needs a vocabulary without padding"
        );
        ensure!(
            head.p2p_ll_handle().is_some(),
            "shared noise needs the direct NVLink exchange between the cards"
        );
        ensure!(
            head.qpn8_target().is_some(),
            "shared noise needs the INT8 head for its drafts: not enough free memory for it"
        );
        Ok(())
    }

    /// The round's sequences, padded to the graph's width. They hold until the next round's.
    pub fn set_seqs(
        &self,
        seqs: &[OnecatSharedNoiseSeq],
        width: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        ensure!(
            seqs.len() <= width && width <= self.max_seqs,
            "shared noise: {} sequences in a round of {width}, room for {}",
            seqs.len(),
            self.max_seqs
        );
        let mut padded = seqs.to_vec();
        padded.resize(width, BEST_WORD);
        self.d_seqs.copy_from_host_slice(&padded, stream)?;
        Ok(())
    }

    /// The rows of `head.d_logits` as the kernels take them, after the exchanges that settle what the filters leave.
    fn settle_filters(
        &self,
        head: &UnifiedLmHead,
        comm: &Comm,
        of: NoiseRows,
        stream: OnecatStream,
    ) -> Result<OnecatSharedNoiseDesc> {
        ensure!(
            of.rows > 0
                && of.rows <= self.max_rows
                && of.rows_per_seq > 0
                && of.rows.is_multiple_of(of.rows_per_seq)
                && of.rows / of.rows_per_seq <= self.max_seqs
                && of.rows * 4 <= head.d_local_max_vals.len()
                && of.rows * 4 <= head.d_local_max_ids.len(),
            "shared noise: {} rows, {} a sequence, room for {}",
            of.rows,
            of.rows_per_seq,
            self.max_rows
        );
        let mut desc = OnecatSharedNoiseDesc {
            logits: head.d_logits.as_ptr(),
            seqs: DevicePtr::from_buf(&self.d_seqs).as_typed_ptr::<OnecatSharedNoiseSeq>(),
            positions: of.positions.as_typed_ptr::<i32>(),
            peaks: self.d_peaks.as_mut_ptr(),
            all_peaks: self.d_all_peaks.as_ptr(),
            boxes: self.d_boxes.as_mut_ptr(),
            all_boxes: self.d_all_boxes.as_ptr(),
            cuts: self.d_cuts.as_mut_ptr(),
            out_scores: DeviceMutPtr::from_buf(&head.d_local_max_vals).as_typed_mut_ptr::<f32>(),
            out_ids: DeviceMutPtr::from_buf(&head.d_local_max_ids).as_typed_mut_ptr::<i32>(),
            num_rows: of.rows as i32,
            rows_per_seq: of.rows_per_seq as i32,
            vocab_local: head.vocab_local,
            vocab_offset: head.vocab_offset,
            shards: CARDS as i32,
            shard: head.rank as i32,
            place_ahead: of.chooses as i32,
            counts: 0,
        };
        ops_spec::shared_noise_peak(&desc, stream)?;
        let (mine, all) = (
            DevicePtr::from_buf(&self.d_peaks),
            DeviceMutPtr::from_buf(&self.d_all_peaks),
        );
        gather_eights(head, mine, all, of.rows, stream)?;
        let counts = of.histograms as i32;
        for pass in 0..counts {
            desc.counts = pass;
            ops_spec::shared_noise_count(&desc, stream)?;
            // The first is the wide histogram, which stays; the later ones take the place behind it in turn.
            let at = usize::from(pass > 0) * CARDS * of.rows * BOXES_BYTES;
            ops_comm::all_gather(
                comm,
                DevicePtr::from_buf(&self.d_boxes),
                DeviceMutPtr::from_buf_offset(&self.d_all_boxes, at),
                of.rows * (BOXES_BYTES / 4),
                OnecatDtype::ONECAT_DTYPE_INT32,
                stream,
            )?;
        }
        desc.counts = counts;
        Ok(desc)
    }

    /// Chooses one word a row from `head.d_logits` into `out` (`[rows]` INT32), the same on every card.
    /// No allocation and no host read: may be captured in a graph.
    pub fn choose(
        &self,
        head: &UnifiedLmHead,
        comm: &Comm,
        of: NoiseRows,
        out: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let desc = self.settle_filters(head, comm, of, stream)?;
        ops_spec::shared_noise_draw(&desc, stream)?;
        best_of_cards(head, out, of.rows, stream)
    }

    fn checked(&self, of: DraftRows) -> Result<(&Drafts, OnecatDraftCheckDesc)> {
        let drafts = self
            .drafts
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("a round with checked drafts, but they are off"))?;
        ensure!(
            of.width > 0
                && of.width <= self.max_seqs
                && of.steps > 0
                && of.steps <= drafts.steps
                && of.width * (of.steps + 1) <= self.max_rows,
            "checked drafts: {} sequences of {} drafts, room for {} of {}",
            of.width,
            of.steps,
            self.max_seqs,
            drafts.steps
        );
        let desc = OnecatDraftCheckDesc {
            rows: OnecatSharedNoiseDesc::default(),
            draft_logits: drafts.d_scores.as_ptr(),
            draft_cuts: drafts.d_cuts.as_mut_ptr(),
            draft_masses: drafts.d_masses.as_mut_ptr(),
            drafts: std::ptr::null(),
            chances: drafts.d_chances.as_mut_ptr(),
            all_chances: drafts.d_all_chances.as_ptr(),
            width: of.width as i32,
            steps: of.steps as i32,
            step: 0,
        };
        Ok((drafts, desc))
    }

    /// Draws draft `step` of every sequence from `head.d_logits` into `out` (`[width]` INT32), the same on every card,
    /// and keeps what the check needs. May be captured in a graph.
    pub fn draw_draft(
        &self,
        head: &UnifiedLmHead,
        comm: &Comm,
        of: DraftRows,
        step: usize,
        out: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let (drafts, mut desc) = self.checked(of)?;
        ensure!(
            step < of.steps && head.vocab_local as usize == drafts.words,
            "checked drafts: step {step} of {}, {} words for {}",
            of.steps,
            head.vocab_local,
            drafts.words
        );
        let rows = NoiseRows {
            rows: of.width,
            rows_per_seq: 1,
            positions: of.positions,
            chooses: Chooses::NextPlace, // counted from the row that checks the draft
            histograms: of.histograms,
        };
        desc.rows = self.settle_filters(head, comm, rows, stream)?;
        desc.step = step as i32;
        ops_spec::draft_draw(&desc, stream)?;
        let bytes = of.width * drafts.words * 2;
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf_offset(&drafts.d_scores, step * bytes),
            DevicePtr::from_buf(&head.d_logits),
            bytes,
            stream,
        )?;
        best_of_cards(head, out, of.width, stream)
    }

    /// Checks the round's `drafts` (`[sequences, steps]` INT32) by the model's rows in `head.d_logits`, `steps + 1` for
    /// each of `seqs` sequences. A row's word in `out` is the draft where it is kept, else the word that takes its
    /// place; the last row's is a draw of its own. The rows behind a refused draft mean nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn check_drafts(
        &self,
        head: &UnifiedLmHead,
        comm: &Comm,
        of: DraftRows,
        seqs: usize,
        round: DevicePtr,
        out: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let (drafts, mut desc) = self.checked(of)?;
        ensure!(
            seqs <= of.width,
            "checked drafts: {seqs} sequences of {}",
            of.width
        );
        let rows = NoiseRows {
            rows: seqs * (of.steps + 1),
            rows_per_seq: of.steps + 1,
            positions: of.positions,
            chooses: Chooses::NextPlace,
            histograms: of.histograms,
        };
        desc.rows = self.settle_filters(head, comm, rows, stream)?;
        desc.drafts = round.as_typed_ptr::<i32>();
        ops_spec::draft_weigh(&desc, stream)?;
        let bytes = rows.rows * MASS_BYTES;
        for kind in 0..CHANCE_KINDS {
            gather_eights(
                head,
                DevicePtr::from_buf_offset(&drafts.d_chances, kind * bytes),
                DeviceMutPtr::from_buf_offset(&drafts.d_all_chances, kind * CARDS * bytes),
                rows.rows,
                stream,
            )?;
        }
        ops_spec::draft_judge(&desc, stream)?;
        best_of_cards(head, out, rows.rows, stream)
    }
}

fn exchange(head: &UnifiedLmHead) -> Result<&ops_comm::P2pLlHandle> {
    head.p2p_ll_handle()
        .ok_or_else(|| anyhow::anyhow!("shared noise: the exchange between the cards is gone"))
}

/// `[rows]` 8-byte numbers of every card, `[cards, rows]` on each.
fn gather_eights(
    head: &UnifiedLmHead,
    mine: DevicePtr,
    all: DeviceMutPtr,
    rows: usize,
    stream: OnecatStream,
) -> Result<()> {
    let (ids, best) = (DevicePtr::null(), DeviceMutPtr::null());
    ops_comm::p2p_ll_top1x(exchange(head)?, mine, ids, best, all, rows as i32, stream)
}

/// The word with the best score over the cards, for each row of the head's local bests.
fn best_of_cards(
    head: &UnifiedLmHead,
    out: DeviceMutPtr,
    rows: usize,
    stream: OnecatStream,
) -> Result<()> {
    ops_comm::p2p_ll_top1x(
        exchange(head)?,
        DevicePtr::from_buf(&head.d_local_max_vals),
        DevicePtr::from_buf(&head.d_local_max_ids),
        out,
        DeviceMutPtr::null(),
        rows as i32,
        stream,
    )
}

#[cfg(test)]
mod tests {
    use super::{Histograms, OnecatSharedNoiseSeq};

    fn seq(temperature: f32, min_p: f32, top_p: f32, top_k: i32) -> OnecatSharedNoiseSeq {
        OnecatSharedNoiseSeq {
            seed: 1,
            temperature,
            min_p,
            top_p,
            top_k,
        }
    }

    #[test]
    fn a_round_exchanges_as_many_histograms_as_its_most_filtered_sequence_needs() {
        let (default, nucleus, both) = (
            seq(1.0, 0.005, 1.0, -1),
            seq(0.7, 0.0, 0.9, 0),
            seq(0.7, 0.02, 0.9, 40),
        );
        assert_eq!(Histograms::needed(&[default, default]), Histograms::None);
        assert_eq!(Histograms::needed(&[default, nucleus]), Histograms::Two);
        assert_eq!(
            Histograms::needed(&[both, default, nucleus]),
            Histograms::Three
        );
        // Clients send top_p beside temperature 0, and top_k 1 is the best word too.
        assert_eq!(
            Histograms::needed(&[seq(0.0, 0.0, 0.9, 40), seq(1.0, 0.0, 0.9, 1)]),
            Histograms::None
        );
    }
}
