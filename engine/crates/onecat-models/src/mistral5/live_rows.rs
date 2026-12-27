// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! One-sequence verify only. A device match consumes the ID array after
//! the draft graph has copied valid vocabulary IDs to the target's inputs.
//! Marking a suffix there stops both sync and scheduler at the same row.
use anyhow::{Result, ensure};
use onecat_ops::spec::{self, DraftMass};
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatLmHeadQpnDesc, OnecatStream, Session, comm,
    lm_head, mem,
};
use onecat_plan::LiveRows;

use super::types::{Mistral5MtpState, Mistral5Rank};

const PAIR: usize = 8;
const SHARDS: usize = 4;
const MAX_K: usize = 5;

pub(super) struct Live {
    pub(super) mode: LiveRows,
    pub(super) first: DeviceBuffer, // precomputed step zero, indexed by MTP slot
    pub(super) local: DeviceBuffer, // [k] pairs of FP32 log normalizer and chosen score
    pub(super) gathered: DeviceBuffer, // [4, k] rank-major
    scratch: DeviceBuffer,
    pub(super) pairs: onecat_ops::PinnedBuf<f32>,
    rounds: u64,
    dropped: u64,
    missed: u64,
}

impl Live {
    pub(super) fn allocate(
        sess: &Session,
        mode: Option<LiveRows>,
        slots: usize,
        st: OnecatStream,
    ) -> Result<Option<Self>> {
        mode.map(|m| Self::new(sess, m, slots, st)).transpose()
    }

    fn new(sess: &Session, mode: LiveRows, slots: usize, st: OnecatStream) -> Result<Self> {
        let stop = matches!(mode, LiveRows::KStop);
        if stop {
            tracing::info!(
                "ONECAT_M5_KSTOP=1 single-chat K=1..5, cumulative thresholds {:?}",
                super::kstop::CUTS
            );
        } else {
            tracing::info!("ONECAT_M5_LIVE_ROWS={mode:?} for single-chat device matches");
        }
        let width = if stop { MAX_K } else { 3 };
        Ok(Self {
            mode,
            first: sess.alloc_zeroed(slots * PAIR, st)?,
            local: sess.alloc_zeroed(width * PAIR, st)?,
            gathered: sess.alloc_buffer(SHARDS * width * PAIR)?,
            scratch: sess.alloc_buffer(1024)?,
            pairs: onecat_ops::PinnedBuf::zeroed(if stop { 8 } else { 0 })?,
            rounds: 0,
            dropped: 0,
            missed: 0,
        })
    }

    fn observe(&self) -> bool {
        matches!(self.mode, LiveRows::Observe(_))
    }

    // The first excluded ID can be compared against its intact predecessor.
    // Only observation mode computes later verdicts with intact experts.
    fn record(&mut self, drafts: &[i32], verify: &[i32], count: i32) -> Result<()> {
        ensure!(
            (0..=drafts.len() as i32).contains(&count),
            "invalid LIVE drop count {count}"
        );
        let kept = drafts.len() - count as usize;
        let observe = self.observe();
        ensure!(
            drafts
                .iter()
                .enumerate()
                .all(|(j, &id)| (id < 0) == (!observe && j >= kept)),
            "LIVE match mask disagrees with the router"
        );
        let limit = if observe {
            drafts.len()
        } else {
            (kept + 1).min(drafts.len())
        };
        let matches = drafts[..limit]
            .iter()
            .zip(verify)
            .take_while(|&(&a, &b)| (if a < 0 { !a } else { a }) == b)
            .count();
        self.rounds += 1;
        self.dropped += count as u64;
        self.missed += matches.saturating_sub(kept) as u64;
        if self.rounds == 1 || self.rounds.is_multiple_of(128) || count > 0 && self.dropped <= 3 {
            self.report();
        }
        Ok(())
    }

    fn report(&self) {
        let scope = if self.observe() {
            "whole_prefix"
        } else {
            "first_excluded_only"
        };
        tracing::info!(
            "LIVE_ROWS mode={:?} rounds={} rows_dropped={} would_accept={} scope={}",
            self.mode,
            self.rounds,
            self.dropped,
            self.missed,
            scope
        );
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        if self.rounds > 0 {
            self.report();
        }
    }
}

pub(super) enum Destination {
    Prompt(usize),
    Sync(DevicePtr),
    Step(usize),
}

impl Mistral5MtpState {
    // Reserve the last word before the verify IDs for the device verdict.
    fn drop_word(&self) -> DeviceMutPtr {
        DeviceMutPtr::from_buf_offset(&self.d_round_out, (self.draft_out_cap - 1) * 4)
    }

    pub(super) fn router_drops(&self, batch: usize) -> Option<DevicePtr> {
        self.live
            .as_ref()
            .filter(|live| batch == 1 && matches!(live.mode, LiveRows::Trim(_)))
            .map(|_| self.drop_word().as_const())
    }

    pub(super) fn record_live(&mut self, batch: usize, k: usize) -> Result<()> {
        if batch == 1
            && let Some(live) = self.live.as_mut()
            && !matches!(live.mode, LiveRows::KStop)
        {
            let cap = self.draft_out_cap;
            live.record(
                &self.h_round_out[..k],
                &self.h_round_out[cap..cap + k],
                self.h_round_out[cap - 1],
            )?;
        }
        Ok(())
    }
}

impl Mistral5Rank {
    /// Preserve the normal FP16 certification and TP winner. Store the INT4
    /// first-pass scores as they are produced, without another weight read.
    pub(super) fn live_greedy_head(
        &self,
        input: DevicePtr,
        token: DeviceMutPtr,
        st: OnecatStream,
    ) -> Result<()> {
        let h = &self.lm_head;
        let pw = h
            .qpn4_draft()
            .ok_or_else(|| anyhow::anyhow!("LIVE needs INT4 draft head"))?;
        let fp = h
            .weight
            .as_fp16_ptr()
            .ok_or_else(|| anyhow::anyhow!("LIVE needs FP16 certification"))?;
        let handle = h
            .p2p_ll_handle()
            .ok_or_else(|| anyhow::anyhow!("LIVE needs TP4 NVLink"))?;
        let val = DeviceMutPtr::from_buf(&h.d_local_max_vals);
        let id = DeviceMutPtr::from_buf(&h.d_local_max_ids);
        ensure!(
            h.is_sharded()
                && h.tp_size == SHARDS
                && h.vocab_local == 65536
                && h.d_logits.len() >= 65536 * 2,
            "LIVE needs four full 65536-word shards"
        );
        lm_head::lm_head_int4_qpn4_certify_scores(
            &OnecatLmHeadQpnDesc {
                input: input.as_ptr(),
                codes: pw.codes.as_ptr(),
                scales_f16: pw.scales_f16.as_ptr(),
                fp16_weight: fp.as_ptr(),
                out_vals: val.as_typed_mut_ptr(),
                out_ids: id.as_typed_mut_ptr(),
                m: 1,
                n: h.vocab_local,
                k: h.hidden_size,
                vocab_offset: h.vocab_offset,
                unpadded_vocab_size: h.unpadded_vocab_size,
                ..Default::default()
            },
            DeviceMutPtr::from_buf(&h.d_logits),
            st,
        )?;
        comm::p2p_ll_top1x(
            handle,
            val.as_const(),
            id.as_const(),
            token,
            DeviceMutPtr::null(),
            1,
            st,
        )
    }

    /// Raw T=1 confidence before sampling filters or shared noise. A sampled
    /// draft also leaves its complete score row in d_logits (INT8 head).
    pub(super) fn remember_live(
        &self,
        rows: usize,
        dest: Destination,
        token: DevicePtr,
        st: OnecatStream,
    ) -> Result<()> {
        let Some(live) = &self.mtp_ref()?.live else {
            return Ok(());
        };
        if rows != 1 {
            // Multichat heads do not produce confidence. Invalidate old step
            // zero data on transitions back to a single chat. Four zero pairs
            // give 1/4, always above threshold. Never trim an unknown row.
            if !matches!(dest, Destination::Step(_)) {
                mem::memset_async(DeviceMutPtr::from_buf(&live.first), 0, live.first.len(), st)?;
            }
            return Ok(());
        }
        let (output, slot, slots) = match dest {
            Destination::Prompt(s) => {
                ensure!(s < live.first.len() / PAIR, "LIVE prompt slot out of range");
                (
                    DeviceMutPtr::from_buf_offset(&live.first, s * PAIR),
                    DevicePtr::null(),
                    1,
                )
            }
            Destination::Sync(s) => (
                DeviceMutPtr::from_buf(&live.first),
                s,
                (live.first.len() / PAIR) as i32,
            ),
            Destination::Step(step) => {
                ensure!(
                    (1..live.local.len() / PAIR).contains(&step),
                    "LIVE step out of range"
                );
                (
                    DeviceMutPtr::from_buf_offset(&live.local, step * PAIR),
                    DevicePtr::null(),
                    1,
                )
            }
        };
        spec::mtp_draft_mass(
            &DraftMass {
                scores: DevicePtr::from_buf(&self.lm_head.d_logits),
                token,
                vocab_offset: self.lm_head.vocab_offset,
                workspace: DeviceMutPtr::from_buf(&live.scratch),
                output,
                slot,
                slots,
            },
            st,
        )
    }

    pub(super) fn decide_live(
        &self,
        batch: usize,
        k: usize,
        slot: i32,
        for_host: bool,
        st: OnecatStream,
    ) -> Result<()> {
        let mtp = self.mtp_ref()?;
        let Some(live) = &mtp.live else {
            return Ok(());
        };
        if batch != 1 || matches!(live.mode, LiveRows::KStop) {
            return Ok(());
        }
        if for_host {
            // Same verify graph, but a host rejection sampler needs every row.
            return mem::memset_async(mtp.drop_word(), 0, 4, st);
        }
        ensure!(
            (1..=3).contains(&k) && (slot as usize) < live.first.len() / PAIR,
            "LIVE invalid draft count or slot"
        );
        let handle = self
            .lm_head
            .p2p_ll_handle()
            .ok_or_else(|| anyhow::anyhow!("LIVE missing TP4 handle"))?;
        mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(&live.local),
            DevicePtr::from_buf_offset(&live.first, slot as usize * PAIR),
            PAIR,
            st,
        )?;
        comm::p2p_ll_top1x(
            handle,
            DevicePtr::from_buf(&live.local),
            DevicePtr::null(),
            DeviceMutPtr::null(),
            DeviceMutPtr::from_buf(&live.gathered),
            k as i32,
            st,
        )?;
        let (LiveRows::Observe(t) | LiveRows::Trim(t)) = live.mode else {
            return Ok(());
        };
        spec::mtp_live_prefix(
            DevicePtr::from_buf(&live.gathered),
            DeviceMutPtr::from_buf(&mtp.d_round_out),
            mtp.drop_word(),
            k as i32,
            t,
            live.observe(),
            st,
        )
    }
}
