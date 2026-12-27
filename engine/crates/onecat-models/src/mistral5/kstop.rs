// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Single-chat autoregressive drafting. Graph key k appends exactly draft k.
//! Only the draft phase uses a fixed five-slot layout. Verification and sync
//! use their usual compact keys and the actual number of proposals.
use super::types::{Mistral5Rank, MtpDraw};
use crate::{MTP_DRAFT_GRAPH_BASE, MTP_SYNC_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, spec_graph_key};
use anyhow::{Result, ensure};
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, GraphCache, OnecatStream, Session, comm, mem, spec,
};
use onecat_plan::LiveRows;

pub(super) const CUTS: [f64; 4] = [0.30, 0.45, 0.90, 0.95];
pub(super) const MAX: usize = CUTS.len() + 1;

pub(super) fn reserved_steps(plan: &onecat_plan::SM70ExecutionPlan) -> usize {
    if matches!(plan.live_rows, Some(LiveRows::KStop)) {
        MAX
    } else {
        plan.mtp_steps.clamp(1, 3)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Chain {
    pub(super) len: usize,
    product: f64,
}
impl Default for Chain {
    fn default() -> Self {
        Self {
            len: 0,
            product: 1.0,
        }
    }
}
impl Chain {
    fn stopped(self) -> bool {
        self.len == MAX || (self.len > 0 && self.product < CUTS[self.len - 1])
    }
    pub(super) fn push(&mut self, p: f64) -> Result<bool> {
        ensure!(
            !self.stopped() && (0.0..=1.0).contains(&p),
            "invalid KSTOP transition at {} p={p}",
            self.len
        );
        self.product *= p;
        self.len += 1;
        Ok(self.stopped())
    }
}

// The four ranks receive identical rank-major pairs. Sum in rank order on
// every CPU, with a common exponent shift. Zeroed pairs after a multichat
// transition deliberately price the unknown first draft at 1/4.
fn confidence(pairs: &[f32]) -> Result<f64> {
    ensure!(
        pairs.len() == 8
            && pairs
                .iter()
                .all(|x| x.is_finite() || *x == f32::NEG_INFINITY),
        "bad KSTOP scores"
    );
    let mut best = f64::NEG_INFINITY;
    let mut peak = f64::NEG_INFINITY;
    for p in pairs.chunks_exact(2) {
        peak = peak.max(f64::from(p[0]));
        best = best.max(f64::from(p[1]));
    }
    ensure!(
        peak.is_finite() && best.is_finite() && best <= peak,
        "bad KSTOP normalization"
    );
    let sum: f64 = pairs
        .chunks_exact(2)
        .map(|p| (f64::from(p[0]) - peak).exp())
        .sum();
    Ok((best - peak).exp() / sum)
}

impl Mistral5Rank {
    pub(super) fn kstop(&self, b: usize) -> bool {
        b == 1
            && self
                .mtp
                .as_ref()
                .and_then(|m| m.live.as_ref())
                .is_some_and(|l| matches!(l.mode, LiveRows::KStop))
    }

    // Each segment may be warmed and captured out of order. Initialize its
    // controls with all five slots, independently of the verify key.
    pub(super) fn prepare_segment(&mut self, sess: &Session, stream: OnecatStream) -> Result<()> {
        let previous = self.active_capture_k()?;
        self.mtp_mut()?.capture_k = MAX;
        let prepared = self.prepare_mtp_draft_capture_impl(sess, 1, stream);
        self.mtp_mut()?.capture_k = previous;
        prepared?;
        let ctrl = self.mtp_ctrl_ptrs(1)?;
        spec::mtp_prep_round(
            &self.prep_round_desc(self.mtp_ref()?, &ctrl, 1, MAX),
            stream,
        )
    }

    pub(super) fn publish_confidence(&mut self, step: usize, stream: OnecatStream) -> Result<()> {
        let handle = self
            .lm_head
            .p2p_ll_handle()
            .ok_or_else(|| anyhow::anyhow!("KSTOP requires TP4 peer exchange"))?;
        let l = self
            .mtp
            .as_mut()
            .and_then(|m| m.live.as_mut())
            .ok_or_else(|| anyhow::anyhow!("missing KSTOP buffers"))?;
        comm::p2p_ll_top1x(
            handle,
            DevicePtr::from_buf_offset(&l.local, step * 8),
            DevicePtr::null(),
            DeviceMutPtr::null(),
            DeviceMutPtr::from_buf(&l.gathered),
            1,
            stream,
        )?;
        mem::memcpy_d2h_slice_async(&mut l.pairs, DevicePtr::from_buf(&l.gathered), stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draft_until_stop(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graphs: &GraphCache,
        use_graph: bool,
        slot: usize,
        base: i32,
        stride: i32,
        stream: OnecatStream,
    ) -> Result<usize> {
        if use_graph {
            for phase in [
                MTP_DRAFT_GRAPH_BASE,
                MTP_VERIFY_GRAPH_BASE,
                MTP_SYNC_GRAPH_BASE,
            ] {
                ensure!(
                    (1..=MAX).all(|k| graphs.has(spec_graph_key(phase, 1, k, MAX))),
                    "KSTOP missing single-chat graph for phase {phase}"
                );
            }
        }
        let l = self
            .mtp_ref()?
            .live
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing KSTOP confidence"))?;
        ensure!(slot < l.first.len() / 8, "invalid KSTOP slot");
        mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(&l.local),
            DevicePtr::from_buf_offset(&l.first, slot * 8),
            8,
            stream,
        )?;
        let mut chain = Chain::default();
        for k in 1..=MAX {
            if use_graph {
                graphs.launch(spec_graph_key(MTP_DRAFT_GRAPH_BASE, 1, k, MAX), stream)?;
            } else {
                self.run_mtp_draft_steps(
                    sess,
                    comm,
                    1,
                    k,
                    base,
                    stride,
                    false,
                    MtpDraw::Best,
                    stream,
                )?;
                if k < MAX {
                    self.publish_confidence(k - 1, stream)?;
                }
            }
            if k == MAX {
                break;
            }
            mem::stream_sync(stream)?;
            let scores = self
                .mtp_ref()?
                .live
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing KSTOP confidence"))?;
            if chain.push(confidence(&scores.pairs)?)? {
                return Ok(k);
            }
        }
        Ok(MAX)
    }

    // Prep already scattered the positions, output states, KV slots and token
    // IDs in order. Only the two length words and greedy sync's slot move.
    pub(super) fn shorten_verify(&self, base: i32, k: usize, stream: OnecatStream) -> Result<()> {
        ensure!((1..MAX).contains(&k), "bad KSTOP prefix {k}");
        let mtp = self.mtp_ref()?;
        let rows = k as i32 + 1;
        mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf(&self.step_io.d_seq_lens),
            &[base + rows],
            stream,
        )?;
        mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf_offset(&self.step_io.d_query_start_loc, 4),
            &[rows],
            stream,
        )?;
        let slot = super::mtp_sync::single_slot_offset;
        mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf_offset(&mtp.d_round_meta, slot(k) * 4),
            DevicePtr::from_buf_offset(&mtp.d_round_meta, slot(MAX) * 4),
            4,
            stream,
        )
    }
}

#[cfg(test)]
#[path = "kstop_tests.rs"]
mod tests;
