// SPDX-License-Identifier: LicenseRef-MITNC-1.0
use super::{ContinuousScheduler, ScheduledMtpRound};

impl ContinuousScheduler {
    pub(crate) fn with_kstop(mut self, enabled: bool) -> Self {
        self.kstop = enabled && self.mtp_steps == 5;
        self
    }

    /// Convert a single-chat reservation into the actual verification window.
    /// The regular commit code owns all executed rows. The unexecuted tail has
    /// no physical state to preserve. KV trims against the committed frontier.
    pub(crate) fn finish_drafting(
        &mut self,
        batch: &mut ScheduledMtpRound,
        drafts: usize,
        verified: usize,
    ) -> bool {
        let r = &mut batch.round;
        if !self.kstop || r.num_seqs != 1 {
            return true;
        }
        if !(1..=5).contains(&drafts)
            || verified != drafts + 1
            || r.mtp_steps != 5
            || r.out_state_slots.len() != 6
        {
            tracing::error!(
                drafts,
                verified,
                "KSTOP invalid single-chat verification width"
            );
            return false;
        }
        self.free_gdn_slots
            .extend(r.out_state_slots.drain(verified..));
        r.max_kv_len -= r.mtp_steps - drafts as i32;
        r.mtp_steps = drafts as i32;
        true
    }
}
