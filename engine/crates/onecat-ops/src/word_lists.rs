// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Sampled speculative rounds on four cards, with laws held as short lists of words. See
//! `csrc/core/include/onecat/ops_word_lists.h`.

use std::ffi::c_void;
use std::ptr;

use anyhow::{Result, anyhow};
use onecat_sys::ffi::{
    OnecatSharedNoiseSeq, OnecatStream, OnecatWordCheckDesc, OnecatWordDraftDesc,
    OnecatWordListsConfig,
};
use onecat_sys::{Comm, check, ffi};

use crate::mem::DevicePtr;

const AT_STATUS: i32 = 0;
const AT_LAW: i32 = 1;

/// Words of a draft's law.
pub const LAW_WORDS: usize = 256;

/// What a check says of a row, `ONECAT_WORDS_STATUS`.
pub const DECIDED: i32 = 0;
pub const UNDECIDED: i32 = 1;

/// The law a draft was drawn from, as it lies on the card.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct WordLaw {
    /// Of the masses, `weight * 2^40`.
    pub total: u64,
    pub words: i32,
    pub drawn: i32,
    pub place: i32,
    pub unused: i32,
    /// Weight against the best word's 1, and the word. Weight 0: a filter left it out.
    pub word: [(f32, i32); LAW_WORDS],
}

impl WordLaw {
    pub const EMPTY: Self = Self {
        total: 0,
        words: 0,
        drawn: 0,
        place: 0,
        unused: 0,
        word: [(0.0, 0); LAW_WORDS],
    };
}

/// One card's lists, and the mailbox the other cards write into.
pub struct WordLists {
    raw: *mut c_void,
}

// The handle is one card's, used by that card's thread.
unsafe impl Send for WordLists {}
unsafe impl Sync for WordLists {}

impl WordLists {
    /// The head's weights must outlive the lists.
    pub fn create(config: &OnecatWordListsConfig, stream: OnecatStream) -> Result<Self> {
        let mut raw: *mut c_void = ptr::null_mut();
        check(unsafe { ffi::onecat_word_lists_create(config, stream, &mut raw) })?;
        Ok(Self { raw })
    }

    /// Every card calls this once, all at the same time.
    pub fn link(&self, comm: &Comm) -> Result<()> {
        check(unsafe { ffi::onecat_word_lists_link(self.raw, comm.raw()) })?;
        Ok(())
    }

    pub fn draft(&self, desc: &OnecatWordDraftDesc, stream: OnecatStream) -> Result<()> {
        check(unsafe { ffi::onecat_word_lists_draft(self.raw, desc, stream) })?;
        Ok(())
    }

    pub fn check(&self, desc: &OnecatWordCheckDesc, stream: OnecatStream) -> Result<()> {
        check(unsafe { ffi::onecat_word_lists_check(self.raw, desc, stream) })?;
        Ok(())
    }

    fn at(&self, what: i32, i: usize, j: usize) -> Result<DevicePtr> {
        let p = unsafe { ffi::onecat_word_lists_at(self.raw, what, i as i32, j as i32) };
        if p.is_null() {
            return Err(anyhow!("word lists: nothing lies at {what}, {i}, {j}"));
        }
        Ok(DevicePtr::from_raw(p))
    }

    /// `[rows]` INT32 of the last check.
    pub fn status(&self) -> Result<DevicePtr> {
        self.at(AT_STATUS, 0, 0)
    }

    /// A [`WordLaw`].
    pub fn law(&self, step: usize, seq: usize) -> Result<DevicePtr> {
        self.at(AT_LAW, step, seq)
    }
}

impl Drop for WordLists {
    fn drop(&mut self) {
        unsafe { ffi::onecat_word_lists_destroy(self.raw) };
    }
}

/// Whether the lists can take a round of these sequences.
#[must_use]
pub fn takes(seqs: &[OnecatSharedNoiseSeq]) -> bool {
    unsafe { ffi::onecat_word_lists_takes(seqs.as_ptr(), seqs.len() as i32) }
}

#[cfg(test)]
mod tests {
    use super::{LAW_WORDS, OnecatSharedNoiseSeq, WordLaw, takes};

    fn seq(temperature: f32, min_p: f32, top_k: i32) -> OnecatSharedNoiseSeq {
        OnecatSharedNoiseSeq {
            seed: 1,
            temperature,
            min_p,
            top_p: 1.0,
            top_k,
        }
    }

    #[test]
    fn a_law_has_the_size_the_card_gives_it() {
        assert_eq!(size_of::<WordLaw>(), 24 + 8 * LAW_WORDS);
    }

    #[test]
    fn a_round_needs_a_near_min_p_line_on_every_sampled_sequence() {
        let default = seq(1.0, 0.005, -1); // 5.3 nats under the best word
        let greedy = [seq(0.0, 0.0, -1), seq(1.0, 0.0, 1)];
        assert!(takes(&[default]));
        assert!(takes(&[default, greedy[0], greedy[1]]));
        assert!(!takes(&[default, seq(1.0, 0.0, -1)]), "no min-p");
        assert!(!takes(&[seq(1.0, 0.0, 40)]), "top-k alone is no line");
        // ln(1 / 0.005) = 5.30, so 1.5 times that is under 8 nats and 1.6 times is over.
        assert!(takes(&[seq(1.5, 0.005, -1)]));
        assert!(!takes(&[seq(1.6, 0.005, -1)]));
        assert!(!takes(&[]));
    }
}
