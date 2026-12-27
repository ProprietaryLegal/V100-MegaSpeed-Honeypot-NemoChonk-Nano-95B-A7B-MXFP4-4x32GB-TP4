// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Which sampled speculative rounds the cards can draw by themselves with shared noise, and the count of those they
//! cannot. A round goes one way whole: one sequence that needs the host's sampler sends all of them there.
//!
//! `ONECAT_M5_SAMPLED` rounds go through here too. Their drafts and tokens come from lists of words; a round whose list
//! was too short is counted beside the others.

use onecat_models::SharedNoiseSpec;
use tracing::info;

use super::types::MtpRoundDispatch;
use crate::request::SamplingParams;

/// Why a sampled round takes the host's sampler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HostSampler {
    Grammar,
    PenaltiesOrBias,
    Logprobs,
    /// The runner cannot bound the words these filters leave.
    WideFilters,
}

/// Rounds between two lines of the log.
const LOG_EVERY: u64 = 1000;

/// `takes`: whether the runner has room for these sequences' laws.
pub(super) fn seqs_of(
    dispatch: &MtpRoundDispatch,
    takes: impl Fn(&[SharedNoiseSpec]) -> bool,
) -> Result<Vec<SharedNoiseSpec>, HostSampler> {
    if dispatch.token_masks.iter().any(Option::is_some) {
        return Err(HostSampler::Grammar);
    }
    let seqs: Vec<_> = dispatch
        .sampling
        .iter()
        .map(seq_of)
        .collect::<Result<_, _>>()?;
    takes(&seqs).then_some(seqs).ok_or(HostSampler::WideFilters)
}

fn seq_of(s: &SamplingParams) -> Result<SharedNoiseSpec, HostSampler> {
    if s.has_penalties_or_bias() {
        return Err(HostSampler::PenaltiesOrBias);
    }
    if s.logprobs || s.top_logprobs > 0 {
        return Err(HostSampler::Logprobs);
    }
    Ok(SharedNoiseSpec {
        // Not the step's seed: the place is part of the noise.
        seed: s.seed,
        temperature: s.temperature,
        min_p: s.min_p,
        top_p: s.top_p,
        top_k: s.top_k,
    })
}

/// Sampled rounds by the way they went.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct Tally {
    pub(super) shared_noise: u64,
    pub(super) grammar: u64,
    pub(super) penalties_or_bias: u64,
    pub(super) logprobs: u64,
    pub(super) wide_filters: u64,
    /// Of the rounds the cards took: those they gave back, because a list was too short.
    pub(super) given_back: u64,
}

impl Tally {
    /// Counts a round. True when the log should have a line: the first round of each way, then every thousandth.
    fn count(&mut self, host: Option<HostSampler>) -> bool {
        let way = match host {
            None => &mut self.shared_noise,
            Some(HostSampler::Grammar) => &mut self.grammar,
            Some(HostSampler::PenaltiesOrBias) => &mut self.penalties_or_bias,
            Some(HostSampler::Logprobs) => &mut self.logprobs,
            Some(HostSampler::WideFilters) => &mut self.wide_filters,
        };
        *way += 1;
        let first = *way == 1;
        let all = self.shared_noise
            + self.grammar
            + self.penalties_or_bias
            + self.logprobs
            + self.wide_filters;
        first || all.is_multiple_of(LOG_EVERY)
    }

    pub(super) fn record(&mut self, host: Option<HostSampler>, rank: usize) {
        if self.count(host) && rank == 0 {
            info!(
                shared_noise = self.shared_noise,
                host_grammar = self.grammar,
                host_penalties_or_bias = self.penalties_or_bias,
                host_logprobs = self.logprobs,
                host_wide_filters = self.wide_filters,
                given_back = self.given_back,
                "sampled speculative rounds so far"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{HostSampler, LOG_EVERY, Tally, seq_of};
    use crate::request::SamplingParams;

    fn sampled() -> SamplingParams {
        SamplingParams {
            temperature: 1.0,
            min_p: 0.005,
            seed: 77,
            ..SamplingParams::default()
        }
    }

    #[test]
    fn a_sequence_keeps_its_own_seed_and_filters() {
        let s = seq_of(&sampled()).expect("temperature and min-p need no host");
        assert_eq!((s.seed, s.temperature, s.min_p), (77, 1.0, 0.005));
        assert_eq!((s.top_p, s.top_k), (1.0, -1));
        // A greedy sequence may share the round.
        assert!(seq_of(&SamplingParams::default()).is_ok());
    }

    #[test]
    fn what_only_the_host_can_do_goes_to_the_host() {
        let refused = |change: fn(&mut SamplingParams)| {
            let mut s = sampled();
            change(&mut s);
            seq_of(&s).expect_err("must go to the host's sampler")
        };
        let bias = HostSampler::PenaltiesOrBias;
        assert_eq!(refused(|s| s.repetition_penalty = 1.1), bias);
        assert_eq!(refused(|s| s.presence_penalty = 0.5), bias);
        assert_eq!(refused(|s| s.frequency_penalty = -0.5), bias);
        assert_eq!(refused(|s| s.logit_bias = vec![(5, 1.0)]), bias);
        assert_eq!(refused(|s| s.logprobs = true), HostSampler::Logprobs);
        assert_eq!(refused(|s| s.top_logprobs = 3), HostSampler::Logprobs);
    }

    #[test]
    fn the_log_gets_the_first_round_of_each_way_and_every_thousandth() {
        let mut t = Tally::default();
        assert!(t.count(None));
        assert!(!t.count(None));
        assert!(t.count(Some(HostSampler::Logprobs)));
        assert!(!t.count(Some(HostSampler::Logprobs)));
        assert!(t.count(Some(HostSampler::WideFilters)));
        let lines = (6..=LOG_EVERY).filter(|_| t.count(None)).count();
        assert_eq!(lines, 1);
        assert_eq!(
            (t.shared_noise, t.logprobs, t.wide_filters),
            (LOG_EVERY - 3, 2, 1)
        );
    }
}
