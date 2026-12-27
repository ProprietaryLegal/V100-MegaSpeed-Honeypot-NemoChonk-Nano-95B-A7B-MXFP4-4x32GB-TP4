// SPDX-License-Identifier: LicenseRef-MITNC-1.0
use super::*;
use crate::{MTP_SYNC_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE};
use std::collections::HashSet;

#[test]
fn kstop_graphs_and_six_rows() {
    let mut keys = HashSet::new();
    for k in 1..=5 {
        for phase in [
            MTP_DRAFT_GRAPH_BASE,
            MTP_VERIFY_GRAPH_BASE,
            MTP_SYNC_GRAPH_BASE,
        ] {
            assert!(keys.insert(spec_graph_key(phase, 1, k, 5)));
        }
        let mut chain = Chain::default();
        for n in 1..=k {
            let p = if n == k { 0.1 } else { 0.999 };
            assert_eq!(chain.push(p).unwrap(), n == k);
        }
        assert_eq!(chain.len + 1, k + 1);
    }
    let mut c = Chain::default();
    assert!(!c.push(0.6).unwrap());
    assert!(c.push(0.6).unwrap()); // only the product crosses the second cut
    assert!(Chain::default().push(f64::NAN).is_err());
}

#[test]
fn kstop_rank_order_and_stable_normalization() {
    for winner in 0..4 {
        let mut pairs = [0f32; 8];
        for i in 0..4 {
            pairs[2 * i] = 1000.0;
            pairs[2 * i + 1] = if winner == i {
                1000.0
            } else {
                f32::NEG_INFINITY
            };
        }
        assert!((confidence(&pairs).unwrap() - 0.25).abs() < 1e-12);
    }
    assert!(confidence(&[f32::NAN; 8]).is_err());
}

// Enumerate an entire sequence across multiple rounds. A failed draft uses
// normalized positive residuals. A stopped prefix gets a target bonus word.
// Neither branch can inspect the next proposal when deciding to continue.
#[test]
fn kstop_preserves_sampled_law_and_greedy_words() {
    fn visit(out: &mut [f64], bits: usize, n: usize, mass: f64, chain: Chain, greedy: bool) {
        if n == 7 {
            out[bits] += mass;
            return;
        }
        let p = if greedy {
            if bits.is_multiple_of(2) { 1.0 } else { 0.0 }
        } else if bits.is_multiple_of(2) {
            0.76
        } else {
            0.31
        };
        let target = [p, 1.0 - p];
        if chain.stopped() {
            for (i, &a) in target.iter().enumerate() {
                visit(out, bits * 2 + i, n + 1, mass * a, Chain::default(), greedy);
            }
            return;
        }
        let q = if bits.is_multiple_of(2) {
            [0.99, 0.01]
        } else {
            [0.24, 0.76]
        };
        for (word, &prob) in q.iter().enumerate() {
            let mut next = chain;
            next.push(prob).unwrap();
            let accept = (target[word] / prob).min(1.0);
            visit(
                out,
                bits * 2 + word,
                n + 1,
                mass * prob * accept,
                next,
                greedy,
            );
            if accept < 1.0 {
                // For two symbols all positive residual mass is on the other word.
                visit(
                    out,
                    bits * 2 + 1 - word,
                    n + 1,
                    mass * prob * (1.0 - accept),
                    Chain::default(),
                    greedy,
                );
            }
        }
    }
    for greedy in [false, true] {
        let mut out = [0.0; 128];
        visit(&mut out, 0, 0, 1.0, Chain::default(), greedy);
        for (bits, got) in out.into_iter().enumerate() {
            let mut want = 1.;
            let mut last = 0;
            for shift in (0..7).rev() {
                let word = (bits >> shift) & 1;
                let p = if greedy {
                    if last == 0 { 1.0 } else { 0.0 }
                } else if last == 0 {
                    0.76
                } else {
                    0.31
                };
                want *= if word == 0 { p } else { 1.0 - p };
                last = word;
            }
            assert!((want - got).abs() < 1e-12);
        }
    }
}
