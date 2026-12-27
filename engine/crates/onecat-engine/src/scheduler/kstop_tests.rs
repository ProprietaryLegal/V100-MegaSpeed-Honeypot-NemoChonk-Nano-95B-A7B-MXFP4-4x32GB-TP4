// SPDX-License-Identifier: LicenseRef-MITNC-1.0
use super::*;

#[test]
fn kstop_each_prefix_releases_all_reserved_states_and_keeps_only_accepted_kv() {
    let tok = dummy_tokenizer();
    for k in 1..=5 {
        for keep in 0..=k {
            for sampled in [false, true] {
                let kv = PagedKvPool::new(32, 4, true);
                let mut sched = ContinuousScheduler::new(kv, 8, 4, 32, 128, true, 5, 4, vec![127])
                    .with_model_family(ModelFamily::Mistral5)
                    .with_spec_dynamic(true)
                    .with_kstop(true)
                    .with_captured_spec_ks(vec![(1, vec![5, 4, 3, 2, 1])]);
                let (req, _rx) = make_req(1, vec![10, 11, 12], 32, None, 0);
                sched.enqueue(req);
                let Some(ScheduledWork::Standard(prompt)) = sched.schedule_next() else {
                    panic!("prefill")
                };
                sched.commit_step(&prompt, &[13], &tok);
                let before = sched.free_gdn_slots.len();
                let Some(ScheduledWork::MtpRound(mut mtp)) = sched.schedule_next() else {
                    panic!("draft")
                };
                assert_eq!(mtp.round.mtp_steps, 5);
                assert_eq!(mtp.round.verify_slot_mapping.len(), 6);
                // The dispatcher moves the KV mapping and MTP slots to the workers.
                let _kv = std::mem::take(&mut mtp.round.verify_slot_mapping);
                let _seq = std::mem::take(&mut mtp.round.mtp_seq_slots);
                let slots = mtp.round.out_state_slots.clone();
                let verify = &[21, 22, 23, 24, 25, 26][..k + 1];
                let mut drafts = verify[..k].to_vec();
                if keep < k {
                    drafts[keep] = 30;
                }
                assert!(sched.finish_drafting(&mut mtp, k, verify.len()));
                let counts = [keep as i32 + 1];
                let (_, sync, _) = sched.commit_mtp_round_fast_with_counts(
                    &mtp,
                    &drafts,
                    verify,
                    sampled.then_some(counts.as_slice()),
                    None,
                    Some(1),
                );
                let sync = sync.unwrap();
                assert_eq!(sync.mtp_steps, k as i32);
                assert_eq!(sync.sync_tokens.len(), k + 1);
                assert_eq!(sync.accept_indices, vec![keep as i32]);
                assert_eq!(sched.running[0].gdn_slot, slots[keep]);
                assert_eq!(sched.running[0].kv_len, 4 + keep);
                assert_eq!(sched.free_gdn_slots.len(), before);
                for (i, slot) in slots.iter().enumerate() {
                    assert_eq!(
                        sched.free_gdn_slots.iter().filter(|x| *x == slot).count(),
                        usize::from(i != keep)
                    );
                }
            }
        }
    }
}
