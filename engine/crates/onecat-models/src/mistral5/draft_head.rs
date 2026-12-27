// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Reduced-width ranking for the three greedy MTP proposals only. The
//! verifier and sampled draws never use these weights.
use std::{env, fs::File, io::Read, path::PathBuf};

use anyhow::{Context, Result, ensure};
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatLmHeadQpnDesc, OnecatStream, Session, comm,
    linear, lm_head, mem,
};
use onecat_plan::SM70ExecutionPlan;

use super::types::{Mistral5Rank, Mistral5Weights};

const HIDDEN: usize = 3072;
const WORDS: usize = 65536;
const ROWS: i32 = 12;

pub(super) struct DraftHead {
    pub(super) width: i32,
    pub(super) projection: DeviceBuffer,
    pub(super) codes: DeviceBuffer,
    pub(super) scales: DeviceBuffer,
    projected: DeviceBuffer,
}

fn upload(sess: &Session, data: &[u8], st: OnecatStream) -> Result<DeviceBuffer> {
    let buf = sess.alloc_buffer(data.len())?;
    mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&buf), data, st)?;
    mem::stream_sync(st)?;
    Ok(buf)
}

impl DraftHead {
    /// Load before live KV budgeting so the resident buffers are accounted for.
    pub(super) fn load(
        sess: &Session,
        weights: &Mistral5Weights,
        plan: &SM70ExecutionPlan,
        rank: usize,
        st: OnecatStream,
    ) -> Result<Option<Self>> {
        let Some(enabled) = env::var_os("ONECAT_M5_DRAFT_HEAD") else {
            return Ok(None);
        };
        if enabled == "0" {
            return Ok(None);
        }
        ensure!(enabled == "1", "ONECAT_M5_DRAFT_HEAD must be 0 or 1");
        ensure!(
            plan.live_rows.is_none(),
            "LIVE requires the unreduced draft scores"
        );
        ensure!(
            weights.mtp.is_some()
                && weights.lm_head_sharded
                && plan.tp_size == 4
                && weights.vocab_local == WORDS as i32
                && weights.vocab_offset == (rank * WORDS) as i32,
            "DRAFT_HEAD requires MTP and four 65536-word shards"
        );
        let fp = weights
            .lm_head_weight
            .as_fp16_ptr()
            .context("DRAFT_HEAD requires FP16 weights")?;
        let dir =
            env::var_os("ONECAT_M5_DRAFT_HEAD_DIR").context("set ONECAT_M5_DRAFT_HEAD_DIR")?;
        let path = PathBuf::from(dir).join(format!("rank{rank}.bin"));
        let mut file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        let mut header = [0u8; 16];
        file.read_exact(&mut header)?;
        let [magic, shard, width, hidden] = header
            .as_chunks::<4>()
            .0
            .try_into()
            .map(|words: [[u8; 4]; 4]| words.map(i32::from_le_bytes))?;
        ensure!(
            magic == 0x3144484d
                && shard == rank as i32
                && hidden == HIDDEN as i32
                && (128..=3072).contains(&width)
                && width % 128 == 0,
            "invalid DRAFT_HEAD shard header"
        );
        let bytes = width as usize * 2;
        let total = 16 + HIDDEN * 2 + (HIDDEN + WORDS) * bytes;
        ensure!(
            file.metadata()?.len() == total as u64,
            "wrong DRAFT_HEAD shard length"
        );
        let mut matrix = vec![0u8; HIDDEN * bytes];
        file.read_exact(&mut matrix)?;
        let mut expected = [0u8; HIDDEN * 2];
        let mut actual = [0u8; HIDDEN * 2];
        file.read_exact(&mut expected)?;
        mem::memcpy_d2h_slice_async(&mut actual, fp, st)?;
        mem::stream_sync(st)?;
        ensure!(
            actual == expected,
            "DRAFT_HEAD first row differs from loaded shard"
        );
        let projection = upload(sess, &matrix, st)?;
        let mut table = vec![0u8; WORDS * bytes];
        file.read_exact(&mut table)?;
        let tmp = upload(sess, &table, st)?;
        let codes = sess.alloc_buffer(WORDS * bytes / 4)?;
        let scales = sess.alloc_buffer(WORDS * bytes / 64)?;
        linear::int4_qpn4_quant_pack_fp16(
            DevicePtr::from_buf(&tmp),
            DeviceMutPtr::from_buf(&codes),
            DeviceMutPtr::from_buf(&scales),
            WORDS as i32,
            width,
            st,
        )?;
        mem::stream_sync(st)?;
        let projected = sess.alloc_buffer(ROWS as usize * bytes)?;
        tracing::info!(
            rank,
            width,
            "ONECAT_M5_DRAFT_HEAD=1 for greedy MTP proposals, and for sampled ones with ONECAT_M5_SAMPLED=1"
        );
        Ok(Some(Self {
            width,
            projection,
            codes,
            scales,
            projected,
        }))
    }
}

impl Mistral5Rank {
    pub(super) fn run_mtp_proposal_head(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        input: DevicePtr,
        rows: i32,
        output: DeviceMutPtr,
        st: OnecatStream,
    ) -> Result<()> {
        let Some(d) = self
            .draft_head
            .as_ref()
            .filter(|_| (1..=ROWS).contains(&rows))
        else {
            return self.run_mtp_lm_head_argmax(sess, comm, input, rows, output, st);
        };
        let h = &self.lm_head;
        let handle = h.p2p_ll_handle().context("DRAFT_HEAD needs NVLink TP4")?;
        let fp = h
            .weight
            .as_fp16_ptr()
            .context("missing DRAFT_HEAD finalist weights")?;
        let vals = DeviceMutPtr::from_buf(&h.d_local_max_vals);
        let ids = DeviceMutPtr::from_buf(&h.d_local_max_ids);
        lm_head::lm_head_m5_projected(
            &OnecatLmHeadQpnDesc {
                input: input.as_ptr(),
                codes: DevicePtr::from_buf(&d.codes).as_ptr(),
                scales_f16: DevicePtr::from_buf(&d.scales).as_ptr(),
                fp16_weight: fp.as_ptr(),
                out_vals: vals.as_typed_mut_ptr(),
                out_ids: ids.as_typed_mut_ptr(),
                m: rows,
                n: h.vocab_local,
                k: h.hidden_size,
                vocab_offset: h.vocab_offset,
                unpadded_vocab_size: h.unpadded_vocab_size,
                ..Default::default()
            },
            DevicePtr::from_buf(&d.projection),
            DeviceMutPtr::from_buf(&d.projected),
            d.width,
            st,
        )?;
        comm::p2p_ll_top1x(
            handle,
            vals.as_const(),
            ids.as_const(),
            output,
            DeviceMutPtr::null(),
            rows,
            st,
        )
    }
}
