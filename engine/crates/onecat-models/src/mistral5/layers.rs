// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk) 40-Block Wide-Residual + GDP + DSA +
// Clamped-ReLU2 Dense + Shortcut LatentMoE Backbone (pure safe Rust, zero unsafe, zero panic).

use std::ptr;

use anyhow::{Result, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatCommWideResDesc, OnecatDtype,
    OnecatGdpStepDesc, OnecatGemmFp16Desc, OnecatRmsNormDesc, OnecatStream, OnecatWideResDesc,
    Session,
};
use onecat_plan::config::GdpPrompt;

use crate::GraphCaptureDims;
use crate::blocks::{LayerCancelPacer, SplitSave, StepCancelContext, require_comm};

use super::dense::forward_dense_rows;
use super::dsa::DsaLayerArgs;
use super::m8_pack::{M8_PACKED_MAX_TOKENS, forward_m8_packed};
use super::moe::{deals_rows, own_rows, row_mix_enabled};
use super::packed_switches::slim_push;
use super::record::Recorder;
use super::types::{
    Mistral5BlockWeights, Mistral5DenseFfnWeights, Mistral5ExecView, Mistral5FfnWeights,
    Mistral5GdpWeights, Mistral5MixerWeights, WideResLogits, even_rows,
};

struct WideReadPair {
    r1: DevicePtr,
    nw1: DevicePtr,
    o1: DeviceMutPtr,
    r2: DevicePtr,
    nw2: DevicePtr,
    o2: DeviceMutPtr,
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn rms_norm_fp16(
    input: DevicePtr,
    weight: DevicePtr,
    output: DeviceMutPtr,
    num_tokens: i32,
    hidden_size: i32,
    eps: f32,
    stream: OnecatStream,
) -> Result<()> {
    let desc = OnecatRmsNormDesc {
        input: input.as_ptr(),
        weight: weight.as_ptr(),
        output: output.as_mut_ptr(),
        num_tokens,
        hidden_size,
        eps,
        gemma_style: false,
        ..Default::default()
    };
    ops_norm::rms_norm_fp16(&desc, stream)
}

static OWN_GEMM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

pub(super) fn init_prompt_gemm() {
    OWN_GEMM.get_or_init(|| {
        let on = std::env::var_os("ONECAT_M5_OWN_GEMM").is_some_and(|v| v == "1");
        if on {
            tracing::info!("ONECAT_M5_OWN_GEMM=1 enabled for 4096x512x3072 FP32 prompt router");
        }
        on
    });
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn gemm_fp16_beta(
    sess: &Session,
    a: DevicePtr,
    b: DevicePtr,
    c: DeviceMutPtr,
    m: i32,
    n: i32,
    k: i32,
    beta: f32,
    out_fp32: bool,
    stream: OnecatStream,
) -> Result<()> {
    let desc = OnecatGemmFp16Desc {
        a: a.as_ptr(),
        b: b.as_ptr(),
        c: c.as_mut_ptr(),
        m,
        n,
        k,
        alpha: 1.0,
        beta,
        out_fp32,
        accumulate_fp32: true,
        ..Default::default()
    };
    if out_fp32 && (m, n, k) == (4096, 512, 3072) && beta == 0.0 && OWN_GEMM.get() == Some(&true) {
        return ops_linear::gemm_fp16_prompt_router(sess, &desc, stream);
    }
    ops_linear::gemm_fp16(sess, &desc, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn gemm_fp16(
    sess: &Session,
    a: DevicePtr,
    b: DevicePtr,
    c: DeviceMutPtr,
    m: i32,
    n: i32,
    k: i32,
    out_fp32: bool,
    stream: OnecatStream,
) -> Result<()> {
    gemm_fp16_beta(sess, a, b, c, m, n, k, 0.0, out_fp32, stream)
}

#[inline]
pub(super) fn all_reduce_fp16(
    tp_size: usize,
    comm: Option<&Comm>,
    buf: DeviceMutPtr,
    elems: usize,
    label: &str,
    stream: OnecatStream,
) -> Result<()> {
    if tp_size > 1 {
        let c = require_comm(comm, label)?;
        ops_comm::all_reduce(
            c,
            buf.as_const(),
            buf,
            elems,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )?;
    }
    Ok(())
}

impl Mistral5ExecView<'_> {
    #[inline]
    fn block_pre_read(&self, block: &Mistral5BlockWeights) -> WideReadPair {
        let (r2, nw2, o2) = match &block.ffn {
            Mistral5FfnWeights::LatentMoE(moe) if !moe.shortcut_read_logit.is_null() => (
                moe.shortcut_read_logit,
                moe.shortcut_norm,
                DeviceMutPtr::from_buf(&self.scratch.d_norm2),
            ),
            _ => (DevicePtr::null(), DevicePtr::null(), DeviceMutPtr::null()),
        };
        WideReadPair {
            r1: block.attn_conn.read,
            nw1: block.attn_norm,
            o1: DeviceMutPtr::from_buf(&self.scratch.d_norm1),
            r2,
            nw2,
            o2,
        }
    }

    #[inline]
    fn single_read(r1: DevicePtr, nw1: DevicePtr, o1: DeviceMutPtr) -> WideReadPair {
        WideReadPair {
            r1,
            nw1,
            o1,
            r2: DevicePtr::null(),
            nw2: DevicePtr::null(),
            o2: DeviceMutPtr::null(),
        }
    }

    /// Launches fused Wide-Residual write (optional) + 1-or-2 stream read + RMSNorm,
    /// with a single-stream fallback when synthetic configs omit wide-res logits.
    fn wide_res_step(
        &self,
        write_conn: Option<WideResLogits>,
        update: DevicePtr,
        reads: &WideReadPair,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let (h, eps, d_st) = (sh.ctx.hidden_size, sh.ctx.rms_eps, &self.scratch.d_streams);
        if sh.wide_streams <= 1
            && (write_conn.is_some_and(|c| c.write.is_null()) || reads.r1.is_null())
        {
            let st_p = DevicePtr::from_buf(d_st);
            if write_conn.is_some() && !update.is_null() {
                let n = (num_tokens as i64) * (h as i64);
                ops_norm::add_fp16(st_p, update, DeviceMutPtr::from_buf(d_st), n, stream)?;
            }
            if !reads.nw1.is_null() && !reads.o1.is_null() {
                rms_norm_fp16(st_p, reads.nw1, reads.o1, num_tokens, h, eps, stream)?;
            }
            if !reads.nw2.is_null() && !reads.o2.is_null() {
                rms_norm_fp16(st_p, reads.nw2, reads.o2, num_tokens, h, eps, stream)?;
            }
            return Ok(());
        }
        let (st_out, upd_p, wl, rl) = match write_conn {
            Some(c) => (
                d_st.as_mut_ptr(),
                update.as_ptr(),
                c.write.as_typed_ptr::<f32>(),
                c.retention.as_typed_ptr::<f32>(),
            ),
            None => (ptr::null_mut(), ptr::null(), ptr::null(), ptr::null()),
        };
        let desc = OnecatWideResDesc {
            streams_in: d_st.as_ptr(),
            streams_out: st_out,
            update: upd_p,
            extra_update: ptr::null(),
            write_logit: wl,
            retention_logit: rl,
            read_logit1: reads.r1.as_typed_ptr::<f32>(),
            norm_weight1: reads.nw1.as_ptr(),
            out1: reads.o1.as_mut_ptr(),
            read_logit2: reads.r2.as_typed_ptr::<f32>(),
            norm_weight2: reads.nw2.as_ptr(),
            out2: reads.o2.as_mut_ptr(),
            num_tokens,
            num_streams: sh.wide_streams,
            hidden_size: h,
            max_forget: sh.wide_max_forget,
            eps1: eps,
            eps2: eps,
        };
        ops_norm::wide_res_write_read_rmsnorm_fp16(&desc, stream)
    }

    /// The residual step between a mixer and a feed-forward layer that both go by rows: the update is complete in this rank's own
    /// rows and only those rows of `reads` are wanted, so nothing crosses the links.
    fn wide_res_own_step(
        &self,
        write_conn: WideResLogits,
        update: DevicePtr,
        reads: &WideReadPair,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let h = sh.ctx.hidden_size;
        let (first, own, _) = own_rows(num_tokens, sh.ctx.tp_size, sh.ctx.rank);
        ensure!(
            own > 0 && reads.r2.is_null(),
            "own-row residual step: {own} rows"
        );
        let at = first as usize * h as usize * 2;
        let streams =
            DeviceMutPtr::from_buf(&self.scratch.d_streams).byte_add(at * sh.wide_streams as usize);
        let desc = OnecatWideResDesc {
            streams_in: streams.as_const().as_ptr(),
            streams_out: streams.as_mut_ptr(),
            update: update.byte_add(at).as_ptr(),
            extra_update: ptr::null(),
            write_logit: write_conn.write.as_typed_ptr::<f32>(),
            retention_logit: write_conn.retention.as_typed_ptr::<f32>(),
            read_logit1: reads.r1.as_typed_ptr::<f32>(),
            norm_weight1: reads.nw1.as_ptr(),
            out1: reads.o1.byte_add(at).as_mut_ptr(),
            read_logit2: ptr::null(),
            norm_weight2: ptr::null(),
            out2: ptr::null_mut(),
            num_tokens: own,
            num_streams: sh.wide_streams,
            hidden_size: h,
            max_forget: sh.wide_max_forget,
            eps1: sh.ctx.rms_eps,
            eps2: sh.ctx.rms_eps,
        };
        ops_norm::wide_res_write_read_rmsnorm_fp16(&desc, stream)
    }

    /// Fuses TP2/TP4 NVLink AllReduce directly into Wide Residual write+read+RMSNorm:
    /// - `fuse_ar_decode` (`M <= 64`): 1-stage sentinel-push AllReduce + Wide-Res + RMSNorm
    /// - `rows`: `ops_comm::ROWS_*` flags, what a prompt exchange may leave out
    /// - `fuse_ar_prefill` (`M > 64`, rounded up to `M % TP == 0`): sequence-parallel RS + 1/TP Wide-Res + RMSNorm + AG
    #[allow(clippy::too_many_arguments)]
    fn wide_res_ar_step(
        &self,
        comm: Option<&Comm>,
        write_conn: WideResLogits,
        update: DevicePtr,
        reads: &WideReadPair,
        num_tokens: i32,
        fuse_ar_decode: bool,
        fuse_ar_prefill: bool,
        rows: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        ensure!(
            rows == 0 || (fuse_ar_prefill && comm.is_some()),
            "row flags {rows} outside a prompt exchange"
        );
        if (fuse_ar_decode || fuse_ar_prefill)
            && let Some(c) = comm
        {
            let sh = self.shared;
            let (h, eps, d_st) = (sh.ctx.hidden_size, sh.ctx.rms_eps, &self.scratch.d_streams);
            let desc = OnecatCommWideResDesc {
                streams_in: d_st.as_ptr(),
                streams_out: d_st.as_mut_ptr(),
                update_partial: update.as_ptr(),
                write_logit: write_conn.write.as_typed_ptr::<f32>(),
                retention_logit: write_conn.retention.as_typed_ptr::<f32>(),
                read_logit1: reads.r1.as_typed_ptr::<f32>(),
                norm_weight1: reads.nw1.as_ptr(),
                out1: reads.o1.as_mut_ptr(),
                read_logit2: reads.r2.as_typed_ptr::<f32>(),
                norm_weight2: reads.nw2.as_ptr(),
                out2: reads.o2.as_mut_ptr(),
                num_tokens: if fuse_ar_prefill {
                    even_rows(num_tokens, sh.ctx.tp_size)
                } else {
                    num_tokens
                },
                num_streams: sh.wide_streams,
                hidden_size: h,
                max_forget: sh.wide_max_forget,
                eps1: eps,
                eps2: eps,
            };
            if fuse_ar_prefill {
                return ops_comm::prefill_wide_res_fp16(c, &desc, rows, sh.wide_direct, stream);
            }
            if slim_push() {
                return ops_comm::push_1stage_wide_res_rmsnorm_fp16_slim(c, &desc, stream);
            }
            return ops_comm::push_1stage_wide_res_rmsnorm_fp16(c, &desc, stream);
        }
        self.wide_res_step(Some(write_conn), update, reads, num_tokens, stream)
    }

    /// Runs the 40-block Mistral 5 backbone and writes final normalized hidden states
    /// `[dims.num_tokens, hidden_size]` FP16 into `self.scratch.d_hidden`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_backbone(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        out_state_slots: Option<DevicePtr>,
        vision: Option<&mut super::vision::Mistral5VisionState>,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let (num_seqs, num_tokens) = (dims.num_seqs, dims.num_tokens);
        if num_seqs <= 0 || num_tokens <= 0 {
            return Ok(true);
        }
        let sh = self.shared;
        let (h, num_blocks, sc) = (sh.ctx.hidden_size, sh.weights.blocks.len(), self.scratch);
        let d_hid_p = DevicePtr::from_buf(&sc.d_hidden);
        let d_hid_m = DeviceMutPtr::from_buf(&sc.d_hidden);
        sh.weights.embed.lookup_with_scratch(
            comm,
            DevicePtr::from_buf(&self.step_io.d_token_ids),
            d_hid_m,
            self.d_embed_local_ids,
            num_tokens,
            stream,
        )?;
        if let Some(vis) = vision {
            vis.encode_and_scatter_if_pending(sess, comm, d_hid_m, num_tokens, stream)?;
        }
        ops_norm::wide_res_init_fp16(
            d_hid_p,
            DeviceMutPtr::from_buf(&sc.d_streams),
            num_tokens,
            sh.wide_streams,
            h,
            stream,
        )?;
        if num_blocks == 0 {
            rms_norm_fp16(
                d_hid_p,
                sh.weights.final_norm,
                d_hid_m,
                num_tokens,
                h,
                sh.ctx.rms_eps,
                stream,
            )?;
            return Ok(true);
        }

        let init_reads = self.block_pre_read(&sh.weights.blocks[0]);
        self.wide_res_step(None, DevicePtr::null(), &init_reads, num_tokens, stream)?;
        let wide_res_comm_ok = (sh.ctx.tp_size == 2 || sh.ctx.tp_size == 4)
            && sh.wide_streams == 3
            && comm.is_some_and(|c| c.has_nvlink_p2p())
            && (h & 7) == 0
            && h <= 6144;
        let fuse_ar_decode = self.allow_fused_1stage_ar && wide_res_comm_ok && num_tokens <= 64;
        // The fused prompt AllReduce takes rows in equal shares: up to `tp_size - 1` stale rows
        // behind the last token go with them, and nothing reads those.
        let ar_tokens = even_rows(num_tokens, sh.ctx.tp_size);
        let fuse_ar_prefill = wide_res_comm_ok
            && num_tokens > 64
            && ar_tokens as usize * h as usize * 2 <= sc.d_hidden.len();
        let fuse_ar = fuse_ar_decode || fuse_ar_prefill;
        let mut mode_a_compacted = false;
        // A step with a cancel context is a prompt chunk outside a graph: the only kind that can be recorded.
        let rec = if cancel.is_some() {
            Recorder::begin(sh.ctx.rank, num_tokens)?
        } else {
            Recorder::OFF
        };
        let row = h as usize * 2;
        let mut pacer = LayerCancelPacer::new(cancel, num_tokens);

        // Experts by rows (`ONECAT_M5_ROW_FFN`).
        let by_rows = |b: usize| {
            fuse_ar_prefill
                .then(|| sh.weights.blocks.get(b))
                .flatten()
                .and_then(|block| self.moe_by_rows(&block.ffn, num_tokens))
        };
        // Mixer outputs and dense layers by rows too (`ONECAT_M5_ROW_MIX`).
        let mix_rows =
            fuse_ar_prefill && row_mix_enabled() && sh.ctx.tp_size == 4 && deals_rows(num_tokens);
        for b_idx in 0..num_blocks {
            if pacer.before_layer(b_idx)? {
                return Ok(false);
            }
            let block = &sh.weights.blocks[b_idx];
            let mixer_own = mix_rows
                && match &block.mixer {
                    Mistral5MixerWeights::Gdp(gdp) => gdp.o_whole.get().is_some(),
                    Mistral5MixerWeights::Dsa(dsa) => dsa.o_whole.get().is_some(),
                };
            rec.save(b_idx, "mix_in", &sc.d_norm1, row, stream)?;
            if b_idx == 0 {
                let streams_row = row * sh.wide_streams as usize;
                rec.save(b_idx, "streams", &sc.d_streams, streams_row, stream)?;
            }
            if matches!(block.ffn, Mistral5FfnWeights::LatentMoE(_)) {
                rec.save(b_idx, "moe_in", &sc.d_norm2, row, stream)?;
            }
            let mut mixer = |stream: OnecatStream| -> Result<()> {
                match &block.mixer {
                    Mistral5MixerWeights::Gdp(gdp) => {
                        let li = block.spec.gdp_layer_idx.ok_or_else(|| {
                            anyhow::anyhow!("block {b_idx} GDP missing gdp_layer_idx")
                        })?;
                        self.forward_gdp_mixer(
                            sess,
                            comm,
                            gdp,
                            li,
                            num_seqs,
                            num_tokens,
                            out_state_slots,
                            fuse_ar,
                            mixer_own,
                            stream,
                        )?;
                    }
                    Mistral5MixerWeights::Dsa(dsa) => {
                        let li = block.spec.dsa_layer_idx.ok_or_else(|| {
                            anyhow::anyhow!("block {b_idx} DSA missing dsa_layer_idx")
                        })?;
                        let kv_layer = sh
                            .dsa_kv
                            .layers
                            .get(li)
                            .ok_or_else(|| anyhow::anyhow!("DSA layer {li} out of bounds"))?;
                        let dsa_args = DsaLayerArgs {
                            dsa,
                            kv_layer,
                            cache: super::dsa::DsaCache::Trunk(sh.dsa_kv.kv_codec),
                            normed_attn: DevicePtr::from_buf(&sc.d_norm1),
                            block_table: DevicePtr::from_buf(&self.step_io.d_block_table),
                            token_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq),
                            positions: DevicePtr::from_buf(&self.step_io.d_positions),
                            seq_lens: DevicePtr::from_buf(&self.step_io.d_seq_lens),
                            out_attn: DeviceMutPtr::from_buf(&sc.d_update),
                            num_seqs,
                            num_tokens,
                            max_q_len: dims.max_q_len,
                            max_kv_len: dims.max_kv_len,
                            max_blocks_per_seq: dims.max_blocks_per_seq,
                            out_by_rows: mixer_own,
                            defer_output_ar: fuse_ar,
                        };
                        self.forward_dsa_layer(
                            sess,
                            comm,
                            &dsa_args,
                            &mut mode_a_compacted,
                            stream,
                        )?;
                        let picks_row = sh.dsa_topk as usize * 4;
                        rec.save(b_idx, "picks", &sc.d_idx_topk, picks_row, stream)?;
                    }
                }
                rec.save(b_idx, "mix_part", &sc.d_update, row, stream)
            };

            let next_reads = if b_idx + 1 < num_blocks {
                self.block_pre_read(&sh.weights.blocks[b_idx + 1])
            } else {
                Self::single_read(
                    sh.weights.wide_readout_logit,
                    sh.weights.final_norm,
                    d_hid_m,
                )
            };
            let upd = DevicePtr::from_buf(&sc.d_update);
            let mine = by_rows(b_idx);
            let dense_whole = match &block.ffn {
                Mistral5FfnWeights::Dense(dense) if mix_rows => dense.whole.get(),
                _ => None,
            };
            let ffn_own = mine.is_some() || dense_whole.is_some();
            let mixer_flag = if mixer_own {
                ops_comm::ROWS_UPDATE_OWN
            } else {
                0
            };
            let shortcut_own = if by_rows(b_idx + 1).is_some() && !next_reads.r2.is_null() {
                ops_comm::ROWS_OUT2_OWN
            } else {
                0
            };
            if matches!(block.ffn, Mistral5FfnWeights::None) {
                mixer(stream)?;
                self.wide_res_ar_step(
                    comm,
                    block.attn_conn,
                    upd,
                    &next_reads,
                    num_tokens,
                    fuse_ar_decode,
                    fuse_ar_prefill,
                    shortcut_own | mixer_flag,
                    stream,
                )?;
            } else {
                let ffn_conn = block
                    .ffn_conn
                    .ok_or_else(|| anyhow::anyhow!("block {b_idx} FFN missing ffn_conn"))?;
                let ffn_r = Self::single_read(
                    ffn_conn.read,
                    block.ffn_norm,
                    DeviceMutPtr::from_buf(&sc.d_norm1),
                );
                let mut mixer_and_read = |stream: OnecatStream| -> Result<()> {
                    mixer(stream)?;
                    if mixer_own && ffn_own {
                        return self.wide_res_own_step(
                            block.attn_conn,
                            upd,
                            &ffn_r,
                            num_tokens,
                            stream,
                        );
                    }
                    self.wide_res_ar_step(
                        comm,
                        block.attn_conn,
                        upd,
                        &ffn_r,
                        num_tokens,
                        fuse_ar_decode,
                        fuse_ar_prefill,
                        mixer_flag | if ffn_own { ops_comm::ROWS_OUT1_OWN } else { 0 },
                        stream,
                    )
                };
                if fuse_ar_decode
                    && sc.beside.is_some()
                    && stream == sess.compute_stream()
                    && let Some(job) = self.beside_job(block, comm, num_tokens)
                {
                    self.forward_beside(job, || mixer_and_read(stream), stream)?;
                } else if let (Some(beside), Some(rows), Some(c)) = (&sc.row_beside, mine, comm)
                    && mixer_own
                    && !rows.0.shortcut_read_logit.is_null()
                {
                    self.forward_beside_rows(
                        sess,
                        c,
                        beside,
                        rows,
                        mixer_and_read,
                        num_tokens,
                        stream,
                    )?;
                } else {
                    mixer_and_read(stream)?;
                    rec.save(b_idx, "ffn_in", &sc.d_norm1, row, stream)?;
                    match &block.ffn {
                        Mistral5FfnWeights::Dense(dense) => {
                            if let Some(whole) = dense_whole {
                                self.forward_dense_rows(sess, whole, num_tokens, stream)?;
                            } else {
                                self.forward_dense_ffn(
                                    sess, comm, dense, num_tokens, fuse_ar, stream,
                                )?;
                            }
                        }
                        Mistral5FfnWeights::LatentMoE(moe) => {
                            let sc_in = if moe.shortcut_read_logit.is_null() {
                                DevicePtr::from_buf(&sc.d_norm1)
                            } else {
                                DevicePtr::from_buf(&sc.d_norm2)
                            };
                            if let (Some(rows), Some(c)) = (mine, comm) {
                                let input = DevicePtr::from_buf(&sc.d_norm1);
                                let out = DeviceMutPtr::from_buf(&sc.d_update);
                                self.forward_moe_rows(
                                    sess, c, rows, input, sc_in, out, num_tokens, stream,
                                )?;
                            } else {
                                self.forward_latent_moe(
                                    sess,
                                    comm,
                                    moe,
                                    DevicePtr::from_buf(&sc.d_norm1),
                                    sc_in,
                                    DeviceMutPtr::from_buf(&sc.d_update),
                                    num_tokens,
                                    fuse_ar,
                                    stream,
                                )?;
                            }
                            let (k4, lat) = (sh.top_k as usize * 4, sh.moe_latent_dim as usize * 2);
                            rec.save(b_idx, "latent_in", &sc.d_latent_full, lat, stream)?;
                            rec.save(b_idx, "top_ids", &sc.d_topk_ids, k4, stream)?;
                            rec.save(b_idx, "top_weights", &sc.d_topk_weights, k4, stream)?;
                            rec.save(b_idx, "latent_out", &sc.d_moe_out, lat, stream)?;
                        }
                        Mistral5FfnWeights::None => {}
                    }
                    rec.save(b_idx, "ffn_part", &sc.d_update, row, stream)?;
                }
                self.wide_res_ar_step(
                    comm,
                    ffn_conn,
                    upd,
                    &next_reads,
                    num_tokens,
                    fuse_ar_decode,
                    fuse_ar_prefill,
                    shortcut_own
                        | if ffn_own {
                            ops_comm::ROWS_UPDATE_OWN
                        } else {
                            0
                        },
                    stream,
                )?;
            }
            pacer.after_layer(b_idx, stream)?;
        }
        Ok(!pacer.check_before_head(num_blocks))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_gdp_mixer(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        gdp: &Mistral5GdpWeights,
        gdp_layer_idx: usize,
        num_seqs: i32,
        num_tokens: i32,
        out_state_slots: Option<DevicePtr>,
        defer_output_ar: bool,
        out_by_rows: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let state = sh
            .gdn_pool
            .layers
            .get(gdp_layer_idx)
            .ok_or_else(|| anyhow::anyhow!("GDP layer {gdp_layer_idx} out of bounds"))?;
        let (sc, h, conv_dim) = (self.scratch, sh.ctx.hidden_size, sh.gdp_conv_dim_local);
        let out_dim = sh.local_v_heads * sh.gdp_v_dim;
        let qkv_gate_dim = conv_dim + out_dim;
        let db_dim = sh.local_v_heads * (1 + sh.gdp_rank);
        let fused_stride = ((qkv_gate_dim + db_dim) as usize).next_multiple_of(32) as i32;
        let norm1 = DevicePtr::from_buf(&sc.d_norm1);

        if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
            && let Some(ref m8) = gdp.wqkv_gate_m8
        {
            forward_m8_packed(
                m8,
                norm1,
                DeviceMutPtr::from_buf(&sc.d_qkv_gate),
                num_tokens,
                stream,
            )?;
        } else {
            gemm_fp16(
                sess,
                norm1,
                DevicePtr::from_buf(&gdp.wqkv_gate),
                DeviceMutPtr::from_buf(&sc.d_qkv_gate),
                num_tokens,
                fused_stride,
                h,
                false,
                stream,
            )?;
        }

        // The step over `rows` tokens from `first` on, whose query starts are at `starts`.
        let qkv = |first: i32, col: i32| {
            let off = (first * fused_stride + col) as usize * 2;
            DevicePtr::from_buf_offset(&sc.d_qkv_gate, off).as_ptr()
        };
        let from = |buf: &DeviceBuffer, first: i32, stride: i32| {
            DeviceMutPtr::from_buf_offset(buf, (first * stride) as usize * 2).as_mut_ptr()
        };
        let step = |first: i32, rows: i32, starts: DevicePtr| OnecatGdpStepDesc {
            qkv_raw: qkv(first, 0),
            gate_z: qkv(first, conv_dim),
            decay_raw: qkv(first, qkv_gate_dim),
            beta_raw: qkv(first, qkv_gate_dim + sh.local_v_heads),
            conv_weight: gdp.conv1d_weight.as_ptr(),
            conv_bias: gdp.conv1d_bias.as_ptr(),
            a_log: gdp.a_log.as_ptr(),
            dt_bias: gdp.dt_bias.as_ptr(),
            o_norm_weight: gdp.o_norm.as_ptr(),
            conv_state: state.conv_state.as_mut_ptr(),
            ssm_state: state.ssm_state.as_mut_ptr(),
            state_slots: DevicePtr::from_buf(self.d_gdn_state_slots).as_typed_ptr::<i32>(),
            out_state_slots: DevicePtr::from_opt(out_state_slots).as_typed_ptr::<i32>(),
            query_start_loc: starts.as_typed_ptr::<i32>(),
            qkv_conv_scratch: from(&sc.d_conv_scratch, first, conv_dim),
            o_f32_scratch: DeviceMutPtr::from_buf(&sc.d_o_f32).as_typed_mut_ptr::<f32>(),
            output: from(&sc.d_gdp_out, first, out_dim),
            num_seqs,
            num_tokens: rows,
            num_k_heads: sh.local_k_heads,
            num_v_heads: sh.local_v_heads,
            k_head_dim: sh.gdp_k_dim,
            v_head_dim: sh.gdp_v_dim,
            householder_rank: sh.gdp_rank,
            conv_kernel: sh.gdp_conv_kernel,
            qkv_row_stride: fused_stride,
            z_row_stride: fused_stride,
            decay_row_stride: fused_stride,
            beta_row_stride: fused_stride,
            out_row_stride: out_dim,
            rms_eps: sh.ctx.rms_eps,
            qk_l2_eps: 1e-6,
            decay_lower_bound: 0.0,
            dt_bias_fp32: true,
            norm_before_gate: false,
            per_channel_norm_weight: true,
        };
        SplitSave::run(
            self.split.as_ref(),
            num_tokens,
            DevicePtr::from_buf(&self.step_io.d_query_start_loc),
            |first, rows, starts| {
                let mut desc = step(first, rows, starts);
                let snapshots = out_state_slots.is_some();
                // One live token or one to three verification groups. Other
                // shapes and prefill continue to use the original scratch.
                if let Some(done) = &sc.d_gdp_done
                    && matches!(
                        (rows, num_seqs, snapshots),
                        (1, 1, false) | (2..=4, 1, true) | (8, 2, true) | (12, 3, true)
                    )
                {
                    desc.qkv_conv_scratch = done.as_mut_ptr();
                    return ops_ssm::gdp_forward_single(sess, &desc, stream);
                }
                match sh.gdp_prompt.for_step(rows, num_seqs, snapshots) {
                    GdpPrompt::Recur => ops_ssm::gdp_forward_recur(sess, &desc, stream),
                    GdpPrompt::Gdpp => ops_ssm::gdp_forward_prompt(sess, &desc, stream),
                    GdpPrompt::Standard => ops_ssm::gdp_forward(sess, &desc, stream),
                }
            },
            |s| {
                let (src, dst) = s.physical;
                sh.gdn_pool.copy_layer_slot(gdp_layer_idx, src, dst, stream)
            },
        )?;

        if out_by_rows && let (Some(whole), Some(c)) = (gdp.o_whole.get(), comm) {
            return self.project_out_by_rows(
                sess,
                c,
                DevicePtr::from_buf(&sc.d_gdp_out),
                out_dim,
                whole,
                DeviceMutPtr::from_buf(&sc.d_update),
                num_tokens,
                stream,
            );
        }
        if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
            && let Some(ref m8) = gdp.o_proj_m8
        {
            forward_m8_packed(
                m8,
                DevicePtr::from_buf(&sc.d_gdp_out),
                DeviceMutPtr::from_buf(&sc.d_update),
                num_tokens,
                stream,
            )?;
        } else {
            let (ws, ws_b) = (sc.d_workspace.as_mut_ptr(), sc.d_workspace.len());
            gdp.o_proj.forward(
                sess,
                sc.d_gdp_out.as_ptr(),
                sc.d_update.as_mut_ptr(),
                num_tokens,
                ws,
                ws_b,
                stream,
            )?;
        }
        if !defer_output_ar {
            all_reduce_fp16(
                sh.ctx.tp_size,
                comm,
                DeviceMutPtr::from_buf(&sc.d_update),
                (num_tokens as usize) * (h as usize),
                "Mistral5 GDP o_proj AllReduce",
                stream,
            )?;
        }
        Ok(())
    }

    fn forward_dense_ffn(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        dense: &Mistral5DenseFfnWeights,
        num_tokens: i32,
        defer_output_ar: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let (sh, sc) = (self.shared, self.scratch);
        let (ws, ws_b) = (sc.d_workspace.as_mut_ptr(), sc.d_workspace.len());
        if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
            && let Some(ref m8) = dense.w1_m8
        {
            forward_dense_rows(
                sess,
                m8,
                DevicePtr::from_buf(&sc.d_norm1),
                DeviceMutPtr::from_buf(&sc.d_ffn_inter),
                num_tokens,
                Some(sh.moe_clamp_limit),
                stream,
            )?;
        } else {
            dense.w1.forward(
                sess,
                sc.d_norm1.as_ptr(),
                sc.d_ffn_inter.as_mut_ptr(),
                num_tokens,
                ws,
                ws_b,
                stream,
            )?;
            ops_norm::clamped_relu2_fp16(
                DevicePtr::from_buf(&sc.d_ffn_inter),
                DeviceMutPtr::from_buf(&sc.d_ffn_inter),
                (num_tokens as i64) * (sh.dense_inter_local as i64),
                sh.moe_clamp_limit,
                stream,
            )?;
        }
        if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
            && let Some(ref m8) = dense.w2_m8
        {
            forward_dense_rows(
                sess,
                m8,
                DevicePtr::from_buf(&sc.d_ffn_inter),
                DeviceMutPtr::from_buf(&sc.d_update),
                num_tokens,
                None,
                stream,
            )?;
        } else {
            dense.w2.forward(
                sess,
                sc.d_ffn_inter.as_ptr(),
                sc.d_update.as_mut_ptr(),
                num_tokens,
                ws,
                ws_b,
                stream,
            )?;
        }
        if !defer_output_ar {
            all_reduce_fp16(
                sh.ctx.tp_size,
                comm,
                DeviceMutPtr::from_buf(&sc.d_update),
                (num_tokens as usize) * (sh.ctx.hidden_size as usize),
                "Mistral5 Dense FFN AllReduce",
                stream,
            )?;
        }
        Ok(())
    }
}
