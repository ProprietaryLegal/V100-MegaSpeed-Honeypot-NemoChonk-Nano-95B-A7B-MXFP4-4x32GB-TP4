// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Mistral 5 (NemoChonk) Shortcut LatentMoE (512E MXFP4/NVFP4 + Clamped-ReLU2
// Shared Expert + Single-AllReduce Epilogue). Pure safe Rust (zero unsafe, zero panic).

use std::ptr;

use anyhow::{Result, bail, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatCommRmsNormDesc, OnecatDtype,
    OnecatMoeSigmoidTopkDesc, OnecatSliceCopyDesc, OnecatStream, Session,
};

use crate::LinearWeight;
use crate::blocks::require_comm;

use super::layers::{all_reduce_fp16, gemm_fp16, gemm_fp16_beta, rms_norm_fp16};
use super::m8_pack::{
    M8_PACKED_MAX_TOKENS, forward_m8_packed, forward_m8_packed_beta_strided,
    forward_m8_packed_fp32, forward_m8_packed_relu2, forward_m8_packed_split_dual_a_relu2,
    forward_m8_packed_split_fp32_mask,
};
use super::row_beside::RowBeside;
use super::types::{
    Mistral5ExecView, Mistral5FfnWeights, Mistral5LatentMoEWeights, RowFfnWeights, even_rows,
};

pub(super) use super::routed::{
    can_fuse_route_sum_ar, can_fuse_router_plan, moe_normed_scratch_bytes,
};

/// `ONECAT_M5_OWN_COLS=1`: the latent sum of a prompt chunk is sent to each rank as its own quarter of the
/// columns, straight into the input of its up-projection, instead of whole and then cut. Read once.
fn own_cols_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("ONECAT_M5_OWN_COLS").is_some_and(|v| v == "1");
        if on {
            tracing::info!("ONECAT_M5_OWN_COLS=1: prompt latents are exchanged by column quarters");
        }
        on
    })
}

/// `ONECAT_M5_SPLIT_ROWS=1`: each of four ranks computes the router scores, the choice of experts and the latent input for a
/// quarter of the ROWS of a prompt chunk and sends them to the others, instead of all four computing every row. Read once.
fn split_rows_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("ONECAT_M5_SPLIT_ROWS").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "ONECAT_M5_SPLIT_ROWS=1: prompt rows are routed and projected down in quarters"
            );
        }
        on
    })
}

/// `ONECAT_M5_ROW_FFN=1`: as `ONECAT_M5_SPLIT_ROWS`, and each rank also runs the shared expert and the up-projection on its own rows
/// with whole matrices. Then the exchange before the experts gathers nothing and the one after them reduces nothing. Read once.
pub(super) fn row_ffn_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("ONECAT_M5_ROW_FFN").is_some_and(|v| v == "1");
        if on {
            tracing::info!("ONECAT_M5_ROW_FFN=1: experts of a prompt chunk are entered and left by row quarters");
        }
        on
    })
}

/// `ONECAT_M5_ROW_MIX=1` (needs `ONECAT_M5_ROW_FFN=1`): the output projections of the mixers and the dense layers of a prompt chunk run
/// on this rank's own rows with whole matrices too, so the residual streams are written without any sum over the ranks. Read once.
pub(super) fn row_mix_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = row_ffn_enabled() && std::env::var_os("ONECAT_M5_ROW_MIX").is_some_and(|v| v == "1");
        if on {
            tracing::info!("ONECAT_M5_ROW_MIX=1: mixers and dense layers of a prompt chunk are left by row quarters");
        }
        on
    })
}

/// First row and number of rows of `rank` when `num_tokens` rows are dealt out in equal shares; the last share may be shorter.
pub(super) fn own_rows(num_tokens: i32, tp: usize, rank: usize) -> (i32, i32, i32) {
    let share = even_rows(num_tokens, tp) / tp as i32;
    let first = share * rank as i32;
    (first, (num_tokens - first).clamp(0, share), share)
}

/// Fewest rows for which the split is taken: below, the exchange costs more than the multiply saves.
const SPLIT_ROWS_MIN: i32 = 256;
/// Most rows a chunk may have for it: the exchanges of whole rows stage them in 16 MiB (attention heads fit up to 10,920 rows).
const SPLIT_ROWS_MAX: i32 = 8192;

/// Whether a chunk of `num_tokens` rows may be dealt out by rows. Every rank must answer alike, or their exchanges differ: so
/// only the row count and process-wide switches count here. The recorder keeps whole outputs, so nothing is dealt out with it.
pub(super) fn deals_rows(num_tokens: i32) -> bool {
    (SPLIT_ROWS_MIN..=SPLIT_ROWS_MAX).contains(&num_tokens) && !super::record::Recorder::enabled()
}

impl Mistral5ExecView<'_> {
    /// Router scores, expert choice and latent input of a prompt chunk, a quarter of the rows on each rank, then gathered.
    /// The gather writes whole shares, so the buffers must hold `even_rows(num_tokens)` rows; the caller checks that.
    fn route_and_down_by_rows(
        &self,
        sess: &Session,
        comm: &Comm,
        (moe, down): (&Mistral5LatentMoEWeights, DevicePtr),
        input: DevicePtr,
        r_desc: &mut OnecatMoeSigmoidTopkDesc,
        stream: OnecatStream,
    ) -> Result<()> {
        let (sh, sc) = (self.shared, self.scratch);
        let (h, k, lat) = (sh.ctx.hidden_size, sh.top_k as usize, sh.moe_latent_dim);
        let (first, own, share) = own_rows(r_desc.num_tokens, sh.ctx.tp_size, sh.ctx.rank);
        let first = first as usize;
        let ids = DeviceMutPtr::from_buf(&sc.d_topk_ids).byte_add(first * k * 4);
        let weights = DeviceMutPtr::from_buf(&sc.d_topk_weights).byte_add(first * k * 4);
        let latent = DeviceMutPtr::from_buf(&sc.d_latent_full).byte_add(first * lat as usize * 2);
        if own > 0 {
            let rows = input.byte_add(first * h as usize * 2);
            let logits = DeviceMutPtr::from_buf(&sc.d_router_logits);
            gemm_fp16(
                sess,
                rows,
                moe.gate_weight,
                logits,
                own,
                sh.num_experts,
                h,
                true,
                stream,
            )?;
            r_desc.num_tokens = own;
            r_desc.logits_fp32 = logits.as_const().as_typed_ptr::<f32>();
            r_desc.out_topk_ids = ids.as_typed_mut_ptr::<i32>();
            r_desc.out_topk_weights = weights.as_typed_mut_ptr::<f32>();
            ops_norm::moe_sigmoid_bias_topk_fp32(r_desc, stream)?;
            gemm_fp16(sess, rows, down, latent, own, lat, h, false, stream)?;
        }
        ops_comm::prefill_gather_routes_direct(
            comm,
            DeviceMutPtr::from_buf(&sc.d_latent_full),
            DeviceMutPtr::from_buf(&sc.d_topk_ids),
            DeviceMutPtr::from_buf(&sc.d_topk_weights),
            share,
            lat,
            sh.top_k,
            stream,
        )
    }

    /// Output projection of a mixer by rows: `heads` holds this rank's `cols` columns of every row; its own rows get all columns
    /// from the other ranks and are multiplied with the whole matrix. `out_buf` then has the complete result in the own rows.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_out_by_rows(
        &self,
        sess: &Session,
        comm: &Comm,
        heads: DevicePtr,
        cols: i32,
        whole: &DeviceBuffer,
        out_buf: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let (sh, sc) = (self.shared, self.scratch);
        let (h, tp) = (sh.ctx.hidden_size, sh.ctx.tp_size);
        let (first, own, share) = own_rows(num_tokens, tp, sh.ctx.rank);
        let all_cols = cols * tp as i32;
        ensure!(
            share as usize * all_cols as usize * 2 <= sc.d_conv_scratch.len(),
            "row output projection: {share} rows of {all_cols} columns do not fit the scratch"
        );
        let mine = DeviceMutPtr::from_buf(&sc.d_conv_scratch);
        ops_comm::prefill_rows_to_cols_direct(comm, heads, mine, share, cols, stream)?;
        if own <= 0 {
            return Ok(());
        }
        let out = out_buf.byte_add(first as usize * h as usize * 2);
        gemm_fp16(
            sess,
            mine.as_const(),
            DevicePtr::from_buf(whole),
            out,
            own,
            h,
            all_cols,
            false,
            stream,
        )
    }

    /// Dense feed-forward layer of a prompt chunk on this rank's own rows with whole matrices (`d_norm1` to `d_update`).
    pub(super) fn forward_dense_rows(
        &self,
        sess: &Session,
        (w1, w2): &(DeviceBuffer, DeviceBuffer),
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let (sh, sc) = (self.shared, self.scratch);
        let (h, tp) = (sh.ctx.hidden_size, sh.ctx.tp_size);
        let (first, own, _) = own_rows(num_tokens, tp, sh.ctx.rank);
        if own <= 0 {
            return Ok(());
        }
        let at = first as usize * h as usize * 2;
        let wide = sh.dense_inter_local * tp as i32;
        let inter = DeviceMutPtr::from_buf(&sc.d_ffn_inter);
        let input = DevicePtr::from_buf(&sc.d_norm1).byte_add(at);
        gemm_fp16(
            sess,
            input,
            DevicePtr::from_buf(w1),
            inter,
            own,
            wide,
            h,
            false,
            stream,
        )?;
        let n = (own as i64) * (wide as i64);
        ops_norm::clamped_relu2_fp16(inter.as_const(), inter, n, sh.moe_clamp_limit, stream)?;
        let out = DeviceMutPtr::from_buf(&sc.d_update).byte_add(at);
        gemm_fp16(
            sess,
            inter.as_const(),
            DevicePtr::from_buf(w2),
            out,
            own,
            h,
            wide,
            false,
            stream,
        )
    }

    /// The whole matrices of `moe` when a prompt chunk of `num_tokens` rows takes [`Self::forward_moe_rows`].
    pub(super) fn moe_by_rows<'w>(
        &self,
        ffn: &'w Mistral5FfnWeights,
        num_tokens: i32,
    ) -> Option<(&'w Mistral5LatentMoEWeights, &'w RowFfnWeights, DevicePtr)> {
        let Mistral5FfnWeights::LatentMoE(moe) = ffn else {
            return None;
        };
        if self.shared.ctx.tp_size != 4 || !deals_rows(num_tokens) {
            return None;
        }
        let down = moe
            .down_rep_cache
            .get()
            .map(|c| DevicePtr::from_buf(&c.rep))?;
        Some((moe.as_ref(), moe.row_ffn.get()?, down))
    }

    /// Experts of a prompt chunk by rows: every rank routes, projects down, runs the shared expert and projects up for its own
    /// quarter of the rows; only latents, choices and the routed experts' partial sums cross the links. `ffn_in` and `shortcut_in`
    /// are read, and `out_buf` is written, in this rank's own rows only; what is written there is the complete sum.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_moe_rows(
        &self,
        sess: &Session,
        comm: &Comm,
        (moe, whole, down): (&Mistral5LatentMoEWeights, &RowFfnWeights, DevicePtr),
        ffn_in: DevicePtr,
        shortcut_in: DevicePtr,
        out_buf: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let sc = self.scratch;
        self.route_rows(sess, comm, (moe, down), shortcut_in, num_tokens, stream)?;
        self.launch_routed(
            moe,
            DevicePtr::from_buf(&sc.d_latent_full),
            num_tokens,
            false,
            false,
            &sc.d_workspace,
            stream,
        )?;
        self.sum_routed_rows(comm, moe, num_tokens, stream)?;
        self.shared_rows(sess, whole, ffn_in, out_buf, num_tokens, stream)?;
        self.routed_up_rows(sess, whole, out_buf, num_tokens, stream)
    }

    /// The mixer of a block, the residual step behind it (`mixer_and_read`) and its experts by rows, with the routed experts beside
    /// all that needs the mixer's result. The same launches as one behind the other, so the same bytes.
    pub(super) fn forward_beside_rows(
        &self,
        sess: &Session,
        comm: &Comm,
        beside: &RowBeside,
        (moe, whole, down): (&Mistral5LatentMoEWeights, &RowFfnWeights, DevicePtr),
        mixer_and_read: impl FnOnce(OnecatStream) -> Result<()>,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let sc = self.scratch;
        let shortcut_in = DevicePtr::from_buf(&sc.d_norm2);
        let out_buf = DeviceMutPtr::from_buf(&sc.d_update);
        self.route_rows(sess, comm, (moe, down), shortcut_in, num_tokens, stream)?;
        let experts = || {
            let latent = DevicePtr::from_buf(&sc.d_latent_full);
            let room = &beside.workspace;
            self.launch_routed(moe, latent, num_tokens, false, false, room, stream)
        };
        let mixer = |side| {
            mixer_and_read(side)?;
            let ffn_in = DevicePtr::from_buf(&sc.d_norm1);
            self.shared_rows(sess, whole, ffn_in, out_buf, num_tokens, side)
        };
        beside.run(stream, experts, mixer)?;
        self.sum_routed_rows(comm, moe, num_tokens, stream)?;
        self.routed_up_rows(sess, whole, out_buf, num_tokens, stream)
    }

    /// Router and latent input of a prompt chunk by rows, gathered: `d_latent_full`, `d_topk_ids`, `d_topk_weights`.
    fn route_rows(
        &self,
        sess: &Session,
        comm: &Comm,
        weights: (&Mistral5LatentMoEWeights, DevicePtr),
        shortcut_in: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let mut r_desc = OnecatMoeSigmoidTopkDesc {
            router_biases: weights.0.router_biases.as_typed_ptr::<f32>(),
            num_tokens,
            hidden_size: sh.ctx.hidden_size,
            num_experts: sh.num_experts,
            top_k: sh.top_k,
            routed_scale: sh.moe_routed_scale,
            bias_on_logits: false,
            ..Default::default()
        };
        self.route_and_down_by_rows(sess, comm, weights, shortcut_in, &mut r_desc, stream)
    }

    /// The ranks' partial sums of the routed experts become this rank's own rows of the normalized latent output (`d_moe_out`).
    fn sum_routed_rows(
        &self,
        comm: &Comm,
        moe: &Mistral5LatentMoEWeights,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let sum = OnecatCommRmsNormDesc {
            hidden_inout: self.scratch.d_moe_out.as_mut_ptr(),
            residual_inout: ptr::null_mut(),
            norm_weight: moe.routed_norm.as_ptr(),
            k16_output: ptr::null_mut(),
            num_tokens: even_rows(num_tokens, sh.ctx.tp_size),
            hidden_size: sh.moe_latent_dim,
            eps: sh.ctx.rms_eps,
            gemma_style: false,
            recv_only: false,
        };
        ops_comm::prefill_own_rows_norm_direct(comm, &sum, stream)
    }

    /// The shared expert on this rank's own rows, whole matrices; `out_buf` holds its output alone.
    fn shared_rows(
        &self,
        sess: &Session,
        whole: &RowFfnWeights,
        ffn_in: DevicePtr,
        out_buf: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let (h, tp) = (sh.ctx.hidden_size, sh.ctx.tp_size);
        let (first, own, _) = own_rows(num_tokens, tp, sh.ctx.rank);
        if own <= 0 {
            return Ok(());
        }
        let at = first as usize * h as usize * 2;
        let inter_full = sh.shared_inter_local * tp as i32;
        let inter = DeviceMutPtr::from_buf(&self.scratch.d_ffn_inter);
        gemm_fp16(
            sess,
            ffn_in.byte_add(at),
            DevicePtr::from_buf(&whole.w1),
            inter,
            own,
            inter_full,
            h,
            false,
            stream,
        )?;
        let n = (own as i64) * (inter_full as i64);
        ops_norm::clamped_relu2_fp16(inter.as_const(), inter, n, sh.moe_clamp_limit, stream)?;
        gemm_fp16(
            sess,
            inter.as_const(),
            DevicePtr::from_buf(&whole.w2),
            out_buf.byte_add(at),
            own,
            h,
            inter_full,
            false,
            stream,
        )
    }

    /// Adds the up-projected latent output of this rank's own rows to what [`Self::shared_rows`] left in `out_buf`.
    fn routed_up_rows(
        &self,
        sess: &Session,
        whole: &RowFfnWeights,
        out_buf: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let (h, lat) = (sh.ctx.hidden_size, sh.moe_latent_dim);
        let (first, own, _) = own_rows(num_tokens, sh.ctx.tp_size, sh.ctx.rank);
        if own <= 0 {
            return Ok(());
        }
        let latent = DevicePtr::from_buf(&self.scratch.d_moe_out);
        gemm_fp16_beta(
            sess,
            latent.byte_add(first as usize * lat as usize * 2),
            DevicePtr::from_buf(&whole.up),
            out_buf.byte_add(first as usize * h as usize * 2),
            own,
            h,
            lat,
            1.0,
            false,
            stream,
        )
    }

    /// Executes one Shortcut LatentMoE layer (512E MXFP4/NVFP4 routed experts + Clamped-ReLU2
    /// shared expert + single-AllReduce fused epilogue). Shared by trunk blocks and MTP3.
    /// When `defer_output_ar` is `true`, leaves the rank-local partial sum in `out_buf` so the
    /// caller can fuse TP AllReduce directly into the trailing Wide Residual write+read+RMSNorm.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_latent_moe(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        moe: &Mistral5LatentMoEWeights,
        ffn_in: DevicePtr,
        shortcut_in: DevicePtr,
        out_buf: DeviceMutPtr,
        num_tokens: i32,
        defer_output_ar: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if num_tokens <= 0 {
            return Ok(());
        }
        let (sh, sc) = (self.shared, self.scratch);
        let (h, tp) = (sh.ctx.hidden_size, sh.ctx.tp_size);
        let num_tokens_u = num_tokens as usize;
        let (ws_ptr, ws_b) = (
            DeviceMutPtr::from_buf(&sc.d_workspace),
            sc.d_workspace.len(),
        );
        let ws_raw = ws_ptr.as_mut_ptr();
        let rep_cache = moe.down_rep_cache.get();

        // 1 & 2. Replicated Sigmoid + score-space bias Top-K router + latent down-projection.
        //    For 1 <= M <= 32 with `down_gate_m8`, fuse [down_proj_rep (FP16), gate (FP32)] into
        //    ONE 80-CTA Tile=16 HMMA884 launch (zero quantization, 1x shortcut_in read).
        let mut r_desc = OnecatMoeSigmoidTopkDesc {
            router_biases: moe.router_biases.as_typed_ptr::<f32>(),
            out_topk_ids: DeviceMutPtr::from_buf(&sc.d_topk_ids).as_typed_mut_ptr::<i32>(),
            out_topk_weights: DeviceMutPtr::from_buf(&sc.d_topk_weights).as_typed_mut_ptr::<f32>(),
            num_tokens,
            hidden_size: h,
            num_experts: sh.num_experts,
            top_k: sh.top_k,
            routed_scale: sh.moe_routed_scale,
            bias_on_logits: false,
            ..Default::default()
        };
        let fuse_router_plan = can_fuse_router_plan(num_tokens, sh.num_experts, sh.top_k);
        let mut router_fused_in_moe = false;
        let mut shared_w1_done = false;
        let latent_in = if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
            && let Some(dgs) = rep_cache.and_then(|c| c.down_gate_shared_m8.as_ref())
        {
            forward_m8_packed_split_dual_a_relu2(
                dgs,
                shortcut_in,
                ffn_in,
                sh.moe_latent_dim + sh.num_experts,
                &[
                    DeviceMutPtr::from_buf(&sc.d_latent_full),
                    DeviceMutPtr::from_buf(&sc.d_router_logits),
                    DeviceMutPtr::from_buf(&sc.d_ffn_inter),
                ],
                &[sh.moe_latent_dim, sh.num_experts, sh.shared_inter_local],
                0b010,
                sh.moe_clamp_limit,
                num_tokens,
                stream,
            )?;
            shared_w1_done = true;
            if fuse_router_plan {
                router_fused_in_moe = true;
            } else {
                r_desc.logits_fp32 = DevicePtr::from_buf(&sc.d_router_logits).as_typed_ptr::<f32>();
                ops_norm::moe_sigmoid_bias_topk_fp32(&r_desc, stream)?;
            }
            DevicePtr::from_buf(&sc.d_latent_full)
        } else if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
            && let Some(dg) = rep_cache.and_then(|c| c.down_gate_m8.as_ref())
        {
            forward_m8_packed_split_fp32_mask(
                dg,
                shortcut_in,
                &[
                    DeviceMutPtr::from_buf(&sc.d_latent_full),
                    DeviceMutPtr::from_buf(&sc.d_router_logits),
                ],
                &[sh.moe_latent_dim, sh.num_experts],
                0b10,
                num_tokens,
                stream,
            )?;
            if fuse_router_plan {
                router_fused_in_moe = true;
            } else {
                r_desc.logits_fp32 = DevicePtr::from_buf(&sc.d_router_logits).as_typed_ptr::<f32>();
                ops_norm::moe_sigmoid_bias_topk_fp32(&r_desc, stream)?;
            }
            DevicePtr::from_buf(&sc.d_latent_full)
        } else if tp == 4
            && deals_rows(num_tokens)
            && split_rows_enabled()
            && let Some(rep) = rep_cache.map(|c| &c.rep)
            && let Some(c) = comm
            && even_rows(num_tokens, tp) as usize * sh.moe_latent_dim as usize * 2
                <= sc.d_latent_full.len()
            && even_rows(num_tokens, tp) as usize * sh.top_k as usize * 4
                <= sc.d_topk_ids.len().min(sc.d_topk_weights.len())
        {
            self.route_and_down_by_rows(
                sess,
                c,
                (moe, DevicePtr::from_buf(rep)),
                shortcut_in,
                &mut r_desc,
                stream,
            )?;
            DevicePtr::from_buf(&sc.d_latent_full)
        } else {
            if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
                && let Some(ref m8) = moe.gate_m8
            {
                forward_m8_packed_fp32(
                    m8,
                    shortcut_in,
                    DeviceMutPtr::from_buf(&sc.d_router_logits),
                    num_tokens,
                    stream,
                )?;
                if fuse_router_plan {
                    router_fused_in_moe = true;
                } else {
                    r_desc.logits_fp32 =
                        DevicePtr::from_buf(&sc.d_router_logits).as_typed_ptr::<f32>();
                    ops_norm::moe_sigmoid_bias_topk_fp32(&r_desc, stream)?;
                }
            } else if num_tokens <= 32 {
                r_desc.hidden_fp16 = shortcut_in.as_ptr();
                r_desc.gate_weight_fp16 = moe.gate_weight.as_ptr();
                r_desc.logits_scratch =
                    DeviceMutPtr::from_buf(&sc.d_router_logits).as_typed_mut_ptr::<f32>();
                ops_norm::moe_gate_sigmoid_bias_topk_fp16(&r_desc, stream)?;
            } else {
                gemm_fp16(
                    sess,
                    shortcut_in,
                    moe.gate_weight,
                    DeviceMutPtr::from_buf(&sc.d_router_logits),
                    num_tokens,
                    sh.num_experts,
                    h,
                    true,
                    stream,
                )?;
                r_desc.logits_fp32 = DevicePtr::from_buf(&sc.d_router_logits).as_typed_ptr::<f32>();
                ops_norm::moe_sigmoid_bias_topk_fp32(&r_desc, stream)?;
            }

            if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
                && let Some(m8) = rep_cache.and_then(|c| c.rep_m8.as_ref())
            {
                forward_m8_packed(
                    m8,
                    shortcut_in,
                    DeviceMutPtr::from_buf(&sc.d_latent_full),
                    num_tokens,
                    stream,
                )?;
                DevicePtr::from_buf(&sc.d_latent_full)
            } else if let Some(rep_buf) = rep_cache.map(|c| &c.rep) {
                gemm_fp16(
                    sess,
                    shortcut_in,
                    DevicePtr::from_buf(rep_buf),
                    DeviceMutPtr::from_buf(&sc.d_latent_full),
                    num_tokens,
                    sh.moe_latent_dim,
                    h,
                    false,
                    stream,
                )?;
                DevicePtr::from_buf(&sc.d_latent_full)
            } else {
                moe.down_proj.forward(
                    sess,
                    shortcut_in.as_ptr(),
                    sc.d_latent_local.as_mut_ptr(),
                    num_tokens,
                    ws_raw,
                    ws_b,
                    stream,
                )?;
                if tp > 1 {
                    let comm_ref = require_comm(comm, "Mistral5 LatentMoE down_proj AllGather")?;
                    let local_cols = sh.moe_latent_local as usize;
                    if num_tokens_u == 1 {
                        ops_comm::all_gather(
                            comm_ref,
                            DevicePtr::from_buf(&sc.d_latent_local),
                            DeviceMutPtr::from_buf(&sc.d_latent_full),
                            local_cols,
                            OnecatDtype::ONECAT_DTYPE_FP16,
                            stream,
                        )?;
                    } else {
                        let rank_bytes = num_tokens_u * local_cols * 2;
                        if tp * rank_bytes > ws_b {
                            bail!(
                                "LatentMoE AllGather ({} B) > workspace ({ws_b} B)",
                                tp * rank_bytes
                            );
                        }
                        ops_comm::all_gather(
                            comm_ref,
                            DevicePtr::from_buf(&sc.d_latent_local),
                            ws_ptr,
                            num_tokens_u * local_cols,
                            OnecatDtype::ONECAT_DTYPE_FP16,
                            stream,
                        )?;
                        for r in 0..tp {
                            let cp = OnecatSliceCopyDesc {
                                src: ws_ptr.as_const().byte_add(r * rank_bytes).as_ptr(),
                                dst: sc.d_latent_full.as_mut_ptr(),
                                num_rows: num_tokens,
                                copy_cols: sh.moe_latent_local,
                                src_stride: sh.moe_latent_local,
                                src_col_off: 0,
                                dst_stride: sh.moe_latent_dim,
                                dst_col_off: (r as i32) * sh.moe_latent_local,
                            };
                            ops_tensor::tensor_slice_copy_fp16(&cp, stream)?;
                        }
                    }
                    DevicePtr::from_buf(&sc.d_latent_full)
                } else {
                    DevicePtr::from_buf(&sc.d_latent_local)
                }
            }
        };

        // 3. Routed 512E MXFP4/NVFP4 latent MoE -> TP AllReduce -> latent RMSNorm.
        //    When 1-stage NVLink AR is active on decode (M <= 32, top_k <= 32), W2 writes FP32
        //    slots directly into unused `d_moe_normed` (`defer_route_sum = true`) and the fused
        //    NVLink push kernel executes deterministic FP32 route-sum + AR + RMSNorm in 1 launch!
        let fuse_routed_ar = self.allow_fused_1stage_ar
            && (tp == 2 || tp == 4)
            && comm.is_some_and(|c| c.has_nvlink_p2p())
            && num_tokens <= 64
            && (sh.moe_latent_dim & 15) == 0
            && sh.moe_latent_dim <= 6144;
        let fuse_route_sum_ar = can_fuse_route_sum_ar(
            fuse_routed_ar,
            num_tokens,
            sh.top_k,
            sh.moe_latent_dim,
            sc.d_moe_normed.len(),
        );
        self.launch_routed(
            moe,
            latent_in,
            num_tokens,
            router_fused_in_moe,
            fuse_route_sum_ar,
            &sc.d_workspace,
            stream,
        )?;
        // Prompt exchange can leave just this rank's columns in d_latent_local.
        let mut own_cols_ready = false;
        let moe_normed_buf = if fuse_route_sum_ar && let Some(c) = comm {
            self.push_routes(c, moe, num_tokens, stream)?;
            &sc.d_moe_out
        } else if fuse_routed_ar && let Some(c) = comm {
            let desc = OnecatCommRmsNormDesc {
                hidden_inout: sc.d_moe_out.as_mut_ptr(),
                residual_inout: ptr::null_mut(),
                norm_weight: moe.routed_norm.as_ptr(),
                k16_output: ptr::null_mut(),
                num_tokens,
                hidden_size: sh.moe_latent_dim,
                eps: sh.ctx.rms_eps,
                gemma_style: false,
                recv_only: false,
            };
            ops_comm::push_1stage_rms_norm_fp16_overwrite_res(c, &desc, stream)?;
            &sc.d_moe_out
        } else if (tp == 2 || tp == 4)
            && comm.is_some_and(|c| c.has_nvlink_p2p())
            && num_tokens > 64
            && even_rows(num_tokens, tp) as usize * sh.moe_latent_dim as usize * 2
                <= sc.d_moe_out.len()
            && (sh.moe_latent_dim & 7) == 0
            && sh.moe_latent_dim <= 8192
            && let Some(c) = comm
        {
            let desc = OnecatCommRmsNormDesc {
                hidden_inout: sc.d_moe_out.as_mut_ptr(),
                residual_inout: ptr::null_mut(),
                norm_weight: moe.routed_norm.as_ptr(),
                k16_output: ptr::null_mut(),
                num_tokens: even_rows(num_tokens, tp),
                hidden_size: sh.moe_latent_dim,
                eps: sh.ctx.rms_eps,
                gemma_style: false,
                recv_only: false,
            };
            let local_bytes = desc.num_tokens as usize * sh.moe_latent_local as usize * 2;
            if own_cols_enabled()
                && tp == 4
                && sh.moe_latent_local * 4 == sh.moe_latent_dim
                && (sh.moe_latent_dim & 31) == 0
                && local_bytes <= sc.d_latent_local.len()
            {
                ops_comm::prefill_push_rs_rms_norm_own_cols_fp16(
                    c,
                    &desc,
                    DeviceMutPtr::from_buf(&sc.d_latent_local),
                    sh.moe_latent_local,
                    stream,
                )?;
                own_cols_ready = true;
            } else {
                ops_comm::prefill_push_rs_rms_norm_ag_fp16(c, &desc, stream)?;
            }
            &sc.d_moe_out
        } else {
            all_reduce_fp16(
                tp,
                comm,
                DeviceMutPtr::from_buf(&sc.d_moe_out),
                num_tokens_u * (sh.moe_latent_dim as usize),
                "Mistral5 LatentMoE routed AllReduce",
                stream,
            )?;
            rms_norm_fp16(
                DevicePtr::from_buf(&sc.d_moe_out),
                moe.routed_norm,
                DeviceMutPtr::from_buf(&sc.d_moe_normed),
                num_tokens,
                sh.moe_latent_dim,
                sh.ctx.rms_eps,
                stream,
            )?;
            &sc.d_moe_normed
        };

        // 4. Fused Single-AllReduce Epilogue: shared_expert + beta=1 up_proj -> ONE AllReduce.
        ensure!(
            sh.shared_inter_local > 0,
            "Mistral5 shared_inter_local must be positive"
        );
        if !shared_w1_done {
            if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
                && let Some(ref m8) = moe.shared_w1_m8
            {
                forward_m8_packed_relu2(
                    m8,
                    ffn_in,
                    DeviceMutPtr::from_buf(&sc.d_ffn_inter),
                    num_tokens,
                    sh.moe_clamp_limit,
                    stream,
                )?;
            } else {
                moe.shared_w1.forward(
                    sess,
                    ffn_in.as_ptr(),
                    sc.d_ffn_inter.as_mut_ptr(),
                    num_tokens,
                    ws_raw,
                    ws_b,
                    stream,
                )?;
                ops_norm::clamped_relu2_fp16(
                    DevicePtr::from_buf(&sc.d_ffn_inter),
                    DeviceMutPtr::from_buf(&sc.d_ffn_inter),
                    (num_tokens as i64) * (sh.shared_inter_local as i64),
                    sh.moe_clamp_limit,
                    stream,
                )?;
            }
        }
        if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
            && let Some(ref m8) = moe.shared_up_m8
        {
            self.packed_moe_output(m8, moe_normed_buf, out_buf, num_tokens, stream)?;
        } else {
            if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
                && let Some(ref m8) = moe.shared_w2_m8
            {
                forward_m8_packed(
                    m8,
                    DevicePtr::from_buf(&sc.d_ffn_inter),
                    out_buf,
                    num_tokens,
                    stream,
                )?;
            } else {
                moe.shared_w2.forward(
                    sess,
                    sc.d_ffn_inter.as_ptr(),
                    out_buf.as_mut_ptr(),
                    num_tokens,
                    ws_raw,
                    ws_b,
                    stream,
                )?;
            }

            if (1..=M8_PACKED_MAX_TOKENS).contains(&num_tokens)
                && let Some(ref m8) = moe.up_proj_m8
            {
                let up_ptr = if tp == 1 {
                    DevicePtr::from_buf(moe_normed_buf)
                } else {
                    DevicePtr::from_buf_offset(
                        moe_normed_buf,
                        sh.ctx.rank * (sh.moe_latent_local as usize) * 2,
                    )
                };
                let a_stride = if tp == 1 { 0 } else { sh.moe_latent_dim };
                forward_m8_packed_beta_strided(
                    m8, up_ptr, out_buf, num_tokens, 1.0, a_stride, stream,
                )?;
            } else {
                let up_in = if own_cols_ready {
                    DevicePtr::from_buf(&sc.d_latent_local)
                } else if tp == 1 {
                    DevicePtr::from_buf(moe_normed_buf)
                } else if num_tokens_u == 1 {
                    DevicePtr::from_buf_offset(
                        moe_normed_buf,
                        sh.ctx.rank * (sh.moe_latent_local as usize) * 2,
                    )
                } else {
                    let cp = OnecatSliceCopyDesc {
                        src: moe_normed_buf.as_ptr(),
                        dst: sc.d_latent_local.as_mut_ptr(),
                        num_rows: num_tokens,
                        copy_cols: sh.moe_latent_local,
                        src_stride: sh.moe_latent_dim,
                        src_col_off: (sh.ctx.rank as i32) * sh.moe_latent_local,
                        dst_stride: sh.moe_latent_local,
                        dst_col_off: 0,
                    };
                    ops_tensor::tensor_slice_copy_fp16(&cp, stream)?;
                    DevicePtr::from_buf(&sc.d_latent_local)
                };
                if let LinearWeight::Fp16 { weight, n, k } = moe.up_proj {
                    gemm_fp16_beta(
                        sess, up_in, weight, out_buf, num_tokens, n, k, 1.0, false, stream,
                    )?;
                } else {
                    moe.up_proj.forward(
                        sess,
                        up_in.as_ptr(),
                        sc.d_update_tmp.as_mut_ptr(),
                        num_tokens,
                        ws_raw,
                        ws_b,
                        stream,
                    )?;
                    ops_norm::add_fp16(
                        out_buf.as_const(),
                        DevicePtr::from_buf(&sc.d_update_tmp),
                        out_buf,
                        (num_tokens as i64) * (h as i64),
                        stream,
                    )?;
                }
            }
        }
        if !defer_output_ar {
            all_reduce_fp16(
                tp,
                comm,
                out_buf,
                num_tokens_u * (h as usize),
                "Mistral5 LatentMoE fused epilogue AllReduce",
                stream,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod split_rows_tests {
    use super::own_rows;

    #[test]
    fn four_ranks_cover_every_row_once() {
        for rows in 256..=4096 {
            let mut next = 0;
            for rank in 0..4 {
                let (first, own, share) = own_rows(rows, 4, rank);
                assert_eq!(first.min(rows), next, "{rows} rows, rank {rank}");
                assert!(own <= share && share * 4 < rows + 4);
                next += own;
            }
            assert_eq!(next, rows);
        }
    }
}
