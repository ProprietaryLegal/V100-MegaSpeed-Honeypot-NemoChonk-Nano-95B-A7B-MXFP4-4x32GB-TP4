// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Rank-local experts for serial, row-sharded and overlapped Mistral 5 layers.
use std::ptr;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatCommMoeRouteSumRmsNormDesc,
    OnecatMoeMxfp4LatentDesc, OnecatStream,
};

use super::m8_pack::{PackedFp16M8, forward_m8_packed_dual_a};
use super::packed_switches::slim_push;
use super::types::{Mistral5ExecView, Mistral5LatentMoEWeights};

/// Bytes for `d_moe_normed`: holds either `[max_tokens, latent]` FP16 or up to `64` tokens of
/// deferred FP32 routed-expert partials (`64 * top_k * latent * 4`) for 1-stage NVLink route-sum AR.
#[inline]
pub(super) fn moe_normed_scratch_bytes(max_tokens: usize, top_k: usize, latent: usize) -> usize {
    let fp16_bytes = max_tokens.saturating_mul(latent).saturating_mul(2);
    let route_sum_f32_bytes = 64usize
        .saturating_mul(top_k)
        .saturating_mul(latent)
        .saturating_mul(4);
    fp16_bytes.max(route_sum_f32_bytes)
}

/// Returns `true` when SM70 LatentMoE can fuse Sigmoid+Bias Top-K + route planning (`M <= 64`).
#[inline]
pub(super) fn can_fuse_router_plan(num_tokens: i32, num_experts: i32, top_k: i32) -> bool {
    num_tokens > 0
        && num_tokens <= 64
        && num_tokens.saturating_mul(top_k) <= 640
        && num_experts <= 512
        && top_k > 0
        && top_k <= 16
}

/// Returns `true` when LatentMoE W2 can defer FP32 partials into `d_moe_normed` for fused
/// 1-stage NVLink route-sum + AllReduce + latent RMSNorm (`M <= 64`, `top_k <= 32`).
#[inline]
pub(super) fn can_fuse_route_sum_ar(
    fuse_routed_ar: bool,
    num_tokens: i32,
    top_k: i32,
    moe_latent_dim: i32,
    d_moe_normed_len: usize,
) -> bool {
    if !fuse_routed_ar || num_tokens <= 0 || num_tokens > 64 || top_k <= 0 || top_k > 32 {
        return false;
    }
    let down_f32_bytes = (num_tokens as usize)
        .saturating_mul(top_k as usize)
        .saturating_mul(moe_latent_dim.max(0) as usize)
        .saturating_mul(4);
    down_f32_bytes <= d_moe_normed_len
}

/// EXPERTS runs both multiplies of an expert in one block at every prompt size.
/// XPP includes PEXP's shared scales. Outside the measured prompt shapes
/// leave the existing scale selection intact, including NVFP4 and decode.
fn expert_mode(base: i32, rows: i32, pexp: bool, xpp: bool, experts: bool) -> i32 {
    match (base, rows) {
        (0, 65..=4096) if experts => 6,
        (0, 4096) if xpp => 5,
        (0, 1024..=4095) if xpp => 4,
        (0, 65..) if pexp => 2,
        _ => base,
    }
}

impl Mistral5ExecView<'_> {
    /// Rank-local work only. The deferred variant stops at the FP32 W2 partials.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_routed(
        &self,
        moe: &Mistral5LatentMoEWeights,
        latent_in: DevicePtr,
        num_tokens: i32,
        router_fused_in_moe: bool,
        fuse_route_sum_ar: bool,
        workspace: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let (sh, sc) = (self.shared, self.scratch);
        let scale_mode = expert_mode(
            moe.scale_mode,
            num_tokens,
            sh.mxfp4_shared_scale,
            sh.mxfp4_xpp,
            sh.mxfp4_experts,
        );
        let moe_desc = OnecatMoeMxfp4LatentDesc {
            hidden_states: latent_in.as_ptr(),
            w1_qcodes: moe.w1_qcodes.as_ptr(),
            w1_qscales: moe.w1_qscales.as_ptr(),
            w1_gscales: moe.w1_gscales.as_typed_ptr::<f32>(),
            w2_qcodes: moe.w2_qcodes.as_ptr(),
            w2_qscales: moe.w2_qscales.as_ptr(),
            w2_gscales: moe.w2_gscales.as_typed_ptr::<f32>(),
            expert_ids: DevicePtr::from_buf(&sc.d_topk_ids).as_typed_ptr::<i32>(),
            expert_weights: DevicePtr::from_buf(&sc.d_topk_weights).as_typed_ptr::<f32>(),
            output: if fuse_route_sum_ar {
                sc.d_moe_normed.as_mut_ptr()
            } else {
                sc.d_moe_out.as_mut_ptr()
            },
            workspace: workspace.as_mut_ptr(),
            workspace_bytes: workspace.len(),
            num_tokens,
            num_experts: sh.num_experts,
            top_k: sh.top_k,
            hidden_size: sh.moe_latent_dim,
            intermediate_size: sh.moe_inter_local,
            clamp_limit: sh.moe_clamp_limit,
            scale_mode,
            out_fp32: false,
            defer_route_sum: fuse_route_sum_ar,
            router_logits_fp32: if router_fused_in_moe {
                DevicePtr::from_buf(&sc.d_router_logits).as_typed_ptr::<f32>()
            } else {
                ptr::null()
            },
            router_biases: if router_fused_in_moe {
                moe.router_biases.as_typed_ptr::<f32>()
            } else {
                ptr::null()
            },
            out_expert_ids: if router_fused_in_moe {
                DeviceMutPtr::from_buf(&sc.d_topk_ids).as_typed_mut_ptr::<i32>()
            } else {
                ptr::null_mut()
            },
            out_expert_weights: if router_fused_in_moe {
                DeviceMutPtr::from_buf(&sc.d_topk_weights).as_typed_mut_ptr::<f32>()
            } else {
                ptr::null_mut()
            },
            routed_scale: sh.moe_routed_scale,
        };
        // The draft graph publishes the drop count before verification begins.
        // The shortcut fork therefore also orders this read on the side stream.
        if let Some(drops) = self.verify_drops {
            ops_moe::moe_mxfp4_qpn_latent_prefix(&moe_desc, drops, stream)?;
        } else {
            ops_moe::moe_mxfp4_qpn_latent_forward(&moe_desc, stream)?;
        }
        if scale_mode == 6 {
            static FIRST: std::sync::Once = std::sync::Once::new();
            FIRST.call_once(|| {
                tracing::info!(
                    num_tokens,
                    "ONECAT_M5_EXPERTS=1 both multiplies of a routed expert in one block"
                )
            });
        } else if scale_mode == 5 {
            static FIRST: std::sync::Once = std::sync::Once::new();
            FIRST.call_once(|| {
                tracing::info!(
                    num_tokens,
                    "ONECAT_M5_XPP=1 two strips for 40-row expert tiles"
                )
            });
        } else if scale_mode == 4 {
            static FIRST: std::sync::Once = std::sync::Once::new();
            FIRST.call_once(|| {
                tracing::info!(num_tokens, "ONECAT_M5_XPP=1 cached MXFP4 prompt activation")
            });
        } else if scale_mode == 2 {
            static FIRST: std::sync::Once = std::sync::Once::new();
            FIRST.call_once(|| tracing::info!(num_tokens, "ONECAT_M5_PEXP=1 MXFP4 prompt experts"));
        }
        Ok(())
    }

    pub(super) fn push_routes(
        &self,
        c: &Comm,
        moe: &Mistral5LatentMoEWeights,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let (sh, sc) = (self.shared, self.scratch);
        let desc = OnecatCommMoeRouteSumRmsNormDesc {
            down_f32: DevicePtr::from_buf(&sc.d_moe_normed).as_typed_ptr::<f32>(),
            expert_ids: DevicePtr::from_buf(&sc.d_topk_ids).as_typed_ptr::<i32>(),
            expert_weights: DevicePtr::from_buf(&sc.d_topk_weights).as_typed_ptr::<f32>(),
            norm_weight: moe.routed_norm.as_ptr(),
            output: sc.d_moe_out.as_mut_ptr(),
            num_tokens,
            num_experts: sh.num_experts,
            top_k: sh.top_k,
            hidden_size: sh.moe_latent_dim,
            eps: sh.ctx.rms_eps,
        };
        if slim_push() {
            ops_comm::push_1stage_moe_route_sum_rms_norm_fp16_slim(c, &desc, stream)
        } else {
            ops_comm::push_1stage_moe_route_sum_rms_norm_fp16(c, &desc, stream)
        }
    }

    pub(super) fn packed_moe_output(
        &self,
        m8: &PackedFp16M8,
        moe_normed_buf: &DeviceBuffer,
        out_buf: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let (sh, sc) = (self.shared, self.scratch);
        let tp = sh.ctx.tp_size;
        let up_ptr = if tp == 1 {
            DevicePtr::from_buf(moe_normed_buf)
        } else {
            DevicePtr::from_buf_offset(
                moe_normed_buf,
                sh.ctx.rank * (sh.moe_latent_local as usize) * 2,
            )
        };
        let a1_stride = if tp == 1 { 0 } else { sh.moe_latent_dim };
        forward_m8_packed_dual_a(
            m8,
            DevicePtr::from_buf(&sc.d_ffn_inter),
            sh.shared_inter_local,
            up_ptr,
            sh.moe_latent_local,
            a1_stride,
            out_buf,
            num_tokens,
            stream,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::expert_mode;

    #[test]
    fn cached_activation_only_runs_on_validated_mxfp4_prompts() {
        for pexp in [false, true] {
            assert_eq!(expert_mode(0, 4096, pexp, true, false), 5);
            for rows in [1024, 1025, 2048, 4095] {
                assert_eq!(expert_mode(0, rows, pexp, true, false), 4);
            }
            for rows in [65, 300, 1023, 4097] {
                assert_eq!(
                    expert_mode(0, rows, pexp, true, false),
                    if pexp { 2 } else { 0 }
                );
            }
            assert_eq!(
                expert_mode(0, 4096, pexp, false, false),
                if pexp { 2 } else { 0 }
            );
            assert_eq!(expert_mode(0, 64, pexp, true, false), 0);
            assert_eq!(expert_mode(1, 4096, pexp, true, false), 1);
            assert_eq!(expert_mode(0, 1, pexp, true, false), 0);
        }
    }

    #[test]
    fn one_block_experts_take_every_mxfp4_prompt_size_and_nothing_else() {
        for (pexp, xpp) in [(false, false), (true, false), (false, true), (true, true)] {
            for rows in [65, 300, 1023, 1024, 4095, 4096] {
                assert_eq!(expert_mode(0, rows, pexp, xpp, true), 6);
            }
            for rows in [1, 64, 4097] {
                assert_eq!(
                    expert_mode(0, rows, pexp, xpp, true),
                    expert_mode(0, rows, pexp, xpp, false)
                );
            }
            assert_eq!(expert_mode(1, 4096, pexp, xpp, true), 1);
        }
    }
}
