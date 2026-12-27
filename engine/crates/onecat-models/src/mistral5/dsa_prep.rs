// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use anyhow::Result;
use onecat_ops::mla as ops_mla;
use onecat_ops::{
    DeviceMutPtr, OnecatDcpMqaKvWriteDesc, OnecatDsaIndexerPrepDesc, OnecatLayerNormDesc,
    OnecatStream,
};

use super::dsa::DsaLayerArgs;
use super::types::Mistral5ExecView;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum IndexInput {
    Project,
    Packed,
    Prepared,
}

impl Mistral5ExecView<'_> {
    pub(super) fn kv_desc(
        &self,
        args: &DsaLayerArgs<'_>,
        k_src_fp16: *const std::ffi::c_void,
        v_src_fp16: *const std::ffi::c_void,
        kv_stride: i32,
    ) -> OnecatDcpMqaKvWriteDesc {
        let sh = self.shared;
        OnecatDcpMqaKvWriteDesc {
            k_src_fp16,
            v_src_fp16,
            k_cache: args.kv_layer.k_cache.as_mut_ptr(),
            v_cache: args.kv_layer.v_cache.as_mut_ptr(),
            k_scales: DeviceMutPtr::from_opt_buf(args.kv_layer.k_scales.as_ref())
                .as_typed_mut_ptr::<f32>(),
            v_scales: DeviceMutPtr::from_opt_buf(args.kv_layer.v_scales.as_ref())
                .as_typed_mut_ptr::<f32>(),
            block_table: args.block_table.as_typed_ptr::<i32>(),
            token_to_seq: args.token_to_seq.as_typed_ptr::<i32>(),
            positions: args.positions.as_typed_ptr::<i32>(),
            num_tokens: args.num_tokens,
            k_row_stride: kv_stride,
            v_row_stride: kv_stride,
            num_kv_heads: 1,
            head_dim: sh.head_dim,
            max_blocks_per_seq: args.max_blocks_per_seq,
            block_size: sh.dsa_kv.block_size,
            dcp_size: sh.dcp_size.max(1) as i32,
            dcp_rank: sh.dcp_rank as i32,
            virtual_dummy_block: sh.dsa_kv.virtual_dummy_block,
            phys_dummy_block: sh.dsa_kv.phys_dummy_block,
            kv_codec: args.cache.codec() as i32,
            fp8_amax_floor: 0.0,
        }
    }

    pub(super) fn index_desc(
        &self,
        args: &DsaLayerArgs<'_>,
        weights_raw: *const std::ffi::c_void,
        q_weights_out: *mut f32,
        idx_heads: i32,
        weights_scale: f32,
    ) -> OnecatDsaIndexerPrepDesc {
        let (sh, sc, idx) = (self.shared, self.scratch, &args.dsa.indexer);
        OnecatDsaIndexerPrepDesc {
            k_raw_fp16: sc.d_idx_kw.as_ptr(),
            k_norm_weight_fp16: idx.k_norm_w.as_ptr(),
            k_norm_bias_fp16: idx.k_norm_b.as_ptr(),
            weights_raw_fp16: weights_raw,
            k_cache_i8: args.kv_layer.idx_k_cache_i8.as_mut_ptr(),
            k_scales_fp32: DeviceMutPtr::from_buf(&args.kv_layer.idx_k_scales_fp32)
                .as_typed_mut_ptr::<f32>(),
            q_weights_out_fp32: q_weights_out,
            block_table: args.block_table.as_typed_ptr::<i32>(),
            token_to_seq: args.token_to_seq.as_typed_ptr::<i32>(),
            positions: args.positions.as_typed_ptr::<i32>(),
            num_tokens: args.num_tokens,
            idx_heads,
            max_blocks_per_seq: args.max_blocks_per_seq,
            block_size: sh.dsa_kv.block_size,
            dcp_size: sh.dcp_size.max(1) as i32,
            dcp_rank: sh.dcp_rank as i32,
            virtual_dummy_block: sh.dsa_kv.virtual_dummy_block,
            phys_dummy_block: sh.dsa_kv.phys_dummy_block,
            norm_eps: sh.dsa_norm_eps,
            weights_scale,
        }
    }

    pub(super) fn query_norm(&self, args: &DsaLayerArgs<'_>) -> OnecatLayerNormDesc {
        let (sh, sc, idx) = (self.shared, self.scratch, &args.dsa.indexer);
        OnecatLayerNormDesc {
            input: args.normed_attn.as_ptr(),
            weight: idx.q_input_norm_w.as_ptr(),
            bias: idx.q_input_norm_b.as_ptr(),
            output: sc.d_idx_q_in.as_mut_ptr(),
            num_tokens: args.num_tokens,
            hidden_size: sh.ctx.hidden_size,
            eps: sh.dsa_norm_eps,
        }
    }

    pub(super) fn prepare_dsa(
        &self,
        args: &DsaLayerArgs<'_>,
        kv: &OnecatDcpMqaKvWriteDesc,
        packed: bool,
        stream: OnecatStream,
    ) -> Result<IndexInput> {
        let sh = self.shared;
        if !sh.slim_attention
            || !packed
            || !args.cache.use_slim_prep(args.num_tokens)
            || sh.dcp_size != 4
            || sh.ctx.hidden_size != 3072
            || sh.head_dim != 256
            || sh.dsa_heads != 4
            || sh.dsa_head_dim != 128
        {
            ops_mla::dcp_mqa_kv_write(kv, stream)?;
            return Ok(if packed {
                IndexInput::Packed
            } else {
                IndexInput::Project
            });
        }

        // The packed split above has already validated the combined scratch length.
        let dense = (1..=sh.dsa_topk).contains(&args.max_kv_len);
        let norm = (!dense).then(|| self.query_norm(args));
        let index = if dense {
            self.index_desc(args, std::ptr::null(), std::ptr::null_mut(), 0, 0.0)
        } else {
            let offset = args.num_tokens as usize * sh.dsa_head_dim as usize * 2;
            self.index_desc(
                args,
                DeviceMutPtr::from_buf_offset(&self.scratch.d_idx_kw, offset).as_ptr(),
                DeviceMutPtr::from_buf(&self.scratch.d_idx_q_weights).as_typed_mut_ptr::<f32>(),
                sh.dsa_heads,
                ((sh.dsa_head_dim * sh.dsa_heads) as f32).powf(-0.5),
            )
        };
        ops_mla::dsa_decode_prep(kv, &index, norm.as_ref(), stream)?;
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| {
            tracing::info!(
                rows = args.num_tokens,
                "ONECAT_M5_ATTN_SLIM=1 fused DSA preparation"
            )
        });
        Ok(IndexInput::Prepared)
    }
}

#[cfg(test)]
mod tests {
    use super::super::dsa::DsaCache;
    use onecat_ops::OnecatKvCodec::*;

    #[test]
    fn slim_prep_respects_measured_trunk_and_draft_ranges() {
        let fp16 = DsaCache::Trunk(ONECAT_KV_FP16);
        let fp8 = DsaCache::Trunk(ONECAT_KV_FP8_E4M3);
        assert_eq!(fp16.codec(), ONECAT_KV_FP16);
        assert_eq!(fp8.codec(), ONECAT_KV_FP8_E4M3);
        assert_eq!(DsaCache::Draft.codec(), ONECAT_KV_FP16);
        for rows in [1, 2, 3, 4, 8, 12] {
            assert_eq!(fp16.use_slim_prep(rows), rows <= 4);
            assert!(fp8.use_slim_prep(rows));
            assert!(DsaCache::Draft.use_slim_prep(rows));
            assert!(!DsaCache::Trunk(ONECAT_KV_INT8_PER_TOKEN_HEAD).use_slim_prep(rows));
        }
        for rows in [0, 13, 32] {
            for cache in [fp16, fp8, DsaCache::Draft] {
                assert!(!cache.use_slim_prep(rows));
            }
        }
    }
}
