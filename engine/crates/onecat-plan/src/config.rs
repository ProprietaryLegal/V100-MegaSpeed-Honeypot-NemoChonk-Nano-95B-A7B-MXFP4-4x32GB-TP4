// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Strongly-typed EngineConfig (strictly <= 25 fields, zero env-var zoo).

use std::path::PathBuf;

use onecat_ops::OnecatKvCodec;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvCodecKind {
    Fp16,
    Int8PerTokenHead,
    Fp8E4m3,
    Nvfp4Planar,
    Tq4Nc,
}

impl KvCodecKind {
    pub fn to_ffi(self) -> OnecatKvCodec {
        match self {
            Self::Fp16 => OnecatKvCodec::ONECAT_KV_FP16,
            Self::Int8PerTokenHead => OnecatKvCodec::ONECAT_KV_INT8_PER_TOKEN_HEAD,
            Self::Fp8E4m3 => OnecatKvCodec::ONECAT_KV_FP8_E4M3,
            Self::Nvfp4Planar => OnecatKvCodec::ONECAT_KV_NVFP4_PLANAR,
            Self::Tq4Nc => OnecatKvCodec::ONECAT_KV_TQ4_NC,
        }
    }

    pub fn bytes_per_elem_x2(self) -> usize {
        // Numerator over 2 (so FP16 = 4/2 = 2B, INT8/FP8 = 2/2 = 1B, NVFP4/TQ4 = 1/2 = 0.5B).
        match self {
            Self::Fp16 => 4,
            Self::Int8PerTokenHead | Self::Fp8E4m3 => 2,
            Self::Nvfp4Planar | Self::Tq4Nc => 1,
        }
    }

    pub fn has_scales(self) -> bool {
        matches!(
            self,
            Self::Int8PerTokenHead | Self::Fp8E4m3 | Self::Nvfp4Planar | Self::Tq4Nc
        )
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Int8PerTokenHead => "int8_per_token_head",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::Nvfp4Planar => "nvfp4_planar",
            Self::Tq4Nc => "tq4_nc",
        }
    }

    pub fn parse_str(s: &str) -> anyhow::Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "fp16" | "f16" => Ok(Self::Fp16),
            "int8" | "int8_per_token_head" | "i8" => Ok(Self::Int8PerTokenHead),
            "fp8" | "fp8_e4m3" | "e4m3" => Ok(Self::Fp8E4m3),
            "nvfp4" | "nvfp4_planar" | "fp4" => Ok(Self::Nvfp4Planar),
            "tq4" | "tq4_nc" | "turboquant_4bit_nc" => Ok(Self::Tq4Nc),
            other => {
                anyhow::bail!(
                    "unsupported kv_codec '{other}' (expected fp16, int8, fp8, nvfp4, tq4_nc)"
                )
            }
        }
    }
}

fn default_true() -> bool {
    true
}

/// Strongly-typed 1Cat 2.0 Engine Configuration (25 fields; strictly <= 25).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineConfig {
    pub model_path: PathBuf,
    pub pack_dir: PathBuf,
    pub served_name: Option<String>,
    pub tp_size: usize,
    pub pp_size: usize,
    pub pp_stage: usize,
    pub pp_master: Option<String>,
    pub devices: Vec<i32>,
    pub max_context: usize,
    pub max_concurrency: usize,
    pub prefill_chunk: usize,
    pub block_size: usize,
    pub kv_codec: KvCodecKind,
    pub gpu_memory_util: f32,
    pub strict_plan: bool,
    pub enable_cudagraph: bool,
    pub enable_prefix_cache: bool,
    pub min_sm_clock_mhz: i32,
    pub host: String,
    pub port: u16,
    pub loader_threads: usize,
    pub repack_qpn2_on_load: bool,
    /// Speculative draft steps (0 disables; 1..=7 supports MTP4, DSpark5, DFlash2-7).
    pub mtp_steps: usize,
    /// L2 pinned CPU RAM HiCache capacity in GiB (`0.0` disables L2 offload).
    #[serde(default)]
    pub hicache_cpu_gb: f32,
    /// Adaptive Speculative Decoding (dynamically adjusts active draft width `k` in `2..=mtp_steps`;
    /// `false` forces fixed `mtp_steps` for historical regression benchmarks).
    #[serde(default = "default_true")]
    pub spec_dynamic: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            pack_dir: PathBuf::new(),
            served_name: None,
            tp_size: 4,
            pp_size: 1,
            pp_stage: 0,
            pp_master: None,
            devices: Vec::new(),
            max_context: 32768,
            max_concurrency: 64,
            prefill_chunk: 4096,
            block_size: 16,
            kv_codec: KvCodecKind::Fp16,
            gpu_memory_util: 0.90,
            strict_plan: true,
            enable_cudagraph: true,
            enable_prefix_cache: true,
            min_sm_clock_mhz: 1200,
            host: "0.0.0.0".to_string(),
            port: 18000,
            loader_threads: 2,
            repack_qpn2_on_load: true,
            mtp_steps: 4,
            hicache_cpu_gb: 0.0,
            spec_dynamic: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelSelection {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub slim_attention: bool,
    pub gemm: String,
    pub attention: String,
    pub moe: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub mxfp4_shared_scale: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub mxfp4_xpp: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub mxfp4_experts: bool,
    pub ssm: String,
    #[serde(default)]
    pub gdp_single: bool,
    pub kv_codec: String,
    pub comm: String,
    pub sampler: String,
}

fn parse_gdpp(value: Option<&std::ffi::OsStr>) -> Result<bool, &'static str> {
    match value {
        None => Ok(false),
        Some(v) if v == "0" => Ok(false),
        Some(v) if v == "1" => Ok(true),
        _ => Err("ONECAT_M5_GDPP must be 0 or 1"),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GdpPrompt {
    Standard,
    Gdpp,
    Recur,
}

impl GdpPrompt {
    fn parse(
        gdpp: Option<&std::ffi::OsStr>,
        recur: Option<&std::ffi::OsStr>,
    ) -> Result<Self, &'static str> {
        let base = if parse_gdpp(gdpp)? {
            Self::Gdpp
        } else {
            Self::Standard
        };
        match recur {
            Some(v) if v == "1" => Ok(Self::Recur),
            None => Ok(base),
            Some(v) if v == "0" => Ok(base),
            _ => Err("ONECAT_M5_RECUR must be 0 or 1"),
        }
    }

    /// Split-save can turn one prompt into two different lengths.
    pub fn for_step(self, rows: i32, sequences: i32, snapshots: bool) -> Self {
        match (self, rows, sequences, snapshots) {
            (Self::Recur, 65..=4096, 1, false) => Self::Recur,
            (Self::Gdpp, 300 | 1024 | 4096, 1, false) => Self::Gdpp,
            _ => Self::Standard,
        }
    }
}

impl crate::SM70ExecutionPlan {
    /// Resolve both prompt opt-ins once for all Mistral 5 ranks.
    pub fn gdp_prompt(&self) -> anyhow::Result<GdpPrompt> {
        static PATH: std::sync::OnceLock<Result<GdpPrompt, &'static str>> =
            std::sync::OnceLock::new();
        let path = PATH
            .get_or_init(|| {
                GdpPrompt::parse(
                    std::env::var_os("ONECAT_M5_GDPP").as_deref(),
                    std::env::var_os("ONECAT_M5_RECUR").as_deref(),
                )
            })
            .map_err(anyhow::Error::msg)?;
        anyhow::ensure!(
            path == GdpPrompt::Standard || (self.sm_version == "SM70" && self.tp_size == 4),
            "ONECAT_M5_GDPP and ONECAT_M5_RECUR require SM70 TP4"
        );
        Ok(path)
    }
}

fn parse_moe_beside(value: Option<&str>) -> anyhow::Result<bool> {
    match value {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(v) => anyhow::bail!("ONECAT_M5_MOE_BESIDE must be 0 or 1, got {v:?}"),
    }
}

fn parse_peer_prompt(value: Option<&std::ffi::OsStr>) -> Result<bool, &'static str> {
    match value {
        None => Ok(false),
        Some(v) if v == "0" => Ok(false),
        Some(v) if v == "1" => Ok(true),
        Some(_) => Err("ONECAT_M5_PATTN must be 0 or 1"),
    }
}

impl crate::SM70ExecutionPlan {
    pub fn peer_prompt(&self) -> anyhow::Result<bool> {
        static ENABLED: std::sync::OnceLock<Result<bool, &'static str>> =
            std::sync::OnceLock::new();
        let enabled = ENABLED
            .get_or_init(|| parse_peer_prompt(std::env::var_os("ONECAT_M5_PATTN").as_deref()))
            .map_err(anyhow::Error::msg)?;
        anyhow::ensure!(
            !enabled
                || (self.sm_version == "SM70"
                    && self.tp_size == 4
                    && self.dcp_size == 4
                    && self.block_size == 16),
            "ONECAT_M5_PATTN=1 requires SM70 TP4 DCP4 and 16-token pages"
        );
        Ok(enabled)
    }

    /// Resolve the prompt-only opt-in when creating the Mistral 5 ranks.
    pub fn share_prompt_picks(&self) -> anyhow::Result<bool> {
        static SWITCH: std::sync::OnceLock<Result<bool, &'static str>> = std::sync::OnceLock::new();
        let enabled = *SWITCH
            .get_or_init(
                || match std::env::var_os("ONECAT_M5_PATT_SHARE").as_deref() {
                    None => Ok(false),
                    Some(v) if v == "0" => Ok(false),
                    Some(v) if v == "1" => Ok(true),
                    Some(_) => Err("ONECAT_M5_PATT_SHARE must be 0 or 1"),
                },
            )
            .as_ref()
            .map_err(anyhow::Error::msg)?;
        anyhow::ensure!(
            !enabled
                || (self.sm_version == "SM70"
                    && self.tp_size == 4
                    && self.dcp_size == 4
                    && self.block_size == 16),
            "ONECAT_M5_PATT_SHARE=1 requires SM70 TP4 DCP4 and 16-token pages"
        );
        Ok(enabled)
    }
}

fn parse_slim_attention(value: Option<&std::ffi::OsStr>) -> Result<bool, &'static str> {
    match value {
        None => Ok(false),
        Some(v) if v == "0" => Ok(false),
        Some(v) if v == "1" => Ok(true),
        _ => Err("ONECAT_M5_ATTN_SLIM must be 0 or 1"),
    }
}

impl EngineConfig {
    /// Resolve the experimental Mistral 5 schedule once, before creating ranks.
    pub(crate) fn moe_beside(&self) -> anyhow::Result<bool> {
        let enabled = match std::env::var("ONECAT_M5_MOE_BESIDE") {
            Ok(v) => parse_moe_beside(Some(&v))?,
            Err(std::env::VarError::NotPresent) => parse_moe_beside(None)?,
            Err(e) => return Err(e.into()),
        };
        anyhow::ensure!(
            !enabled || self.tp_size == 4,
            "ONECAT_M5_MOE_BESIDE=1 requires TP4"
        );
        Ok(enabled)
    }

    /// Resolve once for all ranks, before weight loading or graph capture.
    pub(crate) fn mxfp4_shared_scale() -> anyhow::Result<bool> {
        static ENABLED: std::sync::OnceLock<Result<bool, &'static str>> =
            std::sync::OnceLock::new();
        ENABLED
            .get_or_init(|| match std::env::var("ONECAT_M5_PEXP").as_deref() {
                Err(std::env::VarError::NotPresent) | Ok("0") => Ok(false),
                Ok("1") => Ok(true),
                _ => Err("ONECAT_M5_PEXP must be 0 or 1"),
            })
            .map_err(anyhow::Error::msg)
    }

    /// The one shape the prompt expert kernels of XPP and EXPERTS are built for.
    fn mxfp4_tp4_experts(&self, arch: &str, model: &crate::ModelConfig) -> bool {
        arch == "sm70"
            && model.family == crate::ModelFamily::Mistral5
            && model.quant_scheme == crate::QuantScheme::Mxfp4
            && self.tp_size == 4
            && (model.moe_latent_dim, model.moe_intermediate_size) == (768, 4096)
            && (model.num_experts_per_tok, model.num_experts) == (10, 512)
    }

    /// Both multiplies of a routed expert in one block, for prompt chunks.
    pub(crate) fn mxfp4_experts(
        &self,
        arch: &str,
        model: &crate::ModelConfig,
    ) -> anyhow::Result<bool> {
        if !self.mxfp4_tp4_experts(arch, model) {
            return Ok(false);
        }
        static VALUE: std::sync::OnceLock<Option<std::ffi::OsString>> = std::sync::OnceLock::new();
        match VALUE
            .get_or_init(|| std::env::var_os("ONECAT_M5_EXPERTS"))
            .as_deref()
        {
            None => Ok(false),
            Some(v) if v == "0" => Ok(false),
            Some(v) if v == "1" => Ok(true),
            _ => anyhow::bail!("ONECAT_M5_EXPERTS must be 0 or 1"),
        }
    }

    pub(crate) fn mxfp4_xpp(&self, arch: &str, model: &crate::ModelConfig) -> anyhow::Result<bool> {
        if !self.mxfp4_tp4_experts(arch, model) {
            return Ok(false);
        }
        static VALUE: std::sync::OnceLock<Option<std::ffi::OsString>> = std::sync::OnceLock::new();
        match VALUE
            .get_or_init(|| std::env::var_os("ONECAT_M5_XPP"))
            .as_deref()
        {
            None => Ok(false),
            Some(v) if v == "0" => Ok(false),
            Some(v) if v == "1" => Ok(true),
            _ => anyhow::bail!("ONECAT_M5_XPP must be 0 or 1"),
        }
    }

    /// Resolve the opt-in once, when making the Mistral 5 execution plan.
    pub(crate) fn gdp_single(&self, arch: Option<crate::ArchBackend>) -> anyhow::Result<bool> {
        use std::sync::OnceLock;
        static SWITCH: OnceLock<Option<std::ffi::OsString>> = OnceLock::new();
        let value = SWITCH.get_or_init(|| std::env::var_os("ONECAT_M5_STATE_ONE"));
        match value {
            None => Ok(false),
            Some(v) if v == "0" => Ok(false),
            Some(v) if v == "1" => {
                anyhow::ensure!(
                    self.tp_size == 4 && arch == Some(crate::ArchBackend::Sm70),
                    "ONECAT_M5_STATE_ONE=1 requires TP4 on Volta"
                );
                Ok(true)
            }
            Some(_) => anyhow::bail!("ONECAT_M5_STATE_ONE must be 0 or 1"),
        }
    }

    pub(crate) fn slim_attention(&self) -> anyhow::Result<bool> {
        static SWITCH: std::sync::OnceLock<Result<bool, &'static str>> = std::sync::OnceLock::new();
        let enabled = SWITCH.get_or_init(|| {
            parse_slim_attention(std::env::var_os("ONECAT_M5_ATTN_SLIM").as_deref())
        });
        enabled
            .map(|on| on && self.tp_size == 4)
            .map_err(anyhow::Error::msg)
    }

    pub fn world_size(&self) -> usize {
        self.tp_size * self.pp_size
    }

    pub fn resolved_devices(&self) -> Vec<i32> {
        if self.devices.is_empty() {
            // Each pipeline stage node owns `tp_size` local GPUs (multi-node PPxTP).
            (0..self.tp_size as i32).collect()
        } else {
            self.devices.clone()
        }
    }

    pub fn effective_served_name(&self) -> String {
        if let Some(ref name) = self.served_name {
            return name.clone();
        }
        self.model_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("1cat-model")
            .to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beside_is_opt_in_and_rejects_unknown_values() {
        assert!(!parse_moe_beside(None).unwrap());
        assert!(!parse_moe_beside(Some("0")).unwrap());
        assert!(parse_moe_beside(Some("1")).unwrap());
        assert!(parse_moe_beside(Some("")).is_err());
        assert!(parse_moe_beside(Some("2")).is_err());
    }

    #[test]
    fn peer_prompt_is_opt_in() {
        assert_eq!(parse_peer_prompt(None), Ok(false));
        assert_eq!(parse_peer_prompt(Some("0".as_ref())), Ok(false));
        assert_eq!(parse_peer_prompt(Some("1".as_ref())), Ok(true));
        assert!(parse_peer_prompt(Some("".as_ref())).is_err());
        assert!(parse_peer_prompt(Some("2".as_ref())).is_err());
    }

    #[test]
    fn attention_slim_is_opt_in() {
        assert_eq!(parse_slim_attention(None), Ok(false));
        assert_eq!(parse_slim_attention(Some("0".as_ref())), Ok(false));
        assert_eq!(parse_slim_attention(Some("1".as_ref())), Ok(true));
        assert!(parse_slim_attention(Some("".as_ref())).is_err());
        assert!(parse_slim_attention(Some("2".as_ref())).is_err());
    }

    #[test]
    fn kv_codec_parsing_and_geometry_invariants() {
        assert_eq!(KvCodecKind::parse_str("fp16").unwrap(), KvCodecKind::Fp16);
        assert_eq!(KvCodecKind::parse_str("F16").unwrap(), KvCodecKind::Fp16);
        assert_eq!(
            KvCodecKind::parse_str("int8").unwrap(),
            KvCodecKind::Int8PerTokenHead
        );
        assert_eq!(
            KvCodecKind::parse_str("int8_per_token_head").unwrap(),
            KvCodecKind::Int8PerTokenHead
        );
        assert_eq!(KvCodecKind::parse_str("fp8").unwrap(), KvCodecKind::Fp8E4m3);
        assert_eq!(
            KvCodecKind::parse_str("nvfp4").unwrap(),
            KvCodecKind::Nvfp4Planar
        );
        assert_eq!(
            KvCodecKind::parse_str("fp4").unwrap(),
            KvCodecKind::Nvfp4Planar
        );
        assert!(KvCodecKind::parse_str("int2").is_err());

        assert_eq!(KvCodecKind::Fp16.bytes_per_elem_x2(), 4);
        assert!(!KvCodecKind::Fp16.has_scales());
        assert_eq!(KvCodecKind::Int8PerTokenHead.bytes_per_elem_x2(), 2);
        assert!(KvCodecKind::Int8PerTokenHead.has_scales());
        assert_eq!(KvCodecKind::Fp8E4m3.bytes_per_elem_x2(), 2);
        assert!(KvCodecKind::Fp8E4m3.has_scales());
        assert_eq!(KvCodecKind::Nvfp4Planar.bytes_per_elem_x2(), 1);
        assert!(KvCodecKind::Nvfp4Planar.has_scales());
        assert_eq!(
            KvCodecKind::parse_str("tq4_nc").unwrap(),
            KvCodecKind::Tq4Nc
        );
        assert_eq!(KvCodecKind::parse_str("tq4").unwrap(), KvCodecKind::Tq4Nc);
        assert_eq!(KvCodecKind::Tq4Nc.bytes_per_elem_x2(), 1);
        assert!(KvCodecKind::Tq4Nc.has_scales());
        assert_eq!(KvCodecKind::Tq4Nc.to_ffi(), OnecatKvCodec::ONECAT_KV_TQ4_NC);

        assert_eq!(KvCodecKind::Fp16.to_ffi(), OnecatKvCodec::ONECAT_KV_FP16);
        assert_eq!(
            KvCodecKind::Int8PerTokenHead.to_ffi(),
            OnecatKvCodec::ONECAT_KV_INT8_PER_TOKEN_HEAD
        );
        assert_eq!(
            KvCodecKind::Fp8E4m3.to_ffi(),
            OnecatKvCodec::ONECAT_KV_FP8_E4M3
        );
        assert_eq!(
            KvCodecKind::Nvfp4Planar.to_ffi(),
            OnecatKvCodec::ONECAT_KV_NVFP4_PLANAR
        );
    }

    #[test]
    fn gdpp_requires_explicit_opt_in() {
        use std::ffi::OsStr;
        assert_eq!(super::parse_gdpp(None), Ok(false));
        assert_eq!(super::parse_gdpp(Some(OsStr::new("0"))), Ok(false));
        assert_eq!(super::parse_gdpp(Some(OsStr::new("1"))), Ok(true));
        assert!(super::parse_gdpp(Some(OsStr::new("true"))).is_err());
    }

    #[test]
    fn recur_only_serves_one_prompt_without_snapshots() {
        use super::GdpPrompt::{self, Gdpp, Recur, Standard};
        use std::ffi::OsStr;
        let on = Some(OsStr::new("1"));
        let off = Some(OsStr::new("0"));
        let invalid = Some(OsStr::new("true"));
        assert_eq!(GdpPrompt::parse(None, None), Ok(Standard));
        assert_eq!(GdpPrompt::parse(off, off), Ok(Standard));
        assert_eq!(GdpPrompt::parse(on, off), Ok(Gdpp));
        assert_eq!(GdpPrompt::parse(on, None), Ok(Gdpp));
        assert_eq!(GdpPrompt::parse(None, on), Ok(Recur));
        assert_eq!(GdpPrompt::parse(on, on), Ok(Recur));
        assert!(GdpPrompt::parse(on, invalid).is_err());
        assert!(GdpPrompt::parse(invalid, on).is_err());
        for n in 0..=4097 {
            assert_eq!(Standard.for_step(n, 1, false), Standard);
            assert_eq!(Recur.for_step(n, 2, false), Standard);
            assert_eq!(Recur.for_step(n, 1, true), Standard);
            assert_eq!(Recur.for_step(n, 1, false) == Recur, n > 64 && n < 4097);
            assert_eq!(
                Gdpp.for_step(n, 1, false) == Gdpp,
                [300, 1024, 4096].contains(&n)
            );
        }
    }

    #[test]
    fn engine_config_defaults_and_topology_helpers() {
        let mut cfg = EngineConfig::default();
        assert_eq!(cfg.tp_size, 4);
        assert_eq!(cfg.pp_size, 1);
        assert_eq!(cfg.prefill_chunk, 4096);
        assert!(cfg.enable_prefix_cache);
        assert_eq!(cfg.hicache_cpu_gb, 0.0);
        assert!(cfg.spec_dynamic);
        assert_eq!(cfg.world_size(), 4);
        assert_eq!(cfg.resolved_devices(), vec![0, 1, 2, 3]);
        assert_eq!(cfg.effective_served_name(), "1cat-model");

        cfg.pp_size = 4;
        assert_eq!(cfg.world_size(), 16);
        assert_eq!(cfg.resolved_devices(), vec![0, 1, 2, 3]);

        cfg.devices = vec![2, 3];
        assert_eq!(cfg.resolved_devices(), vec![2, 3]);

        cfg.model_path = PathBuf::from("/mnt/models/Qwen4-35B-A3B-FP8");
        assert_eq!(cfg.effective_served_name(), "Qwen4-35B-A3B-FP8");
        cfg.served_name = Some("custom-qwen4".to_string());
        assert_eq!(cfg.effective_served_name(), "custom-qwen4");
    }
}
