// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Overlap the independent shortcut path with packed GDP, up to local W2.
//! All communication, including the first read of W2 partials, stays on main.

use anyhow::Result;
use onecat_ops::linear as ops_linear;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatGemmFp16M8PackedDesc, OnecatStream,
    Session, Stream, stream_wait_event,
};

use super::m8_pack::PackedFp16M8;
use super::moe::{can_fuse_route_sum_ar, can_fuse_router_plan};
use super::packed_switches::weight_load;
use super::types::{
    Mistral5BlockWeights, Mistral5ExecView, Mistral5FfnWeights, Mistral5LatentMoEWeights,
    Mistral5MixerWeights,
};

const LATENT: i32 = 768;
const EXPERTS: i32 = 512;
const SHARED: i32 = 1024;
const HIDDEN: i32 = 3072;

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Schedule {
    Off,
    Recording,
    NoGraph,
    Overlap,
}

impl Schedule {
    pub(super) fn resolve(requested: bool, recording: bool, graphs: bool) -> Self {
        match (requested, recording, graphs) {
            (false, _, _) => Self::Off,
            (true, true, _) => Self::Recording,
            (true, false, false) => Self::NoGraph,
            (true, false, true) => Self::Overlap,
        }
    }
}

/// One stream and two untimed events per main rank. Graph capture records
/// the fork and join as dependencies, with no host waits or allocations.
pub(super) struct Beside {
    side: Stream,
    fork: Event,
    join: Event,
}

impl Beside {
    pub(super) fn new(sess: &Session) -> Result<Self> {
        Ok(Self {
            side: Stream::new(sess, false)?,
            fork: Event::new(sess, false)?,
            join: Event::new(sess, false)?,
        })
    }

    fn run(
        &self,
        main: OnecatStream,
        order: Order,
        mixer: impl FnOnce() -> Result<()>,
        route: impl FnOnce(OnecatStream) -> Result<()>,
    ) -> Result<()> {
        self.fork.record(main)?;
        self.side.wait_event(&self.fork)?;
        let side = self.side.raw();
        let work = match order {
            Order::RouteFirst => route(side).and_then(|()| mixer()),
            Order::MixerFirst => mixer().and_then(|()| route(side)),
        };
        // Rejoin even on a launch error before releasing scratch to the caller.
        self.join.record(side)?;
        stream_wait_event(main, &self.join)?;
        work
    }
}

/// Submission order in the two-block replay. Both branches start at the same fork.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Order {
    RouteFirst,
    MixerFirst,
}

impl Order {
    pub(super) fn for_rows(rows: i32) -> Option<Self> {
        match rows {
            1..=4 => Some(Self::RouteFirst),
            8 | 12 => Some(Self::MixerFirst),
            _ => None,
        }
    }
}

/// A complete tile boundary in the existing [latent, gate, shared W1] weight.
/// Repacking W1 alone would choose tile 8 and change the reduction order.
pub(super) struct Split(usize);

impl Split {
    pub(super) fn checked(n: i32, k: i32, tile: i32, warps: i32, bytes: usize) -> Option<Self> {
        if (n, k, tile, warps) != (LATENT + EXPERTS + SHARED, HIDDEN, 16, 8)
            || bytes < ((LATENT + EXPERTS + SHARED) * HIDDEN * 2) as usize
        {
            return None;
        }
        Some(Self(((LATENT + EXPERTS) * HIDDEN * 2) as usize))
    }

    pub(super) fn shared_offset(&self) -> usize {
        self.0
    }
}

struct Projections<'a> {
    w: &'a PackedFp16M8,
    split: Split,
    rows: i32,
}

impl<'a> Projections<'a> {
    fn checked(w: &'a PackedFp16M8, rows: i32) -> Option<Self> {
        Some(Self {
            w,
            split: Split::checked(w.n, w.k, w.tile, w.warps, w.buf.len())?,
            rows,
        })
    }

    fn shared_w1(
        &self,
        input: &DeviceBuffer,
        output: &DeviceBuffer,
        limit: f32,
        stream: OnecatStream,
    ) -> Result<()> {
        let w = self.w;
        let desc = OnecatGemmFp16M8PackedDesc {
            a: input.as_ptr(),
            w_packed: DevicePtr::from_buf_offset(&w.buf, self.split.shared_offset()).as_ptr(),
            c: output.as_mut_ptr(),
            m: self.rows,
            n: SHARED,
            k: w.k,
            tile: w.tile,
            warps: w.warps,
            alpha: 1.0,
            weight_load: weight_load(),
            clamp_limit: if limit <= 0.0 { -1.0 } else { limit },
            ..Default::default()
        };
        ops_linear::gemm_fp16_m8_packed(&desc, stream)
    }

    fn down_gate(
        &self,
        input: &DeviceBuffer,
        latent: &DeviceBuffer,
        logits: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let w = self.w;
        let outputs = [latent.as_mut_ptr(), logits.as_mut_ptr()];
        let widths = [LATENT, EXPERTS];
        let desc = OnecatGemmFp16M8PackedDesc {
            a: input.as_ptr(),
            w_packed: w.buf.as_ptr(),
            outputs: outputs.as_ptr(),
            n_list: widths.as_ptr(),
            num_outs: 2,
            m: self.rows,
            n: LATENT + EXPERTS,
            k: w.k,
            tile: w.tile,
            warps: w.warps,
            alpha: 1.0,
            weight_load: weight_load(),
            out_fp32: 0b10,
            ..Default::default()
        };
        ops_linear::gemm_fp16_m8_packed_split(&desc, stream)
    }
}

pub(super) struct Job<'a> {
    queues: &'a Beside,
    comm: &'a Comm,
    moe: &'a Mistral5LatentMoEWeights,
    projections: Projections<'a>,
    up: &'a PackedFp16M8,
    order: Order,
}

impl Mistral5ExecView<'_> {
    /// The caller has established fused wide-residual decode on the main stream.
    /// DSA and unpacked GDP can use d_workspace, which belongs to the router
    /// between these two events. Only a pre-read shortcut is independent.
    pub(super) fn beside_job<'a>(
        &'a self,
        block: &'a Mistral5BlockWeights,
        comm: Option<&'a Comm>,
        rows: i32,
    ) -> Option<Job<'a>> {
        let (sh, sc) = (self.shared, self.scratch);
        let queues = sc.beside.as_ref()?;
        let order = Order::for_rows(rows)?;
        let (Mistral5MixerWeights::Gdp(gdp), Mistral5FfnWeights::LatentMoE(moe)) =
            (&block.mixer, &block.ffn)
        else {
            return None;
        };
        if self.split.is_some()
            || gdp.wqkv_gate_m8.is_none()
            || gdp.o_proj_m8.is_none()
            || moe.shortcut_read_logit.is_null()
            || moe.scale_mode != 0
            || (sh.ctx.tp_size, sh.ctx.hidden_size) != (4, HIDDEN)
            || (sh.moe_latent_dim, sh.num_experts, sh.top_k) != (LATENT, EXPERTS, 10)
            || (sh.shared_inter_local, sh.moe_inter_local) != (SHARED, 1024)
            || !can_fuse_router_plan(rows, sh.num_experts, sh.top_k)
            || !can_fuse_route_sum_ar(
                self.allow_fused_1stage_ar,
                rows,
                sh.top_k,
                sh.moe_latent_dim,
                sc.d_moe_normed.len(),
            )
        {
            return None;
        }
        let packed = moe.down_rep_cache.get()?.down_gate_shared_m8.as_ref()?;
        Some(Job {
            queues,
            comm: comm.filter(|c| c.has_nvlink_p2p())?,
            moe,
            projections: Projections::checked(packed, rows)?,
            up: moe.shared_up_m8.as_ref()?,
            order,
        })
    }

    pub(super) fn forward_beside(
        &self,
        job: Job<'_>,
        mixer_and_read: impl FnOnce() -> Result<()>,
        main: OnecatStream,
    ) -> Result<()> {
        let (sh, sc) = (self.shared, self.scratch);
        let rows = job.projections.rows;
        let mixer = || {
            mixer_and_read()?;
            job.projections
                .shared_w1(&sc.d_norm1, &sc.d_ffn_inter, sh.moe_clamp_limit, main)
        };
        let route = |side| {
            job.projections
                .down_gate(&sc.d_norm2, &sc.d_latent_full, &sc.d_router_logits, side)?;
            self.launch_routed(
                job.moe,
                DevicePtr::from_buf(&sc.d_latent_full),
                rows,
                true,
                true,
                &sc.d_workspace,
                side,
            )
        };
        job.queues.run(main, job.order, mixer, route)?;
        self.push_routes(job.comm, job.moe, rows, main)?;
        self.packed_moe_output(
            job.up,
            &sc.d_moe_out,
            DeviceMutPtr::from_buf(&sc.d_update),
            rows,
            main,
        )
    }
}

/// Run the engine's own capture API against layer 14 of a real TP4 pack. The
/// paired benchmark additionally checks GDP and experts across two blocks.
#[cfg(test)]
#[test]
#[ignore = "needs a V100 and ONECAT_TEST_PACK pointing at the four NemoChonk ranks"]
fn beside_graph_projection_bytes() -> Result<()> {
    use std::os::unix::fs::FileExt;
    use std::path::PathBuf;

    use onecat_ops::{GraphCache, stream_sync};
    use onecat_weights::{OnecwFile, f16_to_f32};

    use super::m8_pack::{forward_m8_packed_split_dual_a_relu2, pack_m8_triple};

    // This direct pack bypasses warmup, where the engine reads these options.
    super::packed_switches::read_switches()?;
    eprintln!("ONECAT_M5_NC_LOAD={}", weight_load());
    let root = PathBuf::from(std::env::var("ONECAT_TEST_PACK")?);
    let open = |rank| OnecwFile::open(&root.join(format!("rank{rank}.1cw")));
    let rank0 = open(0)?;
    let read = |file: &OnecwFile, name: &str| -> Result<Vec<u8>> {
        file.read_tensor_bytes(&format!("layers.14.{name}.weight"))?
            .ok_or_else(|| anyhow::anyhow!("missing {name}"))
    };
    let mut down = Vec::new();
    for r in 0..4 {
        down.extend(read(&open(r)?, "routed_expert_down_proj")?);
    }
    let gate = read(&rank0, "gate")?;
    let shared = read(&rank0, "shared_experts.w1")?;
    let embedding = rank0.tensor("embed_tokens.weight").unwrap();
    let start =
        rank0.header().data_offset + embedding.offset - rank0.manifest().file_data_offset_in_arena;
    let stride = 3072 * 2;
    let mut tokens = vec![0u8; 24 * stride];
    std::fs::File::open(rank0.path())?.read_exact_at(&mut tokens, start + 4096 * stride as u64)?;
    assert_eq!(down.len(), 768 * stride);
    assert_eq!(gate.len(), 512 * stride);
    assert_eq!(shared.len(), 1024 * stride);

    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let main = sess.compute_stream();
    let upload = |data: &[u8]| -> Result<DeviceBuffer> {
        let buf = sess.alloc_buffer(data.len())?;
        buf.copy_from_host_slice(data, main)?;
        stream_sync(main)?;
        Ok(buf)
    };
    let (d, g, w) = (upload(&down)?, upload(&gate)?, upload(&shared)?);
    let packed = pack_m8_triple(
        &sess,
        &super::dense::Dense::as_stored(),
        DevicePtr::from_buf(&d),
        768,
        DevicePtr::from_buf(&g),
        512,
        DevicePtr::from_buf(&w),
        1024,
        3072,
        main,
    )?
    .unwrap();
    let a = upload(&tokens[..12 * stride])?;
    let b = upload(&tokens[12 * stride..])?;
    let queues = Beside::new(&sess)?;
    let graphs = GraphCache::new(&sess)?;
    let latent = sess.alloc_buffer(12 * 768 * 2)?;
    let logits = sess.alloc_buffer(12 * 512 * 4)?;
    let w1 = sess.alloc_buffer(12 * 1024 * 2)?;
    let outputs = [&latent, &logits, &w1];
    let download = |n: usize| -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        for buf in outputs {
            let mut data = vec![0u8; buf.len() / 12 * n];
            buf.copy_to_host_slice(&mut data, main)?;
            stream_sync(main)?;
            assert!(data.iter().any(|&v| v != 0));
            bytes.extend(data);
        }
        Ok(bytes)
    };
    let sizes = [1, 2, 3, 4, 8, 12];
    for rows in sizes {
        let projection = Projections::checked(&packed, rows).unwrap();
        let order = Order::for_rows(rows).unwrap();
        graphs.begin_capture(main)?;
        queues.run(
            main,
            order,
            || projection.shared_w1(&b, &w1, 16.0, main),
            |side| projection.down_gate(&a, &latent, &logits, side),
        )?;
        graphs.end_capture(rows as u64, main)?;
    }
    for rows in sizes.into_iter().rev() {
        let n = rows as usize;
        forward_m8_packed_split_dual_a_relu2(
            &packed,
            DevicePtr::from_buf(&a),
            DevicePtr::from_buf(&b),
            1280,
            &outputs.map(DeviceMutPtr::from_buf),
            &[768, 512, 1024],
            2,
            16.0,
            rows,
            main,
        )?;
        let serial = download(n)?;
        for buf in outputs {
            buf.memset(255, main)?;
        }
        graphs.launch(rows as u64, main)?;
        let actual = download(n)?;
        anyhow::ensure!(serial == actual, "split differs from original at {n} rows");
        // Check the final gate row independently, including its FP32 stride.
        let to_float = |word: &[u8]| f16_to_f32(u16::from_le_bytes([word[0], word[1]]));
        let x = &tokens[(n - 1) * stride..n * stride];
        let last = n * 768 * 2 + (n - 1) * 512 * 4;
        let mut err = 0.0;
        let mut scale = 0.0;
        for (col, word) in gate
            .chunks_exact(stride)
            .zip(actual[last..].chunks_exact(4))
        {
            let expected = x
                .chunks_exact(2)
                .zip(col.chunks_exact(2))
                .map(|(a, b)| to_float(a) * to_float(b))
                .sum::<f32>();
            let got = f32::from_le_bytes(word.try_into()?);
            err += (expected - got).powi(2);
            scale += expected.powi(2);
        }
        let rel = (err / scale).sqrt();
        assert!(rel <= 0.003, "FP32 gate relative L2 {rel}");
        eprintln!(
            "{rows} rows, {} identical bytes, FP32 gate relative L2 {rel}",
            actual.len()
        );
    }
    Ok(())
}
