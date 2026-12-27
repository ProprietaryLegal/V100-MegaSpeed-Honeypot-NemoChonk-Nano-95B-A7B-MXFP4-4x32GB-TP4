// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Dense weights at fewer than 16 bits, two switches, both off unless set:
//!
//! `ONECAT_M5_DENSE8`. The checkpoint stores 112 matrices (attention, index query, dense layers, shared experts, drafter
//! input) in BF16 beside a `qscale_weight`; the maker rounds them to MXFP8 when the model is loaded.
//!   `round`  rounds them on the card before anything reads them, so prompts and writing use the same weights, and
//!            changes no kernel: it shows what the rounding does to the answers;
//!   `rows`   also reads those that stand alone at 8 bits, 2 to 16 rows, with 1Cat's own FP8 kernel;
//!   `1`      also packs all of them at 8 bits for 1 to 32 rows.
//! `ONECAT_M5_DENSE12=1` packs the state-space input, router and down matrices, the index's and the head at 12 bits for 1
//! to 32 rows. Every weight comes back as it was, so the results are the bytes of the 16-bit kernels.

use std::collections::HashMap;
use std::ptr;

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDensePackedSpec, OnecatDtype, OnecatGemmFp8Desc,
    OnecatQuantLayout, OnecatStream, Session,
};
use onecat_weights::WeightArena;
use tracing::info;

use crate::LinearWeight;

use super::m8_pack::{PackedFp16M8, forward_m8_packed, forward_m8_packed_relu2};

/// Inputs of a row that share a scale.
const BLOCK_K: i32 = 32;
const SCALES: &str = ".qscale_weight";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    AsStored,
    Rounded,
    Rows,
    Packed,
}

fn parse_mode(value: Option<&str>) -> Result<Mode> {
    match value.map(str::trim) {
        None | Some("" | "0") => Ok(Mode::AsStored),
        Some("round") => Ok(Mode::Rounded),
        Some("rows") => Ok(Mode::Rows),
        Some("1") => Ok(Mode::Packed),
        Some(other) => bail!("ONECAT_M5_DENSE8={other}: expected 0, round, rows or 1"),
    }
}

fn parse_twelve(value: Option<&str>) -> Result<bool> {
    match value.map(str::trim) {
        None | Some("" | "0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => bail!("ONECAT_M5_DENSE12={other}: expected 0 or 1"),
    }
}

pub(super) struct Dense {
    /// The maker's scales of the matrices that were rounded, by the address of their weights.
    scales: HashMap<u64, DevicePtr>,
    mode: Mode,
    twelve: bool,
}

/// Rows of a matrix that follow each other (or, for `by_k`, inputs beside each other).
#[derive(Debug, Clone, Copy)]
pub(super) struct Part {
    pub(super) weight: DevicePtr,
    pub(super) count: i32,
}

/// How a matrix is packed: its shape and formats.
#[derive(Debug, Clone, Copy)]
pub(super) struct Packing {
    n: i32,
    k: i32,
    tile: i32,
    split_n: i32,
    split_k: i32,
    format0: i32,
    format1: i32,
}

impl Packing {
    /// For the multiply: no sources, only what is packed.
    #[inline]
    pub(super) fn spec(&self) -> OnecatDensePackedSpec {
        OnecatDensePackedSpec {
            weights: ptr::null(),
            scales: ptr::null(),
            counts: ptr::null(),
            num_srcs: 0,
            by_k: 0,
            n: self.n,
            k: self.k,
            tile: self.tile,
            split_n: self.split_n,
            split_k: self.split_k,
            format0: self.format0,
            format1: self.format1,
        }
    }
}

/// The first run of equal formats, its length, and the format of the rest. An error if there is a third run.
fn two_runs(parts: &[(i32, i32)]) -> Result<(i32, i32, i32)> {
    let Some(&(_, first)) = parts.first() else {
        bail!("Mistral5: nothing to pack");
    };
    let below = parts.iter().take_while(|p| p.1 == first);
    let (len, split) = (below.clone().count(), below.map(|p| p.0).sum());
    let second = parts.get(len).map_or(first, |p| p.1);
    ensure!(
        parts[len..].iter().all(|p| p.1 == second),
        "Mistral5: more than two formats in one matrix: {parts:?}"
    );
    Ok((split, first, second))
}

impl Dense {
    /// Reads the switches and, if the maker's rounding is asked for, rounds every matrix of the arena that has scales. Must run before any copy of
    /// a weight is made.
    pub(super) fn prepare(
        sess: &Session,
        arena: &WeightArena,
        rank: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let mode = parse_mode(std::env::var("ONECAT_M5_DENSE8").ok().as_deref())?;
        let twelve = parse_twelve(std::env::var("ONECAT_M5_DENSE12").ok().as_deref())?;
        if twelve && rank == 0 {
            info!(
                "ONECAT_M5_DENSE12: state-space, router, down and head weights packed at 12 bits"
            );
        }
        if mode == Mode::AsStored {
            return Ok(Self {
                scales: HashMap::new(),
                mode,
                twelve,
            });
        }
        let bad = sess.alloc_zeroed(4, stream)?;
        let mut names: Vec<&str> = arena
            .tensors
            .keys()
            .filter_map(|name| name.strip_suffix(SCALES))
            .collect();
        names.sort_unstable();
        let mut scales = HashMap::with_capacity(names.len());
        for name in &names {
            let (sm, sp) = arena.get(&format!("{name}{SCALES}"))?;
            let (wm, wp) = arena.get(&format!("{name}.weight"))?;
            let (&[n, k], &[sn, sk]) = (wm.shape.as_slice(), sm.shape.as_slice()) else {
                bail!("Mistral5 '{name}' and its scales must have two dimensions");
            };
            ensure!(
                wm.dtype == OnecatDtype::ONECAT_DTYPE_FP16
                    && sm.dtype == OnecatDtype::ONECAT_DTYPE_FP32
                    && sn == n
                    && sk * i64::from(BLOCK_K) == k,
                "Mistral5 '{name}': weights {:?} {n}x{k} do not go with scales {:?} {sn}x{sk}",
                wm.dtype,
                sm.dtype,
            );
            let (weight, scale) = (DevicePtr::from_raw(wp), DevicePtr::from_raw(sp));
            ops_linear::mxfp8_round_fp16(
                DeviceMutPtr::from_raw_u64(weight.as_u64()),
                scale,
                DeviceMutPtr::null(),
                DeviceMutPtr::from_buf(&bad),
                i32::try_from(n)?,
                i32::try_from(k)?,
                stream,
            )?;
            scales.insert(weight.as_u64(), scale);
        }
        ensure!(
            !scales.is_empty(),
            "ONECAT_M5_DENSE8 is set, but the pack holds no matrix with 8-bit scales"
        );
        let mut refused = [0u32];
        bad.copy_to_host_slice(&mut refused, stream)?;
        ops_mem::stream_sync(stream)?;
        ensure!(
            refused[0] == 0,
            "Mistral5: {} weights whose scale is no power of two or whose value is no number",
            refused[0]
        );
        if rank == 0 {
            info!(
                matrices = scales.len(),
                ?mode,
                "ONECAT_M5_DENSE8: rounded to the maker's MXFP8"
            );
        }
        Ok(Self {
            scales,
            mode,
            twelve,
        })
    }

    /// For a matrix that stays at 16 bits whatever the switches say.
    pub(super) fn as_stored() -> Self {
        Self {
            scales: HashMap::new(),
            mode: Mode::AsStored,
            twelve: false,
        }
    }

    /// `copy` holds the matrix at `original`: it has the same scales.
    pub(super) fn copied(&mut self, original: DevicePtr, copy: DevicePtr) {
        if let Some(&s) = self.scales.get(&original.as_u64()) {
            self.scales.insert(copy.as_u64(), s);
        }
    }

    /// The bits a matrix is packed at for up to 32 rows.
    pub(super) fn bits(&self, weight: DevicePtr) -> i32 {
        if self.scales.contains_key(&weight.as_u64()) {
            if self.mode == Mode::Packed { 8 } else { 16 }
        } else if self.twelve {
            12
        } else {
            16
        }
    }

    /// Bytes to set aside for a packed matrix of `parts` (count, bits): its weights, eight bytes of header for each
    /// row and split of k, and 64 KiB for the steps that are kept whole.
    pub(super) fn room(parts: &[(i32, i32)], other: i32, tile: i32) -> usize {
        let weights: usize = parts
            .iter()
            .map(|&(count, bits)| (count as usize) * (other as usize) * (bits as usize) / 8)
            .sum();
        if parts.iter().all(|p| p.1 == 16) {
            return weights;
        }
        weights
            + parts.iter().map(|p| p.0 as usize).sum::<usize>() * (256 / tile as usize) * 8
            + 65536
    }

    /// Packs `parts` at the bits of [`Self::bits`], or `None` if all stay at 16: then 1Cat's own packing serves.
    /// `by_k` lays two parts beside each other, zeros behind them up to `k`; there the second stays at 16 bits.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pack(
        &self,
        sess: &Session,
        parts: &[Part],
        by_k: bool,
        (n, k): (i32, i32),
        (tile, warps): (i32, i32),
        stream: OnecatStream,
    ) -> Result<Option<(DeviceBuffer, Packing)>> {
        let mut bits: Vec<(i32, i32)> = parts
            .iter()
            .map(|p| (p.count, self.bits(p.weight)))
            .collect();
        if by_k {
            bits.iter_mut().filter(|b| b.1 == 12).for_each(|b| b.1 = 16);
        }
        if bits.iter().all(|b| b.1 == 16) {
            return Ok(None);
        }
        ensure!(
            warps == 8,
            "Mistral5: no kernel packs {n}x{k} at fewer than 16 bits; unset ONECAT_M5_DENSE8 and ONECAT_M5_DENSE12"
        );
        let (split, format0, format1) = two_runs(&bits)?;
        let weights: Vec<_> = parts.iter().map(|p| p.weight.as_ptr()).collect();
        let scales: Vec<_> = parts
            .iter()
            .map(|p| {
                self.scales
                    .get(&p.weight.as_u64())
                    .map_or(ptr::null(), |s| s.as_ptr())
            })
            .collect();
        let counts: Vec<i32> = parts.iter().map(|p| p.count).collect();
        let whole = format0 == format1;
        let packing = Packing {
            n,
            k,
            tile,
            split_n: if by_k || whole { n } else { split },
            split_k: if by_k && !whole { split } else { k },
            format0,
            format1,
        };
        let spec = OnecatDensePackedSpec {
            weights: weights.as_ptr(),
            scales: scales.as_ptr(),
            counts: counts.as_ptr(),
            num_srcs: i32::try_from(parts.len())?,
            by_k: i32::from(by_k),
            ..packing.spec()
        };
        let factors = sess.alloc_buffer((n as usize) * 4)?;
        let totals = sess.alloc_buffer(8)?;
        let read_totals = || -> Result<[u32; 2]> {
            let mut t = [0u32; 2];
            totals.copy_to_host_slice(&mut t, stream)?;
            ops_mem::stream_sync(stream)?;
            Ok(t)
        };
        ops_linear::dense_packed_measure(
            &spec,
            DeviceMutPtr::from_buf(&factors),
            DeviceMutPtr::from_buf(&totals),
            stream,
        )?;
        let [records, refused] = read_totals()?;
        ensure!(
            refused == 0,
            "Mistral5: a {n}x{k} matrix holds {refused} rows or paths that {format0} and {format1} bits cannot keep"
        );
        let bytes = ops_linear::dense_packed_bytes(&spec, records)?;
        let packed = sess.alloc_buffer(bytes)?;
        ops_linear::dense_packed_pack(
            &spec,
            DevicePtr::from_buf(&factors),
            DeviceMutPtr::from_buf(&totals),
            DeviceMutPtr::from_buf(&packed),
            bytes,
            records,
            stream,
        )?;
        let written = read_totals()?;
        ensure!(
            written == [records, 0],
            "Mistral5: packing a {n}x{k} matrix wrote {written:?}, measured {records} records"
        );
        Ok(Some((packed, packing)))
    }

    /// Bytes [`Self::codes_of`] will take for `w`.
    pub(super) fn bytes_of(&self, w: &LinearWeight) -> usize {
        match *w {
            LinearWeight::Fp16 { weight, n, k }
                if self.mode == Mode::Rows && self.scales.contains_key(&weight.as_u64()) =>
            {
                (n as usize) * (k as usize)
            }
            _ => 0,
        }
    }

    /// The codes of a rounded matrix, or `None` if it is not read at 8 bits.
    pub(super) fn codes_of(
        &self,
        sess: &Session,
        w: &LinearWeight,
        stream: OnecatStream,
    ) -> Result<Option<Mxfp8Rows>> {
        let LinearWeight::Fp16 { weight, n, k } = *w else {
            return Ok(None);
        };
        let Some(&scales) = self
            .scales
            .get(&weight.as_u64())
            .filter(|_| self.mode == Mode::Rows)
        else {
            return Ok(None);
        };
        let codes = sess.alloc_buffer((n as usize) * (k as usize))?;
        let bad = sess.alloc_zeroed(4, stream)?;
        // Rounding a rounded weight changes nothing.
        ops_linear::mxfp8_round_fp16(
            DeviceMutPtr::from_raw_u64(weight.as_u64()),
            scales,
            DeviceMutPtr::from_buf(&codes),
            DeviceMutPtr::from_buf(&bad),
            n,
            k,
            stream,
        )
        .context("Mistral5 8-bit codes")?;
        ops_mem::stream_sync(stream)?;
        Ok(Some(Mxfp8Rows { codes, scales }))
    }
}

/// E4M3 codes `[n, k]` in row order and their FP32 scales `[n, k / 32]`.
pub(super) struct Mxfp8Rows {
    codes: DeviceBuffer,
    scales: DevicePtr,
}

impl Mxfp8Rows {
    pub(super) fn bytes(&self) -> usize {
        self.codes.len()
    }
}

/// Rows the tensor-core FP8 kernel takes (`fp8_dense_tc.h`); one row, or more than 16, reads the FP16 copy.
fn eight_bit_rows(m: i32) -> bool {
    (2..=16).contains(&m)
}

/// `c = a w^T`, followed by the clamped squared ReLU if `clamp_limit` is given.
#[allow(clippy::too_many_arguments)]
pub(super) fn forward_dense_rows(
    sess: &Session,
    w: &PackedFp16M8,
    a: DevicePtr,
    c: DeviceMutPtr,
    m: i32,
    clamp_limit: Option<f32>,
    stream: OnecatStream,
) -> Result<()> {
    let Some(q) = w.eight.as_ref().filter(|_| eight_bit_rows(m)) else {
        return match clamp_limit {
            Some(limit) => forward_m8_packed_relu2(w, a, c, m, limit, stream),
            None => forward_m8_packed(w, a, c, m, stream),
        };
    };
    ops_linear::gemm_fp8(
        sess,
        &OnecatGemmFp8Desc {
            input: a.as_ptr(),
            weight_codes: q.codes.as_ptr(),
            weight_scales: q.scales.as_ptr(),
            output: c.as_mut_ptr(),
            m,
            n: w.n,
            k: w.k,
            block_n: 1,
            block_k: BLOCK_K,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR,
            ..Default::default()
        },
        stream,
    )?;
    match clamp_limit {
        Some(limit) => ops_norm::clamped_relu2_fp16(
            DevicePtr::from_raw_u64(c.as_u64()),
            c,
            i64::from(m) * i64::from(w.n),
            limit,
            stream,
        ),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switches_take_their_words() {
        for off in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert_eq!(parse_mode(off).unwrap(), Mode::AsStored);
        }
        assert_eq!(parse_mode(Some("round")).unwrap(), Mode::Rounded);
        assert_eq!(parse_mode(Some("rows")).unwrap(), Mode::Rows);
        assert_eq!(parse_mode(Some("1")).unwrap(), Mode::Packed);
        for wrong in ["2", "true", "on", "ROUND"] {
            assert!(parse_mode(Some(wrong)).is_err(), "{wrong}");
            assert!(parse_twelve(Some(wrong)).is_err(), "{wrong}");
        }
    }

    #[test]
    fn a_matrix_has_at_most_two_formats() {
        // Router and down at 12 bits above the shared expert's first matrix at 8.
        assert_eq!(
            two_runs(&[(768, 12), (512, 12), (1024, 8)]).unwrap(),
            (1280, 12, 8)
        );
        assert_eq!(two_runs(&[(4640, 12)]).unwrap(), (4640, 12, 12));
        assert!(two_runs(&[(16, 8), (16, 12), (16, 8)]).is_err());
        assert!(two_runs(&[]).is_err());
    }

    #[test]
    fn room_is_by_the_bits() {
        // 16 bits: the plain matrix. 12: three quarters of it, 16 headers of 8 bytes a row at tile 16, 64 KiB.
        assert_eq!(Dense::room(&[(4640, 16)], 3072, 16), 4640 * 3072 * 2);
        assert_eq!(
            Dense::room(&[(4640, 12)], 3072, 16),
            4640 * 4608 + 4640 * 128 + 65536
        );
    }

    #[test]
    fn eight_bits_serve_two_to_sixteen_rows() {
        let served: Vec<i32> = (0..=33).filter(|&m| eight_bit_rows(m)).collect();
        assert_eq!(served, (2..=16).collect::<Vec<_>>());
    }
}
