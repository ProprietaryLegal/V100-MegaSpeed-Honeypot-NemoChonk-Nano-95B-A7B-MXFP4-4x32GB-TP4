// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Writes what the layers of a real step read and make, for tests of single kernels on recorded data.
//!
//! Off unless `ONECAT_M5_RECORD=<folder>` is set. Only steps that run without a CUDA graph can be recorded, so a
//! round of four rows is recorded as a prompt whose last chunk has four tokens. A file is
//! `<folder>/n<rows>-c<step>-r<rank>/<block>-<name>.bin`, the raw bytes of the buffer, rows first.
//! Slow on purpose (every buffer waits for the card); never on while anything is timed.

use std::io::Write;
use std::path::PathBuf;
use std::sync::OnceLock;

use anyhow::{Context, Result};
use onecat_ops::mem::stream_sync;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};

/// A greedy single-chat recording. Each record starts with eight little-endian
/// i32s (base KV length, three proposals, four verified tokens), then three
/// FP16 post-norm hidden rows. Only D2D copies enter the draft graph.
pub(super) struct DraftRecorder {
    file: std::fs::File,
    states: DeviceBuffer,
    host: Vec<u8>,
}

impl DraftRecorder {
    pub(super) fn open(sess: &Session, width: usize, rank: usize) -> Result<Option<Self>> {
        let Some(path) = std::env::var_os("ONECAT_M5_RECORD_DRAFT").filter(|_| rank == 0) else {
            return Ok(None);
        };
        let file = std::fs::File::create_new(&path).with_context(|| format!("create {path:?}"))?;
        tracing::info!(?path, "Recording greedy MTP3 draft states on rank zero");
        Ok(Some(Self {
            file,
            states: sess.alloc_buffer(6 * width)?,
            host: vec![0; 6 * width],
        }))
    }

    pub(super) fn capture(&self, step: usize, src: &DeviceBuffer, st: OnecatStream) -> Result<()> {
        let bytes = self.states.len() / 3;
        onecat_ops::mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf_offset(&self.states, step * bytes),
            DevicePtr::from_buf(src),
            bytes,
            st,
        )
    }

    pub(super) fn save(
        &mut self,
        pos: i32,
        draft: &[i32],
        verify: &[i32],
        st: OnecatStream,
    ) -> Result<()> {
        self.states.copy_to_host_slice(&mut self.host, st)?;
        stream_sync(st)?;
        for value in std::iter::once(&pos).chain(draft).chain(verify) {
            self.file.write_all(&value.to_le_bytes())?;
        }
        self.file.write_all(&self.host)?;
        Ok(())
    }
}

/// Steps of one row count that are kept; the following ones run without recording.
const KEPT_STEPS: usize = 2;
/// Above this many rows only every eighth block is written (a 4,096-row chunk of one block is 25 MB a buffer).
const ALL_BLOCKS_MAX_ROWS: i32 = 512;

fn folder() -> Option<&'static PathBuf> {
    static FOLDER: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOLDER
        .get_or_init(|| std::env::var_os("ONECAT_M5_RECORD").map(PathBuf::from))
        .as_ref()
}

/// One recorded step, or nothing: then every call below does nothing.
pub(super) struct Recorder {
    dir: Option<PathBuf>,
    rows: i32,
}

impl Recorder {
    pub(super) fn enabled() -> bool {
        folder().is_some()
    }

    pub(super) const OFF: Self = Self { dir: None, rows: 0 };

    /// Begins a step of `rows` rows on `rank`. Call it only outside a graph capture.
    pub(super) fn begin(rank: usize, rows: i32) -> Result<Self> {
        let Some(root) = folder() else {
            return Ok(Self::OFF);
        };
        for step in 0..KEPT_STEPS {
            let dir = root.join(format!("n{rows}-c{step}-r{rank}"));
            if !dir.exists() {
                std::fs::create_dir_all(&dir)
                    .with_context(|| format!("ONECAT_M5_RECORD: cannot make {}", dir.display()))?;
                return Ok(Self {
                    dir: Some(dir),
                    rows,
                });
            }
        }
        Ok(Self::OFF)
    }

    /// Whether this step is written.
    /// Writes the first `rows * row_bytes` bytes of `buf`.
    pub(super) fn save(
        &self,
        block: usize,
        name: &str,
        buf: &DeviceBuffer,
        row_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(dir) = &self.dir else {
            return Ok(());
        };
        // The picks of the eight attention layers are always kept: how much neighbouring rows share is counted from them.
        if self.rows > ALL_BLOCKS_MAX_ROWS && !block.is_multiple_of(8) && name != "picks" {
            return Ok(());
        }
        let mut host = vec![0u8; self.rows as usize * row_bytes];
        buf.copy_to_host_slice(&mut host, stream)?;
        stream_sync(stream)?;
        let path = dir.join(format!("{block:02}-{name}.bin"));
        std::fs::write(&path, &host).with_context(|| format!("cannot write {}", path.display()))
    }
}
