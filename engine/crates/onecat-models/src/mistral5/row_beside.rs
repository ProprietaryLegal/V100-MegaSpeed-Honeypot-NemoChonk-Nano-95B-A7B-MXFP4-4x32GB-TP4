// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! A prompt chunk that is dealt out by rows: the routed experts read only the shortcut input, which is there before the mixer of
//! their block begins. So they run beside the mixer, the residual step behind it and the shared expert. The mixer's many short
//! kernels go ahead on a stream of high priority; the experts fill what these leave free.
//! No two exchanges run at once: the rows are gathered before the fork, the latents summed behind the join.

use anyhow::Result;
use onecat_ops::{DeviceBuffer, Event, OnecatStream, Session, Stream, stream_wait_event};

pub(super) struct RowBeside {
    mixer: Stream,
    fork: Event,
    join: Event,
    /// The experts' own: `d_workspace` belongs to an attention mixer meanwhile.
    pub(super) workspace: DeviceBuffer,
}

impl RowBeside {
    pub(super) fn new(sess: &Session, workspace_bytes: usize) -> Result<Self> {
        Ok(Self {
            mixer: Stream::new(sess, true)?,
            fork: Event::new(sess, false)?,
            join: Event::new(sess, false)?,
            workspace: sess.alloc_buffer(workspace_bytes)?,
        })
    }

    /// `experts` on `main`, `mixer` on the stream it is given; `main` goes on when both are done.
    pub(super) fn run(
        &self,
        main: OnecatStream,
        experts: impl FnOnce() -> Result<()>,
        mixer: impl FnOnce(OnecatStream) -> Result<()>,
    ) -> Result<()> {
        self.fork.record(main)?;
        self.mixer.wait_event(&self.fork)?;
        let side = self.mixer.raw();
        let work = experts().and_then(|()| mixer(side));
        // Rejoin even on a launch error before releasing scratch to the caller.
        self.join.record(side)?;
        stream_wait_event(main, &self.join)?;
        work
    }
}
