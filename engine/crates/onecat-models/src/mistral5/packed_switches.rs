// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Process-wide packed projection and TP push options, read during weight loading.
use std::sync::OnceLock;

use anyhow::{Result, bail};
use tracing::info;

/// How the packed kernels load a weight (`ONECAT_M5_NC_LOAD`): `0` `ld.global.cs`, `1` the read-only
/// load with evict-first priority. The same numbers either way; only what stays in the caches differs.
static WEIGHT_LOAD: OnceLock<i32> = OnceLock::new();

/// Whether the residual and route-sum pushes use their small programs (`ONECAT_M5_SLIM_PUSH`). The same bytes.
static SLIM_PUSH: OnceLock<i32> = OnceLock::new();

fn parse_switch(name: &str, value: Option<&str>) -> Result<i32> {
    match value.map(str::trim) {
        None | Some("" | "0") => Ok(0),
        Some("1") => Ok(1),
        Some(other) => bail!("{name}={other}: expected 0 or 1"),
    }
}

pub(super) fn switch_from_env(name: &str) -> Result<i32> {
    parse_switch(name, std::env::var(name).ok().as_deref())
}

/// Reads the switches once, before the first packed weight is used.
pub(super) fn read_switches() -> Result<()> {
    let slim = switch_from_env("ONECAT_M5_SLIM_PUSH")?;
    if SLIM_PUSH.set(slim).is_ok() && slim == 1 {
        info!("ONECAT_M5_SLIM_PUSH=1: residual and route-sum pushes use their small programs");
    }
    let load = switch_from_env("ONECAT_M5_NC_LOAD")?;
    if WEIGHT_LOAD.set(load).is_ok() && load == 1 {
        info!("ONECAT_M5_NC_LOAD=1: packed dense weights use the read-only evict-first load");
    }
    Ok(())
}

#[inline]
pub(super) fn slim_push() -> bool {
    SLIM_PUSH.get().copied() == Some(1)
}

#[inline]
pub(super) fn weight_load() -> i32 {
    WEIGHT_LOAD.get().copied().unwrap_or(0)
}

#[cfg(test)]
mod switch_tests {
    use super::parse_switch;

    #[test]
    fn a_switch_takes_0_and_1_and_nothing_else() {
        for off in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert_eq!(parse_switch("X", off).unwrap(), 0);
        }
        assert_eq!(parse_switch("X", Some("1")).unwrap(), 1);
        for bad in ["2", "on", "true", "-1"] {
            assert!(parse_switch("X", Some(bad)).is_err(), "{bad}");
        }
    }
}
