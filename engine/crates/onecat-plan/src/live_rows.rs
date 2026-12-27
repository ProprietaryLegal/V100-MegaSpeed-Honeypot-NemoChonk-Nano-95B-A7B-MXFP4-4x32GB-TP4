// SPDX-License-Identifier: LicenseRef-MITNC-1.0
use std::sync::OnceLock;

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::{EngineConfig, ModelFamily};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum LiveRows {
    KStop,
    Observe(f32),
    Trim(f32),
}

fn parse(raw: &str) -> Result<LiveRows> {
    let observe = raw.strip_prefix("observe-");
    let threshold: f32 = observe.unwrap_or(raw).parse()?;
    ensure!(
        (0.03..=0.05).contains(&threshold),
        "ONECAT_M5_LIVE_ROWS requires 0.03 through 0.05"
    );
    Ok(if observe.is_some() {
        LiveRows::Observe(threshold)
    } else {
        LiveRows::Trim(threshold)
    })
}

impl EngineConfig {
    pub(crate) fn live_rows(
        &self,
        family: ModelFamily,
        accel: &mut crate::AccelerationProfile,
    ) -> Result<Option<LiveRows>> {
        if family != ModelFamily::Mistral5 {
            return Ok(None);
        }
        static VALUE: OnceLock<Option<std::ffi::OsString>> = OnceLock::new();
        static STOP: OnceLock<Option<std::ffi::OsString>> = OnceLock::new();
        let stop = STOP.get_or_init(|| std::env::var_os("ONECAT_M5_KSTOP"));
        let steps = accel.spec_draft_steps;
        match stop.as_deref() {
            None => {}
            Some(x) if x == "0" => {}
            Some(x) if x == "1" => {
                ensure!(
                    self.tp_size == 4
                        && self.pp_size == 1
                        && accel.spec.active
                        && accel.spec.policy == crate::SpecAccelPolicy::MtpAutoregressive
                        && steps > 0,
                    "ONECAT_M5_KSTOP needs Mistral 5 native MTP, TP4 and PP1"
                );
                ensure!(
                    VALUE
                        .get_or_init(|| std::env::var_os("ONECAT_M5_LIVE_ROWS"))
                        .is_none(),
                    "KSTOP and LIVE_ROWS cannot both own the draft confidence"
                );
                // The same recurrent MTP layer can run past its training depth.
                // Budget all candidate state and KV slots before allocating ranks.
                accel.spec_draft_steps = 5;
                accel.spec.reason = "Mistral5 ONECAT_M5_KSTOP=1, single-chat K=1..5".into();
                return Ok(Some(LiveRows::KStop));
            }
            _ => bail!("ONECAT_M5_KSTOP must be 0 or 1"),
        }
        let Some(raw) = VALUE.get_or_init(|| std::env::var_os("ONECAT_M5_LIVE_ROWS")) else {
            return Ok(None);
        };
        let Some(raw) = raw.to_str() else {
            bail!("invalid ONECAT_M5_LIVE_ROWS encoding");
        };
        ensure!(
            self.tp_size == 4 && self.pp_size == 1 && (1..=3).contains(&steps),
            "ONECAT_M5_LIVE_ROWS requires TP4, PP1 and 1..=3 drafts"
        );
        Ok(Some(parse(raw)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn live_thresholds() {
        for s in ["", "0", "0.02999", "NaN", "observe-0.12", "0.05001"] {
            assert!(parse(s).is_err());
        }
        assert!(matches!(parse("0.03"), Ok(LiveRows::Trim(_))));
        assert!(matches!(parse("observe-0.05"), Ok(LiveRows::Observe(_))));
    }
}
