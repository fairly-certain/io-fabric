//! Pure deterministic adaptive link-profile controller with asymmetric hysteresis.
//!
//! Maps observed packet loss and jitter telemetry into three operating profiles:
//! - [`LinkProfile::LanPcm`]: clean LAN path (`PCM16`, FEC off, 15 ms jitter floor)
//! - [`LinkProfile::WifiFec`]: mild loss/jitter (`IMA-ADPCM`, piggyback FEC on, 25 ms jitter floor)
//! - [`LinkProfile::RobustWan`]: severe loss/jitter (`IMA-ADPCM`, piggyback FEC on, 35 ms jitter floor)
//!
//! Upgrades (degradation) react quickly (`200 ms` hold by default) to protect speech
//! intelligibility during bursts. Downgrades (recovery) require sustained clean telemetry
//! (`5_000 ms` hold by default) and step down only to the worst profile observed during the
//! recovery window, preventing flapping on oscillating Wi-Fi links.
//!
//! This module performs zero wall-clock calls, zero allocations, and zero `unsafe` code.

use crate::codec::AudioCodec;

/// Operating transport/codec profile selected by [`AdaptiveLinkController`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LinkProfile {
    /// Clean LAN path: uncompressed 16-bit PCM, no FEC, 15 ms jitter floor.
    LanPcm,
    /// Lossy or jittery Wi-Fi path: 4:1 IMA-ADPCM with piggyback FEC, 25 ms jitter floor.
    WifiFec,
    /// Heavily degraded WAN/mobile path: 4:1 IMA-ADPCM with piggyback FEC, 35 ms jitter floor.
    RobustWan,
}

impl LinkProfile {
    /// Preferred wire audio codec for this link profile.
    #[must_use]
    pub const fn codec(self) -> AudioCodec {
        match self {
            Self::LanPcm => AudioCodec::Pcm16,
            Self::WifiFec | Self::RobustWan => AudioCodec::ImaAdpcm,
        }
    }

    /// Whether 1-packet in-band piggyback FEC should be enabled for this profile.
    #[must_use]
    pub const fn fec_enabled(self) -> bool {
        match self {
            Self::LanPcm => false,
            Self::WifiFec | Self::RobustWan => true,
        }
    }

    /// Target minimum jitter-buffer floor in milliseconds for this profile.
    #[must_use]
    pub const fn target_jitter_floor_ms(self) -> u32 {
        match self {
            Self::LanPcm => 15,
            Self::WifiFec => 25,
            Self::RobustWan => 35,
        }
    }

    /// Stable kebab-case identifier for logs and CLI output.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LanPcm => "lan-pcm",
            Self::WifiFec => "wifi-fec",
            Self::RobustWan => "robust-wan",
        }
    }
}

/// Instantaneous link-quality observation fed into [`AdaptiveLinkController`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkTelemetrySample {
    /// Caller-supplied monotonic timestamp in milliseconds.
    pub now_ms: u64,
    /// Observed packet loss percentage in `[0.0, 100.0]`.
    pub loss_pct: f32,
    /// Observed inter-arrival jitter estimate in milliseconds.
    pub jitter_ms: f32,
    /// Optional smoothed round-trip time in milliseconds (reserved for observability).
    pub rtt_ms: Option<f32>,
}

/// Threshold and hysteresis configuration for [`AdaptiveLinkController`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveLinkConfig {
    /// Minimum loss percentage triggering [`LinkProfile::WifiFec`] (default `0.3`).
    pub wifi_loss_threshold_pct: f32,
    /// Minimum sustained jitter EMA in ms triggering [`LinkProfile::WifiFec`] even at 0% loss
    /// (default `35.0`, allowing loss-free local Wi-Fi+BT coex jitter to stay on lossless PCM16
    /// while the adaptive peak-jitter buffer absorbs short coex stalls).
    pub wifi_jitter_threshold_ms: f32,
    /// Minimum loss percentage triggering [`LinkProfile::RobustWan`] (default `3.0`).
    pub wan_loss_threshold_pct: f32,
    /// Minimum sustained jitter EMA in ms triggering [`LinkProfile::RobustWan`] (default `60.0`).
    pub wan_jitter_threshold_ms: f32,
    /// Hold duration in ms before upgrading to a more protective profile (default `200`).
    pub upgrade_hold_ms: u64,
    /// Hold duration in ms of sustained cleaner telemetry before downgrading (default `5_000`).
    pub downgrade_hold_ms: u64,
}

impl Default for AdaptiveLinkConfig {
    fn default() -> Self {
        Self {
            wifi_loss_threshold_pct: 0.3,
            wifi_jitter_threshold_ms: 35.0,
            wan_loss_threshold_pct: 3.0,
            wan_jitter_threshold_ms: 60.0,
            upgrade_hold_ms: 200,
            downgrade_hold_ms: 5_000,
        }
    }
}

/// Outcome returned by [`AdaptiveLinkController::update`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinkProfileDecision {
    /// Active profile after processing the telemetry sample.
    pub profile: LinkProfile,
    /// Active profile immediately before processing the telemetry sample.
    pub previous: LinkProfile,
    /// Whether the active profile changed on this sample.
    pub changed: bool,
}

/// Stateful deterministic controller selecting [`LinkProfile`] with asymmetric hysteresis.
#[derive(Clone, Debug)]
pub struct AdaptiveLinkController {
    config: AdaptiveLinkConfig,
    current: LinkProfile,
    pending_upgrade_since_ms: Option<u64>,
    pending_downgrade_since_ms: Option<u64>,
    downgrade_ceiling: Option<LinkProfile>,
}

impl AdaptiveLinkController {
    /// Construct a new controller starting in [`LinkProfile::LanPcm`].
    #[must_use]
    pub const fn new(config: AdaptiveLinkConfig) -> Self {
        Self::with_initial_profile(config, LinkProfile::LanPcm)
    }

    /// Construct a new controller starting in the specified initial profile.
    #[must_use]
    pub const fn with_initial_profile(config: AdaptiveLinkConfig, initial: LinkProfile) -> Self {
        Self {
            config,
            current: initial,
            pending_upgrade_since_ms: None,
            pending_downgrade_since_ms: None,
            downgrade_ceiling: None,
        }
    }

    /// Return the currently active link profile.
    #[must_use]
    pub const fn profile(&self) -> LinkProfile {
        self.current
    }

    /// Return the controller configuration.
    #[must_use]
    pub const fn config(&self) -> AdaptiveLinkConfig {
        self.config
    }

    /// Classify a single telemetry sample without hysteresis or state mutation.
    ///
    /// Non-finite (`NaN`, `±inf`) and negative `loss_pct`/`jitter_ms` values are
    /// sanitized safely to `0.0`.
    #[must_use]
    pub fn classify(&self, sample: LinkTelemetrySample) -> LinkProfile {
        let loss_pct = sanitize_non_negative(sample.loss_pct);
        let jitter_ms = sanitize_non_negative(sample.jitter_ms);

        if loss_pct >= self.config.wan_loss_threshold_pct
            || jitter_ms >= self.config.wan_jitter_threshold_ms
        {
            LinkProfile::RobustWan
        } else if loss_pct >= self.config.wifi_loss_threshold_pct
            || jitter_ms >= self.config.wifi_jitter_threshold_ms
        {
            LinkProfile::WifiFec
        } else {
            LinkProfile::LanPcm
        }
    }

    /// Advance the hysteresis state machine using a telemetry sample.
    ///
    /// Non-monotonic timestamps (`now_ms` moving backwards) reset the active hold
    /// timer to `sample.now_ms` rather than panicking or falsely transitioning.
    pub fn update(&mut self, sample: LinkTelemetrySample) -> LinkProfileDecision {
        let previous = self.current;
        let desired = self.classify(sample);

        if desired > self.current {
            self.pending_downgrade_since_ms = None;
            self.downgrade_ceiling = None;

            let since = match self.pending_upgrade_since_ms {
                Some(prev) if sample.now_ms >= prev => prev,
                _ => {
                    self.pending_upgrade_since_ms = Some(sample.now_ms);
                    sample.now_ms
                }
            };

            if sample.now_ms.saturating_sub(since) >= self.config.upgrade_hold_ms {
                self.current = desired;
                self.pending_upgrade_since_ms = None;
                return LinkProfileDecision {
                    profile: self.current,
                    previous,
                    changed: true,
                };
            }

            return LinkProfileDecision {
                profile: self.current,
                previous,
                changed: false,
            };
        }

        if desired < self.current {
            self.pending_upgrade_since_ms = None;

            let (since, ceiling) = match (self.pending_downgrade_since_ms, self.downgrade_ceiling) {
                (Some(prev), Some(prev_ceiling)) if sample.now_ms >= prev => {
                    (prev, prev_ceiling.max(desired))
                }
                _ => (sample.now_ms, desired),
            };
            self.pending_downgrade_since_ms = Some(since);
            self.downgrade_ceiling = Some(ceiling);

            if sample.now_ms.saturating_sub(since) >= self.config.downgrade_hold_ms {
                self.current = ceiling;
                self.pending_downgrade_since_ms = None;
                self.downgrade_ceiling = None;
                return LinkProfileDecision {
                    profile: self.current,
                    previous,
                    changed: self.current != previous,
                };
            }

            return LinkProfileDecision {
                profile: self.current,
                previous,
                changed: false,
            };
        }

        self.pending_upgrade_since_ms = None;
        self.pending_downgrade_since_ms = None;
        self.downgrade_ceiling = None;
        LinkProfileDecision {
            profile: self.current,
            previous,
            changed: false,
        }
    }

    /// Reset the controller back to [`LinkProfile::LanPcm`] and clear pending timers.
    pub fn reset(&mut self) {
        self.current = LinkProfile::LanPcm;
        self.pending_upgrade_since_ms = None;
        self.pending_downgrade_since_ms = None;
        self.downgrade_ceiling = None;
    }
}

fn sanitize_non_negative(value: f32) -> f32 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(now_ms: u64, loss_pct: f32, jitter_ms: f32) -> LinkTelemetrySample {
        LinkTelemetrySample {
            now_ms,
            loss_pct,
            jitter_ms,
            rtt_ms: None,
        }
    }

    #[test]
    fn profile_metadata_getters_match_spec() {
        assert_eq!(LinkProfile::LanPcm.codec(), AudioCodec::Pcm16);
        assert!(!LinkProfile::LanPcm.fec_enabled());
        assert_eq!(LinkProfile::LanPcm.target_jitter_floor_ms(), 15);
        assert_eq!(LinkProfile::LanPcm.as_str(), "lan-pcm");

        assert_eq!(LinkProfile::WifiFec.codec(), AudioCodec::ImaAdpcm);
        assert!(LinkProfile::WifiFec.fec_enabled());
        assert_eq!(LinkProfile::WifiFec.target_jitter_floor_ms(), 25);
        assert_eq!(LinkProfile::WifiFec.as_str(), "wifi-fec");

        assert_eq!(LinkProfile::RobustWan.codec(), AudioCodec::ImaAdpcm);
        assert!(LinkProfile::RobustWan.fec_enabled());
        assert_eq!(LinkProfile::RobustWan.target_jitter_floor_ms(), 35);
        assert_eq!(LinkProfile::RobustWan.as_str(), "robust-wan");

        assert!(LinkProfile::LanPcm < LinkProfile::WifiFec);
        assert!(LinkProfile::WifiFec < LinkProfile::RobustWan);
    }

    #[test]
    fn exact_threshold_classification() {
        let ctrl = AdaptiveLinkController::new(AdaptiveLinkConfig::default());

        assert_eq!(ctrl.classify(sample(0, 0.0, 0.0)), LinkProfile::LanPcm);
        assert_eq!(ctrl.classify(sample(0, 0.29, 34.99)), LinkProfile::LanPcm);
        // Local Wi-Fi+BT coex jitter with zero packet loss stays on lossless PCM16.
        assert_eq!(ctrl.classify(sample(0, 0.0, 20.0)), LinkProfile::LanPcm);

        assert_eq!(ctrl.classify(sample(0, 0.3, 0.0)), LinkProfile::WifiFec);
        assert_eq!(ctrl.classify(sample(0, 0.0, 35.0)), LinkProfile::WifiFec);
        assert_eq!(ctrl.classify(sample(0, 2.99, 59.99)), LinkProfile::WifiFec);

        assert_eq!(ctrl.classify(sample(0, 3.0, 0.0)), LinkProfile::RobustWan);
        assert_eq!(ctrl.classify(sample(0, 0.0, 60.0)), LinkProfile::RobustWan);
        assert_eq!(ctrl.classify(sample(0, 12.0, 80.0)), LinkProfile::RobustWan);
    }

    #[test]
    fn rapid_upgrade_on_burst_loss_and_ignore_transient_spike() {
        let mut ctrl = AdaptiveLinkController::new(AdaptiveLinkConfig::default());

        // Single transient spike shorter than 200 ms must not flap.
        let d0 = ctrl.update(sample(0, 1.5, 2.0));
        assert!(!d0.changed);
        assert_eq!(d0.profile, LinkProfile::LanPcm);

        let d1 = ctrl.update(sample(150, 1.5, 2.0));
        assert!(!d1.changed);
        assert_eq!(d1.profile, LinkProfile::LanPcm);

        let d_recover = ctrl.update(sample(180, 0.0, 1.0));
        assert!(!d_recover.changed);
        assert_eq!(d_recover.profile, LinkProfile::LanPcm);

        // Sustained WifiFec burst transitions cleanly at exactly 200 ms.
        assert!(!ctrl.update(sample(1_000, 0.5, 2.0)).changed);
        assert!(!ctrl.update(sample(1_199, 0.5, 2.0)).changed);
        let d_up = ctrl.update(sample(1_200, 0.5, 2.0));
        assert!(d_up.changed);
        assert_eq!(d_up.previous, LinkProfile::LanPcm);
        assert_eq!(d_up.profile, LinkProfile::WifiFec);

        // Direct LanPcm -> RobustWan jump within 200 ms.
        ctrl.reset();
        assert_eq!(ctrl.profile(), LinkProfile::LanPcm);
        assert!(!ctrl.update(sample(2_000, 5.0, 20.0)).changed);
        let d_wan = ctrl.update(sample(2_200, 5.0, 20.0));
        assert!(d_wan.changed);
        assert_eq!(d_wan.previous, LinkProfile::LanPcm);
        assert_eq!(d_wan.profile, LinkProfile::RobustWan);
    }

    #[test]
    fn zero_upgrade_hold_transitions_immediately() {
        let cfg = AdaptiveLinkConfig {
            upgrade_hold_ms: 0,
            ..AdaptiveLinkConfig::default()
        };
        let mut ctrl = AdaptiveLinkController::new(cfg);

        let d = ctrl.update(sample(10, 0.5, 1.0));
        assert!(d.changed);
        assert_eq!(d.previous, LinkProfile::LanPcm);
        assert_eq!(d.profile, LinkProfile::WifiFec);
    }

    #[test]
    fn slow_downgrade_holds_5s_and_bad_sample_resets_timer() {
        let mut ctrl = AdaptiveLinkController::with_initial_profile(
            AdaptiveLinkConfig::default(),
            LinkProfile::WifiFec,
        );

        // Clean telemetry for 4900 ms does not downgrade.
        for t in (0..4_900).step_by(100) {
            let d = ctrl.update(sample(t, 0.0, 1.0));
            assert!(!d.changed);
            assert_eq!(d.profile, LinkProfile::WifiFec);
        }

        // Single bad sample at t=4900 resets the 5000 ms hold timer.
        let bad = ctrl.update(sample(4_900, 0.5, 2.0));
        assert!(!bad.changed);
        assert_eq!(bad.profile, LinkProfile::WifiFec);

        // Must stay clean for a full 5000 ms after t=5000 (until t=10_000).
        for t in (5_000..10_000).step_by(200) {
            let d = ctrl.update(sample(t, 0.0, 1.0));
            assert!(!d.changed, "downgraded too early at t={t}");
            assert_eq!(d.profile, LinkProfile::WifiFec);
        }

        let down = ctrl.update(sample(10_000, 0.0, 1.0));
        assert!(down.changed);
        assert_eq!(down.previous, LinkProfile::WifiFec);
        assert_eq!(down.profile, LinkProfile::LanPcm);

        // RobustWan -> LanPcm also waits the full 5000 ms.
        let mut wan_ctrl = AdaptiveLinkController::with_initial_profile(
            AdaptiveLinkConfig::default(),
            LinkProfile::RobustWan,
        );
        assert!(!wan_ctrl.update(sample(0, 0.0, 0.5)).changed);
        assert!(!wan_ctrl.update(sample(4_999, 0.0, 0.5)).changed);
        let wan_down = wan_ctrl.update(sample(5_000, 0.0, 0.5));
        assert!(wan_down.changed);
        assert_eq!(wan_down.previous, LinkProfile::RobustWan);
        assert_eq!(wan_down.profile, LinkProfile::LanPcm);
    }

    #[test]
    fn oscillating_wifi_telemetry_never_flaps_back_to_lan() {
        let mut ctrl = AdaptiveLinkController::new(AdaptiveLinkConfig::default());

        // Enter WifiFec quickly.
        assert!(!ctrl.update(sample(0, 0.8, 8.0)).changed);
        assert!(ctrl.update(sample(200, 0.8, 8.0)).changed);
        assert_eq!(ctrl.profile(), LinkProfile::WifiFec);

        // Alternate clean and mildly lossy/jittery samples every 500 ms for 30 s.
        for step in 1..=60 {
            let t = 200 + step * 500;
            let s = if step % 2 == 0 {
                sample(t, 0.0, 2.0)
            } else {
                sample(t, 0.6, 7.5)
            };
            let d = ctrl.update(s);
            assert!(
                !d.changed,
                "unexpected oscillation at t={t}: {:?} -> {:?}",
                d.previous, d.profile
            );
            assert_eq!(ctrl.profile(), LinkProfile::WifiFec);
        }
    }

    #[test]
    fn partial_recovery_steps_down_to_wifi_fec_instead_of_lan() {
        let mut ctrl = AdaptiveLinkController::with_initial_profile(
            AdaptiveLinkConfig::default(),
            LinkProfile::RobustWan,
        );

        // 5 s of moderate WifiFec telemetry steps down to WifiFec, not LanPcm.
        assert!(!ctrl.update(sample(0, 1.0, 8.0)).changed);
        assert!(!ctrl.update(sample(4_999, 1.0, 8.0)).changed);
        let d = ctrl.update(sample(5_000, 1.0, 8.0));
        assert!(d.changed);
        assert_eq!(d.previous, LinkProfile::RobustWan);
        assert_eq!(d.profile, LinkProfile::WifiFec);

        // Transient WifiFec blip during a LanPcm recovery window caps downgrade ceiling at WifiFec.
        let mut ctrl2 = AdaptiveLinkController::with_initial_profile(
            AdaptiveLinkConfig::default(),
            LinkProfile::RobustWan,
        );
        assert!(!ctrl2.update(sample(0, 0.0, 1.0)).changed);
        assert!(!ctrl2.update(sample(2_500, 0.8, 7.0)).changed);
        assert!(!ctrl2.update(sample(3_000, 0.0, 1.0)).changed);
        let d2 = ctrl2.update(sample(5_000, 0.0, 1.0));
        assert!(d2.changed);
        assert_eq!(d2.previous, LinkProfile::RobustWan);
        assert_eq!(d2.profile, LinkProfile::WifiFec);
    }

    #[test]
    fn non_finite_and_backward_timestamps_are_safe() {
        let mut ctrl = AdaptiveLinkController::new(AdaptiveLinkConfig::default());

        assert_eq!(
            ctrl.classify(sample(0, f32::NAN, f32::NAN)),
            LinkProfile::LanPcm
        );
        assert_eq!(
            ctrl.classify(sample(0, f32::NEG_INFINITY, f32::INFINITY)),
            LinkProfile::LanPcm
        );
        assert_eq!(ctrl.classify(sample(0, -5.0, -10.0)), LinkProfile::LanPcm);

        // Start an upgrade hold at t=1000, then jump backwards to t=400.
        assert!(!ctrl.update(sample(1_000, 1.0, 2.0)).changed);
        assert!(!ctrl.update(sample(400, 1.0, 2.0)).changed);
        // Should not have fired prematurely at t=500 (only 100 ms since reset timer).
        assert!(!ctrl.update(sample(500, 1.0, 2.0)).changed);
        // Fires cleanly at t=600 (200 ms since reset timer).
        let up = ctrl.update(sample(600, 1.0, 2.0));
        assert!(up.changed);
        assert_eq!(up.profile, LinkProfile::WifiFec);

        // Start downgrade hold at t=2000, then step backwards to t=100.
        assert!(!ctrl.update(sample(2_000, 0.0, 1.0)).changed);
        assert!(!ctrl.update(sample(100, 0.0, 1.0)).changed);
        assert!(!ctrl.update(sample(5_099, 0.0, 1.0)).changed);
        let down = ctrl.update(sample(5_100, 0.0, 1.0));
        assert!(down.changed);
        assert_eq!(down.profile, LinkProfile::LanPcm);
    }
}
