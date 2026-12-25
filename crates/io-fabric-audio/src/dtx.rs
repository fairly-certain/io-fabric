//! Zero-allocation silence suppression / Discontinuous Transmission (DTX) gate.
//!
//! During active speech or music, audio frames pass through with zero wake latency.
//! After the signal stays below `rms_threshold` for `hangover_ms`, the gate enters
//! silence mode and emits compact keepalive notifications at `keepalive_interval_ms`
//! (default 500 ms = 2 Hz), cutting silent packet volume by ~98–99%.

/// Configuration for [`DtxGate`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DtxConfig {
    /// Minimum normalized RMS threshold in `[0.0, 1.0]` (`0.003` is roughly -50.5 dBFS).
    pub rms_threshold: f32,
    /// Duration to keep transmitting full audio after signal falls below threshold.
    pub hangover_ms: u32,
    /// Interval between keepalive packets during sustained silence (`500` ms = 2 Hz).
    pub keepalive_interval_ms: u32,
    /// Nominal frame duration in milliseconds (`5` ms = 200 Hz active frame rate).
    pub frame_duration_ms: u32,
    /// Enable adaptive ambient-noise floor tracking (recommended for physical microphones).
    pub adaptive_noise_floor: bool,
    /// Multiplier applied to the tracked ambient noise floor (`3.5` ≈ +10.9 dB headroom).
    pub noise_floor_multiplier: f32,
    /// Upper clamp for the adaptive wake threshold (`0.025` ≈ -32 dBFS) so loud rooms
    /// never swallow normal speech.
    pub max_adaptive_threshold: f32,
    /// EMA smoothing factor when signal drops below the tracked floor (fast downward adapt).
    pub noise_floor_attack: f32,
    /// EMA smoothing factor when non-speech ambient floor rises slowly (slow upward adapt).
    pub noise_floor_release: f32,
}

impl Default for DtxConfig {
    fn default() -> Self {
        Self {
            rms_threshold: 0.003,
            hangover_ms: 250,
            keepalive_interval_ms: 500,
            frame_duration_ms: 5,
            adaptive_noise_floor: false,
            noise_floor_multiplier: 3.5,
            max_adaptive_threshold: 0.025,
            noise_floor_attack: 0.08,
            noise_floor_release: 0.004,
        }
    }
}

impl DtxConfig {
    /// Preset tuned for live physical microphones with non-zero room ambient noise.
    ///
    /// Tracks steady laptop-fan / room floor (`-55` to `-44` dBFS) so idle microphones drop
    /// to the 2 Hz keepalive cadence (~98–99% packet reduction) while preserving 0-frame wake
    /// on quiet speech (`>= -35` dBFS) and clamping threshold growth at `-32` dBFS.
    #[must_use]
    pub fn microphone() -> Self {
        Self {
            rms_threshold: 0.003,
            hangover_ms: 250,
            keepalive_interval_ms: 500,
            frame_duration_ms: 5,
            adaptive_noise_floor: true,
            noise_floor_multiplier: 3.5,
            max_adaptive_threshold: 0.025,
            noise_floor_attack: 0.08,
            noise_floor_release: 0.004,
        }
    }
}

/// Sender-side transmission decision produced for each audio frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DtxDecision {
    /// Active audio or hangover tail; transmit full audio frame.
    TransmitAudio,
    /// Sustained silence keepalive; transmit compact silence keepalive packet.
    TransmitKeepalive,
    /// Silent frame between keepalives; drop on sender.
    Suppress,
}

/// Cumulative telemetry counters from [`DtxGate`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DtxStats {
    pub total_frames: u64,
    pub audio_frames_sent: u64,
    pub keepalives_sent: u64,
    pub frames_suppressed: u64,
}

impl DtxStats {
    /// Fraction of processed frames suppressed on the sender in `[0.0, 1.0]`.
    pub fn packet_reduction_ratio(&self) -> f64 {
        self.frames_suppressed as f64 / self.total_frames.max(1) as f64
    }
}

/// Stateful per-stream DTX / VAD gate with zero heap allocation per frame.
#[derive(Clone, Debug)]
pub struct DtxGate {
    config: DtxConfig,
    hangover_frames: u32,
    keepalive_interval_frames: u32,
    hangover_remaining: u32,
    frames_since_keepalive: u32,
    in_silence: bool,
    noise_floor_ema: f32,
    noise_floor_initialized: bool,
    stats: DtxStats,
}

impl DtxGate {
    /// Construct a new DTX gate with the given configuration.
    pub fn new(config: DtxConfig) -> Self {
        let frame_ms = config.frame_duration_ms.max(1);
        let hangover_frames = config.hangover_ms.div_ceil(frame_ms);
        let keepalive_interval_frames = config.keepalive_interval_ms.div_ceil(frame_ms).max(1);
        Self {
            config,
            hangover_frames,
            keepalive_interval_frames,
            hangover_remaining: 0,
            frames_since_keepalive: 0,
            in_silence: false,
            noise_floor_ema: 0.0,
            noise_floor_initialized: false,
            stats: DtxStats::default(),
        }
    }

    /// Current tracked ambient noise floor RMS in `[0.0, 1.0]`.
    #[must_use]
    pub fn noise_floor_rms(&self) -> f32 {
        self.noise_floor_ema
    }

    /// Current effective wake RMS threshold, accounting for adaptive noise floor when enabled.
    #[must_use]
    pub fn effective_threshold(&self) -> f32 {
        let floor = self.config.rms_threshold.max(0.0);
        if !self.config.adaptive_noise_floor {
            return floor;
        }
        let ceiling = self.config.max_adaptive_threshold.max(floor);
        let mult = self.config.noise_floor_multiplier.max(1.0);
        (self.noise_floor_ema * mult).clamp(floor, ceiling)
    }

    fn update_noise_floor(&mut self, rms: f32, current_threshold: f32) {
        if !self.config.adaptive_noise_floor || !rms.is_finite() || rms < 0.0 {
            return;
        }
        let max_floor = (self.config.max_adaptive_threshold
            / self.config.noise_floor_multiplier.max(1.0))
        .max(0.0);
        if !self.noise_floor_initialized {
            // Seed conservatively from the first frame clamped below the ceiling so
            // starting mid-speech cannot lock the floor high.
            self.noise_floor_ema = rms.min(max_floor);
            self.noise_floor_initialized = true;
            return;
        }
        if rms < self.noise_floor_ema {
            let alpha = self.config.noise_floor_attack.clamp(0.0, 1.0);
            self.noise_floor_ema += alpha * (rms - self.noise_floor_ema);
        } else if rms <= current_threshold * 1.25 {
            // Only slowly pull upward on near-floor ambient noise, never on loud speech.
            let alpha = self.config.noise_floor_release.clamp(0.0, 1.0);
            self.noise_floor_ema =
                (self.noise_floor_ema + alpha * (rms - self.noise_floor_ema)).min(max_floor);
        }
    }

    /// Compute normalized RMS in `[0.0, 1.0]` for signed 16-bit PCM samples.
    pub fn rms_i16(samples: &[i16]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let scale = 1.0 / 32_768.0_f64;
        let sum_sq: f64 = samples
            .iter()
            .map(|&s| {
                let x = f64::from(s) * scale;
                x * x
            })
            .sum();
        (sum_sq / samples.len() as f64).sqrt() as f32
    }

    /// Compute normalized RMS in `[0.0, 1.0]` for raw little-endian S16LE PCM bytes.
    pub fn rms_s16le(pcm_bytes: &[u8]) -> f32 {
        let mut count = 0usize;
        let mut sum_sq = 0.0_f64;
        let scale = 1.0 / 32_768.0_f64;
        for &chunk in pcm_bytes.as_chunks::<2>().0 {
            let s = i16::from_le_bytes(chunk);
            let x = f64::from(s) * scale;
            sum_sq += x * x;
            count += 1;
        }
        if count == 0 {
            return 0.0;
        }
        (sum_sq / count as f64).sqrt() as f32
    }

    /// Process a frame of signed 16-bit PCM samples and return the DTX decision.
    pub fn process_i16(&mut self, samples: &[i16]) -> DtxDecision {
        self.process_rms(Self::rms_i16(samples))
    }

    /// Process a frame of raw S16LE PCM bytes and return the DTX decision.
    pub fn process_s16le(&mut self, pcm_bytes: &[u8]) -> DtxDecision {
        self.process_rms(Self::rms_s16le(pcm_bytes))
    }

    /// Process a precomputed normalized RMS value and return the DTX decision.
    pub fn process_rms(&mut self, rms: f32) -> DtxDecision {
        self.stats.total_frames = self.stats.total_frames.saturating_add(1);

        let wake_threshold = self.effective_threshold();
        self.update_noise_floor(rms, wake_threshold);
        let effective_wake = self.effective_threshold();
        // Schmitt hysteresis on adaptive mic gates: require full threshold to wake from
        // silence, hold slightly lower (0.75x) while already transmitting to protect soft
        // trailing syllables without letting ambient floor re-trigger.
        let active_threshold = if self.config.adaptive_noise_floor && !self.in_silence {
            (effective_wake * 0.75).max(self.config.rms_threshold)
        } else {
            effective_wake
        };

        if rms >= active_threshold {
            self.hangover_remaining = self.hangover_frames;
            self.in_silence = false;
            self.frames_since_keepalive = 0;
            self.stats.audio_frames_sent = self.stats.audio_frames_sent.saturating_add(1);
            return DtxDecision::TransmitAudio;
        }

        if self.hangover_remaining > 0 {
            self.hangover_remaining -= 1;
            self.stats.audio_frames_sent = self.stats.audio_frames_sent.saturating_add(1);
            return DtxDecision::TransmitAudio;
        }

        if !self.in_silence || self.frames_since_keepalive >= self.keepalive_interval_frames {
            self.in_silence = true;
            self.frames_since_keepalive = 0;
            self.stats.keepalives_sent = self.stats.keepalives_sent.saturating_add(1);
            return DtxDecision::TransmitKeepalive;
        }

        self.frames_since_keepalive = self.frames_since_keepalive.saturating_add(1);
        self.stats.frames_suppressed = self.stats.frames_suppressed.saturating_add(1);
        DtxDecision::Suppress
    }

    /// Return `true` when the gate is currently in sustained silence mode.
    pub fn is_in_silence(&self) -> bool {
        self.in_silence
    }

    /// Return cumulative DTX statistics.
    pub fn stats(&self) -> DtxStats {
        self.stats
    }

    /// Reset gate state and telemetry counters to initial values.
    pub fn reset(&mut self) {
        self.hangover_remaining = 0;
        self.frames_since_keepalive = 0;
        self.in_silence = false;
        self.noise_floor_ema = 0.0;
        self.noise_floor_initialized = false;
        self.stats = DtxStats::default();
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::TAU;

    use super::*;

    fn tone_frame(freq_hz: f64, sample_rate_hz: u32, frames: usize, amplitude: f64) -> Vec<i16> {
        let step = TAU * freq_hz / f64::from(sample_rate_hz);
        (0..frames)
            .map(|i| (f64::from(i as u32) * step).sin() * amplitude * f64::from(i16::MAX))
            .map(|s| s.round() as i16)
            .collect()
    }

    #[test]
    fn sustained_silence_achieves_over_95_percent_packet_reduction() {
        let mut gate = DtxGate::new(DtxConfig::default());
        let silent = vec![0i16; 240];

        // 2000 frames * 5 ms = 10 seconds of sustained silence.
        for _ in 0..2000 {
            let decision = gate.process_i16(&silent);
            assert_ne!(decision, DtxDecision::TransmitAudio);
        }

        let stats = gate.stats();
        assert_eq!(stats.total_frames, 2000);
        assert_eq!(stats.audio_frames_sent, 0);
        assert!(gate.is_in_silence());
        assert!(
            (19..=22).contains(&stats.keepalives_sent),
            "expected ~2 Hz keepalive cadence (19..=22 in 10s), got {}",
            stats.keepalives_sent
        );
        assert!(
            stats.packet_reduction_ratio() > 0.95,
            "expected >95% packet reduction, got {:.4}",
            stats.packet_reduction_ratio()
        );
    }

    #[test]
    fn instant_wake_on_first_active_frame() {
        let mut gate = DtxGate::new(DtxConfig::default());
        let silent = vec![0i16; 240];
        let active = tone_frame(440.0, 48_000, 240, 0.25);

        // 1000 frames * 5 ms = 5 seconds of silence.
        for _ in 0..1000 {
            let _ = gate.process_i16(&silent);
        }
        assert!(gate.is_in_silence());

        // Very first active frame must wake immediately with zero latency.
        assert_eq!(gate.process_i16(&active), DtxDecision::TransmitAudio);
        assert!(!gate.is_in_silence());
    }

    #[test]
    fn hangover_holds_250ms_before_suppressing() {
        let mut gate = DtxGate::new(DtxConfig::default());
        let active = tone_frame(440.0, 48_000, 240, 0.25);
        let silent = vec![0i16; 240];

        assert_eq!(gate.process_i16(&active), DtxDecision::TransmitAudio);

        // First 50 silent frames (250 ms) stay in hangover and transmit full audio.
        for i in 0..50 {
            assert_eq!(
                gate.process_i16(&silent),
                DtxDecision::TransmitAudio,
                "silent frame {} (1-based) should stay in hangover",
                i + 1
            );
        }
        assert!(!gate.is_in_silence());

        // Frame 51 enters silence and emits the first keepalive.
        assert_eq!(gate.process_i16(&silent), DtxDecision::TransmitKeepalive);
        assert!(gate.is_in_silence());

        // Next 100 frames (500 ms) are suppressed until the next keepalive.
        for i in 0..100 {
            assert_eq!(
                gate.process_i16(&silent),
                DtxDecision::Suppress,
                "suppressed frame {i} before keepalive"
            );
        }
        assert_eq!(gate.process_i16(&silent), DtxDecision::TransmitKeepalive);
    }

    #[test]
    fn rms_s16le_matches_rms_i16_and_handles_odd_bytes() {
        let samples = tone_frame(440.0, 48_000, 240, 0.5);
        let mut bytes = Vec::with_capacity(samples.len() * 2 + 1);
        for &s in &samples {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        bytes.push(0xFF); // Trailing odd byte must be ignored safely.

        let r1 = DtxGate::rms_i16(&samples);
        let r2 = DtxGate::rms_s16le(&bytes);
        assert!((r1 - r2).abs() < 1e-6);
        assert!(r1 > 0.3 && r1 < 0.4);
    }

    #[test]
    fn adaptive_mic_suppresses_room_noise_and_wakes_immediately_on_speech() {
        let mut gate = DtxGate::new(DtxConfig::microphone());

        // Simulate 10 seconds (2000 x 5ms frames) of realistic MacBook mic idle room noise
        // hovering around 0.0020..0.0045 RMS (which would chatter constantly on a static 0.003 gate).
        for i in 0..2000 {
            let ambient_rms = if i % 10 == 0 {
                0.0045
            } else if i % 3 == 0 {
                0.0032
            } else {
                0.0020
            };
            let _ = gate.process_rms(ambient_rms);
        }

        let stats = gate.stats();
        assert!(gate.is_in_silence());
        assert!(
            stats.packet_reduction_ratio() > 0.94,
            "expected >94% reduction on realistic room noise, got {:.4} (threshold={:.5}, floor={:.5})",
            stats.packet_reduction_ratio(),
            gate.effective_threshold(),
            gate.noise_floor_rms()
        );
        assert!(
            gate.effective_threshold() > 0.006 && gate.effective_threshold() <= 0.025,
            "unexpected adaptive threshold: {:.5}",
            gate.effective_threshold()
        );

        // Very first quiet speech frame (0.018 RMS ≈ -35 dBFS) must wake in 0 frames.
        assert_eq!(gate.process_rms(0.018), DtxDecision::TransmitAudio);
        assert!(!gate.is_in_silence());

        // Loud speech (0.12 RMS) for 1 second must not drag the noise floor upward.
        let floor_before_speech = gate.noise_floor_rms();
        for _ in 0..200 {
            assert_eq!(gate.process_rms(0.12), DtxDecision::TransmitAudio);
        }
        assert!(
            (gate.noise_floor_rms() - floor_before_speech).abs() < 1e-5,
            "speech must not raise tracked noise floor ({:.5} -> {:.5})",
            floor_before_speech,
            gate.noise_floor_rms()
        );
    }

    #[test]
    fn adaptive_mic_clamps_ceiling_and_re_adapts_down_when_room_quiets() {
        let mut gate = DtxGate::new(DtxConfig::microphone());

        // Loud café ambient noise (0.020 RMS) must clamp at max_adaptive_threshold (0.025).
        for _ in 0..600 {
            let _ = gate.process_rms(0.020);
        }
        assert!(
            (gate.effective_threshold() - 0.025).abs() < 1e-5,
            "expected threshold clamped at 0.025, got {:.5}",
            gate.effective_threshold()
        );

        // When the room becomes quiet (0.0005 RMS), floor adapts downward quickly (< 1s).
        for _ in 0..200 {
            let _ = gate.process_rms(0.0005);
        }
        assert!(
            gate.effective_threshold() <= 0.0035,
            "expected fast downward adaptation to base floor, got {:.5}",
            gate.effective_threshold()
        );
    }
}
