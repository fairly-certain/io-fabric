//! Bounded jitter + continuous-phase adaptive-resampling (ASRC) ring buffer with
//! out-of-order packet guard, soft underrun decay, and configurable silence deadman.
//!
//! Handles both fixed sample-rate conversion (for example 48 kHz Linux `PipeWire` ->
//! 44.1 kHz macOS Bluetooth A2DP) and 20–100 ppm crystal oscillator drift inside one
//! continuous fractional phase accumulator, eliminating 5 ms boundary clicks.

use std::collections::VecDeque;

/// Default audio sample rate across the fabric (48 kHz).
pub const DEFAULT_SAMPLE_RATE_HZ: u32 = 48_000;
/// Default 5 ms frame size per channel at 48 kHz (240 samples).
pub const DEFAULT_FRAME_SAMPLES: usize = 240;
/// Hard privacy/silence deadman timeout in milliseconds for virtual microphones.
pub const AUDIO_DEADMAN_MS: u64 = 40;
/// Playback silence deadman timeout in milliseconds (absorbs brief Wi-Fi beacon jitter).
pub const PLAYBACK_DEADMAN_MS: u64 = 120;

/// Live telemetry from [`DriftCompensatingRing`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RingStats {
    pub queued_frames: usize,
    pub target_frames: usize,
    pub underruns: u64,
    pub overruns: u64,
    pub out_of_order_dropped: u64,
    pub deadman_silenced: u64,
    pub revoked: bool,
}

/// Pure, deterministic jitter buffer + continuous-phase linear ASRC + silence deadman.
#[derive(Clone, Debug)]
pub struct DriftCompensatingRing {
    channels: usize,
    base_step: f64,
    target_frames: usize,
    max_frames: usize,
    deadman_ms: u64,
    /// Interleaved `i16` sample storage (`channels` samples per frame).
    buf: VecDeque<i16>,
    /// Continuous fractional sample offset in `[0.0, 1.0)` across chunk boundaries.
    frac_pos: f64,
    /// Last output sample per channel for click-free exponential underrun decay.
    last_out: Vec<f32>,
    /// Whether the ring has prebuffered to `target_frames` after startup or an underrun.
    primed: bool,
    last_seq: Option<u32>,
    last_push_ms: Option<u64>,
    revoked: bool,
    underruns: u64,
    overruns: u64,
    out_of_order_dropped: u64,
    deadman_silenced: u64,
}

impl DriftCompensatingRing {
    /// Construct a ring with matching input and output sample rates.
    pub fn new(
        sample_rate_hz: u32,
        channels: usize,
        target_ms: u32,
        max_ms: u32,
        deadman_ms: u64,
    ) -> Self {
        Self::with_resample(
            sample_rate_hz,
            sample_rate_hz,
            channels,
            target_ms,
            max_ms,
            deadman_ms,
        )
    }

    /// Construct a ring converting continuously from `in_sample_rate_hz` to `out_sample_rate_hz`
    /// while adaptively tracking `target_ms` occupancy.
    pub fn with_resample(
        in_sample_rate_hz: u32,
        out_sample_rate_hz: u32,
        channels: usize,
        target_ms: u32,
        max_ms: u32,
        deadman_ms: u64,
    ) -> Self {
        let ch = channels.max(1);
        let in_rate = in_sample_rate_hz.max(8_000);
        let out_rate = out_sample_rate_hz.max(8_000);
        let frames_per_ms = (in_rate as usize / 1_000).max(1);
        let target_frames = (target_ms as usize * frames_per_ms).max(DEFAULT_FRAME_SAMPLES);
        let max_frames = (max_ms as usize * frames_per_ms).max(target_frames * 3);
        Self {
            channels: ch,
            base_step: f64::from(in_rate) / f64::from(out_rate),
            target_frames,
            max_frames,
            deadman_ms,
            buf: VecDeque::with_capacity(max_frames * ch),
            frac_pos: 0.0,
            last_out: vec![0.0; ch],
            primed: false,
            last_seq: None,
            last_push_ms: None,
            revoked: false,
            underruns: 0,
            overruns: 0,
            out_of_order_dropped: 0,
            deadman_silenced: 0,
        }
    }

    /// Push sequenced interleaved little-endian S16LE bytes, dropping stale out-of-order packets.
    pub fn push_sequenced_s16le_bytes(&mut self, seq: u32, bytes: &[u8], now_ms: u64) {
        if let Some(prev) = self.last_seq {
            let diff = seq.wrapping_sub(prev);
            // Drop duplicate (0) or backwards-wrapped stale packets (> 2^31).
            if diff == 0 || diff > 0x8000_0000 {
                self.out_of_order_dropped = self.out_of_order_dropped.saturating_add(1);
                return;
            }
        }
        self.last_seq = Some(seq);
        self.push_s16le_bytes(bytes, now_ms);
    }

    /// Push interleaved little-endian S16LE bytes received at monotonic `now_ms`.
    pub fn push_s16le_bytes(&mut self, bytes: &[u8], now_ms: u64) {
        if self.revoked {
            return;
        }
        let sample_count = bytes.len() / 2;
        let frame_count = sample_count / self.channels;
        if frame_count == 0 {
            return;
        }
        let max_samples = self.max_frames * self.channels;
        let incoming_samples = frame_count * self.channels;
        if self.buf.len() + incoming_samples > max_samples {
            let drop_samples = (self.buf.len() + incoming_samples) - max_samples;
            let drop_frames = drop_samples.div_ceil(self.channels);
            let actual_drop = (drop_frames * self.channels).min(self.buf.len());
            self.buf.drain(..actual_drop);
            self.overruns = self.overruns.saturating_add(1);
        }
        for &chunk in bytes[..incoming_samples * 2].as_chunks::<2>().0 {
            let sample = i16::from_le_bytes(chunk);
            self.buf.push_back(sample);
        }
        self.last_push_ms = Some(now_ms);
    }

    /// Immediately zero and lock the ring so no stale audio can ever play after revocation.
    pub fn revoke(&mut self) {
        self.revoked = true;
        self.primed = false;
        self.buf.clear();
        self.frac_pos = 0.0;
        self.last_out.fill(0.0);
        self.last_push_ms = None;
    }

    /// Pull `out` interleaved `f32` samples in `[-1.0, 1.0]` scaled by `gain` at monotonic `now_ms`.
    ///
    /// Designed to be called directly from a real-time OS audio callback (`CoreAudio`) with
    /// continuous fractional resampling and click-free underrun decay.
    pub fn pull_f32_scaled(&mut self, out: &mut [f32], gain: f32, now_ms: u64) {
        let out_frames = out.len() / self.channels;
        if self.revoked {
            self.last_out.fill(0.0);
            out.fill(0.0);
            return;
        }
        if let Some(last) = self.last_push_ms
            && now_ms.saturating_sub(last) > self.deadman_ms
        {
            self.buf.clear();
            self.frac_pos = 0.0;
            self.primed = false;
            self.deadman_silenced = self.deadman_silenced.saturating_add(1);
            self.fade_to_silence_f32(out);
            return;
        }

        let queued_frames = self.buf.len() / self.channels;
        if !self.primed {
            if queued_frames < self.target_frames {
                self.fade_to_silence_f32(out);
                return;
            }
            self.primed = true;
        }
        if queued_frames < 2 {
            self.underruns = self.underruns.saturating_add(1);
            self.primed = false;
            self.fade_to_silence_f32(out);
            return;
        }

        // Gentle proportional ASRC: +/- 500 ppm in steady state, expanding smoothly up to +/- 1.5%
        // if a Wi-Fi burst pushed occupancy far above target_frames (never hard-dropping samples).
        let error = (queued_frames as f64 - self.target_frames as f64) / self.target_frames as f64;
        let max_adjust = if error.abs() > 0.75 { 0.015 } else { 0.001 };
        let adjust = (error * 0.002).clamp(-max_adjust, max_adjust);
        let step = self.base_step * (1.0 + adjust);

        for frame_idx in 0..out_frames {
            let avail_frames = self.buf.len() / self.channels;
            if avail_frames < 2 {
                self.underruns = self.underruns.saturating_add(1);
                self.primed = false;
                for ch in 0..self.channels {
                    self.last_out[ch] *= 0.90;
                    out[frame_idx * self.channels + ch] = self.last_out[ch];
                }
                continue;
            }
            let alpha = self.frac_pos;
            for ch in 0..self.channels {
                let s0 = f64::from(self.buf[ch]);
                let s1 = f64::from(self.buf[self.channels + ch]);
                let interp = ((s0 + (s1 - s0) * alpha) as f32 / 32_768.0) * gain;
                let clamped = interp.clamp(-1.0, 1.0);
                self.last_out[ch] = clamped;
                out[frame_idx * self.channels + ch] = clamped;
            }
            self.frac_pos += step;
            while self.frac_pos >= 1.0 {
                self.frac_pos -= 1.0;
                let drain = self.channels.min(self.buf.len());
                self.buf.drain(..drain);
            }
        }
    }

    /// Pull `out` interleaved `i16` frames at monotonic `now_ms`.
    pub fn pull_frames(&mut self, out: &mut [i16], now_ms: u64) {
        let mut f32_buf = vec![0.0_f32; out.len()];
        self.pull_f32_scaled(&mut f32_buf, 1.0, now_ms);
        for (dst, &s) in out.iter_mut().zip(f32_buf.iter()) {
            *dst = (s * 32_767.0)
                .round()
                .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
        }
    }

    fn fade_to_silence_f32(&mut self, out: &mut [f32]) {
        let out_frames = out.len() / self.channels;
        for frame_idx in 0..out_frames {
            for ch in 0..self.channels {
                self.last_out[ch] *= 0.90;
                if self.last_out[ch].abs() < 1e-5 {
                    self.last_out[ch] = 0.0;
                }
                out[frame_idx * self.channels + ch] = self.last_out[ch];
            }
        }
    }

    /// Snapshot current buffer health counters.
    #[must_use]
    pub fn stats(&self) -> RingStats {
        RingStats {
            queued_frames: self.buf.len() / self.channels,
            target_frames: self.target_frames,
            underruns: self.underruns,
            overruns: self.overruns,
            out_of_order_dropped: self.out_of_order_dropped,
            deadman_silenced: self.deadman_silenced,
            revoked: self.revoked,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tone::ToneGenerator;

    fn make_pcm(frames: usize, channels: usize, val: i16) -> Vec<u8> {
        let mut out = Vec::with_capacity(frames * channels * 2);
        for _ in 0..(frames * channels) {
            out.extend_from_slice(&val.to_le_bytes());
        }
        out
    }

    #[test]
    fn deadman_silences_stale_audio_after_40ms() {
        let mut ring = DriftCompensatingRing::new(48_000, 1, 10, 60, AUDIO_DEADMAN_MS);
        ring.push_s16le_bytes(&make_pcm(960, 1, 12_000), 1_000);

        let mut out = vec![0i16; 240];
        ring.pull_frames(&mut out, 1_010);
        assert!(out.iter().all(|&s| (s - 12_000).abs() <= 2));

        // 45 ms after last packet -> deadman triggers fade-to-silence and flushes stale frames.
        ring.pull_frames(&mut out, 1_045);
        assert_eq!(*out.last().unwrap(), 0);
        assert_eq!(ring.stats().deadman_silenced, 1);
        assert_eq!(ring.stats().queued_frames, 0);
    }

    #[test]
    fn revoke_immediately_zeroes_and_blocks_future_pushes() {
        let mut ring = DriftCompensatingRing::new(48_000, 2, 10, 60, AUDIO_DEADMAN_MS);
        ring.push_s16le_bytes(&make_pcm(960, 2, 9_000), 100);
        ring.revoke();
        ring.push_s16le_bytes(&make_pcm(960, 2, 9_000), 105);

        let mut out = vec![1i16; 480];
        ring.pull_frames(&mut out, 110);
        assert!(out.iter().all(|&s| s == 0));
        assert!(ring.stats().revoked);
    }

    #[test]
    fn continuous_48k_to_44k1_resampling_has_zero_underruns_or_boundary_clicks() {
        let mut ring =
            DriftCompensatingRing::with_resample(48_000, 44_100, 2, 35, 120, PLAYBACK_DEADMAN_MS);
        let mut tone = ToneGenerator::new(440.0, 48_000, 2, 0.4);

        // Pre-fill 40 ms (8 packets of 5 ms).
        for seq in 0u32..8 {
            let pcm = tone.next_s16le_bytes(240);
            ring.push_sequenced_s16le_bytes(seq, &pcm, u64::from(seq) * 5);
        }

        // Stream 100 x 5 ms packets at 48 kHz while pulling ~220.5 frames/5ms at 44.1 kHz
        // (alternating 220 and 221 frames, matching real CoreAudio 44.1 kHz callbacks).
        let mut max_step = 0.0_f32;
        let mut prev_left: Option<f32> = None;
        for step in 0u32..100 {
            let seq = 8 + step;
            let now_ms = u64::from(seq) * 5;
            let pcm = tone.next_s16le_bytes(240);
            ring.push_sequenced_s16le_bytes(seq, &pcm, now_ms);

            let out_frames = if step % 2 == 0 { 220 } else { 221 };
            let mut out = vec![0.0_f32; out_frames * 2];
            ring.pull_f32_scaled(&mut out, 1.0, now_ms);
            for frame in out.as_chunks::<2>().0 {
                if let Some(p) = prev_left {
                    max_step = max_step.max((frame[0] - p).abs());
                }
                prev_left = Some(frame[0]);
            }
        }

        let stats = ring.stats();
        assert_eq!(stats.underruns, 0);
        assert_eq!(stats.overruns, 0);
        // 440 Hz sine at 44.1 kHz with amplitude 0.4 has theoretical max sample delta ~0.025;
        // any phase-reset click would jump >0.15.
        assert!(
            max_step < 0.05,
            "unexpected discontinuity in 48k->44.1k stream: max_step={max_step}"
        );
    }

    #[test]
    fn out_of_order_and_duplicate_packets_are_dropped() {
        let mut ring = DriftCompensatingRing::new(48_000, 1, 10, 60, AUDIO_DEADMAN_MS);
        let chunk = make_pcm(240, 1, 100);
        ring.push_sequenced_s16le_bytes(10, &chunk, 100);
        ring.push_sequenced_s16le_bytes(10, &chunk, 105); // duplicate
        ring.push_sequenced_s16le_bytes(9, &chunk, 110); // stale out-of-order
        assert_eq!(ring.stats().queued_frames, 240);
        assert_eq!(ring.stats().out_of_order_dropped, 2);
    }
}
