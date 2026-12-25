//! Bounded jitter + adaptive-resampling (ASRC) ring buffer with a hard 40 ms silence deadman.
//!
//! Absorbs 20–100 ppm crystal oscillator drift between independent machines (e.g. Mac <-> Linux)
//! by gently nudging playback phase step within ±500 ppm around the target fill level, preventing
//! buffer clicks, underruns, and unbounded latency accumulation.

use std::collections::VecDeque;

/// Default audio sample rate across the fabric (48 kHz).
pub const DEFAULT_SAMPLE_RATE_HZ: u32 = 48_000;
/// Default 5 ms frame size per channel at 48 kHz (240 samples).
pub const DEFAULT_FRAME_SAMPLES: usize = 240;
/// Hard privacy/silence deadman timeout in milliseconds.
pub const AUDIO_DEADMAN_MS: u64 = 40;

/// Live telemetry from [`DriftCompensatingRing`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RingStats {
    pub queued_frames: usize,
    pub target_frames: usize,
    pub underruns: u64,
    pub overruns: u64,
    pub deadman_silenced: u64,
    pub revoked: bool,
}

/// Pure, deterministic, single-stream jitter buffer + linear ASRC + 40 ms silence deadman.
#[derive(Clone, Debug)]
pub struct DriftCompensatingRing {
    channels: usize,
    target_frames: usize,
    max_frames: usize,
    deadman_ms: u64,
    /// Interleaved `i16` sample storage (`channels` samples per frame).
    buf: VecDeque<i16>,
    /// Fractional sample offset in `[0.0, 1.0)` for gentle ASRC pitch-preserving drift correction.
    frac_pos: f64,
    last_push_ms: Option<u64>,
    revoked: bool,
    underruns: u64,
    overruns: u64,
    deadman_silenced: u64,
}

impl DriftCompensatingRing {
    /// Construct a ring targeting `target_ms` (typically 15 ms = 3x 5 ms packets) with `max_ms` cap.
    pub fn new(
        sample_rate_hz: u32,
        channels: usize,
        target_ms: u32,
        max_ms: u32,
        deadman_ms: u64,
    ) -> Self {
        let ch = channels.max(1);
        let frames_per_ms = (sample_rate_hz as usize / 1_000).max(1);
        let target_frames = (target_ms as usize * frames_per_ms).max(DEFAULT_FRAME_SAMPLES);
        let max_frames = (max_ms as usize * frames_per_ms).max(target_frames * 2);
        Self {
            channels: ch,
            target_frames,
            max_frames,
            deadman_ms,
            buf: VecDeque::with_capacity(max_frames * ch),
            frac_pos: 0.0,
            last_push_ms: None,
            revoked: false,
            underruns: 0,
            overruns: 0,
            deadman_silenced: 0,
        }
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
        self.buf.clear();
        self.frac_pos = 0.0;
        self.last_push_ms = None;
    }

    /// Pull `out_frames` interleaved `i16` frames into `out` at monotonic `now_ms`.
    ///
    /// Applies ±500 ppm gentle rate control around `target_frames` and enforces the hard
    /// `deadman_ms` silence rule.
    pub fn pull_frames(&mut self, out: &mut [i16], now_ms: u64) {
        let out_frames = out.len() / self.channels;
        if self.revoked {
            out.fill(0);
            return;
        }
        if let Some(last) = self.last_push_ms
            && now_ms.saturating_sub(last) > self.deadman_ms
        {
            self.buf.clear();
            self.frac_pos = 0.0;
            self.deadman_silenced = self.deadman_silenced.saturating_add(1);
            out.fill(0);
            return;
        }

        let queued_frames = self.buf.len() / self.channels;
        if queued_frames < 2 {
            self.underruns = self.underruns.saturating_add(1);
            out.fill(0);
            return;
        }
        // Fast-trim excessive startup or jitter-burst backlog back to target_frames so
        // steady-state latency never lingers near max_frames.
        if queued_frames > self.target_frames.saturating_mul(2) {
            let excess_frames = queued_frames - self.target_frames;
            let drop_samples = (excess_frames * self.channels).min(self.buf.len());
            self.buf.drain(..drop_samples);
            self.frac_pos = 0.0;
        }
        let queued_frames = self.buf.len() / self.channels;

        // Proportional drift control clamped to +/- 500 ppm (+/- 0.0005), imperceptible to humans
        // while easily absorbing 20-100 ppm oscillator skew between Mac and Linux crystals.
        let error = (queued_frames as f64 - self.target_frames as f64) / self.target_frames as f64;
        let step = 1.0 + (error * 0.0005).clamp(-0.0005, 0.0005);

        for frame_idx in 0..out_frames {
            let avail_frames = self.buf.len() / self.channels;
            if avail_frames < 2 {
                self.underruns = self.underruns.saturating_add(1);
                for ch in 0..self.channels {
                    out[frame_idx * self.channels + ch] = 0;
                }
                continue;
            }
            let alpha = self.frac_pos;
            for ch in 0..self.channels {
                let s0 = f64::from(self.buf[ch]);
                let s1 = f64::from(self.buf[self.channels + ch]);
                let interp = (s0 + (s1 - s0) * alpha)
                    .round()
                    .clamp(f64::from(i16::MIN), f64::from(i16::MAX))
                    as i16;
                out[frame_idx * self.channels + ch] = interp;
            }
            self.frac_pos += step;
            while self.frac_pos >= 1.0 {
                self.frac_pos -= 1.0;
                let drain = self.channels.min(self.buf.len());
                self.buf.drain(..drain);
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
            deadman_silenced: self.deadman_silenced,
            revoked: self.revoked,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pcm(frames: usize, channels: usize, val: i16) -> Vec<u8> {
        let mut out = Vec::with_capacity(frames * channels * 2);
        for _ in 0..(frames * channels) {
            out.extend_from_slice(&val.to_le_bytes());
        }
        out
    }

    #[test]
    fn deadman_silences_stale_audio_after_40ms() {
        let mut ring = DriftCompensatingRing::new(48_000, 1, 15, 60, AUDIO_DEADMAN_MS);
        ring.push_s16le_bytes(&make_pcm(480, 1, 12_000), 1_000);

        let mut out = vec![0i16; 240];
        ring.pull_frames(&mut out, 1_010);
        assert!(out.iter().all(|&s| s == 12_000));

        // 45 ms after last packet -> deadman triggers pure silence and flushes stale frames.
        ring.pull_frames(&mut out, 1_045);
        assert!(out.iter().all(|&s| s == 0));
        assert_eq!(ring.stats().deadman_silenced, 1);
        assert_eq!(ring.stats().queued_frames, 0);
    }

    #[test]
    fn revoke_immediately_zeroes_and_blocks_future_pushes() {
        let mut ring = DriftCompensatingRing::new(48_000, 2, 15, 60, AUDIO_DEADMAN_MS);
        ring.push_s16le_bytes(&make_pcm(480, 2, 9_000), 100);
        ring.revoke();
        ring.push_s16le_bytes(&make_pcm(480, 2, 9_000), 105);

        let mut out = vec![1i16; 480];
        ring.pull_frames(&mut out, 110);
        assert!(out.iter().all(|&s| s == 0));
        assert!(ring.stats().revoked);
    }
}
