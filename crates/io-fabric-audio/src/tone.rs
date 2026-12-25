//! Deterministic sine-wave tone generator for end-to-end audio loopback verification.

use std::f64::consts::TAU;

/// Continuous-phase sine-wave generator producing interleaved S16LE PCM bytes.
#[derive(Clone, Debug)]
pub struct ToneGenerator {
    freq_hz: f64,
    sample_rate_hz: f64,
    channels: usize,
    amplitude: f64,
    phase: f64,
}

impl ToneGenerator {
    /// Create a sine tone generator (e.g. 440 Hz at 48 kHz, amplitude 0.2).
    #[must_use]
    pub fn new(freq_hz: f64, sample_rate_hz: u32, channels: usize, amplitude: f64) -> Self {
        Self {
            freq_hz,
            sample_rate_hz: f64::from(sample_rate_hz),
            channels: channels.max(1),
            amplitude: amplitude.clamp(0.0, 0.95),
            phase: 0.0,
        }
    }

    /// Render `frames` interleaved S16LE PCM frames into raw little-endian bytes.
    pub fn next_s16le_bytes(&mut self, frames: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(frames * self.channels * 2);
        let step = TAU * self.freq_hz / self.sample_rate_hz;
        for _ in 0..frames {
            let sample = (self.phase.sin() * self.amplitude * f64::from(i16::MAX)).round() as i16;
            self.phase = (self.phase + step) % TAU;
            let bytes = sample.to_le_bytes();
            for _ in 0..self.channels {
                out.extend_from_slice(&bytes);
            }
        }
        out
    }
}
