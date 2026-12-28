//! Lock-free, wait-free real-time SPSC audio pipelines backed by `rtrb`.
//!
//! Provides:
//! - [`LockFreeAudioInput`], [`LockFreeAudioOutput`], [`LockFreeAudioControl`], and
//!   [`lock_free_audio_pair`]: zero-mutex, zero-allocation playback pipeline with asymmetric
//!   inter-arrival jitter EMA, adaptive PI target tracking (15 ms Ethernet floor to 35 ms
//!   Wi-Fi ceiling), continuous-phase Catmull-Rom cubic ASRC (±0.3% / ±3000 ppm cap),
//!   DTX keepalive handling, deadman silence, and immediate revocation.
//! - [`LockFreeMicInput`], [`LockFreeMicOutput`], and [`lock_free_mic_pair`]: zero-mutex,
//!   zero-allocation capture ring with continuous linear mono downmix/resampling.

use crate::ring::{DEFAULT_FRAME_SAMPLES, PLAYBACK_DEADMAN_MS, RingStats};
use rtrb::{Consumer, Producer, RingBuffer};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
#[cfg(any(feature = "tokio-io", test))]
use std::time::Duration;

/// Sentinel stored in `AudioRtShared::last_push_ms` when no packet has arrived or after revoke.
const NO_PUSH_SENTINEL: u64 = u64::MAX;

/// Pre-allocated scratch buffer capacity in frames for zero-alloc callback channel conversion.
const SCRATCH_FRAMES: usize = 4_096;

/// Minimum deadman timeout in milliseconds while actively receiving DTX silence keepalives.
const DTX_DEADMAN_FLOOR_MS: u64 = 1_500;

/// Configuration for the lock-free adaptive PI jitter buffer and cubic ASRC controller.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveJitterConfig {
    /// Low-latency target floor in milliseconds (Ethernet baseline).
    pub min_target_ms: u32,
    /// Upper target ceiling in milliseconds (Wi-Fi jitter absorption).
    pub max_target_ms: u32,
    /// Maximum ring buffer capacity in milliseconds.
    pub max_ms: u32,
    /// Silence deadman timeout in milliseconds for active streams.
    pub deadman_ms: u64,
    /// Maximum fractional ASRC rate adjustment (e.g. `0.003` = ±3000 ppm = ±0.3%).
    pub max_rate_adjust: f64,
    /// Proportional gain on normalized fill error.
    pub kp: f64,
    /// Integral gain on normalized fill error (anti-windup clamped to ±`max_rate_adjust * 0.5`).
    pub ki: f64,
    /// Expected inter-packet arrival interval in milliseconds (default `5.0`).
    pub expected_packet_interval_ms: f64,
}

impl Default for AdaptiveJitterConfig {
    fn default() -> Self {
        Self {
            min_target_ms: 15,
            max_target_ms: 55,
            max_ms: 240,
            deadman_ms: PLAYBACK_DEADMAN_MS,
            max_rate_adjust: 0.003,
            kp: 0.0018,
            ki: 0.00035,
            expected_packet_interval_ms: 5.0,
        }
    }
}

/// Live telemetry snapshot from the lock-free real-time playback ring.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RtRingStats {
    /// Core ring counters compatible with [`RingStats`].
    pub base: RingStats,
    /// Current inter-arrival jitter EMA in microseconds.
    pub jitter_ema_us: u32,
    /// Current ASRC fractional rate adjustment in parts per million (ppm).
    pub rate_ppm_offset: i32,
    /// Whether the sender is currently signalling DTX silence via keepalives.
    pub dtx_silent: bool,
}

#[derive(Debug)]
struct AudioRtShared {
    queued_frames: AtomicUsize,
    target_frames: AtomicUsize,
    underruns: AtomicU64,
    overruns: AtomicU64,
    out_of_order_dropped: AtomicU64,
    deadman_silenced: AtomicU64,
    revoked: AtomicBool,
    dtx_silent: AtomicBool,
    dtx_wake_epoch: AtomicU64,
    jitter_us_ema: AtomicU32,
    jitter_us_peak: AtomicU32,
    rate_ppm_offset: AtomicI32,
    last_push_ms: AtomicU64,
}

impl AudioRtShared {
    fn new(initial_target_frames: usize) -> Self {
        Self {
            queued_frames: AtomicUsize::new(0),
            target_frames: AtomicUsize::new(initial_target_frames),
            underruns: AtomicU64::new(0),
            overruns: AtomicU64::new(0),
            out_of_order_dropped: AtomicU64::new(0),
            deadman_silenced: AtomicU64::new(0),
            revoked: AtomicBool::new(false),
            dtx_silent: AtomicBool::new(false),
            dtx_wake_epoch: AtomicU64::new(0),
            jitter_us_ema: AtomicU32::new(0),
            jitter_us_peak: AtomicU32::new(0),
            rate_ppm_offset: AtomicI32::new(0),
            last_push_ms: AtomicU64::new(NO_PUSH_SENTINEL),
        }
    }

    fn revoke(&self) {
        self.revoked.store(true, Ordering::Release);
        self.last_push_ms.store(NO_PUSH_SENTINEL, Ordering::Release);
        self.dtx_silent.store(false, Ordering::Release);
        self.queued_frames.store(0, Ordering::Release);
        self.rate_ppm_offset.store(0, Ordering::Release);
    }

    fn rt_stats(&self) -> RtRingStats {
        RtRingStats {
            base: RingStats {
                queued_frames: self.queued_frames.load(Ordering::Relaxed),
                target_frames: self.target_frames.load(Ordering::Relaxed),
                underruns: self.underruns.load(Ordering::Relaxed),
                overruns: self.overruns.load(Ordering::Relaxed),
                out_of_order_dropped: self.out_of_order_dropped.load(Ordering::Relaxed),
                deadman_silenced: self.deadman_silenced.load(Ordering::Relaxed),
                revoked: self.revoked.load(Ordering::Acquire),
            },
            jitter_ema_us: self.jitter_us_ema.load(Ordering::Relaxed),
            rate_ppm_offset: self.rate_ppm_offset.load(Ordering::Relaxed),
            dtx_silent: self.dtx_silent.load(Ordering::Acquire),
        }
    }

    fn ring_stats(&self) -> RingStats {
        self.rt_stats().base
    }
}

/// Lock-free atomic handle for revoking and observing a [`lock_free_audio_pair`].
#[derive(Clone, Debug)]
pub struct LockFreeAudioControl {
    shared: Arc<AudioRtShared>,
}

impl LockFreeAudioControl {
    /// Immediately mark the playback ring as revoked so output zeroes on the next callback.
    pub fn revoke(&self) {
        self.shared.revoke();
    }

    /// Snapshot full real-time playback telemetry.
    pub fn stats(&self) -> RtRingStats {
        self.shared.rt_stats()
    }

    /// Snapshot base [`RingStats`] counters.
    pub fn ring_stats(&self) -> RingStats {
        self.shared.ring_stats()
    }
}

/// Producer endpoint of the lock-free playback ring (owned by the network/demux thread).
pub struct LockFreeAudioInput {
    producer: Producer<i16>,
    shared: Arc<AudioRtShared>,
    channels: usize,
    capacity_samples: usize,
    last_seq: Option<u32>,
    last_arrival_us: Option<u64>,
    jitter_ema_us: f64,
    jitter_peak_us: f64,
    jitter_peak_hold_until_us: u64,
    max_jitter_peak_us: f64,
    expected_interval_us: f64,
}

impl fmt::Debug for LockFreeAudioInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LockFreeAudioInput")
            .field("channels", &self.channels)
            .field("capacity_samples", &self.capacity_samples)
            .field("last_seq", &self.last_seq)
            .field("jitter_ema_us", &self.jitter_ema_us)
            .field("revoked", &self.shared.revoked.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl LockFreeAudioInput {
    /// Push sequenced interleaved little-endian S16LE bytes stamped in milliseconds.
    pub fn push_sequenced_s16le_bytes(&mut self, seq: u32, bytes: &[u8], now_ms: u64) {
        self.push_sequenced_s16le_bytes_us(seq, bytes, now_ms.saturating_mul(1_000));
    }

    /// Update both the short-term jitter EMA (for telemetry) and a hold-then-decay
    /// peak-jitter envelope so periodic Wi-Fi/BT coex stalls (e.g. 35–45 ms every 500 ms) keep
    /// full playout headroom across the 600 ms hold window while decaying swiftly back to
    /// `min_target_ms` (~1.1 s) when the link returns to clean Ethernet.
    fn update_jitter_estimators(&mut self, diff: u32, now_us: u64) {
        /// Ignore pauses longer than 120 ms (DTX wake / stream restart) when tracking peak jitter.
        const MAX_ACTIVE_COEX_GAP_US: u64 = 120_000;
        /// Hold peak jitter for 600 ms in wall time (not packet count) so multi-packet bursts
        /// after a 500–525 ms Wi-Fi/BT coex stall never eat into the hold window.
        const PEAK_HOLD_US: u64 = 600_000;
        /// Fast exponential release after hold expires (~0.2% remaining after 100 clean packets).
        const PEAK_DECAY_PER_PACKET: f64 = 0.94;

        if diff == 1
            && let Some(prev_us) = self.last_arrival_us
        {
            if now_us < prev_us {
                // Ignore backwards clock steps so we never fabricate a jitter spike or freeze
                // peak-jitter release waiting for `now_us` to catch up to an old watermark.
                self.jitter_peak_hold_until_us = self.jitter_peak_hold_until_us.min(now_us);
                self.last_arrival_us = Some(now_us);
                return;
            }
            let delta_us = now_us - prev_us;
            let dev_us = (delta_us as f64 - self.expected_interval_us).abs();
            let alpha = if dev_us > self.jitter_ema_us {
                0.25
            } else {
                0.04
            };
            self.jitter_ema_us += alpha * (dev_us - self.jitter_ema_us);
            self.shared.jitter_us_ema.store(
                self.jitter_ema_us.round().max(0.0) as u32,
                Ordering::Relaxed,
            );

            if delta_us <= MAX_ACTIVE_COEX_GAP_US {
                let clamped_dev = dev_us.min(self.max_jitter_peak_us);
                if clamped_dev >= self.jitter_peak_us * 0.85 && clamped_dev >= 2_000.0 {
                    self.jitter_peak_us = self.jitter_peak_us.max(clamped_dev);
                    self.jitter_peak_hold_until_us = now_us.saturating_add(PEAK_HOLD_US);
                } else if now_us < self.jitter_peak_hold_until_us {
                    // Hold steady across the 600 ms coex cycle window.
                } else {
                    self.jitter_peak_us *= PEAK_DECAY_PER_PACKET;
                    if self.jitter_peak_us < 100.0 {
                        self.jitter_peak_us = 0.0;
                    }
                }
                self.shared.jitter_us_peak.store(
                    self.jitter_peak_us.round().max(0.0) as u32,
                    Ordering::Relaxed,
                );
            }
        }
        self.last_arrival_us = Some(now_us);
    }

    /// Push sequenced interleaved little-endian S16LE bytes stamped in microseconds.
    ///
    /// Drops duplicate or stale out-of-order packets, updates the asymmetric inter-arrival
    /// jitter EMA and peak envelope on consecutive sequence numbers (`diff == 1`), clears DTX
    /// silence, and writes whole channel-aligned frames into the SPSC ring without blocking.
    pub fn push_sequenced_s16le_bytes_us(&mut self, seq: u32, bytes: &[u8], now_us: u64) {
        if self.shared.revoked.load(Ordering::Acquire) {
            return;
        }
        let Some(diff) = self.accept_seq(seq) else {
            return;
        };

        self.update_jitter_estimators(diff, now_us);

        let sample_count = bytes.len() / 2;
        let frame_count = sample_count / self.channels;
        if frame_count == 0 {
            return;
        }

        let stamp_ms = now_us / 1_000;

        let avail_slots = self.producer.slots();
        let max_frames_fit = avail_slots / self.channels;
        let frames_to_write = frame_count.min(max_frames_fit);
        if frames_to_write < frame_count {
            self.shared.overruns.fetch_add(1, Ordering::Relaxed);
        }

        let samples_to_write = frames_to_write * self.channels;
        if samples_to_write > 0
            && let Ok(chunk) = self.producer.write_chunk_uninit(samples_to_write)
        {
            let iter = bytes[..samples_to_write * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&pair| i16::from_le_bytes(pair));
            chunk.fill_from_iter(iter);
        }

        self.clear_dtx_silent_after_push();
        self.shared.last_push_ms.store(stamp_ms, Ordering::Release);
        self.update_queued_frames();
    }

    /// Directly push interleaved `i16` samples (for decoded or PLC frames) without byte encoding.
    pub fn push_s16le_samples(&mut self, samples: &[i16], now_ms: u64) {
        if self.shared.revoked.load(Ordering::Acquire) {
            return;
        }
        let frame_count = samples.len() / self.channels;
        if frame_count == 0 {
            return;
        }

        let avail_slots = self.producer.slots();
        let max_frames_fit = avail_slots / self.channels;
        let frames_to_write = frame_count.min(max_frames_fit);
        if frames_to_write < frame_count {
            self.shared.overruns.fetch_add(1, Ordering::Relaxed);
        }

        let samples_to_write = frames_to_write * self.channels;
        if samples_to_write > 0
            && let Ok(chunk) = self.producer.write_chunk_uninit(samples_to_write)
        {
            chunk.fill_from_iter(samples[..samples_to_write].iter().copied());
        }

        self.clear_dtx_silent_after_push();
        self.shared.last_push_ms.store(now_ms, Ordering::Release);
        self.update_queued_frames();
    }

    /// Push sequenced interleaved `i16` samples (e.g. decoded `IMA-ADPCM` or `PCM16`),
    /// updating sequence tracking and the asymmetric inter-arrival jitter EMA.
    pub fn push_sequenced_s16le_samples(&mut self, seq: u32, samples: &[i16], now_ms: u64) {
        self.push_sequenced_s16le_samples_us(seq, samples, now_ms.saturating_mul(1_000));
    }

    /// Push sequenced interleaved `i16` samples stamped in microseconds.
    pub fn push_sequenced_s16le_samples_us(&mut self, seq: u32, samples: &[i16], now_us: u64) {
        if self.shared.revoked.load(Ordering::Acquire) {
            return;
        }
        let Some(diff) = self.accept_seq(seq) else {
            return;
        };

        self.update_jitter_estimators(diff, now_us);

        self.push_s16le_samples(samples, now_us / 1_000);
    }

    /// Record a sequenced DTX silence keepalive without corrupting the jitter EMA.
    pub fn push_dtx_keepalive(&mut self, seq: u32, now_ms: u64) {
        if self.shared.revoked.load(Ordering::Acquire) {
            return;
        }
        if self.accept_seq(seq).is_none() {
            return;
        }
        self.shared.dtx_silent.store(true, Ordering::Release);
        self.shared.last_push_ms.store(now_ms, Ordering::Release);
        self.last_arrival_us = None;
    }

    /// Immediately mark the playback ring as revoked.
    pub fn revoke(&self) {
        self.shared.revoke();
    }

    /// Snapshot full real-time playback telemetry.
    pub fn stats(&self) -> RtRingStats {
        self.shared.rt_stats()
    }

    /// Snapshot base [`RingStats`] counters.
    pub fn ring_stats(&self) -> RingStats {
        self.shared.ring_stats()
    }

    /// Clone a lock-free atomic control handle for external revocation or telemetry polling.
    pub fn control(&self) -> LockFreeAudioControl {
        LockFreeAudioControl {
            shared: Arc::clone(&self.shared),
        }
    }

    fn accept_seq(&mut self, seq: u32) -> Option<u32> {
        if let Some(prev) = self.last_seq {
            let diff = seq.wrapping_sub(prev);
            if diff == 0 || diff > 0x8000_0000 {
                self.shared
                    .out_of_order_dropped
                    .fetch_add(1, Ordering::Relaxed);
                return None;
            }
            self.last_seq = Some(seq);
            Some(diff)
        } else {
            self.last_seq = Some(seq);
            Some(1)
        }
    }

    #[inline]
    fn clear_dtx_silent_after_push(&self) {
        // Samples are already committed to `self.producer` before clearing `dtx_silent`, and
        // `dtx_wake_epoch` is bumped before `dtx_silent` turns `false` so a consumer reading
        // `dtx_silent` then `dtx_wake_epoch` never observes `dtx_silent == false` without the
        // matching wake epoch.
        if self.shared.dtx_silent.load(Ordering::Acquire) {
            self.shared.dtx_wake_epoch.fetch_add(1, Ordering::Release);
            self.shared.dtx_silent.store(false, Ordering::Release);
        }
    }

    fn update_queued_frames(&self) {
        let queued_samples = self.capacity_samples.saturating_sub(self.producer.slots());
        self.shared
            .queued_frames
            .store(queued_samples / self.channels, Ordering::Relaxed);
    }
}

/// Consumer endpoint of the lock-free playback ring (owned exclusively by the RT audio callback).
pub struct LockFreeAudioOutput {
    consumer: Consumer<i16>,
    shared: Arc<AudioRtShared>,
    channels: usize,
    in_sample_rate_hz: u32,
    out_sample_rate_hz: u32,
    in_frames_per_ms: f64,
    base_step: f64,
    config: AdaptiveJitterConfig,
    /// Fixed 4-frame sliding history `[f0, f1, f2, f3]` for Catmull-Rom cubic interpolation.
    hist: Vec<f32>,
    hist_len: usize,
    /// Continuous fractional position in `[0.0, 1.0)` between `f1` and `f2`.
    frac_pos: f64,
    /// Last emitted sample per channel for click-free exponential decay to silence.
    last_out: Vec<f32>,
    primed: bool,
    /// True only when priming directly out of a DTX silence wake (fast 15 ms onset); false for
    /// post-underrun or cold-start re-priming which must build the full peak-jitter target.
    dtx_waking: bool,
    seen_dtx_wake_epoch: u64,
    pi_integral: f64,
    smoothed_target_frames: f64,
    /// Click-free per-frame linear gain state slewing toward the caller's target gain (~10 ms full-scale).
    current_gain: Option<f32>,
    gain_slew_per_frame: f32,
    /// Pre-allocated scratch buffer for zero-allocation channel conversion.
    scratch: Vec<f32>,
}

impl fmt::Debug for LockFreeAudioOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LockFreeAudioOutput")
            .field("channels", &self.channels)
            .field("in_sample_rate_hz", &self.in_sample_rate_hz)
            .field("out_sample_rate_hz", &self.out_sample_rate_hz)
            .field("hist_len", &self.hist_len)
            .field("primed", &self.primed)
            .field("smoothed_target_frames", &self.smoothed_target_frames)
            .finish_non_exhaustive()
    }
}

impl LockFreeAudioOutput {
    /// Pull interleaved `f32` samples scaled by `gain` with adaptive PI jitter tracking and
    /// continuous-phase Catmull-Rom cubic ASRC. Performs zero mutex locks and zero heap allocations.
    pub fn pull_f32_scaled(&mut self, out: &mut [f32], gain: f32, now_ms: u64) {
        let ch = self.channels;
        let out_frames = out.len() / ch;
        if out_frames == 0 {
            return;
        }

        if self.shared.revoked.load(Ordering::Acquire) {
            self.drain_and_reset();
            self.last_out.fill(0.0);
            self.shared.queued_frames.store(0, Ordering::Release);
            self.shared.rate_ppm_offset.store(0, Ordering::Release);
            out.fill(0.0);
            return;
        }

        let dtx_silent = self.shared.dtx_silent.load(Ordering::Acquire);
        let last_push = self.shared.last_push_ms.load(Ordering::Acquire);
        if last_push != NO_PUSH_SENTINEL {
            let effective_deadman = if dtx_silent {
                self.config.deadman_ms.max(DTX_DEADMAN_FLOOR_MS)
            } else {
                self.config.deadman_ms
            };
            if now_ms.saturating_sub(last_push) > effective_deadman {
                self.drain_and_reset();
                self.shared.queued_frames.store(0, Ordering::Relaxed);
                self.shared.rate_ppm_offset.store(0, Ordering::Relaxed);
                self.shared.deadman_silenced.fetch_add(1, Ordering::Relaxed);
                self.fade_to_silence_f32(out);
                return;
            }
        }

        let avail_frames = self.consumer.slots() / ch + self.buffered_ahead_frames();
        self.shared
            .queued_frames
            .store(avail_frames, Ordering::Relaxed);

        let min_ms = f64::from(self.config.min_target_ms);
        let max_ms = f64::from(self.config.max_target_ms).max(min_ms);
        let callback_in_frames = (out_frames as f64 * self.base_step).ceil() as usize + 4;
        let dtx_preroll_frames = (10.0 * self.in_frames_per_ms).round().max(4.0) as usize;
        let min_target_frames = (min_ms * self.in_frames_per_ms).round().max(4.0) as usize;
        let pkt_in_frames = (self.config.expected_packet_interval_ms.max(0.0)
            * self.in_frames_per_ms)
            .ceil() as usize;
        // Prime DTX silence wakes at `min_target_frames` (~15 ms) so speech starts immediately
        // without first-syllable clipping, while post-underrun / non-DTX re-primes wait for full
        // `target_frames` (~55 ms under coex stalls) so periodic Wi-Fi bursts never cause repeat
        // dropouts.
        let wake_prime_threshold = min_target_frames
            .max(dtx_preroll_frames)
            .max(callback_in_frames.saturating_add(pkt_in_frames));

        // Check DTX wake epoch BEFORE computing the target-frame snap so exiting DTX silence
        // never triggers the non-DTX post-underrun target snap.
        let wake_epoch = self.shared.dtx_wake_epoch.load(Ordering::Acquire);
        if wake_epoch != self.seen_dtx_wake_epoch {
            self.seen_dtx_wake_epoch = wake_epoch;
            if avail_frames < wake_prime_threshold {
                self.reset_playback_state();
                self.dtx_waking = true;
                self.shared
                    .queued_frames
                    .store(self.consumer.slots() / ch, Ordering::Relaxed);
                self.shared.rate_ppm_offset.store(0, Ordering::Relaxed);
                self.fade_to_silence_f32(out);
                return;
            }
            if !self.primed {
                self.dtx_waking = true;
            }
        }

        // Update smoothly slewed adaptive target from inter-arrival jitter EMA and peak envelope.
        let jitter_ema_ms = f64::from(self.shared.jitter_us_ema.load(Ordering::Relaxed)) / 1_000.0;
        let jitter_peak_ms =
            f64::from(self.shared.jitter_us_peak.load(Ordering::Relaxed)) / 1_000.0;
        let effective_jitter_ms = (2.0 * jitter_ema_ms).max(jitter_peak_ms * 1.15);
        let desired_target_ms = (min_ms + effective_jitter_ms).clamp(min_ms, max_ms);
        let desired_target_frames = (desired_target_ms * self.in_frames_per_ms).max(4.0);
        if !self.primed && !self.dtx_waking && desired_target_frames > self.smoothed_target_frames {
            // While re-priming after an underrun, snap immediately up to the observed peak-jitter
            // target so a burst stall builds full headroom on the first re-prime (no-op on clean
            // Ethernet where `desired_target_ms == min_target_ms`).
            self.smoothed_target_frames = desired_target_frames;
        } else {
            let target_alpha = if desired_target_frames > self.smoothed_target_frames {
                0.25
            } else {
                0.05
            };
            self.smoothed_target_frames +=
                target_alpha * (desired_target_frames - self.smoothed_target_frames);
        }
        let target_frames = self.smoothed_target_frames.round().max(4.0) as usize;
        self.shared
            .target_frames
            .store(target_frames, Ordering::Relaxed);

        let full_prime_threshold = target_frames
            .max(dtx_preroll_frames)
            .max(callback_in_frames.saturating_add(pkt_in_frames));

        if !self.primed {
            let prime_threshold = if self.dtx_waking {
                wake_prime_threshold
            } else {
                full_prime_threshold
            };
            if avail_frames < prime_threshold {
                self.pi_integral = 0.0;
                self.shared.rate_ppm_offset.store(0, Ordering::Relaxed);
                self.fade_to_silence_f32(out);
                return;
            }
            if !self.prime_history() {
                self.fade_to_silence_f32(out);
                return;
            }
            self.primed = true;
            self.dtx_waking = false;
        }

        self.top_up_history();
        if self.hist_len < 3 {
            if !dtx_silent && !self.shared.dtx_silent.load(Ordering::Acquire) {
                self.shared.underruns.fetch_add(1, Ordering::Relaxed);
            }
            self.reset_playback_state();
            self.fade_to_silence_f32(out);
            return;
        }

        // Adaptive PI rate controller with anti-windup clamp.
        let denom = self.smoothed_target_frames.max(1.0);
        let err = (avail_frames as f64 - self.smoothed_target_frames) / denom;
        let dt_secs = out_frames as f64 / f64::from(self.out_sample_rate_hz);
        let max_rate = self.config.max_rate_adjust.max(0.0);
        if self.config.ki > 0.0 && max_rate > 0.0 {
            let max_integral = (max_rate * 0.5) / self.config.ki;
            self.pi_integral =
                (self.pi_integral + err * dt_secs).clamp(-max_integral, max_integral);
        } else {
            self.pi_integral = 0.0;
        }
        let adjust =
            (self.config.kp * err + self.config.ki * self.pi_integral).clamp(-max_rate, max_rate);
        let ppm = (adjust * 1_000_000.0).round() as i32;
        self.shared.rate_ppm_offset.store(ppm, Ordering::Relaxed);

        let step = self.base_step * (1.0 + adjust);
        let target_gain = if gain.is_finite() { gain.max(0.0) } else { 1.0 };
        let mut active_gain = self.current_gain.unwrap_or(target_gain);
        let max_delta = self.gain_slew_per_frame;

        for frame_idx in 0..out_frames {
            self.top_up_history();
            if self.hist_len < 3 {
                if !dtx_silent && !self.shared.dtx_silent.load(Ordering::Acquire) {
                    self.shared.underruns.fetch_add(1, Ordering::Relaxed);
                }
                self.current_gain = Some(active_gain);
                self.reset_playback_state();
                self.fade_to_silence_f32(&mut out[frame_idx * ch..]);
                let rem = self.consumer.slots() / ch + self.buffered_ahead_frames();
                self.shared.queued_frames.store(rem, Ordering::Relaxed);
                return;
            }

            let diff_g = target_gain - active_gain;
            if diff_g.abs() <= max_delta {
                active_gain = target_gain;
            } else {
                active_gain += diff_g.signum() * max_delta;
            }

            let t = self.frac_pos;
            let base = frame_idx * ch;
            if self.hist_len == 4 {
                let t2 = t * t;
                let t3 = t2 * t;
                for c in 0..ch {
                    let p0 = f64::from(self.hist[c]);
                    let p1 = f64::from(self.hist[ch + c]);
                    let p2 = f64::from(self.hist[2 * ch + c]);
                    let p3 = f64::from(self.hist[3 * ch + c]);
                    let cubic = 0.5
                        * ((2.0 * p1)
                            + (-p0 + p2) * t
                            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
                    let s = (cubic as f32 * active_gain).clamp(-1.0, 1.0);
                    self.last_out[c] = s;
                    out[base + c] = s;
                }
            } else {
                for c in 0..ch {
                    let p1 = f64::from(self.hist[ch + c]);
                    let p2 = f64::from(self.hist[2 * ch + c]);
                    let lin = p1 + (p2 - p1) * t;
                    let s = (lin as f32 * active_gain).clamp(-1.0, 1.0);
                    self.last_out[c] = s;
                    out[base + c] = s;
                }
            }

            self.frac_pos += step;
            while self.frac_pos >= 1.0 {
                self.frac_pos -= 1.0;
                self.advance_one_frame();
            }
        }
        self.current_gain = Some(active_gain);

        let rem = self.consumer.slots() / ch + self.buffered_ahead_frames();
        self.shared.queued_frames.store(rem, Ordering::Relaxed);
    }

    /// Pull interleaved `f32` audio adapted to `out_channels` with zero heap allocation.
    pub fn pull_f32_into_channels(
        &mut self,
        out: &mut [f32],
        out_channels: usize,
        gain: f32,
        now_ms: u64,
    ) {
        let out_ch = out_channels.max(1);
        if out_ch == self.channels {
            self.pull_f32_scaled(out, gain, now_ms);
            return;
        }
        let total_frames = out.len() / out_ch;
        if total_frames == 0 {
            return;
        }

        let in_ch = self.channels;
        let mut scratch = std::mem::take(&mut self.scratch);
        let max_chunk_frames = (scratch.len() / in_ch).max(1);
        let mut done = 0usize;
        while done < total_frames {
            let chunk_frames = (total_frames - done).min(max_chunk_frames);
            let needed = chunk_frames * in_ch;
            if scratch.len() >= needed {
                self.pull_f32_scaled(&mut scratch[..needed], gain, now_ms);
                for f in 0..chunk_frames {
                    let dst_base = (done + f) * out_ch;
                    let src_base = f * in_ch;
                    if out_ch == 1 && in_ch == 2 {
                        out[dst_base] = f32::midpoint(scratch[src_base], scratch[src_base + 1]);
                    } else {
                        for c in 0..out_ch {
                            out[dst_base + c] = scratch[src_base + (c % in_ch)];
                        }
                    }
                }
            } else {
                out[done * out_ch..(done + chunk_frames) * out_ch].fill(0.0);
            }
            done += chunk_frames;
        }
        self.scratch = scratch;
    }

    /// Pull interleaved `i16` audio adapted to `out_channels` with zero heap allocation.
    pub fn pull_i16_into_channels(
        &mut self,
        out: &mut [i16],
        out_channels: usize,
        gain: f32,
        now_ms: u64,
    ) {
        let out_ch = out_channels.max(1);
        let total_frames = out.len() / out_ch;
        if total_frames == 0 {
            return;
        }

        let in_ch = self.channels;
        let mut scratch = std::mem::take(&mut self.scratch);
        let max_chunk_frames = (scratch.len() / in_ch).max(1);
        let mut done = 0usize;
        while done < total_frames {
            let chunk_frames = (total_frames - done).min(max_chunk_frames);
            let needed = chunk_frames * in_ch;
            if scratch.len() >= needed {
                self.pull_f32_scaled(&mut scratch[..needed], gain, now_ms);
                for f in 0..chunk_frames {
                    let dst_base = (done + f) * out_ch;
                    let src_base = f * in_ch;
                    if out_ch == 1 && in_ch == 2 {
                        let mono = f32::midpoint(scratch[src_base], scratch[src_base + 1]);
                        out[dst_base] = f32_to_i16(mono);
                    } else {
                        for c in 0..out_ch {
                            out[dst_base + c] = f32_to_i16(scratch[src_base + (c % in_ch)]);
                        }
                    }
                }
            } else {
                out[done * out_ch..(done + chunk_frames) * out_ch].fill(0);
            }
            done += chunk_frames;
        }
        self.scratch = scratch;
    }

    /// Pull interleaved `i16` frames matching this output's channel count with zero allocation.
    pub fn pull_frames(&mut self, out: &mut [i16], now_ms: u64) {
        self.pull_i16_into_channels(out, self.channels, 1.0, now_ms);
    }

    /// Snapshot full real-time playback telemetry.
    pub fn stats(&self) -> RtRingStats {
        self.shared.rt_stats()
    }

    fn buffered_ahead_frames(&self) -> usize {
        self.hist_len.saturating_sub(1)
    }

    fn prime_history(&mut self) -> bool {
        let ch = self.channels;
        if self.consumer.slots() < 3 * ch {
            return false;
        }
        for slot in 0..3 {
            let dst_slot = slot + 1;
            for c in 0..ch {
                let sample = self.consumer.pop().unwrap_or(0);
                self.hist[dst_slot * ch + c] = f32::from(sample) / 32_768.0;
            }
        }
        // Duplicate f1 into f0 so t = 0 starts cleanly at the very first input sample.
        self.hist.copy_within(ch..2 * ch, 0);
        self.hist_len = 4;
        self.frac_pos = 0.0;
        true
    }

    fn top_up_history(&mut self) {
        let ch = self.channels;
        while self.hist_len < 4 && self.consumer.slots() >= ch {
            let dst = self.hist_len * ch;
            for c in 0..ch {
                let sample = self.consumer.pop().unwrap_or(0);
                self.hist[dst + c] = f32::from(sample) / 32_768.0;
            }
            self.hist_len += 1;
        }
    }

    fn advance_one_frame(&mut self) {
        let ch = self.channels;
        if self.hist_len == 0 {
            return;
        }
        self.hist.copy_within(ch..self.hist_len * ch, 0);
        if self.consumer.slots() >= ch {
            let dst = (self.hist_len - 1) * ch;
            for c in 0..ch {
                let sample = self.consumer.pop().unwrap_or(0);
                self.hist[dst + c] = f32::from(sample) / 32_768.0;
            }
        } else {
            self.hist_len -= 1;
        }
    }

    fn reset_playback_state(&mut self) {
        self.primed = false;
        self.dtx_waking = false;
        self.hist_len = 0;
        self.frac_pos = 0.0;
        self.pi_integral = 0.0;
    }

    fn drain_and_reset(&mut self) {
        let available = self.consumer.slots();
        if available > 0
            && let Ok(chunk) = self.consumer.read_chunk(available)
        {
            chunk.commit_all();
        }
        self.hist.fill(0.0);
        self.reset_playback_state();
    }

    fn fade_to_silence_f32(&mut self, out: &mut [f32]) {
        let ch = self.channels;
        let frames = out.len() / ch;
        for f in 0..frames {
            let base = f * ch;
            for c in 0..ch {
                self.last_out[c] *= 0.90;
                if self.last_out[c].abs() < 1e-5 {
                    self.last_out[c] = 0.0;
                }
                out[base + c] = self.last_out[c];
            }
        }
    }
}

/// Construct a lock-free SPSC playback pipeline backed by `rtrb`.
pub fn lock_free_audio_pair(
    in_sample_rate_hz: u32,
    out_sample_rate_hz: u32,
    channels: usize,
    config: AdaptiveJitterConfig,
) -> (LockFreeAudioInput, LockFreeAudioOutput) {
    let ch = channels.max(1);
    let in_rate = in_sample_rate_hz.max(8_000);
    let out_rate = out_sample_rate_hz.max(8_000);
    let in_frames_per_ms = f64::from(in_rate) / 1_000.0;
    let min_target_frames = (f64::from(config.min_target_ms) * in_frames_per_ms)
        .round()
        .max(4.0) as usize;
    let max_target_frames = (f64::from(config.max_target_ms) * in_frames_per_ms)
        .round()
        .max(min_target_frames as f64) as usize;
    let min_burst_ms = 200u32.max(config.max_target_ms.saturating_mul(4));
    let effective_max_ms = config.max_ms.max(min_burst_ms);
    let capacity_frames = (f64::from(effective_max_ms) * in_frames_per_ms)
        .round()
        .max((max_target_frames * 2) as f64)
        .max(DEFAULT_FRAME_SAMPLES as f64) as usize;
    let capacity_samples = capacity_frames * ch;

    let (producer, consumer) = RingBuffer::<i16>::new(capacity_samples);
    let shared = Arc::new(AudioRtShared::new(min_target_frames));

    let input = LockFreeAudioInput {
        producer,
        shared: Arc::clone(&shared),
        channels: ch,
        capacity_samples,
        last_seq: None,
        last_arrival_us: None,
        jitter_ema_us: 0.0,
        jitter_peak_us: 0.0,
        jitter_peak_hold_until_us: 0,
        max_jitter_peak_us: (f64::from(config.max_target_ms) * 1_000.0).max(1_000.0),
        expected_interval_us: (config.expected_packet_interval_ms * 1_000.0).max(1.0),
    };
    let gain_slew_per_frame = 1.0 / (0.010 * out_rate as f32).max(1.0);
    let output = LockFreeAudioOutput {
        consumer,
        shared,
        channels: ch,
        in_sample_rate_hz: in_rate,
        out_sample_rate_hz: out_rate,
        in_frames_per_ms,
        base_step: f64::from(in_rate) / f64::from(out_rate),
        config,
        hist: vec![0.0; 4 * ch],
        hist_len: 0,
        frac_pos: 0.0,
        last_out: vec![0.0; ch],
        primed: false,
        dtx_waking: false,
        seen_dtx_wake_epoch: 0,
        pi_integral: 0.0,
        smoothed_target_frames: min_target_frames as f64,
        current_gain: None,
        gain_slew_per_frame,
        scratch: vec![0.0; SCRATCH_FRAMES * ch],
    };

    (input, output)
}

/// Real-time microphone capture producer (owned exclusively by the OS input callback).
pub struct LockFreeMicInput {
    producer: Producer<i16>,
    src_channels: usize,
    ratio: f64,
    phase: f64,
    prev_mono: f32,
    has_prev: bool,
    overruns: Arc<AtomicU64>,
}

impl fmt::Debug for LockFreeMicInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LockFreeMicInput")
            .field("src_channels", &self.src_channels)
            .field("ratio", &self.ratio)
            .field("overruns", &self.overruns.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl LockFreeMicInput {
    /// Downmix interleaved `f32` capture frames to mono, linearly resample, and enqueue lock-free.
    pub fn push_f32_interleaved(&mut self, data: &[f32]) {
        let ch = self.src_channels;
        let frames = data.len() / ch;
        let inv_ch = 1.0 / ch as f32;
        self.push_interleaved(frames, |idx| {
            let base = idx * ch;
            let mut sum = 0.0_f32;
            for c in 0..ch {
                sum += data[base + c];
            }
            sum * inv_ch
        });
    }

    /// Downmix interleaved `i16` capture frames to mono, linearly resample, and enqueue lock-free.
    pub fn push_i16_interleaved(&mut self, data: &[i16]) {
        let ch = self.src_channels;
        let frames = data.len() / ch;
        let scale = 1.0 / (ch as f32 * 32_768.0);
        self.push_interleaved(frames, |idx| {
            let base = idx * ch;
            let mut sum = 0.0_f32;
            for c in 0..ch {
                sum += f32::from(data[base + c]);
            }
            sum * scale
        });
    }

    /// Total number of output samples dropped because the capture ring was full.
    pub fn overruns(&self) -> u64 {
        self.overruns.load(Ordering::Relaxed)
    }

    fn push_interleaved<F>(&mut self, frames: usize, mono_at: F)
    where
        F: Fn(usize) -> f32,
    {
        if frames == 0 {
            return;
        }
        let limit = (frames - 1) as f64;
        while self.phase < limit {
            let sample = if self.phase < 0.0 {
                if !self.has_prev {
                    self.phase += self.ratio;
                    continue;
                }
                let alpha = (self.phase + 1.0) as f32;
                let s0 = self.prev_mono;
                let s1 = mono_at(0);
                s0 + (s1 - s0) * alpha
            } else {
                let i0 = self.phase.floor() as usize;
                let i1 = (i0 + 1).min(frames - 1);
                let alpha = (self.phase - i0 as f64) as f32;
                let s0 = mono_at(i0);
                let s1 = mono_at(i1);
                s0 + (s1 - s0) * alpha
            };
            if self.producer.push(f32_to_i16(sample)).is_err() {
                self.overruns.fetch_add(1, Ordering::Relaxed);
            }
            self.phase += self.ratio;
        }
        self.prev_mono = mono_at(frames - 1);
        self.has_prev = true;
        self.phase -= frames as f64;
    }
}

/// Async consumer endpoint for the lock-free microphone capture ring.
pub struct LockFreeMicOutput {
    consumer: Consumer<i16>,
    frame_samples: usize,
    overruns: Arc<AtomicU64>,
}

impl fmt::Debug for LockFreeMicOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LockFreeMicOutput")
            .field("frame_samples", &self.frame_samples)
            .field("available_samples", &self.consumer.slots())
            .field("overruns", &self.overruns.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl LockFreeMicOutput {
    /// Pop one `frame_samples` mono S16LE frame into `out_bytes` if available without blocking.
    pub fn try_pop_frame_s16le(&mut self, out_bytes: &mut Vec<u8>) -> bool {
        let Ok(chunk) = self.consumer.read_chunk(self.frame_samples) else {
            return false;
        };
        out_bytes.clear();
        out_bytes.reserve(self.frame_samples * 2);
        let (first, second) = chunk.as_slices();
        for &sample in first.iter().chain(second.iter()) {
            out_bytes.extend_from_slice(&sample.to_le_bytes());
        }
        chunk.commit_all();
        true
    }

    /// Asynchronously wait for the next mono S16LE capture frame, returning `None` if closed.
    #[cfg(feature = "tokio-io")]
    pub async fn recv_frame(&mut self) -> Option<Vec<u8>> {
        let mut frame = Vec::with_capacity(self.frame_samples * 2);
        loop {
            if self.try_pop_frame_s16le(&mut frame) {
                return Some(frame);
            }
            if self.consumer.is_abandoned() {
                return None;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    /// Total number of output samples dropped because the capture ring was full.
    pub fn overruns(&self) -> u64 {
        self.overruns.load(Ordering::Relaxed)
    }
}

/// Construct a lock-free SPSC microphone capture ring backed by `rtrb`.
pub fn lock_free_mic_pair(
    src_rate_hz: u32,
    src_channels: usize,
    target_rate_hz: u32,
    frame_samples: usize,
    capacity_frames: usize,
) -> (LockFreeMicInput, LockFreeMicOutput) {
    let ch = src_channels.max(1);
    let src_rate = src_rate_hz.max(8_000);
    let target_rate = target_rate_hz.max(8_000);
    let frame_len = frame_samples.max(1);
    let cap_samples = frame_len * capacity_frames.max(2);
    let (producer, consumer) = RingBuffer::<i16>::new(cap_samples);
    let overruns = Arc::new(AtomicU64::new(0));

    let input = LockFreeMicInput {
        producer,
        src_channels: ch,
        ratio: f64::from(src_rate) / f64::from(target_rate),
        phase: 0.0,
        prev_mono: 0.0,
        has_prev: false,
        overruns: Arc::clone(&overruns),
    };
    let output = LockFreeMicOutput {
        consumer,
        frame_samples: frame_len,
        overruns,
    };

    (input, output)
}

#[inline]
fn f32_to_i16(s: f32) -> i16 {
    (s * 32_767.0)
        .round()
        .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tone::ToneGenerator;
    use std::f64::consts::TAU;
    use std::sync::atomic::AtomicBool;
    use std::thread;

    fn make_pcm(frames: usize, channels: usize, val: i16) -> Vec<u8> {
        let mut out = Vec::with_capacity(frames * channels * 2);
        for _ in 0..(frames * channels) {
            out.extend_from_slice(&val.to_le_bytes());
        }
        out
    }

    #[test]
    fn spsc_lock_free_multithreaded_48k_to_44k1_zero_underruns_and_zero_clicks() {
        let (mut input, mut output) =
            lock_free_audio_pair(48_000, 44_100, 2, AdaptiveJitterConfig::default());
        // Deterministic step-window coordination replaces wall-clock sleeps so
        // concurrent SPSC push/pull is exercised without OS scheduler jitter
        // causing spurious underruns/overruns on virtualised CI runners.
        let prefill_done = Arc::new(AtomicBool::new(false));
        let produced_steps = Arc::new(AtomicU32::new(0));
        let consumed_steps = Arc::new(AtomicU32::new(0));

        let prefill_flag = Arc::clone(&prefill_done);
        let prod_count = Arc::clone(&produced_steps);
        let cons_count = Arc::clone(&consumed_steps);

        let producer = thread::Builder::new()
            .name("rt-test-producer".to_owned())
            .spawn(move || {
                let mut tone = ToneGenerator::new(440.0, 48_000, 2, 0.4);
                // Pre-fill 40 ms (8 packets) before consumer begins pulling.
                for seq in 0u32..8 {
                    let pcm = tone.next_s16le_bytes(240);
                    input.push_sequenced_s16le_bytes_us(seq, &pcm, u64::from(seq) * 5_000);
                }
                prefill_flag.store(true, Ordering::Release);

                // Stream 120 x 5 ms packets concurrently while staying within a
                // 4-packet lead of the consumer (matching the 40 ms jitter buffer).
                for step in 0u32..120 {
                    while step >= cons_count.load(Ordering::Acquire).saturating_add(4) {
                        thread::yield_now();
                    }
                    let seq = 8 + step;
                    let pcm = tone.next_s16le_bytes(240);
                    input.push_sequenced_s16le_bytes_us(seq, &pcm, u64::from(seq) * 5_000);
                    prod_count.store(step + 1, Ordering::Release);
                }
                input
            })
            .expect("spawn rt-test-producer thread");

        while !prefill_done.load(Ordering::Acquire) {
            thread::yield_now();
        }

        let mut max_step = 0.0_f32;
        let mut prev_left: Option<f32> = None;
        let mut started_audio = false;
        let mut saw_energy = false;

        for step in 0u32..110 {
            while produced_steps.load(Ordering::Acquire) < step {
                thread::yield_now();
            }
            let out_frames = if step % 2 == 0 { 220 } else { 221 };
            let mut out = vec![0.0_f32; out_frames * 2];
            let now_ms = u64::from(step) * 5;
            output.pull_f32_scaled(&mut out, 1.0, now_ms);
            consumed_steps.store(step + 1, Ordering::Release);
            for frame in out.as_chunks::<2>().0 {
                let s = frame[0];
                if s.abs() > 0.01 {
                    saw_energy = true;
                    started_audio = true;
                }
                if started_audio && let Some(p) = prev_left {
                    max_step = max_step.max((s - p).abs());
                }
                prev_left = Some(s);
            }
        }
        // Release the producer to finish its final 10 packets cleanly.
        consumed_steps.store(120, Ordering::Release);

        let input = producer.join().expect("producer thread panicked");
        let stats = output.stats();
        assert!(saw_energy, "expected non-silent 440 Hz tone output");
        assert_eq!(stats.base.underruns, 0);
        assert_eq!(stats.base.overruns, 0);
        assert!(stats.rate_ppm_offset.abs() <= 3_000);
        assert!(
            max_step < 0.06,
            "unexpected discontinuity in 48k->44.1k stream: max_step={max_step}"
        );
        drop(input);
    }

    #[test]
    fn adaptive_pi_jitter_tracks_ethernet_to_wifi_and_back() {
        let config = AdaptiveJitterConfig::default();
        let (mut input, mut output) = lock_free_audio_pair(48_000, 48_000, 2, config);
        let mut tone = ToneGenerator::new(440.0, 48_000, 2, 0.3);
        let mut out = vec![0.0_f32; 240 * 2];
        let mut seq = 0u32;
        let mut t_us = 0u64;

        // Phase 1: Ethernet baseline (0 ms jitter, exact 5 ms arrival spacing).
        for _ in 0..40 {
            let pcm = tone.next_s16le_bytes(240);
            input.push_sequenced_s16le_bytes_us(seq, &pcm, t_us);
            output.pull_f32_scaled(&mut out, 1.0, t_us / 1_000);
            let ppm = output.stats().rate_ppm_offset;
            assert!(ppm.abs() <= 3_000, "ppm out of bounds: {ppm}");
            seq += 1;
            t_us += 5_000;
        }
        let ethernet_target = output.stats().base.target_frames;
        assert!(
            (690..=750).contains(&ethernet_target),
            "expected ~720 target frames on Ethernet, got {ethernet_target}"
        );

        // Phase 2: Wi-Fi burst (15 ms synthetic arrival jitter).
        let mut max_wifi_target = ethernet_target;
        for i in 0..80 {
            let jitter_us = if i % 2 == 0 { 15_000 } else { 0 };
            let arrival_us = t_us + jitter_us;
            let pcm = tone.next_s16le_bytes(240);
            input.push_sequenced_s16le_bytes_us(seq, &pcm, arrival_us);
            output.pull_f32_scaled(&mut out, 1.0, t_us / 1_000);
            let stats = output.stats();
            assert!(
                stats.rate_ppm_offset.abs() <= 3_000,
                "ppm out of bounds: {}",
                stats.rate_ppm_offset
            );
            max_wifi_target = max_wifi_target.max(stats.base.target_frames);
            seq += 1;
            t_us += 5_000;
        }
        assert!(
            max_wifi_target >= 1_550,
            "expected target to rise toward 1680 frames under 15 ms jitter, got {max_wifi_target}"
        );

        // Phase 3: Return to Ethernet (0 ms jitter).
        for _ in 0..220 {
            let pcm = tone.next_s16le_bytes(240);
            input.push_sequenced_s16le_bytes_us(seq, &pcm, t_us);
            output.pull_f32_scaled(&mut out, 1.0, t_us / 1_000);
            let ppm = output.stats().rate_ppm_offset;
            assert!(ppm.abs() <= 3_000, "ppm out of bounds: {ppm}");
            seq += 1;
            t_us += 5_000;
        }
        let settled_target = output.stats().base.target_frames;
        assert!(
            settled_target < 850,
            "expected target to settle back toward 720 frames on Ethernet, got {settled_target}"
        );
    }

    #[test]
    fn dtx_keepalive_prevents_deadman_and_underruns() {
        let config = AdaptiveJitterConfig::default();
        let (mut input, mut output) = lock_free_audio_pair(48_000, 48_000, 2, config);
        let mut tone = ToneGenerator::new(440.0, 48_000, 2, 0.35);
        let mut out = vec![0.0_f32; 240 * 2];
        let mut seq = 0u32;
        let mut now_ms = 0u64;

        // Send 60 ms of active audio.
        for _ in 0..12 {
            let pcm = tone.next_s16le_bytes(240);
            input.push_sequenced_s16le_bytes(seq, &pcm, now_ms);
            output.pull_f32_scaled(&mut out, 1.0, now_ms);
            seq += 1;
            now_ms += 5;
        }
        let jitter_before_dtx = output.stats().jitter_ema_us;

        // Transition immediately to DTX silence and send keepalives every 500 ms for 2 seconds.
        input.push_dtx_keepalive(seq, now_ms);
        seq += 1;
        assert!(output.stats().dtx_silent);

        let dtx_end_ms = now_ms + 2_000;
        let mut next_keepalive_ms = now_ms + 500;
        while now_ms < dtx_end_ms {
            if now_ms >= next_keepalive_ms {
                input.push_dtx_keepalive(seq, now_ms);
                seq += 1;
                next_keepalive_ms += 500;
            }
            output.pull_f32_scaled(&mut out, 1.0, now_ms);
            now_ms += 5;
        }

        let mid_stats = output.stats();
        assert_eq!(mid_stats.base.deadman_silenced, 0);
        assert_eq!(mid_stats.base.underruns, 0);
        assert!(mid_stats.dtx_silent);
        assert_eq!(mid_stats.jitter_ema_us, jitter_before_dtx);
        assert!(out.iter().all(|&s| s.abs() < 1e-4));

        // Resume active audio and verify smooth non-silent playback with zero underruns.
        let mut resumed_energy = false;
        for _ in 0..20 {
            let pcm = tone.next_s16le_bytes(240);
            input.push_sequenced_s16le_bytes(seq, &pcm, now_ms);
            output.pull_f32_scaled(&mut out, 1.0, now_ms);
            if out.iter().any(|&s| s.abs() > 0.05) {
                resumed_energy = true;
            }
            seq += 1;
            now_ms += 5;
        }
        let final_stats = output.stats();
        assert!(resumed_energy, "expected audio to resume after DTX");
        assert!(!final_stats.dtx_silent);
        assert_eq!(final_stats.base.deadman_silenced, 0);
        assert_eq!(final_stats.base.underruns, 0);
    }

    #[test]
    fn deadman_and_revoke_zero_immediately() {
        let config = AdaptiveJitterConfig {
            min_target_ms: 10,
            max_target_ms: 35,
            max_ms: 100,
            deadman_ms: 40,
            ..AdaptiveJitterConfig::default()
        };
        let (mut input, mut output) = lock_free_audio_pair(48_000, 48_000, 2, config);
        let control = input.control();

        // Fill 20 ms at t = 1_000 ms and pull active audio.
        let samples = vec![12_000i16; 960 * 2];
        input.push_s16le_samples(&samples, 1_000);
        let mut out = vec![0i16; 240 * 2];
        output.pull_frames(&mut out, 1_010);
        assert!(out.iter().all(|&s| (s - 12_000).abs() <= 4));

        // 45 ms after last packet -> deadman triggers fade-to-silence and drains queued frames.
        output.pull_frames(&mut out, 1_045);
        assert_eq!(*out.last().unwrap(), 0);
        assert_eq!(control.stats().base.deadman_silenced, 1);
        assert_eq!(control.stats().base.queued_frames, 0);

        // Refill, then revoke: output must immediately zero and future pushes must be ignored.
        input.push_sequenced_s16le_bytes(1, &make_pcm(960, 2, 10_000), 1_050);
        control.revoke();
        input.push_sequenced_s16le_bytes(2, &make_pcm(960, 2, 10_000), 1_055);
        out.fill(777);
        output.pull_frames(&mut out, 1_060);
        assert!(out.iter().all(|&s| s == 0));
        assert!(control.ring_stats().revoked);
    }

    #[test]
    fn lock_free_mic_capture_resamples_without_mutex() {
        let (mut mic_in, mut mic_out) = lock_free_mic_pair(44_100, 2, 48_000, 240, 32);

        // Feed 10 ms chunks of 44.1 kHz stereo 440 Hz sine via f32 first, then i16.
        let mut phase = 0.0_f64;
        let step = TAU * 440.0 / 44_100.0;
        for chunk_idx in 0..10 {
            let frames = 441usize;
            if chunk_idx < 5 {
                let mut f32_buf = Vec::with_capacity(frames * 2);
                for _ in 0..frames {
                    let s = (phase.sin() * 0.5) as f32;
                    f32_buf.push(s);
                    f32_buf.push(s);
                    phase = (phase + step) % TAU;
                }
                mic_in.push_f32_interleaved(&f32_buf);
            } else {
                let mut i16_buf = Vec::with_capacity(frames * 2);
                for _ in 0..frames {
                    let s = (phase.sin() * 0.5 * f64::from(i16::MAX)).round() as i16;
                    i16_buf.push(s);
                    i16_buf.push(s);
                    phase = (phase + step) % TAU;
                }
                mic_in.push_i16_interleaved(&i16_buf);
            }
        }

        // 100 ms of 44.1 kHz input -> ~19 full 240-sample (5 ms) 48 kHz mono S16LE frames.
        let mut popped_frames = 0usize;
        let mut frame_bytes = Vec::new();
        let mut max_step = 0i32;
        let mut prev: Option<i16> = None;
        while mic_out.try_pop_frame_s16le(&mut frame_bytes) {
            assert_eq!(frame_bytes.len(), 240 * 2);
            for &pair in frame_bytes.as_chunks::<2>().0 {
                let s = i16::from_le_bytes(pair);
                if let Some(p) = prev {
                    max_step = max_step.max((i32::from(s) - i32::from(p)).abs());
                }
                prev = Some(s);
            }
            popped_frames += 1;
        }

        assert!(
            popped_frames >= 18,
            "expected at least 18 frames from 100 ms capture, got {popped_frames}"
        );
        assert_eq!(mic_out.overruns(), 0);
        // 440 Hz sine at 48 kHz with amplitude 0.5 has max sample delta ~944 i16 units.
        assert!(
            max_step < 1_500,
            "unexpected discontinuity in resampled mic capture: max_step={max_step}"
        );
    }

    #[test]
    fn wifi_wake_burst_ten_packets_produces_zero_overruns_and_drains_smoothly() {
        let (mut input, mut output) =
            lock_free_audio_pair(48_000, 44_100, 2, AdaptiveJitterConfig::default());
        let mut tone = ToneGenerator::new(440.0, 48_000, 2, 0.35);
        let mut seq = 0u32;
        let mut now_us = 0u64;

        // Pre-fill 20 ms and settle steady-state 48 kHz -> 44.1 kHz playback.
        for _ in 0..4 {
            let pcm = tone.next_s16le_bytes(240);
            input.push_sequenced_s16le_bytes_us(seq, &pcm, now_us);
            seq += 1;
            now_us += 5_000;
        }
        for step in 0u32..40 {
            let out_frames = if step % 2 == 0 { 220 } else { 221 };
            let mut out = vec![0.0_f32; out_frames * 2];
            output.pull_f32_scaled(&mut out, 1.0, now_us / 1_000);
            let pcm = tone.next_s16le_bytes(240);
            input.push_sequenced_s16le_bytes_us(seq, &pcm, now_us);
            seq += 1;
            now_us += 5_000;
        }

        // Inject a sudden 10-packet (50 ms = 2,400 frames) Wi-Fi wake burst all at once.
        for _ in 0..10 {
            let pcm = tone.next_s16le_bytes(240);
            input.push_sequenced_s16le_bytes_us(seq, &pcm, now_us);
            seq += 1;
        }
        let peak_10 = output.stats().base.queued_frames;
        assert!(
            peak_10 >= 2_400,
            "expected burst to queue at least 2400 frames, got {peak_10}"
        );
        assert_eq!(output.stats().base.overruns, 0);

        // Continue steady playback and verify the PI controller drains excess without exceeding ±3000 ppm.
        for step in 0u32..800 {
            let out_frames = if step % 2 == 0 { 220 } else { 221 };
            let mut out = vec![0.0_f32; out_frames * 2];
            output.pull_f32_scaled(&mut out, 1.0, now_us / 1_000);
            let ppm = output.stats().rate_ppm_offset;
            assert!(ppm.abs() <= 3_000, "ppm out of bounds: {ppm}");
            let pcm = tone.next_s16le_bytes(240);
            input.push_sequenced_s16le_bytes_us(seq, &pcm, now_us);
            seq += 1;
            now_us += 5_000;
        }
        let after_10 = output.stats();
        assert_eq!(after_10.base.overruns, 0);
        assert_eq!(after_10.base.underruns, 0);
        assert!(
            after_10.base.queued_frames < peak_10 - 300,
            "expected queue to drain from {peak_10}, got {}",
            after_10.base.queued_frames
        );

        // Now inject an even larger 20-packet (100 ms = 4,800 frames) wake burst.
        for _ in 0..20 {
            let pcm = tone.next_s16le_bytes(240);
            input.push_sequenced_s16le_bytes_us(seq, &pcm, now_us);
            seq += 1;
        }
        let peak_20 = output.stats().base.queued_frames;
        assert_eq!(output.stats().base.overruns, 0);
        for step in 0u32..800 {
            let out_frames = if step % 2 == 0 { 220 } else { 221 };
            let mut out = vec![0.0_f32; out_frames * 2];
            output.pull_f32_scaled(&mut out, 1.0, now_us / 1_000);
            let ppm = output.stats().rate_ppm_offset;
            assert!(ppm.abs() <= 3_000, "ppm out of bounds: {ppm}");
            let pcm = tone.next_s16le_bytes(240);
            input.push_sequenced_s16le_bytes_us(seq, &pcm, now_us);
            seq += 1;
            now_us += 5_000;
        }
        let final_stats = output.stats();
        assert_eq!(final_stats.base.overruns, 0);
        assert_eq!(final_stats.base.underruns, 0);
        assert!(
            final_stats.base.queued_frames < peak_20 - 300,
            "expected queue to drain from {peak_20}, got {}",
            final_stats.base.queued_frames
        );
    }

    #[test]
    fn repeated_dtx_silence_to_active_youtube_speech_zero_underruns_and_overruns() {
        for &cb_frames in &[128usize, 512usize] {
            let (mut input, mut output) =
                lock_free_audio_pair(48_000, 44_100, 2, AdaptiveJitterConfig::default());
            let mut tone = ToneGenerator::new(440.0, 48_000, 2, 0.35);
            let mut out = vec![0.0_f32; cb_frames * 2];
            let mut seq = 0u32;
            let mut now_us = 0u64;
            let mut next_cb_us = 0.0_f64;
            let cb_period_us = (cb_frames as f64) * 1_000_000.0 / 44_100.0;

            let drain_callbacks_until =
                |limit_us: u64,
                 output: &mut LockFreeAudioOutput,
                 out: &mut [f32],
                 next_cb_us: &mut f64,
                 saw_energy: &mut bool| {
                    while *next_cb_us <= limit_us as f64 {
                        output.pull_f32_scaled(out, 1.0, (*next_cb_us / 1_000.0) as u64);
                        if out.iter().any(|&s| s.abs() > 0.05) {
                            *saw_energy = true;
                        }
                        *next_cb_us += cb_period_us;
                    }
                };

            // 6 speech -> DTX silence -> wake cycles mixing sustained pauses and short pauses.
            let pauses_ms = [1_500u64, 25, 1_200, 35, 1_000, 20];
            for (cycle, &pause_ms) in pauses_ms.iter().enumerate() {
                let mut saw_energy = false;
                for _ in 0..25 {
                    let pcm = tone.next_s16le_bytes(240);
                    input.push_sequenced_s16le_bytes_us(seq, &pcm, now_us);
                    seq += 1;
                    drain_callbacks_until(
                        now_us,
                        &mut output,
                        &mut out,
                        &mut next_cb_us,
                        &mut saw_energy,
                    );
                    now_us += 5_000;
                }
                assert!(
                    saw_energy,
                    "expected audio energy during active speech cycle {cycle} (cb_frames={cb_frames})"
                );

                // Enter DTX silence and send keepalives every 500 ms for sustained pauses.
                input.push_dtx_keepalive(seq, now_us / 1_000);
                seq += 1;
                let pause_end_us = now_us + pause_ms * 1_000;
                let mut next_keepalive_us = now_us + 500_000;
                let mut ignored_energy = false;
                while now_us < pause_end_us {
                    if now_us >= next_keepalive_us {
                        input.push_dtx_keepalive(seq, now_us / 1_000);
                        seq += 1;
                        next_keepalive_us += 500_000;
                    }
                    drain_callbacks_until(
                        now_us,
                        &mut output,
                        &mut out,
                        &mut next_cb_us,
                        &mut ignored_energy,
                    );
                    now_us += 5_000;
                }
            }

            // Final active speech segment after the last short pause.
            let mut final_energy = false;
            for _ in 0..25 {
                let pcm = tone.next_s16le_bytes(240);
                input.push_sequenced_s16le_bytes_us(seq, &pcm, now_us);
                seq += 1;
                drain_callbacks_until(
                    now_us,
                    &mut output,
                    &mut out,
                    &mut next_cb_us,
                    &mut final_energy,
                );
                now_us += 5_000;
            }
            assert!(
                final_energy,
                "expected audio energy after final DTX wake (cb_frames={cb_frames})"
            );

            let stats = output.stats();
            assert_eq!(
                stats.base.underruns, 0,
                "unexpected underruns with cb_frames={cb_frames}"
            );
            assert_eq!(
                stats.base.overruns, 0,
                "unexpected overruns with cb_frames={cb_frames}"
            );
            assert_eq!(
                stats.base.deadman_silenced, 0,
                "unexpected deadman silence with cb_frames={cb_frames}"
            );
        }
    }

    #[test]
    fn periodic_wifi_coex_stalls_hold_jitter_headroom_and_avoid_underruns() {
        let cfg = AdaptiveJitterConfig::default();
        let (mut input, mut output) = lock_free_audio_pair(48_000, 44_100, 2, cfg);
        let mut tone = ToneGenerator::new(440.0, 48_000, 2, 0.4);
        let cb_frames = 128usize;
        let mut out = vec![0.0f32; cb_frames * 2];

        // Simulate 3.5 seconds of 200 Hz packets with a periodic 35 ms Wi-Fi/BT coex stall every 500 ms.
        let mut next_cb_us = 0.0f64;
        let cb_step_us = (cb_frames as f64) * 1_000_000.0 / 44_100.0;
        let mut underruns_after_first_stall = 0u64;
        let mut captured_baseline = false;

        for pkt_idx in 0u64..800 {
            let nominal_us = pkt_idx * 5_000;
            // Every 100 packets (500 ms), stall 7 consecutive packets by 35 ms then deliver in a burst.
            let phase = pkt_idx % 100;
            let arrival_us = if (20..27).contains(&phase) {
                (pkt_idx - phase + 27) * 5_000
            } else {
                nominal_us
            };
            while next_cb_us <= arrival_us as f64 {
                output.pull_f32_scaled(&mut out, 1.0, (next_cb_us / 1_000.0) as u64);
                next_cb_us += cb_step_us;
            }
            let pcm = tone.next_s16le_bytes(240);
            input.push_sequenced_s16le_bytes_us(pkt_idx as u32, &pcm, arrival_us);

            if pkt_idx == 250 && !captured_baseline {
                underruns_after_first_stall = output.stats().base.underruns;
                captured_baseline = true;
            }
        }

        let stats = output.stats();
        // Peak-jitter envelope must keep target >= 40 ms across the 500 ms coex cycle (40 * 48 = 1920 frames).
        assert!(
            stats.base.target_frames >= 1_900,
            "expected adaptive target >= 40 ms during 500 ms coex stalls, got {} frames",
            stats.base.target_frames
        );
        // After absorbing the initial stall to learn the channel, subsequent 500 ms coex stalls must produce 0 underruns.
        assert_eq!(
            stats.base.underruns - underruns_after_first_stall,
            0,
            "periodic 35 ms coex stalls caused post-warmup underruns"
        );
        assert_eq!(stats.base.deadman_silenced, 0);
    }

    #[test]
    fn gain_step_slews_smoothly_without_zipper_click() {
        let (mut input, mut output) =
            lock_free_audio_pair(48_000, 48_000, 1, AdaptiveJitterConfig::default());
        let mut tone = ToneGenerator::new(440.0, 48_000, 1, 0.5);
        for seq in 0u32..40 {
            let pcm = tone.next_s16le_bytes(240);
            input.push_sequenced_s16le_bytes(seq, &pcm, u64::from(seq) * 5);
        }

        // Prime and pull steady -6 dB tone.
        let mut block_a = vec![0.0f32; 240];
        output.pull_f32_scaled(&mut block_a, 0.501_187_2, 100);
        // Step immediately to 0 dB unity gain and inspect transition smoothness.
        let mut block_b = vec![0.0f32; 480];
        output.pull_f32_scaled(&mut block_b, 1.0, 105);

        let mut combined = Vec::with_capacity(block_a.len() + block_b.len());
        combined.extend_from_slice(&block_a);
        combined.extend_from_slice(&block_b);

        // Second difference across the boundary must stay tiny (no instant zipper click).
        let boundary = block_a.len();
        let max_d2 = combined[boundary - 4..boundary + 32]
            .windows(3)
            .map(|w| (w[2] - 2.0 * w[1] + w[0]).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_d2 < 0.01,
            "gain transition produced zipper click (max |d2| = {max_d2})"
        );
        // After 10 ms (480 frames @ 48 kHz), output peak must have settled at unity (~0.5).
        let tail_peak = block_b[360..]
            .iter()
            .map(|x| x.abs())
            .fold(0.0f32, f32::max);
        assert!(
            tail_peak > 0.45,
            "expected gain to reach unity within 10 ms (tail_peak={tail_peak})"
        );
    }

    #[test]
    fn dtx_wake_under_elevated_peak_jitter_unmutes_within_min_target_ms() {
        let (mut input, mut output) =
            lock_free_audio_pair(48_000, 48_000, 2, AdaptiveJitterConfig::default());
        let mut tone = ToneGenerator::new(440.0, 48_000, 2, 0.5);
        let mut out = vec![0.0f32; 240 * 2];

        // Trigger elevated peak jitter (40 ms spike) so steady-state target grows to ~55 ms.
        let mut t_us = 0u64;
        for seq in 0u32..20 {
            let pcm = tone.next_s16le_bytes(240);
            t_us += if seq == 10 { 45_000 } else { 5_000 };
            input.push_sequenced_s16le_bytes_us(seq, &pcm, t_us);
            output.pull_f32_scaled(&mut out, 1.0, t_us / 1_000);
        }
        assert!(
            output.stats().base.target_frames >= 1_800,
            "expected elevated peak-jitter target, got {}",
            output.stats().base.target_frames
        );

        // Enter DTX silence and drain ring.
        input.push_dtx_keepalive(20, t_us / 1_000 + 5);
        for step in 1..=20 {
            output.pull_f32_scaled(&mut out, 1.0, t_us / 1_000 + 5 + step * 5);
        }

        // Send only 3 wake packets (15 ms = min_target_ms) and verify audio unmutes immediately
        // instead of blocking for the full 55 ms peak-jitter target.
        let wake_ms = t_us / 1_000 + 110;
        let mut wake_energy = 0.0f32;
        for i in 0u32..3 {
            let pcm = tone.next_s16le_bytes(240);
            input.push_sequenced_s16le_bytes(21 + i, &pcm, wake_ms + u64::from(i) * 5);
        }
        output.pull_f32_scaled(&mut out, 1.0, wake_ms + 15);
        for &s in &out {
            wake_energy = wake_energy.max(s.abs());
        }
        assert!(
            wake_energy > 0.1,
            "expected immediate DTX wake within 15 ms (min_target_ms), got peak={wake_energy}"
        );
    }

    #[test]
    fn periodic_35ms_coex_stalls_never_underrun_after_initial_adaptation() {
        // Mirrors live macOS Wi-Fi+BT coex (35 ms radio stall every 500 ms) into a 44.1 kHz
        // 128-frame Bluetooth output callback: after the first stall adapts target_frames to 55 ms
        // and snaps re-priming to full target_frames, subsequent stalls over 7 s must cause 0
        // additional underruns.
        let (mut input, mut output) =
            lock_free_audio_pair(48_000, 44_100, 2, AdaptiveJitterConfig::default());
        let mut tone = ToneGenerator::new(440.0, 48_000, 2, 0.5);
        let mut out = vec![0.0f32; 128 * 2];

        let total_us: u64 = 7_000_000;
        let cb_period_us: f64 = 128.0 * 1_000_000.0 / 44_100.0;
        let mut next_cb_idx: u64 = 1;
        let mut next_pkt_seq: u32 = 0;
        let mut held: Vec<(u32, Vec<u8>)> = Vec::new();
        let mut underruns_at_1s = None;

        // Walk event-by-event across 7 s of 5 ms packets + 128-frame callbacks.
        loop {
            let pkt_send_us = u64::from(next_pkt_seq) * 5_000;
            let cb_us = (next_cb_idx as f64 * cb_period_us).round() as u64;
            let now_us = pkt_send_us.min(cb_us);
            if now_us > total_us {
                break;
            }
            if pkt_send_us <= cb_us {
                let pcm = tone.next_s16le_bytes(240);
                // Hold packets during [100..135] ms, [600..635] ms, [1100..1135] ms, ...
                let phase_ms = (pkt_send_us / 1_000) % 500;
                if (100..135).contains(&phase_ms) {
                    held.push((next_pkt_seq, pcm));
                } else {
                    for (hseq, hpcm) in held.drain(..) {
                        input.push_sequenced_s16le_bytes_us(hseq, &hpcm, pkt_send_us);
                    }
                    input.push_sequenced_s16le_bytes_us(next_pkt_seq, &pcm, pkt_send_us);
                }
                next_pkt_seq += 1;
            } else {
                output.pull_f32_scaled(&mut out, 1.0, cb_us / 1_000);
                if underruns_at_1s.is_none() && cb_us >= 1_000_000 {
                    underruns_at_1s = Some(output.stats().base.underruns);
                }
                next_cb_idx += 1;
            }
        }

        let after_1s = output.stats().base.underruns - underruns_at_1s.unwrap_or(0);
        assert!(
            output.stats().base.target_frames >= 2_400,
            "expected peak-jitter target >= 50 ms (2400 frames), got {}",
            output.stats().base.target_frames
        );
        assert_eq!(
            after_1s,
            0,
            "expected zero underruns after initial 1 s coex adaptation (total={}, at_1s={:?})",
            output.stats().base.underruns,
            underruns_at_1s
        );
    }
}
