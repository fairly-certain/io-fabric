//! Native macOS `CoreAudio` capture & playback backend built on `cpal` (`#![forbid(unsafe_code)]`).
//!
//! Both capture and playback communicate with async/network tasks exclusively through lock-free,
//! wait-free `rtrb` SPSC rings ([`crate::rt`]). Zero `Mutex` locks and zero heap allocations occur
//! inside `CoreAudio` real-time callbacks. Playback uses continuous-phase Catmull-Rom cubic ASRC
//! with adaptive PI target tracking (15 ms Ethernet floor to 35 ms Wi-Fi ceiling).

use crate::AudioError;
use crate::mixer::tenths_db_to_linear;
use crate::ring::RingStats;
use crate::rt::{
    AdaptiveJitterConfig, LockFreeAudioControl, LockFreeAudioInput, LockFreeMicOutput, RtRingStats,
    lock_free_audio_pair, lock_free_mic_pair,
};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, SampleFormat, Stream, StreamConfig};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Live macOS `CoreAudio` microphone capture streaming 48 kHz mono S16LE chunks.
pub struct MacAudioCapture {
    _stream: Stream,
    output: LockFreeMicOutput,
    device_name: String,
}

impl std::fmt::Debug for MacAudioCapture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MacAudioCapture")
            .field("device_name", &self.device_name)
            .finish_non_exhaustive()
    }
}

impl MacAudioCapture {
    /// Open `CoreAudio` input capture on the device matching `device_filter` (or default input).
    pub fn start(
        device_filter: Option<&str>,
        target_rate_hz: u32,
        frame_samples: usize,
    ) -> Result<Self, AudioError> {
        let host = cpal::default_host();
        let device = select_input_device(&host, device_filter)?;
        let device_name = device_display_name(&device, "unknown-input");
        let supported = device
            .default_input_config()
            .map_err(|e| AudioError::Backend(format!("default input config: {e}")))?;

        let src_rate = supported.sample_rate();
        let src_channels = usize::from(supported.channels()).max(1);
        let config: StreamConfig = supported.config();
        let (mut mic_in, output) =
            lock_free_mic_pair(src_rate, src_channels, target_rate_hz, frame_samples, 64);

        let err_fn = |err| eprintln!("macOS CoreAudio input error: {err}");
        let stream = match supported.sample_format() {
            SampleFormat::F32 => device
                .build_input_stream(
                    config,
                    move |data: &[f32], _| {
                        mic_in.push_f32_interleaved(data);
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| AudioError::Backend(format!("build f32 input stream: {e}")))?,
            SampleFormat::I16 => device
                .build_input_stream(
                    config,
                    move |data: &[i16], _| {
                        mic_in.push_i16_interleaved(data);
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| AudioError::Backend(format!("build i16 input stream: {e}")))?,
            other => {
                return Err(AudioError::Backend(format!(
                    "unsupported CoreAudio input format {other:?}"
                )));
            }
        };
        stream
            .play()
            .map_err(|e| AudioError::Backend(format!("start input stream: {e}")))?;

        Ok(Self {
            _stream: stream,
            output,
            device_name,
        })
    }

    /// Name of the opened `CoreAudio` device.
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Receive the next 5 ms 48 kHz mono S16LE PCM packet.
    pub async fn recv_frame(&mut self) -> Option<Vec<u8>> {
        self.output.recv_frame().await
    }
}

/// Live macOS `CoreAudio` output pulling directly from a lock-free adaptive cubic ASRC ring.
pub struct MacAudioPlayback {
    _stream: Stream,
    input: Mutex<LockFreeAudioInput>,
    control: LockFreeAudioControl,
    gain_bits: Arc<AtomicU32>,
    device_name: String,
    out_rate_hz: u32,
}

impl std::fmt::Debug for MacAudioPlayback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MacAudioPlayback")
            .field("device_name", &self.device_name)
            .field("out_rate_hz", &self.out_rate_hz)
            .finish_non_exhaustive()
    }
}

impl MacAudioPlayback {
    /// Open `CoreAudio` stereo playback driven directly by the hardware output clock.
    pub fn start(
        device_filter: Option<&str>,
        in_sample_rate_hz: u32,
        gain_tenths_db: i16,
        epoch_start: Instant,
    ) -> Result<Self, AudioError> {
        let host = cpal::default_host();
        let device = select_output_device(&host, device_filter)?;
        let device_name = device_display_name(&device, "unknown-output");
        let supported = device
            .default_output_config()
            .map_err(|e| AudioError::Backend(format!("default output config: {e}")))?;

        let out_rate_hz = supported.sample_rate();
        let out_channels = usize::from(supported.channels()).max(1);
        let config: StreamConfig = supported.config();
        let gain_bits = Arc::new(AtomicU32::new(
            tenths_db_to_linear(gain_tenths_db).to_bits(),
        ));

        let (audio_in, mut audio_out) = lock_free_audio_pair(
            in_sample_rate_hz,
            out_rate_hz,
            2,
            AdaptiveJitterConfig::default(),
        );
        let control = audio_in.control();
        let input = Mutex::new(audio_in);
        let err_fn = |err| eprintln!("macOS CoreAudio output error: {err}");

        let stream = match supported.sample_format() {
            SampleFormat::F32 => {
                let gain_bits = Arc::clone(&gain_bits);
                device
                    .build_output_stream(
                        config,
                        move |data: &mut [f32], _| {
                            let now_ms = epoch_start.elapsed().as_millis() as u64;
                            let gain = f32::from_bits(gain_bits.load(Ordering::Relaxed));
                            audio_out.pull_f32_into_channels(data, out_channels, gain, now_ms);
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| AudioError::Backend(format!("build f32 output stream: {e}")))?
            }
            SampleFormat::I16 => {
                let gain_bits = Arc::clone(&gain_bits);
                device
                    .build_output_stream(
                        config,
                        move |data: &mut [i16], _| {
                            let now_ms = epoch_start.elapsed().as_millis() as u64;
                            let gain = f32::from_bits(gain_bits.load(Ordering::Relaxed));
                            audio_out.pull_i16_into_channels(data, out_channels, gain, now_ms);
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| AudioError::Backend(format!("build i16 output stream: {e}")))?
            }
            other => {
                return Err(AudioError::Backend(format!(
                    "unsupported CoreAudio output format {other:?}"
                )));
            }
        };
        stream
            .play()
            .map_err(|e| AudioError::Backend(format!("start output stream: {e}")))?;

        Ok(Self {
            _stream: stream,
            input,
            control,
            gain_bits,
            device_name,
            out_rate_hz,
        })
    }

    /// Name of the opened `CoreAudio` output device.
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Output sample rate reported by `CoreAudio` (for example 44,100 Hz on Bluetooth A2DP).
    #[must_use]
    pub const fn output_sample_rate_hz(&self) -> u32 {
        self.out_rate_hz
    }

    /// Push one sequenced incoming 48 kHz stereo S16LE packet into the lock-free playback ring.
    pub fn push_sequenced_packet(&self, seq: u32, payload: &[u8], now_ms: u64) {
        if let Ok(mut input) = self.input.lock() {
            input.push_sequenced_s16le_bytes(seq, payload, now_ms);
        }
    }

    /// Push decoded or PLC interleaved stereo `i16` samples directly into the playback ring.
    pub fn push_s16le_samples(&self, samples: &[i16], now_ms: u64) {
        if let Ok(mut input) = self.input.lock() {
            input.push_s16le_samples(samples, now_ms);
        }
    }

    /// Push sequenced decoded stereo `i16` samples while updating inter-arrival jitter tracking.
    pub fn push_sequenced_s16le_samples(&self, seq: u32, samples: &[i16], now_ms: u64) {
        if let Ok(mut input) = self.input.lock() {
            input.push_sequenced_s16le_samples(seq, samples, now_ms);
        }
    }

    /// Record a sequenced DTX silence keepalive without corrupting jitter estimation.
    pub fn push_dtx_keepalive(&self, seq: u32, now_ms: u64) {
        if let Ok(mut input) = self.input.lock() {
            input.push_dtx_keepalive(seq, now_ms);
        }
    }

    /// Immediately zero and lock the playback ring on session stop/revocation (lock-free).
    pub fn revoke(&self) {
        self.control.revoke();
    }

    /// Update live playback gain in tenths of a dB without interrupting the `CoreAudio` stream.
    pub fn set_gain_tenths_db(&self, gain_tenths_db: i16) {
        self.gain_bits.store(
            tenths_db_to_linear(gain_tenths_db).to_bits(),
            Ordering::Relaxed,
        );
    }

    /// Snapshot live ring health counters (lock-free).
    #[must_use]
    pub fn stats(&self) -> RingStats {
        self.control.ring_stats()
    }

    /// Snapshot full real-time playback telemetry including jitter EMA and ASRC ppm (lock-free).
    #[must_use]
    pub fn rt_stats(&self) -> RtRingStats {
        self.control.stats()
    }
}

fn device_display_name(dev: &Device, fallback: &str) -> String {
    dev.description()
        .map_or_else(|_| fallback.to_owned(), |d| d.name().to_owned())
}

fn select_input_device(host: &cpal::Host, filter: Option<&str>) -> Result<Device, AudioError> {
    if let Some(needle) = filter {
        let lower = needle.to_ascii_lowercase();
        if let Ok(devs) = host.input_devices() {
            for dev in devs {
                if device_display_name(&dev, "")
                    .to_ascii_lowercase()
                    .contains(&lower)
                {
                    return Ok(dev);
                }
            }
        }
        return Err(AudioError::Backend(format!(
            "no CoreAudio input device matching {needle:?}"
        )));
    }
    host.default_input_device()
        .ok_or_else(|| AudioError::Backend("no default CoreAudio input device".into()))
}

fn select_output_device(host: &cpal::Host, filter: Option<&str>) -> Result<Device, AudioError> {
    if let Some(needle) = filter {
        let lower = needle.to_ascii_lowercase();
        if let Ok(devs) = host.output_devices() {
            for dev in devs {
                if device_display_name(&dev, "")
                    .to_ascii_lowercase()
                    .contains(&lower)
                {
                    return Ok(dev);
                }
            }
        }
        return Err(AudioError::Backend(format!(
            "no CoreAudio output device matching {needle:?}"
        )));
    }
    host.default_output_device()
        .ok_or_else(|| AudioError::Backend("no default CoreAudio output device".into()))
}
