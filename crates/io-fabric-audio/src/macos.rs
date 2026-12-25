//! Native macOS `CoreAudio` capture & playback backend built on `cpal` (`#![forbid(unsafe_code)]`).
//!
//! Playback pulls directly from [`DriftCompensatingRing`] inside the real-time `CoreAudio`
//! callback, eliminating intermediate timer jitter and handling continuous 48 kHz -> 44.1 kHz
//! Bluetooth A2DP resampling plus crystal clock-drift compensation in a single phase accumulator.

use crate::AudioError;
use crate::mixer::tenths_db_to_linear;
use crate::ring::{DriftCompensatingRing, PLAYBACK_DEADMAN_MS, RingStats};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, SampleFormat, Stream, StreamConfig};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::mpsc;

/// Live macOS `CoreAudio` microphone capture streaming 48 kHz mono S16LE chunks.
pub struct MacAudioCapture {
    _stream: Stream,
    rx: mpsc::Receiver<Vec<u8>>,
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
        let (tx, rx) = mpsc::channel::<Vec<u8>>(64);
        let accum = Arc::new(Mutex::new(Vec::<i16>::with_capacity(frame_samples * 2)));
        let ratio = f64::from(src_rate) / f64::from(target_rate_hz);
        let phase = Arc::new(Mutex::new(0.0_f64));

        let err_fn = |err| eprintln!("macOS CoreAudio input error: {err}");
        let stream = match supported.sample_format() {
            SampleFormat::F32 => {
                let accum_c = Arc::clone(&accum);
                let phase_c = Arc::clone(&phase);
                let tx_c = tx.clone();
                device
                    .build_input_stream(
                        config,
                        move |data: &[f32], _| {
                            push_resampled_mono(
                                data,
                                src_channels,
                                ratio,
                                frame_samples,
                                &accum_c,
                                &phase_c,
                                &tx_c,
                            );
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| AudioError::Backend(format!("build f32 input stream: {e}")))?
            }
            SampleFormat::I16 => {
                let accum_c = Arc::clone(&accum);
                let phase_c = Arc::clone(&phase);
                let tx_c = tx.clone();
                device
                    .build_input_stream(
                        config,
                        move |data: &[i16], _| {
                            let f32_buf: Vec<f32> =
                                data.iter().map(|&s| f32::from(s) / 32_768.0).collect();
                            push_resampled_mono(
                                &f32_buf,
                                src_channels,
                                ratio,
                                frame_samples,
                                &accum_c,
                                &phase_c,
                                &tx_c,
                            );
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| AudioError::Backend(format!("build i16 input stream: {e}")))?
            }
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
            rx,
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
        self.rx.recv().await
    }
}

/// Live macOS `CoreAudio` output pulling directly from a continuous-phase [`DriftCompensatingRing`].
pub struct MacAudioPlayback {
    _stream: Stream,
    ring: Arc<Mutex<DriftCompensatingRing>>,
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
        let gain = tenths_db_to_linear(gain_tenths_db);

        let ring = Arc::new(Mutex::new(DriftCompensatingRing::with_resample(
            in_sample_rate_hz,
            out_rate_hz,
            2,
            35,
            140,
            PLAYBACK_DEADMAN_MS,
        )));
        let ring_cb = Arc::clone(&ring);
        let err_fn = |err| eprintln!("macOS CoreAudio output error: {err}");

        let stream = match supported.sample_format() {
            SampleFormat::F32 => device
                .build_output_stream(
                    config,
                    move |data: &mut [f32], _| {
                        let now_ms = epoch_start.elapsed().as_millis() as u64;
                        let Ok(mut r) = ring_cb.try_lock() else {
                            data.fill(0.0);
                            return;
                        };
                        if out_channels == 2 {
                            r.pull_f32_scaled(data, gain, now_ms);
                        } else {
                            let frames = data.len() / out_channels;
                            let mut stereo = vec![0.0_f32; frames * 2];
                            r.pull_f32_scaled(&mut stereo, gain, now_ms);
                            for f in 0..frames {
                                for ch in 0..out_channels {
                                    data[f * out_channels + ch] = stereo[f * 2 + (ch % 2)];
                                }
                            }
                        }
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| AudioError::Backend(format!("build f32 output stream: {e}")))?,
            SampleFormat::I16 => device
                .build_output_stream(
                    config,
                    move |data: &mut [i16], _| {
                        let now_ms = epoch_start.elapsed().as_millis() as u64;
                        let Ok(mut r) = ring_cb.try_lock() else {
                            data.fill(0);
                            return;
                        };
                        let frames = data.len() / out_channels;
                        let mut stereo = vec![0.0_f32; frames * 2];
                        r.pull_f32_scaled(&mut stereo, gain, now_ms);
                        for f in 0..frames {
                            for ch in 0..out_channels {
                                let s = stereo[f * 2 + (ch % 2)];
                                data[f * out_channels + ch] = (s * 32_767.0)
                                    .round()
                                    .clamp(f32::from(i16::MIN), f32::from(i16::MAX))
                                    as i16;
                            }
                        }
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| AudioError::Backend(format!("build i16 output stream: {e}")))?,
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
            ring,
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

    /// Push one sequenced incoming 48 kHz stereo S16LE packet directly into the playback ring.
    pub fn push_sequenced_packet(&self, seq: u32, payload: &[u8], now_ms: u64) {
        if let Ok(mut r) = self.ring.lock() {
            r.push_sequenced_s16le_bytes(seq, payload, now_ms);
        }
    }

    /// Immediately zero and lock the playback ring on session stop/revocation.
    pub fn revoke(&self) {
        if let Ok(mut r) = self.ring.lock() {
            r.revoke();
        }
    }

    /// Snapshot live ring health counters.
    #[must_use]
    pub fn stats(&self) -> RingStats {
        self.ring
            .lock()
            .map_or_else(|_| RingStats::default(), |r| r.stats())
    }
}

fn push_resampled_mono(
    data: &[f32],
    src_channels: usize,
    ratio: f64,
    frame_samples: usize,
    accum: &Arc<Mutex<Vec<i16>>>,
    phase: &Arc<Mutex<f64>>,
    tx: &mpsc::Sender<Vec<u8>>,
) {
    let frames = data.len() / src_channels;
    if frames == 0 {
        return;
    }
    let Ok(mut acc) = accum.lock() else {
        return;
    };
    let Ok(mut pos) = phase.lock() else {
        return;
    };

    while (*pos as usize) < frames {
        let idx = *pos as usize;
        let mut mono = 0.0_f32;
        for ch in 0..src_channels {
            mono += data[idx * src_channels + ch];
        }
        mono /= src_channels as f32;
        let s16 = (mono * 32_767.0).clamp(-32_768.0, 32_767.0) as i16;
        acc.push(s16);
        *pos += ratio;

        if acc.len() >= frame_samples {
            let mut bytes = Vec::with_capacity(frame_samples * 2);
            for s in acc.drain(..frame_samples) {
                bytes.extend_from_slice(&s.to_le_bytes());
            }
            let _ = tx.try_send(bytes);
        }
    }
    *pos -= frames as f64;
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
