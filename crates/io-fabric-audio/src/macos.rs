//! Native macOS `CoreAudio` capture & playback backend built on `cpal` (`#![forbid(unsafe_code)]`).
//!
//! Selects any named input or output device by substring (for example `"MacBook Pro Microphone"`,
//! `"OBSBOT"`, or `"FreeBuds"`) or falls back to the system default device, resampling cleanly
//! to/from 48 kHz S16LE PCM frames so Bluetooth headsets can stay in A2DP stereo while a separate
//! 48 kHz microphone feeds Linux.

use crate::AudioError;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, SampleFormat, Stream, StreamConfig};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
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

/// Live macOS `CoreAudio` stereo output playback fed by 48 kHz stereo S16LE PCM frames.
pub struct MacAudioPlayback {
    _stream: Stream,
    queue: Arc<Mutex<VecDeque<f32>>>,
    device_name: String,
    target_rate_hz: u32,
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
    /// Open `CoreAudio` playback on the device matching `device_filter` (e.g. `"FreeBuds"`) or default output.
    pub fn start(device_filter: Option<&str>, target_rate_hz: u32) -> Result<Self, AudioError> {
        let host = cpal::default_host();
        let device = select_output_device(&host, device_filter)?;
        let device_name = device_display_name(&device, "unknown-output");
        let supported = device
            .default_output_config()
            .map_err(|e| AudioError::Backend(format!("default output config: {e}")))?;

        let out_rate_hz = supported.sample_rate();
        let out_channels = usize::from(supported.channels()).max(1);
        let config: StreamConfig = supported.config();
        let queue = Arc::new(Mutex::new(VecDeque::<f32>::with_capacity(
            out_rate_hz as usize / 5 * out_channels,
        )));
        let q_cb = Arc::clone(&queue);
        let err_fn = |err| eprintln!("macOS CoreAudio output error: {err}");

        let stream = match supported.sample_format() {
            SampleFormat::F32 => device
                .build_output_stream(
                    config,
                    move |data: &mut [f32], _| {
                        let Ok(mut q) = q_cb.lock() else {
                            data.fill(0.0);
                            return;
                        };
                        for sample in data.iter_mut() {
                            *sample = q.pop_front().unwrap_or(0.0);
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
                        let Ok(mut q) = q_cb.lock() else {
                            data.fill(0);
                            return;
                        };
                        for sample in data.iter_mut() {
                            let f = q.pop_front().unwrap_or(0.0);
                            *sample = (f * 32_767.0).clamp(-32_768.0, 32_767.0) as i16;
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
            queue,
            device_name,
            target_rate_hz,
            out_rate_hz,
        })
    }

    /// Name of the opened `CoreAudio` output device.
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Enqueue interleaved stereo S16LE samples at `target_rate_hz`, resampling cleanly
    /// if the Bluetooth headset runs at 44.1 kHz (such as `FreeBuds` 7i A2DP).
    pub fn push_stereo_s16(&self, samples: &[i16]) {
        let in_frames = samples.len() / 2;
        if in_frames == 0 {
            return;
        }
        let Ok(mut q) = self.queue.lock() else {
            return;
        };
        // Bound queue to ~80 ms so output latency never grows unbounded.
        let max_samples = (self.out_rate_hz as usize * 80 / 1_000) * 2;
        if q.len() > max_samples {
            let drain = q.len() - max_samples;
            q.drain(..drain);
        }
        if self.out_rate_hz == self.target_rate_hz {
            for &s in samples {
                q.push_back(f32::from(s) / 32_768.0);
            }
        } else {
            let out_frames = ((in_frames as u64 * u64::from(self.out_rate_hz))
                / u64::from(self.target_rate_hz)) as usize;
            let step = in_frames as f64 / out_frames.max(1) as f64;
            for i in 0..out_frames {
                let pos = i as f64 * step;
                let idx = (pos as usize).min(in_frames - 1);
                let next = (idx + 1).min(in_frames - 1);
                let alpha = (pos - idx as f64) as f32;
                for ch in 0..2 {
                    let s0 = f32::from(samples[idx * 2 + ch]) / 32_768.0;
                    let s1 = f32::from(samples[next * 2 + ch]) / 32_768.0;
                    q.push_back(s0 + (s1 - s0) * alpha);
                }
            }
        }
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
