//! Native macOS `CoreAudio` capture & playback backend built on `cpal`.
//!
//! Both capture and playback communicate with async/network tasks exclusively through lock-free,
//! wait-free `rtrb` SPSC rings ([`crate::rt`]). Zero `Mutex` locks and zero heap allocations occur
//! inside `CoreAudio` real-time callbacks. Playback uses continuous-phase Catmull-Rom cubic ASRC
//! with adaptive PI target tracking (15 ms Ethernet floor to 35 ms Wi-Fi ceiling) and requests a
//! tightened 128-frame output buffer when the device reports a supported buffer-size range.
//!
//! The crate enforces `#![deny(unsafe_code)]`; read-only `CoreAudio` HAL hardware latency queries
//! live exclusively inside the isolated `hw_latency_ffi` submodule with scoped `#[allow(unsafe_code)]`
//! (matching [`crate::macos_capture`]). Pure latency calculation and buffer-clamping helpers live
//! outside `#[cfg(target_os = "macos")]` so they are unit-tested on both Linux and macOS CI.

/// Preferred `CoreAudio` output callback buffer size in frames (~2.9 ms at 44.1 kHz, ~2.67 ms at 48 kHz).
pub const PREFERRED_OUTPUT_BUFFER_FRAMES: u32 = 128;

/// Clamp [`PREFERRED_OUTPUT_BUFFER_FRAMES`] to a device-reported `[min, max]` range.
pub fn clamp_output_buffer_frames(min: u32, max: u32) -> u32 {
    let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
    PREFERRED_OUTPUT_BUFFER_FRAMES.clamp(lo, hi)
}

/// Compute total `CoreAudio` output hardware latency in milliseconds from frame counts.
///
/// Sums device latency, output stream latency, safety offset, and active I/O buffer size,
/// converting frames to milliseconds at `sample_rate_hz`. Returns `0.0` if `sample_rate_hz == 0`.
pub fn compute_output_latency_ms(
    dev_lat_frames: u32,
    stream_lat_frames: u32,
    safety_offset_frames: u32,
    buf_frames: u32,
    sample_rate_hz: u32,
) -> f64 {
    if sample_rate_hz == 0 {
        return 0.0;
    }
    let total_frames = u64::from(dev_lat_frames)
        + u64::from(stream_lat_frames)
        + u64::from(safety_offset_frames)
        + u64::from(buf_frames);
    (total_frames as f64) * 1_000.0 / f64::from(sample_rate_hz)
}

#[cfg(target_os = "macos")]
use crate::AudioError;
#[cfg(target_os = "macos")]
use crate::mixer::tenths_db_to_linear;
#[cfg(target_os = "macos")]
use crate::ring::RingStats;
#[cfg(target_os = "macos")]
use crate::rt::{
    AdaptiveJitterConfig, LockFreeAudioControl, LockFreeAudioInput, LockFreeMicOutput, RtRingStats,
    lock_free_audio_pair, lock_free_mic_pair,
};
#[cfg(target_os = "macos")]
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
#[cfg(target_os = "macos")]
use cpal::{BufferSize, Device, SampleFormat, Stream, StreamConfig, SupportedBufferSize};
#[cfg(target_os = "macos")]
use std::sync::atomic::{AtomicU32, Ordering};
#[cfg(target_os = "macos")]
use std::sync::{Arc, Mutex};
#[cfg(target_os = "macos")]
use std::time::Instant;

/// Live macOS `CoreAudio` microphone capture streaming 48 kHz mono S16LE chunks.
#[cfg(target_os = "macos")]
pub struct MacAudioCapture {
    _stream: Stream,
    output: LockFreeMicOutput,
    device_name: String,
}

#[cfg(target_os = "macos")]
impl std::fmt::Debug for MacAudioCapture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MacAudioCapture")
            .field("device_name", &self.device_name)
            .finish_non_exhaustive()
    }
}

#[cfg(target_os = "macos")]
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
#[cfg(target_os = "macos")]
pub struct MacAudioPlayback {
    _stream: Stream,
    input: Mutex<LockFreeAudioInput>,
    control: LockFreeAudioControl,
    gain_bits: Arc<AtomicU32>,
    device_name: String,
    out_rate_hz: u32,
    initial_hw_latency_ms: f64,
}

#[cfg(target_os = "macos")]
impl std::fmt::Debug for MacAudioPlayback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MacAudioPlayback")
            .field("device_name", &self.device_name)
            .field("out_rate_hz", &self.out_rate_hz)
            .field("initial_hw_latency_ms", &self.initial_hw_latency_ms)
            .finish_non_exhaustive()
    }
}

#[cfg(target_os = "macos")]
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
        let default_config: StreamConfig = supported.config();
        let sample_format = supported.sample_format();
        let gain_bits = Arc::new(AtomicU32::new(
            tenths_db_to_linear(gain_tenths_db).to_bits(),
        ));

        let (stream, input, control) = match *supported.buffer_size() {
            SupportedBufferSize::Range { min, max } => {
                let target_frames = clamp_output_buffer_frames(min, max);
                let mut fixed_config = default_config;
                fixed_config.buffer_size = BufferSize::Fixed(target_frames);
                match build_output_stream_with_config(
                    &device,
                    in_sample_rate_hz,
                    sample_format,
                    fixed_config,
                    Arc::clone(&gain_bits),
                    epoch_start,
                ) {
                    Ok(built) => built,
                    Err(err) => {
                        eprintln!(
                            "macOS CoreAudio: failed to open output stream with fixed buffer {target_frames} frames on {device_name:?} ({err}); retrying with default buffer size"
                        );
                        build_output_stream_with_config(
                            &device,
                            in_sample_rate_hz,
                            sample_format,
                            default_config,
                            Arc::clone(&gain_bits),
                            epoch_start,
                        )?
                    }
                }
            }
            SupportedBufferSize::Unknown => build_output_stream_with_config(
                &device,
                in_sample_rate_hz,
                sample_format,
                default_config,
                Arc::clone(&gain_bits),
                epoch_start,
            )?,
        };
        stream
            .play()
            .map_err(|e| AudioError::Backend(format!("start output stream: {e}")))?;

        let initial_hw_latency_ms =
            hw_latency_ffi::query_output_latency_ms(&device_name, out_rate_hz).unwrap_or(0.0);

        Ok(Self {
            _stream: stream,
            input: Mutex::new(input),
            control,
            gain_bits,
            device_name,
            out_rate_hz,
            initial_hw_latency_ms,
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

    /// Total `CoreAudio` output hardware latency in milliseconds, queried live from HAL
    /// properties so mid-session Bluetooth codec or buffer-size changes are reflected.
    #[must_use]
    pub fn hardware_output_latency_ms(&self) -> f64 {
        hw_latency_ffi::query_output_latency_ms(&self.device_name, self.out_rate_hz)
            .unwrap_or(self.initial_hw_latency_ms)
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

#[cfg(target_os = "macos")]
fn build_output_stream_with_config(
    device: &Device,
    in_sample_rate_hz: u32,
    sample_format: SampleFormat,
    config: StreamConfig,
    gain_bits: Arc<AtomicU32>,
    epoch_start: Instant,
) -> Result<(Stream, LockFreeAudioInput, LockFreeAudioControl), AudioError> {
    let out_rate_hz = config.sample_rate;
    let out_channels = usize::from(config.channels).max(1);
    let (audio_in, mut audio_out) = lock_free_audio_pair(
        in_sample_rate_hz,
        out_rate_hz,
        2,
        AdaptiveJitterConfig::default(),
    );
    let control = audio_in.control();
    let err_fn = |err| eprintln!("macOS CoreAudio output error: {err}");

    let stream = match sample_format {
        SampleFormat::F32 => device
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
            .map_err(|e| AudioError::Backend(format!("build f32 output stream: {e}")))?,
        SampleFormat::I16 => device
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
            .map_err(|e| AudioError::Backend(format!("build i16 output stream: {e}")))?,
        other => {
            return Err(AudioError::Backend(format!(
                "unsupported CoreAudio output format {other:?}"
            )));
        }
    };

    Ok((stream, audio_in, control))
}

#[cfg(target_os = "macos")]
fn device_display_name(dev: &Device, fallback: &str) -> String {
    dev.description()
        .map_or_else(|_| fallback.to_owned(), |d| d.name().to_owned())
}

#[cfg(target_os = "macos")]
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

#[cfg(target_os = "macos")]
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

/// Isolated read-only `CoreAudio` HAL FFI queries for exact output hardware latency.
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
mod hw_latency_ffi {
    use objc2_core_audio::{
        AudioObjectGetPropertyData, AudioObjectGetPropertyDataSize, AudioObjectID,
        AudioObjectPropertyAddress, kAudioDevicePropertyBufferFrameSize,
        kAudioDevicePropertyLatency, kAudioDevicePropertyNominalSampleRate,
        kAudioDevicePropertySafetyOffset, kAudioDevicePropertyStreams, kAudioHardwareNoError,
        kAudioHardwarePropertyDefaultOutputDevice, kAudioHardwarePropertyDevices,
        kAudioObjectPropertyElementMain, kAudioObjectPropertyName, kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyScopeOutput, kAudioObjectSystemObject, kAudioObjectUnknown,
        kAudioStreamPropertyLatency,
    };
    use objc2_core_foundation::{CFRetained, CFString};
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::ptr::{self, NonNull};

    fn system_object() -> AudioObjectID {
        kAudioObjectSystemObject as AudioObjectID
    }

    fn prop_addr(selector: u32, scope: u32) -> AudioObjectPropertyAddress {
        AudioObjectPropertyAddress {
            mSelector: selector,
            mScope: scope,
            mElement: kAudioObjectPropertyElementMain,
        }
    }

    fn get_u32_property(object_id: AudioObjectID, selector: u32, scope: u32) -> Option<u32> {
        let addr = prop_addr(selector, scope);
        let mut value: u32 = 0;
        let mut size = size_of::<u32>() as u32;
        // SAFETY: `addr`, `size`, and `value` point to valid, aligned stack storage matching
        // the `u32` property type queried on `object_id`.
        let status = unsafe {
            AudioObjectGetPropertyData(
                object_id,
                NonNull::from(&addr),
                0,
                ptr::null(),
                NonNull::from(&mut size),
                NonNull::from(&mut value).cast::<c_void>(),
            )
        };
        if status == kAudioHardwareNoError && size >= size_of::<u32>() as u32 {
            Some(value)
        } else {
            None
        }
    }

    fn get_f64_property(object_id: AudioObjectID, selector: u32, scope: u32) -> Option<f64> {
        let addr = prop_addr(selector, scope);
        let mut value: f64 = 0.0;
        let mut size = size_of::<f64>() as u32;
        // SAFETY: `addr`, `size`, and `value` point to valid, aligned stack storage matching
        // the `f64` property type queried on `object_id`.
        let status = unsafe {
            AudioObjectGetPropertyData(
                object_id,
                NonNull::from(&addr),
                0,
                ptr::null(),
                NonNull::from(&mut size),
                NonNull::from(&mut value).cast::<c_void>(),
            )
        };
        if status == kAudioHardwareNoError && size >= size_of::<f64>() as u32 {
            Some(value)
        } else {
            None
        }
    }

    fn get_cf_string_property(
        object_id: AudioObjectID,
        selector: u32,
        scope: u32,
    ) -> Option<CFRetained<CFString>> {
        let addr = prop_addr(selector, scope);
        let mut raw_str: *const CFString = ptr::null();
        let mut size = size_of::<*const CFString>() as u32;
        // SAFETY: `addr`, `size`, and `raw_str` are valid stack locations for a `CFStringRef`
        // output property. CoreAudio returns a +1 retained `CFStringRef` (Create/Copy rule).
        let status = unsafe {
            AudioObjectGetPropertyData(
                object_id,
                NonNull::from(&addr),
                0,
                ptr::null(),
                NonNull::from(&mut size),
                NonNull::from(&mut raw_str).cast::<c_void>(),
            )
        };
        if status != kAudioHardwareNoError {
            return None;
        }
        let non_null = NonNull::new(raw_str.cast_mut())?;
        // SAFETY: On success, CoreAudio transferred +1 ownership of the returned `CFStringRef`.
        Some(unsafe { CFRetained::from_raw(non_null) })
    }

    fn get_object_id_list(
        object_id: AudioObjectID,
        selector: u32,
        scope: u32,
    ) -> Vec<AudioObjectID> {
        let addr = prop_addr(selector, scope);
        let mut size: u32 = 0;
        // SAFETY: `addr` and `size` point to valid initialized stack storage.
        let status = unsafe {
            AudioObjectGetPropertyDataSize(
                object_id,
                NonNull::from(&addr),
                0,
                ptr::null(),
                NonNull::from(&mut size),
            )
        };
        if status != kAudioHardwareNoError {
            return Vec::new();
        }
        let count = (size as usize) / size_of::<AudioObjectID>();
        if count == 0 {
            return Vec::new();
        }
        let mut ids = vec![kAudioObjectUnknown; count];
        let mut actual_size = (count * size_of::<AudioObjectID>()) as u32;
        let Some(out_ptr) = NonNull::new(ids.as_mut_ptr().cast::<c_void>()) else {
            return Vec::new();
        };
        // SAFETY: `ids` provides `count` writable `AudioObjectID` slots matching `actual_size`.
        let status = unsafe {
            AudioObjectGetPropertyData(
                object_id,
                NonNull::from(&addr),
                0,
                ptr::null(),
                NonNull::from(&mut actual_size),
                out_ptr,
            )
        };
        if status != kAudioHardwareNoError {
            return Vec::new();
        }
        ids.truncate((actual_size as usize) / size_of::<AudioObjectID>());
        ids
    }

    fn has_output_streams(device_id: AudioObjectID) -> bool {
        let addr = prop_addr(kAudioDevicePropertyStreams, kAudioObjectPropertyScopeOutput);
        let mut size: u32 = 0;
        // SAFETY: `addr` and `size` point to valid initialized stack storage.
        let status = unsafe {
            AudioObjectGetPropertyDataSize(
                device_id,
                NonNull::from(&addr),
                0,
                ptr::null(),
                NonNull::from(&mut size),
            )
        };
        status == kAudioHardwareNoError && size >= size_of::<AudioObjectID>() as u32
    }

    fn resolve_output_device_id(device_name: &str) -> Option<AudioObjectID> {
        let trimmed = device_name.trim();
        if !trimmed.is_empty() {
            let needle = trimmed.to_ascii_lowercase();
            let mut substring_match: Option<AudioObjectID> = None;
            for device_id in get_object_id_list(
                system_object(),
                kAudioHardwarePropertyDevices,
                kAudioObjectPropertyScopeGlobal,
            ) {
                if device_id == kAudioObjectUnknown || !has_output_streams(device_id) {
                    continue;
                }
                let Some(name) = get_cf_string_property(
                    device_id,
                    kAudioObjectPropertyName,
                    kAudioObjectPropertyScopeGlobal,
                ) else {
                    continue;
                };
                let lower = name.to_string().to_ascii_lowercase();
                if lower == needle {
                    return Some(device_id);
                }
                if substring_match.is_none() && lower.contains(&needle) {
                    substring_match = Some(device_id);
                }
            }
            if substring_match.is_some() {
                return substring_match;
            }
        }

        get_u32_property(
            system_object(),
            kAudioHardwarePropertyDefaultOutputDevice,
            kAudioObjectPropertyScopeGlobal,
        )
        .filter(|&id| id != kAudioObjectUnknown)
    }

    pub(super) fn query_output_latency_ms(
        device_name: &str,
        fallback_sample_rate_hz: u32,
    ) -> Option<f64> {
        let device_id = resolve_output_device_id(device_name)?;

        let dev_lat_frames = get_u32_property(
            device_id,
            kAudioDevicePropertyLatency,
            kAudioObjectPropertyScopeOutput,
        )
        .unwrap_or(0);

        let safety_offset_frames = get_u32_property(
            device_id,
            kAudioDevicePropertySafetyOffset,
            kAudioObjectPropertyScopeOutput,
        )
        .unwrap_or(0);

        let buf_frames = get_u32_property(
            device_id,
            kAudioDevicePropertyBufferFrameSize,
            kAudioObjectPropertyScopeOutput,
        )
        .or_else(|| {
            get_u32_property(
                device_id,
                kAudioDevicePropertyBufferFrameSize,
                kAudioObjectPropertyScopeGlobal,
            )
        })
        .unwrap_or(0);

        let mut stream_lat_frames = 0u32;
        for stream_id in get_object_id_list(
            device_id,
            kAudioDevicePropertyStreams,
            kAudioObjectPropertyScopeOutput,
        ) {
            if stream_id == kAudioObjectUnknown {
                continue;
            }
            let lat = get_u32_property(
                stream_id,
                kAudioStreamPropertyLatency,
                kAudioObjectPropertyScopeGlobal,
            )
            .or_else(|| {
                get_u32_property(
                    stream_id,
                    kAudioStreamPropertyLatency,
                    kAudioObjectPropertyScopeOutput,
                )
            })
            .unwrap_or(0);
            stream_lat_frames = stream_lat_frames.max(lat);
        }

        let sample_rate_hz = get_f64_property(
            device_id,
            kAudioDevicePropertyNominalSampleRate,
            kAudioObjectPropertyScopeGlobal,
        )
        .filter(|&r| r.is_finite() && r >= 8_000.0 && r <= f64::from(u32::MAX))
        .map_or(fallback_sample_rate_hz, |r| r.round() as u32);

        Some(super::compute_output_latency_ms(
            dev_lat_frames,
            stream_lat_frames,
            safety_offset_frames,
            buf_frames,
            sample_rate_hz,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_output_latency_ms_matches_wh1000xm4_and_edge_cases() {
        let legacy = compute_output_latency_ms(8_961, 0, 0, 512, 44_100);
        assert!(
            (legacy - 214.807_256_2).abs() < 1e-6,
            "expected ~214.807 ms, got {legacy}"
        );

        let tightened = compute_output_latency_ms(8_961, 0, 0, 128, 44_100);
        assert!(
            (tightened - 206.099_773_2).abs() < 1e-6,
            "expected ~206.100 ms, got {tightened}"
        );

        let with_stream_and_safety = compute_output_latency_ms(48, 96, 32, 128, 48_000);
        assert!(
            (with_stream_and_safety - (304_000.0 / 48_000.0)).abs() < 1e-6,
            "expected ~6.333 ms, got {with_stream_and_safety}"
        );

        assert!(
            (compute_output_latency_ms(8_961, 0, 0, 512, 0) - 0.0).abs() < f64::EPSILON,
            "zero sample rate must return 0.0 ms"
        );
    }

    #[test]
    fn compute_output_latency_ms_avoids_u32_overflow() {
        let latency = compute_output_latency_ms(u32::MAX, 1, 0, 0, 48_000);
        let expected = (f64::from(u32::MAX) + 1.0) * 1_000.0 / 48_000.0;
        assert!(
            (latency - expected).abs() < 1e-6,
            "expected {expected} ms, got {latency}"
        );
    }

    #[test]
    fn clamp_output_buffer_frames_handles_all_ranges() {
        assert_eq!(clamp_output_buffer_frames(16, 4_096), 128);
        assert_eq!(clamp_output_buffer_frames(256, 1_024), 256);
        assert_eq!(clamp_output_buffer_frames(16, 64), 64);
        assert_eq!(clamp_output_buffer_frames(512, 64), 128);
    }
}
