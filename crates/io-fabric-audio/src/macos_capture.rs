//! macOS 14.2+ system-audio capture via `CoreAudio` Process Taps
//! (`AudioHardwareCreateProcessTap` + `CATapDescription`).
//!
//! # Why `CoreAudio` Process Tap instead of `ScreenCaptureKit` or `cidre`?
//!
//! - **Permission UX:** Process Taps use macOS's *System Audio Capture* permission instead of
//!   *Screen Recording* permission (no persistent screen-recording indicator, no display picker).
//! - **Zero kext / zero virtual driver:** No `BlackHole`, Soundflower, or HAL driver installation.
//! - **Zero Swift / zero new crates:** Uses the exact `objc2-*` crates already locked in
//!   `Cargo.lock` via `cpal = "=0.18.2"`, keeping Linux and macOS CI fast and self-contained.
//! - **Echo-free bidirectional audio:** Global taps exclude `io-fabric`'s own `PID` when its
//!   `CoreAudio` process object exists, preventing infinite feedback loops during duplex streaming.
//!
//! All `unsafe` `CoreAudio` / Objective-C calls are isolated inside `mod ffi` (macOS only) with
//! deterministic RAII cleanup on `Drop` and error unwinding. The stereo buffer view and
//! continuous-phase resampler live outside `mod ffi` in pure safe Rust and are unit-tested on
//! both Linux and macOS CI.
//!
//! Note: macOS 14.2+ requires the calling app/binary to hold System Audio Capture consent
//! (and `NSAudioCaptureUsageDescription` when bundled); without consent, `CoreAudio` either
//! returns an `OSStatus` error or silently delivers zero-filled buffers.

/// Pure-Rust view over one `CoreAudio` `f32` capture callback buffer (interleaved or planar).
#[derive(Clone, Copy, Debug)]
pub enum StereoBufferView<'a> {
    /// Single buffer holding `channels` interleaved `f32` samples per frame.
    Interleaved { samples: &'a [f32], channels: usize },
    /// Two buffers (non-interleaved / planar) holding left and right channels separately.
    Planar {
        left: &'a [f32],
        right: &'a [f32],
        left_stride: usize,
        right_stride: usize,
        frames: usize,
    },
}

impl<'a> StereoBufferView<'a> {
    /// Build a view from a single interleaved `f32` slice.
    pub fn interleaved(samples: &'a [f32], channels: usize) -> Self {
        Self::Interleaved {
            samples,
            channels: channels.max(1),
        }
    }

    /// Build a view from two non-interleaved/planar channel slices.
    pub fn planar(
        left: &'a [f32],
        left_channels: usize,
        right: &'a [f32],
        right_channels: usize,
    ) -> Self {
        let left_stride = left_channels.max(1);
        let right_stride = right_channels.max(1);
        let frames = (left.len() / left_stride).min(right.len() / right_stride);
        Self::Planar {
            left,
            right,
            left_stride,
            right_stride,
            frames,
        }
    }

    /// Number of complete frames accessible in this view.
    #[inline]
    pub fn frames(self) -> usize {
        match self {
            Self::Interleaved { samples, channels } => samples.len() / channels,
            Self::Planar { frames, .. } => frames,
        }
    }

    /// Return `(left, right)` for frame `idx` (caller guarantees `idx < self.frames()`).
    #[inline]
    pub fn sample(self, idx: usize) -> (f32, f32) {
        match self {
            Self::Interleaved { samples, channels } => {
                let base = idx * channels;
                let left = samples[base];
                let right = if channels >= 2 {
                    samples[base + 1]
                } else {
                    left
                };
                (left, right)
            }
            Self::Planar {
                left,
                right,
                left_stride,
                right_stride,
                ..
            } => (left[idx * left_stride], right[idx * right_stride]),
        }
    }
}

/// Resolve the actual capture sample rate delivered to the Process Tap `IOProc`.
///
/// When the private aggregate device clocks off the system default output device (for example a
/// 44,100 Hz Bluetooth A2DP headset), `AudioDeviceIOProc` callbacks run at the aggregate device's
/// nominal sample rate even when `kAudioTapPropertyFormat` still reports 48,000 Hz. Prefer the
/// aggregate device's nominal sample rate first so the resampler never emits pitch-shifted audio.
pub fn resolve_tap_source_sample_rate_hz(
    aggregate_rate_hz: Option<u32>,
    tap_asbd_rate_hz: f64,
    target_rate_hz: u32,
) -> u32 {
    if let Some(rate) = aggregate_rate_hz.filter(|&r| r >= 8_000) {
        return rate;
    }
    if tap_asbd_rate_hz.is_finite() && tap_asbd_rate_hz >= 8_000.0 {
        return tap_asbd_rate_hz.round() as u32;
    }
    target_rate_hz
}

/// Pure-Rust continuous-phase 4-point Catmull-Rom cubic resampler converting `f32` stereo capture
/// callbacks into fixed-size interleaved `S16LE` packets (for example 240 frames = 960 bytes at
/// 48 kHz). Zero heap allocations on the audio callback hot path beyond emitted packets.
#[derive(Debug)]
pub struct StereoCaptureResampler {
    ratio: f64,
    frame_samples: usize,
    /// 4-frame sliding stereo history `[f0, f1, f2, f3]`; interpolates between `f1` and `f2`.
    hist: [(f32, f32); 4],
    hist_len: usize,
    /// Fractional position in `[0.0, 1.0)` between `hist[1]` and `hist[2]`.
    frac: f64,
    accum: Vec<i16>,
}

impl StereoCaptureResampler {
    /// Create a resampler converting `src_rate_hz` stereo `f32` input to `target_rate_hz`
    /// interleaved stereo `S16LE` frames of `frame_samples` frames each.
    pub fn new(src_rate_hz: u32, target_rate_hz: u32, frame_samples: usize) -> Self {
        let src = src_rate_hz.max(8_000);
        let dst = target_rate_hz.max(8_000);
        let frames = frame_samples.max(1);
        Self {
            ratio: f64::from(src) / f64::from(dst),
            frame_samples: frames,
            hist: [(0.0, 0.0); 4],
            hist_len: 0,
            frac: 0.0,
            accum: Vec::with_capacity(frames * 2 * 4),
        }
    }

    /// Push one callback buffer and invoke `on_frame` for each completed stereo `S16LE` packet.
    ///
    /// Preserves fractional sample phase and 4-frame cubic history across arbitrary callback
    /// boundaries so 44.1 kHz / 48 kHz / 96 kHz streams never click, drift, or lose dual-tone SNR.
    pub fn push_view(&mut self, view: StereoBufferView<'_>, mut on_frame: impl FnMut(Vec<u8>)) {
        let frames = view.frames();
        if frames == 0 {
            return;
        }
        let samples_per_packet = self.frame_samples * 2;

        for idx in 0..frames {
            let raw = view.sample(idx);
            let sample = (sanitize_f32(raw.0), sanitize_f32(raw.1));
            if self.hist_len < 4 {
                self.hist[self.hist_len] = sample;
                self.hist_len += 1;
                if self.hist_len < 3 {
                    continue;
                }
                // Duplicate f0 into hist[0] so t = 0 starts cleanly on the very first sample.
                self.hist[3] = self.hist[2];
                self.hist[2] = self.hist[1];
                self.hist[1] = self.hist[0];
                self.hist_len = 4;
            } else {
                self.hist.copy_within(1..4, 0);
                self.hist[3] = sample;
            }

            while self.frac < 1.0 {
                let left = catmull_rom(
                    self.hist[0].0,
                    self.hist[1].0,
                    self.hist[2].0,
                    self.hist[3].0,
                    self.frac,
                );
                let right = catmull_rom(
                    self.hist[0].1,
                    self.hist[1].1,
                    self.hist[2].1,
                    self.hist[3].1,
                    self.frac,
                );
                self.accum.push(f64_to_i16(left));
                self.accum.push(f64_to_i16(right));
                self.frac += self.ratio;

                if self.accum.len() >= samples_per_packet {
                    let mut bytes = Vec::with_capacity(samples_per_packet * 2);
                    for s in self.accum.drain(..samples_per_packet) {
                        bytes.extend_from_slice(&s.to_le_bytes());
                    }
                    on_frame(bytes);
                }
            }
            self.frac -= 1.0;
        }
    }
}

#[inline]
fn sanitize_f32(sample: f32) -> f32 {
    if sample.is_finite() { sample } else { 0.0 }
}

#[inline]
fn catmull_rom(p0: f32, p1: f32, p2: f32, p3: f32, t: f64) -> f64 {
    let p0 = f64::from(p0);
    let p1 = f64::from(p1);
    let p2 = f64::from(p2);
    let p3 = f64::from(p3);
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

#[inline]
fn f64_to_i16(sample: f64) -> i16 {
    if !sample.is_finite() {
        return 0;
    }
    (sample.clamp(-1.0, 1.0) * 32_767.0).round() as i16
}

/// Build the deduplicated list of process IDs to exclude from a global macOS `CoreAudio`
/// Process Tap, always placing `own_pid` first (when non-zero) and ignoring `0`.
#[must_use]
pub fn collect_excluded_pids(own_pid: u32, extra_pids: &[u32]) -> Vec<u32> {
    let mut pids = Vec::with_capacity(1 + extra_pids.len());
    if own_pid != 0 {
        pids.push(own_pid);
    }
    for &pid in extra_pids {
        if pid != 0 && !pids.contains(&pid) {
            pids.push(pid);
        }
    }
    pids
}

/// Live macOS 14.2+ `CoreAudio` Process Tap system-audio capture streaming interleaved stereo
/// `S16LE` frames (e.g. 5 ms at 48 kHz = 960 bytes per packet).
#[cfg(all(target_os = "macos", feature = "tokio-io"))]
pub struct MacOsSystemAudioCapture {
    _tap: ffi::TapResources,
    rx: tokio::sync::mpsc::Receiver<Vec<u8>>,
    target_name: String,
    source_sample_rate_hz: u32,
}

#[cfg(all(target_os = "macos", feature = "tokio-io"))]
impl std::fmt::Debug for MacOsSystemAudioCapture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MacOsSystemAudioCapture")
            .field("target_name", &self.target_name)
            .field("source_sample_rate_hz", &self.source_sample_rate_hz)
            .finish_non_exhaustive()
    }
}

#[cfg(all(target_os = "macos", feature = "tokio-io"))]
impl MacOsSystemAudioCapture {
    /// Start capturing macOS system audio via a private `CoreAudio` Process Tap and aggregate
    /// device.
    ///
    /// - `target`: `None`, `"default"`, `"system"`, or `"all"` captures all system audio while
    ///   excluding `io-fabric`'s own `PID` (when registered with `CoreAudio`) to avoid feedback
    ///   loops. Any other string is matched against active `CoreAudio` process objects by numeric
    ///   `PID` or case-insensitive bundle-ID substring.
    /// - `target_rate_hz`: output sample rate (typically `48_000`).
    /// - `frame_samples`: frames per emitted stereo `S16LE` packet (typically `240` for 5 ms).
    pub fn start(
        target: Option<&str>,
        target_rate_hz: u32,
        frame_samples: usize,
    ) -> Result<Self, crate::AudioError> {
        Self::start_excluding_pids(target, target_rate_hz, frame_samples, &[])
    }

    /// Start capturing macOS system audio while excluding both the current process PID and any
    /// caller-supplied `excluded_pids` (for example co-resident `Somewhere` / `plugged-in-agent`
    /// playback PIDs) when `target` selects global system audio.
    pub fn start_excluding_pids(
        target: Option<&str>,
        target_rate_hz: u32,
        frame_samples: usize,
        excluded_pids: &[u32],
    ) -> Result<Self, crate::AudioError> {
        let (tx, rx) = tokio::sync::mpsc::channel::<Vec<u8>>(64);
        let started = ffi::start_tap(target, target_rate_hz, frame_samples, excluded_pids, tx)?;
        Ok(Self {
            _tap: started.resources,
            rx,
            target_name: started.target_name,
            source_sample_rate_hz: started.source_sample_rate_hz,
        })
    }

    /// Human-readable description of the active capture target.
    #[must_use]
    pub fn target_name(&self) -> &str {
        &self.target_name
    }

    /// Actual sample rate reported by the `CoreAudio` tap / aggregate device.
    #[must_use]
    pub const fn source_sample_rate_hz(&self) -> u32 {
        self.source_sample_rate_hz
    }

    /// Receive the next interleaved stereo `S16LE` packet (`frame_samples * 2 * 2` bytes).
    pub async fn recv_frame(&mut self) -> Option<Vec<u8>> {
        self.rx.recv().await
    }
}

/// Isolated `CoreAudio` Process Tap FFI bindings (macOS 14.2+).
///
/// Every `unsafe` call in `io-fabric-audio` lives exclusively inside this submodule.
#[cfg(all(target_os = "macos", feature = "tokio-io"))]
#[allow(unsafe_code)]
mod ffi {
    use super::{
        StereoBufferView, StereoCaptureResampler, collect_excluded_pids,
        resolve_tap_source_sample_rate_hz,
    };
    use crate::AudioError;
    use objc2::AnyThread;
    use objc2::rc::Retained;
    use objc2_core_audio::{
        AudioDeviceCreateIOProcID, AudioDeviceDestroyIOProcID, AudioDeviceIOProcID,
        AudioDeviceStart, AudioDeviceStop, AudioHardwareCreateAggregateDevice,
        AudioHardwareCreateProcessTap, AudioHardwareDestroyAggregateDevice,
        AudioHardwareDestroyProcessTap, AudioObjectGetPropertyData, AudioObjectGetPropertyDataSize,
        AudioObjectID, AudioObjectPropertyAddress, CATapDescription, CATapMuteBehavior,
        kAudioAggregateDeviceIsPrivateKey, kAudioAggregateDeviceMainSubDeviceKey,
        kAudioAggregateDeviceNameKey, kAudioAggregateDeviceSubDeviceListKey,
        kAudioAggregateDeviceTapAutoStartKey, kAudioAggregateDeviceTapListKey,
        kAudioAggregateDeviceUIDKey, kAudioDevicePropertyDeviceUID,
        kAudioDevicePropertyNominalSampleRate, kAudioHardwareNoError,
        kAudioHardwareNotRunningError, kAudioHardwarePropertyDefaultOutputDevice,
        kAudioHardwarePropertyProcessObjectList, kAudioHardwarePropertyTranslatePIDToProcessObject,
        kAudioHardwareUnsupportedOperationError, kAudioObjectPropertyElementMain,
        kAudioObjectPropertyScopeGlobal, kAudioObjectSystemObject, kAudioObjectUnknown,
        kAudioProcessPropertyBundleID, kAudioProcessPropertyPID, kAudioSubDeviceUIDKey,
        kAudioSubTapDriftCompensationKey, kAudioSubTapUIDKey, kAudioTapPropertyFormat,
        kAudioTapPropertyUID,
    };
    use objc2_core_audio_types::{
        AudioBuffer, AudioBufferList, AudioStreamBasicDescription, AudioTimeStamp,
        kAudioFormatFlagIsFloat, kAudioFormatLinearPCM,
    };
    use objc2_core_foundation::{CFArray, CFBoolean, CFDictionary, CFRetained, CFString, CFType};
    use objc2_foundation::{NSArray, NSNumber, NSString, NSUUID};
    use std::ffi::{CStr, c_void};
    use std::mem::size_of;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::ptr::{self, NonNull};
    use tokio::sync::mpsc;

    /// State owned by the `IOProc` callback while registered with `CoreAudio`.
    ///
    /// Freed strictly *after* `AudioDeviceDestroyIOProcID` returns inside [`TapResources::drop`],
    /// guaranteeing no concurrent or dangling access from the real-time audio thread.
    struct CallbackState {
        resampler: StereoCaptureResampler,
        tx: mpsc::Sender<Vec<u8>>,
    }

    pub(super) struct StartedTap {
        pub(super) resources: TapResources,
        pub(super) target_name: String,
        pub(super) source_sample_rate_hz: u32,
    }

    /// RAII handle owning every `CoreAudio` object created for a system-audio tap.
    ///
    /// Drops resources in exact reverse creation order:
    /// `AudioDeviceStop` -> `AudioDeviceDestroyIOProcID` -> free `CallbackState` ->
    /// `AudioHardwareDestroyAggregateDevice` -> `AudioHardwareDestroyProcessTap`.
    pub(super) struct TapResources {
        tap_id: AudioObjectID,
        aggregate_device_id: AudioObjectID,
        io_proc_id: AudioDeviceIOProcID,
        io_started: bool,
        callback_state: *mut CallbackState,
    }

    // SAFETY: `TapResources` has unique ownership of the `CoreAudio` object IDs and
    // `callback_state`. All HAL lifecycle calls (`AudioDeviceStop`,
    // `AudioDeviceDestroyIOProcID`, `AudioHardwareDestroyAggregateDevice`,
    // `AudioHardwareDestroyProcessTap`) are thread-safe, and `callback_state` is only
    // dereferenced by the single registered `IOProc` until `AudioDeviceDestroyIOProcID`
    // completes in `Drop`.
    unsafe impl Send for TapResources {}

    impl Default for TapResources {
        fn default() -> Self {
            Self {
                tap_id: kAudioObjectUnknown,
                aggregate_device_id: kAudioObjectUnknown,
                io_proc_id: None,
                io_started: false,
                callback_state: ptr::null_mut(),
            }
        }
    }

    impl Drop for TapResources {
        fn drop(&mut self) {
            if self.io_started && self.aggregate_device_id != kAudioObjectUnknown {
                // SAFETY: `aggregate_device_id` and `io_proc_id` are valid registered handles.
                let status = unsafe { AudioDeviceStop(self.aggregate_device_id, self.io_proc_id) };
                if status != kAudioHardwareNoError {
                    eprintln!(
                        "macOS CoreAudio Process Tap cleanup warning: AudioDeviceStop failed ({})",
                        format_os_status(status)
                    );
                }
                self.io_started = false;
            }

            if self.io_proc_id.is_some() && self.aggregate_device_id != kAudioObjectUnknown {
                // SAFETY: `io_proc_id` was created on `aggregate_device_id` and stopped above.
                // Once `AudioDeviceDestroyIOProcID` returns, CoreAudio will never invoke the
                // callback again and any in-flight invocation has completed.
                let status = unsafe {
                    AudioDeviceDestroyIOProcID(self.aggregate_device_id, self.io_proc_id)
                };
                if status != kAudioHardwareNoError {
                    eprintln!(
                        "macOS CoreAudio Process Tap cleanup warning: AudioDeviceDestroyIOProcID failed ({})",
                        format_os_status(status)
                    );
                }
                self.io_proc_id = None;
            }

            if !self.callback_state.is_null() {
                // SAFETY: `callback_state` came from `Box::into_raw` in `start_tap`, and the
                // `IOProc` referencing it has already been destroyed above (or never started).
                let _ = unsafe { Box::from_raw(self.callback_state) };
                self.callback_state = ptr::null_mut();
            }

            if self.aggregate_device_id != kAudioObjectUnknown {
                // SAFETY: `aggregate_device_id` was created by `AudioHardwareCreateAggregateDevice`
                // and all IOProcs on it have been destroyed.
                let status =
                    unsafe { AudioHardwareDestroyAggregateDevice(self.aggregate_device_id) };
                if status != kAudioHardwareNoError {
                    eprintln!(
                        "macOS CoreAudio Process Tap cleanup warning: AudioHardwareDestroyAggregateDevice failed ({})",
                        format_os_status(status)
                    );
                }
                self.aggregate_device_id = kAudioObjectUnknown;
            }

            if self.tap_id != kAudioObjectUnknown {
                // SAFETY: `tap_id` was created by `AudioHardwareCreateProcessTap` and the
                // aggregate device referencing it has already been destroyed.
                let status = unsafe { AudioHardwareDestroyProcessTap(self.tap_id) };
                if status != kAudioHardwareNoError {
                    eprintln!(
                        "macOS CoreAudio Process Tap cleanup warning: AudioHardwareDestroyProcessTap failed ({})",
                        format_os_status(status)
                    );
                }
                self.tap_id = kAudioObjectUnknown;
            }
        }
    }

    pub(super) fn start_tap(
        target: Option<&str>,
        target_rate_hz: u32,
        frame_samples: usize,
        excluded_pids: &[u32],
        tx: mpsc::Sender<Vec<u8>>,
    ) -> Result<StartedTap, AudioError> {
        let mut resources = TapResources::default();
        let (tap_desc, target_name) = build_tap_description(target, excluded_pids)?;

        let mut tap_id: AudioObjectID = kAudioObjectUnknown;
        // SAFETY: `tap_desc` is a valid initialized `CATapDescription` reference and
        // `tap_id` is a valid writable pointer to an `AudioObjectID`.
        let status = unsafe { AudioHardwareCreateProcessTap(Some(&tap_desc), &raw mut tap_id) };
        check_status(status, "AudioHardwareCreateProcessTap")?;
        if tap_id == kAudioObjectUnknown {
            return Err(AudioError::Backend(
                "AudioHardwareCreateProcessTap returned kAudioObjectUnknown (check macOS 14.2+ and System Audio Capture permission)".to_owned(),
            ));
        }
        resources.tap_id = tap_id;

        let tap_device_uid =
            get_cf_string_property(tap_id, kAudioTapPropertyUID, "kAudioTapPropertyUID")?;
        let default_out_uid = get_default_output_device_uid().ok();
        let agg_dict = build_aggregate_device_dict(&tap_device_uid, default_out_uid.as_deref())?;

        let mut agg_id: AudioObjectID = kAudioObjectUnknown;
        // SAFETY: `agg_dict` contains valid CoreFoundation key/value types matching the
        // `kAudioAggregateDevice*` schema, and `agg_id` is a valid non-null out pointer.
        let status = unsafe {
            AudioHardwareCreateAggregateDevice(agg_dict.as_opaque(), NonNull::from(&mut agg_id))
        };
        check_status(status, "AudioHardwareCreateAggregateDevice")?;
        if agg_id == kAudioObjectUnknown {
            return Err(AudioError::Backend(
                "AudioHardwareCreateAggregateDevice returned kAudioObjectUnknown".to_owned(),
            ));
        }
        resources.aggregate_device_id = agg_id;

        let tap_asbd = get_tap_format(tap_id)?;
        if tap_asbd.mFormatID != kAudioFormatLinearPCM
            || (tap_asbd.mFormatFlags & kAudioFormatFlagIsFloat) == 0
            || tap_asbd.mBitsPerChannel != 32
        {
            return Err(AudioError::Backend(format!(
                "unsupported CoreAudio tap format (id=0x{:08x}, flags=0x{:08x}, bits={})",
                tap_asbd.mFormatID, tap_asbd.mFormatFlags, tap_asbd.mBitsPerChannel
            )));
        }

        let source_sample_rate_hz = resolve_tap_source_sample_rate_hz(
            get_device_sample_rate(agg_id).ok(),
            tap_asbd.mSampleRate,
            target_rate_hz,
        );

        let state = Box::new(CallbackState {
            resampler: StereoCaptureResampler::new(
                source_sample_rate_hz,
                target_rate_hz,
                frame_samples,
            ),
            tx,
        });
        let state_ptr = Box::into_raw(state);
        resources.callback_state = state_ptr;

        let mut io_proc_id: AudioDeviceIOProcID = None;
        // SAFETY: `tap_io_proc` matches `AudioDeviceIOProc`, `state_ptr` remains valid until
        // `AudioDeviceDestroyIOProcID` completes in `TapResources::drop`, and `io_proc_id` is
        // a valid non-null out pointer.
        let status = unsafe {
            AudioDeviceCreateIOProcID(
                agg_id,
                Some(tap_io_proc),
                state_ptr.cast::<c_void>(),
                NonNull::from(&mut io_proc_id),
            )
        };
        check_status(status, "AudioDeviceCreateIOProcID")?;
        if io_proc_id.is_none() {
            return Err(AudioError::Backend(
                "AudioDeviceCreateIOProcID returned null IOProcID".to_owned(),
            ));
        }
        resources.io_proc_id = io_proc_id;

        // SAFETY: `agg_id` and `io_proc_id` are valid registered handles.
        let status = unsafe { AudioDeviceStart(agg_id, io_proc_id) };
        check_status(status, "AudioDeviceStart")?;
        resources.io_started = true;

        Ok(StartedTap {
            resources,
            target_name,
            source_sample_rate_hz,
        })
    }

    fn build_tap_description(
        target: Option<&str>,
        excluded_pids: &[u32],
    ) -> Result<(Retained<CATapDescription>, String), AudioError> {
        let normalized = target.map(str::trim).filter(|s| !s.is_empty());
        let is_global = normalized.is_none_or(|t| {
            t.eq_ignore_ascii_case("default")
                || t.eq_ignore_ascii_case("system")
                || t.eq_ignore_ascii_case("all")
        });

        let (desc, label) = if is_global {
            let own_pid = std::process::id();
            let pids = collect_excluded_pids(own_pid, excluded_pids);
            let mut process_objects = Vec::with_capacity(pids.len());
            let mut own_obj: Option<AudioObjectID> = None;
            for pid in pids {
                match translate_pid_to_process_object(pid) {
                    Ok(obj_id) => {
                        if pid == own_pid {
                            own_obj = Some(obj_id);
                        }
                        if !process_objects.contains(&obj_id) {
                            process_objects.push(obj_id);
                        }
                    }
                    Err(_) if pid != own_pid => {
                        eprintln!(
                            "macOS CoreAudio Process Tap: excluded PID {pid} is not registered with CoreAudio yet; skipping"
                        );
                    }
                    Err(_) => {}
                }
            }
            let excluded: Vec<Retained<NSNumber>> = process_objects
                .iter()
                .map(|&id| NSNumber::new_u32(id))
                .collect();
            let excluded_arr = NSArray::from_retained_slice(&excluded);
            // SAFETY: `CATapDescription::alloc()` returns a freshly allocated instance and
            // `excluded_arr` contains valid `NSNumber` wrapping `AudioObjectID` values.
            let desc = unsafe {
                CATapDescription::initStereoGlobalTapButExcludeProcesses(
                    CATapDescription::alloc(),
                    &excluded_arr,
                )
            };
            let label = match process_objects.len() {
                0 => "system-global".to_owned(),
                1 if own_obj.is_some() => "system-global (excluding self PID)".to_owned(),
                n => format!("system-global (excluding {n} process(es))"),
            };
            (desc, label)
        } else {
            let needle = normalized.unwrap_or("default");
            let matched = find_process_objects(needle)?;
            if matched.is_empty() {
                return Err(AudioError::Backend(format!(
                    "no active CoreAudio process matched target {needle:?} (use \"default\" or \"system\" for global capture)"
                )));
            }
            let nums: Vec<Retained<NSNumber>> =
                matched.iter().map(|&id| NSNumber::new_u32(id)).collect();
            let arr = NSArray::from_retained_slice(&nums);
            // SAFETY: `CATapDescription::alloc()` returns a freshly allocated instance and
            // `arr` contains valid `NSNumber` wrapping `AudioObjectID` values.
            let desc = unsafe {
                CATapDescription::initStereoMixdownOfProcesses(CATapDescription::alloc(), &arr)
            };
            (
                desc,
                format!("process:{needle} ({} object(s))", matched.len()),
            )
        };

        let name = NSString::from_str("io-fabric system audio tap");
        let uuid = NSUUID::UUID();
        // SAFETY: `desc` is a live initialized `CATapDescription` whose setters accept valid
        // Foundation objects and enum values.
        unsafe {
            desc.setName(&name);
            desc.setUUID(&uuid);
            desc.setMuteBehavior(CATapMuteBehavior::Unmuted);
            desc.setPrivate(true);
        }

        Ok((desc, label))
    }

    fn build_aggregate_device_dict(
        tap_uid: &CFString,
        default_output_uid: Option<&CFString>,
    ) -> Result<CFRetained<CFDictionary<CFString, CFType>>, AudioError> {
        let sub_tap_uid_key = cf_static_key(kAudioSubTapUIDKey)?;
        let sub_tap_drift_key = cf_static_key(kAudioSubTapDriftCompensationKey)?;
        let drift_true = CFBoolean::new(true);
        let sub_tap_dict = CFDictionary::<CFString, CFType>::from_slices(
            &[&sub_tap_uid_key, &sub_tap_drift_key],
            &[as_cf(tap_uid), as_cf(drift_true)],
        );
        let tap_list = CFArray::<CFType>::from_objects(&[as_cf(&sub_tap_dict)]);

        let uid_key = cf_static_key(kAudioAggregateDeviceUIDKey)?;
        let name_key = cf_static_key(kAudioAggregateDeviceNameKey)?;
        let private_key = cf_static_key(kAudioAggregateDeviceIsPrivateKey)?;
        let auto_start_key = cf_static_key(kAudioAggregateDeviceTapAutoStartKey)?;
        let tap_list_key = cf_static_key(kAudioAggregateDeviceTapListKey)?;
        let main_sub_key = cf_static_key(kAudioAggregateDeviceMainSubDeviceKey)?;
        let sub_list_key = cf_static_key(kAudioAggregateDeviceSubDeviceListKey)?;
        let sub_dev_uid_key = cf_static_key(kAudioSubDeviceUIDKey)?;

        let unique_id = NSUUID::UUID().UUIDString();
        let agg_uid = CFString::from_str(&format!("io-fabric-sys-tap-{unique_id}"));
        let agg_name = CFString::from_static_str("io-fabric-system-audio-tap");
        let is_private = CFBoolean::new(true);
        let auto_start = CFBoolean::new(true);

        if let Some(out_uid) = default_output_uid {
            let sub_dev_dict = CFDictionary::<CFString, CFType>::from_slices(
                &[&sub_dev_uid_key],
                &[as_cf(out_uid)],
            );
            let sub_dev_list = CFArray::<CFType>::from_objects(&[as_cf(&sub_dev_dict)]);
            Ok(CFDictionary::<CFString, CFType>::from_slices(
                &[
                    &uid_key,
                    &name_key,
                    &private_key,
                    &auto_start_key,
                    &main_sub_key,
                    &sub_list_key,
                    &tap_list_key,
                ],
                &[
                    as_cf(&agg_uid),
                    as_cf(&agg_name),
                    as_cf(is_private),
                    as_cf(auto_start),
                    as_cf(out_uid),
                    as_cf(&sub_dev_list),
                    as_cf(&tap_list),
                ],
            ))
        } else {
            Ok(CFDictionary::<CFString, CFType>::from_slices(
                &[
                    &uid_key,
                    &name_key,
                    &private_key,
                    &auto_start_key,
                    &tap_list_key,
                ],
                &[
                    as_cf(&agg_uid),
                    as_cf(&agg_name),
                    as_cf(is_private),
                    as_cf(auto_start),
                    as_cf(&tap_list),
                ],
            ))
        }
    }

    fn as_cf(value: &CFType) -> &CFType {
        value
    }

    fn cf_static_key(key: &'static CStr) -> Result<CFRetained<CFString>, AudioError> {
        let s = key
            .to_str()
            .map_err(|e| AudioError::Backend(format!("invalid CoreAudio key string: {e}")))?;
        Ok(CFString::from_static_str(s))
    }

    fn system_object() -> AudioObjectID {
        kAudioObjectSystemObject as AudioObjectID
    }

    fn global_addr(selector: u32) -> AudioObjectPropertyAddress {
        AudioObjectPropertyAddress {
            mSelector: selector,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain,
        }
    }

    fn get_default_output_device_uid() -> Result<CFRetained<CFString>, AudioError> {
        let addr = global_addr(kAudioHardwarePropertyDefaultOutputDevice);
        let mut device_id: AudioObjectID = kAudioObjectUnknown;
        let mut size = size_of::<AudioObjectID>() as u32;
        // SAFETY: `addr`, `size`, and `device_id` point to properly aligned stack storage.
        let status = unsafe {
            AudioObjectGetPropertyData(
                system_object(),
                NonNull::from(&addr),
                0,
                ptr::null(),
                NonNull::from(&mut size),
                NonNull::from(&mut device_id).cast::<c_void>(),
            )
        };
        check_status(status, "kAudioHardwarePropertyDefaultOutputDevice")?;
        if device_id == kAudioObjectUnknown {
            return Err(AudioError::Backend(
                "no default CoreAudio output device available".to_owned(),
            ));
        }
        get_cf_string_property(
            device_id,
            kAudioDevicePropertyDeviceUID,
            "kAudioDevicePropertyDeviceUID",
        )
    }

    fn get_cf_string_property(
        object_id: AudioObjectID,
        selector: u32,
        label: &str,
    ) -> Result<CFRetained<CFString>, AudioError> {
        let addr = global_addr(selector);
        let mut raw_str: *const CFString = ptr::null();
        let mut size = size_of::<*const CFString>() as u32;
        // SAFETY: `addr`, `size`, and `raw_str` are valid stack locations for a `CFStringRef`
        // output property. CoreAudio transfers ownership of the returned `CFStringRef` to us.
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
        check_status(status, label)?;
        let non_null = NonNull::new(raw_str.cast_mut())
            .ok_or_else(|| AudioError::Backend(format!("{label} returned null CFString")))?;
        // SAFETY: CoreAudio GetPropertyData returns a +1 retained `CFStringRef` (Copy rule).
        Ok(unsafe { CFRetained::from_raw(non_null) })
    }

    fn get_tap_format(tap_id: AudioObjectID) -> Result<AudioStreamBasicDescription, AudioError> {
        let addr = global_addr(kAudioTapPropertyFormat);
        let mut asbd = AudioStreamBasicDescription {
            mSampleRate: 0.0,
            mFormatID: 0,
            mFormatFlags: 0,
            mBytesPerPacket: 0,
            mFramesPerPacket: 0,
            mBytesPerFrame: 0,
            mChannelsPerFrame: 0,
            mBitsPerChannel: 0,
            mReserved: 0,
        };
        let mut size = size_of::<AudioStreamBasicDescription>() as u32;
        // SAFETY: `addr`, `size`, and `asbd` point to valid initialized stack storage.
        let status = unsafe {
            AudioObjectGetPropertyData(
                tap_id,
                NonNull::from(&addr),
                0,
                ptr::null(),
                NonNull::from(&mut size),
                NonNull::from(&mut asbd).cast::<c_void>(),
            )
        };
        check_status(status, "kAudioTapPropertyFormat")?;
        Ok(asbd)
    }

    fn get_device_sample_rate(device_id: AudioObjectID) -> Result<u32, AudioError> {
        let addr = global_addr(kAudioDevicePropertyNominalSampleRate);
        let mut rate: f64 = 0.0;
        let mut size = size_of::<f64>() as u32;
        // SAFETY: `addr`, `size`, and `rate` point to valid initialized stack storage.
        let status = unsafe {
            AudioObjectGetPropertyData(
                device_id,
                NonNull::from(&addr),
                0,
                ptr::null(),
                NonNull::from(&mut size),
                NonNull::from(&mut rate).cast::<c_void>(),
            )
        };
        check_status(status, "kAudioDevicePropertyNominalSampleRate")?;
        if rate.is_finite() && rate >= 8_000.0 {
            Ok(rate.round() as u32)
        } else {
            Err(AudioError::Backend(format!(
                "invalid CoreAudio nominal sample rate: {rate}"
            )))
        }
    }

    fn translate_pid_to_process_object(pid: u32) -> Result<AudioObjectID, AudioError> {
        let pid_i32 = i32::try_from(pid)
            .map_err(|_| AudioError::Backend(format!("PID {pid} exceeds i32 range")))?;
        let addr = global_addr(kAudioHardwarePropertyTranslatePIDToProcessObject);
        let mut proc_obj: AudioObjectID = kAudioObjectUnknown;
        let mut size = size_of::<AudioObjectID>() as u32;
        // SAFETY: `pid_i32` matches macOS `pid_t` (`i32`) layout; `addr`, `size`, and
        // `proc_obj` are valid stack locations.
        let status = unsafe {
            AudioObjectGetPropertyData(
                system_object(),
                NonNull::from(&addr),
                size_of::<i32>() as u32,
                (&raw const pid_i32).cast::<c_void>(),
                NonNull::from(&mut size),
                NonNull::from(&mut proc_obj).cast::<c_void>(),
            )
        };
        check_status(status, "kAudioHardwarePropertyTranslatePIDToProcessObject")?;
        if proc_obj == kAudioObjectUnknown {
            return Err(AudioError::Backend(format!(
                "PID {pid} has no CoreAudio process object"
            )));
        }
        Ok(proc_obj)
    }

    fn find_process_objects(needle: &str) -> Result<Vec<AudioObjectID>, AudioError> {
        if let Ok(pid) = needle.parse::<u32>() {
            return Ok(vec![translate_pid_to_process_object(pid)?]);
        }
        let lower = needle.to_ascii_lowercase();
        let addr = global_addr(kAudioHardwarePropertyProcessObjectList);
        let mut size: u32 = 0;
        // SAFETY: `addr` and `size` point to valid stack storage.
        let status = unsafe {
            AudioObjectGetPropertyDataSize(
                system_object(),
                NonNull::from(&addr),
                0,
                ptr::null(),
                NonNull::from(&mut size),
            )
        };
        check_status(status, "kAudioHardwarePropertyProcessObjectList (size)")?;
        let count = (size as usize) / size_of::<AudioObjectID>();
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut objects = vec![kAudioObjectUnknown; count];
        let mut actual_size = (count * size_of::<AudioObjectID>()) as u32;
        // SAFETY: `objects` holds `count` writable `AudioObjectID` slots matching `actual_size`.
        let status = unsafe {
            AudioObjectGetPropertyData(
                system_object(),
                NonNull::from(&addr),
                0,
                ptr::null(),
                NonNull::from(&mut actual_size),
                NonNull::new(objects.as_mut_ptr().cast::<c_void>())
                    .expect("non-empty Vec has non-null pointer"),
            )
        };
        check_status(status, "kAudioHardwarePropertyProcessObjectList")?;
        let returned = (actual_size as usize) / size_of::<AudioObjectID>();
        objects.truncate(returned);

        let mut matched = Vec::new();
        for obj in objects {
            if obj == kAudioObjectUnknown {
                continue;
            }
            if let Ok(bundle_id) = get_cf_string_property(
                obj,
                kAudioProcessPropertyBundleID,
                "kAudioProcessPropertyBundleID",
            ) && bundle_id.to_string().to_ascii_lowercase().contains(&lower)
            {
                matched.push(obj);
                continue;
            }
            let pid_addr = global_addr(kAudioProcessPropertyPID);
            let mut pid: i32 = 0;
            let mut pid_size = size_of::<i32>() as u32;
            // SAFETY: `pid_addr`, `pid_size`, and `pid` point to valid stack storage.
            let st = unsafe {
                AudioObjectGetPropertyData(
                    obj,
                    NonNull::from(&pid_addr),
                    0,
                    ptr::null(),
                    NonNull::from(&mut pid_size),
                    NonNull::from(&mut pid).cast::<c_void>(),
                )
            };
            if st == kAudioHardwareNoError && pid.to_string() == needle {
                matched.push(obj);
            }
        }
        Ok(matched)
    }

    fn buffer_as_f32_slice(buf: &AudioBuffer) -> Option<&[f32]> {
        if buf.mData.is_null() || buf.mDataByteSize == 0 {
            return None;
        }
        let sample_len = (buf.mDataByteSize as usize) / size_of::<f32>();
        if sample_len == 0 {
            return None;
        }
        let ptr = buf.mData.cast::<f32>();
        if !ptr.is_aligned() {
            return None;
        }
        // SAFETY: `start_tap` verified the tap format is 32-bit float Linear PCM, `mData` is
        // non-null and aligned for `f32`, and `sample_len * size_of::<f32>() <= mDataByteSize`.
        Some(unsafe { std::slice::from_raw_parts(ptr, sample_len) })
    }

    unsafe extern "C-unwind" fn tap_io_proc(
        _in_device: AudioObjectID,
        _in_now: NonNull<AudioTimeStamp>,
        in_input_data: NonNull<AudioBufferList>,
        _in_input_time: NonNull<AudioTimeStamp>,
        _out_output_data: NonNull<AudioBufferList>,
        _in_output_time: NonNull<AudioTimeStamp>,
        in_client_data: *mut c_void,
    ) -> i32 {
        if in_client_data.is_null() {
            return kAudioHardwareNoError;
        }
        let _ = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: `in_client_data` is the `Box::into_raw(CallbackState)` pointer passed to
            // `AudioDeviceCreateIOProcID`, kept alive until `AudioDeviceDestroyIOProcID` completes.
            let state = unsafe { &mut *in_client_data.cast::<CallbackState>() };
            // SAFETY: CoreAudio passes a valid read-only `AudioBufferList` for the duration of
            // this callback.
            let input = unsafe { in_input_data.as_ref() };
            let buf_count = input.mNumberBuffers as usize;
            if buf_count == 0 {
                return;
            }
            // SAFETY: `AudioBufferList::mBuffers` is a C flexible array member containing
            // `mNumberBuffers` contiguous `AudioBuffer` entries.
            let buffers = unsafe { std::slice::from_raw_parts(input.mBuffers.as_ptr(), buf_count) };

            let view = if buffers.len() >= 2 {
                let (Some(left), Some(right)) = (
                    buffer_as_f32_slice(&buffers[0]),
                    buffer_as_f32_slice(&buffers[1]),
                ) else {
                    return;
                };
                StereoBufferView::planar(
                    left,
                    buffers[0].mNumberChannels as usize,
                    right,
                    buffers[1].mNumberChannels as usize,
                )
            } else {
                let Some(samples) = buffer_as_f32_slice(&buffers[0]) else {
                    return;
                };
                StereoBufferView::interleaved(samples, buffers[0].mNumberChannels as usize)
            };

            let tx = &state.tx;
            state.resampler.push_view(view, |packet| {
                // Non-blocking send: drop frame cleanly if consumer falls behind.
                let _ = tx.try_send(packet);
            });
        }));
        kAudioHardwareNoError
    }

    fn check_status(status: i32, context: &str) -> Result<(), AudioError> {
        if status == kAudioHardwareNoError {
            return Ok(());
        }
        let hint = if status == kAudioHardwareNotRunningError {
            " (audio hardware not running or System Audio Capture permission denied)"
        } else if status == kAudioHardwareUnsupportedOperationError {
            " (requires macOS 14.2+ for CoreAudio Process Taps)"
        } else {
            ""
        };
        Err(AudioError::Backend(format!(
            "{context} failed: {}{hint}",
            format_os_status(status)
        )))
    }

    fn format_os_status(status: i32) -> String {
        let bytes = status.to_be_bytes();
        if bytes.iter().all(|b| b.is_ascii_graphic() || *b == b' ') {
            let fourcc = std::str::from_utf8(&bytes).unwrap_or("????");
            format!("{status} ('{fourcc}')")
        } else {
            format!("{status} (0x{:08x})", status as u32)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        StereoBufferView, StereoCaptureResampler, collect_excluded_pids,
        resolve_tap_source_sample_rate_hz,
    };
    use std::f32::consts::TAU;

    fn decode_stereo_s16(packets: &[Vec<u8>]) -> Vec<(i16, i16)> {
        let mut out = Vec::new();
        for pkt in packets {
            assert_eq!(pkt.len() % 4, 0);
            for frame in pkt.as_chunks::<4>().0 {
                let left = i16::from_le_bytes([frame[0], frame[1]]);
                let right = i16::from_le_bytes([frame[2], frame[3]]);
                out.push((left, right));
            }
        }
        out
    }

    #[test]
    fn interleaved_stereo_passthrough_preserves_channels_and_packet_size() {
        let mut resampler = StereoCaptureResampler::new(48_000, 48_000, 240);
        let mut input = Vec::with_capacity(480 * 2);
        for _ in 0..480 {
            input.push(0.5);
            input.push(-0.25);
        }
        let mut packets = Vec::new();
        resampler.push_view(StereoBufferView::interleaved(&input, 2), |p| {
            packets.push(p);
        });
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].len(), 240 * 4);
        let frames = decode_stereo_s16(&packets);
        assert!(
            frames
                .iter()
                .all(|&(l, r)| (l - 16_384).abs() <= 1 && (r + 8_192).abs() <= 1)
        );
    }

    #[test]
    fn planar_non_interleaved_stereo_matches_expected_channels() {
        let mut resampler = StereoCaptureResampler::new(48_000, 48_000, 240);
        let left = vec![0.25_f32; 500];
        let right = vec![-0.75_f32; 500];
        let mut packets = Vec::new();
        resampler.push_view(StereoBufferView::planar(&left, 1, &right, 1), |p| {
            packets.push(p);
        });
        assert_eq!(packets.len(), 2);
        let frames = decode_stereo_s16(&packets);
        assert!(
            frames
                .iter()
                .all(|&(l, r)| (l - 8_192).abs() <= 1 && (r + 24_575).abs() <= 1)
        );
    }

    #[test]
    fn mono_duplicates_and_multichannel_uses_first_two_channels() {
        let mut mono_r = StereoCaptureResampler::new(48_000, 48_000, 120);
        let mono = vec![0.4_f32; 250];
        let mut mono_pkts = Vec::new();
        mono_r.push_view(StereoBufferView::interleaved(&mono, 1), |p| {
            mono_pkts.push(p);
        });
        let mono_frames = decode_stereo_s16(&mono_pkts);
        assert!(mono_frames.iter().all(|&(l, r)| l == r && l > 12_000));

        let mut mc_r = StereoCaptureResampler::new(48_000, 48_000, 120);
        let mut mc = Vec::with_capacity(250 * 4);
        for _ in 0..250 {
            mc.extend_from_slice(&[0.2, -0.3, 0.99, -0.99]);
        }
        let mut mc_pkts = Vec::new();
        mc_r.push_view(StereoBufferView::interleaved(&mc, 4), |p| mc_pkts.push(p));
        let mc_frames = decode_stereo_s16(&mc_pkts);
        assert!(
            mc_frames
                .iter()
                .all(|&(l, r)| (l - 6_553).abs() <= 1 && (r + 9_830).abs() <= 1)
        );
    }

    #[test]
    fn continuous_44k1_to_48k_resampling_is_click_free_across_irregular_chunks() {
        let src_rate = 44_100_u32;
        let dst_rate = 48_000_u32;
        let mut resampler = StereoCaptureResampler::new(src_rate, dst_rate, 240);
        let mut packets = Vec::new();
        let chunk_sizes = [1, 3, 7, 13, 256, 512, 127, 512];
        let mut cursor = 0_usize;
        for _ in 0..8 {
            for &chunk in &chunk_sizes {
                let mut left = Vec::with_capacity(chunk);
                let mut right = Vec::with_capacity(chunk);
                for i in 0..chunk {
                    let t = (cursor + i) as f32 / src_rate as f32;
                    left.push(0.5 * (TAU * 440.0 * t).sin());
                    right.push(0.5 * (TAU * 440.0 * t).cos());
                }
                cursor += chunk;
                resampler.push_view(StereoBufferView::planar(&left, 1, &right, 1), |p| {
                    packets.push(p);
                });
            }
        }

        let frames = decode_stereo_s16(&packets);
        let expected_frames =
            ((cursor as f64) * f64::from(dst_rate) / f64::from(src_rate)) as usize;
        assert!(
            frames.len() + 240 >= expected_frames && frames.len() <= expected_frames + 2,
            "emitted {} frames, expected ~{expected_frames}",
            frames.len()
        );
        let max_step_l = frames
            .windows(2)
            .map(|w| (i32::from(w[1].0) - i32::from(w[0].0)).abs())
            .max()
            .unwrap_or(0);
        let max_step_r = frames
            .windows(2)
            .map(|w| (i32::from(w[1].1) - i32::from(w[0].1)).abs())
            .max()
            .unwrap_or(0);
        // 440 Hz sine at 48 kHz with amplitude 0.5 has max sample delta ~943 LSB.
        assert!(max_step_l < 1_500, "left discontinuity: {max_step_l}");
        assert!(max_step_r < 1_500, "right discontinuity: {max_step_r}");
    }

    #[test]
    fn continuous_96k_to_48k_downsampling_is_click_free() {
        let src_rate = 96_000_u32;
        let dst_rate = 48_000_u32;
        let mut resampler = StereoCaptureResampler::new(src_rate, dst_rate, 240);
        let mut packets = Vec::new();
        let mut cursor = 0_usize;
        for _ in 0..10 {
            let chunk = 511_usize;
            let mut interleaved = Vec::with_capacity(chunk * 2);
            for i in 0..chunk {
                let t = (cursor + i) as f32 / src_rate as f32;
                let s = 0.4 * (TAU * 440.0 * t).sin();
                interleaved.push(s);
                interleaved.push(-s);
            }
            cursor += chunk;
            resampler.push_view(StereoBufferView::interleaved(&interleaved, 2), |p| {
                packets.push(p);
            });
        }
        let frames = decode_stereo_s16(&packets);
        assert!(frames.len() >= 2_400);
        let max_step = frames
            .windows(2)
            .map(|w| (i32::from(w[1].0) - i32::from(w[0].0)).abs())
            .max()
            .unwrap_or(0);
        assert!(max_step < 1_500, "downsampling discontinuity: {max_step}");
    }

    #[test]
    fn nan_inf_and_overrange_samples_are_clamped_safely() {
        let mut resampler = StereoCaptureResampler::new(48_000, 48_000, 4);
        let input = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            2.5,
            -3.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let mut packets = Vec::new();
        resampler.push_view(StereoBufferView::interleaved(&input, 2), |p| {
            packets.push(p);
        });
        assert_eq!(packets.len(), 1);
        let frames = decode_stereo_s16(&packets);
        assert_eq!(frames[0], (0, 0));
        assert_eq!(frames[1], (0, 32_767));
        assert_eq!(frames[2], (-32_767, 0));
        assert_eq!(frames[3], (0, 0));
    }

    #[test]
    fn catmull_rom_44k1_to_48k_dual_tone_exceeds_75db_snr() {
        let src_rate = 44_100_u32;
        let dst_rate = 48_000_u32;
        let mut resampler = StereoCaptureResampler::new(src_rate, dst_rate, 240);
        let mut packets = Vec::new();
        let total_src_frames = 22_050_usize; // 0.5 s
        let mut cursor = 0_usize;
        while cursor < total_src_frames {
            let chunk = 197.min(total_src_frames - cursor);
            let mut interleaved = Vec::with_capacity(chunk * 2);
            for i in 0..chunk {
                let t = (cursor + i) as f64 / f64::from(src_rate);
                let s = (0.25 * (f64::from(TAU) * 440.0 * t).sin()
                    + 0.25 * (f64::from(TAU) * 1_000.0 * t).sin()) as f32;
                interleaved.push(s);
                interleaved.push(s);
            }
            cursor += chunk;
            resampler.push_view(StereoBufferView::interleaved(&interleaved, 2), |p| {
                packets.push(p);
            });
        }
        let frames = decode_stereo_s16(&packets);
        assert!(frames.len() >= 20_000);
        // Compare steady-state slice [1000..19000] against ideal 48 kHz dual tone.
        let mut sig_pow = 0.0_f64;
        let mut err_pow = 0.0_f64;
        for (idx, &(l, _)) in frames[1_000..19_000].iter().enumerate() {
            let out_idx = idx + 1_000;
            let t = out_idx as f64 / f64::from(dst_rate);
            let ideal = 0.25 * (f64::from(TAU) * 440.0 * t).sin()
                + 0.25 * (f64::from(TAU) * 1_000.0 * t).sin();
            let got = f64::from(l) / 32_767.0;
            sig_pow += ideal * ideal;
            err_pow += (got - ideal) * (got - ideal);
        }
        let snr_db = 10.0 * (sig_pow / err_pow.max(1e-18)).log10();
        assert!(
            snr_db > 75.0,
            "expected Catmull-Rom 44.1->48 kHz dual-tone SNR > 75 dB, got {snr_db:.2} dB"
        );
    }

    #[test]
    fn resolve_tap_source_sample_rate_prefers_aggregate_device_rate() {
        // Bluetooth A2DP headset running at 44.1 kHz while tap ASBD reports 48 kHz.
        assert_eq!(
            resolve_tap_source_sample_rate_hz(Some(44_100), 48_000.0, 48_000),
            44_100
        );
        // Falls back to tap ASBD when aggregate query fails or returns an invalid low rate.
        assert_eq!(
            resolve_tap_source_sample_rate_hz(None, 48_000.0, 44_100),
            48_000
        );
        assert_eq!(
            resolve_tap_source_sample_rate_hz(Some(0), 96_000.0, 48_000),
            96_000
        );
        // Falls back to target rate when both aggregate and tap rates are unusable.
        assert_eq!(
            resolve_tap_source_sample_rate_hz(None, f64::NAN, 48_000),
            48_000
        );
    }

    #[test]
    fn collect_excluded_pids_deduplicates_skips_zero_and_keeps_self_first() {
        assert_eq!(collect_excluded_pids(42, &[]), vec![42]);
        assert_eq!(
            collect_excluded_pids(42, &[0, 99, 42, 100, 99, 0]),
            vec![42, 99, 100]
        );
        assert_eq!(collect_excluded_pids(0, &[0, 7, 7, 8]), vec![7, 8]);
        assert_eq!(collect_excluded_pids(0, &[]), Vec::<u32>::new());
    }
}
