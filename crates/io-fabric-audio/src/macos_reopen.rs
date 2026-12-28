//! Event-driven `CoreAudio` HAL route listener and exponential reopen backoff for
//! [`crate::macos::MacAudioPlayback`].
//!
//! Pure scheduling and route-change predicates live outside `#[cfg(target_os = "macos")]` so
//! Linux CI exercises them directly; the scoped `#[allow(unsafe_code)]` FFI submodule registers
//! `kAudioHardwarePropertyDevices` and `kAudioHardwarePropertyDefaultOutputDevice` callbacks on
//! macOS.

use std::time::{Duration, Instant};

/// Exponential backoff delays when reopening a disconnected `CoreAudio` output device fails
/// (for example a powered-off Bluetooth headset). Any `kAudioHardwarePropertyDevices` or
/// `kAudioHardwarePropertyDefaultOutputDevice` HAL notification clears the backoff immediately.
const REOPEN_BACKOFF_SCHEDULE: &[Duration] = &[
    Duration::from_millis(500),
    Duration::from_secs(2),
    Duration::from_secs(5),
    Duration::from_secs(15),
    Duration::from_secs(30),
];

/// Low-frequency safety poll while the stream is healthy and `CoreAudio` HAL route listeners are
/// active, eliminating 2 Hz device enumeration when nothing has changed.
const HEALTHY_FALLBACK_POLL_INTERVAL: Duration = Duration::from_secs(30);

/// Decide whether a `CoreAudio` playback stream needs reopening given an explicit stream error
/// flag (`DeviceNotAvailable` / `StreamInvalidated` / `DeviceChanged`), whether the stream
/// follows the macOS system default output, and the active vs current default output name/rate.
#[must_use]
pub fn should_reopen_playback(
    needs_reopen_flag: bool,
    follows_default: bool,
    active_device: &str,
    active_rate_hz: u32,
    current_default_device: Option<&str>,
    current_default_rate_hz: Option<u32>,
) -> bool {
    if needs_reopen_flag {
        return true;
    }
    if !follows_default {
        return false;
    }
    if let Some(cur_dev) = current_default_device
        && cur_dev != active_device
    {
        return true;
    }
    if let Some(cur_rate) = current_default_rate_hz
        && cur_rate > 0
        && cur_rate != active_rate_hz
    {
        return true;
    }
    false
}

/// Pure backoff and poll-gating state for [`crate::macos::MacAudioPlayback::check_and_reopen_if_needed`].
#[cfg(any(test, all(target_os = "macos", feature = "cpal-backend")))]
#[derive(Debug)]
pub(crate) struct ReopenScheduler {
    consecutive_failures: usize,
    next_attempt_at: Option<Instant>,
    last_healthy_poll: Instant,
}

#[cfg(any(test, all(target_os = "macos", feature = "cpal-backend")))]
impl ReopenScheduler {
    pub(crate) fn new(now: Instant) -> Self {
        Self {
            consecutive_failures: 0,
            next_attempt_at: None,
            last_healthy_poll: now,
        }
    }

    /// Cheap non-mutating check used to skip spawning a blocking worker when no probe is due.
    pub(crate) fn is_due(
        &self,
        now: Instant,
        stream_needs_reopen: bool,
        hw_changed: bool,
        listener_active: bool,
    ) -> bool {
        if hw_changed {
            return true;
        }
        if stream_needs_reopen {
            return self.next_attempt_at.is_none_or(|due| now >= due);
        }
        if !listener_active {
            return true;
        }
        now.saturating_duration_since(self.last_healthy_poll) >= HEALTHY_FALLBACK_POLL_INTERVAL
    }

    pub(crate) fn begin_probe(
        &mut self,
        now: Instant,
        stream_needs_reopen: bool,
        hw_changed: bool,
        listener_active: bool,
    ) -> bool {
        if !self.is_due(now, stream_needs_reopen, hw_changed, listener_active) {
            return false;
        }
        if hw_changed {
            self.next_attempt_at = None;
        }
        self.last_healthy_poll = now;
        true
    }

    pub(crate) fn record_success(&mut self, now: Instant) {
        self.consecutive_failures = 0;
        self.next_attempt_at = None;
        self.last_healthy_poll = now;
    }

    pub(crate) fn record_failure(&mut self, now: Instant) -> Duration {
        let idx = self
            .consecutive_failures
            .min(REOPEN_BACKOFF_SCHEDULE.len() - 1);
        let delay = REOPEN_BACKOFF_SCHEDULE[idx];
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        self.next_attempt_at = Some(now + delay);
        delay
    }
}

/// Isolated `CoreAudio` HAL listener guard for device-list and default-output route changes.
#[cfg(all(target_os = "macos", feature = "cpal-backend"))]
#[allow(unsafe_code)]
pub(crate) mod hal_listener {
    use objc2_core_audio::{
        AudioObjectAddPropertyListener, AudioObjectID, AudioObjectPropertyAddress,
        AudioObjectRemovePropertyListener, kAudioHardwareNoError,
        kAudioHardwarePropertyDefaultOutputDevice, kAudioHardwarePropertyDevices,
        kAudioObjectPropertyElementMain, kAudioObjectPropertyScopeGlobal, kAudioObjectSystemObject,
    };
    use std::ffi::c_void;
    use std::ptr::NonNull;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn system_object() -> AudioObjectID {
        kAudioObjectSystemObject as AudioObjectID
    }

    fn prop_addr(selector: u32) -> AudioObjectPropertyAddress {
        AudioObjectPropertyAddress {
            mSelector: selector,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain,
        }
    }

    unsafe extern "C-unwind" fn audio_route_change_callback(
        _object_id: AudioObjectID,
        _num_addresses: u32,
        _addresses: NonNull<AudioObjectPropertyAddress>,
        client_data: *mut c_void,
    ) -> i32 {
        if !client_data.is_null() {
            // SAFETY: `client_data` was produced by `Arc::into_raw` on an `Arc<AtomicBool>`
            // owned by `AudioRouteChangeListener`, which removes this listener synchronously in
            // `Drop` before calling `Arc::from_raw`.
            let flag = unsafe { &*(client_data.cast::<AtomicBool>()) };
            flag.store(true, Ordering::Release);
        }
        kAudioHardwareNoError
    }

    /// RAII guard for `CoreAudio` HAL `kAudioHardwarePropertyDevices` and
    /// `kAudioHardwarePropertyDefaultOutputDevice` notifications.
    pub(crate) struct AudioRouteChangeListener {
        raw_ctx: *const AtomicBool,
        registered_devices: bool,
        registered_default_out: bool,
    }

    // SAFETY: `raw_ctx` points to an `Arc<AtomicBool>` (`Send + Sync`) and CoreAudio's
    // `AudioObjectRemovePropertyListener` is thread-safe.
    unsafe impl Send for AudioRouteChangeListener {}
    unsafe impl Sync for AudioRouteChangeListener {}

    impl AudioRouteChangeListener {
        pub(crate) fn register(flag: Arc<AtomicBool>) -> Self {
            let raw_ctx = Arc::into_raw(flag);
            let ctx_ptr = raw_ctx.cast_mut().cast::<c_void>();
            let dev_addr = prop_addr(kAudioHardwarePropertyDevices);
            let out_addr = prop_addr(kAudioHardwarePropertyDefaultOutputDevice);
            // SAFETY: `dev_addr` and `out_addr` are valid property addresses, the callback is
            // real-time safe (single atomic store), and `ctx_ptr` remains valid until `Drop`
            // unregisters both listeners.
            let registered_devices = unsafe {
                AudioObjectAddPropertyListener(
                    system_object(),
                    NonNull::from(&dev_addr),
                    Some(audio_route_change_callback),
                    ctx_ptr,
                ) == kAudioHardwareNoError
            };
            let registered_default_out = unsafe {
                AudioObjectAddPropertyListener(
                    system_object(),
                    NonNull::from(&out_addr),
                    Some(audio_route_change_callback),
                    ctx_ptr,
                ) == kAudioHardwareNoError
            };
            Self {
                raw_ctx,
                registered_devices,
                registered_default_out,
            }
        }

        pub(crate) fn is_active(&self) -> bool {
            self.registered_devices || self.registered_default_out
        }
    }

    impl Drop for AudioRouteChangeListener {
        fn drop(&mut self) {
            let ctx_ptr = self.raw_ctx.cast_mut().cast::<c_void>();
            if self.registered_devices {
                let addr = prop_addr(kAudioHardwarePropertyDevices);
                // SAFETY: Matches the exact address, callback, and client data passed to
                // `AudioObjectAddPropertyListener`. CoreAudio synchronizes removal before return.
                unsafe {
                    let _ = AudioObjectRemovePropertyListener(
                        system_object(),
                        NonNull::from(&addr),
                        Some(audio_route_change_callback),
                        ctx_ptr,
                    );
                }
            }
            if self.registered_default_out {
                let addr = prop_addr(kAudioHardwarePropertyDefaultOutputDevice);
                // SAFETY: Matches the exact address, callback, and client data passed to
                // `AudioObjectAddPropertyListener`.
                unsafe {
                    let _ = AudioObjectRemovePropertyListener(
                        system_object(),
                        NonNull::from(&addr),
                        Some(audio_route_change_callback),
                        ctx_ptr,
                    );
                }
            }
            // SAFETY: Both listeners have been removed above, so no callback can dereference
            // `raw_ctx` again; reclaim the `Arc` reference created in `register`.
            unsafe {
                drop(Arc::from_raw(self.raw_ctx));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn should_reopen_playback_tracks_errors_default_route_and_rate_changes() {
        assert!(should_reopen_playback(
            true,
            false,
            "WH-1000XM4",
            44_100,
            Some("WH-1000XM4"),
            Some(44_100),
        ));
        assert!(!should_reopen_playback(
            false,
            true,
            "WH-1000XM4",
            44_100,
            Some("WH-1000XM4"),
            Some(44_100),
        ));
        assert!(should_reopen_playback(
            false,
            true,
            "WH-1000XM4",
            44_100,
            Some("MacBook Pro Speakers"),
            Some(96_000),
        ));
        assert!(should_reopen_playback(
            false,
            true,
            "WH-1000XM4",
            16_000,
            Some("WH-1000XM4"),
            Some(44_100),
        ));
        assert!(!should_reopen_playback(
            false,
            false,
            "WH-1000XM4",
            44_100,
            Some("MacBook Pro Speakers"),
            Some(96_000),
        ));
    }

    #[test]
    fn reopen_scheduler_backs_off_when_offline_and_wakes_immediately_on_hw_change() {
        let t0 = Instant::now();
        let mut sched = ReopenScheduler::new(t0);

        // Healthy with active HAL listener: skips 500 ms ticks until 30 s fallback elapses.
        assert!(!sched.begin_probe(t0 + Duration::from_millis(500), false, false, true));
        assert!(sched.begin_probe(t0 + Duration::from_secs(30), false, false, true));

        // Disconnected stream: first attempt runs immediately, then backs off 500ms -> 2s -> 5s.
        let t1 = t0 + Duration::from_secs(31);
        assert!(sched.begin_probe(t1, true, false, true));
        assert_eq!(sched.record_failure(t1), Duration::from_millis(500));
        assert!(!sched.is_due(t1 + Duration::from_millis(400), true, false, true));
        assert!(sched.begin_probe(t1 + Duration::from_millis(500), true, false, true));

        let t2 = t1 + Duration::from_millis(500);
        assert_eq!(sched.record_failure(t2), Duration::from_secs(2));
        assert!(!sched.is_due(t2 + Duration::from_secs(1), true, false, true));
        assert!(sched.begin_probe(t2 + Duration::from_secs(2), true, false, true));

        let t3 = t2 + Duration::from_secs(2);
        assert_eq!(sched.record_failure(t3), Duration::from_secs(5));
        assert!(!sched.is_due(t3 + Duration::from_secs(4), true, false, true));

        // CoreAudio HAL device-connect event cancels the backoff immediately.
        assert!(sched.is_due(t3 + Duration::from_millis(100), true, true, true));
        assert!(sched.begin_probe(t3 + Duration::from_millis(100), true, true, true));
        sched.record_success(t3 + Duration::from_millis(100));
        assert_eq!(sched.consecutive_failures, 0);
        assert_eq!(sched.next_attempt_at, None);
    }

    #[test]
    fn reopen_scheduler_falls_back_to_polling_when_hal_listener_unavailable() {
        let t0 = Instant::now();
        let mut sched = ReopenScheduler::new(t0);
        assert!(sched.begin_probe(t0 + Duration::from_millis(500), false, false, false));
    }
}
