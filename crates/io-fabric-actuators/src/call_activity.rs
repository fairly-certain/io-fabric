//! OS busy-call (active microphone capture) detection and anti-flap pin tracking.
//!
//! On Linux this parses `pactl list source-outputs` with a bounded timeout and stdout cap,
//! filtering out corked/suspended/idle streams, sink-monitor captures, and `io-fabric`'s own
//! capture streams. On macOS it queries `CoreAudio` via `kAudioHardwarePropertyProcessObjectList`
//! (macOS 14.2+) and falls back to `kAudioDevicePropertyDeviceIsRunningSomewhere` on input
//! devices when the process-object API is unavailable.

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

/// Default release hysteresis applied before unpinning after microphone capture stops.
pub const DEFAULT_CALL_RELEASE_HYSTERESIS: Duration = Duration::from_secs(3);

/// Snapshot of active external microphone capture clients on the local host.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CallActivitySnapshot {
    pub mic_in_use: bool,
    pub active_clients: Vec<String>,
}

impl CallActivitySnapshot {
    /// Return a copy of this snapshot with any client matching `ignored_clients` removed.
    ///
    /// Matching is case-insensitive and anchored to whole tokens:
    /// - Exact match against the full client label (e.g. `"anomaly.hex"` or `"hex"`), or
    /// - When a pattern has no `.`, exact match against the trailing dot-delimited bundle-ID
    ///   segment (so `"hex"` matches `"anomaly.hex"` and `"com.kitlangton.Hex"`, but never
    ///   `"hexchat"` or `"my-hex"`).
    #[must_use]
    pub fn without_ignored(&self, ignored_clients: &[String]) -> Self {
        filter_ignored_clients(self.clone(), ignored_clients)
    }
}

/// Returns `true` if `client` matches `pattern` by case-insensitive exact label or trailing
/// dot-delimited bundle-ID segment (whole token only, never sloppy substring).
#[must_use]
pub fn client_matches_ignored(client: &str, pattern: &str) -> bool {
    let client = client.trim();
    let pattern = pattern.trim();
    if client.is_empty() || pattern.is_empty() {
        return false;
    }
    if client.eq_ignore_ascii_case(pattern) {
        return true;
    }
    if !pattern.contains('.')
        && client.contains('.')
        && let Some(last_segment) = client.rsplit('.').next()
        && last_segment.eq_ignore_ascii_case(pattern)
    {
        return true;
    }
    false
}

/// Filter out configured always-on microphone clients (such as dictation apps like `hex` or
/// `anomaly.hex`) from a [`CallActivitySnapshot`], recomputing `mic_in_use`.
#[must_use]
pub fn filter_ignored_clients(
    snapshot: CallActivitySnapshot,
    ignored_clients: &[String],
) -> CallActivitySnapshot {
    if ignored_clients.is_empty() || snapshot.active_clients.is_empty() {
        return snapshot;
    }
    let active_clients: Vec<String> = snapshot
        .active_clients
        .into_iter()
        .filter(|client| {
            !ignored_clients
                .iter()
                .any(|pattern| client_matches_ignored(client, pattern))
        })
        .collect();
    CallActivitySnapshot {
        mic_in_use: !active_clients.is_empty(),
        active_clients,
    }
}

/// Edge transition emitted by [`CallPinTracker::observe`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallPinTransition {
    Unchanged,
    Pin,
    Unpin,
}

/// Stateful hysteresis tracker that pins immediately on call start and delays unpinning
/// across brief mute toggles or audio-stream restarts.
#[derive(Clone, Debug)]
pub struct CallPinTracker {
    release_hysteresis: Duration,
    pinned: bool,
    inactive_since: Option<Instant>,
    active_clients: Vec<String>,
}

impl CallPinTracker {
    /// Construct a tracker with the given unpin hysteresis duration.
    pub const fn new(release_hysteresis: Duration) -> Self {
        Self {
            release_hysteresis,
            pinned: false,
            inactive_since: None,
            active_clients: Vec::new(),
        }
    }

    /// Construct a tracker using [`DEFAULT_CALL_RELEASE_HYSTERESIS`].
    pub const fn with_default_hysteresis() -> Self {
        Self::new(DEFAULT_CALL_RELEASE_HYSTERESIS)
    }

    /// Whether the tracker is currently pinned due to active or recently active call capture.
    pub const fn is_pinned(&self) -> bool {
        self.pinned
    }

    /// Last observed active client labels.
    pub fn active_clients(&self) -> &[String] {
        &self.active_clients
    }

    /// Feed a fresh [`CallActivitySnapshot`] sampled at `now` and return any pin transition.
    pub fn observe(&mut self, snapshot: &CallActivitySnapshot, now: Instant) -> CallPinTransition {
        self.active_clients.clone_from(&snapshot.active_clients);

        if snapshot.mic_in_use {
            self.inactive_since = None;
            if !self.pinned {
                self.pinned = true;
                return CallPinTransition::Pin;
            }
            return CallPinTransition::Unchanged;
        }

        if !self.pinned {
            self.inactive_since = None;
            return CallPinTransition::Unchanged;
        }

        match self.inactive_since {
            None => {
                if self.release_hysteresis.is_zero() {
                    self.pinned = false;
                    CallPinTransition::Unpin
                } else {
                    self.inactive_since = Some(now);
                    CallPinTransition::Unchanged
                }
            }
            Some(since) => {
                if now.saturating_duration_since(since) >= self.release_hysteresis {
                    self.pinned = false;
                    self.inactive_since = None;
                    CallPinTransition::Unpin
                } else {
                    CallPinTransition::Unchanged
                }
            }
        }
    }
}

#[derive(Default)]
struct SourceOutputBlock {
    corked: bool,
    state_inactive: bool,
    capture_sink: bool,
    media_role_monitor: bool,
    monitor_target: bool,
    is_self_stream: bool,
    application_name: Option<String>,
    node_name: Option<String>,
    media_name: Option<String>,
}

impl SourceOutputBlock {
    fn into_client_label(self) -> Option<String> {
        if self.corked
            || self.state_inactive
            || self.capture_sink
            || self.media_role_monitor
            || self.monitor_target
            || self.is_self_stream
        {
            return None;
        }
        self.application_name
            .or(self.node_name)
            .or(self.media_name)
            .and_then(|label| {
                let trimmed = label.trim();
                (!trimmed.is_empty()).then(|| trimmed.to_owned())
            })
    }

    fn apply_property(&mut self, key: &str, value: &str) {
        match key {
            "node.state" | "stream.state" => {
                if is_inactive_state(value) {
                    self.state_inactive = true;
                }
            }
            "stream.capture.sink" => {
                if value.eq_ignore_ascii_case("true") {
                    self.capture_sink = true;
                }
            }
            "media.role" => {
                if value.eq_ignore_ascii_case("monitor") {
                    self.media_role_monitor = true;
                }
            }
            "target.object" | "node.target" | "device.name" | "source.name" => {
                if is_monitor_reference(value) {
                    self.monitor_target = true;
                }
            }
            "application.process.binary" => {
                if is_self_stream_value(value) {
                    self.is_self_stream = true;
                }
            }
            "application.name" => {
                if is_monitor_reference(value) {
                    self.monitor_target = true;
                }
                if is_self_stream_value(value) {
                    self.is_self_stream = true;
                }
                if !value.is_empty() {
                    self.application_name = Some(value.to_owned());
                }
            }
            "node.name" => {
                if is_monitor_reference(value) {
                    self.monitor_target = true;
                }
                if is_self_stream_value(value) {
                    self.is_self_stream = true;
                }
                if !value.is_empty() {
                    self.node_name = Some(value.to_owned());
                }
            }
            "media.name" => {
                if is_monitor_reference(value) {
                    self.monitor_target = true;
                }
                if is_self_stream_value(value) {
                    self.is_self_stream = true;
                }
                if !value.is_empty() {
                    self.media_name = Some(value.to_owned());
                }
            }
            _ => {}
        }
    }
}

fn is_inactive_state(value: &str) -> bool {
    let trimmed = value.trim();
    trimmed.eq_ignore_ascii_case("suspended") || trimmed.eq_ignore_ascii_case("idle")
}

fn is_monitor_reference(value: &str) -> bool {
    let trimmed = value.trim();
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 8 && bytes[bytes.len() - 8..].eq_ignore_ascii_case(b".monitor") {
        return true;
    }
    trimmed
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|token| token.eq_ignore_ascii_case("monitor"))
}

fn is_self_stream_value(value: &str) -> bool {
    let lower = value.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "io-fabric" | "pw-record" | "pw-loopback" | "io-fabric-mic" | "io-fabric-capture"
    ) || lower.starts_with("io-fabric-")
}

fn unquote_pactl_value(raw: &str) -> &str {
    let trimmed = raw.trim();
    trimmed
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .map_or(trimmed, str::trim)
}

/// Parse `pactl list source-outputs` output (`PipeWire` / `PulseAudio`) into active
/// non-monitor, non-self microphone capture clients.
pub fn parse_linux_source_outputs(text: &str) -> CallActivitySnapshot {
    let mut clients = BTreeSet::new();
    let mut current: Option<SourceOutputBlock> = None;
    let mut properties_indent: Option<usize> = None;

    for line in text.lines() {
        let trimmed = line.trim();
        let indent = line.len() - line.trim_start().len();

        if trimmed.starts_with("Source Output #") {
            if let Some(block) = current.take()
                && let Some(label) = block.into_client_label()
            {
                clients.insert(label);
            }
            current = Some(SourceOutputBlock::default());
            properties_indent = None;
            continue;
        }

        let Some(block) = current.as_mut() else {
            continue;
        };

        if let Some(prop_indent) = properties_indent {
            if trimmed.is_empty() {
                continue;
            }
            if indent <= prop_indent && !trimmed.contains('=') {
                properties_indent = None;
            } else if let Some((raw_key, raw_val)) = trimmed.split_once('=') {
                let key = raw_key.trim();
                let val = unquote_pactl_value(raw_val);
                block.apply_property(key, val);
                continue;
            } else {
                continue;
            }
        }

        if trimmed == "Properties:" {
            properties_indent = Some(indent);
        } else if let Some(val) = trimmed.strip_prefix("Corked:")
            && val.trim().eq_ignore_ascii_case("yes")
        {
            block.corked = true;
        } else if let Some(val) = trimmed.strip_prefix("State:")
            && is_inactive_state(val)
        {
            block.state_inactive = true;
        }
    }

    if let Some(block) = current.take()
        && let Some(label) = block.into_client_label()
    {
        clients.insert(label);
    }

    let active_clients: Vec<String> = clients.into_iter().collect();
    CallActivitySnapshot {
        mic_in_use: !active_clients.is_empty(),
        active_clients,
    }
}

/// Evaluate running `CoreAudio` input device names from the legacy macOS fallback probe.
///
/// When `ignore_self_capture` is `true`, a single running input device is treated as
/// `io-fabric`'s own capture rather than an external call.
pub fn evaluate_macos_running_inputs(
    running_input_names: Vec<String>,
    ignore_self_capture: bool,
) -> CallActivitySnapshot {
    let active_clients: Vec<String> = running_input_names
        .into_iter()
        .map(|name| name.trim().to_owned())
        .filter(|name| !name.is_empty())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    if ignore_self_capture && active_clients.len() <= 1 {
        return CallActivitySnapshot {
            mic_in_use: false,
            active_clients: Vec::new(),
        };
    }

    CallActivitySnapshot {
        mic_in_use: !active_clients.is_empty(),
        active_clients,
    }
}

/// Probe the local OS for active microphone capture clients.
pub fn probe_local_call_activity(ignore_self_capture: bool) -> CallActivitySnapshot {
    #[cfg(target_os = "linux")]
    {
        let _ = ignore_self_capture;
        probe_linux_call_activity()
    }
    #[cfg(target_os = "macos")]
    {
        macos_call_ffi::probe_macos_call_activity(ignore_self_capture)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = ignore_self_capture;
        CallActivitySnapshot::default()
    }
}

/// Probe the local OS for active microphone capture clients asynchronously on Linux.
///
/// Uses `tokio::process::Command` with a bounded timeout and stdout byte cap so no extra
/// OS threads are spawned and no `try_wait()` polling loop runs. Returns `None` when the
/// probe command fails, times out, or exceeds the output cap so callers can preserve the
/// last confirmed call state instead of treating a transient probe failure as idle.
#[cfg(target_os = "linux")]
pub async fn probe_local_call_activity_async(
    ignore_self_capture: bool,
) -> Option<CallActivitySnapshot> {
    let _ = ignore_self_capture;
    run_cmd_bounded_async(
        "pactl",
        &["list", "source-outputs"],
        LINUX_PACTL_PROBE_TIMEOUT,
        LINUX_MAX_PACTL_OUTPUT_BYTES,
    )
    .await
    .map(|text| parse_linux_source_outputs(&text))
}

#[cfg(target_os = "linux")]
const LINUX_PACTL_PROBE_TIMEOUT: Duration = Duration::from_secs(2);
#[cfg(target_os = "linux")]
const LINUX_MAX_PACTL_OUTPUT_BYTES: u64 = 1024 * 1024;

#[cfg(target_os = "linux")]
#[expect(
    clippy::disallowed_methods,
    reason = "home(subprocess): bounded async timeout and stdout byte-cap subprocess helper"
)]
async fn run_cmd_bounded_async(
    program: &str,
    args: &[&str],
    timeout: Duration,
    max_bytes: u64,
) -> Option<String> {
    use std::process::Stdio;
    use tokio::io::AsyncReadExt;

    let mut child = tokio::process::Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .ok()?;

    let Some(stdout) = child.stdout.take() else {
        let _ = child.start_kill();
        let _ = child.wait().await;
        return None;
    };

    let outcome = tokio::time::timeout(timeout, async {
        let mut buf = Vec::new();
        let read_limit = max_bytes.saturating_add(1);
        let read_res = stdout.take(read_limit).read_to_end(&mut buf).await;
        if read_res.is_err() || buf.len() as u64 > max_bytes {
            return None;
        }
        let status = child.wait().await.ok()?;
        status
            .success()
            .then(|| String::from_utf8_lossy(&buf).into_owned())
    })
    .await;

    if let Ok(Some(text)) = outcome {
        Some(text)
    } else {
        if child.id().is_some() {
            let _ = child.start_kill();
            let _ = child.wait().await;
        }
        None
    }
}

#[cfg(target_os = "linux")]
fn probe_linux_call_activity() -> CallActivitySnapshot {
    match crate::discover::run_cmd_bounded(
        "pactl",
        &["list", "source-outputs"],
        LINUX_PACTL_PROBE_TIMEOUT,
        LINUX_MAX_PACTL_OUTPUT_BYTES,
    ) {
        Some(text) => parse_linux_source_outputs(&text),
        None => CallActivitySnapshot::default(),
    }
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
mod macos_call_ffi {
    use super::CallActivitySnapshot;
    use objc2_core_audio::{
        AudioObjectGetPropertyData, AudioObjectGetPropertyDataSize, AudioObjectID,
        AudioObjectPropertyAddress, AudioObjectPropertyScope, AudioObjectPropertySelector,
        kAudioDevicePropertyDeviceIsRunningSomewhere, kAudioDevicePropertyStreams,
        kAudioHardwareNoError, kAudioHardwarePropertyDevices,
        kAudioHardwarePropertyProcessObjectList, kAudioObjectPropertyElementMain,
        kAudioObjectPropertyName, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyScopeInput,
        kAudioObjectPropertyScopeOutput, kAudioObjectSystemObject, kAudioObjectUnknown,
        kAudioProcessPropertyBundleID, kAudioProcessPropertyIsRunningInput,
        kAudioProcessPropertyPID,
    };
    use objc2_core_foundation::{CFRetained, CFString};
    use std::collections::BTreeSet;
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::ptr::{self, NonNull};

    fn system_object() -> AudioObjectID {
        kAudioObjectSystemObject as AudioObjectID
    }

    fn prop_addr(
        selector: AudioObjectPropertySelector,
        scope: AudioObjectPropertyScope,
    ) -> AudioObjectPropertyAddress {
        AudioObjectPropertyAddress {
            mSelector: selector,
            mScope: scope,
            mElement: kAudioObjectPropertyElementMain,
        }
    }

    fn property_data_size(
        object_id: AudioObjectID,
        addr: AudioObjectPropertyAddress,
    ) -> Option<u32> {
        let mut size: u32 = 0;
        // SAFETY: `addr` and `size` point to properly aligned stack storage.
        let status = unsafe {
            AudioObjectGetPropertyDataSize(
                object_id,
                NonNull::from(&addr),
                0,
                ptr::null(),
                NonNull::from(&mut size),
            )
        };
        (status == kAudioHardwareNoError).then_some(size)
    }

    fn get_object_list(
        object_id: AudioObjectID,
        selector: AudioObjectPropertySelector,
    ) -> Option<Vec<AudioObjectID>> {
        let addr = prop_addr(selector, kAudioObjectPropertyScopeGlobal);
        let size = property_data_size(object_id, addr)?;
        let count = (size as usize) / size_of::<AudioObjectID>();
        if count == 0 {
            return Some(Vec::new());
        }
        let mut objects = vec![kAudioObjectUnknown; count];
        let mut actual_size = (count * size_of::<AudioObjectID>()) as u32;
        let out_ptr = NonNull::new(objects.as_mut_ptr().cast::<c_void>())?;
        // SAFETY: `objects` holds `count` writable `AudioObjectID` slots matching `actual_size`.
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
            return None;
        }
        let returned = (actual_size as usize) / size_of::<AudioObjectID>();
        objects.truncate(returned);
        Some(objects)
    }

    fn get_u32_property(object_id: AudioObjectID, addr: AudioObjectPropertyAddress) -> Option<u32> {
        let mut value: u32 = 0;
        let mut size = size_of::<u32>() as u32;
        // SAFETY: `addr`, `size`, and `value` point to valid initialized stack storage.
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
        (status == kAudioHardwareNoError).then_some(value)
    }

    fn get_i32_property(object_id: AudioObjectID, addr: AudioObjectPropertyAddress) -> Option<i32> {
        let mut value: i32 = 0;
        let mut size = size_of::<i32>() as u32;
        // SAFETY: `addr`, `size`, and `value` point to valid initialized stack storage.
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
        (status == kAudioHardwareNoError).then_some(value)
    }

    fn get_cf_string_property(
        object_id: AudioObjectID,
        selector: AudioObjectPropertySelector,
    ) -> Option<CFRetained<CFString>> {
        let addr = prop_addr(selector, kAudioObjectPropertyScopeGlobal);
        let mut raw_str: *const CFString = ptr::null();
        let mut size = size_of::<*const CFString>() as u32;
        // SAFETY: `addr`, `size`, and `raw_str` are valid stack locations for a `CFStringRef`
        // output property. `CoreAudio` transfers ownership of the returned `CFStringRef`.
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
        // SAFETY: `CoreAudio` `AudioObjectGetPropertyData` returns a +1 retained `CFStringRef`.
        Some(unsafe { CFRetained::from_raw(non_null) })
    }

    fn probe_process_objects() -> Option<CallActivitySnapshot> {
        let objects = get_object_list(system_object(), kAudioHardwarePropertyProcessObjectList)?;
        let mut clients = BTreeSet::new();
        for obj in objects {
            if obj == kAudioObjectUnknown {
                continue;
            }
            let running = get_u32_property(
                obj,
                prop_addr(
                    kAudioProcessPropertyIsRunningInput,
                    kAudioObjectPropertyScopeGlobal,
                ),
            );
            if running.unwrap_or(0) == 0 {
                continue;
            }
            let pid = get_i32_property(
                obj,
                prop_addr(kAudioProcessPropertyPID, kAudioObjectPropertyScopeGlobal),
            );
            if let Some(p) = pid
                && p > 0
                && (p as u32) == std::process::id()
            {
                continue;
            }
            let label = get_cf_string_property(obj, kAudioProcessPropertyBundleID)
                .map(|s| s.to_string().trim().to_owned())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| match pid {
                    Some(p) if p > 0 => format!("pid:{p}"),
                    _ => format!("process:{obj}"),
                });
            clients.insert(label);
        }
        let active_clients: Vec<String> = clients.into_iter().collect();
        Some(CallActivitySnapshot {
            mic_in_use: !active_clients.is_empty(),
            active_clients,
        })
    }

    fn probe_running_input_devices(ignore_self_capture: bool) -> CallActivitySnapshot {
        let Some(devices) = get_object_list(system_object(), kAudioHardwarePropertyDevices) else {
            return CallActivitySnapshot::default();
        };
        let mut names = Vec::new();
        for device_id in devices {
            if device_id == kAudioObjectUnknown {
                continue;
            }
            let input_streams_size = property_data_size(
                device_id,
                prop_addr(kAudioDevicePropertyStreams, kAudioObjectPropertyScopeInput),
            )
            .unwrap_or(0);
            if input_streams_size == 0 {
                continue;
            }

            let running = get_u32_property(
                device_id,
                prop_addr(
                    kAudioDevicePropertyDeviceIsRunningSomewhere,
                    kAudioObjectPropertyScopeInput,
                ),
            )
            .or_else(|| {
                let output_streams_size = property_data_size(
                    device_id,
                    prop_addr(kAudioDevicePropertyStreams, kAudioObjectPropertyScopeOutput),
                )
                .unwrap_or(0);
                if output_streams_size == 0 {
                    get_u32_property(
                        device_id,
                        prop_addr(
                            kAudioDevicePropertyDeviceIsRunningSomewhere,
                            kAudioObjectPropertyScopeGlobal,
                        ),
                    )
                } else {
                    None
                }
            });

            if running.unwrap_or(0) != 0 {
                let name = get_cf_string_property(device_id, kAudioObjectPropertyName)
                    .map(|s| s.to_string().trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("coreaudio-input-{device_id}"));
                names.push(name);
            }
        }
        super::evaluate_macos_running_inputs(names, ignore_self_capture)
    }

    pub(super) fn probe_macos_call_activity(ignore_self_capture: bool) -> CallActivitySnapshot {
        probe_process_objects().unwrap_or_else(|| probe_running_input_devices(ignore_self_capture))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linux_detects_deduplicates_and_sorts_active_call_clients() {
        let fixture = "\
Source Output #10
\tDriver: PipeWire
\tCorked: no
\tState: RUNNING
\tProperties:
\t\tapplication.name = \"ZOOM VoiceEngine\"
\t\tnode.name = \"zoom-mic\"
\t\tmedia.name = \"audio-input\"
\tFormats:
\t\tpcm
Source Output #11
\tCorked: no
\tState: RUNNING
\tProperties:
\t\tapplication.name = \"Google Chrome\"
\t\tmedia.name = \"Google Meet\"
Source Output #12
\tCorked: no
\tProperties:
\t\tapplication.name = \"Discord\"
Source Output #13
\tCorked: no
\tProperties:
\t\tapplication.name = \"Discord\"
";
        let snap = parse_linux_source_outputs(fixture);
        assert!(snap.mic_in_use);
        assert_eq!(
            snap.active_clients,
            vec!["Discord", "Google Chrome", "ZOOM VoiceEngine"]
        );
    }

    #[test]
    fn linux_ignores_corked_suspended_and_idle_streams() {
        let fixture = "\
Source Output #1
\tCorked: yes
\tState: RUNNING
\tProperties:
\t\tapplication.name = \"Zoom\"
Source Output #2
\tCorked: no
\tState: SUSPENDED
\tProperties:
\t\tapplication.name = \"Discord\"
Source Output #3
\tCorked: no
\tState: idle
\tProperties:
\t\tapplication.name = \"Slack\"
Source Output #4
\tCorked: no
\tProperties:
\t\tapplication.name = \"Teams\"
\t\tnode.state = \"suspended\"
Source Output #5
\tCorked: no
\tProperties:
\t\tapplication.name = \"Meet\"
\t\tstream.state = \"Idle\"
";
        let snap = parse_linux_source_outputs(fixture);
        assert!(!snap.mic_in_use);
        assert_eq!(snap.active_clients, Vec::<String>::new());
    }

    #[test]
    fn linux_excludes_self_streams_without_sloppy_substrings() {
        let fixture = "\
Source Output #1
\tCorked: no
\tProperties:
\t\tapplication.name = \"io-fabric\"
Source Output #2
\tCorked: no
\tProperties:
\t\tapplication.process.binary = \"pw-record\"
\t\tnode.name = \"capture-1\"
Source Output #3
\tCorked: no
\tProperties:
\t\tnode.name = \"pw-loopback\"
\t\tmedia.name = \"Loopback\"
Source Output #4
\tCorked: no
\tProperties:
\t\tmedia.name = \"io-fabric-mic\"
Source Output #5
\tCorked: no
\tProperties:
\t\tnode.name = \"io-fabric-capture\"
Source Output #6
\tCorked: no
\tProperties:
\t\tapplication.name = \"io-fabric-daemon-helper\"
Source Output #7
\tCorked: no
\tProperties:
\t\tapplication.name = \"my-io-fabric-client\"
";
        let snap = parse_linux_source_outputs(fixture);
        assert!(snap.mic_in_use);
        assert_eq!(snap.active_clients, vec!["my-io-fabric-client"]);
    }

    #[test]
    fn linux_excludes_sink_monitors_without_sloppy_substrings() {
        let fixture = "\
Source Output #1
\tCorked: no
\tProperties:
\t\tapplication.name = \"OBS\"
\t\tstream.capture.sink = \"true\"
Source Output #2
\tCorked: no
\tProperties:
\t\tapplication.name = \"Recorder\"
\t\ttarget.object = \"alsa_output.pci.monitor\"
Source Output #3
\tCorked: no
\tProperties:
\t\tapplication.name = \"LevelMeter\"
\t\tmedia.name = \"Monitor of Built-in Audio\"
Source Output #4
\tCorked: no
\tProperties:
\t\tapplication.name = \"SinkWatcher\"
\t\tnode.name = \"sink-monitor\"
Source Output #5
\tCorked: no
\tProperties:
\t\tapplication.name = \"PulseMeter\"
\t\tmedia.role = \"Monitor\"
Source Output #6
\tCorked: no
\tProperties:
\t\tapplication.name = \"MonitoredCall\"
Source Output #7
\tCorked: no
\tProperties:
\t\tapplication.name = \"Zoom\"
";
        let snap = parse_linux_source_outputs(fixture);
        assert!(snap.mic_in_use);
        assert_eq!(snap.active_clients, vec!["MonitoredCall", "Zoom"]);
    }

    #[test]
    fn linux_pipewire_fixture_filters_self_monitor_and_keeps_call_client() {
        let fixture = "\
Source Output #42
\tDriver: PipeWire
\tOwner Module: n/a
\tClient: 38
\tSource: 51
\tSample Specification: float32le 2ch 48000Hz
\tCorked: no
\tMute: no
\tProperties:
\t\tstream.capture.sink = \"true\"
\t\tnode.name = \"io-fabric\"
\t\tmedia.name = \"io-fabric-loopback\"
\t\ttarget.object = \"alsa_output.pci-0000_00_1f.3.analog-stereo\"
\tFormats:
\t\tpcm
Source Output #43
\tDriver: PipeWire
\tOwner Module: n/a
\tClient: 55
\tSource: 52
\tSample Specification: float32le 1ch 48000Hz
\tCorked: no
\tMute: no
\tProperties:
\t\tapplication.name = \"Google Chrome\"
\t\tapplication.process.binary = \"chrome\"
\t\tnode.name = \"Google Chrome input\"
\t\tmedia.name = \"RecordStream\"
\tFormats:
\t\tpcm
";
        let snap = parse_linux_source_outputs(fixture);
        assert!(snap.mic_in_use);
        assert_eq!(snap.active_clients, vec!["Google Chrome"]);
    }

    #[test]
    fn macos_fallback_evaluates_running_input_counts() {
        let single_ignored =
            evaluate_macos_running_inputs(vec!["MacBook Pro Mic".to_owned()], true);
        assert!(!single_ignored.mic_in_use);
        assert_eq!(single_ignored.active_clients, Vec::<String>::new());

        let single_included =
            evaluate_macos_running_inputs(vec!["MacBook Pro Mic".to_owned()], false);
        assert!(single_included.mic_in_use);
        assert_eq!(single_included.active_clients, vec!["MacBook Pro Mic"]);

        let two_inputs = evaluate_macos_running_inputs(
            vec!["MacBook Pro Mic".to_owned(), "AirPods Pro".to_owned()],
            true,
        );
        assert!(two_inputs.mic_in_use);
        assert_eq!(
            two_inputs.active_clients,
            vec!["AirPods Pro", "MacBook Pro Mic"]
        );
    }

    #[test]
    fn pin_tracker_pins_immediately_and_applies_hysteresis() {
        let mut tracker = CallPinTracker::with_default_hysteresis();
        let t0 = Instant::now();
        let active = CallActivitySnapshot {
            mic_in_use: true,
            active_clients: vec!["Zoom".to_owned()],
        };
        let inactive = CallActivitySnapshot::default();

        assert!(!tracker.is_pinned());
        assert_eq!(tracker.observe(&inactive, t0), CallPinTransition::Unchanged);

        assert_eq!(tracker.observe(&active, t0), CallPinTransition::Pin);
        assert!(tracker.is_pinned());
        assert_eq!(tracker.active_clients(), &["Zoom"]);
        assert_eq!(
            tracker.observe(&active, t0 + Duration::from_millis(500)),
            CallPinTransition::Unchanged
        );

        // Brief mute-toggle drop (< 3s) stays pinned and resets the timer when active resumes.
        let t_drop = t0 + Duration::from_secs(1);
        assert_eq!(
            tracker.observe(&inactive, t_drop),
            CallPinTransition::Unchanged
        );
        assert!(tracker.is_pinned());
        assert_eq!(
            tracker.observe(&inactive, t_drop + Duration::from_millis(2900)),
            CallPinTransition::Unchanged
        );
        assert!(tracker.is_pinned());
        assert_eq!(
            tracker.observe(&active, t_drop + Duration::from_millis(2950)),
            CallPinTransition::Unchanged
        );
        assert!(tracker.is_pinned());

        // Sustained inactivity >= 3.0s unpins once.
        let t_end = t0 + Duration::from_secs(10);
        assert_eq!(
            tracker.observe(&inactive, t_end),
            CallPinTransition::Unchanged
        );
        assert_eq!(
            tracker.observe(&inactive, t_end + Duration::from_secs(3)),
            CallPinTransition::Unpin
        );
        assert!(!tracker.is_pinned());
        assert_eq!(
            tracker.observe(&inactive, t_end + Duration::from_secs(4)),
            CallPinTransition::Unchanged
        );

        // Re-entering a new call pins immediately again.
        assert_eq!(
            tracker.observe(&active, t_end + Duration::from_secs(5)),
            CallPinTransition::Pin
        );
        assert!(tracker.is_pinned());
    }

    #[test]
    fn pin_tracker_zero_hysteresis_unpins_immediately() {
        let mut tracker = CallPinTracker::new(Duration::ZERO);
        let t0 = Instant::now();
        let active = CallActivitySnapshot {
            mic_in_use: true,
            active_clients: vec!["Discord".to_owned()],
        };
        let inactive = CallActivitySnapshot::default();

        assert_eq!(tracker.observe(&active, t0), CallPinTransition::Pin);
        assert_eq!(tracker.observe(&inactive, t0), CallPinTransition::Unpin);
        assert!(!tracker.is_pinned());
    }

    #[test]
    fn ignored_clients_filter_uses_anchored_exact_and_bundle_segment_matching() {
        let ignored = vec!["hex".to_owned(), "com.example.dictate".to_owned()];

        assert!(client_matches_ignored("hex", "hex"));
        assert!(client_matches_ignored("HEX", "hex"));
        assert!(client_matches_ignored("anomaly.hex", "hex"));
        assert!(client_matches_ignored("com.kitlangton.Hex", "hex"));
        assert!(client_matches_ignored(
            "com.example.dictate",
            "com.example.dictate"
        ));

        // Must never match sloppy substrings or non-trailing segments.
        assert!(!client_matches_ignored("hexchat", "hex"));
        assert!(!client_matches_ignored("my-hex", "hex"));
        assert!(!client_matches_ignored("hex.call", "hex"));
        assert!(!client_matches_ignored("hex", ""));

        let only_dictation = CallActivitySnapshot {
            mic_in_use: true,
            active_clients: vec!["anomaly.hex".to_owned(), "hex".to_owned()],
        };
        let filtered_empty = only_dictation.without_ignored(&ignored);
        assert!(!filtered_empty.mic_in_use);
        assert_eq!(filtered_empty.active_clients, Vec::<String>::new());

        let mixed = CallActivitySnapshot {
            mic_in_use: true,
            active_clients: vec![
                "ZOOM VoiceEngine".to_owned(),
                "anomaly.hex".to_owned(),
                "hexchat".to_owned(),
            ],
        };
        let filtered_mixed = filter_ignored_clients(mixed, &ignored);
        assert!(filtered_mixed.mic_in_use);
        assert_eq!(
            filtered_mixed.active_clients,
            vec!["ZOOM VoiceEngine".to_owned(), "hexchat".to_owned()]
        );
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn linux_run_cmd_bounded_async_enforces_exit_code_timeout_and_stdout_cap() {
        let ok =
            run_cmd_bounded_async("sh", &["-c", "printf hello"], Duration::from_secs(2), 64).await;
        assert_eq!(ok.as_deref(), Some("hello"));

        let nonzero = run_cmd_bounded_async(
            "sh",
            &["-c", "printf oops; exit 3"],
            Duration::from_secs(2),
            64,
        )
        .await;
        assert_eq!(nonzero, None);

        let exact_cap =
            run_cmd_bounded_async("sh", &["-c", "printf 12345"], Duration::from_secs(2), 5).await;
        assert_eq!(exact_cap.as_deref(), Some("12345"));

        let truncated =
            run_cmd_bounded_async("sh", &["-c", "printf 123456"], Duration::from_secs(2), 5).await;
        assert_eq!(truncated, None);

        let start = Instant::now();
        let timed_out =
            run_cmd_bounded_async("sh", &["-c", "sleep 5"], Duration::from_millis(120), 64).await;
        assert_eq!(timed_out, None);
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "expected async timeout kill to return promptly, elapsed={:?}",
            start.elapsed()
        );
    }
}
