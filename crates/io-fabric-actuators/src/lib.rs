//! OS-local peripheral discovery (Linux `PipeWire`/`BlueZ`, macOS `CoreAudio`/Bluetooth),
//! event-driven audio topology watching, OS busy-call detection, and guarded Bluetooth radio
//! handoff plan synthesis.
//!
//! All `unsafe` code is strictly isolated inside `call_activity::macos_call_ffi` on macOS.

#![deny(unsafe_code)]

pub mod bluetooth;
pub mod call_activity;
pub mod discover;
pub mod watcher;

pub use bluetooth::{BluetoothStep, BluetoothSwapPlan, plan_bluetooth_swap};
#[cfg(target_os = "linux")]
pub use call_activity::probe_local_call_activity_async;
pub use call_activity::{
    CallActivitySnapshot, CallPinTracker, CallPinTransition, DEFAULT_CALL_RELEASE_HYSTERESIS,
    client_matches_ignored, evaluate_macos_running_inputs, filter_ignored_clients,
    parse_linux_source_outputs, probe_local_call_activity,
};
pub use discover::{
    DiscoverError, MacOsAudioDevice, build_macos_audio_endpoints, discover_local_audio_endpoints,
    discover_local_bluetooth_devices, discover_local_manifest, discover_local_manifest_full,
    parse_linux_bluetoothctl_devices, parse_linux_pactl_short, parse_macos_spaudio_json,
    parse_macos_spbluetooth_json,
};
#[cfg(target_os = "linux")]
pub use watcher::LinuxAudioWatcher;
pub use watcher::{AudioWatchEvent, is_audio_topology_event, is_source_output_event};
