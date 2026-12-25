//! OS-local peripheral discovery (Linux `PipeWire`/`BlueZ`, macOS `CoreAudio`/Bluetooth),
//! event-driven audio topology watching, and guarded Bluetooth radio handoff plan synthesis.

#![forbid(unsafe_code)]

pub mod bluetooth;
pub mod discover;
pub mod watcher;

pub use bluetooth::{BluetoothStep, BluetoothSwapPlan, plan_bluetooth_swap};
pub use discover::{
    DiscoverError, MacOsAudioDevice, build_macos_audio_endpoints, discover_local_audio_endpoints,
    discover_local_bluetooth_devices, discover_local_manifest, discover_local_manifest_full,
    parse_linux_bluetoothctl_devices, parse_linux_pactl_short, parse_macos_spaudio_json,
    parse_macos_spbluetooth_json,
};
#[cfg(target_os = "linux")]
pub use watcher::LinuxAudioWatcher;
pub use watcher::{AudioWatchEvent, is_audio_topology_event};
