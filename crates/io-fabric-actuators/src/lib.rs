//! OS-local peripheral discovery (Linux `PipeWire`/`BlueZ`, macOS `CoreAudio`/Bluetooth)
//! and guarded Bluetooth radio handoff plan synthesis.

#![forbid(unsafe_code)]

pub mod bluetooth;
pub mod discover;

pub use bluetooth::{BluetoothStep, BluetoothSwapPlan, plan_bluetooth_swap};
pub use discover::{
    DiscoverError, discover_local_manifest, parse_linux_bluetoothctl_devices,
    parse_linux_pactl_short, parse_macos_spaudio_json,
};
