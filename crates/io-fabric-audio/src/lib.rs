//! Real-time audio DSP (drift-compensating ASRC ring buffer, 40 ms privacy deadman,
//! N-track mixer) and OS audio backends (Linux `PipeWire` zero-root virtual mic/capture/playback,
//! macOS native `CoreAudio` via `cpal` + macOS 14.2+ `CoreAudio` Process Tap system-audio capture).

#![deny(unsafe_code)]

pub mod mixer;
pub mod ring;
pub mod tone;

#[cfg(target_os = "linux")]
pub mod linux;
#[cfg(target_os = "macos")]
pub mod macos;
#[cfg(any(target_os = "macos", test))]
pub mod macos_capture;

pub use mixer::{AudioMixer, tenths_db_to_linear};
pub use ring::{
    AUDIO_DEADMAN_MS, DEFAULT_FRAME_SAMPLES, DEFAULT_SAMPLE_RATE_HZ, DriftCompensatingRing,
    PLAYBACK_DEADMAN_MS, RingStats,
};
pub use tone::ToneGenerator;

use thiserror::Error;

/// Errors returned by `io-fabric-audio` backends.
#[derive(Debug, Error)]
pub enum AudioError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("audio backend error: {0}")]
    Backend(String),
}
