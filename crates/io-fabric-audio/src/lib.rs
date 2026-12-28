//! Real-time audio DSP (lock-free `rtrb` SPSC datapath, adaptive PI cubic ASRC jitter buffer,
//! fixed-size sequence reorder buffer, 40 ms privacy deadman, DTX silence suppression, IMA-ADPCM
//! compact codec + PLC + 1-packet in-band piggyback FEC, adaptive link controller, N-track mixer)
//! and OS audio backends (Linux `PipeWire` native & zero-root CLI virtual mic/capture/playback,
//! macOS native `CoreAudio` via `cpal` + macOS 14.2+ `CoreAudio` Process Tap system-audio capture).

#![deny(unsafe_code)]

pub mod adaptive;
pub mod codec;
pub mod dtx;
pub mod fec;
pub mod mixer;
pub mod reorder;
pub mod ring;
pub mod rt;
pub mod tone;

#[cfg(all(target_os = "linux", feature = "tokio-io"))]
pub mod linux;
#[cfg(all(target_os = "linux", feature = "pipewire-native"))]
pub mod linux_pw;
#[cfg(any(target_os = "macos", test))]
pub mod macos;
#[cfg(any(target_os = "macos", test))]
pub mod macos_capture;
#[cfg(any(target_os = "macos", test))]
mod macos_reopen;

pub use adaptive::{
    AdaptiveLinkConfig, AdaptiveLinkController, LinkProfile, LinkProfileDecision,
    LinkTelemetrySample,
};
pub use codec::{
    AUDIO_PACKET_HEADER_LEN, AudioCodec, AudioPacket, AudioStreamDecoder, CodecError,
    DecodedAudioChunk, FLAG_DTX_SILENCE, FLAG_HAS_FEC, IOA1_MAGIC, IOA2_MAGIC, ImaAdpcmDecoder,
    ImaAdpcmEncoder, MAX_AUDIO_PACKET_PAYLOAD_LEN, PacketLossConcealer,
};
pub use dtx::{DtxConfig, DtxDecision, DtxGate, DtxStats};
pub use fec::{
    EncodedFecPacket, FEC_FRAMING_OVERHEAD_BYTES, FEC_MTU_MAX_BYTES, FEC_SEQ_DELTA_PREV,
    FecAudioReceiver, FecAudioSender, FecDecodedChunk, FecPayloadView, FecReceiverStats,
    encode_fec_payload, parse_fec_payload,
};
pub use mixer::{AudioMixer, tenths_db_to_linear};
pub use reorder::{
    DEFAULT_REORDER_HOLD_MS, OrderedPacket, REORDER_SLOTS, ReorderBuffer, ReorderStats,
};
pub use ring::{
    AUDIO_DEADMAN_MS, DEFAULT_FRAME_SAMPLES, DEFAULT_SAMPLE_RATE_HZ, DriftCompensatingRing,
    PLAYBACK_DEADMAN_MS, RingStats,
};
pub use rt::{
    AdaptiveJitterConfig, LockFreeAudioControl, LockFreeAudioInput, LockFreeAudioOutput,
    LockFreeMicInput, LockFreeMicOutput, RtRingStats, lock_free_audio_pair, lock_free_mic_pair,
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
