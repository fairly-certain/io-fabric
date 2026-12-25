//! Post-quantum (`ML-DSA-65` RFC 7250 Raw Public Key) mutual-TLS 1.3 QUIC transport
//! for `io-fabric`, carrying RFC 9221 unreliable audio/peripheral datagrams alongside
//! a reliable control stream with zero video or UI coupling.

#![forbid(unsafe_code)]

pub mod identity;
pub mod links;
pub mod quic;
pub mod store;
pub mod wire;

pub use identity::{FabricIdentity, ML_DSA_65_SPKI_DER_LEN, NodeFingerprint};
pub use links::LinkStore;
pub use quic::{FabricConnection, PeerPinPolicy, QuicPeer, TransportError};
pub use store::{FileIdentityStore, TrustStore, default_config_dir};
pub use wire::{
    AUDIO_FLAG_DTX_SILENCE, AUDIO_FLAG_HAS_FEC, AUDIO_FRAME_HEADER_LEN, AUDIO_MAGIC,
    AUDIO_MAGIC_V2, AudioFrame, ControlMessage, MAX_AUDIO_PAYLOAD_LEN, WireCodec,
};
