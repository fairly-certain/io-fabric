//! Compact zero-alloc audio datagram framing (`IOA1`) and length-delimited JSON control framing.

use bytes::{BufMut, Bytes, BytesMut};
use io_fabric_protocol::{CapabilityManifest, LeaseId, LeaseSpec};
use serde::{Deserialize, Serialize};

use crate::quic::TransportError;

/// 4-byte magic tag for `io-fabric` v1 audio datagrams.
pub const AUDIO_MAGIC: [u8; 4] = *b"IOA1";
/// Fixed header size: `magic(4) + track_id(4) + seq(4) + sample_rate(4) + channels(1) + codec(1) + flags(2)`.
pub const AUDIO_FRAME_HEADER_LEN: usize = 20;
/// Maximum payload bytes per unreliable QUIC audio datagram (keeps total packet under 1200 B MTU).
pub const MAX_AUDIO_PAYLOAD_LEN: usize = 1120;
/// Maximum control JSON frame size (256 KiB).
pub const MAX_CONTROL_FRAME_LEN: usize = 256 * 1024;

/// Audio payload encoding inside an `IOA1` datagram.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum WireCodec {
    /// Little-endian signed 16-bit interleaved PCM (0 ms codec lookahead, ideal for LAN).
    PcmS16Le = 0,
    /// Opus frame (for low-bandwidth WAN/Tailscale links).
    Opus = 1,
}

impl WireCodec {
    fn from_byte(b: u8) -> Result<Self, TransportError> {
        match b {
            0 => Ok(Self::PcmS16Le),
            1 => Ok(Self::Opus),
            other => Err(TransportError::Wire(format!(
                "unknown audio wire codec id {other}"
            ))),
        }
    }
}

/// Single unreliable `IOA1` audio datagram carried over QUIC RFC 9221 datagrams.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioFrame {
    pub track_id: u32,
    pub seq: u32,
    pub sample_rate_hz: u32,
    pub channels: u8,
    pub codec: WireCodec,
    pub flags: u16,
    pub payload: Bytes,
}

impl AudioFrame {
    /// Encode this audio frame into a compact `Bytes` datagram.
    pub fn encode(&self) -> Result<Bytes, TransportError> {
        if self.payload.len() > MAX_AUDIO_PAYLOAD_LEN {
            return Err(TransportError::Wire(format!(
                "audio payload {} exceeds max {}",
                self.payload.len(),
                MAX_AUDIO_PAYLOAD_LEN
            )));
        }
        let mut buf = BytesMut::with_capacity(AUDIO_FRAME_HEADER_LEN + self.payload.len());
        buf.put_slice(&AUDIO_MAGIC);
        buf.put_u32_le(self.track_id);
        buf.put_u32_le(self.seq);
        buf.put_u32_le(self.sample_rate_hz);
        buf.put_u8(self.channels);
        buf.put_u8(self.codec as u8);
        buf.put_u16_le(self.flags);
        buf.put_slice(&self.payload);
        Ok(buf.freeze())
    }

    /// Decode an `IOA1` datagram without copying the payload slice.
    pub fn decode(raw: &Bytes) -> Result<Self, TransportError> {
        if raw.len() < AUDIO_FRAME_HEADER_LEN {
            return Err(TransportError::Wire(format!(
                "truncated audio datagram ({} bytes)",
                raw.len()
            )));
        }
        if raw[0..4] != AUDIO_MAGIC {
            return Err(TransportError::Wire("invalid IOA1 audio magic".into()));
        }
        let track_id = u32::from_le_bytes(raw[4..8].try_into().expect("4 bytes"));
        let seq = u32::from_le_bytes(raw[8..12].try_into().expect("4 bytes"));
        let sample_rate_hz = u32::from_le_bytes(raw[12..16].try_into().expect("4 bytes"));
        let channels = raw[16];
        let codec = WireCodec::from_byte(raw[17])?;
        let flags = u16::from_le_bytes(raw[18..20].try_into().expect("2 bytes"));
        let payload = raw.slice(AUDIO_FRAME_HEADER_LEN..);
        if payload.len() > MAX_AUDIO_PAYLOAD_LEN {
            return Err(TransportError::Wire(format!(
                "audio payload {} exceeds max {}",
                payload.len(),
                MAX_AUDIO_PAYLOAD_LEN
            )));
        }
        Ok(Self {
            track_id,
            seq,
            sample_rate_hz,
            channels,
            codec,
            flags,
            payload,
        })
    }
}

/// Reliable control-stream messages exchanged between fabric peers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ControlMessage {
    Hello {
        manifest: CapabilityManifest,
    },
    LeaseRequest {
        spec: LeaseSpec,
    },
    LeaseGranted {
        lease_id: LeaseId,
        track_id: u32,
        ttl_ms: u64,
    },
    LeaseRevoked {
        lease_id: LeaseId,
        reason: String,
    },
    SetTrackGain {
        track_id: u32,
        gain_tenths_db: i16,
    },
    Heartbeat {
        seq: u64,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_frame_roundtrip_preserves_header_and_payload() {
        let frame = AudioFrame {
            track_id: 7,
            seq: 42,
            sample_rate_hz: 48_000,
            channels: 2,
            codec: WireCodec::PcmS16Le,
            flags: 0,
            payload: Bytes::from_static(&[1, 2, 3, 4, 5, 6, 7, 8]),
        };
        let encoded = frame.encode().unwrap();
        assert_eq!(encoded.len(), AUDIO_FRAME_HEADER_LEN + 8);
        let decoded = AudioFrame::decode(&encoded).unwrap();
        assert_eq!(decoded, frame);
    }

    #[test]
    fn audio_frame_rejects_oversized_payload() {
        let frame = AudioFrame {
            track_id: 1,
            seq: 1,
            sample_rate_hz: 48_000,
            channels: 2,
            codec: WireCodec::PcmS16Le,
            flags: 0,
            payload: Bytes::from(vec![0u8; MAX_AUDIO_PAYLOAD_LEN + 1]),
        };
        assert!(frame.encode().is_err());
    }
}
