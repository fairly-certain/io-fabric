//! Compact zero-alloc audio datagram framing (`IOA1` / `IOA2`) and length-delimited JSON control framing.

use bytes::{BufMut, Bytes, BytesMut};
use io_fabric_protocol::{CapabilityManifest, LeaseId, LeaseSpec};
use serde::{Deserialize, Serialize};

use crate::quic::TransportError;

/// 4-byte magic tag for `io-fabric` v1 audio datagrams (raw PCM16 / Opus).
pub const AUDIO_MAGIC: [u8; 4] = *b"IOA1";
/// 4-byte magic tag for `io-fabric` v2 audio datagrams (`IMA-ADPCM` + DTX silence keepalives).
pub const AUDIO_MAGIC_V2: [u8; 4] = *b"IOA2";
/// Frame flag bit indicating a compact DTX silence keepalive packet (no audio payload).
pub const AUDIO_FLAG_DTX_SILENCE: u16 = 0x0001;
/// Frame flag bit indicating an in-band piggyback FEC trailer (`IOA2`).
pub const AUDIO_FLAG_HAS_FEC: u16 = 0x0002;
/// Fixed header size: `magic(4) + track_id(4) + seq(4) + sample_rate(4) + channels(1) + codec(1) + flags(2)`.
pub const AUDIO_FRAME_HEADER_LEN: usize = 20;
/// Maximum payload bytes per unreliable QUIC audio datagram (keeps total packet under 1200 B MTU).
pub const MAX_AUDIO_PAYLOAD_LEN: usize = 1120;
/// Maximum control JSON frame size (256 KiB).
pub const MAX_CONTROL_FRAME_LEN: usize = 256 * 1024;

/// Audio payload encoding inside an `IOA1`/`IOA2` datagram.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum WireCodec {
    /// Little-endian signed 16-bit interleaved PCM (0 ms codec lookahead, ideal for LAN).
    PcmS16Le = 0,
    /// Opus frame (for low-bandwidth WAN/Tailscale links).
    Opus = 1,
    /// Pure-Rust 4:1 IMA-ADPCM packet-independent low-latency codec (`IOA2`).
    ImaAdpcm = 2,
}

impl WireCodec {
    fn from_byte(b: u8) -> Result<Self, TransportError> {
        match b {
            0 => Ok(Self::PcmS16Le),
            1 => Ok(Self::Opus),
            2 => Ok(Self::ImaAdpcm),
            other => Err(TransportError::Wire(format!(
                "unknown audio wire codec id {other}"
            ))),
        }
    }
}

/// Single unreliable `IOA1`/`IOA2` audio datagram carried over QUIC RFC 9221 datagrams.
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
    /// Whether this datagram is a compact DTX silence keepalive packet.
    #[must_use]
    pub const fn is_dtx_silence(&self) -> bool {
        (self.flags & AUDIO_FLAG_DTX_SILENCE) != 0
    }

    /// Whether this datagram carries an in-band piggyback FEC trailer (`IOA2`).
    #[must_use]
    pub const fn has_fec(&self) -> bool {
        (self.flags & AUDIO_FLAG_HAS_FEC) != 0
    }

    /// Encode this audio frame into a compact `Bytes` datagram.
    ///
    /// Uses `IOA2` when carrying v2 extensions (`ImaAdpcm`, `AUDIO_FLAG_DTX_SILENCE`, or
    /// `AUDIO_FLAG_HAS_FEC`), and remains 100% wire-compatible with `IOA1` for plain
    /// `PcmS16Le`/`Opus` packets.
    pub fn encode(&self) -> Result<Bytes, TransportError> {
        if self.payload.len() > MAX_AUDIO_PAYLOAD_LEN {
            return Err(TransportError::Wire(format!(
                "audio payload {} exceeds max {}",
                self.payload.len(),
                MAX_AUDIO_PAYLOAD_LEN
            )));
        }
        let magic = if self.codec == WireCodec::ImaAdpcm || self.is_dtx_silence() || self.has_fec()
        {
            &AUDIO_MAGIC_V2
        } else {
            &AUDIO_MAGIC
        };
        let mut buf = BytesMut::with_capacity(AUDIO_FRAME_HEADER_LEN + self.payload.len());
        buf.put_slice(magic);
        buf.put_u32_le(self.track_id);
        buf.put_u32_le(self.seq);
        buf.put_u32_le(self.sample_rate_hz);
        buf.put_u8(self.channels);
        buf.put_u8(self.codec as u8);
        buf.put_u16_le(self.flags);
        buf.put_slice(&self.payload);
        Ok(buf.freeze())
    }

    /// Decode an `IOA1` or `IOA2` datagram without copying the payload slice.
    pub fn decode(raw: &Bytes) -> Result<Self, TransportError> {
        if raw.len() < AUDIO_FRAME_HEADER_LEN {
            return Err(TransportError::Wire(format!(
                "truncated audio datagram ({} bytes)",
                raw.len()
            )));
        }
        let magic = &raw[0..4];
        if magic != AUDIO_MAGIC && magic != AUDIO_MAGIC_V2 {
            return Err(TransportError::Wire("invalid IOA1/IOA2 audio magic".into()));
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
    LinkFeedback {
        loss_pct_hundredths: u16,
        jitter_ms_tenths: u16,
        rtt_ms: u32,
        reordered_recovered: u64,
        fec_recovered: u64,
        plc_concealed: u64,
        /// Total remote playback latency (`hardware_output_latency_ms + ring_queued_ms`)
        /// in tenths of a millisecond (e.g. `2350` = `235.0 ms`).
        #[serde(default)]
        output_latency_tenths_ms: u32,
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

    #[test]
    fn ioa2_adpcm_and_dtx_keepalive_roundtrip_with_ioa1_compat() {
        let adpcm = AudioFrame {
            track_id: 1,
            seq: 99,
            sample_rate_hz: 48_000,
            channels: 2,
            codec: WireCodec::ImaAdpcm,
            flags: 0,
            payload: Bytes::from_static(&[0xAA, 0xBB, 0xCC]),
        };
        let enc_adpcm = adpcm.encode().unwrap();
        assert_eq!(&enc_adpcm[0..4], &AUDIO_MAGIC_V2);
        assert_eq!(AudioFrame::decode(&enc_adpcm).unwrap(), adpcm);

        let keepalive = AudioFrame {
            track_id: 2,
            seq: 100,
            sample_rate_hz: 48_000,
            channels: 1,
            codec: WireCodec::PcmS16Le,
            flags: AUDIO_FLAG_DTX_SILENCE,
            payload: Bytes::new(),
        };
        let enc_ka = keepalive.encode().unwrap();
        assert_eq!(&enc_ka[0..4], &AUDIO_MAGIC_V2);
        assert_eq!(enc_ka.len(), AUDIO_FRAME_HEADER_LEN);
        let dec_ka = AudioFrame::decode(&enc_ka).unwrap();
        assert!(dec_ka.is_dtx_silence());
        assert_eq!(dec_ka, keepalive);
    }

    #[test]
    fn ioa2_has_fec_flag_uses_v2_magic_and_preserves_ioa1() {
        let plain = AudioFrame {
            track_id: 3,
            seq: 10,
            sample_rate_hz: 48_000,
            channels: 1,
            codec: WireCodec::PcmS16Le,
            flags: 0,
            payload: Bytes::from_static(&[1, 2, 3, 4]),
        };
        let enc_plain = plain.encode().unwrap();
        assert_eq!(&enc_plain[0..4], &AUDIO_MAGIC);
        let dec_plain = AudioFrame::decode(&enc_plain).unwrap();
        assert!(!dec_plain.has_fec());
        assert_eq!(dec_plain, plain);

        let fec = AudioFrame {
            track_id: 3,
            seq: 11,
            sample_rate_hz: 48_000,
            channels: 1,
            codec: WireCodec::PcmS16Le,
            flags: AUDIO_FLAG_HAS_FEC,
            payload: Bytes::from_static(&[4, 0, 1, 2, 3, 4, 2, 1, 0xAA, 0xBB]),
        };
        let enc_fec = fec.encode().unwrap();
        assert_eq!(&enc_fec[0..4], &AUDIO_MAGIC_V2);
        let dec_fec = AudioFrame::decode(&enc_fec).unwrap();
        assert!(dec_fec.has_fec());
        assert!(!dec_fec.is_dtx_silence());
        assert_eq!(dec_fec, fec);
    }

    #[test]
    fn control_message_link_feedback_roundtrip() {
        let msg = ControlMessage::LinkFeedback {
            loss_pct_hundredths: 125,
            jitter_ms_tenths: 43,
            rtt_ms: 18,
            reordered_recovered: 7,
            fec_recovered: 3,
            plc_concealed: 2,
            output_latency_tenths_ms: 2350,
        };
        let json = serde_json::to_string(&msg).unwrap();
        assert!(json.contains("\"type\":\"link_feedback\""));
        let decoded: ControlMessage = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, msg);
    }

    #[test]
    fn control_message_link_feedback_deserializes_legacy_json_with_default_latency() {
        let legacy = r#"{
            "type": "link_feedback",
            "loss_pct_hundredths": 125,
            "jitter_ms_tenths": 43,
            "rtt_ms": 18,
            "reordered_recovered": 7,
            "fec_recovered": 3,
            "plc_concealed": 2
        }"#;
        let decoded: ControlMessage = serde_json::from_str(legacy).unwrap();
        assert_eq!(
            decoded,
            ControlMessage::LinkFeedback {
                loss_pct_hundredths: 125,
                jitter_ms_tenths: 43,
                rtt_ms: 18,
                reordered_recovered: 7,
                fec_recovered: 3,
                plc_concealed: 2,
                output_latency_tenths_ms: 0,
            }
        );
    }
}
