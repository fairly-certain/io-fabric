//! Versioned local Unix-socket IPC contract between the single-owner `io-fabric daemon`
//! and thin UI/CLI consumers (`io-fabric-client` in `plugged-in-desktop` and `somewhere-desktop`).

use crate::{ActiveLease, AudioCodec, CapabilityManifest, EndpointId, LeaseId, PeerId, RouteRule};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Current daemon IPC wire version.
pub const IPC_PROTOCOL_VERSION: u32 = 1;

/// Maximum single IPC response frame size (1 MiB) to bound client memory.
pub const MAX_IPC_LINE_BYTES: usize = 1024 * 1024;

/// Persisted trusted peer entry stored in `~/.config/io-fabric/trusted-peers.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrustedPeerRecord {
    pub label: String,
    /// 64-hex SHA-256 over the peer's RFC 7250 `ML-DSA-65` SPKI DER.
    pub fingerprint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_addr: Option<String>,
}

/// Default initial advertised output latency (in milliseconds) for the virtual headphone sink.
const fn default_reported_latency_ms() -> u32 {
    240
}

const fn default_true() -> bool {
    true
}

/// Desired live audio/mic link configuration for one remote peer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerLinkSpec {
    /// Logical peer identifier (for example `"mac"` or `"actuallymaybe-linux"`).
    pub peer_id: PeerId,
    /// Remote `IP:PORT` address on LAN or Tailscale.
    pub addr: String,
    /// Optional expected 64-hex `ML-DSA-65` fingerprint (or resolved from `TrustStore`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pin: Option<String>,
    #[serde(default)]
    pub capture_system_audio: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_audio_target: Option<String>,
    #[serde(default)]
    pub send_mic: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mic_device: Option<String>,
    #[serde(default)]
    pub play_remote_audio: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_device: Option<String>,
    #[serde(default)]
    pub virtual_mic: bool,
    /// Expose a latency-compensated Linux `PipeWire` virtual headphone sink (`"IO Fabric Headphones"`).
    #[serde(default)]
    pub virtual_headphones: bool,
    /// Initial advertised output latency in milliseconds for the virtual headphone sink
    /// before remote `LinkFeedback` telemetry refines it (default: 240 ms).
    #[serde(default = "default_reported_latency_ms")]
    pub reported_latency_ms: u32,
    /// Gain/ducking in tenths of a dB (`0` = unity, `-60` = `-6.0 dB`).
    #[serde(default)]
    pub gain_tenths_db: i16,
    /// Enable silence suppression (DTX / 2 Hz keepalive) on outgoing audio streams.
    #[serde(default = "default_true")]
    pub dtx: bool,
    /// Preferred outgoing wire audio codec (`None` defaults to `PcmS16Le`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub codec: Option<AudioCodec>,
    /// Enable 1-packet in-band piggyback IMA-ADPCM FEC for single-packet loss recovery.
    #[serde(default)]
    pub fec: bool,
    /// Enable closed-loop 2 Hz adaptive FEC/codec profile switching from peer telemetry.
    #[serde(default = "default_true")]
    pub adaptive: bool,
}

/// Connection lifecycle state of a supervised peer link.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum PeerLinkState {
    Connecting,
    Connected,
    Reconnecting { attempt: u32, last_error: String },
    Disconnected,
}

/// Live telemetry snapshot of one managed peer link exposed to desktop UI panels.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerLinkSnapshot {
    pub peer_id: PeerId,
    pub remote_addr: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fingerprint: Option<String>,
    pub state: PeerLinkState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rtt_ms: Option<u32>,
    pub tx_packets: u64,
    pub rx_packets: u64,
    pub audio_queued_frames: usize,
    pub audio_underruns: u64,
    pub audio_overruns: u64,
    pub audio_deadman: u64,
    pub mic_queued_frames: usize,
    pub mic_underruns: u64,
    pub mic_deadman: u64,
    pub gain_tenths_db: i16,
    #[serde(default)]
    pub reordered_recovered: u64,
    #[serde(default)]
    pub fec_recovered: u64,
    #[serde(default)]
    pub plc_concealed: u64,
    #[serde(default)]
    pub dtx_suppressed_frames: u64,
    #[serde(default)]
    pub active_profile: String,
    #[serde(default)]
    pub fec_enabled: bool,
    /// Estimated total remote audio output latency including one-way network transit in ms
    /// (`remote_output_latency_ms + rtt_ms / 2`), or `0` when unknown/not playing.
    #[serde(default)]
    pub remote_output_latency_ms: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_manifest: Option<CapabilityManifest>,
}

/// Active TTL-bounded peer audio suspension held by a co-resident client (for example a
/// `Somewhere` / `plugged-in` screen-share session owning system audio for the same peer).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerAudioSuspension {
    pub peer_id: PeerId,
    pub holder: String,
    pub remaining_ms: u64,
}

/// Full point-in-time snapshot returned by `DaemonRequest::Status`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaemonStatus {
    pub protocol_version: u32,
    pub local_fingerprint: String,
    pub listen_addr: String,
    pub local_manifest: CapabilityManifest,
    pub focused_peer: PeerId,
    pub peers: Vec<PeerLinkSnapshot>,
    pub trusted_peers: Vec<TrustedPeerRecord>,
    pub rules: Vec<RouteRule>,
    pub pinned_rules: BTreeMap<String, PeerId>,
    #[serde(default)]
    pub active_call_clients: Vec<String>,
    pub active_leases: Vec<ActiveLease>,
    #[serde(default)]
    pub suspended_audio: Vec<PeerAudioSuspension>,
}

/// Client-to-daemon JSON-line RPC request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum DaemonRequest {
    Status,
    RefreshDevices,
    ConnectPeer {
        spec: PeerLinkSpec,
    },
    DisconnectPeer {
        peer_id: PeerId,
    },
    SetRule {
        rule: RouteRule,
    },
    RemoveRule {
        rule_id: String,
    },
    FocusPeer {
        peer_id: PeerId,
    },
    SetEndpointBusy {
        peer_id: PeerId,
        endpoint_id: EndpointId,
        busy: bool,
    },
    SetTrackGain {
        peer_id: PeerId,
        gain_tenths_db: i16,
    },
    TrustPeer {
        record: TrustedPeerRecord,
    },
    RemoveTrustedPeer {
        fingerprint: String,
    },
    ListTrustedPeers,
    RevokeLease {
        lease_id: LeaseId,
        reason: String,
    },
    /// Temporarily suppress system-audio transmission and mute incoming system-audio playback
    /// for `peer_id` while `holder` owns audio (for example during an active `Somewhere`
    /// screen-share session). Auto-resumes when `ttl_ms` expires, when `ResumePeerAudio` is
    /// called, or immediately on Unix socket EOF / `SHUT_WR` if `hold_until_disconnect` is
    /// `true` (callers using `hold_until_disconnect` must keep the write half open while holding
    /// the lease).
    SuspendPeerAudio {
        peer_id: PeerId,
        holder: String,
        ttl_ms: u64,
        #[serde(default)]
        hold_until_disconnect: bool,
    },
    /// Release a previously acquired [`Self::SuspendPeerAudio`] lease held by `holder`.
    ResumePeerAudio {
        peer_id: PeerId,
        holder: String,
    },
    Shutdown,
}

/// Daemon-to-client JSON-line RPC response.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "result", rename_all = "snake_case")]
pub enum DaemonResponse {
    Status { status: Box<DaemonStatus> },
    TrustedPeers { peers: Vec<TrustedPeerRecord> },
    Ack { message: String },
    Error { code: String, message: String },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peer_link_spec_deserializes_legacy_json_with_defaults() {
        let legacy = r#"{
            "peer_id": "mac",
            "addr": "192.168.0.12:45454",
            "capture_system_audio": true,
            "send_mic": false,
            "play_remote_audio": true,
            "virtual_mic": false,
            "gain_tenths_db": -10,
            "dtx": true
        }"#;

        let spec: PeerLinkSpec = serde_json::from_str(legacy).unwrap();
        assert_eq!(spec.peer_id.as_str(), "mac");
        assert!(!spec.virtual_headphones);
        assert_eq!(spec.reported_latency_ms, 240);
        assert!(!spec.fec);
        assert!(spec.adaptive);
    }

    #[test]
    fn peer_link_snapshot_deserializes_legacy_json_with_defaults() {
        let legacy = r#"{
            "peer_id": "mac",
            "remote_addr": "192.168.0.12:45454",
            "state": { "status": "connected" },
            "rtt_ms": 6,
            "tx_packets": 100,
            "rx_packets": 99,
            "audio_queued_frames": 480,
            "audio_underruns": 0,
            "audio_overruns": 0,
            "audio_deadman": 0,
            "mic_queued_frames": 0,
            "mic_underruns": 0,
            "mic_deadman": 0,
            "gain_tenths_db": 0
        }"#;

        let snap: PeerLinkSnapshot = serde_json::from_str(legacy).unwrap();
        assert_eq!(snap.reordered_recovered, 0);
        assert_eq!(snap.fec_recovered, 0);
        assert_eq!(snap.plc_concealed, 0);
        assert_eq!(snap.dtx_suppressed_frames, 0);
        assert_eq!(snap.active_profile, "");
        assert!(!snap.fec_enabled);
        assert_eq!(snap.remote_output_latency_ms, 0);
    }

    #[test]
    fn peer_link_spec_and_snapshot_roundtrip_new_fields() {
        let spec = PeerLinkSpec {
            peer_id: PeerId::new("mac").unwrap(),
            addr: "192.168.0.12:45454".to_owned(),
            pin: None,
            capture_system_audio: true,
            system_audio_target: None,
            send_mic: false,
            mic_device: None,
            play_remote_audio: true,
            out_device: None,
            virtual_mic: false,
            virtual_headphones: true,
            reported_latency_ms: 185,
            gain_tenths_db: 0,
            dtx: true,
            codec: Some(AudioCodec::PcmS16Le),
            fec: true,
            adaptive: false,
        };
        let spec_json = serde_json::to_string(&spec).unwrap();
        let spec_back: PeerLinkSpec = serde_json::from_str(&spec_json).unwrap();
        assert_eq!(spec_back, spec);
        assert!(spec_back.virtual_headphones);
        assert_eq!(spec_back.reported_latency_ms, 185);
        assert!(spec_back.fec);
        assert!(!spec_back.adaptive);

        let snap = PeerLinkSnapshot {
            peer_id: PeerId::new("mac").unwrap(),
            remote_addr: "192.168.0.12:45454".to_owned(),
            fingerprint: None,
            state: PeerLinkState::Connected,
            rtt_ms: Some(12),
            tx_packets: 1_000,
            rx_packets: 995,
            audio_queued_frames: 960,
            audio_underruns: 1,
            audio_overruns: 2,
            audio_deadman: 0,
            mic_queued_frames: 480,
            mic_underruns: 0,
            mic_deadman: 0,
            gain_tenths_db: -30,
            reordered_recovered: 4,
            fec_recovered: 3,
            plc_concealed: 1,
            dtx_suppressed_frames: 1420,
            active_profile: "Wi-Fi FEC".to_owned(),
            fec_enabled: true,
            remote_output_latency_ms: 220,
            remote_manifest: None,
        };
        let snap_json = serde_json::to_string(&snap).unwrap();
        let snap_back: PeerLinkSnapshot = serde_json::from_str(&snap_json).unwrap();
        assert_eq!(snap_back, snap);
        assert_eq!(snap_back.remote_output_latency_ms, 220);
    }
}
