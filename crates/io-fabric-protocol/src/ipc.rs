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
    /// Gain/ducking in tenths of a dB (`0` = unity, `-60` = `-6.0 dB`).
    #[serde(default)]
    pub gain_tenths_db: i16,
    /// Enable silence suppression (DTX / 2 Hz keepalive) on outgoing audio streams.
    #[serde(default = "default_true")]
    pub dtx: bool,
    /// Preferred outgoing wire audio codec (`None` defaults to `PcmS16Le`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub codec: Option<AudioCodec>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_manifest: Option<CapabilityManifest>,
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
