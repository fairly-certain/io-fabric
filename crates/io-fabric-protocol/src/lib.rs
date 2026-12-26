//! Pure wire contracts, capability manifests, attenuated lease specifications,
//! spatial topology types, and deterministic route actions for `io-fabric`.
//!
//! Zero filesystem, network, OS, or wall-clock I/O.

#![forbid(unsafe_code)]

pub mod ipc;

pub use ipc::{
    DaemonRequest, DaemonResponse, DaemonStatus, IPC_PROTOCOL_VERSION, MAX_IPC_LINE_BYTES,
    PeerAudioSuspension, PeerLinkSnapshot, PeerLinkSpec, PeerLinkState, TrustedPeerRecord,
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt;
use thiserror::Error;

/// Stable cryptographic or logical peer identifier inside a personal device mesh.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PeerId(String);

impl PeerId {
    /// Construct a validated peer identifier (non-empty, ASCII graph chars, <= 128 bytes).
    pub fn new(raw: impl Into<String>) -> Result<Self, ProtocolError> {
        let s = raw.into();
        if s.is_empty()
            || s.len() > 128
            || !s
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.:".contains(&b))
        {
            return Err(ProtocolError::InvalidIdentifier {
                field: "peer_id",
                value: s,
            });
        }
        Ok(Self(s))
    }

    /// Borrow the underlying string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for PeerId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Stable identifier for a single peripheral endpoint on a peer.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EndpointId(String);

impl EndpointId {
    /// Construct a validated endpoint identifier (non-empty, safe chars, <= 255 bytes).
    pub fn new(raw: impl Into<String>) -> Result<Self, ProtocolError> {
        let s = raw.into();
        if s.is_empty()
            || s.len() > 255
            || s.starts_with('-')
            || !s
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.:/".contains(&b))
        {
            return Err(ProtocolError::InvalidIdentifier {
                field: "endpoint_id",
                value: s,
            });
        }
        Ok(Self(s))
    }

    /// Borrow the underlying string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for EndpointId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Monotonic lease identifier issued by the local deterministic arbiter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LeaseId(pub u64);

impl fmt::Display for LeaseId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "lease-{}", self.0)
    }
}

/// Monotonic focus/routing epoch used to fence stale events and prevent races.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct Epoch(pub u64);

impl Epoch {
    /// Return the next strictly greater epoch.
    #[must_use]
    pub const fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }
}

/// Operating system or runtime environment of a peer, used by the handoff planner
/// to respect hard OS ceilings (for example iPadOS virtual-mic restrictions).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OsKind {
    Linux,
    MacOs,
    IPadOs,
    IOs,
    Android,
    UsbBridge,
    Sandbox,
}

impl OsKind {
    /// Whether this OS permits installing/running a system-wide software virtual microphone.
    pub const fn supports_software_virtual_mic(self) -> bool {
        matches!(
            self,
            Self::Linux | Self::MacOs | Self::UsbBridge | Self::Sandbox
        )
    }

    /// Whether this OS allows mixing arbitrary peer audio over QUIC in the background
    /// without fighting native DRM/FaceTime exclusive output ownership.
    pub const fn supports_system_audio_capture(self) -> bool {
        matches!(
            self,
            Self::Linux | Self::MacOs | Self::UsbBridge | Self::Sandbox
        )
    }
}

/// Typed peripheral / I/O endpoint category.
///
/// Open-ended via [`EndpointKind::Custom`] so arbitrary devices (foot pedals,
/// capture cards, sensors, multi-camera rigs) never hit a closed enum wall.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EndpointKind {
    AudioOut,
    AudioIn,
    Camera,
    HidPointer,
    HidKeyboard,
    HidTouchpad,
    Clipboard,
    VirtualFs,
    Midi2,
    BiometricAuth,
    BluetoothActuator,
    UsbGadgetBridge,
    SemanticTap,
    Custom(String),
}

/// Dataflow direction of an endpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EndpointDirection {
    Source,
    Sink,
    Duplex,
}

/// Supported audio wire codecs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioCodec {
    Opus5ms,
    Opus10ms,
    PcmS16Le,
    ImaAdpcm,
}

/// Audio format capability of an endpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AudioFormat {
    pub sample_rate_hz: u32,
    pub channels: u8,
    pub codec: AudioCodec,
}

/// Bluetooth device advertised by a peer's local radio stack.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BluetoothDeviceInfo {
    pub mac_address: String,
    pub name: String,
    pub connected: bool,
    pub multipoint: bool,
    pub supports_a2dp: bool,
    pub supports_hfp: bool,
}

/// Single peripheral endpoint advertised in a peer's capability manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EndpointDescriptor {
    pub id: EndpointId,
    pub label: String,
    pub kind: EndpointKind,
    pub direction: EndpointDirection,
    /// True if this endpoint can inject into the OS (e.g. `PipeWire` virtual mic,
    /// `CoreAudio` HAL driver, or USB-C UAC2 gadget bridge).
    pub supports_virtual_injection: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_format: Option<AudioFormat>,
    /// Optional Bluetooth MAC address if this audio endpoint is backed by a BT headset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bluetooth_mac: Option<String>,
    /// Arbitrary user or hardware tags (e.g. `["desk-cam", "top-down"]`, `["boom-mic"]`)
    /// so peers with multiple similar devices can be selected without hardcoding.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    pub is_default: bool,
}

/// Non-dogmatic selector matching zero, one, or many endpoints across any combination of peers.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EndpointSelector {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peer: Option<PeerId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_id: Option<EndpointId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<EndpointKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label_contains: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_tags: Vec<String>,
    #[serde(default)]
    pub default_only: bool,
}

impl EndpointSelector {
    /// Select one exact `(peer, endpoint_id)` pair.
    pub fn exact(peer: PeerId, endpoint_id: EndpointId) -> Self {
        Self {
            peer: Some(peer),
            endpoint_id: Some(endpoint_id),
            ..Self::default()
        }
    }

    /// Select all endpoints of `kind` across the mesh.
    pub fn by_kind(kind: EndpointKind) -> Self {
        Self {
            kind: Some(kind),
            ..Self::default()
        }
    }

    /// Check whether `(peer, descriptor)` matches every constraint on this selector.
    pub fn matches(&self, peer: &PeerId, ep: &EndpointDescriptor) -> bool {
        if let Some(p) = &self.peer
            && p != peer
        {
            return false;
        }
        if let Some(id) = &self.endpoint_id
            && id != &ep.id
        {
            return false;
        }
        if let Some(kind) = &self.kind
            && kind != &ep.kind
        {
            return false;
        }
        if let Some(needle) = &self.label_contains
            && !ep
                .label
                .to_ascii_lowercase()
                .contains(&needle.to_ascii_lowercase())
        {
            return false;
        }
        if !self
            .required_tags
            .iter()
            .all(|tag| ep.tags.iter().any(|t| t.eq_ignore_ascii_case(tag)))
        {
            return false;
        }
        if self.default_only && !ep.is_default {
            return false;
        }
        true
    }
}

/// Full capability snapshot advertised by a peer to the fabric arbiter.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityManifest {
    pub peer_id: PeerId,
    pub hostname: String,
    pub os: OsKind,
    pub endpoints: Vec<EndpointDescriptor>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bluetooth_devices: Vec<BluetoothDeviceInfo>,
}

/// Display/spatial edge connecting two peers in the N-peer desk graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpatialEdge {
    Left,
    Right,
    Top,
    Bottom,
}

impl SpatialEdge {
    /// Return the mirror edge on the neighbouring peer.
    #[must_use]
    pub const fn opposite(self) -> Self {
        match self {
            Self::Left => Self::Right,
            Self::Right => Self::Left,
            Self::Top => Self::Bottom,
            Self::Bottom => Self::Top,
        }
    }
}

/// Directed edge link between two peers in the spatial focus graph.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdjacencyLink {
    pub from: PeerId,
    pub edge: SpatialEdge,
    pub to: PeerId,
}

/// Per-rule routing policy (independent for every endpoint or group of endpoints).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum RoutingPolicy {
    /// Mix all active peer audio streams into the anchor output, optionally ducking
    /// unfocused machines by `duck_unfocused_db` (stored as tenths of a dB, e.g. -80 = -8.0 dB).
    MixAll { duck_unfocused_tenths_db: i16 },
    /// Move the endpoint immediately whenever cursor/keyboard focus changes.
    FollowFocus,
    /// Follow cursor focus when idle, but auto-pin this specific rule when an active call
    /// or recording holds the endpoint so glancing at another monitor never hijacks it.
    FollowFocusUnlessBusy,
    /// Pin this rule strictly to one or more explicit target peers (N-to-M fan-out).
    Pinned { targets: Vec<PeerId> },
    /// Elect the highest-clarity physical microphone across nearby devices per utterance.
    AutoBestMic,
}

/// Flexible routing rule binding any matching endpoint(s) to a routing policy.
///
/// Users can attach arbitrarily many rules (for example two independent microphones,
/// five cameras routed to different sinks, or zero keyboards).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouteRule {
    pub rule_id: String,
    pub selector: EndpointSelector,
    pub policy: RoutingPolicy,
}

/// Whether raw media frames or only local semantic extractions may leave the source peer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaPrivacyMode {
    /// Raw PCM/Opus/video frames cross the encrypted peer link.
    Raw,
    /// Raw frames stay in local RAM; only typed semantic events (e.g. redacted transcript)
    /// cross the boundary (`CaMeL` provenance boundary).
    SemanticOnly,
}

/// Network egress boundary enforced by the arbiter on a lease.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "scope", rename_all = "snake_case")]
pub enum EgressScope {
    LocalMeshOnly,
    NamedPeers { peers: Vec<PeerId> },
}

/// Declarative, attenuated, TTL-bounded lease specification (Jini + Biscuit + Qubes semantics).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaseSpec {
    pub source_peer: PeerId,
    pub source_endpoint: EndpointId,
    pub sink_peer: PeerId,
    pub sink_endpoint: EndpointId,
    pub kind: EndpointKind,
    /// Time-to-live in milliseconds (must be > 0 and bounded).
    pub ttl_ms: u64,
    pub privacy: MediaPrivacyMode,
    /// Remaining re-delegation hops (`0` means non-delegable).
    pub max_redelegation: u8,
    pub egress: EgressScope,
}

impl LeaseSpec {
    /// Maximum allowed single lease TTL (24 hours) to guarantee no eternal ambient authority.
    pub const MAX_TTL_MS: u64 = 24 * 60 * 60 * 1_000;

    /// Validate structural invariants on a lease request.
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.ttl_ms == 0 || self.ttl_ms > Self::MAX_TTL_MS {
            return Err(ProtocolError::InvalidTtl {
                ttl_ms: self.ttl_ms,
                max_ttl_ms: Self::MAX_TTL_MS,
            });
        }
        Ok(())
    }

    /// Enforce strict attenuation when a holder delegates a sub-lease to another peer or agent.
    ///
    /// A child lease may only narrow scope:
    /// - Same source/sink/kind identity
    /// - Strictly smaller `max_redelegation` (parent must be > 0)
    /// - Equal or shorter `ttl_ms`
    /// - Equal or stricter privacy (`Raw -> SemanticOnly` allowed; `SemanticOnly -> Raw` forbidden)
    /// - Equal or narrower egress (`LocalMeshOnly -> NamedPeers` allowed; widening forbidden)
    pub fn can_attenuate_to(&self, child: &Self) -> Result<(), ProtocolError> {
        self.validate()?;
        child.validate()?;

        if self.max_redelegation == 0 || child.max_redelegation >= self.max_redelegation {
            return Err(ProtocolError::AttenuationViolation(
                "child max_redelegation must be strictly lower than parent",
            ));
        }
        if self.source_peer != child.source_peer
            || self.source_endpoint != child.source_endpoint
            || self.sink_peer != child.sink_peer
            || self.sink_endpoint != child.sink_endpoint
            || self.kind != child.kind
        {
            return Err(ProtocolError::AttenuationViolation(
                "child lease cannot alter source, sink, or endpoint kind",
            ));
        }
        if child.ttl_ms > self.ttl_ms {
            return Err(ProtocolError::AttenuationViolation(
                "child TTL cannot exceed parent TTL",
            ));
        }
        if self.privacy == MediaPrivacyMode::SemanticOnly && child.privacy == MediaPrivacyMode::Raw
        {
            return Err(ProtocolError::AttenuationViolation(
                "cannot widen SemanticOnly lease to Raw media",
            ));
        }
        match (&self.egress, &child.egress) {
            (EgressScope::LocalMeshOnly, _) => {}
            (EgressScope::NamedPeers { .. }, EgressScope::LocalMeshOnly) => {
                return Err(ProtocolError::AttenuationViolation(
                    "cannot widen NamedPeers egress to LocalMeshOnly",
                ));
            }
            (
                EgressScope::NamedPeers { peers: parent_p },
                EgressScope::NamedPeers { peers: child_p },
            ) => {
                if !child_p.iter().all(|p| parent_p.contains(p)) {
                    return Err(ProtocolError::AttenuationViolation(
                        "child NamedPeers must be a subset of parent NamedPeers",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Derive a deterministic 32-byte track binding digest for a lease and session nonce.
    pub fn track_binding_digest(&self, lease_id: LeaseId, epoch: Epoch) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"io-fabric/lease-track/v1");
        hasher.update(lease_id.0.to_le_bytes());
        hasher.update(epoch.0.to_le_bytes());
        hasher.update(self.source_peer.as_str().as_bytes());
        hasher.update(b"|");
        hasher.update(self.source_endpoint.as_str().as_bytes());
        hasher.update(b"->");
        hasher.update(self.sink_peer.as_str().as_bytes());
        hasher.update(b"|");
        hasher.update(self.sink_endpoint.as_str().as_bytes());
        hasher.finalize().into()
    }
}

/// Active lease record stored in the deterministic arbiter.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveLease {
    pub id: LeaseId,
    pub spec: LeaseSpec,
    pub granted_at_ms: u64,
    pub expires_at_ms: u64,
    pub epoch: Epoch,
}

/// Three-tier physical/virtual mechanism selected by the handoff planner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HandoffTier {
    /// Tier 0: Instant (<10 ms) Opus/PCM stream over mutually pinned QUIC.
    VirtualQuicPatch,
    /// Tier 1: Orchestrated Bluetooth radio yield/connect swap (native iPadOS DRM / `FaceTime`).
    BluetoothRadioSwap,
    /// Tier 2: Driverless USB-C `libcomposite` UAC2+HID hardware bridge.
    UsbGadgetBridge,
}

/// Live signal telemetry from one candidate physical microphone for `AutoBestMic` arbitration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MicSignalReport {
    pub peer_id: PeerId,
    pub endpoint_id: EndpointId,
    pub vad_active: bool,
    /// Estimated signal-to-noise ratio in tenths of a dB (e.g. `245` = `24.5 dB`).
    pub snr_tenths_db: i16,
    /// Measured one-way LAN/mesh latency in milliseconds.
    pub latency_ms: u16,
    pub observed_at_ms: u64,
}

/// Deterministic actuator command emitted by `io-fabric-arbiter` to the media/hardware plane.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum RouteAction {
    AttachQuicPatch {
        lease_id: LeaseId,
        epoch: Epoch,
        source_peer: PeerId,
        source_endpoint: EndpointId,
        sink_peer: PeerId,
        sink_endpoint: EndpointId,
        kind: EndpointKind,
        privacy: MediaPrivacyMode,
    },
    DetachQuicPatch {
        lease_id: LeaseId,
        reason: String,
    },
    SetMixGain {
        peer_id: PeerId,
        endpoint_id: EndpointId,
        gain_tenths_db: i16,
    },
    TriggerBluetoothYield {
        from_peer: PeerId,
        bluetooth_mac: String,
        to_peer: PeerId,
    },
    TriggerBluetoothConnect {
        target_peer: PeerId,
        bluetooth_mac: String,
        prefer_a2dp_only: bool,
    },
    AttachUsbGadgetBridge {
        bridge_peer: PeerId,
        target_peer: PeerId,
        kind: EndpointKind,
    },
    SetHardwareIndicator {
        peer_id: PeerId,
        kind: EndpointKind,
        active: bool,
        pinned: bool,
        label: String,
    },
}

/// Wire protocol and validation errors.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ProtocolError {
    #[error("invalid {field}: {value:?}")]
    InvalidIdentifier { field: &'static str, value: String },
    #[error("invalid lease TTL {ttl_ms} ms (must be 1..={max_ttl_ms} ms)")]
    InvalidTtl { ttl_ms: u64, max_ttl_ms: u64 },
    #[error("lease attenuation violation: {0}")]
    AttenuationViolation(&'static str),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_lease() -> LeaseSpec {
        LeaseSpec {
            source_peer: PeerId::new("mac").unwrap(),
            source_endpoint: EndpointId::new("macbook-pro-mic").unwrap(),
            sink_peer: PeerId::new("actuallymaybe-linux").unwrap(),
            sink_endpoint: EndpointId::new("io-fabric-virtual-mic").unwrap(),
            kind: EndpointKind::AudioIn,
            ttl_ms: 60_000,
            privacy: MediaPrivacyMode::Raw,
            max_redelegation: 2,
            egress: EgressScope::LocalMeshOnly,
        }
    }

    #[test]
    fn identifier_validation_rejects_unsafe_values() {
        assert!(PeerId::new("").is_err());
        assert!(PeerId::new("bad peer").is_err());
        assert!(EndpointId::new("-leading-dash").is_err());
        assert!(EndpointId::new("alsa_output.pci-0000_c4_00.6.analog-stereo").is_ok());
    }

    #[test]
    fn lease_attenuation_allows_narrowing_and_rejects_widening() {
        let parent = sample_lease();
        let valid_child = LeaseSpec {
            ttl_ms: 30_000,
            privacy: MediaPrivacyMode::SemanticOnly,
            max_redelegation: 1,
            egress: EgressScope::NamedPeers {
                peers: vec![PeerId::new("actuallymaybe-linux").unwrap()],
            },
            ..parent.clone()
        };
        assert!(parent.can_attenuate_to(&valid_child).is_ok());

        // Widening TTL must fail.
        let longer_ttl = LeaseSpec {
            ttl_ms: 120_000,
            max_redelegation: 1,
            ..parent.clone()
        };
        assert!(parent.can_attenuate_to(&longer_ttl).is_err());

        // Widening SemanticOnly back to Raw must fail.
        let widened_privacy = LeaseSpec {
            privacy: MediaPrivacyMode::Raw,
            max_redelegation: 0,
            ..valid_child.clone()
        };
        assert!(valid_child.can_attenuate_to(&widened_privacy).is_err());

        // Non-decreasing redelegation depth must fail.
        let same_depth = LeaseSpec {
            max_redelegation: 2,
            ..parent.clone()
        };
        assert!(parent.can_attenuate_to(&same_depth).is_err());
    }

    #[test]
    fn spatial_edge_opposite_is_involutive() {
        for edge in [
            SpatialEdge::Left,
            SpatialEdge::Right,
            SpatialEdge::Top,
            SpatialEdge::Bottom,
        ] {
            assert_eq!(edge.opposite().opposite(), edge);
        }
    }

    #[test]
    fn os_capabilities_reflect_ipados_virtual_mic_ceiling() {
        assert!(OsKind::Linux.supports_software_virtual_mic());
        assert!(OsKind::MacOs.supports_software_virtual_mic());
        assert!(OsKind::UsbBridge.supports_software_virtual_mic());
        assert!(!OsKind::IPadOs.supports_software_virtual_mic());
        assert!(!OsKind::IOs.supports_software_virtual_mic());
    }
}
