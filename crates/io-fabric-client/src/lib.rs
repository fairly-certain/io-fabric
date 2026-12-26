//! Ultra-thin client library for embedding `io-fabric` daemon controls into desktop shells
//! (`plugged-in-desktop`, `somewhere-desktop`) and CLIs.
//!
//! Intentionally depends ONLY on `io-fabric-protocol`, `serde`, `serde_json`, and `thiserror`:
//! zero `quinn`, zero `rustls`, zero `aws-lc-rs`, zero `cpal`, zero `tokio`, zero UI.

#![forbid(unsafe_code)]

use io_fabric_protocol::{
    AudioCodec, AudioFormat, CapabilityManifest, DaemonRequest, DaemonResponse, DaemonStatus,
    EndpointDescriptor, EndpointDirection, EndpointId, EndpointKind, EndpointSelector,
    IPC_PROTOCOL_VERSION, LeaseId, MAX_IPC_LINE_BYTES, OsKind, PeerAudioSuspension, PeerId,
    PeerLinkSnapshot, PeerLinkSpec, PeerLinkState, RouteRule, RoutingPolicy, TrustedPeerRecord,
};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use thiserror::Error;

#[cfg(unix)]
use std::os::unix::net::UnixStream;

/// Errors returned by [`FabricClient`] implementations.
#[derive(Debug, Error)]
pub enum ClientError {
    #[error("daemon socket unavailable at {path}: {source}")]
    Connect {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("daemon returned error ({code}): {message}")]
    Remote { code: String, message: String },
    #[error("unexpected daemon response: {0}")]
    UnexpectedResponse(String),
    #[error("response exceeded {MAX_IPC_LINE_BYTES} byte safety cap")]
    ResponseTooLarge,
    #[error("unsafe socket path (symlink or non-socket): {0}")]
    UnsafeSocketPath(PathBuf),
}

/// Default per-user Unix socket path for the single-owner `io-fabric daemon`.
pub fn default_socket_path() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("IO_FABRIC_SOCKET")
        && !explicit.is_empty()
    {
        return Some(PathBuf::from(explicit));
    }
    if let Some(runtime) = std::env::var_os("XDG_RUNTIME_DIR")
        && !runtime.is_empty()
    {
        return Some(
            PathBuf::from(runtime)
                .join("io-fabric")
                .join("io-fabric.sock"),
        );
    }
    let home = std::env::var_os("HOME")?;
    Some(
        PathBuf::from(home)
            .join(".cache")
            .join("io-fabric")
            .join("io-fabric.sock"),
    )
}

/// High-level client trait implemented by both [`UnixFabricClient`] (real daemon)
/// and [`FakeFabricClient`] (deterministic headless Rune `--snap` / QA UI tests).
pub trait FabricClient: Send + Sync {
    /// Send a raw [`DaemonRequest`] and receive the typed [`DaemonResponse`].
    fn call(&self, req: &DaemonRequest) -> Result<DaemonResponse, ClientError>;

    /// Fetch the full live [`DaemonStatus`] snapshot.
    fn status(&self) -> Result<DaemonStatus, ClientError> {
        match self.call(&DaemonRequest::Status)? {
            DaemonResponse::Status { status } => Ok(*status),
            DaemonResponse::Error { code, message } => Err(ClientError::Remote { code, message }),
            other => Err(ClientError::UnexpectedResponse(format!("{other:?}"))),
        }
    }

    /// Re-probe local audio, camera, and Bluetooth peripherals immediately.
    fn refresh_devices(&self) -> Result<DaemonStatus, ClientError> {
        match self.call(&DaemonRequest::RefreshDevices)? {
            DaemonResponse::Status { status } => Ok(*status),
            DaemonResponse::Error { code, message } => Err(ClientError::Remote { code, message }),
            other => Err(ClientError::UnexpectedResponse(format!("{other:?}"))),
        }
    }

    /// Start or update a supervised auto-reconnecting peer link.
    fn connect_peer(&self, spec: PeerLinkSpec) -> Result<String, ClientError> {
        expect_ack(self.call(&DaemonRequest::ConnectPeer { spec })?)
    }

    /// Disconnect and stop supervising a peer link.
    fn disconnect_peer(&self, peer_id: PeerId) -> Result<String, ClientError> {
        expect_ack(self.call(&DaemonRequest::DisconnectPeer { peer_id })?)
    }

    /// Add or replace an arbitrary N-device [`RouteRule`].
    fn set_rule(&self, rule: RouteRule) -> Result<String, ClientError> {
        expect_ack(self.call(&DaemonRequest::SetRule { rule })?)
    }

    /// Remove a routing rule by ID.
    fn remove_rule(&self, rule_id: String) -> Result<String, ClientError> {
        expect_ack(self.call(&DaemonRequest::RemoveRule { rule_id })?)
    }

    /// Notify the daemon that user focus moved to `peer_id`.
    fn focus_peer(&self, peer_id: PeerId) -> Result<String, ClientError> {
        expect_ack(self.call(&DaemonRequest::FocusPeer { peer_id })?)
    }

    /// Mark an endpoint busy/idle (triggers per-rule auto-pinning for active calls).
    fn set_endpoint_busy(
        &self,
        peer_id: PeerId,
        endpoint_id: EndpointId,
        busy: bool,
    ) -> Result<String, ClientError> {
        expect_ack(self.call(&DaemonRequest::SetEndpointBusy {
            peer_id,
            endpoint_id,
            busy,
        })?)
    }

    /// Update live mix/ducking gain for a peer's audio track in tenths of a dB.
    fn set_track_gain(&self, peer_id: PeerId, gain_tenths_db: i16) -> Result<String, ClientError> {
        expect_ack(self.call(&DaemonRequest::SetTrackGain {
            peer_id,
            gain_tenths_db,
        })?)
    }

    /// Persist a peer's `ML-DSA-65` fingerprint in the local trust store.
    fn trust_peer(&self, record: TrustedPeerRecord) -> Result<String, ClientError> {
        expect_ack(self.call(&DaemonRequest::TrustPeer { record })?)
    }

    /// Revoke an active lease immediately.
    fn revoke_lease(&self, lease_id: LeaseId, reason: String) -> Result<String, ClientError> {
        expect_ack(self.call(&DaemonRequest::RevokeLease { lease_id, reason })?)
    }

    /// Temporarily suspend system-audio capture and playback for `peer_id` under `holder` for
    /// `ttl_ms` milliseconds (auto-resumes on TTL expiry or [`Self::resume_peer_audio`]).
    fn suspend_peer_audio(
        &self,
        peer_id: PeerId,
        holder: String,
        ttl_ms: u64,
    ) -> Result<String, ClientError> {
        expect_ack(self.call(&DaemonRequest::SuspendPeerAudio {
            peer_id,
            holder,
            ttl_ms,
            hold_until_disconnect: false,
        })?)
    }

    /// Release a previously acquired [`Self::suspend_peer_audio`] lease.
    fn resume_peer_audio(&self, peer_id: PeerId, holder: String) -> Result<String, ClientError> {
        expect_ack(self.call(&DaemonRequest::ResumePeerAudio { peer_id, holder })?)
    }
}

fn expect_ack(resp: DaemonResponse) -> Result<String, ClientError> {
    match resp {
        DaemonResponse::Ack { message } => Ok(message),
        DaemonResponse::Error { code, message } => Err(ClientError::Remote { code, message }),
        other => Err(ClientError::UnexpectedResponse(format!("{other:?}"))),
    }
}

/// Synchronous, bounded-timeout Unix domain socket client talking to `io-fabric daemon`.
#[derive(Clone, Debug)]
pub struct UnixFabricClient {
    socket_path: PathBuf,
    timeout: Duration,
}

impl UnixFabricClient {
    /// Connect to a specific Unix socket path with a 3-second default timeout.
    #[must_use]
    pub fn new(socket_path: PathBuf) -> Self {
        Self {
            socket_path,
            timeout: Duration::from_secs(3),
        }
    }

    /// Connect to the default per-user `io-fabric.sock`.
    pub fn default_user() -> Option<Self> {
        default_socket_path().map(Self::new)
    }

    /// Override per-RPC read/write timeout.
    #[must_use]
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Socket path targeted by this client.
    #[must_use]
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Acquire a crash-safe [`DaemonRequest::SuspendPeerAudio`] lease tied to an open Unix socket.
    ///
    /// Dropping the returned [`PeerAudioSuspensionGuard`] (or process exit) closes the Unix
    /// socket, causing the daemon to immediately resume `peer_id`'s audio without waiting for
    /// `ttl_ms` to expire.
    #[cfg(unix)]
    pub fn hold_peer_audio_suspension(
        &self,
        peer_id: PeerId,
        holder: String,
        ttl_ms: u64,
    ) -> Result<PeerAudioSuspensionGuard, ClientError> {
        let mut stream = self.connect_verified_stream()?;
        let req = DaemonRequest::SuspendPeerAudio {
            peer_id,
            holder,
            ttl_ms,
            hold_until_disconnect: true,
        };
        let mut payload = serde_json::to_vec(&req)?;
        payload.push(b'\n');
        stream.write_all(&payload)?;
        stream.flush()?;

        let mut line = Vec::new();
        let mut reader = BufReader::new((&mut stream).take((MAX_IPC_LINE_BYTES + 1) as u64));
        reader.read_until(b'\n', &mut line)?;
        if line.len() > MAX_IPC_LINE_BYTES {
            return Err(ClientError::ResponseTooLarge);
        }
        let resp: DaemonResponse = serde_json::from_slice(&line)?;
        let message = expect_ack(resp)?;
        Ok(PeerAudioSuspensionGuard {
            _stream: stream,
            message,
        })
    }

    #[cfg(unix)]
    fn connect_verified_stream(&self) -> Result<UnixStream, ClientError> {
        use std::os::unix::fs::FileTypeExt;

        let meta = std::fs::symlink_metadata(&self.socket_path).map_err(|source| {
            ClientError::Connect {
                path: self.socket_path.clone(),
                source,
            }
        })?;
        if meta.file_type().is_symlink() || !meta.file_type().is_socket() {
            return Err(ClientError::UnsafeSocketPath(self.socket_path.clone()));
        }

        let stream =
            UnixStream::connect(&self.socket_path).map_err(|source| ClientError::Connect {
                path: self.socket_path.clone(),
                source,
            })?;
        stream.set_read_timeout(Some(self.timeout))?;
        stream.set_write_timeout(Some(self.timeout))?;
        Ok(stream)
    }
}

/// RAII guard keeping a `SuspendPeerAudio` Unix socket open until dropped.
#[cfg(unix)]
#[derive(Debug)]
pub struct PeerAudioSuspensionGuard {
    _stream: UnixStream,
    message: String,
}

#[cfg(unix)]
impl PeerAudioSuspensionGuard {
    /// Daemon acknowledgement message received when acquiring the suspension lease.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

#[cfg(unix)]
impl FabricClient for UnixFabricClient {
    fn call(&self, req: &DaemonRequest) -> Result<DaemonResponse, ClientError> {
        let mut stream = self.connect_verified_stream()?;

        let mut payload = serde_json::to_vec(req)?;
        payload.push(b'\n');
        stream.write_all(&payload)?;
        stream.flush()?;

        let mut line = Vec::new();
        let mut reader = BufReader::new(stream.take((MAX_IPC_LINE_BYTES + 1) as u64));
        reader.read_until(b'\n', &mut line)?;
        if line.len() > MAX_IPC_LINE_BYTES {
            return Err(ClientError::ResponseTooLarge);
        }
        Ok(serde_json::from_slice(&line)?)
    }
}

/// Deterministic in-memory [`FabricClient`] for headless Rune `--snap` scenes and unit tests.
#[derive(Clone, Debug)]
pub struct FakeFabricClient {
    state: Arc<Mutex<DaemonStatus>>,
}

impl FakeFabricClient {
    /// Construct a fake client backed by an explicit [`DaemonStatus`] fixture.
    #[must_use]
    pub fn new(initial: DaemonStatus) -> Self {
        Self {
            state: Arc::new(Mutex::new(initial)),
        }
    }

    /// Pre-built realistic multi-device desk fixture (Linux `PipeWire` + Mac with 2 headsets,
    /// 3 mics, and an attached camera) for deterministic UI snapshot verification.
    #[must_use]
    pub fn sample_desk() -> Self {
        let linux_id = PeerId::new("actuallymaybe-linux").expect("valid peer");
        let mac_id = PeerId::new("mac").expect("valid peer");
        let local_manifest = CapabilityManifest {
            peer_id: linux_id.clone(),
            hostname: "actuallymaybe-linux".to_owned(),
            os: OsKind::Linux,
            endpoints: vec![
                EndpointDescriptor {
                    id: EndpointId::new("alsa_output.analog-stereo").expect("valid ep"),
                    label: "Ryzen HD Audio Analog Stereo".to_owned(),
                    kind: EndpointKind::AudioOut,
                    direction: EndpointDirection::Sink,
                    supports_virtual_injection: false,
                    audio_format: Some(AudioFormat {
                        sample_rate_hz: 48_000,
                        channels: 2,
                        codec: AudioCodec::Opus10ms,
                    }),
                    bluetooth_mac: None,
                    tags: vec!["desk-speakers".to_owned()],
                    is_default: true,
                },
                EndpointDescriptor {
                    id: EndpointId::new("io-fabric-mic").expect("valid ep"),
                    label: "IO Fabric Microphone".to_owned(),
                    kind: EndpointKind::AudioIn,
                    direction: EndpointDirection::Sink,
                    supports_virtual_injection: true,
                    audio_format: Some(AudioFormat {
                        sample_rate_hz: 48_000,
                        channels: 1,
                        codec: AudioCodec::Opus5ms,
                    }),
                    bluetooth_mac: None,
                    tags: vec!["virtual-mic".to_owned()],
                    is_default: false,
                },
            ],
            bluetooth_devices: vec![],
        };

        let mac_manifest = CapabilityManifest {
            peer_id: mac_id.clone(),
            hostname: "Micheals-MacBook-Pro.local".to_owned(),
            os: OsKind::MacOs,
            endpoints: vec![
                EndpointDescriptor {
                    id: EndpointId::new("wh-1000xm4-out").expect("valid ep"),
                    label: "WH-1000XM4".to_owned(),
                    kind: EndpointKind::AudioOut,
                    direction: EndpointDirection::Sink,
                    supports_virtual_injection: false,
                    audio_format: Some(AudioFormat {
                        sample_rate_hz: 44_100,
                        channels: 2,
                        codec: AudioCodec::Opus10ms,
                    }),
                    bluetooth_mac: Some("AA:BB:CC:DD:EE:01".to_owned()),
                    tags: vec!["headphones".to_owned()],
                    is_default: true,
                },
                EndpointDescriptor {
                    id: EndpointId::new("freebuds-7i-out").expect("valid ep"),
                    label: "HUAWEI FreeBuds 7i".to_owned(),
                    kind: EndpointKind::AudioOut,
                    direction: EndpointDirection::Sink,
                    supports_virtual_injection: false,
                    audio_format: Some(AudioFormat {
                        sample_rate_hz: 44_100,
                        channels: 2,
                        codec: AudioCodec::Opus10ms,
                    }),
                    bluetooth_mac: Some("AA:BB:CC:DD:EE:02".to_owned()),
                    tags: vec!["earbuds".to_owned()],
                    is_default: false,
                },
                EndpointDescriptor {
                    id: EndpointId::new("macbook-pro-mic").expect("valid ep"),
                    label: "MacBook Pro Microphone".to_owned(),
                    kind: EndpointKind::AudioIn,
                    direction: EndpointDirection::Source,
                    supports_virtual_injection: false,
                    audio_format: Some(AudioFormat {
                        sample_rate_hz: 48_000,
                        channels: 1,
                        codec: AudioCodec::Opus5ms,
                    }),
                    bluetooth_mac: None,
                    tags: vec!["primary-mic".to_owned()],
                    is_default: false,
                },
            ],
            bluetooth_devices: vec![],
        };

        Self::new(DaemonStatus {
            protocol_version: IPC_PROTOCOL_VERSION,
            local_fingerprint: "0".repeat(64),
            listen_addr: "0.0.0.0:45454".to_owned(),
            local_manifest,
            focused_peer: linux_id,
            peers: vec![PeerLinkSnapshot {
                peer_id: mac_id.clone(),
                remote_addr: "192.168.0.12:45454".to_owned(),
                fingerprint: Some("1".repeat(64)),
                state: PeerLinkState::Connected,
                rtt_ms: Some(6),
                tx_packets: 12_400,
                rx_packets: 12_398,
                audio_queued_frames: 1_680,
                audio_underruns: 0,
                audio_overruns: 0,
                audio_deadman: 0,
                mic_queued_frames: 720,
                mic_underruns: 0,
                mic_deadman: 0,
                gain_tenths_db: 0,
                reordered_recovered: 4,
                fec_recovered: 0,
                plc_concealed: 0,
                dtx_suppressed_frames: 1420,
                active_profile: "LAN PCM".to_owned(),
                fec_enabled: false,
                remote_output_latency_ms: 220,
                remote_manifest: Some(mac_manifest),
            }],
            trusted_peers: vec![TrustedPeerRecord {
                label: "mac".to_owned(),
                fingerprint: "1".repeat(64),
                default_addr: Some("192.168.0.12:45454".to_owned()),
            }],
            rules: vec![RouteRule {
                rule_id: "primary-mic".to_owned(),
                selector: EndpointSelector::exact(
                    mac_id,
                    EndpointId::new("macbook-pro-mic").expect("valid ep"),
                ),
                policy: RoutingPolicy::FollowFocusUnlessBusy,
            }],
            pinned_rules: BTreeMap::new(),
            active_call_clients: Vec::new(),
            active_leases: vec![],
            suspended_audio: Vec::new(),
        })
    }
}

impl FabricClient for FakeFabricClient {
    fn call(&self, req: &DaemonRequest) -> Result<DaemonResponse, ClientError> {
        let mut st = self.state.lock().map_err(|_| ClientError::Remote {
            code: "LOCK_POISONED".to_owned(),
            message: "fake client lock poisoned".to_owned(),
        })?;
        match req {
            DaemonRequest::Status | DaemonRequest::RefreshDevices => Ok(DaemonResponse::Status {
                status: Box::new(st.clone()),
            }),
            DaemonRequest::FocusPeer { peer_id } => {
                st.focused_peer = peer_id.clone();
                Ok(DaemonResponse::Ack {
                    message: format!("focused {peer_id}"),
                })
            }
            DaemonRequest::SetTrackGain {
                peer_id,
                gain_tenths_db,
            } => {
                if let Some(p) = st.peers.iter_mut().find(|p| &p.peer_id == peer_id) {
                    p.gain_tenths_db = *gain_tenths_db;
                }
                Ok(DaemonResponse::Ack {
                    message: format!("gain {peer_id} = {gain_tenths_db} tenths dB"),
                })
            }
            DaemonRequest::SetRule { rule } => {
                if let Some(existing) = st.rules.iter_mut().find(|r| r.rule_id == rule.rule_id) {
                    *existing = rule.clone();
                } else {
                    st.rules.push(rule.clone());
                }
                Ok(DaemonResponse::Ack {
                    message: format!("rule {} updated", rule.rule_id),
                })
            }
            DaemonRequest::RemoveRule { rule_id } => {
                st.rules.retain(|r| &r.rule_id != rule_id);
                st.pinned_rules.remove(rule_id);
                Ok(DaemonResponse::Ack {
                    message: format!("rule {rule_id} removed"),
                })
            }
            DaemonRequest::TrustPeer { record } => {
                st.trusted_peers.push(record.clone());
                Ok(DaemonResponse::Ack {
                    message: format!("trusted {}", record.label),
                })
            }
            DaemonRequest::ListTrustedPeers => Ok(DaemonResponse::TrustedPeers {
                peers: st.trusted_peers.clone(),
            }),
            DaemonRequest::ConnectPeer { spec } => {
                st.peers.retain(|p| p.peer_id != spec.peer_id);
                st.peers.push(PeerLinkSnapshot {
                    peer_id: spec.peer_id.clone(),
                    remote_addr: spec.addr.clone(),
                    fingerprint: spec.pin.clone(),
                    state: PeerLinkState::Connected,
                    rtt_ms: Some(5),
                    tx_packets: 0,
                    rx_packets: 0,
                    audio_queued_frames: 0,
                    audio_underruns: 0,
                    audio_overruns: 0,
                    audio_deadman: 0,
                    mic_queued_frames: 0,
                    mic_underruns: 0,
                    mic_deadman: 0,
                    gain_tenths_db: spec.gain_tenths_db,
                    reordered_recovered: 0,
                    fec_recovered: 0,
                    plc_concealed: 0,
                    dtx_suppressed_frames: 0,
                    active_profile: if spec.fec {
                        "Wi-Fi FEC".to_owned()
                    } else {
                        "LAN PCM".to_owned()
                    },
                    fec_enabled: spec.fec,
                    remote_output_latency_ms: 0,
                    remote_manifest: None,
                });
                Ok(DaemonResponse::Ack {
                    message: format!("connected {}", spec.peer_id),
                })
            }
            DaemonRequest::DisconnectPeer { peer_id } => {
                st.peers.retain(|p| &p.peer_id != peer_id);
                Ok(DaemonResponse::Ack {
                    message: format!("disconnected {peer_id}"),
                })
            }
            DaemonRequest::SetEndpointBusy {
                peer_id,
                endpoint_id,
                busy,
            } => {
                if *busy {
                    st.pinned_rules
                        .insert(endpoint_id.as_str().to_owned(), peer_id.clone());
                } else {
                    st.pinned_rules.remove(endpoint_id.as_str());
                }
                Ok(DaemonResponse::Ack {
                    message: format!("{peer_id}:{endpoint_id} busy={busy}"),
                })
            }
            DaemonRequest::RemoveTrustedPeer { fingerprint } => {
                st.trusted_peers.retain(|p| &p.fingerprint != fingerprint);
                Ok(DaemonResponse::Ack {
                    message: "removed trusted peer".to_owned(),
                })
            }
            DaemonRequest::RevokeLease { lease_id, .. } => {
                st.active_leases.retain(|l| l.id != *lease_id);
                Ok(DaemonResponse::Ack {
                    message: format!("revoked {lease_id}"),
                })
            }
            DaemonRequest::SuspendPeerAudio {
                peer_id,
                holder,
                ttl_ms,
                ..
            } => {
                let clean_holder = holder.trim();
                if clean_holder.is_empty() || clean_holder.len() > 128 {
                    return Ok(DaemonResponse::Error {
                        code: "INVALID_ARGUMENT".to_owned(),
                        message: "suspension holder must be 1..=128 bytes after trimming"
                            .to_owned(),
                    });
                }
                if *ttl_ms == 0 {
                    return Ok(DaemonResponse::Error {
                        code: "INVALID_ARGUMENT".to_owned(),
                        message: "suspension ttl_ms must be greater than 0".to_owned(),
                    });
                }
                let clamped_ms = (*ttl_ms).clamp(100, 300_000);
                st.suspended_audio
                    .retain(|s| !(&s.peer_id == peer_id && s.holder == clean_holder));
                st.suspended_audio.push(PeerAudioSuspension {
                    peer_id: peer_id.clone(),
                    holder: clean_holder.to_owned(),
                    remaining_ms: clamped_ms,
                });
                Ok(DaemonResponse::Ack {
                    message: format!(
                        "suspended audio for {peer_id} ({clean_holder}, {clamped_ms}ms)"
                    ),
                })
            }
            DaemonRequest::ResumePeerAudio { peer_id, holder } => {
                let clean_holder = holder.trim();
                st.suspended_audio
                    .retain(|s| !(&s.peer_id == peer_id && s.holder == clean_holder));
                Ok(DaemonResponse::Ack {
                    message: format!("resumed audio for {peer_id} ({clean_holder})"),
                })
            }
            DaemonRequest::Shutdown => Ok(DaemonResponse::Ack {
                message: "shutdown".to_owned(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fake_client_supports_ui_snapshot_and_mutations() {
        let client = FakeFabricClient::sample_desk();
        let st = client.status().unwrap();
        assert_eq!(st.peers.len(), 1);
        assert_eq!(st.peers[0].peer_id.as_str(), "mac");
        assert_eq!(st.peers[0].remote_output_latency_ms, 220);

        let mac = PeerId::new("mac").unwrap();
        client.set_track_gain(mac.clone(), -60).unwrap();
        client.focus_peer(mac.clone()).unwrap();

        let after = client.status().unwrap();
        assert_eq!(after.focused_peer, mac);
        assert_eq!(after.peers[0].gain_tenths_db, -60);
    }
}
