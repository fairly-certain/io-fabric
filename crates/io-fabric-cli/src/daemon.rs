//! Single-owner local `io-fabric daemon`:
//! - Durable `ML-DSA-65` identity (`FileIdentityStore`) & `TrustStore`
//! - `0600` local Unix socket IPC (`io-fabric.sock`) for `plugged-in-desktop`,
//!   `somewhere-desktop`, and CLI control
//! - Supervised auto-reconnecting peer links (sleep/wake/Wi-Fi recovery)
//! - Periodic & on-demand hot-plug peripheral discovery

use crate::live::{LivePatchConfig, run_connected_session};
use io_fabric_actuators::discover_local_manifest_full;
#[cfg(target_os = "linux")]
use io_fabric_actuators::{AudioWatchEvent, LinuxAudioWatcher};
#[cfg(any(target_os = "linux", target_os = "macos"))]
use io_fabric_actuators::{discover_local_audio_endpoints, discover_local_bluetooth_devices};
use io_fabric_arbiter::LeaseArbiter;
use io_fabric_audio::AudioCodec as WireAudioCodec;
use io_fabric_client::default_socket_path;
use io_fabric_protocol::{
    AudioCodec, CapabilityManifest, DaemonRequest, DaemonResponse, DaemonStatus,
    IPC_PROTOCOL_VERSION, MAX_IPC_LINE_BYTES, OsKind, PeerId, PeerLinkSnapshot, PeerLinkSpec,
    PeerLinkState,
};
#[cfg(any(target_os = "linux", target_os = "macos"))]
use io_fabric_protocol::{BluetoothDeviceInfo, EndpointDescriptor};
use io_fabric_transport::{
    ControlMessage, FileIdentityStore, LinkStore, NodeFingerprint, PeerPinPolicy, QuicPeer,
    TrustStore, default_config_dir,
};
use std::collections::BTreeMap;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{Mutex, Notify};
use tokio::task::JoinHandle;

#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, PermissionsExt};

/// Runtime options for `io-fabric daemon`.
#[derive(Clone, Debug)]
pub(crate) struct DaemonConfig {
    pub(crate) bind_addr: SocketAddr,
    pub(crate) config_dir: Option<PathBuf>,
    pub(crate) socket_path: Option<PathBuf>,
    pub(crate) allow_untrusted: bool,
    pub(crate) accept_virtual_mic: bool,
    pub(crate) accept_capture_system_audio: bool,
}

struct ManagedPeer {
    snapshot: PeerLinkSnapshot,
    cancel: Arc<AtomicBool>,
    task: JoinHandle<()>,
}

struct DaemonState {
    local_fingerprint: String,
    listen_addr: String,
    local_manifest: CapabilityManifest,
    arbiter: LeaseArbiter,
    trust_store: TrustStore,
    link_store: LinkStore,
    allowlist: Arc<RwLock<Vec<NodeFingerprint>>>,
    peers: BTreeMap<PeerId, ManagedPeer>,
    quic: Arc<QuicPeer>,
    shutdown: Arc<Notify>,
}

impl DaemonState {
    fn snapshot(&self) -> DaemonStatus {
        let trusted_peers = self.trust_store.load().unwrap_or_default();
        let peers = self.peers.values().map(|p| p.snapshot.clone()).collect();
        DaemonStatus {
            protocol_version: IPC_PROTOCOL_VERSION,
            local_fingerprint: self.local_fingerprint.clone(),
            listen_addr: self.listen_addr.clone(),
            local_manifest: self.local_manifest.clone(),
            focused_peer: self.arbiter.focus_graph().focused().clone(),
            peers,
            trusted_peers,
            rules: self.arbiter.rules().to_vec(),
            pinned_rules: self.arbiter.pinned_rules().clone(),
            active_leases: Vec::new(),
        }
    }

    fn apply_local_manifest(&mut self, manifest: CapabilityManifest) {
        self.arbiter.register_manifest(manifest.clone());
        self.local_manifest = manifest;
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    fn apply_local_audio_endpoints(&mut self, endpoints: Vec<EndpointDescriptor>) {
        self.local_manifest.endpoints = endpoints;
        self.arbiter.register_manifest(self.local_manifest.clone());
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    fn apply_local_bluetooth_devices(&mut self, bluetooth_devices: Vec<BluetoothDeviceInfo>) {
        self.local_manifest.bluetooth_devices = bluetooth_devices;
        self.arbiter.register_manifest(self.local_manifest.clone());
    }

    fn sync_allowlist(&self) {
        if let Ok(fps) = self.trust_store.fingerprints()
            && let Ok(mut guard) = self.allowlist.write()
        {
            *guard = fps;
        }
    }
}

struct SocketCleanupGuard(PathBuf);

impl Drop for SocketCleanupGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Start the single-owner local daemon until Ctrl-C or `DaemonRequest::Shutdown`.
pub(crate) async fn run_daemon(cfg: DaemonConfig) -> Result<(), String> {
    let config_dir = match cfg.config_dir {
        Some(dir) => dir,
        None => default_config_dir().map_err(|e| e.to_string())?,
    };
    let socket_path = match cfg.socket_path {
        Some(path) => path,
        None => default_socket_path().ok_or_else(|| {
            "cannot resolve default io-fabric socket path (HOME unset)".to_owned()
        })?,
    };

    let id_store = FileIdentityStore::in_dir(&config_dir);
    let identity = id_store.load_or_generate().map_err(|e| e.to_string())?;
    let local_fp = identity.fingerprint().to_hex();

    let trust_store = TrustStore::in_dir(&config_dir);
    let initial_fps = trust_store.fingerprints().map_err(|e| e.to_string())?;
    let allowlist = Arc::new(RwLock::new(initial_fps));

    let link_store = LinkStore::in_dir(&config_dir);
    let saved_links = link_store
        .load()
        .map_err(|e| format!("failed to load persisted links: {e}"))?;
    let restored_count = saved_links.len();

    let pin_policy = if cfg.allow_untrusted {
        PeerPinPolicy::AnyMlDsa65Rpk
    } else {
        PeerPinPolicy::AllowList(Arc::clone(&allowlist))
    };

    let quic = Arc::new(
        QuicPeer::bind_with_identity(cfg.bind_addr, identity, pin_policy)
            .map_err(|e| e.to_string())?,
    );
    let listen_addr = quic.local_addr().map_err(|e| e.to_string())?.to_string();

    let (listener, _socket_guard) = bind_private_unix_socket(&socket_path)?;

    let local_manifest = tokio::task::spawn_blocking(|| discover_local_manifest_full(None))
        .await
        .ok()
        .and_then(Result::ok)
        .unwrap_or_else(|| CapabilityManifest {
            peer_id: PeerId::new("local-peer").expect("valid peer"),
            hostname: "local-peer".to_owned(),
            os: if cfg!(target_os = "macos") {
                OsKind::MacOs
            } else {
                OsKind::Linux
            },
            endpoints: Vec::new(),
            bluetooth_devices: Vec::new(),
        });
    let mut arbiter = LeaseArbiter::new(local_manifest.peer_id.clone());
    arbiter.register_manifest(local_manifest.clone());

    let shutdown = Arc::new(Notify::new());
    let state = Arc::new(Mutex::new(DaemonState {
        local_fingerprint: local_fp.clone(),
        listen_addr: listen_addr.clone(),
        local_manifest,
        arbiter,
        trust_store,
        link_store,
        allowlist,
        peers: BTreeMap::new(),
        quic: Arc::clone(&quic),
        shutdown: Arc::clone(&shutdown),
    }));

    {
        let mut guard = state.lock().await;
        for spec in saved_links {
            install_supervised_peer_locked(&mut guard, &state, spec);
        }
    }

    println!("io-fabric daemon listening:");
    println!("  QUIC:        {listen_addr}");
    println!("  Socket:      {}", socket_path.display());
    println!("  Fingerprint: {local_fp}");
    println!("  Config dir:  {}", config_dir.display());
    println!("  Restored:    {restored_count} link(s)");

    // 1. Event-driven / off-lock hot-plug local device watcher.
    let (watch_stop_tx, watch_stop_rx) = tokio::sync::oneshot::channel();
    let mut watch_task = spawn_local_device_watcher(Arc::clone(&state), watch_stop_rx);

    // 2. Incoming QUIC peer acceptor loop.
    let accept_quic = Arc::clone(&quic);
    let accept_state = Arc::clone(&state);
    let accept_vmic = cfg.accept_virtual_mic;
    let accept_sys_audio = cfg.accept_capture_system_audio;
    let accept_task = tokio::spawn(async move {
        loop {
            let Ok(conn) = accept_quic.accept().await else {
                break;
            };
            let st = Arc::clone(&accept_state);
            tokio::spawn(async move {
                handle_inbound_quic(conn, st, accept_sys_audio, accept_vmic).await;
            });
        }
    });

    // 3. Main loop: Unix IPC accept + Ctrl-C / RPC Shutdown.
    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                println!("\nio-fabric daemon shutting down (Ctrl-C)...");
                break;
            }
            () = shutdown.notified() => {
                println!("io-fabric daemon shutting down (RPC)...");
                break;
            }
            accepted = listener.accept() => {
                if let Ok((stream, _)) = accepted {
                    let st = Arc::clone(&state);
                    tokio::spawn(async move {
                        handle_ipc_client(stream, st).await;
                    });
                }
            }
        }
    }

    shutdown.notify_waiters();
    let _ = watch_stop_tx.send(());
    if tokio::time::timeout(Duration::from_secs(3), &mut watch_task)
        .await
        .is_err()
    {
        watch_task.abort();
    }
    accept_task.abort();
    {
        let mut guard = state.lock().await;
        for (_, peer) in std::mem::take(&mut guard.peers) {
            peer.cancel.store(true, Ordering::Release);
            peer.task.abort();
        }
    }
    quic.close();
    Ok(())
}

async fn handle_inbound_quic(
    conn: io_fabric_transport::FabricConnection,
    state: Arc<Mutex<DaemonState>>,
    capture_system_audio: bool,
    virtual_mic: bool,
) {
    let remote_fp = conn.peer_fingerprint().to_hex();
    let remote_addr = conn.remote_address().to_string();
    let Ok((mut ctrl_tx, mut ctrl_rx)) = conn.accept_control_stream().await else {
        return;
    };

    let local_manifest = state.lock().await.local_manifest.clone();
    let _ = ctrl_tx
        .send(&ControlMessage::Hello {
            manifest: local_manifest,
        })
        .await;

    let remote_manifest = match ctrl_rx.recv().await {
        Ok(ControlMessage::Hello { manifest }) => Some(manifest),
        _ => None,
    };
    let peer_id = remote_manifest.as_ref().map_or_else(
        || PeerId::new(format!("peer-{}", &remote_fp[..12])).expect("valid peer"),
        |m| m.peer_id.clone(),
    );

    if let Some(m) = &remote_manifest {
        state.lock().await.arbiter.register_manifest(m.clone());
    }

    let cancel = Arc::new(AtomicBool::new(false));
    let snapshot = PeerLinkSnapshot {
        peer_id: peer_id.clone(),
        remote_addr,
        fingerprint: Some(remote_fp),
        state: PeerLinkState::Connected,
        rtt_ms: Some(conn.rtt().as_millis() as u32),
        tx_packets: 0,
        rx_packets: 0,
        audio_queued_frames: 0,
        audio_underruns: 0,
        audio_overruns: 0,
        audio_deadman: 0,
        mic_queued_frames: 0,
        mic_underruns: 0,
        mic_deadman: 0,
        gain_tenths_db: 0,
        remote_manifest,
    };

    let cfg = LivePatchConfig {
        pin: None,
        capture_system_audio,
        system_audio_target: None,
        send_mic: false,
        mic_device: None,
        play_remote_audio: false,
        out_device: None,
        virtual_mic,
        remote_audio_gain_tenths_db: 0,
        dtx: true,
        fec: false,
        codec: WireAudioCodec::Pcm16,
        test_tone: false,
        ttl_secs: 0,
    };

    let cancel_session = Arc::clone(&cancel);
    let st_update = Arc::clone(&state);
    let pid_update = peer_id.clone();
    let task = tokio::spawn(async move {
        let _ = run_connected_session(conn, cfg, Some(cancel_session), move |stats| {
            let st_c = Arc::clone(&st_update);
            let pid_c = pid_update.clone();
            tokio::spawn(async move {
                let mut guard = st_c.lock().await;
                if let Some(entry) = guard.peers.get_mut(&pid_c) {
                    entry.snapshot.rtt_ms = Some(stats.rtt_ms);
                    entry.snapshot.tx_packets = stats.tx_packets;
                    entry.snapshot.rx_packets = stats.rx_packets;
                    entry.snapshot.audio_queued_frames = stats.audio.queued_frames;
                    entry.snapshot.audio_underruns = stats.audio.underruns;
                    entry.snapshot.audio_overruns = stats.audio.overruns;
                    entry.snapshot.audio_deadman = stats.audio.deadman_silenced;
                    entry.snapshot.mic_queued_frames = stats.mic.queued_frames;
                    entry.snapshot.mic_underruns = stats.mic.underruns;
                    entry.snapshot.mic_deadman = stats.mic.deadman_silenced;
                }
            });
        })
        .await;
    });

    let mut guard = state.lock().await;
    if let Some(old) = guard.peers.insert(
        peer_id,
        ManagedPeer {
            snapshot,
            cancel,
            task,
        },
    ) {
        old.cancel.store(true, Ordering::Release);
        old.task.abort();
    }
}

fn install_supervised_peer_locked(
    guard: &mut DaemonState,
    state: &Arc<Mutex<DaemonState>>,
    spec: PeerLinkSpec,
) {
    let peer_id = spec.peer_id.clone();
    let cancel = Arc::new(AtomicBool::new(false));
    let snapshot = PeerLinkSnapshot {
        peer_id: peer_id.clone(),
        remote_addr: spec.addr.clone(),
        fingerprint: spec.pin.clone(),
        state: PeerLinkState::Connecting,
        rtt_ms: None,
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
        remote_manifest: None,
    };

    let quic = Arc::clone(&guard.quic);
    let task = spawn_supervised_outbound(spec, Arc::clone(state), quic, Arc::clone(&cancel));
    if let Some(old) = guard.peers.insert(
        peer_id,
        ManagedPeer {
            snapshot,
            cancel,
            task,
        },
    ) {
        old.cancel.store(true, Ordering::Release);
        old.task.abort();
    }
}

fn spawn_supervised_outbound(
    spec: PeerLinkSpec,
    state: Arc<Mutex<DaemonState>>,
    quic: Arc<QuicPeer>,
    cancel: Arc<AtomicBool>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut attempt = 0u32;
        let backoff_secs = [1u64, 2, 5, 10];
        let peer_id = spec.peer_id.clone();

        while !cancel.load(Ordering::Acquire) {
            let addr: SocketAddr = match spec.addr.parse() {
                Ok(a) => a,
                Err(e) => {
                    update_peer_state(
                        &state,
                        &peer_id,
                        PeerLinkState::Reconnecting {
                            attempt,
                            last_error: format!("invalid addr: {e}"),
                        },
                    )
                    .await;
                    break;
                }
            };
            let expected = match &spec.pin {
                Some(hex) => match NodeFingerprint::from_hex(hex) {
                    Ok(fp) => Some(fp),
                    Err(e) => {
                        update_peer_state(
                            &state,
                            &peer_id,
                            PeerLinkState::Reconnecting {
                                attempt,
                                last_error: e.to_string(),
                            },
                        )
                        .await;
                        break;
                    }
                },
                None => None,
            };

            update_peer_state(&state, &peer_id, PeerLinkState::Connecting).await;
            match quic.connect(addr, expected).await {
                Ok(conn) => {
                    attempt = 0;
                    let remote_fp = conn.peer_fingerprint().to_hex();
                    let remote_manifest =
                        if let Ok((mut tx, mut rx)) = conn.open_control_stream().await {
                            let local_m = state.lock().await.local_manifest.clone();
                            let _ = tx.send(&ControlMessage::Hello { manifest: local_m }).await;
                            match rx.recv().await {
                                Ok(ControlMessage::Hello { manifest }) => Some(manifest),
                                _ => None,
                            }
                        } else {
                            None
                        };

                    {
                        let mut guard = state.lock().await;
                        if let Some(m) = &remote_manifest {
                            guard.arbiter.register_manifest(m.clone());
                        }
                        if let Some(entry) = guard.peers.get_mut(&peer_id) {
                            entry.snapshot.state = PeerLinkState::Connected;
                            entry.snapshot.fingerprint = Some(remote_fp);
                            entry.snapshot.rtt_ms = Some(conn.rtt().as_millis() as u32);
                            entry.snapshot.remote_manifest = remote_manifest;
                        }
                    }

                    let live_cfg = LivePatchConfig {
                        pin: spec.pin.clone(),
                        capture_system_audio: spec.capture_system_audio,
                        system_audio_target: spec.system_audio_target.clone(),
                        send_mic: spec.send_mic,
                        mic_device: spec.mic_device.clone(),
                        play_remote_audio: spec.play_remote_audio,
                        out_device: spec.out_device.clone(),
                        virtual_mic: spec.virtual_mic,
                        remote_audio_gain_tenths_db: spec.gain_tenths_db,
                        dtx: spec.dtx,
                        fec: false,
                        codec: match spec.codec {
                            Some(AudioCodec::ImaAdpcm) => WireAudioCodec::ImaAdpcm,
                            _ => WireAudioCodec::Pcm16,
                        },
                        test_tone: false,
                        ttl_secs: 0,
                    };

                    let st_u = Arc::clone(&state);
                    let pid_u = peer_id.clone();
                    let _ = run_connected_session(
                        conn,
                        live_cfg,
                        Some(Arc::clone(&cancel)),
                        move |stats| {
                            let st_c = Arc::clone(&st_u);
                            let pid_c = pid_u.clone();
                            tokio::spawn(async move {
                                let mut guard = st_c.lock().await;
                                if let Some(entry) = guard.peers.get_mut(&pid_c) {
                                    entry.snapshot.rtt_ms = Some(stats.rtt_ms);
                                    entry.snapshot.tx_packets = stats.tx_packets;
                                    entry.snapshot.rx_packets = stats.rx_packets;
                                    entry.snapshot.audio_queued_frames = stats.audio.queued_frames;
                                    entry.snapshot.audio_underruns = stats.audio.underruns;
                                    entry.snapshot.audio_overruns = stats.audio.overruns;
                                    entry.snapshot.audio_deadman = stats.audio.deadman_silenced;
                                    entry.snapshot.mic_queued_frames = stats.mic.queued_frames;
                                    entry.snapshot.mic_underruns = stats.mic.underruns;
                                    entry.snapshot.mic_deadman = stats.mic.deadman_silenced;
                                }
                            });
                        },
                    )
                    .await;
                }
                Err(err) => {
                    attempt = attempt.saturating_add(1);
                    update_peer_state(
                        &state,
                        &peer_id,
                        PeerLinkState::Reconnecting {
                            attempt,
                            last_error: err.to_string(),
                        },
                    )
                    .await;
                }
            }

            if cancel.load(Ordering::Acquire) {
                break;
            }
            let delay = backoff_secs[(attempt as usize).min(backoff_secs.len() - 1)];
            tokio::time::sleep(Duration::from_secs(delay)).await;
        }
        update_peer_state(&state, &peer_id, PeerLinkState::Disconnected).await;
    })
}

async fn update_peer_state(state: &Arc<Mutex<DaemonState>>, peer_id: &PeerId, new: PeerLinkState) {
    let mut guard = state.lock().await;
    if let Some(entry) = guard.peers.get_mut(peer_id) {
        entry.snapshot.state = new;
    }
}

async fn handle_ipc_client(stream: UnixStream, state: Arc<Mutex<DaemonState>>) {
    let (read_half, mut write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half.take((MAX_IPC_LINE_BYTES + 1) as u64));
    let mut buf = Vec::new();
    if reader.read_until(b'\n', &mut buf).await.is_err() || buf.is_empty() {
        return;
    }

    let response = if buf.len() > MAX_IPC_LINE_BYTES {
        DaemonResponse::Error {
            code: "REQUEST_TOO_LARGE".to_owned(),
            message: format!("request exceeded {MAX_IPC_LINE_BYTES} bytes"),
        }
    } else {
        match serde_json::from_slice::<DaemonRequest>(&buf) {
            Ok(req) => dispatch_request(req, &state).await,
            Err(e) => DaemonResponse::Error {
                code: "INVALID_JSON".to_owned(),
                message: e.to_string(),
            },
        }
    };

    if let Ok(mut out) = serde_json::to_vec(&response) {
        out.push(b'\n');
        let _ = write_half.write_all(&out).await;
        let _ = write_half.flush().await;
    }
}

async fn dispatch_request(req: DaemonRequest, state: &Arc<Mutex<DaemonState>>) -> DaemonResponse {
    match req {
        DaemonRequest::Status => {
            let status = state.lock().await.snapshot();
            DaemonResponse::Status {
                status: Box::new(status),
            }
        }
        DaemonRequest::RefreshDevices => {
            refresh_full_manifest_off_lock(state).await;
            let status = state.lock().await.snapshot();
            DaemonResponse::Status {
                status: Box::new(status),
            }
        }
        DaemonRequest::ConnectPeer { spec } => {
            let peer_id = spec.peer_id.clone();
            let mut guard = state.lock().await;
            let persisted = match guard.link_store.upsert(spec.clone()) {
                Ok(links) => links
                    .into_iter()
                    .find(|l| l.peer_id == peer_id)
                    .unwrap_or(spec),
                Err(e) => {
                    return DaemonResponse::Error {
                        code: "LINK_STORE_ERROR".to_owned(),
                        message: e.to_string(),
                    };
                }
            };
            install_supervised_peer_locked(&mut guard, state, persisted);
            DaemonResponse::Ack {
                message: format!("supervising peer {peer_id}"),
            }
        }
        DaemonRequest::DisconnectPeer { peer_id } => {
            let mut guard = state.lock().await;
            let was_active = if let Some(old) = guard.peers.remove(&peer_id) {
                old.cancel.store(true, Ordering::Release);
                old.task.abort();
                true
            } else {
                false
            };
            let was_persisted = match guard.link_store.remove(&peer_id) {
                Ok(removed) => removed,
                Err(e) => {
                    return DaemonResponse::Error {
                        code: "LINK_STORE_ERROR".to_owned(),
                        message: e.to_string(),
                    };
                }
            };
            if was_active || was_persisted {
                DaemonResponse::Ack {
                    message: format!("disconnected {peer_id}"),
                }
            } else {
                DaemonResponse::Error {
                    code: "UNKNOWN_PEER".to_owned(),
                    message: format!("peer {peer_id} is not active or persisted"),
                }
            }
        }
        DaemonRequest::SetRule { rule } => {
            let id = rule.rule_id.clone();
            state.lock().await.arbiter.set_rule(rule);
            DaemonResponse::Ack {
                message: format!("rule {id} saved"),
            }
        }
        DaemonRequest::RemoveRule { rule_id } => {
            let removed = state.lock().await.arbiter.remove_rule(&rule_id);
            if removed {
                DaemonResponse::Ack {
                    message: format!("rule {rule_id} removed"),
                }
            } else {
                DaemonResponse::Error {
                    code: "UNKNOWN_RULE".to_owned(),
                    message: format!("rule {rule_id} not found"),
                }
            }
        }
        DaemonRequest::FocusPeer { peer_id } => {
            let mut guard = state.lock().await;
            match guard.arbiter.focus_peer(&peer_id, None) {
                Ok(_) => DaemonResponse::Ack {
                    message: format!("focused {peer_id}"),
                },
                Err(e) => DaemonResponse::Error {
                    code: "FOCUS_ERROR".to_owned(),
                    message: e.to_string(),
                },
            }
        }
        DaemonRequest::SetEndpointBusy {
            peer_id,
            endpoint_id,
            busy,
        } => {
            state
                .lock()
                .await
                .arbiter
                .set_endpoint_busy(&peer_id, &endpoint_id, busy);
            DaemonResponse::Ack {
                message: format!("{peer_id}:{endpoint_id} busy={busy}"),
            }
        }
        DaemonRequest::SetTrackGain {
            peer_id,
            gain_tenths_db,
        } => {
            let mut guard = state.lock().await;
            let is_persisted = match guard.link_store.update_gain(&peer_id, gain_tenths_db) {
                Ok(updated) => updated,
                Err(e) => {
                    return DaemonResponse::Error {
                        code: "LINK_STORE_ERROR".to_owned(),
                        message: e.to_string(),
                    };
                }
            };
            let is_active = if let Some(entry) = guard.peers.get_mut(&peer_id) {
                entry.snapshot.gain_tenths_db = gain_tenths_db;
                true
            } else {
                false
            };
            if is_active || is_persisted {
                DaemonResponse::Ack {
                    message: format!("gain for {peer_id} set to {gain_tenths_db} tenths dB"),
                }
            } else {
                DaemonResponse::Error {
                    code: "UNKNOWN_PEER".to_owned(),
                    message: format!("peer {peer_id} is not active or persisted"),
                }
            }
        }
        DaemonRequest::TrustPeer { record } => {
            let guard = state.lock().await;
            match guard.trust_store.upsert(record.clone()) {
                Ok(_) => {
                    guard.sync_allowlist();
                    DaemonResponse::Ack {
                        message: format!("trusted peer {}", record.label),
                    }
                }
                Err(e) => DaemonResponse::Error {
                    code: "TRUST_ERROR".to_owned(),
                    message: e.to_string(),
                },
            }
        }
        DaemonRequest::RemoveTrustedPeer { fingerprint } => {
            let guard = state.lock().await;
            match guard.trust_store.remove(&fingerprint) {
                Ok(true) => {
                    guard.sync_allowlist();
                    DaemonResponse::Ack {
                        message: "trusted peer removed".to_owned(),
                    }
                }
                Ok(false) => DaemonResponse::Error {
                    code: "NOT_FOUND".to_owned(),
                    message: "fingerprint not in trust store".to_owned(),
                },
                Err(e) => DaemonResponse::Error {
                    code: "TRUST_ERROR".to_owned(),
                    message: e.to_string(),
                },
            }
        }
        DaemonRequest::ListTrustedPeers => {
            let guard = state.lock().await;
            match guard.trust_store.load() {
                Ok(peers) => DaemonResponse::TrustedPeers { peers },
                Err(e) => DaemonResponse::Error {
                    code: "TRUST_ERROR".to_owned(),
                    message: e.to_string(),
                },
            }
        }
        DaemonRequest::RevokeLease { lease_id, reason } => {
            let mut guard = state.lock().await;
            let _ = guard.arbiter.revoke_lease(lease_id, &reason);
            DaemonResponse::Ack {
                message: format!("revoked {lease_id}"),
            }
        }
        DaemonRequest::Shutdown => {
            state.lock().await.shutdown.notify_waiters();
            DaemonResponse::Ack {
                message: "daemon shutting down".to_owned(),
            }
        }
    }
}

async fn refresh_full_manifest_off_lock(state: &Arc<Mutex<DaemonState>>) {
    if let Ok(Ok(manifest)) =
        tokio::task::spawn_blocking(|| discover_local_manifest_full(None)).await
    {
        state.lock().await.apply_local_manifest(manifest);
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
async fn refresh_audio_off_lock(state: &Arc<Mutex<DaemonState>>) {
    if let Ok(Ok(endpoints)) = tokio::task::spawn_blocking(discover_local_audio_endpoints).await {
        state.lock().await.apply_local_audio_endpoints(endpoints);
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
async fn refresh_bluetooth_off_lock(state: &Arc<Mutex<DaemonState>>) {
    if let Ok(bt_devices) = tokio::task::spawn_blocking(discover_local_bluetooth_devices).await {
        state.lock().await.apply_local_bluetooth_devices(bt_devices);
    }
}

#[cfg(target_os = "linux")]
fn spawn_local_device_watcher(
    state: Arc<Mutex<DaemonState>>,
    mut stop_rx: tokio::sync::oneshot::Receiver<()>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut watcher = LinuxAudioWatcher::spawn_default();
        let mut bt_tick = tokio::time::interval(Duration::from_secs(60));
        bt_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        bt_tick.tick().await;

        loop {
            tokio::select! {
                _ = &mut stop_rx => {
                    watcher.shutdown().await;
                    break;
                }
                ev = watcher.recv() => {
                    match ev {
                        Some(AudioWatchEvent::TopologyChanged | AudioWatchEvent::FallbackTick) => {
                            refresh_audio_off_lock(&state).await;
                        }
                        None => break,
                    }
                }
                _ = bt_tick.tick() => {
                    refresh_bluetooth_off_lock(&state).await;
                }
            }
        }
    })
}

#[cfg(target_os = "macos")]
fn spawn_local_device_watcher(
    state: Arc<Mutex<DaemonState>>,
    mut stop_rx: tokio::sync::oneshot::Receiver<()>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut audio_tick = tokio::time::interval(Duration::from_secs(5));
        audio_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        audio_tick.tick().await;

        let mut bt_tick = tokio::time::interval(Duration::from_secs(60));
        bt_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        bt_tick.tick().await;

        loop {
            tokio::select! {
                _ = &mut stop_rx => break,
                _ = audio_tick.tick() => {
                    refresh_audio_off_lock(&state).await;
                }
                _ = bt_tick.tick() => {
                    refresh_bluetooth_off_lock(&state).await;
                }
            }
        }
    })
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn spawn_local_device_watcher(
    state: Arc<Mutex<DaemonState>>,
    mut stop_rx: tokio::sync::oneshot::Receiver<()>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_secs(60));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        tick.tick().await;

        loop {
            tokio::select! {
                _ = &mut stop_rx => break,
                _ = tick.tick() => {
                    refresh_full_manifest_off_lock(&state).await;
                }
            }
        }
    })
}

fn bind_private_unix_socket(path: &Path) -> Result<(UnixListener, SocketCleanupGuard), String> {
    let parent = path
        .parent()
        .ok_or_else(|| "socket path has no parent directory".to_owned())?;
    if !parent.exists() {
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        builder.mode(0o700);
        builder
            .create(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    #[cfg(unix)]
    {
        fs::set_permissions(parent, fs::Permissions::from_mode(0o700))
            .map_err(|e| format!("failed to chmod 0700 {}: {e}", parent.display()))?;
    }

    if let Ok(meta) = fs::symlink_metadata(path) {
        #[cfg(unix)]
        if !meta.file_type().is_socket() {
            return Err(format!(
                "refusing to overwrite non-socket file at {}",
                path.display()
            ));
        }
        // Probe whether another live daemon owns this socket before unlinking.
        if std::os::unix::net::UnixStream::connect(path).is_ok() {
            return Err(format!(
                "another io-fabric daemon is already listening on {}",
                path.display()
            ));
        }
        fs::remove_file(path)
            .map_err(|e| format!("failed to remove stale socket {}: {e}", path.display()))?;
    }

    let listener = UnixListener::bind(path)
        .map_err(|e| format!("failed to bind Unix socket {}: {e}", path.display()))?;
    #[cfg(unix)]
    {
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))
            .map_err(|e| format!("failed to chmod 0600 {}: {e}", path.display()))?;
    }
    Ok((listener, SocketCleanupGuard(path.to_path_buf())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use io_fabric_client::{FabricClient, UnixFabricClient};
    use io_fabric_protocol::{
        EndpointId, EndpointSelector, RouteRule, RoutingPolicy, TrustedPeerRecord,
    };

    #[tokio::test]
    async fn daemon_ipc_roundtrip_via_thin_unix_fabric_client() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg_dir = tmp.path().join("cfg");
        let sock_path = tmp.path().join("run").join("io-fabric.sock");

        let cfg = DaemonConfig {
            bind_addr: "127.0.0.1:0".parse().unwrap(),
            config_dir: Some(cfg_dir),
            socket_path: Some(sock_path.clone()),
            allow_untrusted: false,
            accept_virtual_mic: false,
            accept_capture_system_audio: false,
        };

        let server = tokio::spawn(async move { run_daemon(cfg).await });

        // Wait briefly for socket creation.
        for _ in 0..40 {
            if sock_path.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }

        let client = UnixFabricClient::new(sock_path.clone());
        let st = tokio::task::spawn_blocking({
            let c = client.clone();
            move || c.status()
        })
        .await
        .unwrap()
        .unwrap();
        assert_eq!(st.protocol_version, IPC_PROTOCOL_VERSION);
        assert_eq!(st.local_fingerprint.len(), 64);

        // Trust a peer + add an arbitrary rule + shutdown cleanly via UnixFabricClient.
        let fake_fp = "a".repeat(64);
        tokio::task::spawn_blocking({
            let c = client.clone();
            let fp = fake_fp.clone();
            move || {
                c.trust_peer(TrustedPeerRecord {
                    label: "ipad".to_owned(),
                    fingerprint: fp,
                    default_addr: None,
                })
                .unwrap();
                c.set_rule(RouteRule {
                    rule_id: "cam-2".to_owned(),
                    selector: EndpointSelector::exact(
                        PeerId::new("mac").unwrap(),
                        EndpointId::new("cam-2").unwrap(),
                    ),
                    policy: RoutingPolicy::FollowFocusUnlessBusy,
                })
                .unwrap();
                let refreshed = c.call(&DaemonRequest::RefreshDevices).unwrap();
                match refreshed {
                    DaemonResponse::Status { status } => {
                        assert_eq!(status.protocol_version, IPC_PROTOCOL_VERSION);
                        assert_eq!(status.local_fingerprint.len(), 64);
                    }
                    other => panic!("expected Status from RefreshDevices, got {other:?}"),
                }
                let updated = c.status().unwrap();
                assert_eq!(updated.trusted_peers.len(), 1);
                assert_eq!(updated.rules.len(), 1);
                c.call(&DaemonRequest::Shutdown).unwrap();
            }
        })
        .await
        .unwrap();

        server.await.unwrap().unwrap();
        assert!(!sock_path.exists());
    }

    async fn wait_for_socket(sock_path: &Path) {
        for _ in 0..40 {
            if sock_path.exists() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        panic!("timed out waiting for socket {}", sock_path.display());
    }

    #[tokio::test]
    async fn daemon_persists_restores_updates_gain_and_disconnects_links() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg_dir = tmp.path().join("cfg");
        let sock_path = tmp.path().join("run").join("io-fabric.sock");
        let mac_id = PeerId::new("mac").unwrap();

        let probe_sock = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let dead_addr = probe_sock.local_addr().unwrap().to_string();
        drop(probe_sock);

        // Daemon 1: connect peer, verify links.json (0600), update gain, shutdown.
        let cfg1 = DaemonConfig {
            bind_addr: "127.0.0.1:0".parse().unwrap(),
            config_dir: Some(cfg_dir.clone()),
            socket_path: Some(sock_path.clone()),
            allow_untrusted: false,
            accept_virtual_mic: false,
            accept_capture_system_audio: false,
        };
        let server1 = tokio::spawn(async move { run_daemon(cfg1).await });
        wait_for_socket(&sock_path).await;

        let client = UnixFabricClient::new(sock_path.clone());
        let link_store = LinkStore::in_dir(&cfg_dir);
        let spec = PeerLinkSpec {
            peer_id: mac_id.clone(),
            addr: dead_addr,
            pin: None,
            capture_system_audio: true,
            system_audio_target: None,
            send_mic: true,
            mic_device: Some("MacBook Pro Microphone".to_owned()),
            play_remote_audio: true,
            out_device: None,
            virtual_mic: true,
            gain_tenths_db: 0,
            dtx: true,
            codec: Some(AudioCodec::PcmS16Le),
        };

        tokio::task::spawn_blocking({
            let c = client.clone();
            let pid = mac_id.clone();
            move || {
                c.connect_peer(spec).unwrap();
                let persisted = LinkStore::in_dir(&cfg_dir).load().unwrap();
                assert_eq!(persisted.len(), 1);
                assert_eq!(persisted[0].peer_id, pid);
                assert_eq!(persisted[0].gain_tenths_db, 0);

                #[cfg(unix)]
                {
                    let mode = fs::symlink_metadata(cfg_dir.join("links.json"))
                        .unwrap()
                        .permissions()
                        .mode()
                        & 0o777;
                    assert_eq!(mode, 0o600);
                }

                c.set_track_gain(pid, -60).unwrap();
                let updated = LinkStore::in_dir(&cfg_dir).load().unwrap();
                assert_eq!(updated.len(), 1);
                assert_eq!(updated[0].gain_tenths_db, -60);
                c.call(&DaemonRequest::Shutdown).unwrap();
            }
        })
        .await
        .unwrap();

        server1.await.unwrap().unwrap();
        assert!(!sock_path.exists());

        // Daemon 2: auto-restores persisted link with gain -60, then disconnects cleanly.
        let cfg2 = DaemonConfig {
            bind_addr: "127.0.0.1:0".parse().unwrap(),
            config_dir: Some(link_store.path().parent().unwrap().to_path_buf()),
            socket_path: Some(sock_path.clone()),
            allow_untrusted: false,
            accept_virtual_mic: false,
            accept_capture_system_audio: false,
        };
        let server2 = tokio::spawn(async move { run_daemon(cfg2).await });
        wait_for_socket(&sock_path).await;

        tokio::task::spawn_blocking(move || {
            let st = client.status().unwrap();
            assert_eq!(st.peers.len(), 1);
            assert_eq!(st.peers[0].peer_id, mac_id);
            assert_eq!(st.peers[0].gain_tenths_db, -60);

            client.disconnect_peer(mac_id).unwrap();
            let after = client.status().unwrap();
            assert_eq!(after.peers, Vec::new());
            assert_eq!(link_store.load().unwrap(), Vec::new());
            client.call(&DaemonRequest::Shutdown).unwrap();
        })
        .await
        .unwrap();

        server2.await.unwrap().unwrap();
        assert!(!sock_path.exists());
    }
}
