//! Single-owner local `io-fabric daemon`:
//! - Durable `ML-DSA-65` identity (`FileIdentityStore`) & `TrustStore`
//! - `0600` local Unix socket IPC (`io-fabric.sock`) for `plugged-in-desktop`,
//!   `somewhere-desktop`, and CLI control
//! - Supervised auto-reconnecting peer links (sleep/wake/Wi-Fi recovery)
//! - Periodic & on-demand hot-plug peripheral discovery

use crate::live::{
    LiveAudioSuspend, LiveGainControl, LivePatchConfig, SessionStats, run_connected_session,
};
#[cfg(not(target_os = "linux"))]
use io_fabric_actuators::probe_local_call_activity;
#[cfg(target_os = "linux")]
use io_fabric_actuators::{AudioWatchEvent, LinuxAudioWatcher, probe_local_call_activity_async};
use io_fabric_actuators::{
    CallActivitySnapshot, CallPinTracker, CallPinTransition, discover_local_manifest_full,
};
#[cfg(any(target_os = "linux", target_os = "macos"))]
use io_fabric_actuators::{discover_local_audio_endpoints, discover_local_bluetooth_devices};
use io_fabric_arbiter::LeaseArbiter;
use io_fabric_audio::AudioCodec as WireAudioCodec;
use io_fabric_client::default_socket_path;
use io_fabric_protocol::{
    AudioCodec, CapabilityManifest, DaemonRequest, DaemonResponse, DaemonStatus, EndpointId,
    EndpointKind, IPC_PROTOCOL_VERSION, MAX_IPC_LINE_BYTES, OsKind, PeerAudioSuspension, PeerId,
    PeerLinkSnapshot, PeerLinkSpec, PeerLinkState, RoutingPolicy,
};
#[cfg(any(target_os = "linux", target_os = "macos"))]
use io_fabric_protocol::{BluetoothDeviceInfo, EndpointDescriptor};
use io_fabric_transport::{
    ControlMessage, FileIdentityStore, LinkStore, NodeFingerprint, PeerPinPolicy, QuicPeer,
    TrustStore, default_config_dir,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{Mutex, Notify};
use tokio::task::JoinHandle;

#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, PermissionsExt};

/// Default gain reduction applied to unfocused unpinned peers on `FocusPeer` (-6.0 dB).
pub(crate) const DEFAULT_UNFOCUSED_DUCK_TENTHS_DB: i16 = -60;

/// Bounds for `DaemonRequest::SuspendPeerAudio` TTL leases.
const MIN_SUSPEND_TTL_MS: u64 = 100;
const MAX_SUSPEND_TTL_MS: u64 = 300_000;
const MAX_SUSPEND_HOLDER_LEN: usize = 128;

#[derive(Clone, Copy, Debug)]
struct AudioSuspensionEntry {
    expires_at: Instant,
    token: u64,
}

/// Runtime options for `io-fabric daemon`.
#[derive(Clone, Debug)]
pub(crate) struct DaemonConfig {
    pub(crate) bind_addr: SocketAddr,
    pub(crate) config_dir: Option<PathBuf>,
    pub(crate) socket_path: Option<PathBuf>,
    pub(crate) allow_untrusted: bool,
    pub(crate) accept_virtual_mic: bool,
    pub(crate) accept_virtual_headphones: bool,
    pub(crate) accept_reported_latency_ms: u32,
    pub(crate) reported_latency_offset_ms: i32,
    pub(crate) accept_capture_system_audio: bool,
    pub(crate) unfocused_duck_tenths_db: i16,
    pub(crate) enable_call_watcher: bool,
    pub(crate) ignore_call_clients: Vec<String>,
}

struct ManagedPeer {
    snapshot: PeerLinkSnapshot,
    live_stats: Arc<std::sync::Mutex<Option<SessionStats>>>,
    live_gain: LiveGainControl,
    live_suspend: LiveAudioSuspend,
    send_mic: bool,
    cancel: Arc<AtomicBool>,
    task: JoinHandle<()>,
}

fn apply_session_stats(snapshot: &mut PeerLinkSnapshot, stats: SessionStats) {
    snapshot.rtt_ms = Some(stats.rtt_ms);
    snapshot.remote_output_latency_ms = stats.remote_output_latency_ms;
    snapshot.tx_packets = stats.tx_packets;
    snapshot.rx_packets = stats.rx_packets;
    snapshot.reordered_recovered = stats.reordered_recovered;
    snapshot.fec_recovered = stats.fec_recovered;
    snapshot.plc_concealed = stats.plc_concealed;
    snapshot.dtx_suppressed_frames = stats.dtx_suppressed_frames;
    stats
        .active_profile
        .clone_into(&mut snapshot.active_profile);
    snapshot.fec_enabled = stats.fec_enabled;
    snapshot.audio_queued_frames = stats.audio.queued_frames;
    snapshot.audio_underruns = stats.audio.underruns;
    snapshot.audio_overruns = stats.audio.overruns;
    snapshot.audio_deadman = stats.audio.deadman_silenced;
    snapshot.mic_queued_frames = stats.mic.queued_frames;
    snapshot.mic_underruns = stats.mic.underruns;
    snapshot.mic_deadman = stats.mic.deadman_silenced;
}

struct DaemonState {
    local_fingerprint: String,
    listen_addr: String,
    local_manifest: CapabilityManifest,
    arbiter: LeaseArbiter,
    trust_store: TrustStore,
    link_store: LinkStore,
    allowlist: Arc<RwLock<Vec<NodeFingerprint>>>,
    unfocused_duck_tenths_db: i16,
    reported_latency_offset_ms: i32,
    ignore_call_clients: Vec<String>,
    call_pin_tracker: CallPinTracker,
    active_call_clients: Vec<String>,
    os_call_busy_endpoints: Vec<(PeerId, EndpointId)>,
    os_call_pinned_peer: Option<PeerId>,
    audio_suspensions: BTreeMap<(PeerId, String), AudioSuspensionEntry>,
    next_suspension_token: u64,
    peers: BTreeMap<PeerId, ManagedPeer>,
    quic: Arc<QuicPeer>,
    shutdown: Arc<Notify>,
}

impl DaemonState {
    fn snapshot(&self) -> DaemonStatus {
        let now = Instant::now();
        let trusted_peers = self.trust_store.load().unwrap_or_default();
        let peers = self
            .peers
            .values()
            .map(|p| {
                let mut snap = p.snapshot.clone();
                if snap.state == PeerLinkState::Connected
                    && let Ok(slot) = p.live_stats.lock()
                    && let Some(stats) = *slot
                {
                    apply_session_stats(&mut snap, stats);
                }
                snap
            })
            .collect();
        let mut pinned_rules = self.arbiter.pinned_rules().clone();
        if self.os_call_busy_endpoints.is_empty()
            && let Some(peer) = &self.os_call_pinned_peer
        {
            pinned_rules
                .entry("os-call".to_owned())
                .or_insert_with(|| peer.clone());
        }
        let suspended_audio = self
            .audio_suspensions
            .iter()
            .filter_map(|((peer_id, holder), entry)| {
                let remaining = entry.expires_at.checked_duration_since(now)?;
                if remaining.is_zero() {
                    return None;
                }
                Some(PeerAudioSuspension {
                    peer_id: peer_id.clone(),
                    holder: holder.clone(),
                    remaining_ms: remaining.as_millis() as u64,
                })
            })
            .collect();
        DaemonStatus {
            protocol_version: IPC_PROTOCOL_VERSION,
            local_fingerprint: self.local_fingerprint.clone(),
            listen_addr: self.listen_addr.clone(),
            local_manifest: self.local_manifest.clone(),
            focused_peer: self.arbiter.focus_graph().focused().clone(),
            peers,
            trusted_peers,
            rules: self.arbiter.rules().to_vec(),
            pinned_rules,
            active_call_clients: self.active_call_clients.clone(),
            active_leases: Vec::new(),
            suspended_audio,
        }
    }

    fn is_peer_audio_suspended(&self, peer_id: &PeerId, now: Instant) -> bool {
        self.audio_suspensions
            .iter()
            .any(|((pid, _), entry)| pid == peer_id && entry.expires_at > now)
    }

    fn sync_peer_suspensions(&self, now: Instant) {
        for (peer_id, managed) in &self.peers {
            managed
                .live_suspend
                .set(self.is_peer_audio_suspended(peer_id, now));
        }
    }

    fn evict_expired_suspensions(&mut self, now: Instant) {
        let before = self.audio_suspensions.len();
        self.audio_suspensions
            .retain(|_, entry| entry.expires_at > now);
        if self.audio_suspensions.len() != before {
            self.sync_peer_suspensions(now);
        }
    }

    fn install_audio_suspension(
        &mut self,
        peer_id: PeerId,
        holder: String,
        ttl_ms: u64,
        now: Instant,
    ) -> (u64, Instant) {
        self.evict_expired_suspensions(now);
        self.next_suspension_token = self.next_suspension_token.wrapping_add(1);
        let token = self.next_suspension_token;
        let clamped_ms = ttl_ms.clamp(MIN_SUSPEND_TTL_MS, MAX_SUSPEND_TTL_MS);
        let expires_at = now + Duration::from_millis(clamped_ms);
        self.audio_suspensions.insert(
            (peer_id, holder),
            AudioSuspensionEntry { expires_at, token },
        );
        self.sync_peer_suspensions(now);
        (token, expires_at)
    }

    fn remove_audio_suspension(
        &mut self,
        peer_id: &PeerId,
        holder: &str,
        expected_token: Option<u64>,
        now: Instant,
    ) -> bool {
        let key = (peer_id.clone(), holder.to_owned());
        let matches = match (self.audio_suspensions.get(&key), expected_token) {
            (Some(entry), Some(tok)) => entry.token == tok,
            (Some(_), None) => true,
            (None, _) => false,
        };
        if matches {
            self.audio_suspensions.remove(&key);
            self.sync_peer_suspensions(now);
            true
        } else {
            false
        }
    }

    fn is_self_mic_sending(&self) -> bool {
        self.peers
            .values()
            .any(|p| p.send_mic && matches!(p.snapshot.state, PeerLinkState::Connected))
    }

    #[cfg(target_os = "linux")]
    fn is_call_pending_unpin(&self) -> bool {
        self.call_pin_tracker.is_pinned() && self.active_call_clients.is_empty()
    }

    fn apply_call_activity_snapshot(
        &mut self,
        snapshot: &CallActivitySnapshot,
        now: Instant,
    ) -> CallPinTransition {
        let filtered = snapshot.without_ignored(&self.ignore_call_clients);
        self.active_call_clients
            .clone_from(&filtered.active_clients);
        let transition = self.call_pin_tracker.observe(&filtered, now);
        match transition {
            CallPinTransition::Pin => {
                let focused = self.arbiter.focus_graph().focused().clone();
                let mut targets = BTreeSet::new();
                for rule in self.arbiter.rules() {
                    if !matches!(rule.policy, RoutingPolicy::FollowFocusUnlessBusy) {
                        continue;
                    }
                    for (peer, ep) in self.arbiter.resolve_endpoints(&rule.selector) {
                        if ep.kind == EndpointKind::AudioIn {
                            targets.insert((peer, ep.id.clone()));
                        }
                    }
                }
                for (peer, ep_id) in targets {
                    self.arbiter.set_endpoint_busy(&peer, &ep_id, true);
                    self.os_call_busy_endpoints.push((peer, ep_id));
                }
                self.os_call_pinned_peer = Some(focused);
            }
            CallPinTransition::Unpin => {
                for (peer, ep_id) in std::mem::take(&mut self.os_call_busy_endpoints) {
                    self.arbiter.set_endpoint_busy(&peer, &ep_id, false);
                }
                self.os_call_pinned_peer = None;
            }
            CallPinTransition::Unchanged => {}
        }
        transition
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
        unfocused_duck_tenths_db: cfg.unfocused_duck_tenths_db,
        reported_latency_offset_ms: cfg.reported_latency_offset_ms,
        ignore_call_clients: cfg
            .ignore_call_clients
            .into_iter()
            .map(|c| c.trim().to_owned())
            .filter(|c| !c.is_empty())
            .collect(),
        call_pin_tracker: CallPinTracker::with_default_hysteresis(),
        active_call_clients: Vec::new(),
        os_call_busy_endpoints: Vec::new(),
        os_call_pinned_peer: None,
        audio_suspensions: BTreeMap::new(),
        next_suspension_token: 0,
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
    let call_activity_notify = cfg.enable_call_watcher.then(|| Arc::new(Notify::new()));
    let (watch_stop_tx, watch_stop_rx) = tokio::sync::oneshot::channel();
    let mut watch_task = spawn_local_device_watcher(
        Arc::clone(&state),
        call_activity_notify.clone(),
        watch_stop_rx,
    );

    // 1b. Lightweight off-lock OS call-activity watcher (auto-pin + hysteresis).
    let call_watcher = if let Some(notify) = call_activity_notify {
        let (call_stop_tx, call_stop_rx) = tokio::sync::oneshot::channel();
        let call_task = spawn_call_activity_watcher(Arc::clone(&state), notify, call_stop_rx);
        Some((call_stop_tx, call_task))
    } else {
        None
    };

    // 2. Incoming QUIC peer acceptor loop.
    let accept_quic = Arc::clone(&quic);
    let accept_state = Arc::clone(&state);
    let accept_vmic = cfg.accept_virtual_mic;
    let accept_vheadphones = cfg.accept_virtual_headphones;
    let accept_reported_latency_ms = cfg.accept_reported_latency_ms;
    let accept_reported_latency_offset_ms = cfg.reported_latency_offset_ms;
    let accept_sys_audio = cfg.accept_capture_system_audio;
    let accept_task = tokio::spawn(async move {
        loop {
            let Ok(conn) = accept_quic.accept().await else {
                break;
            };
            let st = Arc::clone(&accept_state);
            tokio::spawn(async move {
                handle_inbound_quic(
                    conn,
                    st,
                    accept_sys_audio,
                    accept_vmic,
                    accept_vheadphones,
                    accept_reported_latency_ms,
                    accept_reported_latency_offset_ms,
                )
                .await;
            });
        }
    });

    // 3. Main loop: Unix IPC accept + TTL suspension expiry + Ctrl-C / RPC Shutdown.
    let mut suspend_tick = tokio::time::interval(Duration::from_millis(250));
    suspend_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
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
            _ = suspend_tick.tick() => {
                state.lock().await.evict_expired_suspensions(Instant::now());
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
    if let Some((call_stop_tx, mut call_task)) = call_watcher {
        let _ = call_stop_tx.send(());
        if tokio::time::timeout(Duration::from_secs(3), &mut call_task)
            .await
            .is_err()
        {
            call_task.abort();
        }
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
    virtual_headphones: bool,
    reported_latency_ms: u32,
    reported_latency_offset_ms: i32,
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

    let initially_suspended = {
        let mut guard = state.lock().await;
        guard.arbiter.register_peer(peer_id.clone());
        if let Some(m) = &remote_manifest {
            guard.arbiter.register_manifest(m.clone());
        }
        guard.is_peer_audio_suspended(&peer_id, Instant::now())
    };

    let live_stats = Arc::new(std::sync::Mutex::new(None));
    let live_gain = LiveGainControl::new(0);
    let live_suspend = LiveAudioSuspend::new(initially_suspended);
    let cancel = Arc::new(AtomicBool::new(false));
    let snapshot = PeerLinkSnapshot {
        peer_id: peer_id.clone(),
        remote_addr,
        fingerprint: Some(remote_fp),
        state: PeerLinkState::Connected,
        rtt_ms: Some(conn.rtt().as_millis() as u32),
        tx_packets: 0,
        rx_packets: 0,
        reordered_recovered: 0,
        fec_recovered: 0,
        plc_concealed: 0,
        dtx_suppressed_frames: 0,
        active_profile: "LAN PCM".to_owned(),
        fec_enabled: false,
        remote_output_latency_ms: 0,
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
        virtual_headphones,
        reported_latency_ms,
        reported_latency_offset_ms,
        live_reported_latency: None,
        remote_audio_gain_tenths_db: 0,
        live_gain: Some(live_gain.clone()),
        live_suspend: Some(live_suspend.clone()),
        remote_latency_ms: None,
        dtx: true,
        fec: false,
        adaptive: true,
        adaptive_config: None,
        codec: WireAudioCodec::Pcm16,
        test_tone: false,
        ttl_secs: 0,
    };

    let cancel_session = Arc::clone(&cancel);
    let stats_sink = Arc::clone(&live_stats);
    let task = tokio::spawn(async move {
        let _ = run_connected_session(
            conn,
            cfg,
            Some((ctrl_tx, ctrl_rx)),
            Some(cancel_session),
            move |stats| {
                if let Ok(mut slot) = stats_sink.lock() {
                    *slot = Some(stats);
                }
            },
        )
        .await;
    });

    let mut guard = state.lock().await;
    // Re-sync after reacquiring the lock so any SuspendPeerAudio / ResumePeerAudio / TTL expiry
    // that landed while spawning the session cannot be missed.
    live_suspend.set(guard.is_peer_audio_suspended(&peer_id, Instant::now()));
    if let Some(old) = guard.peers.insert(
        peer_id,
        ManagedPeer {
            snapshot,
            live_stats,
            live_gain,
            live_suspend,
            send_mic: false,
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
    guard.arbiter.register_peer(peer_id.clone());
    let live_gain = LiveGainControl::new(spec.gain_tenths_db);
    let live_suspend =
        LiveAudioSuspend::new(guard.is_peer_audio_suspended(&peer_id, Instant::now()));
    let cancel = Arc::new(AtomicBool::new(false));
    let snapshot = PeerLinkSnapshot {
        peer_id: peer_id.clone(),
        remote_addr: spec.addr.clone(),
        fingerprint: spec.pin.clone(),
        state: PeerLinkState::Connecting,
        rtt_ms: None,
        tx_packets: 0,
        rx_packets: 0,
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
    let send_mic = spec.send_mic;
    let live_stats = Arc::new(std::sync::Mutex::new(None));
    let task = spawn_supervised_outbound(
        spec,
        Arc::clone(state),
        quic,
        Arc::clone(&live_stats),
        live_gain.clone(),
        live_suspend.clone(),
        Arc::clone(&cancel),
    );
    if let Some(old) = guard.peers.insert(
        peer_id,
        ManagedPeer {
            snapshot,
            live_stats,
            live_gain,
            live_suspend,
            send_mic,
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
    live_stats: Arc<std::sync::Mutex<Option<SessionStats>>>,
    live_gain: LiveGainControl,
    live_suspend: LiveAudioSuspend,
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
                    let (ctrl, remote_manifest) =
                        if let Ok((mut tx, mut rx)) = conn.open_control_stream().await {
                            let local_m = state.lock().await.local_manifest.clone();
                            let _ = tx.send(&ControlMessage::Hello { manifest: local_m }).await;
                            let manifest = match rx.recv().await {
                                Ok(ControlMessage::Hello { manifest }) => Some(manifest),
                                _ => None,
                            };
                            (Some((tx, rx)), manifest)
                        } else {
                            (None, None)
                        };

                    {
                        let mut guard = state.lock().await;
                        if let Some(m) = &remote_manifest {
                            guard.arbiter.register_manifest(m.clone());
                        }
                        if let Some(entry) = guard.peers.get_mut(&peer_id) {
                            if let Ok(mut slot) = entry.live_stats.lock() {
                                *slot = None;
                            }
                            entry.snapshot.state = PeerLinkState::Connected;
                            entry.snapshot.fingerprint = Some(remote_fp);
                            entry.snapshot.rtt_ms = Some(conn.rtt().as_millis() as u32);
                            entry.snapshot.remote_manifest = remote_manifest;
                        }
                    }

                    let reported_latency_offset_ms = state.lock().await.reported_latency_offset_ms;
                    let live_cfg = LivePatchConfig {
                        pin: spec.pin.clone(),
                        capture_system_audio: spec.capture_system_audio,
                        system_audio_target: spec.system_audio_target.clone(),
                        send_mic: spec.send_mic,
                        mic_device: spec.mic_device.clone(),
                        play_remote_audio: spec.play_remote_audio,
                        out_device: spec.out_device.clone(),
                        virtual_mic: spec.virtual_mic,
                        virtual_headphones: spec.virtual_headphones,
                        reported_latency_ms: spec.reported_latency_ms,
                        reported_latency_offset_ms,
                        live_reported_latency: None,
                        remote_audio_gain_tenths_db: live_gain.get(),
                        live_gain: Some(live_gain.clone()),
                        live_suspend: Some(live_suspend.clone()),
                        remote_latency_ms: None,
                        dtx: spec.dtx,
                        fec: spec.fec,
                        adaptive: spec.adaptive,
                        adaptive_config: None,
                        codec: match spec.codec {
                            Some(AudioCodec::ImaAdpcm) => WireAudioCodec::ImaAdpcm,
                            _ => WireAudioCodec::Pcm16,
                        },
                        test_tone: false,
                        ttl_secs: 0,
                    };

                    let stats_sink = Arc::clone(&live_stats);
                    let _ = run_connected_session(
                        conn,
                        live_cfg,
                        ctrl,
                        Some(Arc::clone(&cancel)),
                        move |stats| {
                            if let Ok(mut slot) = stats_sink.lock() {
                                *slot = Some(stats);
                            }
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
        if new != PeerLinkState::Connected
            && let Ok(mut slot) = entry.live_stats.lock()
        {
            *slot = None;
        }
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

    let mut held_suspension: Option<(PeerId, String, u64, Instant)> = None;
    let response = if buf.len() > MAX_IPC_LINE_BYTES {
        DaemonResponse::Error {
            code: "REQUEST_TOO_LARGE".to_owned(),
            message: format!("request exceeded {MAX_IPC_LINE_BYTES} bytes"),
        }
    } else {
        match serde_json::from_slice::<DaemonRequest>(&buf) {
            Ok(DaemonRequest::SuspendPeerAudio {
                peer_id,
                holder,
                ttl_ms,
                hold_until_disconnect,
            }) => {
                let (resp, lease) =
                    handle_suspend_peer_audio(&state, peer_id, holder, ttl_ms).await;
                if hold_until_disconnect {
                    held_suspension = lease;
                }
                resp
            }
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

    if let Some((peer_id, holder, token, expires_at)) = held_suspension {
        let shutdown = Arc::clone(&state.lock().await.shutdown);
        let mut raw_read = reader.into_inner().into_inner();
        let mut eof_buf = [0u8; 16];
        let deadline = tokio::time::Instant::from_std(expires_at);
        loop {
            tokio::select! {
                () = shutdown.notified() => break,
                () = tokio::time::sleep_until(deadline) => break,
                res = raw_read.read(&mut eof_buf) => {
                    match res {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {}
                    }
                }
            }
        }
        state
            .lock()
            .await
            .remove_audio_suspension(&peer_id, &holder, Some(token), Instant::now());
    }
}

async fn handle_suspend_peer_audio(
    state: &Arc<Mutex<DaemonState>>,
    peer_id: PeerId,
    holder: String,
    ttl_ms: u64,
) -> (DaemonResponse, Option<(PeerId, String, u64, Instant)>) {
    let trimmed = holder.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_SUSPEND_HOLDER_LEN {
        return (
            DaemonResponse::Error {
                code: "INVALID_ARGUMENT".to_owned(),
                message: format!(
                    "suspension holder must be 1..={MAX_SUSPEND_HOLDER_LEN} bytes after trimming"
                ),
            },
            None,
        );
    }
    if ttl_ms == 0 {
        return (
            DaemonResponse::Error {
                code: "INVALID_ARGUMENT".to_owned(),
                message: "suspension ttl_ms must be greater than 0".to_owned(),
            },
            None,
        );
    }
    let clean_holder = trimmed.to_owned();
    let clamped_ms = ttl_ms.clamp(MIN_SUSPEND_TTL_MS, MAX_SUSPEND_TTL_MS);
    let (token, expires_at) = state.lock().await.install_audio_suspension(
        peer_id.clone(),
        clean_holder.clone(),
        clamped_ms,
        Instant::now(),
    );
    (
        DaemonResponse::Ack {
            message: format!("suspended audio for {peer_id} ({clean_holder}, {clamped_ms}ms)"),
        },
        Some((peer_id, clean_holder, token, expires_at)),
    )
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
            if let Err(e) = guard.arbiter.focus_peer(&peer_id, None) {
                return DaemonResponse::Error {
                    code: "FOCUS_ERROR".to_owned(),
                    message: e.to_string(),
                };
            }
            let mut pinned_peers: BTreeSet<PeerId> =
                guard.arbiter.pinned_rules().values().cloned().collect();
            if let Some(peer) = &guard.os_call_pinned_peer {
                pinned_peers.insert(peer.clone());
            }
            let duck_db = guard.unfocused_duck_tenths_db;
            let mut raised = Vec::new();
            let mut kept_pinned = Vec::new();
            let mut ducked = Vec::new();
            for (link_peer_id, entry) in &mut guard.peers {
                if link_peer_id == &peer_id {
                    entry.live_gain.set(0);
                    entry.snapshot.gain_tenths_db = 0;
                    raised.push(link_peer_id.as_str().to_owned());
                } else if pinned_peers.contains(link_peer_id) {
                    entry.live_gain.set(0);
                    entry.snapshot.gain_tenths_db = 0;
                    kept_pinned.push(link_peer_id.as_str().to_owned());
                } else {
                    entry.live_gain.set(duck_db);
                    entry.snapshot.gain_tenths_db = duck_db;
                    ducked.push(link_peer_id.as_str().to_owned());
                }
            }
            let mut parts = vec![format!("focused {peer_id}")];
            if !raised.is_empty() {
                parts.push(format!("raised {} to 0.0 dB", raised.join(", ")));
            }
            if !kept_pinned.is_empty() {
                parts.push(format!("kept {} pinned at 0.0 dB", kept_pinned.join(", ")));
            }
            if !ducked.is_empty() {
                parts.push(format!(
                    "ducked {} to {}",
                    ducked.join(", "),
                    format_tenths_db(duck_db)
                ));
            }
            DaemonResponse::Ack {
                message: parts.join("; "),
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
                entry.live_gain.set(gain_tenths_db);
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
        DaemonRequest::SuspendPeerAudio {
            peer_id,
            holder,
            ttl_ms,
            ..
        } => {
            handle_suspend_peer_audio(state, peer_id, holder, ttl_ms)
                .await
                .0
        }
        DaemonRequest::ResumePeerAudio { peer_id, holder } => {
            let clean_holder = holder.trim();
            let removed = state.lock().await.remove_audio_suspension(
                &peer_id,
                clean_holder,
                None,
                Instant::now(),
            );
            if removed {
                DaemonResponse::Ack {
                    message: format!("resumed audio for {peer_id} ({clean_holder})"),
                }
            } else {
                DaemonResponse::Ack {
                    message: format!("no active audio suspension for {peer_id} ({clean_holder})"),
                }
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

fn format_tenths_db(tenths_db: i16) -> String {
    let sign = if tenths_db < 0 { "-" } else { "" };
    let abs = i32::from(tenths_db).abs();
    format!("{sign}{}.{} dB", abs / 10, abs % 10)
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
const LINUX_CALL_SAFETY_POLL_INTERVAL: Duration = Duration::from_secs(10);
#[cfg(target_os = "linux")]
const LINUX_CALL_HYSTERESIS_RECHECK_INTERVAL: Duration = Duration::from_secs(1);
#[cfg(target_os = "linux")]
const LINUX_CALL_PROBE_RETRY_INTERVAL: Duration = Duration::from_secs(2);

#[cfg(target_os = "linux")]
fn spawn_call_activity_watcher(
    state: Arc<Mutex<DaemonState>>,
    notify: Arc<Notify>,
    mut stop_rx: tokio::sync::oneshot::Receiver<()>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut safety_tick = tokio::time::interval(LINUX_CALL_SAFETY_POLL_INTERVAL);
        safety_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

        let mut recheck_deadline: Option<tokio::time::Instant> = None;

        loop {
            tokio::select! {
                _ = &mut stop_rx => break,
                () = notify.notified() => {}
                _ = safety_tick.tick() => {}
                () = async {
                    if let Some(d) = recheck_deadline {
                        tokio::time::sleep_until(d).await;
                    }
                }, if recheck_deadline.is_some() => {}
            }

            let ignore_self = state.lock().await.is_self_mic_sending();
            let Some(snapshot) = probe_local_call_activity_async(ignore_self).await else {
                // Transient `pactl` timeout or failure: keep last confirmed call state and retry.
                recheck_deadline =
                    Some(tokio::time::Instant::now() + LINUX_CALL_PROBE_RETRY_INTERVAL);
                continue;
            };
            let pending_unpin = {
                let mut guard = state.lock().await;
                guard.apply_call_activity_snapshot(&snapshot, Instant::now());
                guard.is_call_pending_unpin()
            };
            recheck_deadline = pending_unpin
                .then(|| tokio::time::Instant::now() + LINUX_CALL_HYSTERESIS_RECHECK_INTERVAL);
        }
    })
}

#[cfg(not(target_os = "linux"))]
fn spawn_call_activity_watcher(
    state: Arc<Mutex<DaemonState>>,
    _notify: Arc<Notify>,
    mut stop_rx: tokio::sync::oneshot::Receiver<()>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_millis(1500));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        tick.tick().await;

        loop {
            tokio::select! {
                _ = &mut stop_rx => break,
                _ = tick.tick() => {
                    let ignore_self = state.lock().await.is_self_mic_sending();
                    let Ok(snapshot) = tokio::task::spawn_blocking(move || {
                        probe_local_call_activity(ignore_self)
                    })
                    .await
                    else {
                        continue;
                    };
                    state
                        .lock()
                        .await
                        .apply_call_activity_snapshot(&snapshot, Instant::now());
                }
            }
        }
    })
}

#[cfg(target_os = "linux")]
fn spawn_local_device_watcher(
    state: Arc<Mutex<DaemonState>>,
    call_activity_notify: Option<Arc<Notify>>,
    mut stop_rx: tokio::sync::oneshot::Receiver<()>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut watcher =
            LinuxAudioWatcher::spawn_default_with_call_notify(call_activity_notify.clone());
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
                        Some(AudioWatchEvent::SourceOutputChanged) => {
                            if let Some(notify) = &call_activity_notify {
                                notify.notify_one();
                            }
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
    _call_activity_notify: Option<Arc<Notify>>,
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
    _call_activity_notify: Option<Arc<Notify>>,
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
    use io_fabric_protocol::{EndpointSelector, RouteRule, TrustedPeerRecord};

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
            accept_virtual_headphones: false,
            accept_reported_latency_ms: crate::live::DEFAULT_REPORTED_LATENCY_MS,
            reported_latency_offset_ms: 0,
            accept_capture_system_audio: false,
            unfocused_duck_tenths_db: DEFAULT_UNFOCUSED_DUCK_TENTHS_DB,
            enable_call_watcher: false,
            ignore_call_clients: Vec::new(),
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
            accept_virtual_headphones: false,
            accept_reported_latency_ms: crate::live::DEFAULT_REPORTED_LATENCY_MS,
            reported_latency_offset_ms: 0,
            accept_capture_system_audio: false,
            unfocused_duck_tenths_db: DEFAULT_UNFOCUSED_DUCK_TENTHS_DB,
            enable_call_watcher: false,
            ignore_call_clients: Vec::new(),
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
            virtual_headphones: false,
            reported_latency_ms: crate::live::DEFAULT_REPORTED_LATENCY_MS,
            gain_tenths_db: 0,
            dtx: true,
            fec: false,
            adaptive: true,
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
            accept_virtual_headphones: false,
            accept_reported_latency_ms: crate::live::DEFAULT_REPORTED_LATENCY_MS,
            reported_latency_offset_ms: 0,
            accept_capture_system_audio: false,
            unfocused_duck_tenths_db: DEFAULT_UNFOCUSED_DUCK_TENTHS_DB,
            enable_call_watcher: false,
            ignore_call_clients: Vec::new(),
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

    fn dead_loopback_addr() -> String {
        let probe_sock = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let addr = probe_sock.local_addr().unwrap().to_string();
        drop(probe_sock);
        addr
    }

    fn passive_peer_spec(peer_id: PeerId, addr: String, gain_tenths_db: i16) -> PeerLinkSpec {
        PeerLinkSpec {
            peer_id,
            addr,
            pin: None,
            capture_system_audio: false,
            system_audio_target: None,
            send_mic: false,
            mic_device: None,
            play_remote_audio: false,
            out_device: None,
            virtual_mic: false,
            virtual_headphones: false,
            reported_latency_ms: crate::live::DEFAULT_REPORTED_LATENCY_MS,
            gain_tenths_db,
            dtx: true,
            fec: false,
            adaptive: true,
            codec: Some(AudioCodec::PcmS16Le),
        }
    }

    fn test_daemon_cfg(cfg_dir: PathBuf, sock_path: PathBuf) -> DaemonConfig {
        DaemonConfig {
            bind_addr: "127.0.0.1:0".parse().unwrap(),
            config_dir: Some(cfg_dir),
            socket_path: Some(sock_path),
            allow_untrusted: true,
            accept_virtual_mic: false,
            accept_virtual_headphones: false,
            accept_reported_latency_ms: crate::live::DEFAULT_REPORTED_LATENCY_MS,
            reported_latency_offset_ms: 0,
            accept_capture_system_audio: false,
            unfocused_duck_tenths_db: DEFAULT_UNFOCUSED_DUCK_TENTHS_DB,
            enable_call_watcher: false,
            ignore_call_clients: Vec::new(),
        }
    }

    fn spawn_manifest_quic_peer(
        manifest: CapabilityManifest,
    ) -> (SocketAddr, Arc<QuicPeer>, JoinHandle<()>) {
        let peer_quic = Arc::new(
            QuicPeer::bind("127.0.0.1:0".parse().unwrap(), PeerPinPolicy::AnyMlDsa65Rpk).unwrap(),
        );
        let addr = peer_quic.local_addr().unwrap();
        let server_quic = Arc::clone(&peer_quic);
        let task = tokio::spawn(async move {
            let Ok(conn) = server_quic.accept().await else {
                return;
            };
            if let Ok((mut tx, mut rx)) = conn.accept_control_stream().await {
                let _ = rx.recv().await;
                let _ = tx.send(&ControlMessage::Hello { manifest }).await;
            }
            // Hold the loopback QUIC connection open until the test aborts this task.
            std::future::pending::<()>().await;
        });
        (addr, peer_quic, task)
    }

    #[tokio::test]
    async fn focus_peer_ducks_unfocused_peer_and_raises_focused_peer() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg_dir = tmp.path().join("cfg");
        let sock_path = tmp.path().join("run").join("io-fabric.sock");
        let peer_a = PeerId::new("peer-a").unwrap();
        let peer_b = PeerId::new("peer-b").unwrap();

        let cfg = test_daemon_cfg(cfg_dir, sock_path.clone());
        let server = tokio::spawn(async move { run_daemon(cfg).await });
        wait_for_socket(&sock_path).await;

        let client = UnixFabricClient::new(sock_path.clone());
        tokio::task::spawn_blocking({
            let c = client.clone();
            let a = peer_a.clone();
            let b = peer_b.clone();
            move || {
                c.connect_peer(passive_peer_spec(a.clone(), dead_loopback_addr(), 0))
                    .unwrap();
                c.connect_peer(passive_peer_spec(b.clone(), dead_loopback_addr(), 0))
                    .unwrap();

                let ack = c.focus_peer(a.clone()).unwrap();
                assert!(ack.contains("focused peer-a"), "unexpected ack: {ack}");
                assert!(
                    ack.contains("raised peer-a to 0.0 dB"),
                    "unexpected ack: {ack}"
                );
                assert!(
                    ack.contains("ducked peer-b to -6.0 dB"),
                    "unexpected ack: {ack}"
                );

                let st = c.status().unwrap();
                assert_eq!(st.focused_peer, a);
                let snap_a = st.peers.iter().find(|p| p.peer_id == a).unwrap();
                let snap_b = st.peers.iter().find(|p| p.peer_id == b).unwrap();
                assert_eq!(snap_a.gain_tenths_db, 0);
                assert_eq!(snap_b.gain_tenths_db, -60);

                c.call(&DaemonRequest::Shutdown).unwrap();
            }
        })
        .await
        .unwrap();

        server.await.unwrap().unwrap();
        assert!(!sock_path.exists());
    }

    #[tokio::test]
    async fn focus_peer_respects_busy_auto_pin_and_ducks_after_unpin() {
        use io_fabric_protocol::{EndpointDescriptor, EndpointDirection, EndpointKind};

        let tmp = tempfile::tempdir().unwrap();
        let cfg_dir = tmp.path().join("cfg");
        let sock_path = tmp.path().join("run").join("io-fabric.sock");
        let peer_a = PeerId::new("peer-a").unwrap();
        let peer_b = PeerId::new("peer-b").unwrap();
        let mic_id = EndpointId::new("mic-1").unwrap();

        let peer_a_manifest = CapabilityManifest {
            peer_id: peer_a.clone(),
            hostname: "peer-a.local".to_owned(),
            os: OsKind::MacOs,
            endpoints: vec![EndpointDescriptor {
                id: mic_id.clone(),
                label: "Call Mic".to_owned(),
                kind: EndpointKind::AudioIn,
                direction: EndpointDirection::Source,
                supports_virtual_injection: false,
                audio_format: None,
                bluetooth_mac: None,
                tags: Vec::new(),
                is_default: true,
            }],
            bluetooth_devices: Vec::new(),
        };
        let (peer_a_addr, peer_a_quic, peer_a_task) = spawn_manifest_quic_peer(peer_a_manifest);

        let cfg = test_daemon_cfg(cfg_dir, sock_path.clone());
        let server = tokio::spawn(async move { run_daemon(cfg).await });
        wait_for_socket(&sock_path).await;

        let client = UnixFabricClient::new(sock_path.clone());
        tokio::task::spawn_blocking({
            let c = client.clone();
            let a = peer_a.clone();
            let b = peer_b.clone();
            let addr_a = peer_a_addr.to_string();
            move || {
                c.connect_peer(passive_peer_spec(a.clone(), addr_a, 0))
                    .unwrap();
                c.connect_peer(passive_peer_spec(b.clone(), dead_loopback_addr(), -60))
                    .unwrap();
            }
        })
        .await
        .unwrap();

        // Wait for the loopback QUIC Hello handshake to register peer-a's manifest.
        let mut connected = false;
        for _ in 0..80 {
            let c = client.clone();
            let a = peer_a.clone();
            let ready = tokio::task::spawn_blocking(move || {
                let st = c.status().unwrap();
                st.peers.iter().find(|p| p.peer_id == a).is_some_and(|p| {
                    p.state == PeerLinkState::Connected && p.remote_manifest.is_some()
                })
            })
            .await
            .unwrap();
            if ready {
                connected = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(connected, "peer-a did not connect and deliver manifest");

        tokio::task::spawn_blocking({
            let c = client.clone();
            let a = peer_a.clone();
            let b = peer_b.clone();
            let mic = mic_id.clone();
            move || {
                c.set_rule(RouteRule {
                    rule_id: "call-mic".to_owned(),
                    selector: EndpointSelector::exact(a.clone(), mic.clone()),
                    policy: RoutingPolicy::FollowFocusUnlessBusy,
                })
                .unwrap();

                // Focus peer-a, mark mic-1 busy -> auto-pins peer-a.
                c.focus_peer(a.clone()).unwrap();
                c.set_endpoint_busy(a.clone(), mic.clone(), true).unwrap();

                let pinned_st = c.status().unwrap();
                assert_eq!(pinned_st.pinned_rules.get("call-mic"), Some(&a));

                // Focusing peer-b raises peer-b while keeping pinned peer-a at 0.0 dB and Connected.
                let ack = c.focus_peer(b.clone()).unwrap();
                assert!(
                    ack.contains("kept peer-a pinned at 0.0 dB"),
                    "unexpected ack: {ack}"
                );
                assert!(
                    ack.contains("raised peer-b to 0.0 dB"),
                    "unexpected ack: {ack}"
                );
                let after_pin_focus = c.status().unwrap();
                let snap_a = after_pin_focus
                    .peers
                    .iter()
                    .find(|p| p.peer_id == a)
                    .unwrap();
                let snap_b = after_pin_focus
                    .peers
                    .iter()
                    .find(|p| p.peer_id == b)
                    .unwrap();
                assert_eq!(snap_a.gain_tenths_db, 0);
                assert_eq!(snap_a.state, PeerLinkState::Connected);
                assert_eq!(snap_b.gain_tenths_db, 0);

                // Clearing busy unpins peer-a; focusing peer-b now ducks peer-a to -6.0 dB.
                c.set_endpoint_busy(a.clone(), mic, false).unwrap();
                let unpinned_st = c.status().unwrap();
                assert!(!unpinned_st.pinned_rules.contains_key("call-mic"));

                let ack2 = c.focus_peer(b.clone()).unwrap();
                assert!(
                    ack2.contains("ducked peer-a to -6.0 dB"),
                    "unexpected ack: {ack2}"
                );
                let after_unpin_focus = c.status().unwrap();
                let snap_a = after_unpin_focus
                    .peers
                    .iter()
                    .find(|p| p.peer_id == a)
                    .unwrap();
                let snap_b = after_unpin_focus
                    .peers
                    .iter()
                    .find(|p| p.peer_id == b)
                    .unwrap();
                assert_eq!(snap_a.gain_tenths_db, -60);
                assert_eq!(snap_a.state, PeerLinkState::Connected);
                assert_eq!(snap_b.gain_tenths_db, 0);

                c.call(&DaemonRequest::Shutdown).unwrap();
            }
        })
        .await
        .unwrap();

        peer_a_task.abort();
        peer_a_quic.close();
        server.await.unwrap().unwrap();
        assert!(!sock_path.exists());
    }

    #[tokio::test]
    async fn set_track_gain_overrides_live_gain_and_persists_without_dropping_quic() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg_dir = tmp.path().join("cfg");
        let sock_path = tmp.path().join("run").join("io-fabric.sock");
        let peer_a = PeerId::new("peer-a").unwrap();

        let manifest = CapabilityManifest {
            peer_id: peer_a.clone(),
            hostname: "peer-a.local".to_owned(),
            os: OsKind::MacOs,
            endpoints: Vec::new(),
            bluetooth_devices: Vec::new(),
        };
        let (peer_a_addr, peer_a_quic, peer_a_task) = spawn_manifest_quic_peer(manifest);

        let cfg = test_daemon_cfg(cfg_dir.clone(), sock_path.clone());
        let server = tokio::spawn(async move { run_daemon(cfg).await });
        wait_for_socket(&sock_path).await;

        let client = UnixFabricClient::new(sock_path.clone());
        tokio::task::spawn_blocking({
            let c = client.clone();
            let a = peer_a.clone();
            let addr_a = peer_a_addr.to_string();
            move || {
                c.connect_peer(passive_peer_spec(a.clone(), addr_a, 0))
                    .unwrap();
            }
        })
        .await
        .unwrap();

        let mut connected = false;
        for _ in 0..80 {
            let c = client.clone();
            let a = peer_a.clone();
            let ready = tokio::task::spawn_blocking(move || {
                let st = c.status().unwrap();
                st.peers
                    .iter()
                    .find(|p| p.peer_id == a)
                    .is_some_and(|p| p.state == PeerLinkState::Connected)
            })
            .await
            .unwrap();
            if ready {
                connected = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(connected, "peer-a did not reach Connected");

        tokio::task::spawn_blocking({
            let c = client.clone();
            let a = peer_a.clone();
            move || {
                // Override gain explicitly via SetTrackGain (io-fabric duck).
                c.set_track_gain(a.clone(), -95).unwrap();

                let st = c.status().unwrap();
                let snap_a = st.peers.iter().find(|p| p.peer_id == a).unwrap();
                assert_eq!(snap_a.gain_tenths_db, -95);
                assert_eq!(snap_a.state, PeerLinkState::Connected);

                let persisted = LinkStore::in_dir(&cfg_dir).load().unwrap();
                assert_eq!(persisted.len(), 1);
                assert_eq!(persisted[0].gain_tenths_db, -95);

                c.call(&DaemonRequest::Shutdown).unwrap();
            }
        })
        .await
        .unwrap();

        peer_a_task.abort();
        peer_a_quic.close();
        server.await.unwrap().unwrap();
        assert!(!sock_path.exists());
    }

    fn make_test_daemon_state(cfg_dir: &Path, local_peer: PeerId) -> Arc<Mutex<DaemonState>> {
        let quic = Arc::new(
            QuicPeer::bind("127.0.0.1:0".parse().unwrap(), PeerPinPolicy::AnyMlDsa65Rpk).unwrap(),
        );
        let listen_addr = quic.local_addr().unwrap().to_string();
        let local_manifest = CapabilityManifest {
            peer_id: local_peer.clone(),
            hostname: "local-test".to_owned(),
            os: OsKind::Linux,
            endpoints: Vec::new(),
            bluetooth_devices: Vec::new(),
        };
        let mut arbiter = LeaseArbiter::new(local_peer);
        arbiter.register_manifest(local_manifest.clone());
        Arc::new(Mutex::new(DaemonState {
            local_fingerprint: "0".repeat(64),
            listen_addr,
            local_manifest,
            arbiter,
            trust_store: TrustStore::in_dir(cfg_dir),
            link_store: LinkStore::in_dir(cfg_dir),
            allowlist: Arc::new(RwLock::new(Vec::new())),
            unfocused_duck_tenths_db: DEFAULT_UNFOCUSED_DUCK_TENTHS_DB,
            reported_latency_offset_ms: 0,
            ignore_call_clients: Vec::new(),
            call_pin_tracker: CallPinTracker::with_default_hysteresis(),
            active_call_clients: Vec::new(),
            os_call_busy_endpoints: Vec::new(),
            os_call_pinned_peer: None,
            audio_suspensions: BTreeMap::new(),
            next_suspension_token: 0,
            peers: BTreeMap::new(),
            quic,
            shutdown: Arc::new(Notify::new()),
        }))
    }

    fn insert_test_peer(guard: &mut DaemonState, peer_id: PeerId) {
        guard.arbiter.register_peer(peer_id.clone());
        guard.peers.insert(
            peer_id.clone(),
            ManagedPeer {
                snapshot: PeerLinkSnapshot {
                    peer_id,
                    remote_addr: "127.0.0.1:45454".to_owned(),
                    fingerprint: None,
                    state: PeerLinkState::Connected,
                    rtt_ms: Some(1),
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
                    reordered_recovered: 0,
                    fec_recovered: 0,
                    plc_concealed: 0,
                    dtx_suppressed_frames: 0,
                    active_profile: "LAN PCM".to_owned(),
                    fec_enabled: false,
                    remote_output_latency_ms: 0,
                    remote_manifest: None,
                },
                live_stats: Arc::new(std::sync::Mutex::new(None)),
                live_gain: LiveGainControl::new(0),
                live_suspend: LiveAudioSuspend::new(false),
                send_mic: false,
                cancel: Arc::new(AtomicBool::new(false)),
                task: tokio::spawn(std::future::pending()),
            },
        );
    }

    #[tokio::test]
    async fn call_activity_autopins_follow_focus_rule_with_hysteresis_and_releases() {
        use io_fabric_protocol::{EndpointDescriptor, EndpointDirection};

        let tmp = tempfile::tempdir().unwrap();
        let peer_a = PeerId::new("peer-a").unwrap();
        let peer_b = PeerId::new("peer-b").unwrap();
        let mic_id = EndpointId::new("mic-1").unwrap();
        let state = make_test_daemon_state(tmp.path(), peer_a.clone());

        {
            let mut guard = state.lock().await;
            insert_test_peer(&mut guard, peer_a.clone());
            insert_test_peer(&mut guard, peer_b.clone());
            guard.arbiter.register_manifest(CapabilityManifest {
                peer_id: peer_a.clone(),
                hostname: "peer-a.local".to_owned(),
                os: OsKind::MacOs,
                endpoints: vec![EndpointDescriptor {
                    id: mic_id.clone(),
                    label: "Call Mic".to_owned(),
                    kind: EndpointKind::AudioIn,
                    direction: EndpointDirection::Source,
                    supports_virtual_injection: false,
                    audio_format: None,
                    bluetooth_mac: None,
                    tags: Vec::new(),
                    is_default: true,
                }],
                bluetooth_devices: Vec::new(),
            });
            guard.arbiter.set_rule(RouteRule {
                rule_id: "call-mic".to_owned(),
                selector: EndpointSelector::exact(peer_a.clone(), mic_id),
                policy: RoutingPolicy::FollowFocusUnlessBusy,
            });
            guard.arbiter.focus_peer(&peer_a, None).unwrap();
        }

        let t0 = Instant::now();
        let zoom_active = CallActivitySnapshot {
            mic_in_use: true,
            active_clients: vec!["Zoom".to_owned()],
        };
        let idle = CallActivitySnapshot {
            mic_in_use: false,
            active_clients: Vec::new(),
        };

        // Call starts -> pins call-mic to peer-a.
        {
            let mut guard = state.lock().await;
            assert_eq!(
                guard.apply_call_activity_snapshot(&zoom_active, t0),
                CallPinTransition::Pin
            );
            let status = guard.snapshot();
            assert_eq!(status.active_call_clients, vec!["Zoom".to_owned()]);
            assert_eq!(status.pinned_rules.get("call-mic"), Some(&peer_a));
        }

        let ack = dispatch_request(
            DaemonRequest::FocusPeer {
                peer_id: peer_b.clone(),
            },
            &state,
        )
        .await;
        match ack {
            DaemonResponse::Ack { message } => {
                assert!(
                    message.contains("kept peer-a pinned at 0.0 dB"),
                    "unexpected ack: {message}"
                );
            }
            other => panic!("expected Ack, got {other:?}"),
        }
        {
            let guard = state.lock().await;
            assert_eq!(guard.peers.get(&peer_a).unwrap().snapshot.gain_tenths_db, 0);
            assert_eq!(guard.peers.get(&peer_b).unwrap().snapshot.gain_tenths_db, 0);
        }

        // Hysteresis holds pin at +1.0s and +2.5s.
        {
            let mut guard = state.lock().await;
            assert_eq!(
                guard.apply_call_activity_snapshot(&idle, t0 + Duration::from_secs(1)),
                CallPinTransition::Unchanged
            );
            assert_eq!(
                guard.apply_call_activity_snapshot(&idle, t0 + Duration::from_millis(2500)),
                CallPinTransition::Unchanged
            );
            assert_eq!(guard.snapshot().pinned_rules.get("call-mic"), Some(&peer_a));
        }
        let _ = dispatch_request(
            DaemonRequest::FocusPeer {
                peer_id: peer_b.clone(),
            },
            &state,
        )
        .await;
        assert_eq!(
            state
                .lock()
                .await
                .peers
                .get(&peer_a)
                .unwrap()
                .snapshot
                .gain_tenths_db,
            0
        );

        // Brief unmute resets hysteresis and keeps pin.
        {
            let mut guard = state.lock().await;
            assert_eq!(
                guard.apply_call_activity_snapshot(&zoom_active, t0 + Duration::from_millis(2800)),
                CallPinTransition::Unchanged
            );
            // Call ends at t0 + 5s, unpins after >= 3s hysteresis at t0 + 8.1s.
            assert_eq!(
                guard.apply_call_activity_snapshot(&idle, t0 + Duration::from_secs(5)),
                CallPinTransition::Unchanged
            );
            assert_eq!(
                guard.apply_call_activity_snapshot(&idle, t0 + Duration::from_millis(8100)),
                CallPinTransition::Unpin
            );
            let status = guard.snapshot();
            assert!(!status.pinned_rules.contains_key("call-mic"));
            assert_eq!(status.active_call_clients, Vec::<String>::new());
        }

        // After unpin, FocusPeer to peer-b ducks peer-a to -6.0 dB.
        let ack2 = dispatch_request(DaemonRequest::FocusPeer { peer_id: peer_b }, &state).await;
        match ack2 {
            DaemonResponse::Ack { message } => {
                assert!(
                    message.contains("ducked peer-a to -6.0 dB"),
                    "unexpected ack: {message}"
                );
            }
            other => panic!("expected Ack, got {other:?}"),
        }
        let mut guard = state.lock().await;
        assert_eq!(
            guard.peers.get(&peer_a).unwrap().snapshot.gain_tenths_db,
            -60
        );
        for (_, peer) in std::mem::take(&mut guard.peers) {
            peer.task.abort();
        }
        guard.quic.close();
    }

    #[tokio::test]
    async fn call_activity_zero_config_autopins_focused_peer_and_releases() {
        let tmp = tempfile::tempdir().unwrap();
        let peer_a = PeerId::new("peer-a").unwrap();
        let peer_b = PeerId::new("peer-b").unwrap();
        let state = make_test_daemon_state(tmp.path(), peer_a.clone());

        {
            let mut guard = state.lock().await;
            insert_test_peer(&mut guard, peer_a.clone());
            insert_test_peer(&mut guard, peer_b.clone());
            guard.arbiter.focus_peer(&peer_a, None).unwrap();
        }

        let t0 = Instant::now();
        let chrome_active = CallActivitySnapshot {
            mic_in_use: true,
            active_clients: vec!["Google Chrome".to_owned()],
        };
        let idle = CallActivitySnapshot {
            mic_in_use: false,
            active_clients: Vec::new(),
        };

        {
            let mut guard = state.lock().await;
            assert_eq!(
                guard.apply_call_activity_snapshot(&chrome_active, t0),
                CallPinTransition::Pin
            );
            let status = guard.snapshot();
            assert_eq!(status.pinned_rules.get("os-call"), Some(&peer_a));
            assert_eq!(status.active_call_clients, vec!["Google Chrome".to_owned()]);
        }

        let ack = dispatch_request(
            DaemonRequest::FocusPeer {
                peer_id: peer_b.clone(),
            },
            &state,
        )
        .await;
        match ack {
            DaemonResponse::Ack { message } => {
                assert!(
                    message.contains("kept peer-a pinned at 0.0 dB"),
                    "unexpected ack: {message}"
                );
            }
            other => panic!("expected Ack, got {other:?}"),
        }
        assert_eq!(
            state
                .lock()
                .await
                .peers
                .get(&peer_a)
                .unwrap()
                .snapshot
                .gain_tenths_db,
            0
        );

        // Release after >= 3s hysteresis.
        {
            let mut guard = state.lock().await;
            assert_eq!(
                guard.apply_call_activity_snapshot(&idle, t0 + Duration::from_secs(1)),
                CallPinTransition::Unchanged
            );
            assert_eq!(
                guard.apply_call_activity_snapshot(&idle, t0 + Duration::from_millis(4100)),
                CallPinTransition::Unpin
            );
            assert!(!guard.snapshot().pinned_rules.contains_key("os-call"));
        }

        let ack2 = dispatch_request(DaemonRequest::FocusPeer { peer_id: peer_b }, &state).await;
        match ack2 {
            DaemonResponse::Ack { message } => {
                assert!(
                    message.contains("ducked peer-a to -6.0 dB"),
                    "unexpected ack: {message}"
                );
            }
            other => panic!("expected Ack, got {other:?}"),
        }
        let mut guard = state.lock().await;
        assert_eq!(
            guard.peers.get(&peer_a).unwrap().snapshot.gain_tenths_db,
            -60
        );
        for (_, peer) in std::mem::take(&mut guard.peers) {
            peer.task.abort();
        }
        guard.quic.close();
    }

    #[tokio::test]
    async fn ignored_call_clients_do_not_pin_os_call_while_real_calls_still_pin() {
        let tmp = tempfile::tempdir().unwrap();
        let peer_a = PeerId::new("peer-a").unwrap();
        let peer_b = PeerId::new("peer-b").unwrap();
        let state = make_test_daemon_state(tmp.path(), peer_a.clone());
        {
            let mut guard = state.lock().await;
            guard.ignore_call_clients = vec!["hex".to_owned(), "anomaly.hex".to_owned()];
            insert_test_peer(&mut guard, peer_a.clone());
            insert_test_peer(&mut guard, peer_b.clone());
        }

        let t0 = Instant::now();
        let dictation_only = CallActivitySnapshot {
            mic_in_use: true,
            active_clients: vec!["anomaly.hex".to_owned(), "hex".to_owned()],
        };
        {
            let mut guard = state.lock().await;
            assert_eq!(
                guard.apply_call_activity_snapshot(&dictation_only, t0),
                CallPinTransition::Unchanged
            );
            let status = guard.snapshot();
            assert!(!status.pinned_rules.contains_key("os-call"));
            assert_eq!(status.active_call_clients, Vec::<String>::new());
        }

        // A real call alongside always-on dictation still pins and reports only the real call.
        let mixed_call = CallActivitySnapshot {
            mic_in_use: true,
            active_clients: vec!["ZOOM VoiceEngine".to_owned(), "anomaly.hex".to_owned()],
        };
        {
            let mut guard = state.lock().await;
            assert_eq!(
                guard.apply_call_activity_snapshot(&mixed_call, t0 + Duration::from_secs(1)),
                CallPinTransition::Pin
            );
            let status = guard.snapshot();
            assert_eq!(status.pinned_rules.get("os-call"), Some(&peer_a));
            assert_eq!(
                status.active_call_clients,
                vec!["ZOOM VoiceEngine".to_owned()]
            );
            for (_, peer) in std::mem::take(&mut guard.peers) {
                peer.task.abort();
            }
            guard.quic.close();
        }
    }

    #[tokio::test]
    async fn suspend_peer_audio_ttl_expiry_and_disconnect_auto_resume() {
        let tmp = tempfile::tempdir().unwrap();
        let sock = tmp.path().join("io-fabric.sock");
        let cfg_dir = tmp.path().join("cfg");

        let daemon_handle = tokio::spawn({
            let sock = sock.clone();
            let cfg_dir = cfg_dir.clone();
            async move {
                run_daemon(DaemonConfig {
                    bind_addr: "127.0.0.1:0".parse().unwrap(),
                    config_dir: Some(cfg_dir),
                    socket_path: Some(sock),
                    allow_untrusted: true,
                    accept_virtual_mic: false,
                    accept_virtual_headphones: false,
                    accept_reported_latency_ms: 240,
                    reported_latency_offset_ms: 0,
                    accept_capture_system_audio: false,
                    unfocused_duck_tenths_db: DEFAULT_UNFOCUSED_DUCK_TENTHS_DB,
                    enable_call_watcher: false,
                    ignore_call_clients: Vec::new(),
                })
                .await
                .unwrap();
            }
        });

        for _ in 0..40 {
            if sock.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(sock.exists(), "daemon socket did not appear");

        let peer_id = PeerId::new("actuallymaybe-linux").unwrap();
        let client = UnixFabricClient::new(sock.clone());

        // 1. Short TTL lease expires automatically without explicit ResumePeerAudio.
        let pid_clone = peer_id.clone();
        let client_c = client.clone();
        tokio::task::spawn_blocking(move || {
            client_c
                .suspend_peer_audio(pid_clone, "somewhere-ttl".to_owned(), 150)
                .unwrap();
            let st = client_c.status().unwrap();
            assert_eq!(st.suspended_audio.len(), 1);
            assert_eq!(st.suspended_audio[0].holder, "somewhere-ttl");
        })
        .await
        .unwrap();

        tokio::time::sleep(Duration::from_millis(450)).await;
        let client_c = client.clone();
        tokio::task::spawn_blocking(move || {
            let st = client_c.status().unwrap();
            assert!(
                st.suspended_audio.is_empty(),
                "TTL suspension should auto-expire, got {:?}",
                st.suspended_audio
            );
        })
        .await
        .unwrap();

        // 2. Disconnect-bound guard resumes immediately on drop without waiting for 60s TTL.
        let pid_clone = peer_id.clone();
        let client_c = client.clone();
        let guard = tokio::task::spawn_blocking(move || {
            let g = client_c
                .hold_peer_audio_suspension(pid_clone, "somewhere-session".to_owned(), 60_000)
                .unwrap();
            let st = client_c.status().unwrap();
            assert_eq!(st.suspended_audio.len(), 1);
            assert_eq!(st.suspended_audio[0].holder, "somewhere-session");
            g
        })
        .await
        .unwrap();

        drop(guard);
        tokio::time::sleep(Duration::from_millis(100)).await;
        let client_c = client.clone();
        tokio::task::spawn_blocking(move || {
            let st = client_c.status().unwrap();
            assert!(
                st.suspended_audio.is_empty(),
                "disconnect-bound suspension must auto-resume immediately on EOF, got {:?}",
                st.suspended_audio
            );
            client_c.call(&DaemonRequest::Shutdown).unwrap();
        })
        .await
        .unwrap();

        daemon_handle.await.unwrap();
    }

    #[tokio::test]
    async fn live_stats_updates_flow_into_daemon_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let state = make_test_daemon_state(dir.path(), PeerId::new("mac").unwrap());
        let peer_id = PeerId::new("linux-desk").unwrap();

        let stats_sink = {
            let mut guard = state.lock().await;
            insert_test_peer(&mut guard, peer_id.clone());
            // Before any stats tick arrives, initial handshake RTT is preserved.
            let initial = guard.snapshot();
            assert_eq!(initial.peers[0].rtt_ms, Some(1));
            assert_eq!(initial.peers[0].tx_packets, 0);
            Arc::clone(&guard.peers.get(&peer_id).unwrap().live_stats)
        };

        let sample = SessionStats {
            rtt_ms: 17,
            remote_output_latency_ms: 240,
            tx_packets: 500,
            rx_packets: 498,
            reordered_recovered: 3,
            fec_recovered: 2,
            plc_concealed: 1,
            dtx_suppressed_frames: 42,
            active_profile: "Wi-Fi FEC",
            fec_enabled: true,
            audio: io_fabric_audio::RingStats {
                queued_frames: 1920,
                target_frames: 1920,
                underruns: 4,
                overruns: 5,
                out_of_order_dropped: 0,
                deadman_silenced: 6,
                revoked: false,
            },
            mic: io_fabric_audio::RingStats {
                queued_frames: 480,
                target_frames: 480,
                underruns: 7,
                overruns: 0,
                out_of_order_dropped: 0,
                deadman_silenced: 8,
                revoked: false,
            },
        };
        *stats_sink.lock().unwrap() = Some(sample);

        let snap = state.lock().await.snapshot();
        let peer = &snap.peers[0];
        assert_eq!(peer.rtt_ms, Some(17));
        assert_eq!(peer.remote_output_latency_ms, 240);
        assert_eq!(peer.tx_packets, 500);
        assert_eq!(peer.rx_packets, 498);
        assert_eq!(peer.reordered_recovered, 3);
        assert_eq!(peer.fec_recovered, 2);
        assert_eq!(peer.plc_concealed, 1);
        assert_eq!(peer.dtx_suppressed_frames, 42);
        assert_eq!(peer.active_profile, "Wi-Fi FEC");
        assert!(peer.fec_enabled);
        assert_eq!(peer.audio_queued_frames, 1920);
        assert_eq!(peer.audio_underruns, 4);
        assert_eq!(peer.audio_overruns, 5);
        assert_eq!(peer.audio_deadman, 6);
        assert_eq!(peer.mic_queued_frames, 480);
        assert_eq!(peer.mic_underruns, 7);
        assert_eq!(peer.mic_deadman, 8);
    }
}
