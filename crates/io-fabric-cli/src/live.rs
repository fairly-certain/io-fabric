//! Live Phase 2 QUIC duplex audio/mic session runner (`io-fabric serve` & `io-fabric patch`).

use bytes::Bytes;
use io_fabric_actuators::discover_local_manifest;
use io_fabric_audio::{
    AdaptiveJitterConfig, AdaptiveLinkConfig, AdaptiveLinkController, AudioCodec,
    DEFAULT_FRAME_SAMPLES, DEFAULT_SAMPLE_RATE_HZ, DtxConfig, DtxDecision, DtxGate,
    FecAudioReceiver, FecAudioSender, LinkProfile, LinkTelemetrySample, LockFreeAudioInput,
    LockFreeAudioOutput, OrderedPacket, PLAYBACK_DEADMAN_MS, ReorderBuffer, RingStats,
    ToneGenerator, lock_free_audio_pair,
};
use io_fabric_transport::quic::{ControlReceiver, ControlSender};
use io_fabric_transport::{
    AUDIO_FLAG_DTX_SILENCE, AudioFrame, ControlMessage, FabricConnection, NodeFingerprint,
    PeerPinPolicy, QuicPeer, WireCodec,
};
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI16, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::Notify;

/// Well-known track IDs for symmetric duplex audio/mic links.
pub(crate) const TRACK_SYSTEM_AUDIO: u32 = 1;
pub(crate) const TRACK_MIC_UPLINK: u32 = 2;

/// Default initial advertised output latency in milliseconds for the Linux virtual headphone sink.
pub(crate) const DEFAULT_REPORTED_LATENCY_MS: u32 = 240;

/// Lock-free + instant-notify advertised latency handle shared between control-stream
/// `LinkFeedback` telemetry and the Linux virtual headphone sink sender task.
#[derive(Clone, Debug)]
pub(crate) struct LiveReportedLatency {
    latency_ms: Arc<AtomicU32>,
    changed: Arc<Notify>,
}

impl LiveReportedLatency {
    pub(crate) fn new(initial_ms: u32) -> Self {
        Self {
            latency_ms: Arc::new(AtomicU32::new(initial_ms)),
            changed: Arc::new(Notify::new()),
        }
    }

    #[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
    pub(crate) fn get(&self) -> u32 {
        self.latency_ms.load(Ordering::Acquire)
    }

    /// Update the advertised latency in milliseconds, notifying waiters only when changed.
    pub(crate) fn set(&self, latency_ms: u32) {
        let prev = self.latency_ms.swap(latency_ms, Ordering::AcqRel);
        if prev != latency_ms {
            self.changed.notify_waiters();
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) async fn notified(&self) {
        self.changed.notified().await;
    }
}

/// Apply refined remote output latency (ms) to the live virtual headphone sink handle.
/// Track 4B plugs remote output latency from `ControlMessage::LinkFeedback` directly into
/// `apply_remote_output_latency(&live_latency_ctrl, remote_output_latency_ms)`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn apply_remote_output_latency(handle: &LiveReportedLatency, latency_ms: u32) {
    handle.set(latency_ms);
}

/// Lock-free + instant-notify live gain handle shared between `io-fabric daemon` and a running
/// [`run_connected_session`], allowing focus-coupled ducking and explicit `SetTrackGain` updates
/// without dropping or reconnecting QUIC.
#[derive(Clone, Debug)]
pub(crate) struct LiveGainControl {
    tenths_db: Arc<AtomicI16>,
    changed: Arc<Notify>,
}

impl LiveGainControl {
    pub(crate) fn new(initial_tenths_db: i16) -> Self {
        Self {
            tenths_db: Arc::new(AtomicI16::new(initial_tenths_db)),
            changed: Arc::new(Notify::new()),
        }
    }

    pub(crate) fn get(&self) -> i16 {
        self.tenths_db.load(Ordering::Acquire)
    }

    pub(crate) fn set(&self, tenths_db: i16) {
        self.tenths_db.store(tenths_db, Ordering::Release);
        self.changed.notify_waiters();
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) async fn notified(&self) {
        self.changed.notified().await;
    }
}

/// Lock-free + instant-notify live audio suspension handle shared between `io-fabric daemon`
/// and a running [`run_connected_session`]. When suspended (for example while a co-resident
/// `Somewhere` screen-share session holds a `SuspendPeerAudio` lease for the same peer), system
/// audio capture transmission and incoming system audio playback are cleanly muted without
/// dropping the QUIC session or affecting microphone routing.
#[derive(Clone, Debug)]
pub(crate) struct LiveAudioSuspend {
    suspended: Arc<AtomicBool>,
    changed: Arc<Notify>,
}

impl LiveAudioSuspend {
    pub(crate) fn new(initial: bool) -> Self {
        Self {
            suspended: Arc::new(AtomicBool::new(initial)),
            changed: Arc::new(Notify::new()),
        }
    }

    pub(crate) fn is_suspended(&self) -> bool {
        self.suspended.load(Ordering::Acquire)
    }

    pub(crate) fn set(&self, suspended: bool) {
        let prev = self.suspended.swap(suspended, Ordering::AcqRel);
        if prev != suspended {
            self.changed.notify_waiters();
        }
    }
}

/// Tenths-of-dB gain value that maps to exact linear `0.0` via `tenths_db_to_linear`.
const MUTED_GAIN_TENTHS_DB: i16 = -1_000;

/// Effective playback gain taking [`LiveAudioSuspend`] into account.
fn effective_playback_gain_tenths_db(
    live_gain: &LiveGainControl,
    live_suspend: &LiveAudioSuspend,
) -> i16 {
    if live_suspend.is_suspended() {
        MUTED_GAIN_TENTHS_DB
    } else {
        live_gain.get()
    }
}

/// Human-readable display label for a [`LinkProfile`].
pub(crate) const fn profile_display_name(profile: LinkProfile) -> &'static str {
    match profile {
        LinkProfile::LanPcm => "LAN PCM",
        LinkProfile::WifiFec => "Wi-Fi FEC",
        LinkProfile::RobustWan => "Robust WAN",
    }
}

/// Lock-free active [`LinkProfile`] handle shared between the control-stream receiver and
/// async [`AudioTrackSender`] tasks without mutexes or touching `CoreAudio` callbacks.
#[derive(Clone, Debug)]
pub(crate) struct LiveLinkProfile {
    profile: Arc<AtomicU8>,
}

impl LiveLinkProfile {
    const fn encode(profile: LinkProfile) -> u8 {
        match profile {
            LinkProfile::LanPcm => 0,
            LinkProfile::WifiFec => 1,
            LinkProfile::RobustWan => 2,
        }
    }

    const fn decode(raw: u8) -> LinkProfile {
        match raw {
            1 => LinkProfile::WifiFec,
            2 => LinkProfile::RobustWan,
            _ => LinkProfile::LanPcm,
        }
    }

    pub(crate) fn new(initial: LinkProfile) -> Self {
        Self {
            profile: Arc::new(AtomicU8::new(Self::encode(initial))),
        }
    }

    pub(crate) fn get(&self) -> LinkProfile {
        Self::decode(self.profile.load(Ordering::Acquire))
    }

    pub(crate) fn set(&self, profile: LinkProfile) {
        self.profile.store(Self::encode(profile), Ordering::Release);
    }
}

/// Format an actionable error message when macOS `CoreAudio` Process Tap capture fails to start.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn format_macos_capture_start_error(err: &str) -> String {
    format!(
        "failed to start macOS CoreAudio Process Tap capture: {err}\n\
         macOS 14.2+ CoreAudio Process Tap requires System Audio Recording permission.\n\
         Enable it at System Settings -> Privacy & Security -> Screen & System Audio Recording -> System Audio Recording Only\n\
         for the terminal/app running io-fabric (or io-fabric itself), then restart it."
    )
}

/// Runtime options shared by `io-fabric serve` and `io-fabric patch`.
#[derive(Clone, Debug)]
pub(crate) struct LivePatchConfig {
    pub(crate) pin: Option<String>,
    /// Capture local system audio monitor and send as stereo track 1.
    pub(crate) capture_system_audio: bool,
    /// Optional explicit capture target name/substring.
    pub(crate) system_audio_target: Option<String>,
    /// Capture local microphone and send as mono track 2.
    pub(crate) send_mic: bool,
    /// Optional explicit mic name/substring (e.g. `"MacBook Pro Microphone"` or `"OBSBOT"`).
    pub(crate) mic_device: Option<String>,
    /// Play incoming stereo track 1 on local speakers/headphones.
    pub(crate) play_remote_audio: bool,
    /// Optional explicit output device name/substring (e.g. `"FreeBuds"`).
    pub(crate) out_device: Option<String>,
    /// Expose incoming mono track 2 as a zero-root virtual microphone (`PipeWire` on Linux).
    pub(crate) virtual_mic: bool,
    /// Expose a latency-compensated Linux `PipeWire` virtual headphone sink (`"IO Fabric Headphones"`).
    pub(crate) virtual_headphones: bool,
    /// Initial advertised output latency in milliseconds for the virtual headphone sink.
    pub(crate) reported_latency_ms: u32,
    /// Optional signed calibration offset (in ms) added to reported playback / virtual-headphone
    /// lip-sync latency (for example `+120` for Bluetooth headsets that under-report air delay).
    pub(crate) reported_latency_offset_ms: i32,
    /// Optional lock-free live latency handle refined by remote `LinkFeedback` telemetry.
    pub(crate) live_reported_latency: Option<LiveReportedLatency>,
    /// Optional gain/ducking in tenths of a dB for incoming remote audio (0 = unity, -60 = -6 dB).
    pub(crate) remote_audio_gain_tenths_db: i16,
    /// Optional lock-free live gain handle for zero-reconnect ducking and `SetTrackGain` updates.
    pub(crate) live_gain: Option<LiveGainControl>,
    /// Optional lock-free suspension handle for zero-reconnect `SuspendPeerAudio` leases.
    pub(crate) live_suspend: Option<LiveAudioSuspend>,
    /// Optional shared live estimate of remote playback + one-way network latency in ms,
    /// updated from incoming `LinkFeedback` so Linux virtual playback sinks (e.g. `PipeWire`
    /// `"IO Fabric Headphones"`) can advertise live lip-sync latency without locking.
    pub(crate) remote_latency_ms: Option<Arc<AtomicU32>>,
    /// Enable silence suppression (DTX / 2 Hz keepalive) on outgoing audio streams.
    pub(crate) dtx: bool,
    /// Enable 1-packet in-band piggyback IMA-ADPCM FEC for single-packet loss recovery.
    pub(crate) fec: bool,
    /// Enable closed-loop 2 Hz adaptive codec/FEC switching from peer telemetry.
    pub(crate) adaptive: bool,
    /// Optional override for [`AdaptiveLinkConfig`] (defaults to [`AdaptiveLinkConfig::default`]).
    pub(crate) adaptive_config: Option<AdaptiveLinkConfig>,
    /// Wire audio codec (`Pcm16` for LAN fast path, `ImaAdpcm` for 4:1 compact mode).
    pub(crate) codec: AudioCodec,
    /// Send a clean 440 Hz test sine wave instead of live capture (for loopback verification).
    pub(crate) test_tone: bool,
    /// Optional automatic lease TTL in seconds (0 = until Ctrl-C).
    pub(crate) ttl_secs: u64,
}

struct AudioTrackSender {
    track_id: u32,
    channels: u8,
    codec: AudioCodec,
    dtx_enabled: bool,
    dtx: DtxGate,
    fec_sender: FecAudioSender,
    live_profile: Option<LiveLinkProfile>,
    live_suspend: Option<LiveAudioSuspend>,
    last_profile: LinkProfile,
    seq: u32,
}

impl AudioTrackSender {
    fn new(
        track_id: u32,
        channels: u8,
        codec: AudioCodec,
        dtx_enabled: bool,
        fec_enabled: bool,
        live_profile: Option<LiveLinkProfile>,
        live_suspend: Option<LiveAudioSuspend>,
    ) -> Self {
        let last_profile = live_profile
            .as_ref()
            .map_or(LinkProfile::LanPcm, LiveLinkProfile::get);
        let (effective_codec, effective_fec) = match live_profile {
            Some(_) => (last_profile.codec(), last_profile.fec_enabled()),
            None => (codec, fec_enabled),
        };
        let dtx_cfg = if track_id == TRACK_MIC_UPLINK {
            DtxConfig::microphone()
        } else {
            DtxConfig::default()
        };
        Self {
            track_id,
            channels,
            codec: effective_codec,
            dtx_enabled,
            dtx: DtxGate::new(dtx_cfg),
            fec_sender: FecAudioSender::new(usize::from(channels), effective_fec),
            live_profile,
            live_suspend,
            last_profile,
            seq: 0,
        }
    }

    fn wire_codec(codec: AudioCodec) -> WireCodec {
        match codec {
            AudioCodec::Pcm16 => WireCodec::PcmS16Le,
            AudioCodec::ImaAdpcm => WireCodec::ImaAdpcm,
        }
    }

    fn send_s16le(
        &mut self,
        conn: &FabricConnection,
        pcm_bytes: &[u8],
        tx_count: &AtomicU64,
        dtx_suppressed: &AtomicU64,
    ) {
        if self.track_id == TRACK_SYSTEM_AUDIO
            && self
                .live_suspend
                .as_ref()
                .is_some_and(LiveAudioSuspend::is_suspended)
        {
            self.fec_sender.on_dtx_silence();
            return;
        }
        if let Some(lp) = &self.live_profile {
            let profile = lp.get();
            if profile != self.last_profile {
                self.codec = profile.codec();
                self.fec_sender.set_fec_enabled(profile.fec_enabled());
                self.last_profile = profile;
            }
        }

        if self.dtx_enabled {
            match self.dtx.process_s16le(pcm_bytes) {
                DtxDecision::Suppress => {
                    self.fec_sender.on_dtx_silence();
                    dtx_suppressed.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                DtxDecision::TransmitKeepalive => {
                    self.fec_sender.on_dtx_silence();
                    let frame = AudioFrame {
                        track_id: self.track_id,
                        seq: self.seq,
                        sample_rate_hz: DEFAULT_SAMPLE_RATE_HZ,
                        channels: self.channels,
                        codec: Self::wire_codec(self.codec),
                        flags: AUDIO_FLAG_DTX_SILENCE,
                        payload: Bytes::new(),
                    };
                    if conn.send_audio_frame(&frame).is_ok() {
                        self.seq = self.seq.wrapping_add(1);
                        tx_count.fetch_add(1, Ordering::Relaxed);
                    }
                    return;
                }
                DtxDecision::TransmitAudio => {}
            }
        }

        let Ok(encoded) = self
            .fec_sender
            .encode_s16le(self.seq, self.codec, pcm_bytes)
        else {
            return;
        };

        let frame = AudioFrame {
            track_id: self.track_id,
            seq: self.seq,
            sample_rate_hz: DEFAULT_SAMPLE_RATE_HZ,
            channels: self.channels,
            codec: Self::wire_codec(encoded.codec),
            flags: encoded.flags,
            payload: encoded.payload,
        };
        if conn.send_audio_frame(&frame).is_ok() {
            self.seq = self.seq.wrapping_add(1);
            tx_count.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Bind a listening `ML-DSA-65` QUIC peer and serve live duplex audio/mic patches.
pub(crate) async fn run_serve(bind_addr: SocketAddr, cfg: LivePatchConfig) -> Result<(), String> {
    let policy = match &cfg.pin {
        Some(hex) => {
            PeerPinPolicy::Pinned(NodeFingerprint::from_hex(hex).map_err(|e| e.to_string())?)
        }
        None => PeerPinPolicy::AnyMlDsa65Rpk,
    };
    let peer = QuicPeer::bind(bind_addr, policy).map_err(|e| e.to_string())?;
    let local = peer.local_addr().map_err(|e| e.to_string())?;
    println!("io-fabric listening on {local}");
    println!("ML-DSA-65 fingerprint: {}", peer.fingerprint());
    println!(
        "Connect from another peer with:\n  io-fabric patch --connect <HOST_IP>:{} --pin {}",
        local.port(),
        peer.fingerprint()
    );

    let conn = tokio::select! {
        res = peer.accept() => res.map_err(|e| e.to_string())?,
        _ = tokio::signal::ctrl_c() => {
            peer.close();
            return Ok(());
        }
    };
    println!(
        "Peer connected: {} (fingerprint={:?}, rtt={:?})",
        conn.remote_address(),
        conn.peer_fingerprint(),
        conn.rtt()
    );

    let (mut ctrl_tx, mut ctrl_rx) = conn
        .accept_control_stream()
        .await
        .map_err(|e| e.to_string())?;
    if let Ok(manifest) = discover_local_manifest(None) {
        let _ = ctrl_tx.send(&ControlMessage::Hello { manifest }).await;
    }
    if let Ok(ControlMessage::Hello { manifest }) = ctrl_rx.recv().await {
        println!(
            "Remote manifest: {} ({:?}, {} endpoint(s))",
            manifest.peer_id,
            manifest.os,
            manifest.endpoints.len()
        );
    }

    run_duplex_session(conn, cfg, Some((ctrl_tx, ctrl_rx))).await?;
    peer.close();
    Ok(())
}

/// Dial a remote `io-fabric serve` peer and establish a live duplex audio/mic patch.
pub(crate) async fn run_patch(
    connect_addr: SocketAddr,
    cfg: LivePatchConfig,
) -> Result<(), String> {
    let expected = match &cfg.pin {
        Some(hex) => Some(NodeFingerprint::from_hex(hex).map_err(|e| e.to_string())?),
        None => None,
    };
    let peer = QuicPeer::bind(
        "0.0.0.0:0".parse().expect("valid bind"),
        PeerPinPolicy::AnyMlDsa65Rpk,
    )
    .map_err(|e| e.to_string())?;
    println!("Local ML-DSA-65 fingerprint: {}", peer.fingerprint());
    println!("Connecting to {connect_addr}...");

    let conn = peer
        .connect(connect_addr, expected)
        .await
        .map_err(|e| e.to_string())?;
    println!(
        "Connected (peer={:?}, rtt={:?})",
        conn.peer_fingerprint(),
        conn.rtt()
    );

    let (mut ctrl_tx, mut ctrl_rx) = conn
        .open_control_stream()
        .await
        .map_err(|e| e.to_string())?;
    if let Ok(manifest) = discover_local_manifest(None) {
        let _ = ctrl_tx.send(&ControlMessage::Hello { manifest }).await;
    }
    if let Ok(ControlMessage::Hello { manifest }) = ctrl_rx.recv().await {
        println!(
            "Remote manifest: {} ({:?}, {} endpoint(s))",
            manifest.peer_id,
            manifest.os,
            manifest.endpoints.len()
        );
    }

    run_duplex_session(conn, cfg, Some((ctrl_tx, ctrl_rx))).await?;
    peer.close();
    Ok(())
}

/// Fold remote playback latency (in tenths of ms) and link RTT (in ms) into a rounded
/// total one-way audio output latency estimate in milliseconds.
/// Returns `0` when the remote peer reports `0` (not playing audio).
pub(crate) const fn compute_total_remote_latency_ms(
    output_latency_tenths_ms: u32,
    rtt_ms: u32,
) -> u32 {
    if output_latency_tenths_ms == 0 {
        return 0;
    }
    let playback_ms = output_latency_tenths_ms.saturating_add(5) / 10;
    playback_ms.saturating_add(rtt_ms / 2)
}

/// Apply a signed latency calibration offset (in ms) to a non-negative base latency,
/// clamping cleanly to `0..=u32::MAX`.
pub(crate) fn apply_latency_offset_ms(base_ms: u32, offset_ms: i32) -> u32 {
    let adjusted = i64::from(base_ms).saturating_add(i64::from(offset_ms));
    adjusted.clamp(0, i64::from(u32::MAX)) as u32
}

/// Encode hardware output latency (ms) and ring-buffered queued frames into tenths of ms.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn encode_output_latency_tenths_ms(
    hw_latency_ms: f64,
    queued_frames: usize,
    sample_rate_hz: u32,
) -> u32 {
    encode_output_latency_tenths_ms_with_offset(hw_latency_ms, queued_frames, sample_rate_hz, 0)
}

/// Encode hardware output latency (ms), ring-buffered queued frames, and an optional signed
/// calibration offset (ms) into tenths of ms (clamped to `>= 0`).
pub(crate) fn encode_output_latency_tenths_ms_with_offset(
    hw_latency_ms: f64,
    queued_frames: usize,
    sample_rate_hz: u32,
    offset_ms: i32,
) -> u32 {
    let queued_ms = if sample_rate_hz > 0 {
        (queued_frames as f64) * 1_000.0 / f64::from(sample_rate_hz)
    } else {
        0.0
    };
    let total_ms = (hw_latency_ms.max(0.0) + queued_ms + f64::from(offset_ms)).max(0.0);
    if !total_ms.is_finite() {
        return 0;
    }
    (total_ms * 10.0).round().clamp(0.0, f64::from(u32::MAX)) as u32
}

/// Live session stats snapshot reported periodically to callers (such as `io-fabric daemon`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SessionStats {
    pub(crate) rtt_ms: u32,
    pub(crate) remote_output_latency_ms: u32,
    pub(crate) tx_packets: u64,
    pub(crate) rx_packets: u64,
    pub(crate) reordered_recovered: u64,
    pub(crate) fec_recovered: u64,
    pub(crate) plc_concealed: u64,
    pub(crate) dtx_suppressed_frames: u64,
    pub(crate) active_profile: &'static str,
    pub(crate) fec_enabled: bool,
    pub(crate) audio: RingStats,
    pub(crate) mic: RingStats,
}

async fn run_duplex_session(
    conn: FabricConnection,
    cfg: LivePatchConfig,
    ctrl: Option<(ControlSender, ControlReceiver)>,
) -> Result<(), String> {
    let mut tick_count = 0u64;
    run_connected_session(conn, cfg, ctrl, None, move |st| {
        tick_count += 1;
        if tick_count % 2 == 1 {
            let out_lat = if st.remote_output_latency_ms > 0 {
                format!(" | out_lat={}ms", st.remote_output_latency_ms)
            } else {
                String::new()
            };
            println!(
                "live | rtt={}ms{out_lat} | profile={} | fec={} | tx={} pkts | rx={} pkts | reord={} fec_rec={} plc={} dtx_sup={} | audio_q={}f (ur={} ov={} dm={}) | mic_q={}f (ur={} dm={})",
                st.rtt_ms,
                st.active_profile,
                st.fec_enabled,
                st.tx_packets,
                st.rx_packets,
                st.reordered_recovered,
                st.fec_recovered,
                st.plc_concealed,
                st.dtx_suppressed_frames,
                st.audio.queued_frames,
                st.audio.underruns,
                st.audio.overruns,
                st.audio.deadman_silenced,
                st.mic.queued_frames,
                st.mic.underruns,
                st.mic.deadman_silenced,
            );
        }
    })
    .await
}

/// Run an already-established QUIC connection with optional control stream, external cancellation,
/// and live stats callback.
pub(crate) async fn run_connected_session<F>(
    conn: FabricConnection,
    cfg: LivePatchConfig,
    ctrl: Option<(ControlSender, ControlReceiver)>,
    cancel: Option<Arc<AtomicBool>>,
    mut on_stats: F,
) -> Result<(), String>
where
    F: FnMut(SessionStats),
{
    let start = Instant::now();
    let running = Arc::new(AtomicBool::new(true));
    let tx_packets = Arc::new(AtomicU64::new(0));
    let rx_packets = Arc::new(AtomicU64::new(0));
    let dtx_suppressed = Arc::new(AtomicU64::new(0));
    let reordered_recovered = Arc::new(AtomicU64::new(0));
    let fec_recovered = Arc::new(AtomicU64::new(0));
    let plc_concealed = Arc::new(AtomicU64::new(0));
    let packets_lost = Arc::new(AtomicU64::new(0));
    let packets_received = Arc::new(AtomicU64::new(0));

    let adaptive_active = cfg.adaptive && !cfg.fec && cfg.codec == AudioCodec::Pcm16;
    let live_profile = adaptive_active.then(|| LiveLinkProfile::new(LinkProfile::LanPcm));
    let static_profile_name = if cfg.fec {
        profile_display_name(LinkProfile::WifiFec)
    } else {
        profile_display_name(LinkProfile::LanPcm)
    };

    let (mut stereo_in, stereo_out) = lock_free_audio_pair(
        DEFAULT_SAMPLE_RATE_HZ,
        DEFAULT_SAMPLE_RATE_HZ,
        2,
        AdaptiveJitterConfig {
            deadman_ms: PLAYBACK_DEADMAN_MS,
            ..AdaptiveJitterConfig::default()
        },
    );
    let stereo_ctrl = stereo_in.control();

    let (mut mic_in, mic_out) = lock_free_audio_pair(
        DEFAULT_SAMPLE_RATE_HZ,
        DEFAULT_SAMPLE_RATE_HZ,
        1,
        AdaptiveJitterConfig {
            min_target_ms: 15,
            max_target_ms: 50,
            max_ms: 160,
            deadman_ms: PLAYBACK_DEADMAN_MS,
            ..AdaptiveJitterConfig::default()
        },
    );
    let mic_ctrl = mic_in.control();
    let live_gain = cfg
        .live_gain
        .clone()
        .unwrap_or_else(|| LiveGainControl::new(cfg.remote_audio_gain_tenths_db));
    let live_suspend = cfg
        .live_suspend
        .clone()
        .unwrap_or_else(|| LiveAudioSuspend::new(false));
    let remote_latency_atomic = cfg
        .remote_latency_ms
        .clone()
        .unwrap_or_else(|| Arc::new(AtomicU32::new(0)));
    let reported_latency_offset_ms = cfg.reported_latency_offset_ms;
    let live_reported_latency = cfg.live_reported_latency.clone().unwrap_or_else(|| {
        LiveReportedLatency::new(apply_latency_offset_ms(
            cfg.reported_latency_ms,
            reported_latency_offset_ms,
        ))
    });

    #[cfg(target_os = "macos")]
    let mac_playback = if cfg.play_remote_audio {
        let pb = io_fabric_audio::macos::MacAudioPlayback::start(
            cfg.out_device.as_deref(),
            DEFAULT_SAMPLE_RATE_HZ,
            effective_playback_gain_tenths_db(&live_gain, &live_suspend),
            start,
        )
        .map_err(|e| format!("failed to open macOS CoreAudio output: {e}"))?;
        println!(
            "Playing remote audio to macOS output: {} ({} Hz direct CoreAudio lock-free ASRC, hw_lat={:.1}ms)",
            pb.device_name(),
            pb.output_sample_rate_hz(),
            pb.hardware_output_latency_ms()
        );
        Some(Arc::new(pb))
    } else {
        None
    };

    let mut tasks = Vec::new();

    #[cfg(target_os = "macos")]
    if let Some(pb) = &mac_playback {
        let pb_gain = Arc::clone(pb);
        let gain_ctrl = live_gain.clone();
        let suspend_ctrl = live_suspend.clone();
        let running_gain = Arc::clone(&running);
        tasks.push(tokio::spawn(async move {
            let mut last_gain = effective_playback_gain_tenths_db(&gain_ctrl, &suspend_ctrl);
            pb_gain.set_gain_tenths_db(last_gain);
            while running_gain.load(Ordering::Acquire) {
                let gain_wait = gain_ctrl.changed.notified();
                let susp_wait = suspend_ctrl.changed.notified();
                tokio::pin!(gain_wait);
                tokio::pin!(susp_wait);
                gain_wait.as_mut().enable();
                susp_wait.as_mut().enable();
                let current = effective_playback_gain_tenths_db(&gain_ctrl, &suspend_ctrl);
                if current != last_gain {
                    pb_gain.set_gain_tenths_db(current);
                    last_gain = current;
                    continue;
                }
                tokio::select! {
                    () = gain_wait => {}
                    () = susp_wait => {}
                }
                let updated = effective_playback_gain_tenths_db(&gain_ctrl, &suspend_ctrl);
                if updated != last_gain {
                    pb_gain.set_gain_tenths_db(updated);
                    last_gain = updated;
                }
            }
        }));
    }

    // 1. Start local OS receivers first so virtual devices are warm before datagrams pump.
    spawn_platform_receivers(
        &cfg,
        &live_gain,
        &live_suspend,
        start,
        &running,
        stereo_out,
        mic_out,
        &mut tasks,
    )
    .await?;

    // 2. Incoming QUIC datagram demuxer (codec decode + PLC + DTX -> lock-free ASRC rings).
    {
        let conn_rx = conn.clone();
        let running_rx = Arc::clone(&running);
        let rx_count = Arc::clone(&rx_packets);
        let reord_stat = Arc::clone(&reordered_recovered);
        let fec_rec_stat = Arc::clone(&fec_recovered);
        let plc_stat = Arc::clone(&plc_concealed);
        let lost_stat = Arc::clone(&packets_lost);
        let dec_rx_stat = Arc::clone(&packets_received);
        let rx_suspend = live_suspend.clone();
        #[cfg(target_os = "macos")]
        let mac_pb = mac_playback.clone();
        tasks.push(tokio::spawn(async move {
            let mut stereo_reorder = ReorderBuffer::default();
            // Keep mic reorder hold well under the 40 ms privacy deadman (AUDIO_DEADMAN_MS).
            let mut mic_reorder = ReorderBuffer::new(15);
            let mut stereo_dec =
                FecAudioReceiver::new(DEFAULT_SAMPLE_RATE_HZ, 2, DEFAULT_FRAME_SAMPLES);
            let mut mic_dec =
                FecAudioReceiver::new(DEFAULT_SAMPLE_RATE_HZ, 1, DEFAULT_FRAME_SAMPLES);
            let mut was_suspended = rx_suspend.is_suspended();
            let mut flush_tick = tokio::time::interval(Duration::from_millis(5));
            flush_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

            let sync_rx_telemetry = |stereo_r: &ReorderBuffer,
                                     mic_r: &ReorderBuffer,
                                     stereo_d: &FecAudioReceiver,
                                     mic_d: &FecAudioReceiver| {
                let sr = stereo_r.stats();
                let mr = mic_r.stats();
                let sd = stereo_d.stats();
                let md = mic_d.stats();
                reord_stat.store(
                    sr.reordered_recovered.saturating_add(mr.reordered_recovered),
                    Ordering::Relaxed,
                );
                fec_rec_stat.store(
                    sd.fec_recovered_frames
                        .saturating_add(md.fec_recovered_frames),
                    Ordering::Relaxed,
                );
                plc_stat.store(
                    sd.plc_concealed_frames
                        .saturating_add(md.plc_concealed_frames),
                    Ordering::Relaxed,
                );
                lost_stat.store(
                    sd.packets_lost.saturating_add(md.packets_lost),
                    Ordering::Relaxed,
                );
                dec_rx_stat.store(
                    sd.packets_received.saturating_add(md.packets_received),
                    Ordering::Relaxed,
                );
            };

            while running_rx.load(Ordering::Acquire) {
                tokio::select! {
                    res = conn_rx.recv_audio_frame() => {
                        let Ok(frame) = res else {
                            running_rx.store(false, Ordering::Release);
                            break;
                        };
                        rx_count.fetch_add(1, Ordering::Relaxed);
                        let now_ms = start.elapsed().as_millis() as u64;
                        let codec = match frame.codec {
                            WireCodec::PcmS16Le => AudioCodec::Pcm16,
                            WireCodec::ImaAdpcm => AudioCodec::ImaAdpcm,
                            WireCodec::Opus => continue,
                        };
                        if frame.track_id == TRACK_SYSTEM_AUDIO {
                            if rx_suspend.is_suspended() {
                                if !was_suspended {
                                    stereo_reorder.reset();
                                    was_suspended = true;
                                }
                                continue;
                            }
                            if was_suspended {
                                stereo_reorder.reset();
                                stereo_dec = FecAudioReceiver::new(
                                    DEFAULT_SAMPLE_RATE_HZ,
                                    2,
                                    DEFAULT_FRAME_SAMPLES,
                                );
                                was_suspended = false;
                            }
                            stereo_reorder.push_and_drain_with_flags(
                                frame.seq,
                                codec,
                                frame.flags,
                                &frame.payload,
                                now_ms,
                                |pkt| {
                                    #[cfg(target_os = "macos")]
                                    if let Some(pb) = &mac_pb {
                                        deliver_ordered_to_mac_playback(
                                            pkt,
                                            &mut stereo_dec,
                                            pb,
                                            now_ms,
                                        );
                                        return;
                                    }
                                    deliver_ordered_to_ring(
                                        pkt,
                                        &mut stereo_dec,
                                        &mut stereo_in,
                                        now_ms,
                                    );
                                },
                            );
                        } else if frame.track_id == TRACK_MIC_UPLINK {
                            mic_reorder.push_and_drain_with_flags(
                                frame.seq,
                                codec,
                                frame.flags,
                                &frame.payload,
                                now_ms,
                                |pkt| {
                                    deliver_ordered_to_ring(
                                        pkt,
                                        &mut mic_dec,
                                        &mut mic_in,
                                        now_ms,
                                    );
                                },
                            );
                        }
                        sync_rx_telemetry(&stereo_reorder, &mic_reorder, &stereo_dec, &mic_dec);
                    }
                    _ = flush_tick.tick(), if stereo_reorder.buffered_count() > 0 || mic_reorder.buffered_count() > 0 => {
                        let now_ms = start.elapsed().as_millis() as u64;
                        if rx_suspend.is_suspended() {
                            if !was_suspended {
                                stereo_reorder.reset();
                                was_suspended = true;
                            }
                        } else {
                            stereo_reorder.flush_expired(now_ms, |pkt| {
                                #[cfg(target_os = "macos")]
                                if let Some(pb) = &mac_pb {
                                    deliver_ordered_to_mac_playback(
                                        pkt,
                                        &mut stereo_dec,
                                        pb,
                                        now_ms,
                                    );
                                    return;
                                }
                                deliver_ordered_to_ring(pkt, &mut stereo_dec, &mut stereo_in, now_ms);
                            });
                        }
                        mic_reorder.flush_expired(now_ms, |pkt| {
                            deliver_ordered_to_ring(pkt, &mut mic_dec, &mut mic_in, now_ms);
                        });
                        sync_rx_telemetry(&stereo_reorder, &mic_reorder, &stereo_dec, &mic_dec);
                    }
                }
            }
        }));
    }

    // 2b. Closed-loop 2 Hz telemetry feedback + adaptive link-profile control stream tasks.
    if let Some((mut ctrl_tx, mut ctrl_rx)) = ctrl {
        let conn_fb = conn.clone();
        let running_fb = Arc::clone(&running);
        let play_remote_audio = cfg.play_remote_audio;
        let stereo_ctrl_fb = stereo_ctrl.clone();
        let mic_ctrl_fb = mic_ctrl.clone();
        #[cfg(target_os = "macos")]
        let mac_pb_fb = mac_playback.clone();
        let reord_fb = Arc::clone(&reordered_recovered);
        let fec_rec_fb = Arc::clone(&fec_recovered);
        let plc_fb = Arc::clone(&plc_concealed);
        let lost_fb = Arc::clone(&packets_lost);
        let dec_rx_fb = Arc::clone(&packets_received);
        tasks.push(tokio::spawn(async move {
            let mut prev_lost = 0u64;
            let mut prev_rx = 0u64;
            #[cfg(target_os = "macos")]
            let mut last_reopen_err: Option<String> = None;
            let mut fb_tick = tokio::time::interval(Duration::from_millis(500));
            fb_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            // Wait one full 500 ms interval before emitting the first rolling window.
            fb_tick.tick().await;
            while running_fb.load(Ordering::Acquire) {
                fb_tick.tick().await;
                if !running_fb.load(Ordering::Acquire) {
                    break;
                }
                #[cfg(target_os = "macos")]
                if let Some(pb) = &mac_pb_fb
                    && pb.should_check_reopen_now()
                {
                    let pb_check = Arc::clone(pb);
                    match tokio::task::spawn_blocking(move || pb_check.check_and_reopen_if_needed())
                        .await
                    {
                        Ok(Ok(Some((name, rate, hw_lat)))) => {
                            last_reopen_err = None;
                            println!(
                                "Reopened macOS CoreAudio output: {name} ({rate} Hz direct CoreAudio lock-free ASRC, hw_lat={hw_lat:.1}ms)"
                            );
                        }
                        Ok(Ok(None)) => {
                            last_reopen_err = None;
                        }
                        Ok(Err(err)) => {
                            let msg = err.to_string();
                            if last_reopen_err.as_deref() != Some(msg.as_str()) {
                                eprintln!("macOS CoreAudio output reopen pending: {msg}");
                                last_reopen_err = Some(msg);
                            }
                        }
                        Err(join_err) => {
                            eprintln!("macOS CoreAudio reopen worker failed: {join_err}");
                        }
                    }
                    if !running_fb.load(Ordering::Acquire) {
                        break;
                    }
                }
                let cur_lost = lost_fb.load(Ordering::Relaxed);
                let cur_rx = dec_rx_fb.load(Ordering::Relaxed);
                let d_lost = cur_lost.saturating_sub(prev_lost);
                let d_rx = cur_rx.saturating_sub(prev_rx);
                prev_lost = cur_lost;
                prev_rx = cur_rx;
                let total = d_rx.saturating_add(d_lost);
                let loss_pct_hundredths = if total > 0 {
                    ((d_lost as f64 / total as f64) * 10_000.0)
                        .round()
                        .clamp(0.0, 10_000.0) as u16
                } else {
                    0
                };
                let stereo_jitter_us = {
                    #[cfg(target_os = "macos")]
                    {
                        if let Some(pb) = &mac_pb_fb {
                            pb.rt_stats().jitter_ema_us
                        } else {
                            stereo_ctrl_fb.stats().jitter_ema_us
                        }
                    }
                    #[cfg(not(target_os = "macos"))]
                    {
                        stereo_ctrl_fb.stats().jitter_ema_us
                    }
                };
                let mic_jitter_us = mic_ctrl_fb.stats().jitter_ema_us;
                let max_jitter_us = stereo_jitter_us.max(mic_jitter_us);
                let jitter_ms_tenths = (max_jitter_us / 100).min(u32::from(u16::MAX)) as u16;
                let rtt_ms = conn_fb.rtt().as_millis().min(u128::from(u32::MAX)) as u32;
                let output_latency_tenths_ms = {
                    #[cfg(target_os = "macos")]
                    {
                        if let Some(pb) = &mac_pb_fb {
                            encode_output_latency_tenths_ms_with_offset(
                                pb.hardware_output_latency_ms(),
                                pb.stats().queued_frames,
                                DEFAULT_SAMPLE_RATE_HZ,
                                reported_latency_offset_ms,
                            )
                        } else if play_remote_audio {
                            encode_output_latency_tenths_ms_with_offset(
                                0.0,
                                stereo_ctrl_fb.ring_stats().queued_frames,
                                DEFAULT_SAMPLE_RATE_HZ,
                                reported_latency_offset_ms,
                            )
                        } else {
                            0
                        }
                    }
                    #[cfg(not(target_os = "macos"))]
                    {
                        if play_remote_audio {
                            encode_output_latency_tenths_ms_with_offset(
                                0.0,
                                stereo_ctrl_fb.ring_stats().queued_frames,
                                DEFAULT_SAMPLE_RATE_HZ,
                                reported_latency_offset_ms,
                            )
                        } else {
                            0
                        }
                    }
                };
                let msg = ControlMessage::LinkFeedback {
                    loss_pct_hundredths,
                    jitter_ms_tenths,
                    rtt_ms,
                    reordered_recovered: reord_fb.load(Ordering::Relaxed),
                    fec_recovered: fec_rec_fb.load(Ordering::Relaxed),
                    plc_concealed: plc_fb.load(Ordering::Relaxed),
                    output_latency_tenths_ms,
                };
                if ctrl_tx.send(&msg).await.is_err() {
                    break;
                }
            }
        }));

        let conn_ctrl = conn.clone();
        let remote_lat_ctrl = Arc::clone(&remote_latency_atomic);
        let running_ctrl = Arc::clone(&running);
        let live_profile_ctrl = live_profile.clone();
        let adaptive_cfg = cfg.adaptive_config.unwrap_or_default();
        let live_gain_ctrl = live_gain.clone();
        let live_latency_ctrl = live_reported_latency.clone();
        tasks.push(tokio::spawn(async move {
            let mut controller = AdaptiveLinkController::new(adaptive_cfg);
            while running_ctrl.load(Ordering::Acquire) {
                let Ok(msg) = ctrl_rx.recv().await else {
                    break;
                };
                match msg {
                    ControlMessage::LinkFeedback {
                        loss_pct_hundredths,
                        jitter_ms_tenths,
                        rtt_ms,
                        output_latency_tenths_ms,
                        ..
                    } => {
                        let effective_rtt = if rtt_ms > 0 {
                            rtt_ms
                        } else {
                            conn_ctrl.rtt().as_millis().min(u128::from(u32::MAX)) as u32
                        };
                        let raw_total_lat_ms = compute_total_remote_latency_ms(
                            output_latency_tenths_ms,
                            effective_rtt,
                        );
                        let total_lat_ms = if raw_total_lat_ms > 0 {
                            apply_latency_offset_ms(raw_total_lat_ms, reported_latency_offset_ms)
                        } else {
                            0
                        };
                        remote_lat_ctrl.store(total_lat_ms, Ordering::Release);
                        if total_lat_ms > 0 {
                            apply_remote_output_latency(&live_latency_ctrl, total_lat_ms);
                        }
                        if let Some(lp) = &live_profile_ctrl {
                            let decision = controller.update(LinkTelemetrySample {
                                now_ms: start.elapsed().as_millis() as u64,
                                loss_pct: f32::from(loss_pct_hundredths) / 100.0,
                                jitter_ms: f32::from(jitter_ms_tenths) / 10.0,
                                rtt_ms: Some(rtt_ms as f32),
                            });
                            if decision.changed {
                                lp.set(decision.profile);
                            }
                        }
                    }
                    ControlMessage::SetTrackGain {
                        track_id: TRACK_SYSTEM_AUDIO,
                        gain_tenths_db,
                    } => {
                        live_gain_ctrl.set(gain_tenths_db);
                    }
                    _ => {}
                }
            }
        }));
    }

    // 3. Outgoing audio sender (system audio monitor, physical mic, or test tone).
    if cfg.test_tone {
        let conn_tx = conn.clone();
        let running_tx = Arc::clone(&running);
        let tx_count = Arc::clone(&tx_packets);
        let dtx_count = Arc::clone(&dtx_suppressed);
        let send_stereo = cfg.capture_system_audio || !cfg.send_mic;
        let track_id = if send_stereo {
            TRACK_SYSTEM_AUDIO
        } else {
            TRACK_MIC_UPLINK
        };
        let channels: u8 = if send_stereo { 2 } else { 1 };
        let codec = cfg.codec;
        let fec = cfg.fec;
        let sender_profile = live_profile.clone();
        let sender_suspend = live_suspend.clone();
        tasks.push(tokio::spawn(async move {
            let mut tone_gen =
                ToneGenerator::new(440.0, DEFAULT_SAMPLE_RATE_HZ, usize::from(channels), 0.15);
            let mut sender = AudioTrackSender::new(
                track_id,
                channels,
                codec,
                false,
                fec,
                sender_profile,
                Some(sender_suspend),
            );
            let mut ticker = tokio::time::interval(Duration::from_millis(5));
            while running_tx.load(Ordering::Acquire) {
                ticker.tick().await;
                let pcm = tone_gen.next_s16le_bytes(DEFAULT_FRAME_SAMPLES);
                sender.send_s16le(&conn_tx, &pcm, &tx_count, &dtx_count);
            }
        }));
    } else {
        spawn_platform_senders(
            &conn,
            &cfg,
            &live_reported_latency,
            &live_suspend,
            &running,
            &tx_packets,
            &dtx_suppressed,
            live_profile.as_ref(),
            &mut tasks,
        )
        .await?;
    }

    // 4. Stats reporter + TTL / Ctrl-C wait.
    let deadline = if cfg.ttl_secs > 0 {
        Some(Duration::from_secs(cfg.ttl_secs))
    } else {
        None
    };

    let mut stat_tick = tokio::time::interval(Duration::from_secs(1));
    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c(), if cancel.is_none() => {
                println!("\nShutting down io-fabric session...");
                break;
            }
            _ = stat_tick.tick() => {
                if !running.load(Ordering::Acquire)
                    || cancel.as_ref().is_some_and(|c| c.load(Ordering::Acquire))
                {
                    break;
                }
                if let Some(limit) = deadline && start.elapsed() >= limit {
                    println!("Lease TTL ({}s) elapsed; revoking hardware cleanly.", cfg.ttl_secs);
                    break;
                }
                let s_stats: RingStats = {
                    #[cfg(target_os = "macos")]
                    {
                        if let Some(pb) = &mac_playback {
                            pb.stats()
                        } else {
                            stereo_ctrl.ring_stats()
                        }
                    }
                    #[cfg(not(target_os = "macos"))]
                    {
                        stereo_ctrl.ring_stats()
                    }
                };
                let m_stats = mic_ctrl.ring_stats();
                let (active_profile, fec_enabled) = match &live_profile {
                    Some(lp) => {
                        let p = lp.get();
                        (profile_display_name(p), p.fec_enabled())
                    }
                    None => (static_profile_name, cfg.fec),
                };
                on_stats(SessionStats {
                    rtt_ms: conn.rtt().as_millis() as u32,
                    remote_output_latency_ms: remote_latency_atomic.load(Ordering::Acquire),
                    tx_packets: tx_packets.load(Ordering::Relaxed),
                    rx_packets: rx_packets.load(Ordering::Relaxed),
                    reordered_recovered: reordered_recovered.load(Ordering::Relaxed),
                    fec_recovered: fec_recovered.load(Ordering::Relaxed),
                    plc_concealed: plc_concealed.load(Ordering::Relaxed),
                    dtx_suppressed_frames: dtx_suppressed.load(Ordering::Relaxed),
                    active_profile,
                    fec_enabled,
                    audio: s_stats,
                    mic: m_stats,
                });
            }
        }
    }

    running.store(false, Ordering::Release);
    #[cfg(target_os = "macos")]
    if let Some(pb) = &mac_playback {
        pb.revoke();
    }
    stereo_ctrl.revoke();
    mic_ctrl.revoke();
    conn.close(b"lease_revoked");
    for handle in tasks {
        handle.abort();
    }
    Ok(())
}

fn deliver_ordered_to_ring(
    pkt: OrderedPacket<'_>,
    dec: &mut FecAudioReceiver,
    ring_in: &mut LockFreeAudioInput,
    now_ms: u64,
) {
    let Ok(decoded) = dec.decode_frame(pkt.seq, pkt.codec, pkt.flags, pkt.payload) else {
        return;
    };
    if decoded.out_of_order {
        return;
    }
    for extra in &decoded.recovered_or_concealed_frames {
        ring_in.push_s16le_samples(extra, now_ms);
    }
    if decoded.is_dtx_silence {
        ring_in.push_dtx_keepalive(pkt.seq, now_ms);
    } else if let Some(samples) = &decoded.audio {
        ring_in.push_sequenced_s16le_samples(pkt.seq, samples, now_ms);
    }
}

#[cfg(target_os = "macos")]
fn deliver_ordered_to_mac_playback(
    pkt: OrderedPacket<'_>,
    dec: &mut FecAudioReceiver,
    pb: &io_fabric_audio::macos::MacAudioPlayback,
    now_ms: u64,
) {
    let Ok(decoded) = dec.decode_frame(pkt.seq, pkt.codec, pkt.flags, pkt.payload) else {
        return;
    };
    if decoded.out_of_order {
        return;
    }
    for extra in &decoded.recovered_or_concealed_frames {
        pb.push_s16le_samples(extra, now_ms);
    }
    if decoded.is_dtx_silence {
        pb.push_dtx_keepalive(pkt.seq, now_ms);
    } else if let Some(samples) = &decoded.audio {
        pb.push_sequenced_s16le_samples(pkt.seq, samples, now_ms);
    }
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
async fn spawn_platform_senders(
    conn: &FabricConnection,
    cfg: &LivePatchConfig,
    live_reported_latency: &LiveReportedLatency,
    live_suspend: &LiveAudioSuspend,
    running: &Arc<AtomicBool>,
    tx_packets: &Arc<AtomicU64>,
    dtx_suppressed: &Arc<AtomicU64>,
    live_profile: Option<&LiveLinkProfile>,
    tasks: &mut Vec<tokio::task::JoinHandle<()>>,
) -> Result<(), String> {
    use io_fabric_audio::linux::{
        DEFAULT_VIRTUAL_SINK_DESCRIPTION, DEFAULT_VIRTUAL_SINK_NODE_NAME, LinuxAudioCapture,
        LinuxVirtualSink,
    };

    if cfg.virtual_headphones {
        let initial_latency_ms = live_reported_latency.get();
        let mut sink = LinuxVirtualSink::spawn(
            DEFAULT_VIRTUAL_SINK_NODE_NAME,
            DEFAULT_VIRTUAL_SINK_DESCRIPTION,
            DEFAULT_SAMPLE_RATE_HZ,
            2,
            initial_latency_ms,
        )
        .await
        .map_err(|e| format!("failed to spawn PipeWire virtual headphone sink: {e}"))?;
        println!(
            "Created PipeWire virtual headphone sink: {} (\"{}\") advertising {} ms latency ({:?})",
            sink.node_name(),
            DEFAULT_VIRTUAL_SINK_DESCRIPTION,
            sink.reported_latency_ms(),
            sink.backend(),
        );
        let sink_latency = sink.latency_control();
        let conn_tx = conn.clone();
        let running_tx = Arc::clone(running);
        let tx_count = Arc::clone(tx_packets);
        let dtx_count = Arc::clone(dtx_suppressed);
        let sender_profile = live_profile.cloned();
        let sender_suspend = live_suspend.clone();
        let codec = cfg.codec;
        let dtx = cfg.dtx;
        let fec = cfg.fec;
        tasks.push(tokio::spawn(async move {
            let mut buf = vec![0u8; DEFAULT_FRAME_SAMPLES * 2 * 2]; // 5 ms stereo S16LE = 960 B
            let mut sender = AudioTrackSender::new(
                TRACK_SYSTEM_AUDIO,
                2,
                codec,
                dtx,
                fec,
                sender_profile,
                Some(sender_suspend),
            );
            while running_tx.load(Ordering::Acquire) {
                if sink.read_exact(&mut buf).await.is_err() {
                    break;
                }
                sender.send_s16le(&conn_tx, &buf, &tx_count, &dtx_count);
            }
            sink.close().await;
        }));

        // Apply dynamic remote output latency updates on a dedicated task so
        // `sink.read_exact` is never cancelled mid-frame and updates take effect
        // immediately even while the virtual sink is idle.
        let live_latency = live_reported_latency.clone();
        let running_lat = Arc::clone(running);
        tasks.push(tokio::spawn(async move {
            let mut last_latency = initial_latency_ms;
            while running_lat.load(Ordering::Acquire) {
                let waiter = live_latency.changed.notified();
                tokio::pin!(waiter);
                waiter.as_mut().enable();
                let current = live_latency.get();
                if current != last_latency {
                    let ctrl = sink_latency.clone();
                    match tokio::task::spawn_blocking(move || ctrl.set_reported_latency_ms(current))
                        .await
                    {
                        Ok(Ok(())) => {}
                        Ok(Err(err)) => eprintln!(
                            "warning: failed to update virtual sink reported latency to {current} ms: {err}"
                        ),
                        Err(err) => eprintln!(
                            "warning: virtual sink latency update task failed: {err}"
                        ),
                    }
                    last_latency = current;
                    continue;
                }
                waiter.await;
            }
        }));
    } else if cfg.capture_system_audio {
        let mut cap = LinuxAudioCapture::spawn(
            cfg.system_audio_target.as_deref(),
            true,
            DEFAULT_SAMPLE_RATE_HZ,
            2,
        )
        .map_err(|e| format!("failed to start Linux system audio capture: {e}"))?;
        let conn_tx = conn.clone();
        let running_tx = Arc::clone(running);
        let tx_count = Arc::clone(tx_packets);
        let dtx_count = Arc::clone(dtx_suppressed);
        let sender_profile = live_profile.cloned();
        let sender_suspend = live_suspend.clone();
        let codec = cfg.codec;
        let dtx = cfg.dtx;
        let fec = cfg.fec;
        tasks.push(tokio::spawn(async move {
            let mut buf = vec![0u8; DEFAULT_FRAME_SAMPLES * 2 * 2]; // 5 ms stereo S16LE = 960 B
            let mut sender = AudioTrackSender::new(
                TRACK_SYSTEM_AUDIO,
                2,
                codec,
                dtx,
                fec,
                sender_profile,
                Some(sender_suspend),
            );
            while running_tx.load(Ordering::Acquire) {
                if cap.read_exact(&mut buf).await.is_err() {
                    break;
                }
                sender.send_s16le(&conn_tx, &buf, &tx_count, &dtx_count);
            }
        }));
    }

    if cfg.send_mic {
        let mut cap =
            LinuxAudioCapture::spawn(cfg.mic_device.as_deref(), false, DEFAULT_SAMPLE_RATE_HZ, 1)
                .map_err(|e| format!("failed to start Linux mic capture: {e}"))?;
        let conn_tx = conn.clone();
        let running_tx = Arc::clone(running);
        let tx_count = Arc::clone(tx_packets);
        let dtx_count = Arc::clone(dtx_suppressed);
        let sender_profile = live_profile.cloned();
        let codec = cfg.codec;
        let dtx = cfg.dtx;
        let fec = cfg.fec;
        tasks.push(tokio::spawn(async move {
            let mut buf = vec![0u8; DEFAULT_FRAME_SAMPLES * 2]; // 5 ms mono S16LE = 480 B
            let mut sender =
                AudioTrackSender::new(TRACK_MIC_UPLINK, 1, codec, dtx, fec, sender_profile, None);
            while running_tx.load(Ordering::Acquire) {
                if cap.read_exact(&mut buf).await.is_err() {
                    break;
                }
                sender.send_s16le(&conn_tx, &buf, &tx_count, &dtx_count);
            }
        }));
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments, clippy::unused_async)]
async fn spawn_platform_senders(
    conn: &FabricConnection,
    cfg: &LivePatchConfig,
    _live_reported_latency: &LiveReportedLatency,
    live_suspend: &LiveAudioSuspend,
    running: &Arc<AtomicBool>,
    tx_packets: &Arc<AtomicU64>,
    dtx_suppressed: &Arc<AtomicU64>,
    live_profile: Option<&LiveLinkProfile>,
    tasks: &mut Vec<tokio::task::JoinHandle<()>>,
) -> Result<(), String> {
    use io_fabric_audio::macos::MacAudioCapture;

    if cfg.virtual_headphones {
        println!("Note: --virtual-headphones is a Linux PipeWire feature and is ignored on macOS.");
    }

    if cfg.send_mic {
        let mut cap = MacAudioCapture::start(
            cfg.mic_device.as_deref(),
            DEFAULT_SAMPLE_RATE_HZ,
            DEFAULT_FRAME_SAMPLES,
        )
        .map_err(|e| format!("failed to open macOS CoreAudio mic: {e}"))?;
        println!("Capturing macOS mic: {}", cap.device_name());
        let conn_tx = conn.clone();
        let running_tx = Arc::clone(running);
        let tx_count = Arc::clone(tx_packets);
        let dtx_count = Arc::clone(dtx_suppressed);
        let sender_profile = live_profile.cloned();
        let codec = cfg.codec;
        let dtx = cfg.dtx;
        let fec = cfg.fec;
        tasks.push(tokio::spawn(async move {
            let mut sender =
                AudioTrackSender::new(TRACK_MIC_UPLINK, 1, codec, dtx, fec, sender_profile, None);
            while running_tx.load(Ordering::Acquire) {
                let Some(pcm) = cap.recv_frame().await else {
                    break;
                };
                sender.send_s16le(&conn_tx, &pcm, &tx_count, &dtx_count);
            }
        }));
    }
    if cfg.capture_system_audio {
        const MACOS_SILENCE_DIAGNOSTIC_FRAMES: u32 = 1000;

        let mut cap = io_fabric_audio::macos_capture::MacOsSystemAudioCapture::start(
            cfg.system_audio_target.as_deref(),
            DEFAULT_SAMPLE_RATE_HZ,
            DEFAULT_FRAME_SAMPLES,
        )
        .map_err(|e| format_macos_capture_start_error(&e.to_string()))?;
        let codec_label = match cfg.codec {
            AudioCodec::Pcm16 => "pcm16",
            AudioCodec::ImaAdpcm => "ima-adpcm",
        };
        println!(
            "Capturing macOS system audio: {} ({} Hz -> {} Hz stereo, codec={codec_label}, dtx={}). \
             If captured output is silent while audio is playing, check System Settings -> Privacy & Security -> \
             Screen & System Audio Recording -> System Audio Recording Only.",
            cap.target_name(),
            cap.source_sample_rate_hz(),
            DEFAULT_SAMPLE_RATE_HZ,
            cfg.dtx,
        );
        let conn_tx = conn.clone();
        let running_tx = Arc::clone(running);
        let tx_count = Arc::clone(tx_packets);
        let dtx_count = Arc::clone(dtx_suppressed);
        let sender_profile = live_profile.cloned();
        let sender_suspend = live_suspend.clone();
        let codec = cfg.codec;
        let dtx = cfg.dtx;
        let fec = cfg.fec;
        tasks.push(tokio::spawn(async move {
            let mut sender = AudioTrackSender::new(
                TRACK_SYSTEM_AUDIO,
                2,
                codec,
                dtx,
                fec,
                sender_profile,
                Some(sender_suspend),
            );
            let mut silence_frames: u32 = 0;
            let mut silence_diag_armed = true;
            while running_tx.load(Ordering::Acquire) {
                let Some(pcm) = cap.recv_frame().await else {
                    break;
                };
                if silence_diag_armed {
                    if pcm.iter().all(|&b| b == 0) {
                        silence_frames = silence_frames.saturating_add(1);
                        if silence_frames >= MACOS_SILENCE_DIAGNOSTIC_FRAMES {
                            eprintln!(
                                "warning: macOS CoreAudio Process Tap has delivered 5s of exact digital silence. \
                                 If audio is actively playing, check System Settings -> Privacy & Security -> \
                                 Screen & System Audio Recording -> System Audio Recording Only for your terminal or io-fabric."
                            );
                            silence_diag_armed = false;
                        }
                    } else {
                        silence_diag_armed = false;
                    }
                }
                sender.send_s16le(&conn_tx, &pcm, &tx_count, &dtx_count);
            }
        }));
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
#[allow(clippy::too_many_arguments, clippy::unused_async)]
async fn spawn_platform_senders(
    _conn: &FabricConnection,
    _cfg: &LivePatchConfig,
    _live_reported_latency: &LiveReportedLatency,
    _live_suspend: &LiveAudioSuspend,
    _running: &Arc<AtomicBool>,
    _tx_packets: &Arc<AtomicU64>,
    _dtx_suppressed: &Arc<AtomicU64>,
    _live_profile: Option<&LiveLinkProfile>,
    _tasks: &mut Vec<tokio::task::JoinHandle<()>>,
) -> Result<(), String> {
    Ok(())
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
async fn spawn_platform_receivers(
    cfg: &LivePatchConfig,
    live_gain: &LiveGainControl,
    live_suspend: &LiveAudioSuspend,
    start: Instant,
    running: &Arc<AtomicBool>,
    mut stereo_out: LockFreeAudioOutput,
    mut mic_out: LockFreeAudioOutput,
    tasks: &mut Vec<tokio::task::JoinHandle<()>>,
) -> Result<(), String> {
    use io_fabric_audio::AudioMixer;
    use io_fabric_audio::linux::{LinuxAudioPlayback, LinuxVirtualMic};

    if cfg.play_remote_audio {
        let mut playback =
            LinuxAudioPlayback::spawn(cfg.out_device.as_deref(), DEFAULT_SAMPLE_RATE_HZ, 2)
                .map_err(|e| format!("failed to start Linux playback: {e}"))?;
        let running_p = Arc::clone(running);
        let live_gain = live_gain.clone();
        let live_suspend = live_suspend.clone();
        tasks.push(tokio::spawn(async move {
            let mut mixer = AudioMixer::default();
            let mut last_gain = effective_playback_gain_tenths_db(&live_gain, &live_suspend);
            mixer.set_track_gain(TRACK_SYSTEM_AUDIO, last_gain);
            let mut raw = vec![0i16; DEFAULT_FRAME_SAMPLES * 2];
            let mut out_pcm = vec![0i16; DEFAULT_FRAME_SAMPLES * 2];
            let mut bytes = vec![0u8; DEFAULT_FRAME_SAMPLES * 2 * 2];
            let mut ticker = tokio::time::interval(Duration::from_millis(5));
            while running_p.load(Ordering::Acquire) {
                ticker.tick().await;
                let current_gain = effective_playback_gain_tenths_db(&live_gain, &live_suspend);
                if current_gain != last_gain {
                    mixer.set_track_gain(TRACK_SYSTEM_AUDIO, current_gain);
                    last_gain = current_gain;
                }
                let now_ms = start.elapsed().as_millis() as u64;
                stereo_out.pull_frames(&mut raw, now_ms);
                mixer.mix_into(&[(TRACK_SYSTEM_AUDIO, &raw)], &mut out_pcm);
                for (dst, sample) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(out_pcm.iter()) {
                    *dst = sample.to_le_bytes();
                }
                if playback.write_pcm(&bytes).await.is_err() {
                    break;
                }
            }
        }));
    }

    if cfg.virtual_mic {
        let mut vmic = LinuxVirtualMic::spawn(
            "io-fabric-mic",
            "IO Fabric Microphone",
            DEFAULT_SAMPLE_RATE_HZ,
            1,
        )
        .await
        .map_err(|e| format!("failed to spawn PipeWire virtual mic: {e}"))?;
        println!(
            "Created zero-root PipeWire virtual mic: {} (\"IO Fabric Microphone\")",
            vmic.node_name()
        );
        let running_m = Arc::clone(running);
        tasks.push(tokio::spawn(async move {
            let mut raw = vec![0i16; DEFAULT_FRAME_SAMPLES];
            let mut bytes = vec![0u8; DEFAULT_FRAME_SAMPLES * 2];
            let mut ticker = tokio::time::interval(Duration::from_millis(5));
            while running_m.load(Ordering::Acquire) {
                ticker.tick().await;
                let now_ms = start.elapsed().as_millis() as u64;
                mic_out.pull_frames(&mut raw, now_ms);
                for (dst, sample) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(raw.iter()) {
                    *dst = sample.to_le_bytes();
                }
                if vmic.write_pcm(&bytes).await.is_err() {
                    break;
                }
            }
            vmic.close().await;
        }));
    }

    Ok(())
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments, clippy::unused_async)]
async fn spawn_platform_receivers(
    cfg: &LivePatchConfig,
    _live_gain: &LiveGainControl,
    _live_suspend: &LiveAudioSuspend,
    _start: Instant,
    _running: &Arc<AtomicBool>,
    _stereo_out: LockFreeAudioOutput,
    _mic_out: LockFreeAudioOutput,
    _tasks: &mut Vec<tokio::task::JoinHandle<()>>,
) -> Result<(), String> {
    if cfg.virtual_mic {
        println!(
            "Note: macOS virtual mic requires installing the CoreAudio HAL driver (PluggedInAudio.driver)."
        );
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
#[allow(clippy::too_many_arguments)]
async fn spawn_platform_receivers(
    _cfg: &LivePatchConfig,
    _live_gain: &LiveGainControl,
    _live_suspend: &LiveAudioSuspend,
    _start: Instant,
    _running: &Arc<AtomicBool>,
    _stereo_out: LockFreeAudioOutput,
    _mic_out: LockFreeAudioOutput,
    _tasks: &mut Vec<tokio::task::JoinHandle<()>>,
) -> Result<(), String> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use io_fabric_transport::AUDIO_FLAG_HAS_FEC;
    use std::sync::Mutex;

    #[tokio::test]
    async fn live_gain_control_updates_and_notifies_waiters() {
        let gain = LiveGainControl::new(0);
        assert_eq!(gain.get(), 0);

        let reader = gain.clone();
        let waiter = tokio::spawn(async move {
            reader.notified().await;
            reader.get()
        });

        tokio::task::yield_now().await;
        gain.set(-60);
        assert_eq!(gain.get(), -60);
        assert_eq!(waiter.await.expect("waiter task succeeded"), -60);
    }

    #[tokio::test]
    async fn live_reported_latency_deduplicates_and_notifies_on_change() {
        let latency = LiveReportedLatency::new(DEFAULT_REPORTED_LATENCY_MS);
        assert_eq!(latency.get(), 240);

        // Unchanged set must not wake waiters.
        let reader_same = latency.clone();
        let waiter_same = tokio::spawn(async move {
            tokio::time::timeout(Duration::from_millis(40), reader_same.notified()).await
        });
        tokio::task::yield_now().await;
        latency.set(240);
        assert!(
            waiter_same.await.expect("join same").is_err(),
            "unchanged latency must not notify waiters"
        );

        // Changed set wakes waiters immediately and updates value.
        let reader = latency.clone();
        let waiter = tokio::spawn(async move {
            reader.notified().await;
            reader.get()
        });
        tokio::task::yield_now().await;
        apply_remote_output_latency(&latency, 185);
        assert_eq!(latency.get(), 185);
        assert_eq!(waiter.await.expect("waiter task succeeded"), 185);
    }

    #[test]
    fn live_link_profile_roundtrips_and_formats_display_names() {
        let lp = LiveLinkProfile::new(LinkProfile::LanPcm);
        assert_eq!(lp.get(), LinkProfile::LanPcm);
        assert_eq!(profile_display_name(lp.get()), "LAN PCM");

        lp.set(LinkProfile::WifiFec);
        assert_eq!(lp.get(), LinkProfile::WifiFec);
        assert_eq!(profile_display_name(lp.get()), "Wi-Fi FEC");

        lp.set(LinkProfile::RobustWan);
        assert_eq!(lp.get(), LinkProfile::RobustWan);
        assert_eq!(profile_display_name(lp.get()), "Robust WAN");
    }

    #[test]
    fn macos_capture_start_error_explains_system_audio_recording_path() {
        let msg = format_macos_capture_start_error("permission denied");
        assert!(msg.contains("permission denied"));
        assert!(msg.contains("macOS 14.2+ CoreAudio Process Tap"));
        assert!(msg.contains("System Audio Recording"));
        assert!(msg.contains(
            "System Settings -> Privacy & Security -> Screen & System Audio Recording -> System Audio Recording Only"
        ));
    }

    async fn wait_for_matching_frame<P>(
        conn: &FabricConnection,
        timeout: Duration,
        predicate: P,
    ) -> Option<AudioFrame>
    where
        P: Fn(&AudioFrame) -> bool,
    {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let now = tokio::time::Instant::now();
            if now >= deadline {
                return None;
            }
            let remaining = deadline - now;
            match tokio::time::timeout(remaining, conn.recv_audio_frame()).await {
                Ok(Ok(frame)) if predicate(&frame) => return Some(frame),
                Ok(Ok(_)) => {}
                Ok(Err(_)) | Err(_) => return None,
            }
        }
    }

    #[test]
    fn compute_total_remote_latency_ms_rounds_and_handles_zero_and_overflow() {
        assert_eq!(compute_total_remote_latency_ms(0, 20), 0);
        assert_eq!(compute_total_remote_latency_ms(2150, 12), 221);
        assert_eq!(compute_total_remote_latency_ms(2154, 12), 221);
        assert_eq!(compute_total_remote_latency_ms(2155, 13), 222);
        assert_eq!(
            compute_total_remote_latency_ms(u32::MAX, u32::MAX),
            (u32::MAX / 10) + (u32::MAX / 2)
        );
    }

    #[test]
    fn encode_output_latency_tenths_ms_combines_hw_and_queued_frames() {
        assert_eq!(encode_output_latency_tenths_ms(206.1, 480, 48_000), 2161);
        assert_eq!(encode_output_latency_tenths_ms(0.0, 0, 48_000), 0);
        assert_eq!(encode_output_latency_tenths_ms(-5.0, 240, 48_000), 50);
        assert_eq!(encode_output_latency_tenths_ms(10.0, 480, 0), 100);
        assert_eq!(encode_output_latency_tenths_ms(f64::NAN, 0, 48_000), 0);
        assert_eq!(encode_output_latency_tenths_ms(f64::INFINITY, 0, 48_000), 0);
        assert_eq!(
            encode_output_latency_tenths_ms_with_offset(209.0, 240, 48_000, 120),
            3340
        );
        assert_eq!(
            encode_output_latency_tenths_ms_with_offset(50.0, 0, 48_000, -100),
            0
        );
        assert_eq!(apply_latency_offset_ms(215, 120), 335);
        assert_eq!(apply_latency_offset_ms(215, -50), 165);
        assert_eq!(apply_latency_offset_ms(50, -200), 0);
    }

    #[tokio::test]
    async fn quic_loopback_adaptive_switches_profiles_and_reports_telemetry() {
        let peer_a = QuicPeer::bind("127.0.0.1:0".parse().unwrap(), PeerPinPolicy::AnyMlDsa65Rpk)
            .expect("bind side A");
        let addr_a = peer_a.local_addr().expect("side A addr");
        let peer_b = QuicPeer::bind("127.0.0.1:0".parse().unwrap(), PeerPinPolicy::AnyMlDsa65Rpk)
            .expect("bind side B");

        let accept_task = tokio::spawn(async move {
            let conn = peer_a.accept().await.expect("side A accept");
            let ctrl = conn
                .accept_control_stream()
                .await
                .expect("side A accept control");
            (peer_a, conn, ctrl)
        });

        let conn_b = peer_b.connect(addr_a, None).await.expect("side B connect");
        let (mut peer_ctrl_out, mut peer_ctrl_in) = conn_b
            .open_control_stream()
            .await
            .expect("side B open control");
        // QUIC bidirectional streams open lazily on first write; send an initial
        // Heartbeat so Side A's `accept_control_stream()` completes immediately.
        peer_ctrl_out
            .send(&ControlMessage::Heartbeat { seq: 0 })
            .await
            .expect("send control stream prime heartbeat");
        let (peer_a, conn_a, ctrl_a) = accept_task.await.expect("accept task joined");

        let cancel_a = Arc::new(AtomicBool::new(false));
        let remote_lat = Arc::new(AtomicU32::new(0));
        let stats_log = Arc::new(Mutex::new(Vec::<SessionStats>::new()));
        let cfg_a = LivePatchConfig {
            pin: None,
            capture_system_audio: true,
            system_audio_target: None,
            send_mic: false,
            mic_device: None,
            play_remote_audio: false,
            out_device: None,
            virtual_mic: false,
            virtual_headphones: false,
            reported_latency_ms: DEFAULT_REPORTED_LATENCY_MS,
            reported_latency_offset_ms: 0,
            live_reported_latency: None,
            remote_audio_gain_tenths_db: 0,
            live_gain: None,
            live_suspend: None,
            remote_latency_ms: Some(Arc::clone(&remote_lat)),
            dtx: false,
            fec: false,
            codec: AudioCodec::Pcm16,
            adaptive: true,
            adaptive_config: Some(AdaptiveLinkConfig {
                upgrade_hold_ms: 40,
                downgrade_hold_ms: 120,
                ..AdaptiveLinkConfig::default()
            }),
            test_tone: true,
            ttl_secs: 0,
        };

        let cancel_session = Arc::clone(&cancel_a);
        let stats_capture = Arc::clone(&stats_log);
        let session_task = tokio::spawn(async move {
            run_connected_session(
                conn_a,
                cfg_a,
                Some(ctrl_a),
                Some(cancel_session),
                move |st| {
                    stats_capture.lock().expect("stats lock").push(st);
                },
            )
            .await
        });

        // 1. Initially Side A emits uncompressed LAN PCM with zero flags.
        let initial = wait_for_matching_frame(&conn_b, Duration::from_secs(1), |f| {
            f.track_id == TRACK_SYSTEM_AUDIO && f.codec == WireCodec::PcmS16Le && f.flags == 0
        })
        .await;
        assert!(
            initial.is_some(),
            "expected initial PcmS16Le frame with flags == 0 from Side A"
        );

        // 2. Inject real out-of-order, FEC-recoverable, and burst-loss PLC frames into Side A.
        let mut tone = ToneGenerator::new(440.0, DEFAULT_SAMPLE_RATE_HZ, 2, 0.2);
        let mut enc = FecAudioSender::new(2, true);
        let mut encoded_frames = Vec::with_capacity(9);
        for seq in 0u32..9 {
            let pcm = tone.next_s16le_bytes(DEFAULT_FRAME_SAMPLES);
            let pkt = enc
                .encode_s16le(seq, AudioCodec::ImaAdpcm, &pcm)
                .expect("encode fec frame");
            encoded_frames.push(AudioFrame {
                track_id: TRACK_SYSTEM_AUDIO,
                seq,
                sample_rate_hz: DEFAULT_SAMPLE_RATE_HZ,
                channels: 2,
                codec: WireCodec::ImaAdpcm,
                flags: pkt.flags,
                payload: pkt.payload,
            });
        }
        // seq 0 (in order), seq 2 then seq 1 (reordered), seq 3 (in order).
        conn_b.send_audio_frame(&encoded_frames[0]).unwrap();
        conn_b.send_audio_frame(&encoded_frames[2]).unwrap();
        conn_b.send_audio_frame(&encoded_frames[1]).unwrap();
        conn_b.send_audio_frame(&encoded_frames[3]).unwrap();
        // Skip seq 4, send seq 5 (carries FEC trailer for seq 4).
        conn_b.send_audio_frame(&encoded_frames[5]).unwrap();
        tokio::time::sleep(Duration::from_millis(45)).await;
        // Skip seq 6 and seq 7, send seq 8 (recovers seq 7 via FEC, conceals seq 6 via PLC).
        conn_b.send_audio_frame(&encoded_frames[8]).unwrap();
        tokio::time::sleep(Duration::from_millis(45)).await;

        // 3. Send degraded LinkFeedback twice (>= 60 ms apart > 40 ms upgrade_hold_ms)
        //    to prove live switch to IMA-ADPCM + AUDIO_FLAG_HAS_FEC without reconnecting QUIC.
        let degraded = ControlMessage::LinkFeedback {
            loss_pct_hundredths: 150,
            jitter_ms_tenths: 80,
            rtt_ms: 12,
            reordered_recovered: 0,
            fec_recovered: 0,
            plc_concealed: 0,
            output_latency_tenths_ms: 2150,
        };
        peer_ctrl_out
            .send(&degraded)
            .await
            .expect("send degraded 1");
        tokio::time::sleep(Duration::from_millis(60)).await;
        peer_ctrl_out
            .send(&degraded)
            .await
            .expect("send degraded 2");

        let switched_fec = wait_for_matching_frame(&conn_b, Duration::from_secs(1), |f| {
            f.track_id == TRACK_SYSTEM_AUDIO
                && f.codec == WireCodec::ImaAdpcm
                && (f.flags & AUDIO_FLAG_HAS_FEC) != 0
        })
        .await;
        assert!(
            switched_fec.is_some(),
            "expected Side A to switch live to ImaAdpcm + AUDIO_FLAG_HAS_FEC"
        );

        // Wait for at least one 1 Hz SessionStats snapshot reflecting Wi-Fi FEC + RX telemetry + remote latency.
        let wait_deadline = tokio::time::Instant::now() + Duration::from_millis(1400);
        let mut saw_wifi_stats = false;
        let mut saw_rx_telemetry = false;
        let mut saw_remote_latency = false;
        while tokio::time::Instant::now() < wait_deadline {
            {
                let guard = stats_log.lock().expect("stats lock");
                for st in guard.iter() {
                    if st.active_profile == "Wi-Fi FEC" && st.fec_enabled {
                        saw_wifi_stats = true;
                    }
                    if st.reordered_recovered >= 1 && st.fec_recovered >= 1 && st.plc_concealed >= 1
                    {
                        saw_rx_telemetry = true;
                    }
                    if st.remote_output_latency_ms == 221 {
                        saw_remote_latency = true;
                    }
                }
            }
            if saw_wifi_stats && saw_rx_telemetry && saw_remote_latency {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(
            saw_wifi_stats,
            "expected SessionStats to report active_profile = \"Wi-Fi FEC\" and fec_enabled = true; got {:?}",
            *stats_log.lock().expect("stats lock")
        );
        assert!(
            saw_rx_telemetry,
            "expected SessionStats to report reordered_recovered >= 1, fec_recovered >= 1, plc_concealed >= 1; got {:?}",
            *stats_log.lock().expect("stats lock")
        );
        assert_eq!(remote_lat.load(Ordering::Acquire), 221);
        assert!(
            saw_remote_latency,
            "expected SessionStats to report remote_output_latency_ms == 221; got {:?}",
            *stats_log.lock().expect("stats lock")
        );

        // Verify Side A's 2 Hz feedback task actually transmits ControlMessage::LinkFeedback
        // back over the QUIC control stream with the observed RX recovery counters.
        let mut saw_peer_feedback = false;
        let fb_deadline = tokio::time::Instant::now() + Duration::from_millis(1200);
        while tokio::time::Instant::now() < fb_deadline {
            let remaining = fb_deadline.saturating_duration_since(tokio::time::Instant::now());
            match tokio::time::timeout(remaining, peer_ctrl_in.recv()).await {
                Ok(Ok(ControlMessage::LinkFeedback {
                    reordered_recovered,
                    fec_recovered,
                    plc_concealed,
                    output_latency_tenths_ms,
                    ..
                })) if reordered_recovered >= 1 && fec_recovered >= 1 && plc_concealed >= 1 => {
                    assert_eq!(output_latency_tenths_ms, 0);
                    saw_peer_feedback = true;
                    break;
                }
                Ok(Ok(_)) => {}
                Ok(Err(_)) | Err(_) => break,
            }
        }
        assert!(
            saw_peer_feedback,
            "expected Side A 2 Hz feedback loop to send ControlMessage::LinkFeedback with RX counters"
        );

        // 4. Send clean LinkFeedback across >= 160 ms (> 120 ms downgrade_hold_ms)
        //    to prove live recovery back to PcmS16Le with flags == 0.
        let clean = ControlMessage::LinkFeedback {
            loss_pct_hundredths: 0,
            jitter_ms_tenths: 5,
            rtt_ms: 2,
            reordered_recovered: 0,
            fec_recovered: 0,
            plc_concealed: 0,
            output_latency_tenths_ms: 0,
        };
        peer_ctrl_out.send(&clean).await.expect("send clean 1");
        tokio::time::sleep(Duration::from_millis(80)).await;
        peer_ctrl_out.send(&clean).await.expect("send clean 2");
        tokio::time::sleep(Duration::from_millis(80)).await;
        peer_ctrl_out.send(&clean).await.expect("send clean 3");

        let recovered_pcm = wait_for_matching_frame(&conn_b, Duration::from_secs(1), |f| {
            f.track_id == TRACK_SYSTEM_AUDIO && f.codec == WireCodec::PcmS16Le && f.flags == 0
        })
        .await;
        assert!(
            recovered_pcm.is_some(),
            "expected Side A to recover live back to PcmS16Le with flags == 0"
        );

        cancel_a.store(true, Ordering::Release);
        session_task
            .await
            .expect("session task joined")
            .expect("session exited cleanly");
        conn_b.close(b"test_done");
        peer_b.close();
        peer_a.close();
    }
}
