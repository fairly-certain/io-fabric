//! Live Phase 2 QUIC duplex audio/mic session runner (`io-fabric serve` & `io-fabric patch`).

use bytes::Bytes;
use io_fabric_actuators::discover_local_manifest;
use io_fabric_audio::{
    AUDIO_DEADMAN_MS, AdaptiveJitterConfig, AudioCodec, DEFAULT_FRAME_SAMPLES,
    DEFAULT_SAMPLE_RATE_HZ, DtxConfig, DtxDecision, DtxGate, FecAudioReceiver, FecAudioSender,
    LockFreeAudioInput, LockFreeAudioOutput, OrderedPacket, PLAYBACK_DEADMAN_MS, ReorderBuffer,
    RingStats, ToneGenerator, lock_free_audio_pair,
};
use io_fabric_transport::{
    AUDIO_FLAG_DTX_SILENCE, AudioFrame, ControlMessage, FabricConnection, NodeFingerprint,
    PeerPinPolicy, QuicPeer, WireCodec,
};
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI16, AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::Notify;

/// Well-known track IDs for symmetric duplex audio/mic links.
pub(crate) const TRACK_SYSTEM_AUDIO: u32 = 1;
pub(crate) const TRACK_MIC_UPLINK: u32 = 2;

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
    /// Optional gain/ducking in tenths of a dB for incoming remote audio (0 = unity, -60 = -6 dB).
    pub(crate) remote_audio_gain_tenths_db: i16,
    /// Optional lock-free live gain handle for zero-reconnect ducking and `SetTrackGain` updates.
    pub(crate) live_gain: Option<LiveGainControl>,
    /// Enable silence suppression (DTX / 2 Hz keepalive) on outgoing audio streams.
    pub(crate) dtx: bool,
    /// Enable 1-packet in-band piggyback IMA-ADPCM FEC for single-packet loss recovery.
    pub(crate) fec: bool,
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
    seq: u32,
}

impl AudioTrackSender {
    fn new(
        track_id: u32,
        channels: u8,
        codec: AudioCodec,
        dtx_enabled: bool,
        fec_enabled: bool,
    ) -> Self {
        Self {
            track_id,
            channels,
            codec,
            dtx_enabled,
            dtx: DtxGate::new(DtxConfig::default()),
            fec_sender: FecAudioSender::new(usize::from(channels), fec_enabled),
            seq: 0,
        }
    }

    fn wire_codec(codec: AudioCodec) -> WireCodec {
        match codec {
            AudioCodec::Pcm16 => WireCodec::PcmS16Le,
            AudioCodec::ImaAdpcm => WireCodec::ImaAdpcm,
        }
    }

    fn send_s16le(&mut self, conn: &FabricConnection, pcm_bytes: &[u8], tx_count: &AtomicU64) {
        if self.dtx_enabled {
            match self.dtx.process_s16le(pcm_bytes) {
                DtxDecision::Suppress => {
                    self.fec_sender.on_dtx_silence();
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

    run_duplex_session(conn, cfg).await?;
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

    run_duplex_session(conn, cfg).await?;
    peer.close();
    Ok(())
}

/// Live session stats snapshot reported periodically to callers (such as `io-fabric daemon`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SessionStats {
    pub(crate) rtt_ms: u32,
    pub(crate) tx_packets: u64,
    pub(crate) rx_packets: u64,
    pub(crate) audio: RingStats,
    pub(crate) mic: RingStats,
}

async fn run_duplex_session(conn: FabricConnection, cfg: LivePatchConfig) -> Result<(), String> {
    let mut tick_count = 0u64;
    run_connected_session(conn, cfg, None, move |st| {
        tick_count += 1;
        if tick_count % 2 == 1 {
            println!(
                "live | rtt={}ms | tx={} pkts | rx={} pkts | audio_q={}f (ur={} ov={} dm={}) | mic_q={}f (ur={} dm={})",
                st.rtt_ms,
                st.tx_packets,
                st.rx_packets,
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

/// Run an already-established QUIC connection with optional external cancellation and live stats callback.
pub(crate) async fn run_connected_session<F>(
    conn: FabricConnection,
    cfg: LivePatchConfig,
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
            max_target_ms: 30,
            max_ms: 100,
            deadman_ms: AUDIO_DEADMAN_MS,
            ..AdaptiveJitterConfig::default()
        },
    );
    let mic_ctrl = mic_in.control();
    let live_gain = cfg
        .live_gain
        .clone()
        .unwrap_or_else(|| LiveGainControl::new(cfg.remote_audio_gain_tenths_db));

    #[cfg(target_os = "macos")]
    let mac_playback = if cfg.play_remote_audio {
        let pb = io_fabric_audio::macos::MacAudioPlayback::start(
            cfg.out_device.as_deref(),
            DEFAULT_SAMPLE_RATE_HZ,
            live_gain.get(),
            start,
        )
        .map_err(|e| format!("failed to open macOS CoreAudio output: {e}"))?;
        println!(
            "Playing remote audio to macOS output: {} ({} Hz direct CoreAudio lock-free ASRC)",
            pb.device_name(),
            pb.output_sample_rate_hz()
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
        let running_gain = Arc::clone(&running);
        tasks.push(tokio::spawn(async move {
            let mut last_gain = gain_ctrl.get();
            pb_gain.set_gain_tenths_db(last_gain);
            while running_gain.load(Ordering::Acquire) {
                let waiter = gain_ctrl.changed.notified();
                tokio::pin!(waiter);
                waiter.as_mut().enable();
                let current = gain_ctrl.get();
                if current != last_gain {
                    pb_gain.set_gain_tenths_db(current);
                    last_gain = current;
                    continue;
                }
                waiter.await;
                let updated = gain_ctrl.get();
                if updated != last_gain {
                    pb_gain.set_gain_tenths_db(updated);
                    last_gain = updated;
                }
            }
        }));
    }

    // 1. Start local OS receivers first so virtual devices are warm before datagrams pump.
    spawn_platform_receivers(
        &cfg, &live_gain, start, &running, stereo_out, mic_out, &mut tasks,
    )
    .await?;

    // 2. Incoming QUIC datagram demuxer (codec decode + PLC + DTX -> lock-free ASRC rings).
    {
        let conn_rx = conn.clone();
        let running_rx = Arc::clone(&running);
        let rx_count = Arc::clone(&rx_packets);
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
            let mut flush_tick = tokio::time::interval(Duration::from_millis(5));
            flush_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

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
                    }
                    _ = flush_tick.tick(), if stereo_reorder.buffered_count() > 0 || mic_reorder.buffered_count() > 0 => {
                        let now_ms = start.elapsed().as_millis() as u64;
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
                        mic_reorder.flush_expired(now_ms, |pkt| {
                            deliver_ordered_to_ring(pkt, &mut mic_dec, &mut mic_in, now_ms);
                        });
                    }
                }
            }
        }));
    }

    // 3. Outgoing audio sender (system audio monitor, physical mic, or test tone).
    if cfg.test_tone {
        let conn_tx = conn.clone();
        let running_tx = Arc::clone(&running);
        let tx_count = Arc::clone(&tx_packets);
        let send_stereo = cfg.capture_system_audio || !cfg.send_mic;
        let track_id = if send_stereo {
            TRACK_SYSTEM_AUDIO
        } else {
            TRACK_MIC_UPLINK
        };
        let channels: u8 = if send_stereo { 2 } else { 1 };
        let codec = cfg.codec;
        let fec = cfg.fec;
        tasks.push(tokio::spawn(async move {
            let mut tone_gen =
                ToneGenerator::new(440.0, DEFAULT_SAMPLE_RATE_HZ, usize::from(channels), 0.15);
            let mut sender = AudioTrackSender::new(track_id, channels, codec, false, fec);
            let mut ticker = tokio::time::interval(Duration::from_millis(5));
            while running_tx.load(Ordering::Acquire) {
                ticker.tick().await;
                let pcm = tone_gen.next_s16le_bytes(DEFAULT_FRAME_SAMPLES);
                sender.send_s16le(&conn_tx, &pcm, &tx_count);
            }
        }));
    } else {
        spawn_platform_senders(&conn, &cfg, &running, &tx_packets, &mut tasks)?;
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
                on_stats(SessionStats {
                    rtt_ms: conn.rtt().as_millis() as u32,
                    tx_packets: tx_packets.load(Ordering::Relaxed),
                    rx_packets: rx_packets.load(Ordering::Relaxed),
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
fn spawn_platform_senders(
    conn: &FabricConnection,
    cfg: &LivePatchConfig,
    running: &Arc<AtomicBool>,
    tx_packets: &Arc<AtomicU64>,
    tasks: &mut Vec<tokio::task::JoinHandle<()>>,
) -> Result<(), String> {
    use io_fabric_audio::linux::LinuxAudioCapture;

    if cfg.capture_system_audio {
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
        let codec = cfg.codec;
        let dtx = cfg.dtx;
        let fec = cfg.fec;
        tasks.push(tokio::spawn(async move {
            let mut buf = vec![0u8; DEFAULT_FRAME_SAMPLES * 2 * 2]; // 5 ms stereo S16LE = 960 B
            let mut sender = AudioTrackSender::new(TRACK_SYSTEM_AUDIO, 2, codec, dtx, fec);
            while running_tx.load(Ordering::Acquire) {
                if cap.read_exact(&mut buf).await.is_err() {
                    break;
                }
                sender.send_s16le(&conn_tx, &buf, &tx_count);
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
        let codec = cfg.codec;
        let dtx = cfg.dtx;
        let fec = cfg.fec;
        tasks.push(tokio::spawn(async move {
            let mut buf = vec![0u8; DEFAULT_FRAME_SAMPLES * 2]; // 5 ms mono S16LE = 480 B
            let mut sender = AudioTrackSender::new(TRACK_MIC_UPLINK, 1, codec, dtx, fec);
            while running_tx.load(Ordering::Acquire) {
                if cap.read_exact(&mut buf).await.is_err() {
                    break;
                }
                sender.send_s16le(&conn_tx, &buf, &tx_count);
            }
        }));
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn spawn_platform_senders(
    conn: &FabricConnection,
    cfg: &LivePatchConfig,
    running: &Arc<AtomicBool>,
    tx_packets: &Arc<AtomicU64>,
    tasks: &mut Vec<tokio::task::JoinHandle<()>>,
) -> Result<(), String> {
    use io_fabric_audio::macos::MacAudioCapture;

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
        let codec = cfg.codec;
        let dtx = cfg.dtx;
        let fec = cfg.fec;
        tasks.push(tokio::spawn(async move {
            let mut sender = AudioTrackSender::new(TRACK_MIC_UPLINK, 1, codec, dtx, fec);
            while running_tx.load(Ordering::Acquire) {
                let Some(pcm) = cap.recv_frame().await else {
                    break;
                };
                sender.send_s16le(&conn_tx, &pcm, &tx_count);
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
        let codec = cfg.codec;
        let dtx = cfg.dtx;
        let fec = cfg.fec;
        tasks.push(tokio::spawn(async move {
            let mut sender = AudioTrackSender::new(TRACK_SYSTEM_AUDIO, 2, codec, dtx, fec);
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
                sender.send_s16le(&conn_tx, &pcm, &tx_count);
            }
        }));
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn spawn_platform_senders(
    _conn: &FabricConnection,
    _cfg: &LivePatchConfig,
    _running: &Arc<AtomicBool>,
    _tx_packets: &Arc<AtomicU64>,
    _tasks: &mut Vec<tokio::task::JoinHandle<()>>,
) -> Result<(), String> {
    Ok(())
}

#[cfg(target_os = "linux")]
async fn spawn_platform_receivers(
    cfg: &LivePatchConfig,
    live_gain: &LiveGainControl,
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
        tasks.push(tokio::spawn(async move {
            let mut mixer = AudioMixer::default();
            let mut last_gain = live_gain.get();
            mixer.set_track_gain(TRACK_SYSTEM_AUDIO, last_gain);
            let mut raw = vec![0i16; DEFAULT_FRAME_SAMPLES * 2];
            let mut out_pcm = vec![0i16; DEFAULT_FRAME_SAMPLES * 2];
            let mut bytes = vec![0u8; DEFAULT_FRAME_SAMPLES * 2 * 2];
            let mut ticker = tokio::time::interval(Duration::from_millis(5));
            while running_p.load(Ordering::Acquire) {
                ticker.tick().await;
                let current_gain = live_gain.get();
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
#[allow(clippy::unused_async)]
async fn spawn_platform_receivers(
    cfg: &LivePatchConfig,
    _live_gain: &LiveGainControl,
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
async fn spawn_platform_receivers(
    _cfg: &LivePatchConfig,
    _live_gain: &LiveGainControl,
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
}
