//! Live Phase 2 QUIC duplex audio/mic session runner (`io-fabric serve` & `io-fabric patch`).

use bytes::Bytes;
use io_fabric_actuators::discover_local_manifest;
use io_fabric_audio::{
    AUDIO_DEADMAN_MS, DEFAULT_FRAME_SAMPLES, DEFAULT_SAMPLE_RATE_HZ, DriftCompensatingRing,
    PLAYBACK_DEADMAN_MS, RingStats, ToneGenerator,
};
use io_fabric_transport::{
    AudioFrame, ControlMessage, FabricConnection, NodeFingerprint, PeerPinPolicy, QuicPeer,
    WireCodec,
};
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::Mutex;

/// Well-known track IDs for symmetric duplex audio/mic links.
pub(crate) const TRACK_SYSTEM_AUDIO: u32 = 1;
pub(crate) const TRACK_MIC_UPLINK: u32 = 2;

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
    /// Send a clean 440 Hz test sine wave instead of live capture (for loopback verification).
    pub(crate) test_tone: bool,
    /// Optional automatic lease TTL in seconds (0 = until Ctrl-C).
    pub(crate) ttl_secs: u64,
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

    let stereo_ring = Arc::new(Mutex::new(DriftCompensatingRing::new(
        DEFAULT_SAMPLE_RATE_HZ,
        2,
        35,
        140,
        PLAYBACK_DEADMAN_MS,
    )));
    let mic_ring = Arc::new(Mutex::new(DriftCompensatingRing::new(
        DEFAULT_SAMPLE_RATE_HZ,
        1,
        25,
        100,
        AUDIO_DEADMAN_MS,
    )));

    #[cfg(target_os = "macos")]
    let mac_playback = if cfg.play_remote_audio {
        let pb = io_fabric_audio::macos::MacAudioPlayback::start(
            cfg.out_device.as_deref(),
            DEFAULT_SAMPLE_RATE_HZ,
            cfg.remote_audio_gain_tenths_db,
            start,
        )
        .map_err(|e| format!("failed to open macOS CoreAudio output: {e}"))?;
        println!(
            "Playing remote audio to macOS output: {} ({} Hz direct CoreAudio ASRC)",
            pb.device_name(),
            pb.output_sample_rate_hz()
        );
        Some(Arc::new(pb))
    } else {
        None
    };

    let mut tasks = Vec::new();

    // 1. Start local OS receivers first so virtual devices are warm before datagrams pump.
    spawn_platform_receivers(&cfg, start, &running, &stereo_ring, &mic_ring, &mut tasks).await?;

    // 2. Incoming QUIC datagram demuxer (sequenced push -> continuous ASRC rings).
    {
        let conn_rx = conn.clone();
        let running_rx = Arc::clone(&running);
        let rx_count = Arc::clone(&rx_packets);
        let s_ring = Arc::clone(&stereo_ring);
        let m_ring = Arc::clone(&mic_ring);
        #[cfg(target_os = "macos")]
        let mac_pb = mac_playback.clone();
        tasks.push(tokio::spawn(async move {
            while running_rx.load(Ordering::Acquire) {
                if let Ok(frame) = conn_rx.recv_audio_frame().await {
                    rx_count.fetch_add(1, Ordering::Relaxed);
                    let now_ms = start.elapsed().as_millis() as u64;
                    if frame.track_id == TRACK_SYSTEM_AUDIO {
                        #[cfg(target_os = "macos")]
                        if let Some(pb) = &mac_pb {
                            pb.push_sequenced_packet(frame.seq, &frame.payload, now_ms);
                            continue;
                        }
                        s_ring.lock().await.push_sequenced_s16le_bytes(
                            frame.seq,
                            &frame.payload,
                            now_ms,
                        );
                    } else if frame.track_id == TRACK_MIC_UPLINK {
                        m_ring.lock().await.push_sequenced_s16le_bytes(
                            frame.seq,
                            &frame.payload,
                            now_ms,
                        );
                    }
                } else {
                    running_rx.store(false, Ordering::Release);
                    break;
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
        tasks.push(tokio::spawn(async move {
            let mut tone_gen =
                ToneGenerator::new(440.0, DEFAULT_SAMPLE_RATE_HZ, usize::from(channels), 0.15);
            let mut seq = 0u32;
            let mut ticker = tokio::time::interval(Duration::from_millis(5));
            while running_tx.load(Ordering::Acquire) {
                ticker.tick().await;
                let payload = Bytes::from(tone_gen.next_s16le_bytes(DEFAULT_FRAME_SAMPLES));
                let frame = AudioFrame {
                    track_id,
                    seq,
                    sample_rate_hz: DEFAULT_SAMPLE_RATE_HZ,
                    channels,
                    codec: WireCodec::PcmS16Le,
                    flags: 0,
                    payload,
                };
                if conn_tx.send_audio_frame(&frame).is_ok() {
                    seq = seq.wrapping_add(1);
                    tx_count.fetch_add(1, Ordering::Relaxed);
                }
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
                            stereo_ring.lock().await.stats()
                        }
                    }
                    #[cfg(not(target_os = "macos"))]
                    {
                        stereo_ring.lock().await.stats()
                    }
                };
                let m_stats = mic_ring.lock().await.stats();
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
    stereo_ring.lock().await.revoke();
    mic_ring.lock().await.revoke();
    conn.close(b"lease_revoked");
    for handle in tasks {
        handle.abort();
    }
    Ok(())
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
        tasks.push(tokio::spawn(async move {
            let mut buf = vec![0u8; DEFAULT_FRAME_SAMPLES * 2 * 2]; // 5 ms stereo S16LE = 960 B
            let mut seq = 0u32;
            while running_tx.load(Ordering::Acquire) {
                if cap.read_exact(&mut buf).await.is_err() {
                    break;
                }
                let frame = AudioFrame {
                    track_id: TRACK_SYSTEM_AUDIO,
                    seq,
                    sample_rate_hz: DEFAULT_SAMPLE_RATE_HZ,
                    channels: 2,
                    codec: WireCodec::PcmS16Le,
                    flags: 0,
                    payload: Bytes::copy_from_slice(&buf),
                };
                if conn_tx.send_audio_frame(&frame).is_ok() {
                    seq = seq.wrapping_add(1);
                    tx_count.fetch_add(1, Ordering::Relaxed);
                }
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
        tasks.push(tokio::spawn(async move {
            let mut buf = vec![0u8; DEFAULT_FRAME_SAMPLES * 2]; // 5 ms mono S16LE = 480 B
            let mut seq = 0u32;
            while running_tx.load(Ordering::Acquire) {
                if cap.read_exact(&mut buf).await.is_err() {
                    break;
                }
                let frame = AudioFrame {
                    track_id: TRACK_MIC_UPLINK,
                    seq,
                    sample_rate_hz: DEFAULT_SAMPLE_RATE_HZ,
                    channels: 1,
                    codec: WireCodec::PcmS16Le,
                    flags: 0,
                    payload: Bytes::copy_from_slice(&buf),
                };
                if conn_tx.send_audio_frame(&frame).is_ok() {
                    seq = seq.wrapping_add(1);
                    tx_count.fetch_add(1, Ordering::Relaxed);
                }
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
        tasks.push(tokio::spawn(async move {
            let mut seq = 0u32;
            while running_tx.load(Ordering::Acquire) {
                let Some(pcm) = cap.recv_frame().await else {
                    break;
                };
                let frame = AudioFrame {
                    track_id: TRACK_MIC_UPLINK,
                    seq,
                    sample_rate_hz: DEFAULT_SAMPLE_RATE_HZ,
                    channels: 1,
                    codec: WireCodec::PcmS16Le,
                    flags: 0,
                    payload: Bytes::from(pcm),
                };
                if conn_tx.send_audio_frame(&frame).is_ok() {
                    seq = seq.wrapping_add(1);
                    tx_count.fetch_add(1, Ordering::Relaxed);
                }
            }
        }));
    }
    if cfg.capture_system_audio {
        let mut cap = io_fabric_audio::macos_capture::MacOsSystemAudioCapture::start(
            cfg.system_audio_target.as_deref(),
            DEFAULT_SAMPLE_RATE_HZ,
            DEFAULT_FRAME_SAMPLES,
        )
        .map_err(|e| format!("failed to start macOS CoreAudio Process Tap capture: {e}"))?;
        println!(
            "Capturing macOS system audio: {} ({} Hz -> {} Hz stereo)",
            cap.target_name(),
            cap.source_sample_rate_hz(),
            DEFAULT_SAMPLE_RATE_HZ
        );
        let conn_tx = conn.clone();
        let running_tx = Arc::clone(running);
        let tx_count = Arc::clone(tx_packets);
        tasks.push(tokio::spawn(async move {
            let mut seq = 0u32;
            while running_tx.load(Ordering::Acquire) {
                let Some(pcm) = cap.recv_frame().await else {
                    break;
                };
                let frame = AudioFrame {
                    track_id: TRACK_SYSTEM_AUDIO,
                    seq,
                    sample_rate_hz: DEFAULT_SAMPLE_RATE_HZ,
                    channels: 2,
                    codec: WireCodec::PcmS16Le,
                    flags: 0,
                    payload: Bytes::from(pcm),
                };
                if conn_tx.send_audio_frame(&frame).is_ok() {
                    seq = seq.wrapping_add(1);
                    tx_count.fetch_add(1, Ordering::Relaxed);
                }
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
    start: Instant,
    running: &Arc<AtomicBool>,
    stereo_ring: &Arc<Mutex<DriftCompensatingRing>>,
    mic_ring: &Arc<Mutex<DriftCompensatingRing>>,
    tasks: &mut Vec<tokio::task::JoinHandle<()>>,
) -> Result<(), String> {
    use io_fabric_audio::AudioMixer;
    use io_fabric_audio::linux::{LinuxAudioPlayback, LinuxVirtualMic};

    if cfg.play_remote_audio {
        let mut playback =
            LinuxAudioPlayback::spawn(cfg.out_device.as_deref(), DEFAULT_SAMPLE_RATE_HZ, 2)
                .map_err(|e| format!("failed to start Linux playback: {e}"))?;
        let ring = Arc::clone(stereo_ring);
        let running_p = Arc::clone(running);
        let gain_db = cfg.remote_audio_gain_tenths_db;
        tasks.push(tokio::spawn(async move {
            let mut mixer = AudioMixer::default();
            mixer.set_track_gain(TRACK_SYSTEM_AUDIO, gain_db);
            let mut raw = vec![0i16; DEFAULT_FRAME_SAMPLES * 2];
            let mut out_pcm = vec![0i16; DEFAULT_FRAME_SAMPLES * 2];
            let mut bytes = vec![0u8; DEFAULT_FRAME_SAMPLES * 2 * 2];
            let mut ticker = tokio::time::interval(Duration::from_millis(5));
            while running_p.load(Ordering::Acquire) {
                ticker.tick().await;
                let now_ms = start.elapsed().as_millis() as u64;
                ring.lock().await.pull_frames(&mut raw, now_ms);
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
        let ring = Arc::clone(mic_ring);
        let running_m = Arc::clone(running);
        tasks.push(tokio::spawn(async move {
            let mut raw = vec![0i16; DEFAULT_FRAME_SAMPLES];
            let mut bytes = vec![0u8; DEFAULT_FRAME_SAMPLES * 2];
            let mut ticker = tokio::time::interval(Duration::from_millis(5));
            while running_m.load(Ordering::Acquire) {
                ticker.tick().await;
                let now_ms = start.elapsed().as_millis() as u64;
                ring.lock().await.pull_frames(&mut raw, now_ms);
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
    _start: Instant,
    _running: &Arc<AtomicBool>,
    _stereo_ring: &Arc<Mutex<DriftCompensatingRing>>,
    _mic_ring: &Arc<Mutex<DriftCompensatingRing>>,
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
    _start: Instant,
    _running: &Arc<AtomicBool>,
    _stereo_ring: &Arc<Mutex<DriftCompensatingRing>>,
    _mic_ring: &Arc<Mutex<DriftCompensatingRing>>,
    _tasks: &mut Vec<tokio::task::JoinHandle<()>>,
) -> Result<(), String> {
    Ok(())
}
