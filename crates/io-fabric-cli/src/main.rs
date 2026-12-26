//! `io-fabric` CLI: live host peripheral discovery, Bluetooth handoff planning,
//! multi-device desk simulation, and live encrypted QUIC duplex audio/mic patching.

#![forbid(unsafe_code)]

mod bench;
mod bench_live;
mod capture_wav;
mod daemon;
mod live;
mod perfetto_export;

use capture_wav::{CaptureWavConfig, DEFAULT_CAPTURE_DURATION_MS, run_capture_wav};
use clap::{Args, Parser, Subcommand, ValueEnum};
use daemon::{DaemonConfig, run_daemon};
use io_fabric_actuators::{discover_local_manifest, plan_bluetooth_swap};
use io_fabric_arbiter::{LeaseArbiter, RouteRule, virtual_endpoint};
use io_fabric_audio::AudioCodec as WireAudioCodec;
use io_fabric_client::{FabricClient, UnixFabricClient};
use io_fabric_protocol::{
    AudioCodec, AudioFormat, BluetoothDeviceInfo, CapabilityManifest, EgressScope,
    EndpointDescriptor, EndpointDirection, EndpointId, EndpointKind, EndpointSelector, LeaseSpec,
    MediaPrivacyMode, MicSignalReport, OsKind, PeerId, PeerLinkSpec, RoutingPolicy, SpatialEdge,
    TrustedPeerRecord,
};
use io_fabric_transport::LinkStore;
use live::{LivePatchConfig, run_patch, run_serve};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Debug, Parser)]
#[command(
    name = "io-fabric",
    version,
    about = "Personal multi-device I/O routing fabric CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum CliAudioCodec {
    /// Zero-codec 16-bit PCM (lowest latency on LAN).
    Pcm,
    /// Pure-Rust 4:1 IMA-ADPCM compact codec (~384 kbps stereo / ~192 kbps mono).
    Adpcm,
}

impl From<CliAudioCodec> for WireAudioCodec {
    fn from(c: CliAudioCodec) -> Self {
        match c {
            CliAudioCodec::Pcm => Self::Pcm16,
            CliAudioCodec::Adpcm => Self::ImaAdpcm,
        }
    }
}

impl From<CliAudioCodec> for AudioCodec {
    fn from(c: CliAudioCodec) -> Self {
        match c {
            CliAudioCodec::Pcm => Self::PcmS16Le,
            CliAudioCodec::Adpcm => Self::ImaAdpcm,
        }
    }
}

#[derive(Debug, Args)]
struct LiveAudioArgs {
    /// Expected remote peer 64-hex `ML-DSA-65` SPKI fingerprint for mutual TLS 1.3 pinning.
    #[arg(long)]
    pin: Option<String>,
    /// Capture local system audio monitor and stream stereo 48 kHz over QUIC.
    #[arg(long)]
    capture_system_audio: bool,
    /// Optional explicit system audio sink monitor target name.
    #[arg(long)]
    system_audio_target: Option<String>,
    /// Capture a local microphone and stream mono 48 kHz over QUIC.
    #[arg(long)]
    send_mic: bool,
    /// Optional microphone device name or substring (e.g. `"MacBook Pro Microphone"`, `"OBSBOT"`).
    #[arg(long)]
    mic_device: Option<String>,
    /// Play incoming stereo audio on local speakers/headphones.
    #[arg(long)]
    play_remote_audio: bool,
    /// Optional output device name or substring (e.g. `"FreeBuds"`).
    #[arg(long)]
    out_device: Option<String>,
    /// Expose incoming mic audio as a zero-root virtual microphone (`PipeWire` on Linux).
    #[arg(long)]
    virtual_mic: bool,
    /// Expose a latency-compensated Linux `PipeWire` virtual headphone sink (`"IO Fabric Headphones"`).
    #[arg(long)]
    virtual_headphones: bool,
    /// Initial advertised output latency in milliseconds for the virtual headphone sink.
    #[arg(long, default_value_t = live::DEFAULT_REPORTED_LATENCY_MS)]
    reported_latency_ms: u32,
    /// Optional signed calibration offset in ms added to reported output / lip-sync latency
    /// (e.g. `120` for Bluetooth headsets whose OS HAL under-reports real air delay).
    #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
    reported_latency_offset_ms: i32,
    /// Gain/ducking for incoming remote audio in tenths of a dB (0 = unity, -60 = -6 dB).
    #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
    gain_tenths_db: i16,
    /// Enable silence suppression (DTX: drops 200 Hz audio to 2 Hz keepalives during silence).
    #[arg(
        long,
        num_args = 0..=1,
        default_value_t = true,
        default_missing_value = "true"
    )]
    dtx: bool,
    /// Enable 1-packet in-band piggyback IMA-ADPCM FEC for single-packet loss recovery.
    #[arg(long, default_value_t = false)]
    fec: bool,
    /// Enable closed-loop 2 Hz adaptive FEC/codec profile switching from peer telemetry.
    #[arg(
        long,
        num_args = 0..=1,
        default_value_t = true,
        default_missing_value = "true"
    )]
    adaptive: bool,
    /// Wire audio codec (`pcm` for zero-codec LAN fast path, `adpcm` for 4:1 compact mode).
    #[arg(long, value_enum, default_value_t = CliAudioCodec::Pcm)]
    codec: CliAudioCodec,
    /// Transmit a deterministic 440 Hz sine wave instead of live capture.
    #[arg(long)]
    test_tone: bool,
    /// Automatic lease TTL in seconds (0 = stay active until Ctrl-C).
    #[arg(long, default_value_t = 0)]
    ttl_secs: u64,
}

impl From<LiveAudioArgs> for LivePatchConfig {
    fn from(a: LiveAudioArgs) -> Self {
        Self {
            pin: a.pin,
            capture_system_audio: a.capture_system_audio,
            system_audio_target: a.system_audio_target,
            send_mic: a.send_mic,
            mic_device: a.mic_device,
            play_remote_audio: a.play_remote_audio,
            out_device: a.out_device,
            virtual_mic: a.virtual_mic,
            virtual_headphones: a.virtual_headphones,
            reported_latency_ms: a.reported_latency_ms,
            reported_latency_offset_ms: a.reported_latency_offset_ms,
            live_reported_latency: None,
            remote_audio_gain_tenths_db: a.gain_tenths_db,
            live_gain: None,
            live_suspend: None,
            remote_latency_ms: None,
            dtx: a.dtx,
            fec: a.fec,
            adaptive: a.adaptive,
            adaptive_config: None,
            codec: a.codec.into(),
            test_tone: a.test_tone,
            ttl_secs: a.ttl_secs,
        }
    }
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run the single-owner background daemon (`io-fabric.sock` + persistent `ML-DSA-65` identity).
    Daemon {
        /// Local UDP bind address (default `0.0.0.0:45454`).
        #[arg(long, default_value = "0.0.0.0:45454")]
        bind: SocketAddr,
        /// Optional override for `~/.config/io-fabric`.
        #[arg(long)]
        config_dir: Option<PathBuf>,
        /// Optional override for `io-fabric.sock`.
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Accept any valid `ML-DSA-65` peer on inbound connections (initial LAN pairing).
        #[arg(long)]
        allow_untrusted: bool,
        /// Automatically expose `"IO Fabric Microphone"` for accepted inbound peers.
        #[arg(long)]
        virtual_mic: bool,
        /// Automatically expose `"IO Fabric Headphones"` virtual sink for accepted inbound peers.
        #[arg(long)]
        virtual_headphones: bool,
        /// Initial advertised output latency in milliseconds for accepted virtual headphone sinks.
        #[arg(long, default_value_t = live::DEFAULT_REPORTED_LATENCY_MS)]
        reported_latency_ms: u32,
        /// Optional signed calibration offset in ms added to reported output / lip-sync latency
        /// (e.g. `120` for Bluetooth headsets whose OS HAL under-reports real air delay).
        #[arg(
            long,
            default_value_t = 0,
            allow_hyphen_values = true,
            env = "IO_FABRIC_REPORTED_LATENCY_OFFSET_MS"
        )]
        reported_latency_offset_ms: i32,
        /// Automatically capture system audio monitor for accepted inbound peers.
        #[arg(long)]
        capture_system_audio: bool,
        /// Ducking gain in tenths of a dB applied to unfocused peers' remote audio (0 = unity, -60 = -6 dB).
        #[arg(
            long,
            default_value_t = daemon::DEFAULT_UNFOCUSED_DUCK_TENTHS_DB,
            allow_hyphen_values = true
        )]
        unfocused_duck_tenths_db: i16,
        /// Microphone client names or bundle IDs to exclude from OS busy-call auto-pinning
        /// (e.g. always-on dictation like `hex,anomaly.hex`). Repeatable or comma-separated.
        #[arg(
            long = "ignore-call-client",
            value_name = "CLIENT",
            value_delimiter = ',',
            env = "IO_FABRIC_IGNORE_CALL_CLIENTS"
        )]
        ignore_call_clients: Vec<String>,
    },
    /// Query live status from the running local `io-fabric daemon` via `io-fabric-client`.
    Status {
        #[arg(long)]
        socket: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Trust a remote peer's 64-hex `ML-DSA-65` fingerprint on the running daemon.
    Trust {
        #[arg(long)]
        label: String,
        #[arg(long)]
        fingerprint: String,
        #[arg(long)]
        addr: Option<String>,
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Move user focus to a peer on the running daemon (updates focus-coupled ducking).
    Focus {
        /// Peer ID to focus (e.g. `mac`).
        peer: String,
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Update live mix/ducking gain for a peer's remote audio in tenths of a dB (e.g. `-60` for -6 dB).
    Duck {
        /// Peer ID whose incoming audio gain to update.
        peer: String,
        /// Gain/ducking in tenths of a dB (0 = unity, -60 = -6 dB).
        #[arg(allow_hyphen_values = true)]
        tenths_db: i16,
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Instruct the running daemon to supervise an auto-reconnecting peer link.
    Connect {
        #[arg(long)]
        peer: String,
        #[arg(long)]
        addr: String,
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Convenience preset enabling `--capture-system-audio --play-remote-audio --send-mic`
        /// plus `--virtual-mic` where natively supported by the OS (`PipeWire` on Linux).
        #[arg(long)]
        bidirectional: bool,
        #[command(flatten)]
        audio: LiveAudioArgs,
    },
    /// List persisted auto-restore peer links from `links.json`.
    Links {
        /// Optional override for `~/.config/io-fabric`.
        #[arg(long)]
        config_dir: Option<PathBuf>,
        /// Emit persisted links as a pretty JSON array.
        #[arg(long)]
        json: bool,
    },
    /// Discover live audio sinks, microphones, and Bluetooth devices on this host.
    Discover {
        /// Optional peer ID override (defaults to hostname).
        #[arg(long)]
        peer: Option<String>,
        /// Emit full `CapabilityManifest` as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Listen on UDP for an encrypted `ML-DSA-65` QUIC duplex audio/mic patch.
    Serve {
        /// Local UDP bind address (default `0.0.0.0:45454`).
        #[arg(long, default_value = "0.0.0.0:45454")]
        bind: SocketAddr,
        #[command(flatten)]
        audio: LiveAudioArgs,
    },
    /// Connect to a remote `io-fabric serve` peer over `ML-DSA-65` QUIC for duplex audio/mic.
    Patch {
        /// Remote peer `IP:PORT` address (LAN or Tailscale).
        #[arg(long)]
        connect: SocketAddr,
        #[command(flatten)]
        audio: LiveAudioArgs,
    },
    /// Run repeatable DSP, `ML-DSA-65` QUIC loopback, and local discovery benchmarks.
    Bench {
        /// Emit structured JSON benchmark report.
        #[arg(long)]
        json: bool,
        /// Simulated DSP sweep duration and QUIC frame budget in milliseconds.
        #[arg(long, default_value_t = 1500)]
        duration_ms: u64,
        /// Probe a live remote `io-fabric daemon` at `IP:PORT` instead of running the offline suite.
        #[arg(long)]
        peer: Option<SocketAddr>,
        /// Expected remote peer 64-hex `ML-DSA-65` SPKI fingerprint for mutual TLS 1.3 pinning.
        #[arg(long)]
        pin: Option<String>,
        /// Number of live QUIC RTT probe samples when `--peer` is set.
        #[arg(long, default_value_t = bench_live::DEFAULT_LIVE_SAMPLES)]
        samples: usize,
        /// Number of 5 ms `IOA2` DTX silence packets in the live pacing burst when `--peer` is set.
        #[arg(long, default_value_t = bench_live::DEFAULT_LIVE_BURST)]
        burst: usize,
        /// Write a Perfetto Chrome Trace JSON timeline (`{"traceEvents":[...]}`) to this path.
        #[arg(long)]
        perfetto_out: Option<PathBuf>,
    },
    /// Capture local mic or system audio directly into a 48 kHz 16-bit PCM WAV file.
    CaptureWav {
        /// Output WAV file path.
        #[arg(long)]
        out: PathBuf,
        /// Capture duration in milliseconds (1..=600000).
        #[arg(long, default_value_t = DEFAULT_CAPTURE_DURATION_MS)]
        duration_ms: u64,
        /// Optional mic device substring or system-audio target name.
        #[arg(long)]
        device: Option<String>,
        /// Capture system audio monitor / Process Tap stereo 48 kHz instead of mono mic.
        #[arg(long)]
        system_audio: bool,
        /// Emit a single JSON summary object on stdout at completion.
        #[arg(long)]
        json: bool,
    },
    /// Simulate a 3-device desk (Linux <-> Mac with `FreeBuds` 7i <-> iPad) across all 3 handoff tiers.
    Sim {
        /// Emit structured JSON snapshots instead of human-readable summary.
        #[arg(long)]
        json: bool,
    },
    /// Print a guarded Bluetooth handoff plan between two OSes without mutating radio state.
    BtPlan {
        #[arg(long, default_value = "mac")]
        from: String,
        #[arg(long, default_value = "macos")]
        from_os: String,
        #[arg(long, default_value = "ipad")]
        to: String,
        #[arg(long, default_value = "ipados")]
        to_os: String,
        #[arg(long, default_value = "AA:BB:CC:DD:EE:01")]
        mac: String,
        /// Prefer A2DP stereo output only (avoid 16 kHz HFP mic degradation).
        #[arg(long, default_value_t = true)]
        a2dp_only: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(3)
        .max_blocking_threads(6)
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("error: failed to build async runtime: {err}");
            return ExitCode::FAILURE;
        }
    };
    match runtime.block_on(run(cli)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

async fn run(cli: Cli) -> Result<(), String> {
    match cli.command {
        Command::Daemon {
            bind,
            config_dir,
            socket,
            allow_untrusted,
            virtual_mic,
            virtual_headphones,
            reported_latency_ms,
            reported_latency_offset_ms,
            capture_system_audio,
            unfocused_duck_tenths_db,
            ignore_call_clients,
        } => {
            run_daemon(DaemonConfig {
                bind_addr: bind,
                config_dir,
                socket_path: socket,
                allow_untrusted,
                accept_virtual_mic: virtual_mic,
                accept_virtual_headphones: virtual_headphones,
                accept_reported_latency_ms: reported_latency_ms,
                reported_latency_offset_ms,
                accept_capture_system_audio: capture_system_audio,
                unfocused_duck_tenths_db,
                enable_call_watcher: true,
                ignore_call_clients,
            })
            .await
        }
        Command::Status { socket, json } => {
            let client = resolve_client(socket)?;
            let status = client.status().map_err(|e| e.to_string())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&status).map_err(|e| e.to_string())?
                );
            } else {
                println!("io-fabric daemon v{}", status.protocol_version);
                println!("  Fingerprint: {}", status.local_fingerprint);
                println!("  QUIC listen: {}", status.listen_addr);
                println!(
                    "  Local peer:  {} ({:?}, {} endpoint(s))",
                    status.local_manifest.peer_id,
                    status.local_manifest.os,
                    status.local_manifest.endpoints.len()
                );
                println!("  Focused:     {}", status.focused_peer);
                if !status.active_call_clients.is_empty() {
                    println!("  Active call: {}", status.active_call_clients.join(", "));
                }
                if !status.pinned_rules.is_empty() {
                    let entries: Vec<String> = status
                        .pinned_rules
                        .iter()
                        .map(|(rule, peer)| format!("{rule}={peer}"))
                        .collect();
                    println!("  Pinned:      {}", entries.join(", "));
                }
                println!("  Trusted:     {} peer(s)", status.trusted_peers.len());
                println!("  Live links:  {}", status.peers.len());
                for p in &status.peers {
                    println!("{}", format_peer_status_line(p));
                }
            }
            Ok(())
        }
        Command::Trust {
            label,
            fingerprint,
            addr,
            socket,
        } => {
            let client = resolve_client(socket)?;
            let msg = client
                .trust_peer(TrustedPeerRecord {
                    label,
                    fingerprint,
                    default_addr: addr,
                })
                .map_err(|e| e.to_string())?;
            println!("{msg}");
            Ok(())
        }
        Command::Focus { peer, socket } => {
            let client = resolve_client(socket)?;
            let peer_id = PeerId::new(peer).map_err(|e| e.to_string())?;
            let msg = client.focus_peer(peer_id).map_err(|e| e.to_string())?;
            println!("{msg}");
            Ok(())
        }
        Command::Duck {
            peer,
            tenths_db,
            socket,
        } => {
            let client = resolve_client(socket)?;
            let peer_id = PeerId::new(peer).map_err(|e| e.to_string())?;
            let msg = client
                .set_track_gain(peer_id, tenths_db)
                .map_err(|e| e.to_string())?;
            println!("{msg}");
            Ok(())
        }
        Command::Connect {
            peer,
            addr,
            socket,
            bidirectional,
            audio,
        } => {
            let client = resolve_client(socket)?;
            let peer_id = PeerId::new(peer).map_err(|e| e.to_string())?;
            let os = current_os_kind();
            if bidirectional && os == OsKind::MacOs && !audio.virtual_mic {
                println!(
                    "Note: --bidirectional on macOS enables system-audio capture, remote playback, and mic uplink; \
                     virtual mic requires the optional CoreAudio HAL driver (pass --virtual-mic to opt in)."
                );
            }
            let spec = build_connect_link_spec(peer_id, addr, audio, bidirectional, os);
            let msg = client.connect_peer(spec).map_err(|e| e.to_string())?;
            println!("{msg}");
            Ok(())
        }
        Command::Links { config_dir, json } => {
            let store = match config_dir {
                Some(dir) => LinkStore::in_dir(&dir),
                None => LinkStore::default_user().map_err(|e| e.to_string())?,
            };
            let links = store.load().map_err(|e| e.to_string())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&links).map_err(|e| e.to_string())?
                );
            } else if links.is_empty() {
                println!(
                    "No persisted auto-restore peer links in {}.",
                    store.path().display()
                );
                println!(
                    "Use `io-fabric connect --peer <id> --addr <ip:port> ...` while the daemon is running to add one."
                );
            } else {
                println!(
                    "Persisted auto-restore links ({}) from {}:",
                    links.len(),
                    store.path().display()
                );
                for link in &links {
                    let flags = format_link_flags(link);
                    let gain = format_gain_db(link.gain_tenths_db);
                    print!(
                        "  - {} ({}) [{}] gain={gain}",
                        link.peer_id, link.addr, flags
                    );
                    if let Some(pin) = &link.pin {
                        let prefix: String = pin.chars().take(12).collect();
                        print!(" pin={prefix}...");
                    }
                    if let Some(target) = &link.system_audio_target {
                        print!(" sys-target={target:?}");
                    }
                    if let Some(mic) = &link.mic_device {
                        print!(" mic-dev={mic:?}");
                    }
                    if let Some(out) = &link.out_device {
                        print!(" out-dev={out:?}");
                    }
                    println!();
                }
            }
            Ok(())
        }
        Command::Discover { peer, json } => {
            let manifest = discover_local_manifest(peer.as_deref()).map_err(|e| e.to_string())?;
            if json {
                let text = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
                println!("{text}");
            } else {
                println!(
                    "Peer: {} ({:?}, host={})",
                    manifest.peer_id, manifest.os, manifest.hostname
                );
                println!("Endpoints ({}):", manifest.endpoints.len());
                for ep in &manifest.endpoints {
                    let def = if ep.is_default { " [default]" } else { "" };
                    let fmt = ep.audio_format.map_or_else(String::new, |f| {
                        format!(
                            " ({} Hz, {} ch, {:?})",
                            f.sample_rate_hz, f.channels, f.codec
                        )
                    });
                    println!(
                        "  - {:?}/{:?} {}{}{}",
                        ep.kind, ep.direction, ep.label, fmt, def
                    );
                }
                if !manifest.bluetooth_devices.is_empty() {
                    println!("Bluetooth devices ({}):", manifest.bluetooth_devices.len());
                    for bt in &manifest.bluetooth_devices {
                        let state = if bt.connected { "connected" } else { "paired" };
                        println!("  - {} ({}) [{}]", bt.name, bt.mac_address, state);
                    }
                }
            }
            Ok(())
        }
        Command::Serve { bind, audio } => run_serve(bind, audio.into()).await,
        Command::Patch { connect, audio } => run_patch(connect, audio.into()).await,
        Command::Bench {
            json,
            duration_ms,
            peer,
            pin,
            samples,
            burst,
            perfetto_out,
        } => {
            if let Some(peer_addr) = peer {
                bench_live::run_live_peer_bench(
                    json,
                    peer_addr,
                    pin,
                    samples,
                    burst,
                    perfetto_out.as_deref(),
                )
                .await
            } else if pin.is_some() {
                Err("--pin requires --peer <ADDR>".to_owned())
            } else {
                bench::run_bench(json, duration_ms, perfetto_out.as_deref()).await
            }
        }
        Command::CaptureWav {
            out,
            duration_ms,
            device,
            system_audio,
            json,
        } => {
            run_capture_wav(CaptureWavConfig {
                out,
                duration_ms,
                device,
                system_audio,
                json,
            })
            .await
        }
        Command::Sim { json } => run_desk_sim(json),
        Command::BtPlan {
            from,
            from_os,
            to,
            to_os,
            mac,
            a2dp_only,
        } => {
            let from_peer = PeerId::new(from).map_err(|e| e.to_string())?;
            let to_peer = PeerId::new(to).map_err(|e| e.to_string())?;
            let plan = plan_bluetooth_swap(
                &from_peer,
                parse_os(&from_os)?,
                &to_peer,
                parse_os(&to_os)?,
                &mac,
                a2dp_only,
            );
            println!(
                "{}",
                serde_json::to_string_pretty(&plan).map_err(|e| e.to_string())?
            );
            Ok(())
        }
    }
}

fn current_os_kind() -> OsKind {
    if cfg!(target_os = "linux") {
        OsKind::Linux
    } else if cfg!(target_os = "macos") {
        OsKind::MacOs
    } else if cfg!(target_os = "android") {
        OsKind::Android
    } else {
        OsKind::Sandbox
    }
}

fn build_connect_link_spec(
    peer_id: PeerId,
    addr: String,
    audio: LiveAudioArgs,
    bidirectional: bool,
    os: OsKind,
) -> PeerLinkSpec {
    PeerLinkSpec {
        peer_id,
        addr,
        pin: audio.pin,
        capture_system_audio: audio.capture_system_audio || bidirectional,
        system_audio_target: audio.system_audio_target,
        send_mic: audio.send_mic || bidirectional,
        mic_device: audio.mic_device,
        play_remote_audio: audio.play_remote_audio || bidirectional,
        out_device: audio.out_device,
        virtual_mic: audio.virtual_mic || (bidirectional && os == OsKind::Linux),
        virtual_headphones: audio.virtual_headphones,
        reported_latency_ms: audio.reported_latency_ms,
        gain_tenths_db: audio.gain_tenths_db,
        dtx: audio.dtx,
        fec: audio.fec,
        adaptive: audio.adaptive,
        codec: Some(audio.codec.into()),
    }
}

fn format_peer_status_line(p: &io_fabric_protocol::PeerLinkSnapshot) -> String {
    let out_lat = if p.remote_output_latency_ms > 0 {
        format!(" out_lat={}ms", p.remote_output_latency_ms)
    } else {
        String::new()
    };
    format!(
        "    - {} ({}) {:?} rtt={:?}ms{out_lat} profile={} fec={} tx={} rx={} reord={} fec_rec={} plc={} dtx_sup={}",
        p.peer_id,
        p.remote_addr,
        p.state,
        p.rtt_ms,
        p.active_profile,
        p.fec_enabled,
        p.tx_packets,
        p.rx_packets,
        p.reordered_recovered,
        p.fec_recovered,
        p.plc_concealed,
        p.dtx_suppressed_frames,
    )
}

fn format_link_flags(link: &PeerLinkSpec) -> String {
    let mut flags = Vec::new();
    if link.capture_system_audio {
        flags.push("sys-audio");
    }
    if link.send_mic {
        flags.push("mic");
    }
    if link.play_remote_audio {
        flags.push("play");
    }
    if link.virtual_mic {
        flags.push("vmic");
    }
    if link.virtual_headphones {
        flags.push("vheadphones");
    }
    if flags.is_empty() {
        "none".to_owned()
    } else {
        flags.join(",")
    }
}

fn format_gain_db(gain_tenths_db: i16) -> String {
    let sign = if gain_tenths_db < 0 { "-" } else { "" };
    let abs = gain_tenths_db.unsigned_abs();
    format!("{sign}{}.{} dB", abs / 10, abs % 10)
}

fn resolve_client(socket: Option<PathBuf>) -> Result<UnixFabricClient, String> {
    match socket {
        Some(path) => Ok(UnixFabricClient::new(path)),
        None => UnixFabricClient::default_user()
            .ok_or_else(|| "cannot resolve default io-fabric socket path".to_owned()),
    }
}

fn parse_os(raw: &str) -> Result<OsKind, String> {
    match raw.to_ascii_lowercase().as_str() {
        "linux" => Ok(OsKind::Linux),
        "mac" | "macos" => Ok(OsKind::MacOs),
        "ipad" | "ipados" => Ok(OsKind::IPadOs),
        "ios" => Ok(OsKind::IOs),
        "android" => Ok(OsKind::Android),
        "bridge" | "usb" => Ok(OsKind::UsbBridge),
        "sandbox" => Ok(OsKind::Sandbox),
        other => Err(format!("unknown OS kind: {other}")),
    }
}

fn run_desk_sim(json: bool) -> Result<(), String> {
    let mac = PeerId::new("mac").map_err(|e| e.to_string())?;
    let linux = PeerId::new("actuallymaybe-linux").map_err(|e| e.to_string())?;
    let ipad = PeerId::new("ipad").map_err(|e| e.to_string())?;
    let bt_mac = "AA:BB:CC:DD:EE:01".to_owned();

    let mut arbiter = LeaseArbiter::new(mac.clone());
    arbiter.register_manifest(CapabilityManifest {
        peer_id: mac.clone(),
        hostname: "mac".to_owned(),
        os: OsKind::MacOs,
        endpoints: vec![
            EndpointDescriptor {
                id: EndpointId::new("freebuds-7i-out").map_err(|e| e.to_string())?,
                label: "HUAWEI FreeBuds 7i (A2DP)".to_owned(),
                kind: EndpointKind::AudioOut,
                direction: EndpointDirection::Sink,
                supports_virtual_injection: false,
                audio_format: Some(AudioFormat {
                    sample_rate_hz: 44_100,
                    channels: 2,
                    codec: AudioCodec::Opus10ms,
                }),
                bluetooth_mac: Some(bt_mac.clone()),
                tags: vec!["headset".to_owned()],
                is_default: true,
            },
            EndpointDescriptor {
                id: EndpointId::new("macbook-pro-mic").map_err(|e| e.to_string())?,
                label: "MacBook Pro Microphone (48 kHz)".to_owned(),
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
        bluetooth_devices: vec![BluetoothDeviceInfo {
            mac_address: bt_mac.clone(),
            name: "HUAWEI FreeBuds 7i".to_owned(),
            connected: true,
            multipoint: true,
            supports_a2dp: true,
            supports_hfp: true,
        }],
    });
    arbiter.register_manifest(CapabilityManifest {
        peer_id: linux.clone(),
        hostname: "actuallymaybe-linux".to_owned(),
        os: OsKind::Linux,
        endpoints: vec![
            virtual_endpoint(
                "pipewire-monitor",
                "PipeWire System Monitor",
                EndpointKind::AudioOut,
                EndpointDirection::Source,
            )
            .map_err(|e| e.to_string())?,
            virtual_endpoint(
                "io-fabric-virtual-mic",
                "IO Fabric Virtual Mic (Hex/Browser)",
                EndpointKind::AudioIn,
                EndpointDirection::Sink,
            )
            .map_err(|e| e.to_string())?,
        ],
        bluetooth_devices: vec![],
    });
    arbiter.register_manifest(CapabilityManifest {
        peer_id: ipad.clone(),
        hostname: "ipad".to_owned(),
        os: OsKind::IPadOs,
        endpoints: vec![EndpointDescriptor {
            id: EndpointId::new("ipad-audio-out").map_err(|e| e.to_string())?,
            label: "iPad Native Playback".to_owned(),
            kind: EndpointKind::AudioOut,
            direction: EndpointDirection::Sink,
            supports_virtual_injection: false,
            audio_format: None,
            bluetooth_mac: None,
            tags: Vec::new(),
            is_default: true,
        }],
        bluetooth_devices: vec![BluetoothDeviceInfo {
            mac_address: bt_mac,
            name: "HUAWEI FreeBuds 7i".to_owned(),
            connected: false,
            multipoint: true,
            supports_a2dp: true,
            supports_hfp: true,
        }],
    });

    arbiter
        .link_peers(linux.clone(), SpatialEdge::Right, mac.clone())
        .map_err(|e| e.to_string())?;
    arbiter
        .link_peers(mac.clone(), SpatialEdge::Right, ipad.clone())
        .map_err(|e| e.to_string())?;

    arbiter.set_rule(RouteRule {
        rule_id: "headphones".to_owned(),
        selector: EndpointSelector::exact(
            mac.clone(),
            EndpointId::new("freebuds-7i-out").map_err(|e| e.to_string())?,
        ),
        policy: RoutingPolicy::MixAll {
            duck_unfocused_tenths_db: -60,
        },
    });
    arbiter.set_rule(RouteRule {
        rule_id: "microphone".to_owned(),
        selector: EndpointSelector::exact(
            mac.clone(),
            EndpointId::new("macbook-pro-mic").map_err(|e| e.to_string())?,
        ),
        policy: RoutingPolicy::FollowFocusUnlessBusy,
    });

    let s1_mac = arbiter.evaluate_desk(1_000);
    let _ = arbiter.move_focus_edge(SpatialEdge::Left);
    let s2_linux = arbiter.evaluate_desk(2_000);

    arbiter.set_endpoint_busy(
        &mac,
        &EndpointId::new("macbook-pro-mic").map_err(|e| e.to_string())?,
        true,
    );
    let s3_call_pinned = arbiter.evaluate_desk(3_000);

    arbiter.set_endpoint_busy(
        &mac,
        &EndpointId::new("macbook-pro-mic").map_err(|e| e.to_string())?,
        false,
    );
    arbiter.set_rule_policy(
        "headphones",
        RoutingPolicy::Pinned {
            targets: vec![ipad.clone()],
        },
    );
    let s4_asymmetric_ipad = arbiter.evaluate_desk(4_000);

    arbiter.report_mic_signal(MicSignalReport {
        peer_id: mac.clone(),
        endpoint_id: EndpointId::new("macbook-pro-mic").map_err(|e| e.to_string())?,
        vad_active: true,
        snr_tenths_db: 265,
        latency_ms: 2,
        observed_at_ms: 4_100,
    });
    let (lease, _) = arbiter
        .grant_lease(
            LeaseSpec {
                source_peer: mac,
                source_endpoint: EndpointId::new("macbook-pro-mic").map_err(|e| e.to_string())?,
                sink_peer: linux,
                sink_endpoint: EndpointId::new("io-fabric-virtual-mic")
                    .map_err(|e| e.to_string())?,
                kind: EndpointKind::AudioIn,
                ttl_ms: 60_000,
                privacy: MediaPrivacyMode::SemanticOnly,
                max_redelegation: 0,
                egress: EgressScope::LocalMeshOnly,
            },
            4_200,
        )
        .map_err(|e| e.to_string())?;
    let expired = arbiter.tick(65_000);

    if json {
        let out = serde_json::json!({
            "step_1_mac_baseline": s1_mac,
            "step_2_drag_left_linux": s2_linux,
            "step_3_mac_call_autopinned": s3_call_pinned,
            "step_4_asymmetric_ipad_bt_swap": s4_asymmetric_ipad,
            "step_5_semantic_lease_reaped": {
                "lease_id": lease.id,
                "reaped_actions": expired,
            }
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
        );
    } else {
        println!("=== IO Fabric 3-Device Desk Simulation ===");
        println!(
            "Topology: [actuallymaybe-linux] <--edge--> [mac (FreeBuds 7i + MBP Mic)] <--edge--> [ipad]"
        );
        println!();
        println!(
            "1. Focus on mac:       focused={}, actions={}",
            s1_mac.focused_peer,
            s1_mac.actions.len()
        );
        println!(
            "2. Drag left to linux: focused={}, pinned_rules={:?}",
            s2_linux.focused_peer, s2_linux.pinned_rules
        );
        println!(
            "3. Call starts on mac: focused={}, pinned_rules={:?} (auto-pinned!)",
            s3_call_pinned.focused_peer, s3_call_pinned.pinned_rules
        );
        println!("4. Asymmetric iPad audio + Linux mic:");
        for d in &s4_asymmetric_ipad.handoff_decisions {
            println!(
                "   - target={} -> {:?} ({})",
                d.target_peer, d.tier, d.reason
            );
        }
        println!(
            "5. SemanticOnly lease {} auto-reaped at t=65s: {} action(s)",
            lease.id,
            expired.len()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_focus_command() {
        let cli = Cli::try_parse_from(["io-fabric", "focus", "mac"]).expect("parse focus");
        match cli.command {
            Command::Focus { peer, socket } => {
                assert_eq!(peer, "mac");
                assert!(socket.is_none());
            }
            other => panic!("expected Command::Focus, got {other:?}"),
        }
    }

    #[test]
    fn cli_parses_duck_command_with_negative_gain() {
        let cli = Cli::try_parse_from(["io-fabric", "duck", "mac", "-60"]).expect("parse duck");
        match cli.command {
            Command::Duck {
                peer,
                tenths_db,
                socket,
            } => {
                assert_eq!(peer, "mac");
                assert_eq!(tenths_db, -60);
                assert!(socket.is_none());
            }
            other => panic!("expected Command::Duck, got {other:?}"),
        }
    }

    #[test]
    fn cli_parses_daemon_unfocused_duck_default_and_negative_override() {
        let default_cli = Cli::try_parse_from(["io-fabric", "daemon"]).expect("parse daemon");
        match default_cli.command {
            Command::Daemon {
                unfocused_duck_tenths_db,
                ..
            } => assert_eq!(unfocused_duck_tenths_db, -60),
            other => panic!("expected Command::Daemon, got {other:?}"),
        }

        let override_cli =
            Cli::try_parse_from(["io-fabric", "daemon", "--unfocused-duck-tenths-db", "-90"])
                .expect("parse daemon override");
        match override_cli.command {
            Command::Daemon {
                unfocused_duck_tenths_db,
                ..
            } => assert_eq!(unfocused_duck_tenths_db, -90),
            other => panic!("expected Command::Daemon, got {other:?}"),
        }
    }

    #[test]
    fn cli_connect_bidirectional_preset_resolves_per_os() {
        let parse_connect = |args: &[&str]| {
            let cli = Cli::try_parse_from(args).expect("parse connect");
            match cli.command {
                Command::Connect {
                    peer,
                    addr,
                    bidirectional,
                    audio,
                    ..
                } => (peer, addr, bidirectional, audio),
                other => panic!("expected Command::Connect, got {other:?}"),
            }
        };

        let (peer, addr, bidirectional, audio) = parse_connect(&[
            "io-fabric",
            "connect",
            "--peer",
            "mac",
            "--addr",
            "10.0.0.2:45454",
            "--bidirectional",
            "--gain-tenths-db",
            "-60",
        ]);
        assert!(bidirectional);
        assert_eq!(audio.gain_tenths_db, -60);
        let linux_spec = build_connect_link_spec(
            PeerId::new(peer.clone()).expect("peer id"),
            addr.clone(),
            audio,
            bidirectional,
            OsKind::Linux,
        );
        assert!(linux_spec.capture_system_audio);
        assert!(linux_spec.play_remote_audio);
        assert!(linux_spec.send_mic);
        assert!(linux_spec.virtual_mic);
        assert_eq!(linux_spec.gain_tenths_db, -60);

        let (peer, addr, bidirectional, audio) = parse_connect(&[
            "io-fabric",
            "connect",
            "--peer",
            "linux",
            "--addr",
            "10.0.0.1:45454",
            "--bidirectional",
        ]);
        let mac_spec = build_connect_link_spec(
            PeerId::new(peer).expect("peer id"),
            addr,
            audio,
            bidirectional,
            OsKind::MacOs,
        );
        assert!(mac_spec.capture_system_audio);
        assert!(mac_spec.play_remote_audio);
        assert!(mac_spec.send_mic);
        assert!(!mac_spec.virtual_mic);

        let (peer, addr, bidirectional, audio) = parse_connect(&[
            "io-fabric",
            "connect",
            "--peer",
            "linux",
            "--addr",
            "10.0.0.1:45454",
            "--bidirectional",
            "--virtual-mic",
        ]);
        let mac_explicit_vmic = build_connect_link_spec(
            PeerId::new(peer).expect("peer id"),
            addr,
            audio,
            bidirectional,
            OsKind::MacOs,
        );
        assert!(mac_explicit_vmic.capture_system_audio);
        assert!(mac_explicit_vmic.play_remote_audio);
        assert!(mac_explicit_vmic.send_mic);
        assert!(mac_explicit_vmic.virtual_mic);
    }

    #[test]
    fn cli_adaptive_flag_defaults_true_and_accepts_false_across_subcommands() {
        let extract_adaptive = |args: &[&str]| -> bool {
            let cli = Cli::try_parse_from(args).expect("parse cli");
            match cli.command {
                Command::Serve { audio, .. }
                | Command::Patch { audio, .. }
                | Command::Connect { audio, .. } => audio.adaptive,
                other => panic!("expected Serve/Patch/Connect, got {other:?}"),
            }
        };

        assert!(extract_adaptive(&["io-fabric", "serve"]));
        assert!(!extract_adaptive(&[
            "io-fabric",
            "serve",
            "--adaptive=false"
        ]));

        assert!(extract_adaptive(&[
            "io-fabric",
            "patch",
            "--connect",
            "127.0.0.1:45454"
        ]));
        assert!(!extract_adaptive(&[
            "io-fabric",
            "patch",
            "--connect",
            "127.0.0.1:45454",
            "--adaptive=false"
        ]));

        assert!(extract_adaptive(&[
            "io-fabric",
            "connect",
            "--peer",
            "mac",
            "--addr",
            "10.0.0.2:45454"
        ]));
        assert!(!extract_adaptive(&[
            "io-fabric",
            "connect",
            "--peer",
            "mac",
            "--addr",
            "10.0.0.2:45454",
            "--adaptive=false"
        ]));

        let cli = Cli::try_parse_from([
            "io-fabric",
            "connect",
            "--peer",
            "mac",
            "--addr",
            "10.0.0.2:45454",
            "--fec",
            "--adaptive=false",
        ])
        .expect("parse connect fec/adaptive");
        match cli.command {
            Command::Connect {
                peer,
                addr,
                bidirectional,
                audio,
                ..
            } => {
                let spec = build_connect_link_spec(
                    PeerId::new(peer).expect("peer id"),
                    addr,
                    audio,
                    bidirectional,
                    OsKind::Linux,
                );
                assert!(spec.fec);
                assert!(!spec.adaptive);
            }
            other => panic!("expected Command::Connect, got {other:?}"),
        }
    }

    #[test]
    fn cli_parses_virtual_headphones_and_reported_latency_ms() {
        let default_daemon = Cli::try_parse_from(["io-fabric", "daemon"]).expect("parse daemon");
        match default_daemon.command {
            Command::Daemon {
                virtual_headphones,
                reported_latency_ms,
                ..
            } => {
                assert!(!virtual_headphones);
                assert_eq!(reported_latency_ms, 240);
            }
            other => panic!("expected Command::Daemon, got {other:?}"),
        }

        let vh_daemon = Cli::try_parse_from([
            "io-fabric",
            "daemon",
            "--virtual-headphones",
            "--reported-latency-ms",
            "180",
            "--reported-latency-offset-ms",
            "120",
        ])
        .expect("parse daemon virtual headphones");
        match vh_daemon.command {
            Command::Daemon {
                virtual_headphones,
                reported_latency_ms,
                reported_latency_offset_ms,
                ..
            } => {
                assert!(virtual_headphones);
                assert_eq!(reported_latency_ms, 180);
                assert_eq!(reported_latency_offset_ms, 120);
            }
            other => panic!("expected Command::Daemon, got {other:?}"),
        }

        let connect_cli = Cli::try_parse_from([
            "io-fabric",
            "connect",
            "--peer",
            "mac",
            "--addr",
            "10.0.0.2:45454",
            "--virtual-headphones",
            "--reported-latency-ms",
            "215",
        ])
        .expect("parse connect virtual headphones");
        match connect_cli.command {
            Command::Connect {
                peer,
                addr,
                bidirectional,
                audio,
                ..
            } => {
                let spec = build_connect_link_spec(
                    PeerId::new(peer).expect("peer id"),
                    addr,
                    audio,
                    bidirectional,
                    OsKind::Linux,
                );
                assert!(spec.virtual_headphones);
                assert_eq!(spec.reported_latency_ms, 215);
                assert_eq!(format_link_flags(&spec), "vheadphones");
            }
            other => panic!("expected Command::Connect, got {other:?}"),
        }

        let serve_cli = Cli::try_parse_from([
            "io-fabric",
            "serve",
            "--virtual-headphones",
            "--reported-latency-ms",
            "195",
            "--reported-latency-offset-ms",
            "-15",
        ])
        .expect("parse serve virtual headphones");
        match serve_cli.command {
            Command::Serve { audio, .. } => {
                let cfg: LivePatchConfig = audio.into();
                assert!(cfg.virtual_headphones);
                assert_eq!(cfg.reported_latency_ms, 195);
                assert_eq!(cfg.reported_latency_offset_ms, -15);
            }
            other => panic!("expected Command::Serve, got {other:?}"),
        }
    }

    #[test]
    fn cli_parses_live_bench_command() {
        let hex_pin = "ab".repeat(32);
        let cli = Cli::try_parse_from([
            "io-fabric",
            "bench",
            "--peer",
            "127.0.0.1:45454",
            "--pin",
            &hex_pin,
            "--samples",
            "100",
            "--burst",
            "100",
            "--json",
            "--perfetto-out",
            "/tmp/live.perfetto.json",
        ])
        .expect("parse live bench");
        match cli.command {
            Command::Bench {
                json,
                peer,
                pin,
                samples,
                burst,
                perfetto_out,
                ..
            } => {
                assert!(json);
                assert_eq!(peer, Some("127.0.0.1:45454".parse().expect("socket addr")));
                assert_eq!(pin.as_deref(), Some(hex_pin.as_str()));
                assert_eq!(samples, 100);
                assert_eq!(burst, 100);
                assert_eq!(perfetto_out, Some(PathBuf::from("/tmp/live.perfetto.json")));
            }
            other => panic!("expected Command::Bench, got {other:?}"),
        }

        let local_cli = Cli::try_parse_from([
            "io-fabric",
            "bench",
            "--duration-ms",
            "250",
            "--perfetto-out",
            "/tmp/local.perfetto.json",
        ])
        .expect("parse local bench perfetto-out");
        match local_cli.command {
            Command::Bench {
                duration_ms,
                peer,
                perfetto_out,
                ..
            } => {
                assert_eq!(duration_ms, 250);
                assert!(peer.is_none());
                assert_eq!(
                    perfetto_out,
                    Some(PathBuf::from("/tmp/local.perfetto.json"))
                );
            }
            other => panic!("expected Command::Bench, got {other:?}"),
        }
    }

    #[test]
    fn format_peer_status_line_omits_zero_and_shows_nonzero_out_lat() {
        let mut snap = io_fabric_protocol::PeerLinkSnapshot {
            peer_id: PeerId::new("mac").expect("valid peer"),
            remote_addr: "192.168.0.12:45454".to_owned(),
            fingerprint: None,
            state: io_fabric_protocol::PeerLinkState::Connected,
            rtt_ms: Some(6),
            tx_packets: 100,
            rx_packets: 99,
            audio_queued_frames: 480,
            audio_underruns: 0,
            audio_overruns: 0,
            audio_deadman: 0,
            mic_queued_frames: 0,
            mic_underruns: 0,
            mic_deadman: 0,
            gain_tenths_db: 0,
            reordered_recovered: 1,
            fec_recovered: 2,
            plc_concealed: 3,
            dtx_suppressed_frames: 4,
            active_profile: "LAN PCM".to_owned(),
            fec_enabled: false,
            remote_output_latency_ms: 0,
            remote_manifest: None,
        };

        let zero_line = format_peer_status_line(&snap);
        assert!(
            !zero_line.contains("out_lat="),
            "expected out_lat omitted when 0, got: {zero_line}"
        );

        snap.remote_output_latency_ms = 220;
        let nonzero_line = format_peer_status_line(&snap);
        assert!(
            nonzero_line.contains(" rtt=Some(6)ms out_lat=220ms profile=LAN PCM"),
            "expected out_lat=220ms in line, got: {nonzero_line}"
        );
    }

    #[test]
    fn cli_parses_capture_wav_command() {
        let default_cli = Cli::try_parse_from(["io-fabric", "capture-wav", "--out", "/tmp/a.wav"])
            .expect("parse capture-wav defaults");
        match default_cli.command {
            Command::CaptureWav {
                out,
                duration_ms,
                device,
                system_audio,
                json,
            } => {
                assert_eq!(out, PathBuf::from("/tmp/a.wav"));
                assert_eq!(duration_ms, DEFAULT_CAPTURE_DURATION_MS);
                assert!(device.is_none());
                assert!(!system_audio);
                assert!(!json);
            }
            other => panic!("expected Command::CaptureWav, got {other:?}"),
        }

        let full_cli = Cli::try_parse_from([
            "io-fabric",
            "capture-wav",
            "--out",
            "/tmp/sys.wav",
            "--duration-ms",
            "1500",
            "--device",
            "OBSBOT",
            "--system-audio",
            "--json",
        ])
        .expect("parse capture-wav full flags");
        match full_cli.command {
            Command::CaptureWav {
                out,
                duration_ms,
                device,
                system_audio,
                json,
            } => {
                assert_eq!(out, PathBuf::from("/tmp/sys.wav"));
                assert_eq!(duration_ms, 1_500);
                assert_eq!(device.as_deref(), Some("OBSBOT"));
                assert!(system_audio);
                assert!(json);
            }
            other => panic!("expected Command::CaptureWav, got {other:?}"),
        }
    }
}
