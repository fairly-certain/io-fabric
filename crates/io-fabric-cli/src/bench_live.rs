//! Live two-peer `ML-DSA-65` QUIC benchmark probe (`io-fabric bench --peer <ADDR>`).
//!
//! Connects without opening a control stream so a live remote `io-fabric daemon` never
//! registers a `ManagedPeer` or touches audio/mic hardware, then sends only 20-byte `IOA2`
//! DTX silence keepalives to sample smoothed RTT, negotiated MTU, and 5 ms burst pacing.

use crate::perfetto_export::{
    DtxPacketSample, LivePeerBenchTrace, PeerRttSample, SpanTiming, build_live_peer_trace,
    write_trace_json,
};
use bytes::Bytes;
use io_fabric_audio::FEC_MTU_MAX_BYTES;
use io_fabric_transport::{
    AUDIO_FLAG_DTX_SILENCE, AUDIO_FRAME_HEADER_LEN, AudioFrame, FabricIdentity, FileIdentityStore,
    NodeFingerprint, PeerPinPolicy, QuicPeer, WireCodec,
};
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::path::Path;
use std::time::{Duration, Instant};
use tokio::time::MissedTickBehavior;

pub(crate) const DEFAULT_LIVE_SAMPLES: usize = 100;
pub(crate) const DEFAULT_LIVE_BURST: usize = 100;
const MIN_PROBE_COUNT: usize = 1;
const MAX_PROBE_COUNT: usize = 10_000;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const PACING_INTERVAL: Duration = Duration::from_millis(5);
const CLOSE_FLUSH_DELAY: Duration = Duration::from_millis(25);
const DTX_TRACK_ID: u32 = 1;
const DTX_SAMPLE_RATE_HZ: u32 = 48_000;
const DTX_CHANNELS: u8 = 2;

/// Structured report produced by a live two-peer `ML-DSA-65` QUIC probe.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct LivePeerBenchReport {
    pub(crate) peer_addr: String,
    pub(crate) peer_fingerprint: String,
    pub(crate) local_fingerprint: String,
    pub(crate) pinned: bool,
    pub(crate) handshake_ms: f64,
    pub(crate) max_datagram_size: Option<usize>,
    pub(crate) wire_ready_for_audio: bool,
    pub(crate) rtt_samples: usize,
    pub(crate) rtt_min_ms: f64,
    pub(crate) rtt_p50_ms: f64,
    pub(crate) rtt_p95_ms: f64,
    pub(crate) rtt_p99_ms: f64,
    pub(crate) rtt_max_ms: f64,
    pub(crate) dtx_burst_packets_sent: u64,
    pub(crate) dtx_burst_packets_failed: u64,
    pub(crate) dtx_burst_bytes_sent: u64,
    pub(crate) dtx_burst_elapsed_ms: f64,
    pub(crate) dtx_burst_target_interval_ms: f64,
    pub(crate) dtx_burst_mean_interval_ms: f64,
    pub(crate) dtx_burst_max_jitter_ms: f64,
    pub(crate) dtx_burst_send_rate_pps: f64,
}

/// Entry point for `io-fabric bench --peer <ADDR>`.
pub(crate) async fn run_live_peer_bench(
    json: bool,
    peer_addr: SocketAddr,
    pin: Option<String>,
    samples: usize,
    burst: usize,
    perfetto_out: Option<&Path>,
) -> Result<(), String> {
    validate_probe_bounds(samples, burst)?;
    let expected_pin = match pin {
        Some(hex) => Some(
            NodeFingerprint::from_hex(&hex)
                .map_err(|e| format!("invalid --pin fingerprint: {e}"))?,
        ),
        None => None,
    };

    let identity = FileIdentityStore::default_user()
        .map_err(|e| format!("failed to resolve local identity store: {e}"))?
        .load_or_generate()
        .map_err(|e| format!("failed to load local ML-DSA-65 identity: {e}"))?;

    let (report, trace) = run_live_peer_probe_with_trace(
        peer_addr,
        expected_pin,
        identity,
        samples,
        burst,
        perfetto_out.is_some(),
    )
    .await?;

    if let (Some(path), Some(trace)) = (perfetto_out, trace.as_ref()) {
        let trace_file = build_live_peer_trace(trace);
        write_trace_json(path, &trace_file)?;
    }

    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report)
                .map_err(|e| format!("failed to serialize live bench report: {e}"))?
        );
    } else {
        print_human_report(&report);
    }

    Ok(())
}

/// Execute a live two-peer QUIC probe using an explicit local `ML-DSA-65` identity.
#[cfg(test)]
pub(crate) async fn run_live_peer_probe_with_identity(
    peer_addr: SocketAddr,
    expected_pin: Option<NodeFingerprint>,
    identity: FabricIdentity,
    samples: usize,
    burst: usize,
) -> Result<LivePeerBenchReport, String> {
    let (report, _) =
        run_live_peer_probe_with_trace(peer_addr, expected_pin, identity, samples, burst, false)
            .await?;
    Ok(report)
}

fn elapsed_us_since(origin: Instant, now: Instant) -> f64 {
    now.saturating_duration_since(origin).as_secs_f64() * 1_000_000.0
}

/// Execute a live two-peer QUIC probe, optionally capturing timeline samples for Perfetto export.
pub(crate) async fn run_live_peer_probe_with_trace(
    peer_addr: SocketAddr,
    expected_pin: Option<NodeFingerprint>,
    identity: FabricIdentity,
    samples: usize,
    burst: usize,
    capture_trace: bool,
) -> Result<(LivePeerBenchReport, Option<LivePeerBenchTrace>), String> {
    validate_probe_bounds(samples, burst)?;
    let origin = capture_trace.then(Instant::now);

    let local_fingerprint = identity.fingerprint().to_hex();
    let bind_addr = if peer_addr.is_ipv4() {
        SocketAddr::from(([0, 0, 0, 0], 0))
    } else {
        SocketAddr::from(([0u16; 8], 0))
    };

    let peer = QuicPeer::bind_with_identity(bind_addr, identity, PeerPinPolicy::AnyMlDsa65Rpk)
        .map_err(|e| format!("failed to bind QUIC probe socket on {bind_addr}: {e}"))?;

    let hs_start = Instant::now();
    let conn =
        match tokio::time::timeout(CONNECT_TIMEOUT, peer.connect(peer_addr, expected_pin)).await {
            Ok(Ok(conn)) => conn,
            Ok(Err(e)) => {
                peer.close();
                return Err(format!("failed to connect to {peer_addr}: {e}"));
            }
            Err(_) => {
                peer.close();
                return Err(format!(
                    "timed out connecting to {peer_addr} after {} s",
                    CONNECT_TIMEOUT.as_secs()
                ));
            }
        };
    let hs_end = Instant::now();
    let handshake_ms = hs_end.duration_since(hs_start).as_secs_f64() * 1_000.0;
    let handshake_span = origin.map(|orig| SpanTiming {
        start_us: elapsed_us_since(orig, hs_start),
        dur_us: elapsed_us_since(hs_start, hs_end),
    });
    let peer_fingerprint = conn.peer_fingerprint().to_hex();

    // Do NOT open a control stream: remote `io-fabric daemon` stays parked in
    // `accept_control_stream()`, never creates a `ManagedPeer`, and never touches audio hardware.
    let mut seq = 0u32;

    // Phase 1: RTT sampling using 20-byte IOA2 DTX silence keepalives paced at 5 ms.
    let mut rtts_ms = Vec::with_capacity(samples);
    let mut rtt_trace_samples = if origin.is_some() {
        Vec::with_capacity(samples)
    } else {
        Vec::new()
    };
    let rtt_start = origin.map(|_| Instant::now());
    for idx in 0..samples {
        let frame = dtx_silence_frame(seq);
        seq = seq.wrapping_add(1);
        if let Err(e) = conn.send_audio_frame(&frame) {
            conn.close(b"bench_error");
            tokio::time::sleep(CLOSE_FLUSH_DELAY).await;
            peer.close();
            return Err(format!("RTT probe send failed at sample {idx}: {e}"));
        }
        tokio::time::sleep(PACING_INTERVAL).await;
        let sample_ms = conn.rtt().as_secs_f64() * 1_000.0;
        rtts_ms.push(sample_ms);
        if let Some(orig) = origin {
            rtt_trace_samples.push(PeerRttSample {
                ts_us: elapsed_us_since(orig, Instant::now()),
                rtt_ms: sample_ms,
            });
        }
    }
    let rtt_probe_span = origin.zip(rtt_start).map(|(orig, s)| SpanTiming {
        start_us: elapsed_us_since(orig, s),
        dur_us: elapsed_us_since(s, Instant::now()),
    });

    rtts_ms.sort_by(f64::total_cmp);
    let rtt_min_ms = rtts_ms.first().copied().unwrap_or(0.0);
    let rtt_p50_ms = percentile_sorted(&rtts_ms, 0.50);
    let rtt_p95_ms = percentile_sorted(&rtts_ms, 0.95);
    let rtt_p99_ms = percentile_sorted(&rtts_ms, 0.99);
    let rtt_max_ms = rtts_ms.last().copied().unwrap_or(0.0);

    // Read negotiated RFC 9221 datagram ceiling after RTT sampling so PMTUD has time to settle.
    let max_datagram_size = conn.max_datagram_size();
    let wire_ready_for_audio = max_datagram_size.is_some_and(|m| m >= FEC_MTU_MAX_BYTES);

    // Phase 2: 5 ms paced IOA2 DTX silence burst.
    let target_interval_ms = PACING_INTERVAL.as_secs_f64() * 1_000.0;
    let mut ticker = tokio::time::interval(PACING_INTERVAL);
    ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);

    let burst_start = Instant::now();
    let mut prev_send: Option<Instant> = None;
    let mut interval_sum_ms = 0.0_f64;
    let mut interval_count = 0usize;
    let mut max_jitter_ms = 0.0_f64;
    let mut packets_sent = 0u64;
    let mut packets_failed = 0u64;
    let mut dtx_packets = if origin.is_some() {
        Vec::with_capacity(burst)
    } else {
        Vec::new()
    };

    for _ in 0..burst {
        ticker.tick().await;
        let now = Instant::now();
        if let Some(prev) = prev_send {
            let dt_ms = now.duration_since(prev).as_secs_f64() * 1_000.0;
            interval_sum_ms += dt_ms;
            interval_count += 1;
            let jitter_ms = (dt_ms - target_interval_ms).abs();
            if jitter_ms > max_jitter_ms {
                max_jitter_ms = jitter_ms;
            }
            if let Some(orig) = origin {
                dtx_packets.push(DtxPacketSample {
                    ts_us: elapsed_us_since(orig, now),
                    interval_ms: dt_ms,
                    jitter_ms,
                });
            }
        }
        prev_send = Some(now);

        let frame = dtx_silence_frame(seq);
        seq = seq.wrapping_add(1);
        match conn.send_audio_frame(&frame) {
            Ok(()) => packets_sent += 1,
            Err(_) => packets_failed += 1,
        }
    }

    let burst_end = Instant::now();
    let dtx_burst_elapsed_ms = burst_end.duration_since(burst_start).as_secs_f64() * 1_000.0;
    let dtx_burst_mean_interval_ms = if interval_count > 0 {
        interval_sum_ms / interval_count as f64
    } else {
        0.0
    };
    let dtx_burst_bytes_sent = packets_sent * AUDIO_FRAME_HEADER_LEN as u64;
    let dtx_burst_send_rate_pps = if dtx_burst_elapsed_ms > 0.0 {
        packets_sent as f64 / (dtx_burst_elapsed_ms / 1_000.0)
    } else {
        0.0
    };

    // Clean teardown: give Quinn a brief window to flush CONNECTION_CLOSE.
    conn.close(b"bench_complete");
    tokio::time::sleep(CLOSE_FLUSH_DELAY).await;
    peer.close();

    let trace = origin.zip(handshake_span).zip(rtt_probe_span).map(
        |((orig, handshake), rtt_probe_span)| LivePeerBenchTrace {
            peer_addr: peer_addr.to_string(),
            pinned: expected_pin.is_some(),
            handshake,
            handshake_ms,
            rtt_probe_span,
            rtt_samples: rtt_trace_samples,
            dtx_burst_span: SpanTiming {
                start_us: elapsed_us_since(orig, burst_start),
                dur_us: elapsed_us_since(burst_start, burst_end),
            },
            dtx_burst_packets_sent: packets_sent,
            dtx_burst_packets_failed: packets_failed,
            dtx_burst_bytes_sent,
            dtx_packets,
        },
    );

    Ok((
        LivePeerBenchReport {
            peer_addr: peer_addr.to_string(),
            peer_fingerprint,
            local_fingerprint,
            pinned: expected_pin.is_some(),
            handshake_ms,
            max_datagram_size,
            wire_ready_for_audio,
            rtt_samples: rtts_ms.len(),
            rtt_min_ms,
            rtt_p50_ms,
            rtt_p95_ms,
            rtt_p99_ms,
            rtt_max_ms,
            dtx_burst_packets_sent: packets_sent,
            dtx_burst_packets_failed: packets_failed,
            dtx_burst_bytes_sent,
            dtx_burst_elapsed_ms,
            dtx_burst_target_interval_ms: target_interval_ms,
            dtx_burst_mean_interval_ms,
            dtx_burst_max_jitter_ms: max_jitter_ms,
            dtx_burst_send_rate_pps,
        },
        trace,
    ))
}

fn validate_probe_bounds(samples: usize, burst: usize) -> Result<(), String> {
    if !(MIN_PROBE_COUNT..=MAX_PROBE_COUNT).contains(&samples) {
        return Err(format!(
            "--samples must be between {MIN_PROBE_COUNT} and {MAX_PROBE_COUNT} (got {samples})"
        ));
    }
    if !(MIN_PROBE_COUNT..=MAX_PROBE_COUNT).contains(&burst) {
        return Err(format!(
            "--burst must be between {MIN_PROBE_COUNT} and {MAX_PROBE_COUNT} (got {burst})"
        ));
    }
    Ok(())
}

fn dtx_silence_frame(seq: u32) -> AudioFrame {
    AudioFrame {
        track_id: DTX_TRACK_ID,
        seq,
        sample_rate_hz: DTX_SAMPLE_RATE_HZ,
        channels: DTX_CHANNELS,
        codec: WireCodec::PcmS16Le,
        flags: AUDIO_FLAG_DTX_SILENCE,
        payload: Bytes::new(),
    }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn print_human_report(report: &LivePeerBenchReport) {
    let max_dgram = report
        .max_datagram_size
        .map_or_else(|| "disabled".to_owned(), |n| format!("{n} B"));
    let ready = if report.wire_ready_for_audio {
        "yes"
    } else {
        "no"
    };

    println!("=== IO Fabric Live Peer QUIC Probe ===");
    println!("  Peer address:      {}", report.peer_addr);
    println!("  Peer fingerprint:  {}", report.peer_fingerprint);
    println!("  Local fingerprint: {}", report.local_fingerprint);
    println!(
        "  Pin verified:      {}",
        if report.pinned { "yes" } else { "no" }
    );
    println!("  Handshake:         {:.3} ms", report.handshake_ms);
    println!("  Max datagram size: {max_dgram} (audio-ready >= {FEC_MTU_MAX_BYTES} B: {ready})");
    println!();
    println!(
        "RTT (smoothed QUIC RTT across {} DTX keepalives):",
        report.rtt_samples
    );
    println!(
        "  {:<8} {:<8} {:<8} {:<8} {:<8}",
        "min", "p50", "p95", "p99", "max"
    );
    println!(
        "  {:<8.3} {:<8.3} {:<8.3} {:<8.3} {:<8.3} ms",
        report.rtt_min_ms,
        report.rtt_p50_ms,
        report.rtt_p95_ms,
        report.rtt_p99_ms,
        report.rtt_max_ms
    );
    println!();
    println!(
        "IOA2 DTX Silence Burst ({:.1} ms target pacing):",
        report.dtx_burst_target_interval_ms
    );
    println!(
        "  Packets sent/fail: {}/{}",
        report.dtx_burst_packets_sent, report.dtx_burst_packets_failed
    );
    println!("  Bytes sent:        {} B", report.dtx_burst_bytes_sent);
    println!("  Elapsed:           {:.3} ms", report.dtx_burst_elapsed_ms);
    println!(
        "  Mean interval:     {:.3} ms",
        report.dtx_burst_mean_interval_ms
    );
    println!(
        "  Max pacing jitter: {:.3} ms",
        report.dtx_burst_max_jitter_ms
    );
    println!(
        "  Send rate:         {:.1} pps",
        report.dtx_burst_send_rate_pps
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn live_probe_loopback_against_local_quic_peer() {
        let client_identity = FabricIdentity::generate().expect("generate client identity");
        let client_fp = client_identity.fingerprint();
        let server = QuicPeer::bind(
            "127.0.0.1:0".parse().expect("parse loopback addr"),
            PeerPinPolicy::Pinned(client_fp),
        )
        .expect("bind server peer");
        let server_addr = server.local_addr().expect("server local addr");
        let server_fp = server.fingerprint();

        let server_task = tokio::spawn(async move {
            let conn = server.accept().await.expect("server accept");
            let mut received = 0usize;
            while let Ok(frame) = conn.recv_audio_frame().await {
                assert!(frame.is_dtx_silence(), "expected DTX silence keepalive");
                assert!(frame.payload.is_empty(), "expected empty DTX payload");
                received += 1;
            }
            server.close();
            received
        });

        let report = run_live_peer_probe_with_identity(
            server_addr,
            Some(server_fp),
            client_identity,
            20,
            20,
        )
        .await
        .expect("live loopback probe succeeds");

        assert_eq!(report.peer_addr, server_addr.to_string());
        assert_eq!(report.peer_fingerprint, server_fp.to_hex());
        assert_eq!(report.local_fingerprint, client_fp.to_hex());
        assert!(report.pinned);
        assert!(report.handshake_ms > 0.0);
        assert_eq!(report.rtt_samples, 20);
        assert!(report.rtt_min_ms <= report.rtt_p50_ms);
        assert!(report.rtt_p50_ms <= report.rtt_p95_ms);
        assert!(report.rtt_p95_ms <= report.rtt_p99_ms);
        assert!(report.rtt_p99_ms <= report.rtt_max_ms);
        assert!(
            report
                .max_datagram_size
                .is_some_and(|m| m >= FEC_MTU_MAX_BYTES)
        );
        assert!(report.wire_ready_for_audio);
        assert_eq!(report.dtx_burst_packets_sent, 20);
        assert_eq!(report.dtx_burst_packets_failed, 0);
        assert_eq!(
            report.dtx_burst_bytes_sent,
            20 * AUDIO_FRAME_HEADER_LEN as u64
        );
        assert!((report.dtx_burst_target_interval_ms - 5.0).abs() < f64::EPSILON);
        assert!(report.dtx_burst_elapsed_ms > 0.0);
        assert!(report.dtx_burst_send_rate_pps > 0.0);

        let received = tokio::time::timeout(Duration::from_secs(5), server_task)
            .await
            .expect("server task exited cleanly without hanging")
            .expect("server task panicked");
        assert!(
            received > 0,
            "expected server to receive DTX silence frames"
        );

        let encoded = serde_json::to_string(&report).expect("serialize report");
        let decoded: LivePeerBenchReport =
            serde_json::from_str(&encoded).expect("deserialize report");
        assert_eq!(decoded.peer_fingerprint, report.peer_fingerprint);
        assert_eq!(decoded.dtx_burst_bytes_sent, report.dtx_burst_bytes_sent);
    }

    #[tokio::test]
    async fn live_probe_rejects_mismatched_pin() {
        let server = QuicPeer::bind(
            "127.0.0.1:0".parse().expect("parse loopback addr"),
            PeerPinPolicy::AnyMlDsa65Rpk,
        )
        .expect("bind server peer");
        let server_addr = server.local_addr().expect("server local addr");
        let client_identity = FabricIdentity::generate().expect("generate client identity");
        let wrong_pin = NodeFingerprint([0xAB; 32]);

        let accept_task = tokio::spawn(async move {
            let _ = server.accept().await;
            server.close();
        });

        let result =
            run_live_peer_probe_with_identity(server_addr, Some(wrong_pin), client_identity, 5, 5)
                .await;
        assert!(result.is_err(), "mismatched pin must fail TLS handshake");

        accept_task.abort();
    }

    #[tokio::test]
    async fn live_probe_validates_sample_and_burst_bounds() {
        let addr: SocketAddr = "127.0.0.1:45454".parse().expect("parse dummy addr");
        let id = FabricIdentity::generate().expect("generate identity");

        assert!(
            run_live_peer_probe_with_identity(addr, None, id.clone(), 0, 10)
                .await
                .is_err()
        );
        assert!(
            run_live_peer_probe_with_identity(addr, None, id.clone(), 10, 0)
                .await
                .is_err()
        );
        assert!(
            run_live_peer_probe_with_identity(addr, None, id.clone(), MAX_PROBE_COUNT + 1, 10)
                .await
                .is_err()
        );
        assert!(
            run_live_peer_probe_with_identity(addr, None, id, 10, MAX_PROBE_COUNT + 1)
                .await
                .is_err()
        );
    }
}
