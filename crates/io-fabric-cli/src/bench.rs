//! Repeatable benchmark harness (`io-fabric bench`) covering DSP jitter/loss
//! resilience, local `ML-DSA-65` QUIC loopback latency/throughput, and host
//! peripheral discovery latency.

use crate::perfetto_export::{
    DiscoveryRunSample, GlitchEventSample, LocalBenchTrace, PingSample, ScenarioSpanSample,
    SpanTiming, build_local_bench_trace, write_trace_json,
};
use bytes::Bytes;
use io_fabric_actuators::discover_local_manifest;
use io_fabric_audio::{
    AdaptiveJitterConfig, AudioCodec, AudioMixer, AudioStreamDecoder, DriftCompensatingRing,
    EncodedFecPacket, FecAudioReceiver, FecAudioSender, LockFreeAudioInput, OrderedPacket,
    PLAYBACK_DEADMAN_MS, ReorderBuffer, ToneGenerator, lock_free_audio_pair,
};
use io_fabric_transport::{
    AudioFrame, ControlMessage, FabricConnection, PeerPinPolicy, QuicPeer, WireCodec,
};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;
use std::net::SocketAddr;
use std::path::Path;
use std::time::{Duration, Instant};

const MIN_BENCH_DURATION_MS: u64 = 100;
const MAX_BENCH_DURATION_MS: u64 = 30_000;

const PRNG_SEED: u64 = 0x494F_4641_4252_4943; // "IOFABRIC"

const SAMPLE_RATE_HZ: u32 = 48_000;
const CHANNELS: usize = 2;
const FRAME_MS: u64 = 5;
const FRAMES_PER_PACKET: usize = 240;
const SAMPLES_PER_PACKET: usize = FRAMES_PER_PACKET * CHANNELS;
const FRAME_PAYLOAD_BYTES: usize = SAMPLES_PER_PACKET * 2;
const WARMUP_PACKETS: u32 = 7;
const STEADY_SKIP_SAMPLES: usize = 480; // 10 ms at 48 kHz
const SNR_BLOCK_SAMPLES: usize = 2_400; // 50 ms at 48 kHz
const TONE_FREQ_HZ: f64 = 440.0;
const TONE_AMPLITUDE: f64 = 0.4;
const GLITCH_JUMP_THRESHOLD: f64 = 0.08;

const DSP_SCENARIOS: [(u32, f64); 7] = [
    (0, 0.0),
    (0, 1.0),
    (5, 0.0),
    (5, 1.0),
    (5, 2.0),
    (15, 0.0),
    (15, 1.0),
];

const RTT_TRACK_ID: u32 = 1;
const BURST_TRACK_ID: u32 = 2;
const RTT_PING_COUNT: u32 = 50;
const RTT_PING_TIMEOUT_MS: u64 = 500;
const BURST_DRAIN_MS: u64 = 50;
const BURST_OVERALL_TIMEOUT_SECS: u64 = 5;
const DISCOVERY_RUNS: usize = 3;

/// Combined output of the repeatable `io-fabric bench` suite.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct BenchReport {
    pub(crate) duration_ms: u64,
    pub(crate) dsp: Vec<DspScenarioReport>,
    pub(crate) live_pipeline: Vec<LivePipelineScenarioReport>,
    pub(crate) fec_pipeline: Vec<FecPipelineScenarioReport>,
    pub(crate) quic_loopback: QuicLoopbackReport,
    pub(crate) discovery: DiscoveryBenchReport,
}

/// Metrics for one deterministic `DriftCompensatingRing` + `AudioMixer` scenario.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct DspScenarioReport {
    pub(crate) name: String,
    pub(crate) jitter_ms: u32,
    pub(crate) loss_pct: f64,
    pub(crate) packets_sent: u64,
    pub(crate) packets_dropped: u64,
    pub(crate) underruns: u64,
    pub(crate) overruns: u64,
    pub(crate) deadman_triggers: u64,
    pub(crate) out_of_order_dropped: u64,
    pub(crate) glitch_count: u64,
    pub(crate) max_sample_jump: f64,
    pub(crate) snr_db: f64,
}

/// Metrics for one deterministic `ReorderBuffer` + PLC + lock-free PI ASRC scenario.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct LivePipelineScenarioReport {
    pub(crate) name: String,
    pub(crate) jitter_ms: u32,
    pub(crate) loss_pct: f64,
    pub(crate) packets_sent: u64,
    pub(crate) packets_dropped: u64,
    pub(crate) underruns: u64,
    pub(crate) overruns: u64,
    pub(crate) deadman_triggers: u64,
    pub(crate) out_of_order_dropped: u64,
    pub(crate) reordered_recovered: u64,
    pub(crate) gaps_declared: u64,
    pub(crate) plc_frames: u64,
    pub(crate) glitch_count: u64,
    pub(crate) max_sample_jump: f64,
    pub(crate) snr_db: f64,
}

/// Metrics for one deterministic `ReorderBuffer` + 1-packet piggyback FEC + lock-free PI ASRC scenario.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct FecPipelineScenarioReport {
    pub(crate) name: String,
    pub(crate) jitter_ms: u32,
    pub(crate) loss_pct: f64,
    pub(crate) packets_sent: u64,
    pub(crate) packets_dropped: u64,
    pub(crate) underruns: u64,
    pub(crate) overruns: u64,
    pub(crate) deadman_triggers: u64,
    pub(crate) out_of_order_dropped: u64,
    pub(crate) reordered_recovered: u64,
    pub(crate) gaps_declared: u64,
    pub(crate) fec_recovered: u64,
    pub(crate) plc_frames: u64,
    pub(crate) glitch_count: u64,
    pub(crate) max_sample_jump: f64,
    pub(crate) snr_db: f64,
}

/// Metrics for the local `ML-DSA-65` QUIC loopback latency and throughput benchmark.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct QuicLoopbackReport {
    pub(crate) handshake_ms: f64,
    pub(crate) rtt_samples: usize,
    pub(crate) rtt_p50_ms: f64,
    pub(crate) rtt_p99_ms: f64,
    pub(crate) datagrams_sent: u64,
    pub(crate) datagrams_received: u64,
    pub(crate) datagrams_dropped: u64,
    pub(crate) throughput_datagrams_per_sec: f64,
    pub(crate) throughput_mib_per_sec: f64,
    pub(crate) elapsed_ms: f64,
}

/// Wall-clock latency metrics for local peripheral discovery.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct DiscoveryBenchReport {
    pub(crate) runs: usize,
    pub(crate) first_ms: f64,
    pub(crate) avg_ms: f64,
    pub(crate) min_ms: f64,
    pub(crate) max_ms: f64,
    pub(crate) endpoint_count: usize,
    pub(crate) bluetooth_count: usize,
}

/// Deterministic `SplitMix64` PRNG (zero external dependencies).
#[derive(Clone, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_range_inclusive(&mut self, max_inclusive: u32) -> u32 {
        if max_inclusive == 0 {
            return 0;
        }
        let span = u64::from(max_inclusive) + 1;
        (self.next_u64() % span) as u32
    }
}

#[derive(Debug)]
struct ScheduledPacket {
    arrival_ms: u64,
    seq: u32,
    pcm: Vec<u8>,
}

#[derive(Debug)]
struct ScheduledFecPacket {
    arrival_ms: u64,
    seq: u32,
    encoded: EncodedFecPacket,
}

/// Run the full benchmark suite and print either JSON or a human-readable summary.
pub(crate) async fn run_bench(
    json: bool,
    duration_ms: u64,
    perfetto_out: Option<&Path>,
) -> Result<(), String> {
    let (report, trace) = run_bench_suite_with_trace(duration_ms, perfetto_out.is_some()).await?;
    if let (Some(path), Some(trace)) = (perfetto_out, trace.as_ref()) {
        let trace_file = build_local_bench_trace(trace);
        write_trace_json(path, &trace_file)?;
    }
    if json {
        let text = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize benchmark report: {e}"))?;
        println!("{text}");
    } else {
        print_human_report(&report);
    }
    Ok(())
}

/// Execute all DSP, `ML-DSA-65` QUIC loopback, and discovery benchmarks.
#[cfg(test)]
pub(crate) async fn run_bench_suite(duration_ms: u64) -> Result<BenchReport, String> {
    let (report, _) = run_bench_suite_with_trace(duration_ms, false).await?;
    Ok(report)
}

fn elapsed_us_since(origin: Instant, now: Instant) -> f64 {
    now.saturating_duration_since(origin).as_secs_f64() * 1_000_000.0
}

fn push_glitch_events(
    glitch_events: &mut Vec<GlitchEventSample>,
    pipeline: &'static str,
    scenario: &str,
    ts_us: f64,
    glitch_count: u64,
    deadman_triggers: u64,
    max_sample_jump: f64,
) {
    if glitch_count > 0 {
        glitch_events.push(GlitchEventSample {
            pipeline,
            scenario: scenario.to_owned(),
            kind: "glitch_jump",
            ts_us,
            count: glitch_count,
            max_sample_jump,
        });
    }
    if deadman_triggers > 0 {
        glitch_events.push(GlitchEventSample {
            pipeline,
            scenario: scenario.to_owned(),
            kind: "deadman",
            ts_us,
            count: deadman_triggers,
            max_sample_jump,
        });
    }
}

/// Execute all DSP, `ML-DSA-65` QUIC loopback, and discovery benchmarks, optionally capturing
/// per-step timeline samples for Perfetto Chrome Trace JSON export.
pub(crate) async fn run_bench_suite_with_trace(
    duration_ms: u64,
    capture_trace: bool,
) -> Result<(BenchReport, Option<LocalBenchTrace>), String> {
    let validated_ms = validate_duration_ms(duration_ms)?;
    let origin = capture_trace.then(Instant::now);
    let mut dsp_spans = Vec::new();
    let mut glitch_events = Vec::new();

    let mut dsp = Vec::with_capacity(DSP_SCENARIOS.len());
    for &(jitter_ms, loss_pct) in &DSP_SCENARIOS {
        let start = origin.map(|_| Instant::now());
        let (report, ring_fill_samples) =
            run_dsp_scenario_with_fill(jitter_ms, loss_pct, validated_ms);
        if let (Some(orig), Some(s)) = (origin, start) {
            let end = Instant::now();
            let start_us = elapsed_us_since(orig, s);
            let dur_us = elapsed_us_since(s, end);
            push_glitch_events(
                &mut glitch_events,
                "legacy",
                &report.name,
                start_us + dur_us * 0.5,
                report.glitch_count,
                report.deadman_triggers,
                report.max_sample_jump,
            );
            dsp_spans.push(ScenarioSpanSample {
                pipeline: "legacy",
                name: report.name.clone(),
                jitter_ms: report.jitter_ms,
                loss_pct: report.loss_pct,
                timing: SpanTiming { start_us, dur_us },
                snr_db: report.snr_db,
                glitch_jumps: report.glitch_count,
                max_sample_jump: report.max_sample_jump,
                fec_recovered: 0,
                deadman_entries: report.deadman_triggers,
                underruns: report.underruns,
                overruns: report.overruns,
                out_of_order_dropped: report.out_of_order_dropped,
                reordered_recovered: 0,
                plc_frames: 0,
                packets_sent: report.packets_sent,
                packets_dropped: report.packets_dropped,
                ring_fill_samples,
            });
        }
        dsp.push(report);
    }

    let mut live_pipeline = Vec::with_capacity(DSP_SCENARIOS.len());
    for &(jitter_ms, loss_pct) in &DSP_SCENARIOS {
        let start = origin.map(|_| Instant::now());
        let (report, ring_fill_samples) =
            run_live_pipeline_scenario_with_fill(jitter_ms, loss_pct, validated_ms);
        if let (Some(orig), Some(s)) = (origin, start) {
            let end = Instant::now();
            let start_us = elapsed_us_since(orig, s);
            let dur_us = elapsed_us_since(s, end);
            push_glitch_events(
                &mut glitch_events,
                "live",
                &report.name,
                start_us + dur_us * 0.5,
                report.glitch_count,
                report.deadman_triggers,
                report.max_sample_jump,
            );
            dsp_spans.push(ScenarioSpanSample {
                pipeline: "live",
                name: report.name.clone(),
                jitter_ms: report.jitter_ms,
                loss_pct: report.loss_pct,
                timing: SpanTiming { start_us, dur_us },
                snr_db: report.snr_db,
                glitch_jumps: report.glitch_count,
                max_sample_jump: report.max_sample_jump,
                fec_recovered: 0,
                deadman_entries: report.deadman_triggers,
                underruns: report.underruns,
                overruns: report.overruns,
                out_of_order_dropped: report.out_of_order_dropped,
                reordered_recovered: report.reordered_recovered,
                plc_frames: report.plc_frames,
                packets_sent: report.packets_sent,
                packets_dropped: report.packets_dropped,
                ring_fill_samples,
            });
        }
        live_pipeline.push(report);
    }

    let mut fec_pipeline = Vec::with_capacity(DSP_SCENARIOS.len());
    for &(jitter_ms, loss_pct) in &DSP_SCENARIOS {
        let start = origin.map(|_| Instant::now());
        let (report, ring_fill_samples) =
            run_fec_pipeline_scenario_with_fill(jitter_ms, loss_pct, validated_ms);
        if let (Some(orig), Some(s)) = (origin, start) {
            let end = Instant::now();
            let start_us = elapsed_us_since(orig, s);
            let dur_us = elapsed_us_since(s, end);
            push_glitch_events(
                &mut glitch_events,
                "fec",
                &report.name,
                start_us + dur_us * 0.5,
                report.glitch_count,
                report.deadman_triggers,
                report.max_sample_jump,
            );
            dsp_spans.push(ScenarioSpanSample {
                pipeline: "fec",
                name: report.name.clone(),
                jitter_ms: report.jitter_ms,
                loss_pct: report.loss_pct,
                timing: SpanTiming { start_us, dur_us },
                snr_db: report.snr_db,
                glitch_jumps: report.glitch_count,
                max_sample_jump: report.max_sample_jump,
                fec_recovered: report.fec_recovered,
                deadman_entries: report.deadman_triggers,
                underruns: report.underruns,
                overruns: report.overruns,
                out_of_order_dropped: report.out_of_order_dropped,
                reordered_recovered: report.reordered_recovered,
                plc_frames: report.plc_frames,
                packets_sent: report.packets_sent,
                packets_dropped: report.packets_dropped,
                ring_fill_samples,
            });
        }
        fec_pipeline.push(report);
    }

    let (quic_loopback, quic_trace) = run_quic_loopback(validated_ms, origin).await?;
    let (discovery, discovery_runs) = run_discovery_bench(origin).await?;

    let trace = quic_trace.map(|qt| LocalBenchTrace {
        duration_ms: validated_ms,
        dsp_spans,
        glitch_events,
        quic_handshake: qt.handshake,
        quic_handshake_ms: quic_loopback.handshake_ms,
        quic_ping_loop: qt.ping_loop,
        quic_rtt_p50_ms: quic_loopback.rtt_p50_ms,
        quic_rtt_p99_ms: quic_loopback.rtt_p99_ms,
        quic_ping_samples: qt.ping_samples,
        quic_burst: qt.burst,
        quic_datagrams_sent: quic_loopback.datagrams_sent,
        quic_datagrams_received: quic_loopback.datagrams_received,
        quic_datagrams_dropped: quic_loopback.datagrams_dropped,
        quic_throughput_mib_per_sec: quic_loopback.throughput_mib_per_sec,
        discovery_runs,
    });

    Ok((
        BenchReport {
            duration_ms: validated_ms,
            dsp,
            live_pipeline,
            fec_pipeline,
            quic_loopback,
            discovery,
        },
        trace,
    ))
}

fn validate_duration_ms(duration_ms: u64) -> Result<u64, String> {
    if !(MIN_BENCH_DURATION_MS..=MAX_BENCH_DURATION_MS).contains(&duration_ms) {
        return Err(format!(
            "duration_ms must be between {MIN_BENCH_DURATION_MS} and {MAX_BENCH_DURATION_MS} (got {duration_ms})"
        ));
    }
    Ok(duration_ms)
}

fn format_dsp_scenario_name(jitter_ms: u32, loss_pct: f64) -> String {
    let loss_label = if loss_pct.fract().abs() < 1e-6 {
        format!("{loss_pct:.0}")
    } else {
        loss_pct.to_string()
    };
    format!("jitter_{jitter_ms}ms_loss_{loss_label}pct")
}

struct DspScenarioStream {
    prefill: Vec<Vec<u8>>,
    scheduled: Vec<ScheduledPacket>,
    warmup_end_ms: u64,
    total_packets: u64,
    packets_dropped: u64,
}

fn build_dsp_scenario_stream(jitter_ms: u32, loss_pct: f64, duration_ms: u64) -> DspScenarioStream {
    let mut prng = SplitMix64::new(PRNG_SEED);
    let mut tone = ToneGenerator::new(TONE_FREQ_HZ, SAMPLE_RATE_HZ, CHANNELS, TONE_AMPLITUDE);

    // Pre-buffer warmup: 6 clean 5 ms packets (30 ms) so tick 0's arrival brings occupancy
    // right to the 35 ms target_frames before the first pull.
    let prefill_packets = WARMUP_PACKETS - 1;
    let mut prefill = Vec::with_capacity(prefill_packets as usize);
    for _ in 0..prefill_packets {
        prefill.push(tone.next_s16le_bytes(FRAMES_PER_PACKET));
    }

    let warmup_end_ms = u64::from(prefill_packets) * FRAME_MS;
    let total_packets = (duration_ms / FRAME_MS).max(20);
    let mut packets_dropped = 0u64;
    let mut scheduled = Vec::with_capacity(total_packets as usize);

    for idx in 0..total_packets {
        let seq = prefill_packets + idx as u32;
        let send_ms = warmup_end_ms + idx * FRAME_MS;
        let pcm = tone.next_s16le_bytes(FRAMES_PER_PACKET);
        let dropped = loss_pct > 0.0 && prng.next_f64() < (loss_pct / 100.0);
        if dropped {
            packets_dropped = packets_dropped.saturating_add(1);
            continue;
        }
        let jitter_offset_ms = u64::from(prng.next_range_inclusive(jitter_ms));
        scheduled.push(ScheduledPacket {
            arrival_ms: send_ms + jitter_offset_ms,
            seq,
            pcm,
        });
    }

    // Deliver packets in chronological arrival order so jitter can trigger real reordering.
    scheduled.sort_by_key(|p| (p.arrival_ms, p.seq));

    DspScenarioStream {
        prefill,
        scheduled,
        warmup_end_ms,
        total_packets,
        packets_dropped,
    }
}

struct FecScenarioStream {
    prefill: Vec<(u32, EncodedFecPacket)>,
    scheduled: Vec<ScheduledFecPacket>,
    warmup_end_ms: u64,
    total_packets: u64,
    packets_dropped: u64,
}

fn build_fec_scenario_stream(jitter_ms: u32, loss_pct: f64, duration_ms: u64) -> FecScenarioStream {
    let mut prng = SplitMix64::new(PRNG_SEED);
    let mut tone = ToneGenerator::new(TONE_FREQ_HZ, SAMPLE_RATE_HZ, CHANNELS, TONE_AMPLITUDE);
    let mut sender = FecAudioSender::new(CHANNELS, true);

    // Encode every warmup and active packet in chronological send order BEFORE simulated
    // loss so surviving packet `seq` carries the real piggybacked FEC trailer for `seq - 1`.
    let prefill_packets = WARMUP_PACKETS - 1;
    let mut prefill = Vec::with_capacity(prefill_packets as usize);
    for seq in 0..prefill_packets {
        let pcm = tone.next_s16le_bytes(FRAMES_PER_PACKET);
        let encoded = sender
            .encode_s16le(seq, AudioCodec::Pcm16, &pcm)
            .expect("deterministic 5 ms stereo FEC warmup frame fits MTU");
        prefill.push((seq, encoded));
    }

    let warmup_end_ms = u64::from(prefill_packets) * FRAME_MS;
    let total_packets = (duration_ms / FRAME_MS).max(20);
    let mut packets_dropped = 0u64;
    let mut scheduled = Vec::with_capacity(total_packets as usize);

    for idx in 0..total_packets {
        let seq = prefill_packets + idx as u32;
        let send_ms = warmup_end_ms + idx * FRAME_MS;
        let pcm = tone.next_s16le_bytes(FRAMES_PER_PACKET);
        let encoded = sender
            .encode_s16le(seq, AudioCodec::Pcm16, &pcm)
            .expect("deterministic 5 ms stereo FEC frame fits MTU");
        let dropped = loss_pct > 0.0 && prng.next_f64() < (loss_pct / 100.0);
        if dropped {
            packets_dropped = packets_dropped.saturating_add(1);
            continue;
        }
        let jitter_offset_ms = u64::from(prng.next_range_inclusive(jitter_ms));
        scheduled.push(ScheduledFecPacket {
            arrival_ms: send_ms + jitter_offset_ms,
            seq,
            encoded,
        });
    }

    scheduled.sort_by_key(|p| (p.arrival_ms, p.seq));

    FecScenarioStream {
        prefill,
        scheduled,
        warmup_end_ms,
        total_packets,
        packets_dropped,
    }
}

#[cfg(test)]
fn run_dsp_scenario(jitter_ms: u32, loss_pct: f64, duration_ms: u64) -> DspScenarioReport {
    run_dsp_scenario_with_fill(jitter_ms, loss_pct, duration_ms).0
}

fn run_dsp_scenario_with_fill(
    jitter_ms: u32,
    loss_pct: f64,
    duration_ms: u64,
) -> (DspScenarioReport, usize) {
    let stream = build_dsp_scenario_stream(jitter_ms, loss_pct, duration_ms);
    let mut ring =
        DriftCompensatingRing::new(SAMPLE_RATE_HZ, CHANNELS, 35, 140, PLAYBACK_DEADMAN_MS);
    let mut mixer = AudioMixer::default();
    mixer.set_track_gain(1, 0);
    mixer.set_track_gain(2, -60);

    for (seq, pcm) in stream.prefill.iter().enumerate() {
        ring.push_sequenced_s16le_bytes(seq as u32, pcm, seq as u64 * FRAME_MS);
    }

    let mut pulled_i16 = vec![0i16; SAMPLES_PER_PACKET];
    let silence_i16 = vec![0i16; SAMPLES_PER_PACKET];
    let mut mixed_i16 = vec![0i16; SAMPLES_PER_PACKET];
    let mut steady_samples = Vec::with_capacity(stream.total_packets as usize * FRAMES_PER_PACKET);
    let mut delivery_cursor = 0usize;
    let mut seen_signal = false;
    let mut warmup_skipped = 0usize;

    for tick in 0..stream.total_packets {
        let now_ms = stream.warmup_end_ms + tick * FRAME_MS;
        while delivery_cursor < stream.scheduled.len()
            && stream.scheduled[delivery_cursor].arrival_ms <= now_ms
        {
            let pkt = &stream.scheduled[delivery_cursor];
            ring.push_sequenced_s16le_bytes(pkt.seq, &pkt.pcm, now_ms);
            delivery_cursor += 1;
        }

        ring.pull_frames(&mut pulled_i16, now_ms);
        mixer.mix_into(&[(1, &pulled_i16), (2, &silence_i16)], &mut mixed_i16);

        for frame in mixed_i16.as_chunks::<CHANNELS>().0 {
            let sample = f64::from(frame[0]) / 32_768.0;
            if !seen_signal {
                if sample.abs() > 1e-4 {
                    seen_signal = true;
                } else {
                    continue;
                }
            }
            if warmup_skipped < STEADY_SKIP_SAMPLES {
                warmup_skipped += 1;
                continue;
            }
            steady_samples.push(sample);
        }
    }

    let (glitch_count, max_sample_jump) = measure_glitches(&steady_samples);
    let snr_db = compute_block_snr_db(&steady_samples);
    let stats = ring.stats();

    (
        DspScenarioReport {
            name: format_dsp_scenario_name(jitter_ms, loss_pct),
            jitter_ms,
            loss_pct,
            packets_sent: stream.total_packets,
            packets_dropped: stream.packets_dropped,
            underruns: stats.underruns,
            overruns: stats.overruns,
            deadman_triggers: stats.deadman_silenced,
            out_of_order_dropped: stats.out_of_order_dropped,
            glitch_count,
            max_sample_jump,
            snr_db,
        },
        stats.queued_frames.saturating_mul(CHANNELS),
    )
}

fn deliver_ordered_to_live_pipeline(
    pkt: OrderedPacket<'_>,
    stream_dec: &mut AudioStreamDecoder,
    ring_in: &mut LockFreeAudioInput,
    now_ms: u64,
    plc_frames: &mut u64,
) {
    let Ok(decoded) = stream_dec.decode_frame(pkt.seq, pkt.codec, pkt.is_dtx_silence, pkt.payload)
    else {
        return;
    };
    if decoded.out_of_order {
        return;
    }
    *plc_frames = plc_frames.saturating_add(decoded.concealed_frames.len() as u64);
    for concealed in &decoded.concealed_frames {
        ring_in.push_s16le_samples(concealed, now_ms);
    }
    if decoded.is_dtx_silence {
        ring_in.push_dtx_keepalive(pkt.seq, now_ms);
    } else if let Some(samples) = &decoded.audio {
        ring_in.push_sequenced_s16le_samples(pkt.seq, samples, now_ms);
    }
}

#[cfg(test)]
fn run_live_pipeline_scenario(
    jitter_ms: u32,
    loss_pct: f64,
    duration_ms: u64,
) -> LivePipelineScenarioReport {
    run_live_pipeline_scenario_with_fill(jitter_ms, loss_pct, duration_ms).0
}

fn run_live_pipeline_scenario_with_fill(
    jitter_ms: u32,
    loss_pct: f64,
    duration_ms: u64,
) -> (LivePipelineScenarioReport, usize) {
    let stream = build_dsp_scenario_stream(jitter_ms, loss_pct, duration_ms);
    let mut reorder = ReorderBuffer::default();
    let mut decoder = AudioStreamDecoder::new(SAMPLE_RATE_HZ, CHANNELS, FRAMES_PER_PACKET);
    let (mut ring_in, mut ring_out) = lock_free_audio_pair(
        SAMPLE_RATE_HZ,
        SAMPLE_RATE_HZ,
        CHANNELS,
        AdaptiveJitterConfig {
            min_target_ms: 40,
            max_target_ms: 60,
            max_ms: 140,
            deadman_ms: PLAYBACK_DEADMAN_MS,
            ..AdaptiveJitterConfig::default()
        },
    );
    let ring_ctrl = ring_in.control();
    let mut mixer = AudioMixer::default();
    mixer.set_track_gain(1, 0);
    mixer.set_track_gain(2, -60);

    let mut plc_frames = 0u64;
    for (seq, pcm) in stream.prefill.iter().enumerate() {
        let now_ms = seq as u64 * FRAME_MS;
        reorder.push_and_drain(seq as u32, AudioCodec::Pcm16, false, pcm, now_ms, |pkt| {
            deliver_ordered_to_live_pipeline(
                pkt,
                &mut decoder,
                &mut ring_in,
                now_ms,
                &mut plc_frames,
            );
        });
    }

    let mut pulled_i16 = vec![0i16; SAMPLES_PER_PACKET];
    let silence_i16 = vec![0i16; SAMPLES_PER_PACKET];
    let mut mixed_i16 = vec![0i16; SAMPLES_PER_PACKET];
    let mut steady_samples = Vec::with_capacity(stream.total_packets as usize * FRAMES_PER_PACKET);
    let mut delivery_cursor = 0usize;
    let mut seen_signal = false;
    let mut warmup_skipped = 0usize;

    for tick in 0..stream.total_packets {
        let now_ms = stream.warmup_end_ms + tick * FRAME_MS;
        while delivery_cursor < stream.scheduled.len()
            && stream.scheduled[delivery_cursor].arrival_ms <= now_ms
        {
            let pkt = &stream.scheduled[delivery_cursor];
            reorder.push_and_drain(
                pkt.seq,
                AudioCodec::Pcm16,
                false,
                &pkt.pcm,
                now_ms,
                |ordered| {
                    deliver_ordered_to_live_pipeline(
                        ordered,
                        &mut decoder,
                        &mut ring_in,
                        now_ms,
                        &mut plc_frames,
                    );
                },
            );
            delivery_cursor += 1;
        }
        reorder.flush_expired(now_ms, |ordered| {
            deliver_ordered_to_live_pipeline(
                ordered,
                &mut decoder,
                &mut ring_in,
                now_ms,
                &mut plc_frames,
            );
        });

        ring_out.pull_frames(&mut pulled_i16, now_ms);
        mixer.mix_into(&[(1, &pulled_i16), (2, &silence_i16)], &mut mixed_i16);

        for frame in mixed_i16.as_chunks::<CHANNELS>().0 {
            let sample = f64::from(frame[0]) / 32_768.0;
            if !seen_signal {
                if sample.abs() > 1e-4 {
                    seen_signal = true;
                } else {
                    continue;
                }
            }
            if warmup_skipped < STEADY_SKIP_SAMPLES {
                warmup_skipped += 1;
                continue;
            }
            steady_samples.push(sample);
        }
    }

    let (glitch_count, max_sample_jump) = measure_glitches(&steady_samples);
    let snr_db = compute_block_snr_db(&steady_samples);
    let reorder_stats = reorder.stats();
    let rt_stats = ring_ctrl.stats();

    (
        LivePipelineScenarioReport {
            name: format_dsp_scenario_name(jitter_ms, loss_pct),
            jitter_ms,
            loss_pct,
            packets_sent: stream.total_packets,
            packets_dropped: stream.packets_dropped,
            underruns: rt_stats.base.underruns,
            overruns: rt_stats.base.overruns,
            deadman_triggers: rt_stats.base.deadman_silenced,
            out_of_order_dropped: reorder_stats
                .late_dropped
                .saturating_add(reorder_stats.duplicates_dropped)
                .saturating_add(rt_stats.base.out_of_order_dropped),
            reordered_recovered: reorder_stats.reordered_recovered,
            gaps_declared: reorder_stats.gaps_declared,
            plc_frames,
            glitch_count,
            max_sample_jump,
            snr_db,
        },
        rt_stats.base.queued_frames.saturating_mul(CHANNELS),
    )
}

fn deliver_ordered_to_fec_pipeline(
    pkt: OrderedPacket<'_>,
    fec_dec: &mut FecAudioReceiver,
    ring_in: &mut LockFreeAudioInput,
    now_ms: u64,
) {
    let Ok(decoded) = fec_dec.decode_frame(pkt.seq, pkt.codec, pkt.flags, pkt.payload) else {
        return;
    };
    if decoded.out_of_order {
        return;
    }
    for frame in &decoded.recovered_or_concealed_frames {
        ring_in.push_s16le_samples(frame, now_ms);
    }
    if decoded.is_dtx_silence {
        ring_in.push_dtx_keepalive(pkt.seq, now_ms);
    } else if let Some(samples) = &decoded.audio {
        ring_in.push_sequenced_s16le_samples(pkt.seq, samples, now_ms);
    }
}

#[cfg(test)]
fn run_fec_pipeline_scenario(
    jitter_ms: u32,
    loss_pct: f64,
    duration_ms: u64,
) -> FecPipelineScenarioReport {
    run_fec_pipeline_scenario_with_fill(jitter_ms, loss_pct, duration_ms).0
}

fn run_fec_pipeline_scenario_with_fill(
    jitter_ms: u32,
    loss_pct: f64,
    duration_ms: u64,
) -> (FecPipelineScenarioReport, usize) {
    let stream = build_fec_scenario_stream(jitter_ms, loss_pct, duration_ms);
    let mut reorder = ReorderBuffer::default();
    let mut decoder = FecAudioReceiver::new(SAMPLE_RATE_HZ, CHANNELS, FRAMES_PER_PACKET);
    let (mut ring_in, mut ring_out) = lock_free_audio_pair(
        SAMPLE_RATE_HZ,
        SAMPLE_RATE_HZ,
        CHANNELS,
        AdaptiveJitterConfig {
            min_target_ms: 40,
            max_target_ms: 60,
            max_ms: 140,
            deadman_ms: PLAYBACK_DEADMAN_MS,
            ..AdaptiveJitterConfig::default()
        },
    );
    let ring_ctrl = ring_in.control();
    let mut mixer = AudioMixer::default();
    mixer.set_track_gain(1, 0);
    mixer.set_track_gain(2, -60);

    for (seq, encoded) in &stream.prefill {
        let now_ms = u64::from(*seq) * FRAME_MS;
        reorder.push_and_drain_with_flags(
            *seq,
            encoded.codec,
            encoded.flags,
            &encoded.payload,
            now_ms,
            |ordered| {
                deliver_ordered_to_fec_pipeline(ordered, &mut decoder, &mut ring_in, now_ms);
            },
        );
    }

    let mut pulled_i16 = vec![0i16; SAMPLES_PER_PACKET];
    let silence_i16 = vec![0i16; SAMPLES_PER_PACKET];
    let mut mixed_i16 = vec![0i16; SAMPLES_PER_PACKET];
    let mut steady_samples = Vec::with_capacity(stream.total_packets as usize * FRAMES_PER_PACKET);
    let mut delivery_cursor = 0usize;
    let mut seen_signal = false;
    let mut warmup_skipped = 0usize;

    for tick in 0..stream.total_packets {
        let now_ms = stream.warmup_end_ms + tick * FRAME_MS;
        while delivery_cursor < stream.scheduled.len()
            && stream.scheduled[delivery_cursor].arrival_ms <= now_ms
        {
            let pkt = &stream.scheduled[delivery_cursor];
            reorder.push_and_drain_with_flags(
                pkt.seq,
                pkt.encoded.codec,
                pkt.encoded.flags,
                &pkt.encoded.payload,
                now_ms,
                |ordered| {
                    deliver_ordered_to_fec_pipeline(ordered, &mut decoder, &mut ring_in, now_ms);
                },
            );
            delivery_cursor += 1;
        }
        reorder.flush_expired(now_ms, |ordered| {
            deliver_ordered_to_fec_pipeline(ordered, &mut decoder, &mut ring_in, now_ms);
        });

        ring_out.pull_frames(&mut pulled_i16, now_ms);
        mixer.mix_into(&[(1, &pulled_i16), (2, &silence_i16)], &mut mixed_i16);

        for frame in mixed_i16.as_chunks::<CHANNELS>().0 {
            let sample = f64::from(frame[0]) / 32_768.0;
            if !seen_signal {
                if sample.abs() > 1e-4 {
                    seen_signal = true;
                } else {
                    continue;
                }
            }
            if warmup_skipped < STEADY_SKIP_SAMPLES {
                warmup_skipped += 1;
                continue;
            }
            steady_samples.push(sample);
        }
    }

    let (glitch_count, max_sample_jump) = measure_glitches(&steady_samples);
    let snr_db = compute_block_snr_db(&steady_samples);
    let reorder_stats = reorder.stats();
    let decoder_stats = decoder.stats();
    let rt_stats = ring_ctrl.stats();

    (
        FecPipelineScenarioReport {
            name: format_dsp_scenario_name(jitter_ms, loss_pct),
            jitter_ms,
            loss_pct,
            packets_sent: stream.total_packets,
            packets_dropped: stream.packets_dropped,
            underruns: rt_stats.base.underruns,
            overruns: rt_stats.base.overruns,
            deadman_triggers: rt_stats.base.deadman_silenced,
            out_of_order_dropped: reorder_stats
                .late_dropped
                .saturating_add(reorder_stats.duplicates_dropped)
                .saturating_add(rt_stats.base.out_of_order_dropped),
            reordered_recovered: reorder_stats.reordered_recovered,
            gaps_declared: reorder_stats.gaps_declared,
            fec_recovered: decoder_stats.fec_recovered_frames,
            plc_frames: decoder_stats.plc_concealed_frames,
            glitch_count,
            max_sample_jump,
            snr_db,
        },
        rt_stats.base.queued_frames.saturating_mul(CHANNELS),
    )
}

fn measure_glitches(samples: &[f64]) -> (u64, f64) {
    let mut glitch_count = 0u64;
    let mut max_jump = 0.0_f64;
    for pair in samples.windows(2) {
        let jump = (pair[1] - pair[0]).abs();
        if jump > max_jump {
            max_jump = jump;
        }
        if jump > GLITCH_JUMP_THRESHOLD {
            glitch_count = glitch_count.saturating_add(1);
        }
    }
    (glitch_count, max_jump)
}

fn fit_sine_block(chunk: &[f64], omega: f64) -> Option<(f64, f64)> {
    let mut cc = 0.0_f64;
    let mut ss = 0.0_f64;
    let mut cs = 0.0_f64;
    let mut yc = 0.0_f64;
    let mut ys = 0.0_f64;

    for (n, &y) in chunk.iter().enumerate() {
        let phase = omega * n as f64;
        let (s, c) = phase.sin_cos();
        cc += c * c;
        ss += s * s;
        cs += c * s;
        yc += y * c;
        ys += y * s;
    }

    let det = cc * ss - cs * cs;
    if det.abs() < 1e-12 {
        return None;
    }
    let a = (ss * yc - cs * ys) / det;
    let b = (cc * ys - cs * yc) / det;

    let mut sig_pow = 0.0_f64;
    let mut noise_pow = 0.0_f64;
    for (n, &y) in chunk.iter().enumerate() {
        let phase = omega * n as f64;
        let (s, c) = phase.sin_cos();
        let fit = a * c + b * s;
        let err = y - fit;
        sig_pow += fit * fit;
        noise_pow += err * err;
    }
    Some((sig_pow, noise_pow))
}

fn compute_block_snr_db(samples: &[f64]) -> f64 {
    if samples.len() < FRAMES_PER_PACKET {
        return 0.0;
    }
    let nominal_omega = TAU * TONE_FREQ_HZ / f64::from(SAMPLE_RATE_HZ);
    // Allow up to +/-1.5% fundamental frequency tracking so legitimate ASRC crystal-drift
    // compensation is not falsely counted as noise while glitches, drops, and harmonic
    // distortion remain fully visible in the residual.
    let lo_bound = nominal_omega * 0.985;
    let hi_bound = nominal_omega * 1.015;
    let inv_phi = 0.618_033_988_749_894_9_f64;

    let mut total_signal_power = 0.0_f64;
    let mut total_noise_power = 0.0_f64;

    for chunk in samples.chunks(SNR_BLOCK_SAMPLES) {
        if chunk.len() < FRAMES_PER_PACKET {
            continue;
        }
        // Coarse search across 7 points to avoid local minima, then golden-section refinement.
        let mut best_omega = nominal_omega;
        let mut best_fit = fit_sine_block(chunk, nominal_omega);
        let coarse_steps = 6usize;
        let coarse_step = (hi_bound - lo_bound) / coarse_steps as f64;
        for step_idx in 0..=coarse_steps {
            let cand = lo_bound + coarse_step * step_idx as f64;
            if let Some((sig, noise)) = fit_sine_block(chunk, cand)
                && best_fit.is_none_or(|(_, best_noise)| noise < best_noise)
            {
                best_omega = cand;
                best_fit = Some((sig, noise));
            }
        }

        let mut left = (best_omega - coarse_step).max(lo_bound);
        let mut right = (best_omega + coarse_step).min(hi_bound);
        let mut x1 = right - inv_phi * (right - left);
        let mut x2 = left + inv_phi * (right - left);
        let mut f1 = fit_sine_block(chunk, x1).map_or(f64::INFINITY, |(_, n)| n);
        let mut f2 = fit_sine_block(chunk, x2).map_or(f64::INFINITY, |(_, n)| n);

        for _ in 0..10 {
            if f1 < f2 {
                right = x2;
                x2 = x1;
                f2 = f1;
                x1 = right - inv_phi * (right - left);
                f1 = fit_sine_block(chunk, x1).map_or(f64::INFINITY, |(_, n)| n);
            } else {
                left = x1;
                x1 = x2;
                f1 = f2;
                x2 = left + inv_phi * (right - left);
                f2 = fit_sine_block(chunk, x2).map_or(f64::INFINITY, |(_, n)| n);
            }
        }

        let refined_omega = f64::midpoint(left, right);
        if let Some((sig, noise)) = fit_sine_block(chunk, refined_omega)
            && best_fit.is_none_or(|(_, best_noise)| noise < best_noise)
        {
            best_fit = Some((sig, noise));
        }

        if let Some((sig, noise)) = best_fit {
            total_signal_power += sig;
            total_noise_power += noise;
        }
    }

    if total_signal_power <= 0.0 {
        return 0.0;
    }
    10.0 * (total_signal_power / total_noise_power.max(1e-12)).log10()
}

struct QuicLoopbackTrace {
    handshake: SpanTiming,
    ping_loop: SpanTiming,
    ping_samples: Vec<PingSample>,
    burst: SpanTiming,
}

async fn run_quic_loopback(
    duration_ms: u64,
    origin: Option<Instant>,
) -> Result<(QuicLoopbackReport, Option<QuicLoopbackTrace>), String> {
    let loopback: SocketAddr = "127.0.0.1:0"
        .parse()
        .map_err(|e| format!("invalid loopback address: {e}"))?;

    let client = QuicPeer::bind(loopback, PeerPinPolicy::AnyMlDsa65Rpk)
        .map_err(|e| format!("failed to bind QUIC client: {e}"))?;
    let client_fp = client.fingerprint();
    let server = QuicPeer::bind(loopback, PeerPinPolicy::Pinned(client_fp))
        .map_err(|e| format!("failed to bind QUIC server: {e}"))?;
    let server_addr = server
        .local_addr()
        .map_err(|e| format!("failed to read server local addr: {e}"))?;
    let server_fp = server.fingerprint();

    let accept_task = tokio::spawn(async move {
        let conn = server
            .accept()
            .await
            .map_err(|e| format!("server accept failed: {e}"))?;
        Ok::<(QuicPeer, FabricConnection), String>((server, conn))
    });

    let hs_start = Instant::now();
    let client_conn = match client.connect(server_addr, Some(server_fp)).await {
        Ok(conn) => conn,
        Err(e) => {
            accept_task.abort();
            client.close();
            return Err(format!("client connect failed: {e}"));
        }
    };
    let hs_end = Instant::now();
    let handshake_ms = hs_end.duration_since(hs_start).as_secs_f64() * 1_000.0;
    let handshake_span = origin.map(|orig| SpanTiming {
        start_us: elapsed_us_since(orig, hs_start),
        dur_us: elapsed_us_since(hs_start, hs_end),
    });

    let (server_peer, server_conn) = match accept_task.await {
        Ok(Ok(pair)) => pair,
        Ok(Err(e)) => {
            client_conn.close(b"accept_failed");
            client.close();
            return Err(e);
        }
        Err(e) => {
            client_conn.close(b"accept_failed");
            client.close();
            return Err(format!("server accept task panicked: {e}"));
        }
    };

    let datagrams_sent = (duration_ms / FRAME_MS).max(50);
    let result = run_quic_loopback_phases(
        &client_conn,
        &server_conn,
        handshake_ms,
        datagrams_sent,
        origin,
        handshake_span,
    )
    .await;

    client_conn.close(b"bench_done");
    server_conn.close(b"bench_done");
    client.close();
    server_peer.close();

    result
}

async fn run_quic_loopback_phases(
    client_conn: &FabricConnection,
    server_conn: &FabricConnection,
    handshake_ms: f64,
    datagrams_sent: u64,
    origin: Option<Instant>,
    handshake_span: Option<SpanTiming>,
) -> Result<(QuicLoopbackReport, Option<QuicLoopbackTrace>), String> {
    let server_conn_task = server_conn.clone();
    let server_task = tokio::spawn(async move {
        let (_ctrl_tx, mut ctrl_rx) = server_conn_task
            .accept_control_stream()
            .await
            .map_err(|e| format!("server accept_control_stream failed: {e}"))?;
        let mut burst_received = 0u64;
        let mut target_burst: Option<u64> = None;
        let drain_sleep = tokio::time::sleep(Duration::from_secs(60));
        tokio::pin!(drain_sleep);

        loop {
            tokio::select! {
                biased;
                res = server_conn_task.recv_audio_frame() => {
                    match res {
                        Ok(frame) => {
                            if frame.track_id == RTT_TRACK_ID {
                                server_conn_task
                                    .send_audio_frame(&frame)
                                    .map_err(|e| format!("server echo send failed: {e}"))?;
                            } else if frame.track_id == BURST_TRACK_ID {
                                burst_received = burst_received.saturating_add(1);
                                if let Some(target) = target_burst
                                    && burst_received >= target
                                {
                                    break;
                                }
                            }
                        }
                        Err(e) => {
                            if target_burst.is_some() {
                                break;
                            }
                            return Err(format!("server recv_audio_frame failed: {e}"));
                        }
                    }
                }
                ctrl = ctrl_rx.recv(), if target_burst.is_none() => {
                    match ctrl {
                        Ok(ControlMessage::Heartbeat { seq }) if seq > 0 => {
                            target_burst = Some(seq);
                            if burst_received >= seq {
                                break;
                            }
                            drain_sleep
                                .as_mut()
                                .reset(tokio::time::Instant::now() + Duration::from_millis(BURST_DRAIN_MS));
                        }
                        Ok(_) => {}
                        Err(e) => {
                            return Err(format!("server control recv failed: {e}"));
                        }
                    }
                }
                () = &mut drain_sleep, if target_burst.is_some() => {
                    break;
                }
            }
        }
        Ok::<u64, String>(burst_received)
    });

    let (mut ctrl_tx, _ctrl_rx) = match client_conn.open_control_stream().await {
        Ok(streams) => streams,
        Err(e) => {
            server_task.abort();
            return Err(format!("client open_control_stream failed: {e}"));
        }
    };
    if let Err(e) = ctrl_tx.send(&ControlMessage::Heartbeat { seq: 0 }).await {
        server_task.abort();
        return Err(format!("client control init heartbeat failed: {e}"));
    }

    // Phase 1: Sequential 5 ms stereo echo RTT probe.
    let ping_payload = Bytes::from(vec![0x5Au8; FRAME_PAYLOAD_BYTES]);
    let mut rtts_ms = Vec::with_capacity(RTT_PING_COUNT as usize);
    let mut ping_samples = if origin.is_some() {
        Vec::with_capacity(RTT_PING_COUNT as usize)
    } else {
        Vec::new()
    };
    let ping_loop_start = origin.map(|_| Instant::now());
    for seq in 0..RTT_PING_COUNT {
        let frame = AudioFrame {
            track_id: RTT_TRACK_ID,
            seq,
            sample_rate_hz: SAMPLE_RATE_HZ,
            channels: CHANNELS as u8,
            codec: WireCodec::PcmS16Le,
            flags: 0,
            payload: ping_payload.clone(),
        };
        let ping_start = Instant::now();
        if let Err(e) = client_conn.send_audio_frame(&frame) {
            server_task.abort();
            return Err(format!("client ping send failed at seq {seq}: {e}"));
        }
        let deadline = tokio::time::Instant::now() + Duration::from_millis(RTT_PING_TIMEOUT_MS);
        loop {
            match tokio::time::timeout_at(deadline, client_conn.recv_audio_frame()).await {
                Ok(Ok(echo)) if echo.track_id == RTT_TRACK_ID && echo.seq == seq => {
                    let ping_end = Instant::now();
                    let echo_ms = ping_end.duration_since(ping_start).as_secs_f64() * 1_000.0;
                    rtts_ms.push(echo_ms);
                    if let Some(orig) = origin {
                        ping_samples.push(PingSample {
                            ts_us: elapsed_us_since(orig, ping_end),
                            rtt_ms: echo_ms,
                        });
                    }
                    break;
                }
                Ok(Ok(_stale)) => {}
                Ok(Err(e)) => {
                    server_task.abort();
                    return Err(format!("client ping recv failed at seq {seq}: {e}"));
                }
                Err(_) => break,
            }
        }
    }
    let ping_loop_span = origin.zip(ping_loop_start).map(|(orig, s)| SpanTiming {
        start_us: elapsed_us_since(orig, s),
        dur_us: elapsed_us_since(s, Instant::now()),
    });

    rtts_ms.sort_by(f64::total_cmp);
    let rtt_samples = rtts_ms.len();
    let rtt_p50_ms = percentile_sorted(&rtts_ms, 0.50);
    let rtt_p99_ms = percentile_sorted(&rtts_ms, 0.99);

    // Phase 2: 5 ms audio datagram burst throughput and drop measurement.
    let burst_payload = Bytes::from(vec![0x3Cu8; FRAME_PAYLOAD_BYTES]);
    let burst_start = Instant::now();
    for seq in 0..datagrams_sent {
        let frame = AudioFrame {
            track_id: BURST_TRACK_ID,
            seq: seq as u32,
            sample_rate_hz: SAMPLE_RATE_HZ,
            channels: CHANNELS as u8,
            codec: WireCodec::PcmS16Le,
            flags: 0,
            payload: burst_payload.clone(),
        };
        if let Err(e) = client_conn.send_audio_frame(&frame) {
            server_task.abort();
            return Err(format!("client burst send failed at seq {seq}: {e}"));
        }
    }
    if let Err(e) = ctrl_tx
        .send(&ControlMessage::Heartbeat {
            seq: datagrams_sent,
        })
        .await
    {
        server_task.abort();
        return Err(format!("client end-of-burst heartbeat failed: {e}"));
    }

    let datagrams_received =
        tokio::time::timeout(Duration::from_secs(BURST_OVERALL_TIMEOUT_SECS), server_task)
            .await
            .map_err(|_| {
                format!("server burst receive timed out after {BURST_OVERALL_TIMEOUT_SECS}s")
            })?
            .map_err(|e| format!("server task panicked: {e}"))??;

    let burst_end = Instant::now();
    let elapsed_secs = burst_end
        .duration_since(burst_start)
        .as_secs_f64()
        .max(1e-9);
    let elapsed_ms = elapsed_secs * 1_000.0;
    let datagrams_dropped = datagrams_sent.saturating_sub(datagrams_received);
    let throughput_datagrams_per_sec = datagrams_received as f64 / elapsed_secs;
    let total_bytes = datagrams_received as f64 * (FRAME_PAYLOAD_BYTES as f64);
    let throughput_mib_per_sec = total_bytes / (1024.0 * 1024.0) / elapsed_secs;

    let quic_trace =
        origin
            .zip(handshake_span)
            .zip(ping_loop_span)
            .map(|((orig, handshake), ping_loop)| QuicLoopbackTrace {
                handshake,
                ping_loop,
                ping_samples,
                burst: SpanTiming {
                    start_us: elapsed_us_since(orig, burst_start),
                    dur_us: elapsed_us_since(burst_start, burst_end),
                },
            });

    Ok((
        QuicLoopbackReport {
            handshake_ms,
            rtt_samples,
            rtt_p50_ms,
            rtt_p99_ms,
            datagrams_sent,
            datagrams_received,
            datagrams_dropped,
            throughput_datagrams_per_sec,
            throughput_mib_per_sec,
            elapsed_ms,
        },
        quic_trace,
    ))
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

async fn run_discovery_bench(
    origin: Option<Instant>,
) -> Result<(DiscoveryBenchReport, Vec<DiscoveryRunSample>), String> {
    let mut samples_ms = Vec::with_capacity(DISCOVERY_RUNS);
    let mut run_samples = if origin.is_some() {
        Vec::with_capacity(DISCOVERY_RUNS)
    } else {
        Vec::new()
    };
    let mut endpoint_count = 0usize;
    let mut bluetooth_count = 0usize;

    for run_idx in 0..DISCOVERY_RUNS {
        let (start, end, manifest) = tokio::task::spawn_blocking(|| {
            let start = Instant::now();
            let manifest = discover_local_manifest(None);
            (start, Instant::now(), manifest)
        })
        .await
        .map_err(|e| format!("discovery task panicked on run {}: {e}", run_idx + 1))?;

        let manifest =
            manifest.map_err(|e| format!("discovery failed on run {}: {e}", run_idx + 1))?;
        let elapsed_ms = end.duration_since(start).as_secs_f64() * 1_000.0;
        samples_ms.push(elapsed_ms);
        endpoint_count = manifest.endpoints.len();
        bluetooth_count = manifest.bluetooth_devices.len();
        if let Some(orig) = origin {
            run_samples.push(DiscoveryRunSample {
                run_idx,
                timing: SpanTiming {
                    start_us: elapsed_us_since(orig, start),
                    dur_us: elapsed_us_since(start, end),
                },
                endpoint_count,
                bluetooth_count,
            });
        }
    }

    let first_ms = samples_ms.first().copied().unwrap_or(0.0);
    let min_ms = samples_ms.iter().copied().fold(f64::INFINITY, f64::min);
    let max_ms = samples_ms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let avg_ms = samples_ms.iter().sum::<f64>() / samples_ms.len() as f64;

    Ok((
        DiscoveryBenchReport {
            runs: samples_ms.len(),
            first_ms,
            avg_ms,
            min_ms,
            max_ms,
            endpoint_count,
            bluetooth_count,
        },
        run_samples,
    ))
}

fn print_human_report(report: &BenchReport) {
    println!(
        "=== IO Fabric Benchmark Report (duration={} ms) ===",
        report.duration_ms
    );
    println!();
    println!("Legacy DSP Matrix (48 kHz stereo, 440 Hz sine, DriftCompensatingRing + AudioMixer):");
    println!(
        "  {:<24} {:>7} {:>9} {:>8} {:>7} {:>8} {:>8} {:>9} {:>8}",
        "Scenario",
        "PktDrop",
        "Underruns",
        "Overruns",
        "Deadman",
        "OOODrop",
        "Glitches",
        "MaxJump",
        "SNR dB"
    );
    for s in &report.dsp {
        println!(
            "  {:<24} {:>7} {:>9} {:>8} {:>7} {:>8} {:>8} {:>9.5} {:>8.2}",
            s.name,
            s.packets_dropped,
            s.underruns,
            s.overruns,
            s.deadman_triggers,
            s.out_of_order_dropped,
            s.glitch_count,
            s.max_sample_jump,
            s.snr_db,
        );
    }
    println!();
    println!("Live Pipeline Matrix (ReorderBuffer + PLC + Lock-Free PI ASRC):");
    println!(
        "  {:<24} {:>7} {:>9} {:>8} {:>7} {:>8} {:>8} {:>8} {:>8} {:>9} {:>8}",
        "Scenario",
        "PktDrop",
        "Underruns",
        "Overruns",
        "Deadman",
        "OOODrop",
        "ReordRec",
        "PLC",
        "Glitches",
        "MaxJump",
        "SNR dB"
    );
    for s in &report.live_pipeline {
        println!(
            "  {:<24} {:>7} {:>9} {:>8} {:>7} {:>8} {:>8} {:>8} {:>8} {:>9.5} {:>8.2}",
            s.name,
            s.packets_dropped,
            s.underruns,
            s.overruns,
            s.deadman_triggers,
            s.out_of_order_dropped,
            s.reordered_recovered,
            s.plc_frames,
            s.glitch_count,
            s.max_sample_jump,
            s.snr_db,
        );
    }
    println!();
    println!("FEC Pipeline Matrix (ReorderBuffer + 1-Pkt Piggyback FEC + Lock-Free PI ASRC):");
    println!(
        "  {:<24} {:>7} {:>9} {:>8} {:>7} {:>8} {:>8} {:>8} {:>8} {:>8} {:>9} {:>8}",
        "Scenario",
        "PktDrop",
        "Underruns",
        "Overruns",
        "Deadman",
        "OOODrop",
        "ReordRec",
        "FecRec",
        "PLC",
        "Glitches",
        "MaxJump",
        "SNR dB"
    );
    for s in &report.fec_pipeline {
        println!(
            "  {:<24} {:>7} {:>9} {:>8} {:>7} {:>8} {:>8} {:>8} {:>8} {:>8} {:>9.5} {:>8.2}",
            s.name,
            s.packets_dropped,
            s.underruns,
            s.overruns,
            s.deadman_triggers,
            s.out_of_order_dropped,
            s.reordered_recovered,
            s.fec_recovered,
            s.plc_frames,
            s.glitch_count,
            s.max_sample_jump,
            s.snr_db,
        );
    }
    println!();
    let q = &report.quic_loopback;
    println!("QUIC ML-DSA-65 Loopback (127.0.0.1):");
    println!("  Handshake:  {:.2} ms", q.handshake_ms);
    println!(
        "  RTT ({} samples): p50={:.3} ms, p99={:.3} ms",
        q.rtt_samples, q.rtt_p50_ms, q.rtt_p99_ms
    );
    println!(
        "  Datagrams:  sent={}, recv={}, dropped={}",
        q.datagrams_sent, q.datagrams_received, q.datagrams_dropped
    );
    println!(
        "  Throughput: {:.1} dgram/s ({:.2} MiB/s) in {:.2} ms",
        q.throughput_datagrams_per_sec, q.throughput_mib_per_sec, q.elapsed_ms
    );
    println!();
    let d = &report.discovery;
    println!("Local Discovery Latency ({} runs):", d.runs);
    println!(
        "  first={:.2} ms, avg={:.2} ms, min={:.2} ms, max={:.2} ms",
        d.first_ms, d.avg_ms, d.min_ms, d.max_ms
    );
    println!(
        "  endpoints={}, bluetooth_devices={}",
        d.endpoint_count, d.bluetooth_count
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dsp_baseline_zero_jitter_zero_loss_is_clean() {
        let report = run_dsp_scenario(0, 0.0, 500);
        assert_eq!(report.underruns, 0);
        assert_eq!(report.overruns, 0);
        assert_eq!(report.deadman_triggers, 0);
        assert_eq!(report.glitch_count, 0);
        assert!(
            report.snr_db > 50.0,
            "expected clean baseline SNR > 50 dB, got {:.2} dB",
            report.snr_db
        );
    }

    #[test]
    fn dsp_jitter_and_loss_is_deterministic() {
        let a = run_dsp_scenario(15, 1.0, 500);
        let b = run_dsp_scenario(15, 1.0, 500);
        assert_eq!(a.packets_dropped, b.packets_dropped);
        assert_eq!(a.underruns, b.underruns);
        assert_eq!(a.glitch_count, b.glitch_count);
        assert!(
            (a.snr_db - b.snr_db).abs() < 1e-9,
            "expected deterministic SNR: {} vs {}",
            a.snr_db,
            b.snr_db
        );
    }

    #[test]
    fn live_pipeline_15ms_jitter_eliminates_ooo_and_glitches() {
        let report = run_live_pipeline_scenario(15, 0.0, 1500);
        assert_eq!(report.out_of_order_dropped, 0);
        assert!(
            report.reordered_recovered > 0,
            "expected reorder buffer to recover out-of-order packets"
        );
        assert_eq!(report.underruns, 0);
        assert_eq!(report.glitch_count, 0);
        assert!(
            report.snr_db > 45.0,
            "expected live pipeline SNR > 45 dB under 15 ms jitter, got {:.2} dB",
            report.snr_db
        );
    }

    #[test]
    fn live_pipeline_loss_plc_reduces_max_jump_vs_legacy() {
        for (jitter_ms, loss_pct) in [(0, 1.0), (5, 1.0)] {
            let legacy = run_dsp_scenario(jitter_ms, loss_pct, 1500);
            let live = run_live_pipeline_scenario(jitter_ms, loss_pct, 1500);
            assert!(
                live.max_sample_jump < 0.12,
                "expected live max_sample_jump < 0.12 for ({jitter_ms}ms, {loss_pct}%), got {}",
                live.max_sample_jump
            );
            assert!(
                live.max_sample_jump < legacy.max_sample_jump,
                "expected live max_sample_jump ({}) < legacy ({}) for ({jitter_ms}ms, {loss_pct}%)",
                live.max_sample_jump,
                legacy.max_sample_jump
            );
        }
    }

    #[test]
    fn fec_pipeline_zero_loss_is_clean() {
        for jitter_ms in [0, 15] {
            let report = run_fec_pipeline_scenario(jitter_ms, 0.0, 1500);
            assert_eq!(report.underruns, 0);
            assert_eq!(report.glitch_count, 0);
            assert_eq!(report.out_of_order_dropped, 0);
            assert!(
                report.snr_db > 35.0,
                "expected FEC zero-loss SNR > 35 dB under {jitter_ms} ms jitter, got {:.2} dB",
                report.snr_db
            );
        }
    }

    #[test]
    fn fec_pipeline_beats_plc_on_1pct_and_2pct_loss_with_zero_underruns_and_glitches() {
        for (jitter_ms, loss_pct) in [(0, 1.0), (5, 1.0), (15, 1.0), (5, 2.0)] {
            let live = run_live_pipeline_scenario(jitter_ms, loss_pct, 1500);
            let fec = run_fec_pipeline_scenario(jitter_ms, loss_pct, 1500);
            assert!(
                fec.fec_recovered > 0,
                "expected fec_recovered > 0 for ({jitter_ms}ms, {loss_pct}%), got 0"
            );
            assert_eq!(
                fec.underruns, 0,
                "expected 0 underruns for ({jitter_ms}ms, {loss_pct}%), got {}",
                fec.underruns
            );
            assert_eq!(
                fec.glitch_count, 0,
                "expected 0 glitches for ({jitter_ms}ms, {loss_pct}%), got {}",
                fec.glitch_count
            );
            assert!(
                fec.snr_db > live.snr_db,
                "expected FEC SNR ({:.2} dB) > PLC-only SNR ({:.2} dB) for ({jitter_ms}ms, {loss_pct}%)",
                fec.snr_db,
                live.snr_db
            );
        }
    }

    #[tokio::test]
    async fn full_bench_suite_executes_cleanly() {
        let report = run_bench_suite(250).await.expect("bench suite succeeds");
        assert_eq!(report.dsp.len(), 7);
        assert_eq!(report.live_pipeline.len(), 7);
        assert_eq!(report.fec_pipeline.len(), 7);
        assert!(report.quic_loopback.handshake_ms > 0.0);
        assert!(report.quic_loopback.rtt_samples > 0);
        assert!(report.quic_loopback.datagrams_received > 0);
        assert_eq!(report.discovery.runs, 3);

        let encoded = serde_json::to_string(&report).expect("serialize bench report");
        let decoded: BenchReport = serde_json::from_str(&encoded).expect("deserialize report");
        assert_eq!(decoded.dsp.len(), 7);
        assert_eq!(decoded.live_pipeline.len(), 7);
        assert_eq!(decoded.fec_pipeline.len(), 7);
        assert_eq!(decoded.discovery.runs, 3);
        assert_eq!(
            decoded.quic_loopback.datagrams_sent,
            report.quic_loopback.datagrams_sent
        );
    }
}
