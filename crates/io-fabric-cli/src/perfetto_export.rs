//! Zero-dependency Perfetto Chrome Trace Event JSON exporter (`{"traceEvents":[...]}`) for
//! `io-fabric bench --perfetto-out <path.json>` (local benchmark suite and live `--peer` probe).

#![forbid(unsafe_code)]

use serde::Serialize;
use serde_json::{Value, json};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

const PID_BENCH: u64 = 1;

const TID_LOCAL_DSP: u64 = 1;
const TID_LOCAL_EVENTS: u64 = 2;
const TID_LOCAL_QUIC: u64 = 3;
const TID_LOCAL_DISCOVERY: u64 = 4;

const TID_LIVE_PROBES: u64 = 1;

/// Top-level Chrome Trace JSON envelope accepted by Perfetto UI and `TraceProcessor`.
#[derive(Debug, Serialize)]
pub(crate) struct TraceFile {
    #[serde(rename = "traceEvents")]
    trace_events: Vec<TraceEvent>,
    #[serde(rename = "displayTimeUnit")]
    display_time_unit: &'static str,
}

#[derive(Debug, Serialize)]
struct TraceEvent {
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    cat: Option<&'static str>,
    ph: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    s: Option<&'static str>,
    pid: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    tid: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ts: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dur: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    args: Option<Value>,
}

/// Measured timing span in microseconds relative to the trace origin.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SpanTiming {
    pub(crate) start_us: f64,
    pub(crate) dur_us: f64,
}

/// Timeline sample captured for one deterministic DSP scenario.
#[derive(Clone, Debug)]
pub(crate) struct ScenarioSpanSample {
    pub(crate) pipeline: &'static str,
    pub(crate) name: String,
    pub(crate) jitter_ms: u32,
    pub(crate) loss_pct: f64,
    pub(crate) timing: SpanTiming,
    pub(crate) snr_db: f64,
    pub(crate) glitch_jumps: u64,
    pub(crate) max_sample_jump: f64,
    pub(crate) fec_recovered: u64,
    pub(crate) deadman_entries: u64,
    pub(crate) underruns: u64,
    pub(crate) overruns: u64,
    pub(crate) out_of_order_dropped: u64,
    pub(crate) reordered_recovered: u64,
    pub(crate) plc_frames: u64,
    pub(crate) packets_sent: u64,
    pub(crate) packets_dropped: u64,
    pub(crate) ring_fill_samples: usize,
}

/// Instant event marker recorded when a scenario hits a glitch jump or deadman transition.
#[derive(Clone, Debug)]
pub(crate) struct GlitchEventSample {
    pub(crate) pipeline: &'static str,
    pub(crate) scenario: String,
    pub(crate) kind: &'static str,
    pub(crate) ts_us: f64,
    pub(crate) count: u64,
    pub(crate) max_sample_jump: f64,
}

/// One QUIC echo ping RTT measurement.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PingSample {
    pub(crate) ts_us: f64,
    pub(crate) rtt_ms: f64,
}

/// One `discover_local_manifest` timing sample.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DiscoveryRunSample {
    pub(crate) run_idx: usize,
    pub(crate) timing: SpanTiming,
    pub(crate) endpoint_count: usize,
    pub(crate) bluetooth_count: usize,
}

/// Collected timeline samples for a local `io-fabric bench` run.
#[derive(Clone, Debug)]
pub(crate) struct LocalBenchTrace {
    pub(crate) duration_ms: u64,
    pub(crate) dsp_spans: Vec<ScenarioSpanSample>,
    pub(crate) glitch_events: Vec<GlitchEventSample>,
    pub(crate) quic_handshake: SpanTiming,
    pub(crate) quic_handshake_ms: f64,
    pub(crate) quic_ping_loop: SpanTiming,
    pub(crate) quic_rtt_p50_ms: f64,
    pub(crate) quic_rtt_p99_ms: f64,
    pub(crate) quic_ping_samples: Vec<PingSample>,
    pub(crate) quic_burst: SpanTiming,
    pub(crate) quic_datagrams_sent: u64,
    pub(crate) quic_datagrams_received: u64,
    pub(crate) quic_datagrams_dropped: u64,
    pub(crate) quic_throughput_mib_per_sec: f64,
    pub(crate) discovery_runs: Vec<DiscoveryRunSample>,
}

/// One live peer RTT sample.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PeerRttSample {
    pub(crate) ts_us: f64,
    pub(crate) rtt_ms: f64,
}

/// One live peer DTX silence burst pacing sample.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DtxPacketSample {
    pub(crate) ts_us: f64,
    pub(crate) interval_ms: f64,
    pub(crate) jitter_ms: f64,
}

/// Collected timeline samples for a live `io-fabric bench --peer` probe.
#[derive(Clone, Debug)]
pub(crate) struct LivePeerBenchTrace {
    pub(crate) peer_addr: String,
    pub(crate) pinned: bool,
    pub(crate) handshake: SpanTiming,
    pub(crate) handshake_ms: f64,
    pub(crate) rtt_probe_span: SpanTiming,
    pub(crate) rtt_samples: Vec<PeerRttSample>,
    pub(crate) dtx_burst_span: SpanTiming,
    pub(crate) dtx_burst_packets_sent: u64,
    pub(crate) dtx_burst_packets_failed: u64,
    pub(crate) dtx_burst_bytes_sent: u64,
    pub(crate) dtx_packets: Vec<DtxPacketSample>,
}

fn meta_process_name(pid: u64, name: &str) -> TraceEvent {
    TraceEvent {
        name: "process_name".to_owned(),
        cat: None,
        ph: "M",
        s: None,
        pid,
        tid: Some(0),
        ts: None,
        dur: None,
        args: Some(json!({ "name": name })),
    }
}

fn meta_thread_name(pid: u64, tid: u64, name: &str) -> TraceEvent {
    TraceEvent {
        name: "thread_name".to_owned(),
        cat: None,
        ph: "M",
        s: None,
        pid,
        tid: Some(tid),
        ts: None,
        dur: None,
        args: Some(json!({ "name": name })),
    }
}

fn meta_thread_sort_index(pid: u64, tid: u64, sort_index: u64) -> TraceEvent {
    TraceEvent {
        name: "thread_sort_index".to_owned(),
        cat: None,
        ph: "M",
        s: None,
        pid,
        tid: Some(tid),
        ts: None,
        dur: None,
        args: Some(json!({ "sort_index": sort_index })),
    }
}

fn clamp_non_overlapping(start_us: f64, dur_us: f64, prev_end_us: &mut f64) -> (f64, f64) {
    let s = start_us.max(*prev_end_us);
    let d = dur_us.max(1.0);
    *prev_end_us = s + d;
    (s, d)
}

fn counter_event(
    name: &str,
    cat: &'static str,
    pid: u64,
    tid: u64,
    ts_us: f64,
    args: Value,
) -> TraceEvent {
    TraceEvent {
        name: name.to_owned(),
        cat: Some(cat),
        ph: "C",
        s: None,
        pid,
        tid: Some(tid),
        ts: Some(ts_us),
        dur: None,
        args: Some(args),
    }
}

fn span_event(
    name: String,
    cat: &'static str,
    pid: u64,
    tid: u64,
    ts_us: f64,
    dur_us: f64,
    args: Value,
) -> TraceEvent {
    TraceEvent {
        name,
        cat: Some(cat),
        ph: "X",
        s: None,
        pid,
        tid: Some(tid),
        ts: Some(ts_us),
        dur: Some(dur_us),
        args: Some(args),
    }
}

fn instant_event(
    name: String,
    cat: &'static str,
    pid: u64,
    tid: u64,
    ts_us: f64,
    args: Value,
) -> TraceEvent {
    TraceEvent {
        name,
        cat: Some(cat),
        ph: "i",
        s: Some("t"),
        pid,
        tid: Some(tid),
        ts: Some(ts_us),
        dur: None,
        args: Some(args),
    }
}

fn ensure_monotonic_ts(ts_us: f64, last_ts_us: &mut f64) -> f64 {
    let t = if ts_us >= *last_ts_us {
        ts_us
    } else {
        *last_ts_us
    };
    *last_ts_us = t;
    t
}

/// Build a Perfetto Chrome Trace JSON document from a local `io-fabric bench` trace.
pub(crate) fn build_local_bench_trace(trace: &LocalBenchTrace) -> TraceFile {
    let mut events = Vec::with_capacity(
        16 + trace.dsp_spans.len() * 3
            + trace.glitch_events.len()
            + trace.quic_ping_samples.len()
            + trace.discovery_runs.len(),
    );

    events.push(meta_process_name(PID_BENCH, "IO Fabric Local Bench"));
    events.push(meta_thread_name(PID_BENCH, TID_LOCAL_DSP, "DSP Scenarios"));
    events.push(meta_thread_sort_index(PID_BENCH, TID_LOCAL_DSP, 0));
    events.push(meta_thread_name(
        PID_BENCH,
        TID_LOCAL_EVENTS,
        "Glitches & Events",
    ));
    events.push(meta_thread_sort_index(PID_BENCH, TID_LOCAL_EVENTS, 1));
    events.push(meta_thread_name(PID_BENCH, TID_LOCAL_QUIC, "QUIC Loopback"));
    events.push(meta_thread_sort_index(PID_BENCH, TID_LOCAL_QUIC, 2));
    events.push(meta_thread_name(
        PID_BENCH,
        TID_LOCAL_DISCOVERY,
        "Peripheral Discovery",
    ));
    events.push(meta_thread_sort_index(PID_BENCH, TID_LOCAL_DISCOVERY, 3));

    let mut dsp_end_us = 0.0_f64;
    let mut snr_last_ts = 0.0_f64;
    let mut glitch_last_ts = 0.0_f64;
    for s in &trace.dsp_spans {
        let (ts, dur) = clamp_non_overlapping(s.timing.start_us, s.timing.dur_us, &mut dsp_end_us);
        events.push(span_event(
            format!("{}:{}", s.pipeline, s.name),
            "dsp",
            PID_BENCH,
            TID_LOCAL_DSP,
            ts,
            dur,
            json!({
                "pipeline": s.pipeline,
                "scenario": s.name,
                "duration_ms": trace.duration_ms,
                "jitter_ms": s.jitter_ms,
                "loss_pct": s.loss_pct,
                "snr_db": s.snr_db,
                "glitch_jumps": s.glitch_jumps,
                "max_sample_jump": s.max_sample_jump,
                "fec_recovered": s.fec_recovered,
                "deadman_entries": s.deadman_entries,
                "underruns": s.underruns,
                "overruns": s.overruns,
                "out_of_order_dropped": s.out_of_order_dropped,
                "reordered_recovered": s.reordered_recovered,
                "plc_frames": s.plc_frames,
                "packets_sent": s.packets_sent,
                "packets_dropped": s.packets_dropped,
                "ring_fill_samples": s.ring_fill_samples,
            }),
        ));

        let snr_ts = ensure_monotonic_ts(ts + dur, &mut snr_last_ts);
        events.push(counter_event(
            "DSP SNR",
            "dsp.counter",
            PID_BENCH,
            TID_LOCAL_QUIC,
            snr_ts,
            json!({ "db": s.snr_db }),
        ));
        let g_ts = ensure_monotonic_ts(ts + dur, &mut glitch_last_ts);
        events.push(counter_event(
            "Glitch Jumps",
            "dsp.counter",
            PID_BENCH,
            TID_LOCAL_QUIC,
            g_ts,
            json!({ "count": s.glitch_jumps }),
        ));
    }

    for ev in &trace.glitch_events {
        events.push(instant_event(
            format!("{}:{}:{}", ev.pipeline, ev.scenario, ev.kind),
            "dsp.event",
            PID_BENCH,
            TID_LOCAL_EVENTS,
            ev.ts_us.max(0.0),
            json!({
                "pipeline": ev.pipeline,
                "scenario": ev.scenario,
                "kind": ev.kind,
                "count": ev.count,
                "max_sample_jump": ev.max_sample_jump,
            }),
        ));
    }

    let mut quic_end_us = 0.0_f64;
    let (hs_ts, hs_dur) = clamp_non_overlapping(
        trace.quic_handshake.start_us,
        trace.quic_handshake.dur_us,
        &mut quic_end_us,
    );
    events.push(span_event(
        "quic_handshake".to_owned(),
        "quic",
        PID_BENCH,
        TID_LOCAL_QUIC,
        hs_ts,
        hs_dur,
        json!({ "handshake_ms": trace.quic_handshake_ms }),
    ));

    let (ping_ts, ping_dur) = clamp_non_overlapping(
        trace.quic_ping_loop.start_us,
        trace.quic_ping_loop.dur_us,
        &mut quic_end_us,
    );
    events.push(span_event(
        "quic_rtt_ping_loop".to_owned(),
        "quic",
        PID_BENCH,
        TID_LOCAL_QUIC,
        ping_ts,
        ping_dur,
        json!({
            "rtt_samples": trace.quic_ping_samples.len(),
            "rtt_p50_ms": trace.quic_rtt_p50_ms,
            "rtt_p99_ms": trace.quic_rtt_p99_ms,
        }),
    ));

    let mut rtt_last_ts = 0.0_f64;
    for p in &trace.quic_ping_samples {
        let ts = ensure_monotonic_ts(p.ts_us, &mut rtt_last_ts);
        events.push(counter_event(
            "Loopback RTT",
            "quic.counter",
            PID_BENCH,
            TID_LOCAL_QUIC,
            ts,
            json!({ "ms": p.rtt_ms }),
        ));
    }

    let (burst_ts, burst_dur) = clamp_non_overlapping(
        trace.quic_burst.start_us,
        trace.quic_burst.dur_us,
        &mut quic_end_us,
    );
    events.push(span_event(
        "quic_burst_send_drain".to_owned(),
        "quic",
        PID_BENCH,
        TID_LOCAL_QUIC,
        burst_ts,
        burst_dur,
        json!({
            "datagrams_sent": trace.quic_datagrams_sent,
            "datagrams_received": trace.quic_datagrams_received,
            "datagrams_dropped": trace.quic_datagrams_dropped,
            "throughput_mib_per_sec": trace.quic_throughput_mib_per_sec,
        }),
    ));

    let mut disc_end_us = 0.0_f64;
    for r in &trace.discovery_runs {
        let (ts, dur) = clamp_non_overlapping(r.timing.start_us, r.timing.dur_us, &mut disc_end_us);
        events.push(span_event(
            format!("discover_local_manifest_run_{}", r.run_idx + 1),
            "discovery",
            PID_BENCH,
            TID_LOCAL_DISCOVERY,
            ts,
            dur,
            json!({
                "run": r.run_idx + 1,
                "endpoint_count": r.endpoint_count,
                "bluetooth_count": r.bluetooth_count,
            }),
        ));
    }

    TraceFile {
        trace_events: events,
        display_time_unit: "ms",
    }
}

/// Build a Perfetto Chrome Trace JSON document from a live `io-fabric bench --peer` probe.
pub(crate) fn build_live_peer_trace(trace: &LivePeerBenchTrace) -> TraceFile {
    let mut events = Vec::with_capacity(10 + trace.rtt_samples.len() + trace.dtx_packets.len() * 2);

    events.push(meta_process_name(PID_BENCH, "IO Fabric Live Peer Bench"));
    events.push(meta_thread_name(
        PID_BENCH,
        TID_LIVE_PROBES,
        "QUIC Handshake & Probes",
    ));
    events.push(meta_thread_sort_index(PID_BENCH, TID_LIVE_PROBES, 0));

    let mut end_us = 0.0_f64;
    let (hs_ts, hs_dur) = clamp_non_overlapping(
        trace.handshake.start_us,
        trace.handshake.dur_us,
        &mut end_us,
    );
    events.push(span_event(
        "quic_handshake".to_owned(),
        "quic",
        PID_BENCH,
        TID_LIVE_PROBES,
        hs_ts,
        hs_dur,
        json!({
            "peer_addr": trace.peer_addr,
            "pinned": trace.pinned,
            "handshake_ms": trace.handshake_ms,
        }),
    ));

    let (rtt_ts, rtt_dur) = clamp_non_overlapping(
        trace.rtt_probe_span.start_us,
        trace.rtt_probe_span.dur_us,
        &mut end_us,
    );
    events.push(span_event(
        "quic_rtt_probes".to_owned(),
        "quic",
        PID_BENCH,
        TID_LIVE_PROBES,
        rtt_ts,
        rtt_dur,
        json!({ "samples": trace.rtt_samples.len() }),
    ));

    let mut rtt_last_ts = 0.0_f64;
    for s in &trace.rtt_samples {
        let ts = ensure_monotonic_ts(s.ts_us, &mut rtt_last_ts);
        events.push(counter_event(
            "Peer RTT",
            "quic.counter",
            PID_BENCH,
            TID_LIVE_PROBES,
            ts,
            json!({ "ms": s.rtt_ms }),
        ));
    }

    let (burst_ts, burst_dur) = clamp_non_overlapping(
        trace.dtx_burst_span.start_us,
        trace.dtx_burst_span.dur_us,
        &mut end_us,
    );
    events.push(span_event(
        "dtx_silence_burst".to_owned(),
        "quic",
        PID_BENCH,
        TID_LIVE_PROBES,
        burst_ts,
        burst_dur,
        json!({
            "packets_sent": trace.dtx_burst_packets_sent,
            "packets_failed": trace.dtx_burst_packets_failed,
            "bytes_sent": trace.dtx_burst_bytes_sent,
        }),
    ));

    let mut interval_last_ts = 0.0_f64;
    let mut jitter_last_ts = 0.0_f64;
    for p in &trace.dtx_packets {
        let i_ts = ensure_monotonic_ts(p.ts_us, &mut interval_last_ts);
        events.push(counter_event(
            "DTX Burst Interval",
            "dtx.counter",
            PID_BENCH,
            TID_LIVE_PROBES,
            i_ts,
            json!({ "ms": p.interval_ms }),
        ));
        let j_ts = ensure_monotonic_ts(p.ts_us, &mut jitter_last_ts);
        events.push(counter_event(
            "DTX Burst Jitter",
            "dtx.counter",
            PID_BENCH,
            TID_LIVE_PROBES,
            j_ts,
            json!({ "ms": p.jitter_ms }),
        ));
    }

    TraceFile {
        trace_events: events,
        display_time_unit: "ms",
    }
}

/// Write a serialized `TraceFile` to `path`, creating parent directories when needed.
pub(crate) fn write_trace_json(path: &Path, trace: &TraceFile) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            format!(
                "failed to create perfetto output directory {}: {e}",
                parent.display()
            )
        })?;
    }
    let file = File::create(path)
        .map_err(|e| format!("failed to create perfetto output {}: {e}", path.display()))?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer(&mut writer, trace)
        .map_err(|e| format!("failed to serialize perfetto trace {}: {e}", path.display()))?;
    writer
        .flush()
        .map_err(|e| format!("failed to flush perfetto output {}: {e}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_local_trace() -> LocalBenchTrace {
        LocalBenchTrace {
            duration_ms: 250,
            dsp_spans: vec![
                ScenarioSpanSample {
                    pipeline: "legacy",
                    name: "jitter_0ms_loss_0pct".to_owned(),
                    jitter_ms: 0,
                    loss_pct: 0.0,
                    timing: SpanTiming {
                        start_us: 0.0,
                        dur_us: 150.0,
                    },
                    snr_db: 72.5,
                    glitch_jumps: 0,
                    max_sample_jump: 0.02,
                    fec_recovered: 0,
                    deadman_entries: 0,
                    underruns: 0,
                    overruns: 0,
                    out_of_order_dropped: 0,
                    reordered_recovered: 0,
                    plc_frames: 0,
                    packets_sent: 50,
                    packets_dropped: 0,
                    ring_fill_samples: 1440,
                },
                ScenarioSpanSample {
                    pipeline: "fec",
                    name: "jitter_5ms_loss_1pct".to_owned(),
                    jitter_ms: 5,
                    loss_pct: 1.0,
                    timing: SpanTiming {
                        start_us: 150.0,
                        dur_us: 220.0,
                    },
                    snr_db: 45.2,
                    glitch_jumps: 2,
                    max_sample_jump: 0.11,
                    fec_recovered: 3,
                    deadman_entries: 1,
                    underruns: 0,
                    overruns: 0,
                    out_of_order_dropped: 0,
                    reordered_recovered: 4,
                    plc_frames: 0,
                    packets_sent: 50,
                    packets_dropped: 1,
                    ring_fill_samples: 1920,
                },
            ],
            glitch_events: vec![
                GlitchEventSample {
                    pipeline: "fec",
                    scenario: "jitter_5ms_loss_1pct".to_owned(),
                    kind: "glitch_jump",
                    ts_us: 260.0,
                    count: 2,
                    max_sample_jump: 0.11,
                },
                GlitchEventSample {
                    pipeline: "fec",
                    scenario: "jitter_5ms_loss_1pct".to_owned(),
                    kind: "deadman",
                    ts_us: 261.0,
                    count: 1,
                    max_sample_jump: 0.11,
                },
            ],
            quic_handshake: SpanTiming {
                start_us: 400.0,
                dur_us: 2_000.0,
            },
            quic_handshake_ms: 2.0,
            quic_ping_loop: SpanTiming {
                start_us: 2_400.0,
                dur_us: 1_500.0,
            },
            quic_rtt_p50_ms: 0.35,
            quic_rtt_p99_ms: 0.80,
            quic_ping_samples: vec![
                PingSample {
                    ts_us: 2_500.0,
                    rtt_ms: 0.30,
                },
                PingSample {
                    ts_us: 2_800.0,
                    rtt_ms: 0.40,
                },
            ],
            quic_burst: SpanTiming {
                start_us: 3_900.0,
                dur_us: 900.0,
            },
            quic_datagrams_sent: 50,
            quic_datagrams_received: 50,
            quic_datagrams_dropped: 0,
            quic_throughput_mib_per_sec: 48.0,
            discovery_runs: vec![DiscoveryRunSample {
                run_idx: 0,
                timing: SpanTiming {
                    start_us: 5_000.0,
                    dur_us: 12_000.0,
                },
                endpoint_count: 4,
                bluetooth_count: 1,
            }],
        }
    }

    #[test]
    fn local_bench_trace_emits_expected_tracks_spans_and_counters() {
        let trace = build_local_bench_trace(&sample_local_trace());
        let json = serde_json::to_value(&trace).expect("serialize local trace");
        assert_eq!(json["displayTimeUnit"], "ms");
        let events = json["traceEvents"].as_array().expect("traceEvents array");

        assert!(events.iter().any(|e| {
            e["ph"] == "M"
                && e["name"] == "process_name"
                && e["args"]["name"] == "IO Fabric Local Bench"
        }));
        for (tid, label) in [
            (1, "DSP Scenarios"),
            (2, "Glitches & Events"),
            (3, "QUIC Loopback"),
            (4, "Peripheral Discovery"),
        ] {
            assert!(events.iter().any(|e| {
                e["ph"] == "M"
                    && e["name"] == "thread_name"
                    && e["tid"] == tid
                    && e["args"]["name"] == label
            }));
        }

        let fec_span = events
            .iter()
            .find(|e| e["name"] == "fec:jitter_5ms_loss_1pct")
            .expect("fec span");
        assert_eq!(fec_span["ph"], "X");
        assert_eq!(fec_span["tid"], 1);
        assert_eq!(fec_span["args"]["fec_recovered"], 3);
        assert_eq!(fec_span["args"]["deadman_entries"], 1);
        assert_eq!(fec_span["args"]["ring_fill_samples"], 1920);

        let rtt_counters: Vec<&Value> = events
            .iter()
            .filter(|e| e["ph"] == "C" && e["name"] == "Loopback RTT")
            .collect();
        assert_eq!(rtt_counters.len(), 2);
        assert_eq!(rtt_counters[0]["args"]["ms"], 0.30);

        assert!(
            events
                .iter()
                .any(|e| e["ph"] == "C" && e["name"] == "DSP SNR" && e["args"]["db"] == 72.5)
        );
        assert!(
            events
                .iter()
                .any(|e| e["ph"] == "C" && e["name"] == "Glitch Jumps" && e["args"]["count"] == 2)
        );
        assert!(
            events
                .iter()
                .any(|e| e["ph"] == "i" && e["tid"] == 2 && e["args"]["kind"] == "deadman")
        );
    }

    #[test]
    fn live_peer_trace_emits_spans_and_counters_without_overlap() {
        let trace = build_live_peer_trace(&LivePeerBenchTrace {
            peer_addr: "127.0.0.1:45454".to_owned(),
            pinned: true,
            handshake: SpanTiming {
                start_us: 0.0,
                dur_us: 1_500.0,
            },
            handshake_ms: 1.5,
            rtt_probe_span: SpanTiming {
                start_us: 1_500.0,
                dur_us: 5_000.0,
            },
            rtt_samples: vec![
                PeerRttSample {
                    ts_us: 2_000.0,
                    rtt_ms: 0.4,
                },
                PeerRttSample {
                    ts_us: 4_000.0,
                    rtt_ms: 0.5,
                },
            ],
            dtx_burst_span: SpanTiming {
                start_us: 6_500.0,
                dur_us: 10_000.0,
            },
            dtx_burst_packets_sent: 2,
            dtx_burst_packets_failed: 0,
            dtx_burst_bytes_sent: 40,
            dtx_packets: vec![
                DtxPacketSample {
                    ts_us: 11_500.0,
                    interval_ms: 5.1,
                    jitter_ms: 0.1,
                },
                DtxPacketSample {
                    ts_us: 16_500.0,
                    interval_ms: 4.9,
                    jitter_ms: 0.1,
                },
            ],
        });

        let json = serde_json::to_value(&trace).expect("serialize live trace");
        let events = json["traceEvents"].as_array().expect("traceEvents array");
        assert!(events.iter().any(|e| {
            e["ph"] == "M"
                && e["name"] == "process_name"
                && e["args"]["name"] == "IO Fabric Live Peer Bench"
        }));

        let spans: Vec<(f64, f64)> = events
            .iter()
            .filter(|e| e["ph"] == "X" && e["tid"] == 1)
            .map(|e| (e["ts"].as_f64().unwrap(), e["dur"].as_f64().unwrap()))
            .collect();
        assert_eq!(spans.len(), 3);
        for pair in spans.windows(2) {
            assert!(
                pair[1].0 >= pair[0].0 + pair[0].1,
                "spans must not overlap: {pair:?}"
            );
        }

        assert_eq!(
            events
                .iter()
                .filter(|e| e["ph"] == "C" && e["name"] == "Peer RTT")
                .count(),
            2
        );
        assert_eq!(
            events
                .iter()
                .filter(|e| e["ph"] == "C" && e["name"] == "DTX Burst Interval")
                .count(),
            2
        );
        assert_eq!(
            events
                .iter()
                .filter(|e| e["ph"] == "C" && e["name"] == "DTX Burst Jitter")
                .count(),
            2
        );
    }

    #[test]
    fn write_trace_json_creates_parent_directories() {
        let dir = tempfile::tempdir().expect("tempdir");
        let out_path = dir.path().join("nested").join("bench.perfetto.json");
        let trace = build_local_bench_trace(&sample_local_trace());
        write_trace_json(&out_path, &trace).expect("write trace json");
        let bytes = fs::read(&out_path).expect("read written trace");
        let parsed: Value = serde_json::from_slice(&bytes).expect("valid JSON");
        assert!(parsed["traceEvents"].is_array());
    }
}
