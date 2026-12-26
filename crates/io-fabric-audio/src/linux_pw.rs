//! Native in-process Linux `PipeWire` audio backend (`pipewire = "=0.10.1"`, `v0_3_49`).
//!
//! Provides a real OS `Audio/Source` virtual microphone, live capture (including sink monitor),
//! and low-latency playback with zero `unsafe` code and zero subprocess spawns.

use crate::AudioError;
use pipewire as pw;
use pw::spa;
use std::cell::RefCell;
use std::fmt;
use std::io::Cursor;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use tokio::sync::Notify;

/// Default low-latency target (in milliseconds) for native `PipeWire` streams.
pub const DEFAULT_PIPEWIRE_LATENCY_MS: u32 = 5;

/// Default initial advertised output latency (in ms) for the virtual headphone sink
/// before remote `LinkFeedback` telemetry refines it.
pub const DEFAULT_VIRTUAL_SINK_LATENCY_MS: u32 = 240;

/// Default `PipeWire` node name for the virtual headphone sink.
pub const DEFAULT_VIRTUAL_SINK_NODE_NAME: &str = "io-fabric-headphones";

/// Default human-readable `PipeWire` description for the virtual headphone sink.
pub const DEFAULT_VIRTUAL_SINK_DESCRIPTION: &str = "IO Fabric Headphones";

/// Nanoseconds per millisecond for `SPA` latency parameter conversion.
const NS_PER_MS: u64 = 1_000_000;

/// Pre-allocated ring buffer duration in milliseconds for S16LE PCM exchange.
const RING_CAPACITY_MS: u64 = 60;
/// Minimum number of PCM frames allocated in the ring buffer.
const MIN_RING_FRAMES: u64 = 240;
/// Minimum byte capacity allocated in the ring buffer.
const MIN_RING_BYTES: usize = 4096;
/// Maximum time `spawn` waits for the `PipeWire` thread to register a node ID.
const STARTUP_TIMEOUT: Duration = Duration::from_secs(3);
/// Bytes per signed 16-bit little-endian PCM sample.
const S16LE_SAMPLE_BYTES: usize = 2;

/// Pre-allocated bounded circular byte buffer for lock-light RT callback exchange.
///
/// Drops on overflow are always rounded up to the frame `stride` so interleaved `S16LE`
/// channel alignment is preserved.
struct PcmByteRing {
    buf: Vec<u8>,
    read_pos: usize,
    len: usize,
    stride: usize,
    closed: bool,
}

impl PcmByteRing {
    fn new(capacity_bytes: usize, stride: usize) -> Self {
        let aligned_cap = capacity_bytes
            .max(stride)
            .checked_div(stride)
            .map_or(capacity_bytes, |frames| frames * stride);
        Self {
            buf: vec![0u8; aligned_cap],
            read_pos: 0,
            len: 0,
            stride: stride.max(1),
            closed: false,
        }
    }

    #[cfg(test)]
    fn capacity(&self) -> usize {
        self.buf.len()
    }

    fn push(&mut self, src: &[u8]) {
        if self.closed || src.is_empty() {
            return;
        }
        let cap = self.buf.len();
        if cap == 0 {
            return;
        }

        if src.len() >= cap {
            let excess = src.len() - cap;
            let drop_bytes = excess.div_ceil(self.stride) * self.stride;
            if drop_bytes >= src.len() {
                self.read_pos = 0;
                self.len = 0;
                return;
            }
            let keep = &src[drop_bytes..];
            self.read_pos = 0;
            self.len = keep.len();
            self.buf[..keep.len()].copy_from_slice(keep);
            return;
        }

        if self.len + src.len() > cap {
            let overflow = self.len + src.len() - cap;
            let drop_old = (overflow.div_ceil(self.stride) * self.stride).min(self.len);
            self.read_pos = (self.read_pos + drop_old) % cap;
            self.len -= drop_old;
        }

        let write_pos = (self.read_pos + self.len) % cap;
        let first = src.len().min(cap - write_pos);
        self.buf[write_pos..write_pos + first].copy_from_slice(&src[..first]);
        if first < src.len() {
            let second = src.len() - first;
            self.buf[..second].copy_from_slice(&src[first..]);
        }
        self.len += src.len();
    }

    fn pop_into(&mut self, dst: &mut [u8]) -> usize {
        let to_copy = dst.len().min(self.len);
        if to_copy == 0 {
            return 0;
        }
        let cap = self.buf.len();
        let first = to_copy.min(cap - self.read_pos);
        dst[..first].copy_from_slice(&self.buf[self.read_pos..self.read_pos + first]);
        if first < to_copy {
            let second = to_copy - first;
            dst[first..to_copy].copy_from_slice(&self.buf[..second]);
        }
        self.read_pos = (self.read_pos + to_copy) % cap;
        self.len -= to_copy;
        to_copy
    }

    fn mark_closed(&mut self) {
        self.closed = true;
    }
}

/// Validates sample rate and channel count against `SPA` limits.
fn validate_audio_params(sample_rate_hz: u32, channels: u8) -> Result<(), AudioError> {
    if sample_rate_hz == 0 {
        return Err(AudioError::Backend("sample_rate_hz must be > 0".into()));
    }
    if channels == 0 || usize::from(channels) > spa::param::audio::MAX_CHANNELS {
        return Err(AudioError::Backend(format!(
            "channels must be in 1..={}",
            spa::param::audio::MAX_CHANNELS
        )));
    }
    Ok(())
}

/// Validates a `PipeWire` node name for virtual microphone creation.
fn validate_node_name(node_name: &str) -> Result<(), AudioError> {
    if node_name.is_empty() {
        return Err(AudioError::Backend("node_name must not be empty".into()));
    }
    Ok(())
}

fn frame_stride_bytes(channels: u8) -> usize {
    usize::from(channels) * S16LE_SAMPLE_BYTES
}

fn quantum_frames(sample_rate_hz: u32, latency_ms: u32) -> usize {
    ((u64::from(sample_rate_hz) * u64::from(latency_ms)) / 1000).max(1) as usize
}

fn ring_capacity_bytes(sample_rate_hz: u32, channels: u8) -> usize {
    let stride = frame_stride_bytes(channels);
    let frames =
        ((u64::from(sample_rate_hz) * RING_CAPACITY_MS) / 1000).max(MIN_RING_FRAMES) as usize;
    let min_frames = MIN_RING_BYTES.div_ceil(stride);
    frames.max(min_frames) * stride
}

/// Formats a `PipeWire` `node.latency` fraction string (e.g. `"240/48000"`).
fn latency_fraction(sample_rate_hz: u32, latency_ms: u32) -> String {
    let frames = quantum_frames(sample_rate_hz, latency_ms);
    format!("{frames}/{sample_rate_hz}")
}

/// Serializes an `S16LE` `SPA` `EnumFormat` audio parameter `Pod`.
fn build_audio_format_pod(sample_rate_hz: u32, channels: u8) -> Result<Vec<u8>, AudioError> {
    validate_audio_params(sample_rate_hz, channels)?;
    let mut info = spa::param::audio::AudioInfoRaw::new();
    info.set_format(spa::param::audio::AudioFormat::S16LE);
    info.set_rate(sample_rate_hz);
    info.set_channels(u32::from(channels));
    let mut pos = [0u32; spa::param::audio::MAX_CHANNELS];
    match channels {
        1 => {
            pos[0] = spa::sys::SPA_AUDIO_CHANNEL_MONO;
            info.set_position(pos);
        }
        2 => {
            pos[0] = spa::sys::SPA_AUDIO_CHANNEL_FL;
            pos[1] = spa::sys::SPA_AUDIO_CHANNEL_FR;
            info.set_position(pos);
        }
        _ => {
            info.set_flags(spa::param::audio::AudioInfoRawFlags::UNPOSITIONED);
        }
    }
    let obj = spa::pod::Object {
        type_: spa::utils::SpaTypes::ObjectParamFormat.as_raw(),
        id: spa::param::ParamType::EnumFormat.as_raw(),
        properties: info.into(),
    };
    let (cursor, _) = spa::pod::serialize::PodSerializer::serialize(
        Cursor::new(Vec::new()),
        &spa::pod::Value::Object(obj),
    )
    .map_err(|err| AudioError::Backend(format!("serialize SPA audio format pod: {err:?}")))?;
    Ok(cursor.into_inner())
}

fn latency_ns(latency_ms: u32) -> i64 {
    // u32::MAX * 1_000_000 (~4.29e15) fits comfortably inside i64::MAX (~9.22e18).
    i64::try_from(u64::from(latency_ms).saturating_mul(NS_PER_MS)).unwrap_or(i64::MAX)
}

/// Serializes a `SPA` `Latency` parameter `Pod` for a given stream direction.
fn build_latency_pod(
    direction: spa::utils::Direction,
    latency_ms: u32,
) -> Result<Vec<u8>, AudioError> {
    let ns = latency_ns(latency_ms);
    let obj = spa::pod::Object {
        type_: spa::utils::SpaTypes::ObjectParamLatency.as_raw(),
        id: spa::param::ParamType::Latency.as_raw(),
        properties: vec![
            spa::pod::Property::new(
                spa::sys::SPA_PARAM_LATENCY_direction,
                spa::pod::Value::Id(spa::utils::Id(direction.as_raw())),
            ),
            spa::pod::Property::new(
                spa::sys::SPA_PARAM_LATENCY_minQuantum,
                spa::pod::Value::Float(0.0),
            ),
            spa::pod::Property::new(
                spa::sys::SPA_PARAM_LATENCY_maxQuantum,
                spa::pod::Value::Float(0.0),
            ),
            spa::pod::Property::new(spa::sys::SPA_PARAM_LATENCY_minRate, spa::pod::Value::Int(0)),
            spa::pod::Property::new(spa::sys::SPA_PARAM_LATENCY_maxRate, spa::pod::Value::Int(0)),
            spa::pod::Property::new(spa::sys::SPA_PARAM_LATENCY_minNs, spa::pod::Value::Long(ns)),
            spa::pod::Property::new(spa::sys::SPA_PARAM_LATENCY_maxNs, spa::pod::Value::Long(ns)),
        ],
    };
    let (cursor, _) = spa::pod::serialize::PodSerializer::serialize(
        Cursor::new(Vec::new()),
        &spa::pod::Value::Object(obj),
    )
    .map_err(|err| AudioError::Backend(format!("serialize SPA latency pod: {err:?}")))?;
    Ok(cursor.into_inner())
}

/// Serializes a `SPA` `ProcessLatency` parameter `Pod` with fixed nanosecond delay.
fn build_process_latency_pod(latency_ms: u32) -> Result<Vec<u8>, AudioError> {
    let ns = latency_ns(latency_ms);
    let obj = spa::pod::Object {
        type_: spa::utils::SpaTypes::ObjectParamProcessLatency.as_raw(),
        id: spa::param::ParamType::ProcessLatency.as_raw(),
        properties: vec![
            spa::pod::Property::new(
                spa::sys::SPA_PARAM_PROCESS_LATENCY_quantum,
                spa::pod::Value::Float(0.0),
            ),
            spa::pod::Property::new(
                spa::sys::SPA_PARAM_PROCESS_LATENCY_rate,
                spa::pod::Value::Int(0),
            ),
            spa::pod::Property::new(
                spa::sys::SPA_PARAM_PROCESS_LATENCY_ns,
                spa::pod::Value::Long(ns),
            ),
        ],
    };
    let (cursor, _) = spa::pod::serialize::PodSerializer::serialize(
        Cursor::new(Vec::new()),
        &spa::pod::Value::Object(obj),
    )
    .map_err(|err| AudioError::Backend(format!("serialize SPA process latency pod: {err:?}")))?;
    Ok(cursor.into_inner())
}

fn build_virtual_mic_props(
    node_name: &str,
    description: &str,
    sample_rate_hz: u32,
) -> pw::properties::PropertiesBox {
    let latency = latency_fraction(sample_rate_hz, DEFAULT_PIPEWIRE_LATENCY_MS);
    pw::properties::properties! {
        *pw::keys::MEDIA_TYPE => "Audio",
        *pw::keys::MEDIA_CLASS => "Audio/Source",
        *pw::keys::NODE_NAME => node_name,
        *pw::keys::NODE_DESCRIPTION => description,
        *pw::keys::NODE_LATENCY => latency,
        *pw::keys::NODE_VIRTUAL => "true",
        *pw::keys::NODE_AUTOCONNECT => "false",
    }
}

fn build_virtual_sink_props(
    node_name: &str,
    description: &str,
    sample_rate_hz: u32,
    channels: u8,
    initial_latency_ms: u32,
) -> pw::properties::PropertiesBox {
    let latency = latency_fraction(sample_rate_hz, DEFAULT_PIPEWIRE_LATENCY_MS);
    let internal_latency_ns = latency_ns(initial_latency_ms).to_string();
    let mut props = pw::properties::properties! {
        *pw::keys::MEDIA_TYPE => "Audio",
        *pw::keys::MEDIA_CLASS => "Audio/Sink",
        *pw::keys::NODE_NAME => node_name,
        *pw::keys::NODE_DESCRIPTION => description,
        *pw::keys::NODE_LATENCY => latency,
        *pw::keys::NODE_VIRTUAL => "true",
        *pw::keys::NODE_AUTOCONNECT => "false",
        "latency.internal.ns" => internal_latency_ns,
    };
    match channels {
        1 => props.insert("audio.position", "MONO"),
        2 => props.insert("audio.position", "FL,FR"),
        _ => {}
    }
    props
}

fn build_capture_props(
    target: Option<&str>,
    capture_sink_monitor: bool,
    sample_rate_hz: u32,
) -> pw::properties::PropertiesBox {
    let latency = latency_fraction(sample_rate_hz, DEFAULT_PIPEWIRE_LATENCY_MS);
    let mut props = pw::properties::properties! {
        *pw::keys::MEDIA_TYPE => "Audio",
        *pw::keys::MEDIA_CATEGORY => "Capture",
        *pw::keys::MEDIA_ROLE => "Music",
        *pw::keys::NODE_LATENCY => latency,
    };
    if capture_sink_monitor {
        props.insert(*pw::keys::STREAM_CAPTURE_SINK, "true");
    }
    if let Some(target_name) = target {
        props.insert(*pw::keys::TARGET_OBJECT, target_name);
    }
    props
}

fn build_playback_props(
    target: Option<&str>,
    sample_rate_hz: u32,
) -> pw::properties::PropertiesBox {
    let latency = latency_fraction(sample_rate_hz, DEFAULT_PIPEWIRE_LATENCY_MS);
    let mut props = pw::properties::properties! {
        *pw::keys::MEDIA_TYPE => "Audio",
        *pw::keys::MEDIA_CATEGORY => "Playback",
        *pw::keys::MEDIA_ROLE => "Music",
        *pw::keys::NODE_LATENCY => latency,
    };
    if let Some(target_name) = target {
        props.insert(*pw::keys::TARGET_OBJECT, target_name);
    }
    props
}

enum LoopCommand {
    Quit,
    UpdateLatencyMs {
        latency_ms: u32,
        reply: SyncSender<Result<(), String>>,
    },
}

/// Owned handle to a dedicated `PipeWire` main-loop thread with clean shutdown on `close` or `Drop`.
struct PipeWireThreadHandle {
    cmd_tx: Option<pw::channel::Sender<LoopCommand>>,
    thread: Option<JoinHandle<()>>,
}

impl PipeWireThreadHandle {
    fn clone_sender(&self) -> Option<pw::channel::Sender<LoopCommand>> {
        self.cmd_tx.clone()
    }

    async fn close(mut self) {
        if let Some(tx) = self.cmd_tx.take() {
            let _ = tx.send(LoopCommand::Quit);
        }
        if let Some(handle) = self.thread.take() {
            let _ = tokio::task::spawn_blocking(move || {
                let _ = handle.join();
            })
            .await;
        }
    }
}

impl Drop for PipeWireThreadHandle {
    fn drop(&mut self) {
        if let Some(tx) = self.cmd_tx.take() {
            let _ = tx.send(LoopCommand::Quit);
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

struct StreamSpec {
    thread_name: &'static str,
    stream_name: String,
    direction: spa::utils::Direction,
    flags: pw::stream::StreamFlags,
    sample_rate_hz: u32,
    channels: u8,
    pod_bytes: Vec<u8>,
    initial_latency_pod_bytes: Option<Vec<u8>>,
    initial_direction_latency_pod_bytes: Option<Vec<u8>>,
    props_kind: StreamPropsKind,
}

enum StreamPropsKind {
    VirtualMic {
        node_name: String,
        description: String,
    },
    VirtualSink {
        node_name: String,
        description: String,
        initial_latency_ms: u32,
    },
    Capture {
        target: Option<String>,
        capture_sink_monitor: bool,
    },
    Playback {
        target: Option<String>,
    },
}

impl StreamPropsKind {
    fn into_properties(self, sample_rate_hz: u32, channels: u8) -> pw::properties::PropertiesBox {
        match self {
            Self::VirtualMic {
                node_name,
                description,
            } => build_virtual_mic_props(&node_name, &description, sample_rate_hz),
            Self::VirtualSink {
                node_name,
                description,
                initial_latency_ms,
            } => build_virtual_sink_props(
                &node_name,
                &description,
                sample_rate_hz,
                channels,
                initial_latency_ms,
            ),
            Self::Capture {
                target,
                capture_sink_monitor,
            } => build_capture_props(target.as_deref(), capture_sink_monitor, sample_rate_hz),
            Self::Playback { target } => build_playback_props(target.as_deref(), sample_rate_hz),
        }
    }
}

fn apply_stream_latency(
    stream_weak: &pw::stream::StreamWeak,
    latency_ms: u32,
) -> Result<(), String> {
    let stream = stream_weak
        .upgrade()
        .ok_or_else(|| "PipeWire stream dropped".to_owned())?;
    let proc_bytes = build_process_latency_pod(latency_ms).map_err(|err| err.to_string())?;
    let lat_bytes = build_latency_pod(spa::utils::Direction::Input, latency_ms)
        .map_err(|err| err.to_string())?;
    let proc_pod = spa::pod::Pod::from_bytes(&proc_bytes)
        .ok_or_else(|| "invalid serialized SPA process latency pod".to_owned())?;
    let lat_pod = spa::pod::Pod::from_bytes(&lat_bytes)
        .ok_or_else(|| "invalid serialized SPA latency pod".to_owned())?;
    let mut params = [proc_pod, lat_pod];
    stream
        .update_params(&mut params)
        .map_err(|err| format!("update PipeWire latency params: {err}"))
}

fn mark_stream_closed(
    ring: &Arc<Mutex<PcmByteRing>>,
    closed: &Arc<AtomicBool>,
    notify: Option<&Arc<Notify>>,
) {
    closed.store(true, Ordering::Release);
    ring.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .mark_closed();
    if let Some(n) = notify {
        n.notify_waiters();
    }
}

fn send_ready(
    slot: &RefCell<Option<SyncSender<Result<u32, String>>>>,
    result: Result<u32, String>,
) {
    if let Some(tx) = slot.borrow_mut().take() {
        let _ = tx.send(result);
    }
}

fn fill_output_buffer(
    stream: &pw::stream::Stream,
    ring: &Arc<Mutex<PcmByteRing>>,
    stride: usize,
    default_quantum_frames: usize,
) {
    let Some(mut buffer) = stream.dequeue_buffer() else {
        return;
    };
    let requested_frames = usize::try_from(buffer.requested()).unwrap_or(0);
    let datas = buffer.datas_mut();
    let Some(data) = datas.first_mut() else {
        return;
    };
    let Some(slice) = data.data() else {
        return;
    };
    let max_frames = slice.len() / stride;
    let target_frames = if requested_frames > 0 {
        requested_frames.min(max_frames)
    } else {
        default_quantum_frames.min(max_frames)
    };
    let n_bytes = target_frames * stride;
    if let Ok(mut guard) = ring.try_lock() {
        let copied = guard.pop_into(&mut slice[..n_bytes]);
        if copied < n_bytes {
            slice[copied..n_bytes].fill(0);
        }
    } else {
        slice[..n_bytes].fill(0);
    }
    let chunk = data.chunk_mut();
    *chunk.offset_mut() = 0;
    *chunk.stride_mut() = stride as i32;
    *chunk.size_mut() = n_bytes as u32;
}

fn drain_input_buffer(
    stream: &pw::stream::Stream,
    ring: &Arc<Mutex<PcmByteRing>>,
    notify: &Arc<Notify>,
) {
    let Some(mut buffer) = stream.dequeue_buffer() else {
        return;
    };
    let datas = buffer.datas_mut();
    let Some(data) = datas.first_mut() else {
        return;
    };
    let offset = data.chunk().offset() as usize;
    let size = data.chunk().size() as usize;
    let Some(slice) = data.data() else {
        return;
    };
    if size == 0 || offset >= slice.len() {
        return;
    }
    let end = offset.saturating_add(size).min(slice.len());
    if let Ok(mut guard) = ring.try_lock() {
        guard.push(&slice[offset..end]);
        drop(guard);
        notify.notify_one();
    }
}

fn spawn_pw_stream(
    spec: StreamSpec,
    ring: Arc<Mutex<PcmByteRing>>,
    closed: Arc<AtomicBool>,
    notify: Option<Arc<Notify>>,
) -> Result<(u32, PipeWireThreadHandle), AudioError> {
    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<u32, String>>(1);
    let (cmd_tx, cmd_rx) = pw::channel::channel::<LoopCommand>();
    let stride = frame_stride_bytes(spec.channels);
    let default_quantum_frames = quantum_frames(spec.sample_rate_hz, DEFAULT_PIPEWIRE_LATENCY_MS);

    let thread_name = spec.thread_name;
    let handle = thread::Builder::new()
        .name(thread_name.to_owned())
        .spawn(move || {
            let ready_slot = Rc::new(RefCell::new(Some(ready_tx)));
            let result = run_pw_loop(
                spec,
                stride,
                default_quantum_frames,
                &ring,
                &closed,
                notify.as_ref(),
                cmd_rx,
                &ready_slot,
            );
            if let Err(err) = result {
                send_ready(&ready_slot, Err(err));
            }
            mark_stream_closed(&ring, &closed, notify.as_ref());
        })
        .map_err(|err| AudioError::Backend(format!("spawn {thread_name} thread: {err}")))?;

    match ready_rx.recv_timeout(STARTUP_TIMEOUT) {
        Ok(Ok(node_id)) => Ok((
            node_id,
            PipeWireThreadHandle {
                cmd_tx: Some(cmd_tx),
                thread: Some(handle),
            },
        )),
        Ok(Err(msg)) => {
            let _ = cmd_tx.send(LoopCommand::Quit);
            let _ = handle.join();
            Err(AudioError::Backend(msg))
        }
        Err(err) => {
            let _ = cmd_tx.send(LoopCommand::Quit);
            Err(AudioError::Backend(format!(
                "{thread_name} startup failed: {err}"
            )))
        }
    }
}

type ReadySlot = Rc<RefCell<Option<SyncSender<Result<u32, String>>>>>;

#[allow(clippy::too_many_arguments)]
fn run_pw_loop(
    spec: StreamSpec,
    stride: usize,
    default_quantum_frames: usize,
    ring: &Arc<Mutex<PcmByteRing>>,
    closed: &Arc<AtomicBool>,
    notify: Option<&Arc<Notify>>,
    cmd_rx: pw::channel::Receiver<LoopCommand>,
    ready_slot: &ReadySlot,
) -> Result<(), String> {
    pw::init();

    let mainloop =
        pw::main_loop::MainLoopRc::new(None).map_err(|err| format!("create main loop: {err}"))?;
    let context = pw::context::ContextRc::new(&mainloop, None)
        .map_err(|err| format!("create PipeWire context: {err}"))?;
    let core = context
        .connect_rc(None)
        .map_err(|err| format!("connect PipeWire core: {err}"))?;

    let props = spec
        .props_kind
        .into_properties(spec.sample_rate_hz, spec.channels);
    let stream = pw::stream::StreamRc::new(core, &spec.stream_name, props)
        .map_err(|err| format!("create PipeWire stream: {err}"))?;

    let _cmd_attached = cmd_rx.attach(mainloop.loop_(), {
        let ml = mainloop.clone();
        let stream_weak = stream.downgrade();
        move |cmd| match cmd {
            LoopCommand::Quit => ml.quit(),
            LoopCommand::UpdateLatencyMs { latency_ms, reply } => {
                let result = apply_stream_latency(&stream_weak, latency_ms);
                let _ = reply.send(result);
            }
        }
    });

    let ring_state = Arc::clone(ring);
    let closed_state = Arc::clone(closed);
    let notify_state = notify.cloned();
    let ready_state = Rc::clone(ready_slot);
    let ml_state = mainloop.clone();

    let ring_proc = Arc::clone(ring);
    let notify_proc = notify.cloned();
    let direction = spec.direction;

    let _listener = stream
        .add_local_listener_with_user_data(())
        .state_changed(move |stream, (), _old, new_state| match new_state {
            pw::stream::StreamState::Error(msg) => {
                let err_msg = format!("PipeWire stream error: {msg}");
                send_ready(&ready_state, Err(err_msg));
                mark_stream_closed(&ring_state, &closed_state, notify_state.as_ref());
                ml_state.quit();
            }
            pw::stream::StreamState::Paused | pw::stream::StreamState::Streaming => {
                let node_id = stream.node_id();
                if node_id != spa::sys::SPA_ID_INVALID {
                    send_ready(&ready_state, Ok(node_id));
                }
            }
            pw::stream::StreamState::Unconnected | pw::stream::StreamState::Connecting => {}
        })
        .process(move |stream, ()| match direction {
            spa::utils::Direction::Output => {
                fill_output_buffer(stream, &ring_proc, stride, default_quantum_frames);
            }
            spa::utils::Direction::Input => {
                if let Some(ref n) = notify_proc {
                    drain_input_buffer(stream, &ring_proc, n);
                }
            }
            _ => {}
        })
        .register()
        .map_err(|err| format!("register stream listener: {err}"))?;

    let format_pod = spa::pod::Pod::from_bytes(&spec.pod_bytes)
        .ok_or_else(|| "invalid serialized SPA audio format pod".to_owned())?;
    let latency_pod = match spec.initial_latency_pod_bytes.as_deref() {
        Some(bytes) => Some(
            spa::pod::Pod::from_bytes(bytes)
                .ok_or_else(|| "invalid serialized SPA process latency pod".to_owned())?,
        ),
        None => None,
    };
    let mut params_vec = Vec::with_capacity(3);
    params_vec.push(format_pod);
    if let Some(lp) = latency_pod {
        params_vec.push(lp);
    }
    let dir_latency_pod = match spec.initial_direction_latency_pod_bytes.as_deref() {
        Some(bytes) => Some(
            spa::pod::Pod::from_bytes(bytes)
                .ok_or_else(|| "invalid serialized SPA latency pod".to_owned())?,
        ),
        None => None,
    };
    if let Some(dlp) = dir_latency_pod {
        params_vec.push(dlp);
    }
    stream
        .connect(spec.direction, None, spec.flags, &mut params_vec)
        .map_err(|err| format!("connect PipeWire stream: {err}"))?;

    let initial_node_id = stream.node_id();
    if initial_node_id != spa::sys::SPA_ID_INVALID {
        send_ready(ready_slot, Ok(initial_node_id));
    }

    mainloop.run();

    mark_stream_closed(ring, closed, notify);
    let _ = stream.disconnect();
    Ok(())
}

/// Native in-process `PipeWire` virtual microphone exposing a real OS `Audio/Source`.
pub struct NativeVirtualMic {
    node_name: String,
    node_id: u32,
    ring: Arc<Mutex<PcmByteRing>>,
    closed: Arc<AtomicBool>,
    worker: PipeWireThreadHandle,
}

impl fmt::Debug for NativeVirtualMic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeVirtualMic")
            .field("node_name", &self.node_name)
            .field("node_id", &self.node_id)
            .field("closed", &self.closed.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl NativeVirtualMic {
    /// Spawn a native in-process `PipeWire` virtual microphone node (`Audio/Source`).
    pub fn spawn(
        node_name: &str,
        description: &str,
        sample_rate_hz: u32,
        channels: u8,
    ) -> Result<Self, AudioError> {
        validate_node_name(node_name)?;
        let pod_bytes = build_audio_format_pod(sample_rate_hz, channels)?;
        let stride = frame_stride_bytes(channels);
        let ring = Arc::new(Mutex::new(PcmByteRing::new(
            ring_capacity_bytes(sample_rate_hz, channels),
            stride,
        )));
        let closed = Arc::new(AtomicBool::new(false));
        let spec = StreamSpec {
            thread_name: "io-fabric-pw-vmic",
            stream_name: node_name.to_owned(),
            direction: spa::utils::Direction::Output,
            flags: pw::stream::StreamFlags::MAP_BUFFERS | pw::stream::StreamFlags::RT_PROCESS,
            sample_rate_hz,
            channels,
            pod_bytes,
            initial_latency_pod_bytes: None,
            initial_direction_latency_pod_bytes: None,
            props_kind: StreamPropsKind::VirtualMic {
                node_name: node_name.to_owned(),
                description: description.to_owned(),
            },
        };
        let (node_id, worker) =
            spawn_pw_stream(spec, Arc::clone(&ring), Arc::clone(&closed), None)?;
        Ok(Self {
            node_name: node_name.to_owned(),
            node_id,
            ring,
            closed,
            worker,
        })
    }

    /// `PipeWire` node name exposed to OS apps.
    #[must_use]
    pub fn node_name(&self) -> &str {
        &self.node_name
    }

    /// `PipeWire` registry node ID assigned to this virtual microphone.
    #[must_use]
    pub const fn node_id(&self) -> u32 {
        self.node_id
    }

    /// Write raw interleaved `S16LE` PCM bytes into the virtual microphone ring buffer.
    pub fn write_pcm(&mut self, bytes: &[u8]) -> Result<(), AudioError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(AudioError::Backend("PipeWire output stream closed".into()));
        }
        self.ring
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(bytes);
        Ok(())
    }

    /// Cleanly stop the `PipeWire` loop and wait for its thread to exit.
    pub async fn close(self) {
        self.worker.close().await;
    }
}

/// Cloneable handle for dynamically updating a [`NativeVirtualSink`]'s advertised
/// `PipeWire` output latency from another task without interrupting `read_exact`.
#[derive(Clone)]
pub struct NativeVirtualSinkLatencyControl {
    cmd_tx: Option<pw::channel::Sender<LoopCommand>>,
    reported_latency_ms: Arc<AtomicU32>,
    closed: Arc<AtomicBool>,
}

impl fmt::Debug for NativeVirtualSinkLatencyControl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeVirtualSinkLatencyControl")
            .field(
                "reported_latency_ms",
                &self.reported_latency_ms.load(Ordering::Relaxed),
            )
            .field("closed", &self.closed.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl NativeVirtualSinkLatencyControl {
    /// Currently advertised output latency in milliseconds.
    #[must_use]
    pub fn reported_latency_ms(&self) -> u32 {
        self.reported_latency_ms.load(Ordering::Acquire)
    }

    /// Dynamically update the advertised output latency (`SPA_PARAM_ProcessLatency` and
    /// `SPA_PARAM_Latency` for `Direction::Input`) live without recreating the `PipeWire` stream.
    ///
    /// Note: `pipewire = "=0.10.1"` does not wrap `pw_stream_update_properties`, so the initial
    /// `latency.internal.ns` node property stays fixed while both SPA latency parameters update
    /// live and propagate to connected upstream playback streams.
    pub fn set_reported_latency_ms(&self, latency_ms: u32) -> Result<(), AudioError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(AudioError::Backend("PipeWire virtual sink closed".into()));
        }
        let tx = self
            .cmd_tx
            .as_ref()
            .ok_or_else(|| AudioError::Backend("PipeWire virtual sink closed".into()))?;
        let (reply_tx, reply_rx) = mpsc::sync_channel::<Result<(), String>>(1);
        tx.send(LoopCommand::UpdateLatencyMs {
            latency_ms,
            reply: reply_tx,
        })
        .map_err(|_| AudioError::Backend("PipeWire main loop channel closed".into()))?;
        match reply_rx.recv_timeout(STARTUP_TIMEOUT) {
            Ok(Ok(())) => {
                self.reported_latency_ms
                    .store(latency_ms, Ordering::Release);
                Ok(())
            }
            Ok(Err(msg)) => Err(AudioError::Backend(msg)),
            Err(err) => Err(AudioError::Backend(format!(
                "PipeWire virtual sink latency update failed: {err}"
            ))),
        }
    }
}

/// Native in-process `PipeWire` virtual headphone sink exposing a real OS `Audio/Sink`
/// with dynamically adjustable output latency (`SPA_PARAM_ProcessLatency`) for lip-sync.
pub struct NativeVirtualSink {
    node_name: String,
    node_id: u32,
    reported_latency_ms: Arc<AtomicU32>,
    ring: Arc<Mutex<PcmByteRing>>,
    notify: Arc<Notify>,
    closed: Arc<AtomicBool>,
    worker: PipeWireThreadHandle,
}

impl fmt::Debug for NativeVirtualSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeVirtualSink")
            .field("node_name", &self.node_name)
            .field("node_id", &self.node_id)
            .field(
                "reported_latency_ms",
                &self.reported_latency_ms.load(Ordering::Relaxed),
            )
            .field("closed", &self.closed.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl NativeVirtualSink {
    /// Spawn a native in-process `PipeWire` virtual headphone sink (`Audio/Sink`).
    pub fn spawn(
        node_name: &str,
        description: &str,
        sample_rate_hz: u32,
        channels: u8,
        initial_latency_ms: u32,
    ) -> Result<Self, AudioError> {
        validate_node_name(node_name)?;
        let pod_bytes = build_audio_format_pod(sample_rate_hz, channels)?;
        let latency_pod_bytes = build_process_latency_pod(initial_latency_ms)?;
        let dir_latency_pod_bytes =
            build_latency_pod(spa::utils::Direction::Input, initial_latency_ms)?;
        let stride = frame_stride_bytes(channels);
        let ring = Arc::new(Mutex::new(PcmByteRing::new(
            ring_capacity_bytes(sample_rate_hz, channels),
            stride,
        )));
        let notify = Arc::new(Notify::new());
        let closed = Arc::new(AtomicBool::new(false));
        let spec = StreamSpec {
            thread_name: "io-fabric-pw-vsink",
            stream_name: node_name.to_owned(),
            direction: spa::utils::Direction::Input,
            flags: pw::stream::StreamFlags::MAP_BUFFERS | pw::stream::StreamFlags::RT_PROCESS,
            sample_rate_hz,
            channels,
            pod_bytes,
            initial_latency_pod_bytes: Some(latency_pod_bytes),
            initial_direction_latency_pod_bytes: Some(dir_latency_pod_bytes),
            props_kind: StreamPropsKind::VirtualSink {
                node_name: node_name.to_owned(),
                description: description.to_owned(),
                initial_latency_ms,
            },
        };
        let (node_id, worker) = spawn_pw_stream(
            spec,
            Arc::clone(&ring),
            Arc::clone(&closed),
            Some(Arc::clone(&notify)),
        )?;
        Ok(Self {
            node_name: node_name.to_owned(),
            node_id,
            reported_latency_ms: Arc::new(AtomicU32::new(initial_latency_ms)),
            ring,
            notify,
            closed,
            worker,
        })
    }

    /// `PipeWire` node name exposed to OS apps.
    #[must_use]
    pub fn node_name(&self) -> &str {
        &self.node_name
    }

    /// `PipeWire` registry node ID assigned to this virtual sink.
    #[must_use]
    pub const fn node_id(&self) -> u32 {
        self.node_id
    }

    /// Currently advertised output latency in milliseconds.
    #[must_use]
    pub fn reported_latency_ms(&self) -> u32 {
        self.reported_latency_ms.load(Ordering::Acquire)
    }

    /// Return a cloneable handle for live latency updates while another task owns `read_exact`.
    #[must_use]
    pub fn latency_control(&self) -> NativeVirtualSinkLatencyControl {
        NativeVirtualSinkLatencyControl {
            cmd_tx: self.worker.clone_sender(),
            reported_latency_ms: Arc::clone(&self.reported_latency_ms),
            closed: Arc::clone(&self.closed),
        }
    }

    /// Dynamically update the advertised output latency (`SPA_PARAM_ProcessLatency` and
    /// `SPA_PARAM_Latency` for `Direction::Input`) live without recreating the `PipeWire` stream.
    ///
    /// Note: `pipewire = "=0.10.1"` does not wrap `pw_stream_update_properties`, so the initial
    /// `latency.internal.ns` node property stays fixed while both SPA latency parameters update
    /// live and propagate to connected upstream playback streams.
    pub fn set_reported_latency_ms(&self, latency_ms: u32) -> Result<(), AudioError> {
        self.latency_control().set_reported_latency_ms(latency_ms)
    }

    /// Read exactly `buf.len()` bytes of raw interleaved `S16LE` PCM written by OS apps.
    pub async fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), AudioError> {
        let mut filled = 0usize;
        while filled < buf.len() {
            // Register notification interest before locking the ring to avoid lost wakeups.
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            let copied = self
                .ring
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .pop_into(&mut buf[filled..]);
            filled += copied;
            if filled == buf.len() {
                return Ok(());
            }
            if self.closed.load(Ordering::Acquire) {
                return Err(AudioError::Backend("PipeWire virtual sink closed".into()));
            }
            notified.await;
        }
        Ok(())
    }

    /// Cleanly stop the `PipeWire` loop and wait for its thread to exit.
    pub async fn close(self) {
        self.worker.close().await;
    }
}

/// Native in-process `PipeWire` audio capture stream (mic source or sink monitor).
pub struct NativeAudioCapture {
    node_id: u32,
    ring: Arc<Mutex<PcmByteRing>>,
    notify: Arc<Notify>,
    closed: Arc<AtomicBool>,
    worker: PipeWireThreadHandle,
}

impl fmt::Debug for NativeAudioCapture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeAudioCapture")
            .field("node_id", &self.node_id)
            .field("closed", &self.closed.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl NativeAudioCapture {
    /// Start capturing raw interleaved `S16LE` PCM from `target` (or default source/monitor).
    pub fn spawn(
        target: Option<&str>,
        capture_sink_monitor: bool,
        sample_rate_hz: u32,
        channels: u8,
    ) -> Result<Self, AudioError> {
        let pod_bytes = build_audio_format_pod(sample_rate_hz, channels)?;
        let stride = frame_stride_bytes(channels);
        let ring = Arc::new(Mutex::new(PcmByteRing::new(
            ring_capacity_bytes(sample_rate_hz, channels),
            stride,
        )));
        let notify = Arc::new(Notify::new());
        let closed = Arc::new(AtomicBool::new(false));
        let spec = StreamSpec {
            thread_name: "io-fabric-pw-cap",
            stream_name: "io-fabric-capture".to_owned(),
            direction: spa::utils::Direction::Input,
            flags: pw::stream::StreamFlags::AUTOCONNECT
                | pw::stream::StreamFlags::MAP_BUFFERS
                | pw::stream::StreamFlags::RT_PROCESS,
            sample_rate_hz,
            channels,
            pod_bytes,
            initial_latency_pod_bytes: None,
            initial_direction_latency_pod_bytes: None,
            props_kind: StreamPropsKind::Capture {
                target: target.map(str::to_owned),
                capture_sink_monitor,
            },
        };
        let (node_id, worker) = spawn_pw_stream(
            spec,
            Arc::clone(&ring),
            Arc::clone(&closed),
            Some(Arc::clone(&notify)),
        )?;
        Ok(Self {
            node_id,
            ring,
            notify,
            closed,
            worker,
        })
    }

    /// `PipeWire` registry node ID assigned to this capture stream.
    #[must_use]
    pub const fn node_id(&self) -> u32 {
        self.node_id
    }

    /// Read exactly `buf.len()` bytes of raw interleaved `S16LE` PCM.
    pub async fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), AudioError> {
        let mut filled = 0usize;
        while filled < buf.len() {
            // Register notification interest before locking the ring to avoid lost wakeups.
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            let copied = self
                .ring
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .pop_into(&mut buf[filled..]);
            filled += copied;
            if filled == buf.len() {
                return Ok(());
            }
            if self.closed.load(Ordering::Acquire) {
                return Err(AudioError::Backend("PipeWire capture stream closed".into()));
            }
            notified.await;
        }
        Ok(())
    }

    /// Cleanly stop the `PipeWire` loop and wait for its thread to exit.
    pub async fn close(self) {
        self.worker.close().await;
    }
}

/// Native in-process `PipeWire` audio playback stream.
pub struct NativeAudioPlayback {
    node_id: u32,
    ring: Arc<Mutex<PcmByteRing>>,
    closed: Arc<AtomicBool>,
    worker: PipeWireThreadHandle,
}

impl fmt::Debug for NativeAudioPlayback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeAudioPlayback")
            .field("node_id", &self.node_id)
            .field("closed", &self.closed.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl NativeAudioPlayback {
    /// Open a raw interleaved `S16LE` playback stream targeting `target` (or default output).
    pub fn spawn(
        target: Option<&str>,
        sample_rate_hz: u32,
        channels: u8,
    ) -> Result<Self, AudioError> {
        let pod_bytes = build_audio_format_pod(sample_rate_hz, channels)?;
        let stride = frame_stride_bytes(channels);
        let ring = Arc::new(Mutex::new(PcmByteRing::new(
            ring_capacity_bytes(sample_rate_hz, channels),
            stride,
        )));
        let closed = Arc::new(AtomicBool::new(false));
        let spec = StreamSpec {
            thread_name: "io-fabric-pw-play",
            stream_name: "io-fabric-playback".to_owned(),
            direction: spa::utils::Direction::Output,
            flags: pw::stream::StreamFlags::AUTOCONNECT
                | pw::stream::StreamFlags::MAP_BUFFERS
                | pw::stream::StreamFlags::RT_PROCESS,
            sample_rate_hz,
            channels,
            pod_bytes,
            initial_latency_pod_bytes: None,
            initial_direction_latency_pod_bytes: None,
            props_kind: StreamPropsKind::Playback {
                target: target.map(str::to_owned),
            },
        };
        let (node_id, worker) =
            spawn_pw_stream(spec, Arc::clone(&ring), Arc::clone(&closed), None)?;
        Ok(Self {
            node_id,
            ring,
            closed,
            worker,
        })
    }

    /// `PipeWire` registry node ID assigned to this playback stream.
    #[must_use]
    pub const fn node_id(&self) -> u32 {
        self.node_id
    }

    /// Write raw interleaved `S16LE` PCM bytes into the playback ring buffer.
    pub fn write_pcm(&mut self, bytes: &[u8]) -> Result<(), AudioError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(AudioError::Backend("PipeWire output stream closed".into()));
        }
        self.ring
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(bytes);
        Ok(())
    }

    /// Cleanly stop the `PipeWire` loop and wait for its thread to exit.
    pub async fn close(self) {
        self.worker.close().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latency_fraction_48khz_5ms() {
        assert_eq!(DEFAULT_PIPEWIRE_LATENCY_MS, 5);
        assert_eq!(latency_fraction(48_000, 5), "240/48000");
        assert_eq!(latency_fraction(44_100, 5), "220/44100");
        assert_eq!(latency_fraction(100, 1), "1/100");
    }

    #[test]
    fn pcm_byte_ring_roundtrip_and_wraparound() {
        let mut ring = PcmByteRing::new(12, 2);
        assert_eq!(ring.capacity(), 12);

        ring.push(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let mut out = [0u8; 6];
        assert_eq!(ring.pop_into(&mut out), 6);
        assert_eq!(out, [1, 2, 3, 4, 5, 6]);

        // Write past end to force wraparound while keeping 2 unread bytes [7, 8].
        ring.push(&[9, 10, 11, 12, 13, 14, 15, 16]);
        let mut full = [0u8; 10];
        assert_eq!(ring.pop_into(&mut full), 10);
        assert_eq!(full, [7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);

        assert_eq!(ring.pop_into(&mut out), 0);
    }

    #[test]
    fn pcm_byte_ring_overflow_preserves_frame_alignment() {
        // Stereo S16LE: 4-byte frame stride, 4-frame (16-byte) capacity.
        let mut ring = PcmByteRing::new(16, 4);
        assert_eq!(ring.capacity(), 16);

        // Push 3 stereo frames: F0, F1, F2.
        ring.push(&[
            10, 11, 12, 13, // F0
            20, 21, 22, 23, // F1
            30, 31, 32, 33, // F2
        ]);
        // Push 2 more stereo frames (F3, F4); F0 must be dropped cleanly on 4-byte boundary.
        ring.push(&[
            40, 41, 42, 43, // F3
            50, 51, 52, 53, // F4
        ]);
        let mut out = [0u8; 16];
        assert_eq!(ring.pop_into(&mut out), 16);
        assert_eq!(
            out,
            [
                20, 21, 22, 23, // F1
                30, 31, 32, 33, // F2
                40, 41, 42, 43, // F3
                50, 51, 52, 53, // F4
            ]
        );

        // Push larger than capacity with non-multiple-of-stride length (22 bytes, excess 6 -> drop 8).
        let oversize = [
            0u8, 1, 2, 3, // F0 (dropped)
            4, 5, 6, 7, // F1 (dropped)
            8, 9, 10, 11, // F2 (kept)
            12, 13, 14, 15, // F3 (kept)
            16, 17, 18, 19, // F4 (kept)
            20, 21, // partial tail (kept)
        ];
        ring.push(&oversize);
        let mut out_oversize = [0u8; 16];
        let copied = ring.pop_into(&mut out_oversize);
        assert_eq!(copied, 14);
        assert_eq!(&out_oversize[..copied], &oversize[8..]);
    }

    #[test]
    fn build_audio_format_pod_mono_and_stereo_valid() {
        let mono_bytes = build_audio_format_pod(48_000, 1).expect("mono pod");
        assert!(spa::pod::Pod::from_bytes(&mono_bytes).is_some());

        let stereo_bytes = build_audio_format_pod(48_000, 2).expect("stereo pod");
        assert!(spa::pod::Pod::from_bytes(&stereo_bytes).is_some());

        let quad_bytes = build_audio_format_pod(44_100, 4).expect("quad pod");
        assert!(spa::pod::Pod::from_bytes(&quad_bytes).is_some());
    }

    #[test]
    fn invalid_audio_params_rejected() {
        assert!(build_audio_format_pod(0, 1).is_err());
        assert!(build_audio_format_pod(48_000, 0).is_err());
        let too_many_channels =
            u8::try_from(spa::param::audio::MAX_CHANNELS + 1).unwrap_or(u8::MAX);
        assert!(build_audio_format_pod(48_000, too_many_channels).is_err());

        assert!(NativeVirtualMic::spawn("", "desc", 48_000, 1).is_err());
        assert!(NativeVirtualMic::spawn("io-fabric-mic", "desc", 0, 1).is_err());
        assert!(NativeVirtualMic::spawn("io-fabric-mic", "desc", 48_000, 0).is_err());
        assert!(NativeVirtualSink::spawn("", "desc", 48_000, 2, 240).is_err());
        assert!(NativeVirtualSink::spawn("io-fabric-headphones", "desc", 0, 2, 240).is_err());
        assert!(NativeVirtualSink::spawn("io-fabric-headphones", "desc", 48_000, 0, 240).is_err());
        assert!(NativeAudioCapture::spawn(None, false, 0, 1).is_err());
        assert!(NativeAudioCapture::spawn(None, false, 48_000, 0).is_err());
        assert!(NativeAudioPlayback::spawn(None, 0, 2).is_err());
        assert!(NativeAudioPlayback::spawn(None, 48_000, 0).is_err());
    }

    #[test]
    fn build_process_latency_pod_valid() {
        let pod_bytes = build_process_latency_pod(240).expect("process latency pod");
        let pod = spa::pod::Pod::from_bytes(&pod_bytes).expect("valid SPA pod");
        assert_eq!(pod.type_(), spa::utils::SpaTypes::Object);
        let obj = pod
            .as_object()
            .expect("process latency pod should be an object");
        assert_eq!(obj.type_(), spa::utils::SpaTypes::ObjectParamProcessLatency);
        assert_eq!(
            obj.id(),
            spa::utils::Id(spa::param::ParamType::ProcessLatency.as_raw())
        );
        let mut saw_quantum = None;
        let mut saw_rate = None;
        let mut saw_ns = None;
        for prop in obj.props() {
            match prop.key().0 {
                spa::sys::SPA_PARAM_PROCESS_LATENCY_quantum => {
                    saw_quantum = prop.value().get_float().ok();
                }
                spa::sys::SPA_PARAM_PROCESS_LATENCY_rate => {
                    saw_rate = prop.value().get_int().ok();
                }
                spa::sys::SPA_PARAM_PROCESS_LATENCY_ns => {
                    saw_ns = prop.value().get_long().ok();
                }
                _ => {}
            }
        }
        assert_eq!(saw_quantum, Some(0.0));
        assert_eq!(saw_rate, Some(0));
        assert_eq!(saw_ns, Some(240_000_000));
    }

    #[test]
    fn build_latency_pod_valid() {
        let pod_bytes = build_latency_pod(spa::utils::Direction::Input, 240).expect("latency pod");
        let pod = spa::pod::Pod::from_bytes(&pod_bytes).expect("valid SPA pod");
        assert_eq!(pod.type_(), spa::utils::SpaTypes::Object);
        let obj = pod.as_object().expect("latency pod should be an object");
        assert_eq!(obj.type_(), spa::utils::SpaTypes::ObjectParamLatency);
        assert_eq!(
            obj.id(),
            spa::utils::Id(spa::param::ParamType::Latency.as_raw())
        );
        let mut saw_dir = None;
        let mut saw_min_ns = None;
        let mut saw_max_ns = None;
        for prop in obj.props() {
            match prop.key().0 {
                spa::sys::SPA_PARAM_LATENCY_direction => {
                    saw_dir = prop.value().get_id().ok().map(|id| id.0);
                }
                spa::sys::SPA_PARAM_LATENCY_minNs => {
                    saw_min_ns = prop.value().get_long().ok();
                }
                spa::sys::SPA_PARAM_LATENCY_maxNs => {
                    saw_max_ns = prop.value().get_long().ok();
                }
                _ => {}
            }
        }
        assert_eq!(saw_dir, Some(spa::utils::Direction::Input.as_raw()));
        assert_eq!(saw_min_ns, Some(240_000_000));
        assert_eq!(saw_max_ns, Some(240_000_000));
    }

    #[test]
    fn virtual_sink_props_set_expected_pipewire_keys() {
        assert_eq!(DEFAULT_VIRTUAL_SINK_LATENCY_MS, 240);
        assert_eq!(DEFAULT_VIRTUAL_SINK_NODE_NAME, "io-fabric-headphones");
        assert_eq!(DEFAULT_VIRTUAL_SINK_DESCRIPTION, "IO Fabric Headphones");

        let stereo = build_virtual_sink_props(
            DEFAULT_VIRTUAL_SINK_NODE_NAME,
            DEFAULT_VIRTUAL_SINK_DESCRIPTION,
            48_000,
            2,
            240,
        );
        assert_eq!(stereo.get(*pw::keys::MEDIA_TYPE), Some("Audio"));
        assert_eq!(stereo.get(*pw::keys::MEDIA_CLASS), Some("Audio/Sink"));
        assert_eq!(
            stereo.get(*pw::keys::NODE_NAME),
            Some("io-fabric-headphones")
        );
        assert_eq!(
            stereo.get(*pw::keys::NODE_DESCRIPTION),
            Some("IO Fabric Headphones")
        );
        assert_eq!(stereo.get(*pw::keys::NODE_LATENCY), Some("240/48000"));
        assert_eq!(stereo.get(*pw::keys::NODE_VIRTUAL), Some("true"));
        assert_eq!(stereo.get(*pw::keys::NODE_AUTOCONNECT), Some("false"));
        assert_eq!(stereo.get("audio.position"), Some("FL,FR"));
        assert_eq!(stereo.get("latency.internal.ns"), Some("240000000"));

        let mono = build_virtual_sink_props("io-fabric-mono", "IO Fabric Mono", 48_000, 1, 120);
        assert_eq!(mono.get("audio.position"), Some("MONO"));
        assert_eq!(mono.get("latency.internal.ns"), Some("120000000"));
    }

    #[test]
    fn property_helpers_set_expected_pipewire_keys() {
        let vmic_props = build_virtual_mic_props("io-fabric-mic", "IO Fabric Microphone", 48_000);
        assert_eq!(vmic_props.get(*pw::keys::MEDIA_TYPE), Some("Audio"));
        assert_eq!(vmic_props.get(*pw::keys::MEDIA_CLASS), Some("Audio/Source"));
        assert_eq!(vmic_props.get(*pw::keys::NODE_NAME), Some("io-fabric-mic"));
        assert_eq!(
            vmic_props.get(*pw::keys::NODE_DESCRIPTION),
            Some("IO Fabric Microphone")
        );
        assert_eq!(vmic_props.get(*pw::keys::NODE_LATENCY), Some("240/48000"));
        assert_eq!(vmic_props.get(*pw::keys::NODE_VIRTUAL), Some("true"));
        assert_eq!(vmic_props.get(*pw::keys::NODE_AUTOCONNECT), Some("false"));

        let cap_props = build_capture_props(Some("sink-1"), true, 48_000);
        assert_eq!(cap_props.get(*pw::keys::MEDIA_TYPE), Some("Audio"));
        assert_eq!(cap_props.get(*pw::keys::MEDIA_CATEGORY), Some("Capture"));
        assert_eq!(cap_props.get(*pw::keys::NODE_LATENCY), Some("240/48000"));
        assert_eq!(cap_props.get(*pw::keys::STREAM_CAPTURE_SINK), Some("true"));
        assert_eq!(cap_props.get(*pw::keys::TARGET_OBJECT), Some("sink-1"));

        let cap_default_props = build_capture_props(None, false, 48_000);
        assert_eq!(cap_default_props.get(*pw::keys::STREAM_CAPTURE_SINK), None);
        assert_eq!(cap_default_props.get(*pw::keys::TARGET_OBJECT), None);

        let play_props = build_playback_props(Some("out-sink"), 48_000);
        assert_eq!(play_props.get(*pw::keys::MEDIA_TYPE), Some("Audio"));
        assert_eq!(play_props.get(*pw::keys::MEDIA_CATEGORY), Some("Playback"));
        assert_eq!(play_props.get(*pw::keys::NODE_LATENCY), Some("240/48000"));
        assert_eq!(play_props.get(*pw::keys::TARGET_OBJECT), Some("out-sink"));
    }

    fn pipewire_daemon_available() -> bool {
        let Some(runtime_dir) = std::env::var_os("XDG_RUNTIME_DIR") else {
            return false;
        };
        std::path::Path::new(&runtime_dir)
            .join("pipewire-0")
            .exists()
    }

    #[tokio::test]
    async fn live_pipewire_streams_smoke_test() {
        if !pipewire_daemon_available() {
            return;
        }

        let unique_name = format!("io-fabric-smoke-mic-{}", std::process::id());
        let mut vmic = NativeVirtualMic::spawn(&unique_name, "IO Fabric Smoke Mic", 48_000, 1)
            .expect("spawn native PipeWire virtual mic");
        assert_eq!(vmic.node_name(), unique_name);
        assert_ne!(vmic.node_id(), spa::sys::SPA_ID_INVALID);

        // Verify real S16LE PCM audio flows through PipeWire from our Audio/Source virtual mic
        // to an in-process NativeAudioCapture targeting that exact node name.
        let mut vmic_reader = NativeAudioCapture::spawn(Some(&unique_name), false, 48_000, 1)
            .expect("spawn native capture targeting virtual mic");
        assert_ne!(vmic_reader.node_id(), spa::sys::SPA_ID_INVALID);
        let mut tone = Vec::with_capacity(240 * 2);
        for i in 0..240_i16 {
            let sample = if i % 2 == 0 { 8_000_i16 } else { -8_000_i16 };
            tone.extend_from_slice(&sample.to_le_bytes());
        }
        let mut received_nonzero = false;
        let mut read_buf = [0u8; 480];
        for _ in 0..20 {
            vmic.write_pcm(&tone)
                .expect("write tone PCM to native virtual mic");
            if let Ok(Ok(())) = tokio::time::timeout(
                Duration::from_millis(50),
                vmic_reader.read_exact(&mut read_buf),
            )
            .await
                && read_buf.iter().any(|&b| b != 0)
            {
                received_nonzero = true;
                break;
            }
        }
        assert!(
            received_nonzero,
            "expected non-zero PCM samples to flow through PipeWire from NativeVirtualMic ({unique_name}) to NativeAudioCapture"
        );
        vmic_reader.close().await;

        let mut cap = NativeAudioCapture::spawn(None, true, 48_000, 2)
            .expect("spawn native PipeWire sink monitor capture");
        assert_ne!(cap.node_id(), spa::sys::SPA_ID_INVALID);

        let mut play =
            NativeAudioPlayback::spawn(None, 48_000, 2).expect("spawn native PipeWire playback");
        assert_ne!(play.node_id(), spa::sys::SPA_ID_INVALID);
        let silence_stereo = vec![0u8; 240 * 4]; // 5 ms stereo S16LE
        play.write_pcm(&silence_stereo)
            .expect("write PCM to native playback");

        // Verify Linux wrapper dispatches to NativePipeWire (not CLI fallback) on live daemon.
        let wrapper_name = format!("io-fabric-wrap-mic-{}", std::process::id());
        let wrapped = crate::linux::LinuxVirtualMic::spawn(
            &wrapper_name,
            "IO Fabric Wrapped Smoke Mic",
            48_000,
            1,
        )
        .await
        .expect("spawn LinuxVirtualMic");
        assert_eq!(
            wrapped.backend(),
            crate::linux::LinuxAudioBackend::NativePipeWire
        );

        // Clean teardown of all streams.
        wrapped.close().await;
        play.close().await;
        let mut buf = [0u8; 960];
        let _ = tokio::time::timeout(Duration::from_millis(50), cap.read_exact(&mut buf)).await;
        cap.close().await;
        vmic.close().await;
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "test: queries PipeWire CLI tools during live smoke test"
    )]
    fn run_cli_stdout(program: &str, args: &[&str]) -> String {
        let output = std::process::Command::new(program)
            .args(args)
            .output()
            .unwrap_or_else(|err| panic!("failed to run {program} {args:?}: {err}"));
        assert!(
            output.status.success(),
            "{program} {args:?} failed with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8_lossy(&output.stdout).into_owned()
    }

    fn extract_pactl_sink_block(pactl_output: &str, node_name: &str) -> Option<String> {
        let mut current = String::new();
        let mut matches = false;
        for line in pactl_output.lines() {
            if line.starts_with("Sink #") {
                if matches {
                    return Some(current);
                }
                current.clear();
                matches = false;
            }
            if line.trim() == format!("Name: {node_name}") {
                matches = true;
            }
            current.push_str(line);
            current.push('\n');
        }
        if matches { Some(current) } else { None }
    }

    fn assert_node_latency_ns(node_id: &str, expected_ns: i64) {
        let dump = run_cli_stdout("pw-dump", &[node_id]);
        assert!(
            dump.contains("\"media.class\": \"Audio/Sink\""),
            "expected Audio/Sink in pw-dump for node {node_id}:\n{dump}"
        );
        let proc_out = run_cli_stdout("pw-cli", &["enum-params", node_id, "ProcessLatency"]);
        assert!(
            proc_out.contains(&format!("Long {expected_ns}")),
            "expected ProcessLatency ns={expected_ns} for node {node_id}:\n{proc_out}"
        );
        let lat_out = run_cli_stdout("pw-cli", &["enum-params", node_id, "Latency"]);
        let input_block = lat_out
            .split("Spa:Enum:Direction:Input")
            .nth(1)
            .and_then(|s| s.split("\n  Object:").next())
            .unwrap_or_else(|| {
                panic!("missing Direction:Input Latency block for node {node_id}:\n{lat_out}")
            });
        let expected_line = format!("Long {expected_ns}");
        let ns_hits = input_block
            .lines()
            .filter(|line| line.trim() == expected_line)
            .count();
        assert_eq!(
            ns_hits, 2,
            "expected both minNs and maxNs to equal {expected_ns} in Latency(Input) for node {node_id}:\n{input_block}"
        );
    }

    #[tokio::test]
    #[expect(
        clippy::disallowed_methods,
        reason = "test: queries pactl during live PipeWire smoke test"
    )]
    async fn live_pipewire_virtual_sink_latency_and_audio_smoke_test() {
        if !pipewire_daemon_available() {
            return;
        }

        let unique_name = format!("io-fabric-smoke-headphones-{}", std::process::id());
        let mut sink =
            NativeVirtualSink::spawn(&unique_name, "IO Fabric Smoke Headphones", 48_000, 2, 120)
                .expect("spawn native PipeWire virtual sink");
        assert_eq!(sink.node_name(), unique_name);
        assert_ne!(sink.node_id(), spa::sys::SPA_ID_INVALID);
        assert_eq!(sink.reported_latency_ms(), 120);

        tokio::time::sleep(Duration::from_millis(100)).await;
        let node_id_str = sink.node_id().to_string();
        assert_node_latency_ns(&node_id_str, 120_000_000);

        if let Ok(pactl_out) = std::process::Command::new("pactl")
            .args(["list", "sinks"])
            .output()
            && pactl_out.status.success()
        {
            let text = String::from_utf8_lossy(&pactl_out.stdout);
            if let Some(block) = extract_pactl_sink_block(&text, &unique_name) {
                assert!(
                    block.contains("media.class = \"Audio/Sink\""),
                    "expected Audio/Sink in pactl block:\n{block}"
                );
            }
        }

        // Update latency live without recreating the sink.
        sink.set_reported_latency_ms(240)
            .expect("update virtual sink reported latency to 240ms");
        assert_eq!(sink.reported_latency_ms(), 240);
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_node_latency_ns(&node_id_str, 240_000_000);

        // Verify real stereo S16LE audio flows from NativeAudioPlayback into our virtual sink
        // and that the 240 ms latency propagates upstream to the playback stream's Latency param.
        let mut play = NativeAudioPlayback::spawn(Some(sink.node_name()), 48_000, 2)
            .expect("spawn native playback targeting virtual sink");
        let mut tone = Vec::with_capacity(240 * 4);
        for i in 0..240_i16 {
            let sample = if i % 2 == 0 { 8_000_i16 } else { -8_000_i16 };
            tone.extend_from_slice(&sample.to_le_bytes());
            tone.extend_from_slice(&sample.to_le_bytes());
        }
        let mut received_nonzero = false;
        let mut read_buf = [0u8; 960];
        for _ in 0..20 {
            play.write_pcm(&tone)
                .expect("write stereo tone to playback");
            if let Ok(Ok(())) =
                tokio::time::timeout(Duration::from_millis(50), sink.read_exact(&mut read_buf))
                    .await
                && read_buf.iter().any(|&b| b != 0)
            {
                received_nonzero = true;
                break;
            }
        }
        assert!(
            received_nonzero,
            "expected non-zero stereo PCM samples in NativeVirtualSink ({unique_name})"
        );

        let play_id_str = play.node_id().to_string();
        let play_latency = run_cli_stdout("pw-cli", &["enum-params", &play_id_str, "Latency"]);
        assert!(
            play_latency.contains("Long 240000000"),
            "expected 240ms latency propagated to connected playback node {play_id_str}:\n{play_latency}"
        );

        // Also verify LinuxVirtualSink wrapper dispatches to NativePipeWire and updates via latency_control().
        let wrap_name = format!("io-fabric-wrap-headphones-{}", std::process::id());
        let wrapped = crate::linux::LinuxVirtualSink::spawn(
            &wrap_name,
            "IO Fabric Wrapped Headphones",
            48_000,
            2,
            180,
        )
        .await
        .expect("spawn LinuxVirtualSink");
        assert_eq!(
            wrapped.backend(),
            crate::linux::LinuxAudioBackend::NativePipeWire
        );
        assert_eq!(wrapped.reported_latency_ms(), 180);
        let ctrl = wrapped.latency_control();
        ctrl.set_reported_latency_ms(215)
            .expect("update wrapped sink latency via latency_control");
        assert_eq!(wrapped.reported_latency_ms(), 215);
        assert_eq!(ctrl.reported_latency_ms(), 215);

        wrapped.close().await;
        play.close().await;
        sink.close().await;
    }
}
