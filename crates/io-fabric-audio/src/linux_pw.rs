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
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use tokio::sync::Notify;

/// Default low-latency target (in milliseconds) for native `PipeWire` streams.
pub const DEFAULT_PIPEWIRE_LATENCY_MS: u32 = 5;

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

/// Owned handle to a dedicated `PipeWire` main-loop thread with clean shutdown on `close` or `Drop`.
struct PipeWireThreadHandle {
    quit_tx: Option<pw::channel::Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl PipeWireThreadHandle {
    async fn close(mut self) {
        if let Some(tx) = self.quit_tx.take() {
            let _ = tx.send(());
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
        if let Some(tx) = self.quit_tx.take() {
            let _ = tx.send(());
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
    props_kind: StreamPropsKind,
}

enum StreamPropsKind {
    VirtualMic {
        node_name: String,
        description: String,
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
    fn into_properties(self, sample_rate_hz: u32) -> pw::properties::PropertiesBox {
        match self {
            Self::VirtualMic {
                node_name,
                description,
            } => build_virtual_mic_props(&node_name, &description, sample_rate_hz),
            Self::Capture {
                target,
                capture_sink_monitor,
            } => build_capture_props(target.as_deref(), capture_sink_monitor, sample_rate_hz),
            Self::Playback { target } => build_playback_props(target.as_deref(), sample_rate_hz),
        }
    }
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
    let (quit_tx, quit_rx) = pw::channel::channel::<()>();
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
                quit_rx,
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
                quit_tx: Some(quit_tx),
                thread: Some(handle),
            },
        )),
        Ok(Err(msg)) => {
            let _ = quit_tx.send(());
            let _ = handle.join();
            Err(AudioError::Backend(msg))
        }
        Err(err) => {
            let _ = quit_tx.send(());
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
    quit_rx: pw::channel::Receiver<()>,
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

    let props = spec.props_kind.into_properties(spec.sample_rate_hz);
    let stream = pw::stream::StreamBox::new(&core, &spec.stream_name, props)
        .map_err(|err| format!("create PipeWire stream: {err}"))?;

    let _quit_attached = quit_rx.attach(mainloop.loop_(), {
        let ml = mainloop.clone();
        move |()| ml.quit()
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

    let pod = spa::pod::Pod::from_bytes(&spec.pod_bytes)
        .ok_or_else(|| "invalid serialized SPA audio format pod".to_owned())?;
    let mut params = [pod];
    stream
        .connect(spec.direction, None, spec.flags, &mut params)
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
        assert!(NativeAudioCapture::spawn(None, false, 0, 1).is_err());
        assert!(NativeAudioCapture::spawn(None, false, 48_000, 0).is_err());
        assert!(NativeAudioPlayback::spawn(None, 0, 2).is_err());
        assert!(NativeAudioPlayback::spawn(None, 48_000, 0).is_err());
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
}
