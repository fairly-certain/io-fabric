//! Zero-root Linux `PipeWire` audio backend (`pw-loopback` virtual mic, `pw-record` capture,
//! and `pw-play` playback) requiring zero C `-dev` headers and zero `unsafe`.

use crate::AudioError;
use std::process::{ExitStatus, Stdio};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

/// Default low-latency target (in milliseconds) for Linux `PipeWire` CLI fallback streams.
pub const DEFAULT_LINUX_LATENCY_MS: u32 = 5;

/// Maximum time `ManagedChild::drop` waits while reaping a killed subprocess.
const DROP_REAP_TIMEOUT: Duration = Duration::from_millis(20);
/// Poll interval used inside `ManagedChild::drop` while waiting for kernel reap.
const DROP_REAP_POLL: Duration = Duration::from_millis(1);

/// Active Linux audio backend powering a virtual mic, capture, or playback handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinuxAudioBackend {
    /// In-process native `PipeWire` backend.
    NativePipeWire,
    /// Subprocess CLI fallback (`pw-loopback`, `pw-record`, and `pw-play`).
    CliFallback,
}

/// Returns the preferred Linux audio backend compiled into this build.
#[must_use]
pub const fn preferred_linux_backend() -> LinuxAudioBackend {
    if cfg!(feature = "pipewire-native") {
        LinuxAudioBackend::NativePipeWire
    } else {
        LinuxAudioBackend::CliFallback
    }
}

#[cfg(any(test, feature = "pipewire-native"))]
fn format_fallback_error(
    native_err: impl std::fmt::Display,
    cli_err: impl std::fmt::Display,
) -> AudioError {
    AudioError::Backend(format!(
        "native PipeWire failed ({native_err}); CLI fallback failed ({cli_err})"
    ))
}

#[cfg(any(test, feature = "pipewire-native"))]
fn resolve_with_fallback<T, E1, E2>(
    native: Result<T, E1>,
    fallback: impl FnOnce() -> Result<T, E2>,
) -> Result<(T, LinuxAudioBackend), AudioError>
where
    E1: std::fmt::Display,
    E2: std::fmt::Display,
{
    match native {
        Ok(value) => Ok((value, LinuxAudioBackend::NativePipeWire)),
        Err(native_err) => match fallback() {
            Ok(value) => Ok((value, LinuxAudioBackend::CliFallback)),
            Err(cli_err) => Err(format_fallback_error(native_err, cli_err)),
        },
    }
}

/// Child process handle that kills and attempts a short bounded reap on drop.
#[derive(Debug)]
struct ManagedChild {
    child: Option<Child>,
}

impl ManagedChild {
    fn new(child: Child) -> Self {
        Self { child: Some(child) }
    }

    #[cfg(test)]
    fn id(&self) -> Option<u32> {
        self.child.as_ref().and_then(Child::id)
    }

    fn try_wait(&mut self) -> std::io::Result<Option<ExitStatus>> {
        match self.child.as_mut() {
            Some(child) => child.try_wait(),
            None => Ok(None),
        }
    }

    fn take_stdin(&mut self) -> Option<ChildStdin> {
        self.child.as_mut().and_then(|c| c.stdin.take())
    }

    fn take_stdout(&mut self) -> Option<ChildStdout> {
        self.child.as_mut().and_then(|c| c.stdout.take())
    }

    async fn kill_and_wait(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
    }
}

impl Drop for ManagedChild {
    fn drop(&mut self) {
        let Some(mut child) = self.child.take() else {
            return;
        };
        let _ = child.start_kill();
        let deadline = Instant::now() + DROP_REAP_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(DROP_REAP_POLL);
                }
                Ok(_) | Err(_) => break,
            }
        }
    }
}

fn vmic_feed_sink_name(node_name: &str) -> String {
    format!("{node_name}-feed")
}

fn loopback_args(node_name: &str, description: &str, channels: u8, latency_ms: u32) -> Vec<String> {
    let sink_name = vmic_feed_sink_name(node_name);
    let capture_props = format!(
        "media.class=Audio/Sink node.name={sink_name} node.description=\"{description} Feed\" priority.session=0"
    );
    let playback_props = format!(
        "media.class=Audio/Source node.name={node_name} node.description=\"{description}\""
    );
    vec![
        "-n".to_owned(),
        node_name.to_owned(),
        "-c".to_owned(),
        channels.to_string(),
        "-l".to_owned(),
        latency_ms.to_string(),
        "--capture-props".to_owned(),
        capture_props,
        "--playback-props".to_owned(),
        playback_props,
    ]
}

fn vmic_feeder_args(
    sink_name: &str,
    sample_rate_hz: u32,
    channels: u8,
    latency_ms: u32,
) -> Vec<String> {
    playback_args(Some(sink_name), sample_rate_hz, channels, latency_ms)
}

fn capture_args(
    target: Option<&str>,
    capture_sink_monitor: bool,
    sample_rate_hz: u32,
    channels: u8,
    latency_ms: u32,
) -> Vec<String> {
    let mut args = vec![
        "--raw".to_owned(),
        "--format".to_owned(),
        "s16".to_owned(),
        "--rate".to_owned(),
        sample_rate_hz.to_string(),
        "--channels".to_owned(),
        channels.to_string(),
        "--latency".to_owned(),
        format!("{latency_ms}ms"),
    ];
    if capture_sink_monitor {
        args.push("-P".to_owned());
        args.push("stream.capture.sink=true".to_owned());
    }
    if let Some(t) = target {
        args.push("--target".to_owned());
        args.push(t.to_owned());
    }
    args.push("-".to_owned());
    args
}

fn playback_args(
    target: Option<&str>,
    sample_rate_hz: u32,
    channels: u8,
    latency_ms: u32,
) -> Vec<String> {
    let mut args = vec![
        "--raw".to_owned(),
        "--format".to_owned(),
        "s16".to_owned(),
        "--rate".to_owned(),
        sample_rate_hz.to_string(),
        "--channels".to_owned(),
        channels.to_string(),
        "--latency".to_owned(),
        format!("{latency_ms}ms"),
    ];
    if let Some(t) = target {
        args.push("--target".to_owned());
        args.push(t.to_owned());
    }
    args.push("-".to_owned());
    args
}

#[derive(Debug)]
struct CliVirtualMic {
    node_name: String,
    // Field order guarantees `stdin` closes before `feeder` and `loopback` are killed/reaped.
    stdin: ChildStdin,
    feeder: ManagedChild,
    loopback: ManagedChild,
}

impl CliVirtualMic {
    async fn spawn(
        node_name: &str,
        description: &str,
        sample_rate_hz: u32,
        channels: u8,
    ) -> Result<Self, AudioError> {
        let sink_name = vmic_feed_sink_name(node_name);
        let mut loopback = ManagedChild::new(
            Command::new("pw-loopback")
                .args(loopback_args(
                    node_name,
                    description,
                    channels,
                    DEFAULT_LINUX_LATENCY_MS,
                ))
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .kill_on_drop(true)
                .spawn()?,
        );

        // Brief settle window so WirePlumber registers the feed sink before pw-play targets it.
        tokio::time::sleep(Duration::from_millis(250)).await;
        if let Some(status) = loopback.try_wait()? {
            return Err(AudioError::Backend(format!(
                "pw-loopback exited early with {status}"
            )));
        }

        let mut feeder = ManagedChild::new(
            Command::new("pw-play")
                .args(vmic_feeder_args(
                    &sink_name,
                    sample_rate_hz,
                    channels,
                    DEFAULT_LINUX_LATENCY_MS,
                ))
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .kill_on_drop(true)
                .spawn()?,
        );

        let stdin = feeder
            .take_stdin()
            .ok_or_else(|| AudioError::Backend("pw-play stdin missing".into()))?;

        Ok(Self {
            node_name: node_name.to_owned(),
            stdin,
            feeder,
            loopback,
        })
    }
}

#[derive(Debug)]
enum VirtualMicInner {
    #[cfg(feature = "pipewire-native")]
    Native(crate::linux_pw::NativeVirtualMic),
    Cli(Box<CliVirtualMic>),
}

/// Linux `PipeWire` virtual microphone preferring native in-process `PipeWire`
/// (when built with `pipewire-native`) and falling back to `pw-loopback` + `pw-play`.
///
/// Exposes a real OS `Audio/Source` (`"IO Fabric Mic"`) visible to `wpctl`, `hex`,
/// browsers, and calls. Dropping this handle terminates the active backend cleanly.
#[derive(Debug)]
pub struct LinuxVirtualMic {
    inner: VirtualMicInner,
}

impl LinuxVirtualMic {
    /// Spawn a fresh `PipeWire` virtual microphone node, preferring native `PipeWire`
    /// when enabled and falling back to the CLI backend if native creation fails.
    pub async fn spawn(
        node_name: &str,
        description: &str,
        sample_rate_hz: u32,
        channels: u8,
    ) -> Result<Self, AudioError> {
        #[cfg(feature = "pipewire-native")]
        {
            let native_err = match crate::linux_pw::NativeVirtualMic::spawn(
                node_name,
                description,
                sample_rate_hz,
                channels,
            ) {
                Ok(native) => {
                    return Ok(Self {
                        inner: VirtualMicInner::Native(native),
                    });
                }
                Err(err) => err,
            };
            match CliVirtualMic::spawn(node_name, description, sample_rate_hz, channels).await {
                Ok(cli) => Ok(Self {
                    inner: VirtualMicInner::Cli(Box::new(cli)),
                }),
                Err(cli_err) => Err(format_fallback_error(native_err, cli_err)),
            }
        }
        #[cfg(not(feature = "pipewire-native"))]
        {
            Self::spawn_cli(node_name, description, sample_rate_hz, channels).await
        }
    }

    /// Spawn a virtual microphone backed explicitly by `pw-loopback` + `pw-play`.
    pub async fn spawn_cli(
        node_name: &str,
        description: &str,
        sample_rate_hz: u32,
        channels: u8,
    ) -> Result<Self, AudioError> {
        let cli = CliVirtualMic::spawn(node_name, description, sample_rate_hz, channels).await?;
        Ok(Self {
            inner: VirtualMicInner::Cli(Box::new(cli)),
        })
    }

    /// Active backend powering this virtual microphone.
    #[must_use]
    pub const fn backend(&self) -> LinuxAudioBackend {
        match &self.inner {
            #[cfg(feature = "pipewire-native")]
            VirtualMicInner::Native(_) => LinuxAudioBackend::NativePipeWire,
            VirtualMicInner::Cli(_) => LinuxAudioBackend::CliFallback,
        }
    }

    /// `PipeWire` node name exposed to OS apps.
    #[must_use]
    pub fn node_name(&self) -> &str {
        match &self.inner {
            #[cfg(feature = "pipewire-native")]
            VirtualMicInner::Native(native) => native.node_name(),
            VirtualMicInner::Cli(cli) => &cli.node_name,
        }
    }

    /// Write raw interleaved S16LE PCM bytes into the virtual microphone.
    pub async fn write_pcm(&mut self, bytes: &[u8]) -> Result<(), AudioError> {
        match &mut self.inner {
            #[cfg(feature = "pipewire-native")]
            VirtualMicInner::Native(native) => native.write_pcm(bytes),
            VirtualMicInner::Cli(cli) => {
                cli.stdin.write_all(bytes).await?;
                Ok(())
            }
        }
    }

    /// Cleanly terminate the virtual microphone so the OS source vanishes immediately.
    pub async fn close(self) {
        match self.inner {
            #[cfg(feature = "pipewire-native")]
            VirtualMicInner::Native(native) => native.close().await,
            VirtualMicInner::Cli(cli) => {
                let CliVirtualMic {
                    stdin,
                    mut feeder,
                    mut loopback,
                    ..
                } = *cli;
                drop(stdin);
                feeder.kill_and_wait().await;
                loopback.kill_and_wait().await;
            }
        }
    }
}

#[derive(Debug)]
struct CliAudioCapture {
    // Field order guarantees `stdout` closes before `child` is killed/reaped.
    stdout: ChildStdout,
    child: ManagedChild,
}

impl CliAudioCapture {
    fn spawn(
        target: Option<&str>,
        capture_sink_monitor: bool,
        sample_rate_hz: u32,
        channels: u8,
    ) -> Result<Self, AudioError> {
        let mut child = ManagedChild::new(
            Command::new("pw-record")
                .args(capture_args(
                    target,
                    capture_sink_monitor,
                    sample_rate_hz,
                    channels,
                    DEFAULT_LINUX_LATENCY_MS,
                ))
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .kill_on_drop(true)
                .spawn()?,
        );
        let stdout = child
            .take_stdout()
            .ok_or_else(|| AudioError::Backend("pw-record stdout missing".into()))?;
        Ok(Self { stdout, child })
    }
}

#[derive(Debug)]
enum AudioCaptureInner {
    #[cfg(feature = "pipewire-native")]
    Native(crate::linux_pw::NativeAudioCapture),
    Cli(CliAudioCapture),
}

/// Live `PipeWire` audio capture supporting any physical mic or sink monitor,
/// preferring native in-process `PipeWire` when enabled with `pw-record` fallback.
#[derive(Debug)]
pub struct LinuxAudioCapture {
    inner: AudioCaptureInner,
}

impl LinuxAudioCapture {
    /// Start capturing raw S16LE PCM from `target` (or the default `PipeWire` source/monitor),
    /// preferring native `PipeWire` when enabled and falling back to `pw-record`.
    pub fn spawn(
        target: Option<&str>,
        capture_sink_monitor: bool,
        sample_rate_hz: u32,
        channels: u8,
    ) -> Result<Self, AudioError> {
        #[cfg(feature = "pipewire-native")]
        {
            let native = crate::linux_pw::NativeAudioCapture::spawn(
                target,
                capture_sink_monitor,
                sample_rate_hz,
                channels,
            )
            .map(AudioCaptureInner::Native);
            let (inner, _backend) = resolve_with_fallback(native, || {
                CliAudioCapture::spawn(target, capture_sink_monitor, sample_rate_hz, channels)
                    .map(AudioCaptureInner::Cli)
            })?;
            Ok(Self { inner })
        }
        #[cfg(not(feature = "pipewire-native"))]
        {
            Self::spawn_cli(target, capture_sink_monitor, sample_rate_hz, channels)
        }
    }

    /// Start capturing raw S16LE PCM explicitly via `pw-record`.
    pub fn spawn_cli(
        target: Option<&str>,
        capture_sink_monitor: bool,
        sample_rate_hz: u32,
        channels: u8,
    ) -> Result<Self, AudioError> {
        let cli = CliAudioCapture::spawn(target, capture_sink_monitor, sample_rate_hz, channels)?;
        Ok(Self {
            inner: AudioCaptureInner::Cli(cli),
        })
    }

    /// Active backend powering this capture stream.
    #[must_use]
    pub const fn backend(&self) -> LinuxAudioBackend {
        match &self.inner {
            #[cfg(feature = "pipewire-native")]
            AudioCaptureInner::Native(_) => LinuxAudioBackend::NativePipeWire,
            AudioCaptureInner::Cli(_) => LinuxAudioBackend::CliFallback,
        }
    }

    /// Read one exact-sized PCM frame chunk.
    pub async fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), AudioError> {
        match &mut self.inner {
            #[cfg(feature = "pipewire-native")]
            AudioCaptureInner::Native(native) => native.read_exact(buf).await,
            AudioCaptureInner::Cli(cli) => {
                cli.stdout.read_exact(buf).await?;
                Ok(())
            }
        }
    }

    /// Cleanly stop the capture stream and reap its underlying process.
    pub async fn close(self) {
        match self.inner {
            #[cfg(feature = "pipewire-native")]
            AudioCaptureInner::Native(native) => native.close().await,
            AudioCaptureInner::Cli(CliAudioCapture { stdout, mut child }) => {
                drop(stdout);
                child.kill_and_wait().await;
            }
        }
    }
}

#[derive(Debug)]
struct CliAudioPlayback {
    // Field order guarantees `stdin` closes before `child` is killed/reaped.
    stdin: ChildStdin,
    child: ManagedChild,
}

impl CliAudioPlayback {
    fn spawn(target: Option<&str>, sample_rate_hz: u32, channels: u8) -> Result<Self, AudioError> {
        let mut child = ManagedChild::new(
            Command::new("pw-play")
                .args(playback_args(
                    target,
                    sample_rate_hz,
                    channels,
                    DEFAULT_LINUX_LATENCY_MS,
                ))
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .kill_on_drop(true)
                .spawn()?,
        );
        let stdin = child
            .take_stdin()
            .ok_or_else(|| AudioError::Backend("pw-play stdin missing".into()))?;
        Ok(Self { stdin, child })
    }
}

#[derive(Debug)]
enum AudioPlaybackInner {
    #[cfg(feature = "pipewire-native")]
    Native(crate::linux_pw::NativeAudioPlayback),
    Cli(CliAudioPlayback),
}

/// Live `PipeWire` audio playback into any explicit sink or default output,
/// preferring native in-process `PipeWire` when enabled with `pw-play` fallback.
#[derive(Debug)]
pub struct LinuxAudioPlayback {
    inner: AudioPlaybackInner,
}

impl LinuxAudioPlayback {
    /// Open a raw S16LE playback stream into `target` (or default `PipeWire` output sink),
    /// preferring native `PipeWire` when enabled and falling back to `pw-play`.
    pub fn spawn(
        target: Option<&str>,
        sample_rate_hz: u32,
        channels: u8,
    ) -> Result<Self, AudioError> {
        #[cfg(feature = "pipewire-native")]
        {
            let native =
                crate::linux_pw::NativeAudioPlayback::spawn(target, sample_rate_hz, channels)
                    .map(AudioPlaybackInner::Native);
            let (inner, _backend) = resolve_with_fallback(native, || {
                CliAudioPlayback::spawn(target, sample_rate_hz, channels)
                    .map(AudioPlaybackInner::Cli)
            })?;
            Ok(Self { inner })
        }
        #[cfg(not(feature = "pipewire-native"))]
        {
            Self::spawn_cli(target, sample_rate_hz, channels)
        }
    }

    /// Open a raw S16LE playback stream explicitly via `pw-play`.
    pub fn spawn_cli(
        target: Option<&str>,
        sample_rate_hz: u32,
        channels: u8,
    ) -> Result<Self, AudioError> {
        let cli = CliAudioPlayback::spawn(target, sample_rate_hz, channels)?;
        Ok(Self {
            inner: AudioPlaybackInner::Cli(cli),
        })
    }

    /// Active backend powering this playback stream.
    #[must_use]
    pub const fn backend(&self) -> LinuxAudioBackend {
        match &self.inner {
            #[cfg(feature = "pipewire-native")]
            AudioPlaybackInner::Native(_) => LinuxAudioBackend::NativePipeWire,
            AudioPlaybackInner::Cli(_) => LinuxAudioBackend::CliFallback,
        }
    }

    /// Write raw interleaved S16LE PCM bytes to local output.
    pub async fn write_pcm(&mut self, bytes: &[u8]) -> Result<(), AudioError> {
        match &mut self.inner {
            #[cfg(feature = "pipewire-native")]
            AudioPlaybackInner::Native(native) => native.write_pcm(bytes),
            AudioPlaybackInner::Cli(cli) => {
                cli.stdin.write_all(bytes).await?;
                Ok(())
            }
        }
    }

    /// Cleanly stop the playback stream and reap its underlying process.
    pub async fn close(self) {
        match self.inner {
            #[cfg(feature = "pipewire-native")]
            AudioPlaybackInner::Native(native) => native.close().await,
            AudioPlaybackInner::Cli(CliAudioPlayback { stdin, mut child }) => {
                drop(stdin);
                child.kill_and_wait().await;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn default_latency_is_5ms() {
        assert_eq!(DEFAULT_LINUX_LATENCY_MS, 5);
    }

    #[test]
    fn backend_enum_traits() {
        let cli = LinuxAudioBackend::CliFallback;
        let native = LinuxAudioBackend::NativePipeWire;
        let cli_copy = cli;
        assert_eq!(cli, cli_copy);
        assert_ne!(cli, native);
        assert_eq!(format!("{cli:?}"), "CliFallback");
        assert_eq!(format!("{native:?}"), "NativePipeWire");
    }

    #[test]
    fn preferred_linux_backend_matches_feature_flag() {
        #[cfg(feature = "pipewire-native")]
        assert_eq!(preferred_linux_backend(), LinuxAudioBackend::NativePipeWire);
        #[cfg(not(feature = "pipewire-native"))]
        assert_eq!(preferred_linux_backend(), LinuxAudioBackend::CliFallback);
    }

    #[test]
    fn dispatch_prefers_native_when_available() {
        let mut fallback_called = false;
        let result: Result<(&str, LinuxAudioBackend), AudioError> =
            resolve_with_fallback(Ok::<_, &str>("native-handle"), || {
                fallback_called = true;
                Ok::<_, &str>("cli-handle")
            });
        let (value, backend) = result.expect("native Ok should succeed");
        assert_eq!(value, "native-handle");
        assert_eq!(backend, LinuxAudioBackend::NativePipeWire);
        assert!(
            !fallback_called,
            "fallback must not run when native succeeds"
        );
    }

    #[test]
    fn dispatch_falls_back_to_cli_on_native_error() {
        let result: Result<(&str, LinuxAudioBackend), AudioError> =
            resolve_with_fallback(Err("libpipewire missing"), || Ok::<_, &str>("cli-handle"));
        let (value, backend) = result.expect("CLI fallback should succeed");
        assert_eq!(value, "cli-handle");
        assert_eq!(backend, LinuxAudioBackend::CliFallback);
    }

    #[test]
    fn dispatch_reports_both_errors_when_native_and_cli_fail() {
        let err = resolve_with_fallback::<&str, _, _>(Err("no pipewire daemon"), || {
            Err("pw-record not found")
        })
        .expect_err("double failure must return Err");
        match err {
            AudioError::Backend(msg) => {
                assert!(
                    msg.contains("no pipewire daemon"),
                    "expected native error in message: {msg}"
                );
                assert!(
                    msg.contains("pw-record not found"),
                    "expected CLI error in message: {msg}"
                );
                assert_eq!(
                    msg,
                    "native PipeWire failed (no pipewire daemon); CLI fallback failed (pw-record not found)"
                );
            }
            AudioError::Io(io_err) => panic!("expected AudioError::Backend, got Io({io_err})"),
        }
    }

    #[test]
    fn loopback_args_include_latency_sink_and_source() {
        let args = loopback_args(
            "io-fabric-mic",
            "IO Fabric Microphone",
            1,
            DEFAULT_LINUX_LATENCY_MS,
        );
        assert_eq!(
            args,
            vec![
                "-n",
                "io-fabric-mic",
                "-c",
                "1",
                "-l",
                "5",
                "--capture-props",
                "media.class=Audio/Sink node.name=io-fabric-mic-feed node.description=\"IO Fabric Microphone Feed\" priority.session=0",
                "--playback-props",
                "media.class=Audio/Source node.name=io-fabric-mic node.description=\"IO Fabric Microphone\"",
            ]
        );
    }

    #[test]
    fn vmic_feeder_args_target_feed_sink() {
        let sink = vmic_feed_sink_name("io-fabric-mic");
        assert_eq!(sink, "io-fabric-mic-feed");
        let args = vmic_feeder_args(&sink, 48_000, 1, DEFAULT_LINUX_LATENCY_MS);
        assert_eq!(
            args,
            vec![
                "--raw",
                "--format",
                "s16",
                "--rate",
                "48000",
                "--channels",
                "1",
                "--latency",
                "5ms",
                "--target",
                "io-fabric-mic-feed",
                "-",
            ]
        );
    }

    #[test]
    fn capture_args_handle_monitor_and_optional_target() {
        let default_mic = capture_args(None, false, 48_000, 1, DEFAULT_LINUX_LATENCY_MS);
        assert_eq!(
            default_mic,
            vec![
                "--raw",
                "--format",
                "s16",
                "--rate",
                "48000",
                "--channels",
                "1",
                "--latency",
                "5ms",
                "-",
            ]
        );

        let sink_monitor = capture_args(
            Some("alsa_output.pci-0000_00_1f.3.analog-stereo"),
            true,
            44_100,
            2,
            DEFAULT_LINUX_LATENCY_MS,
        );
        assert_eq!(
            sink_monitor,
            vec![
                "--raw",
                "--format",
                "s16",
                "--rate",
                "44100",
                "--channels",
                "2",
                "--latency",
                "5ms",
                "-P",
                "stream.capture.sink=true",
                "--target",
                "alsa_output.pci-0000_00_1f.3.analog-stereo",
                "-",
            ]
        );
    }

    #[test]
    fn playback_args_handle_optional_target_and_rate() {
        let default_out = playback_args(None, 48_000, 2, DEFAULT_LINUX_LATENCY_MS);
        assert_eq!(
            default_out,
            vec![
                "--raw",
                "--format",
                "s16",
                "--rate",
                "48000",
                "--channels",
                "2",
                "--latency",
                "5ms",
                "-",
            ]
        );

        let targeted = playback_args(Some("my-sink"), 96_000, 2, DEFAULT_LINUX_LATENCY_MS);
        assert_eq!(
            targeted,
            vec![
                "--raw",
                "--format",
                "s16",
                "--rate",
                "96000",
                "--channels",
                "2",
                "--latency",
                "5ms",
                "--target",
                "my-sink",
                "-",
            ]
        );
    }

    #[tokio::test]
    async fn managed_child_drop_kills_and_reaps_process() {
        let child = Command::new("sleep")
            .arg("60")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .expect("spawn sleep 60");
        let managed = ManagedChild::new(child);
        let pid = managed.id().expect("child must have a pid");
        let proc_path = format!("/proc/{pid}");
        assert!(
            Path::new(&proc_path).exists(),
            "expected {proc_path} to exist"
        );

        drop(managed);

        assert!(
            !Path::new(&proc_path).exists(),
            "expected {proc_path} to be killed and reaped on drop"
        );
    }

    #[tokio::test]
    async fn managed_child_kill_and_wait_reaps_process() {
        let child = Command::new("sleep")
            .arg("60")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .expect("spawn sleep 60");
        let mut managed = ManagedChild::new(child);
        let pid = managed.id().expect("child must have a pid");
        let proc_path = format!("/proc/{pid}");
        assert!(
            Path::new(&proc_path).exists(),
            "expected {proc_path} to exist"
        );

        managed.kill_and_wait().await;

        assert!(
            !Path::new(&proc_path).exists(),
            "expected {proc_path} to be killed and reaped after kill_and_wait"
        );
    }
}
