//! Zero-root Linux `PipeWire` audio backend (`pw-loopback` virtual mic, `pw-record` capture,
//! and `pw-play` playback) requiring zero C `-dev` headers and zero `unsafe`.

use crate::AudioError;
use std::process::Stdio;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

/// Zero-root `PipeWire` virtual microphone backed by `pw-loopback` + `pw-play`.
///
/// Exposes a real OS `Audio/Source` (`"IO Fabric Mic"`) visible to `wpctl`, `hex`,
/// browsers, and calls. Dropping this handle terminates both processes cleanly.
#[derive(Debug)]
pub struct LinuxVirtualMic {
    node_name: String,
    loopback: Child,
    feeder: Child,
    stdin: ChildStdin,
}

impl LinuxVirtualMic {
    /// Spawn a fresh zero-root `PipeWire` virtual microphone node.
    pub async fn spawn(
        node_name: &str,
        description: &str,
        sample_rate_hz: u32,
        channels: u8,
    ) -> Result<Self, AudioError> {
        let sink_name = format!("{node_name}-feed");
        let capture_props = format!(
            "media.class=Audio/Sink node.name={sink_name} node.description=\"{description} Feed\" priority.session=0"
        );
        let playback_props = format!(
            "media.class=Audio/Source node.name={node_name} node.description=\"{description}\""
        );

        let mut loopback = Command::new("pw-loopback")
            .args([
                "-n",
                node_name,
                "-c",
                &channels.to_string(),
                "-l",
                "10",
                "--capture-props",
                &capture_props,
                "--playback-props",
                &playback_props,
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()?;

        // Brief settle window so WirePlumber registers the feed sink before pw-play targets it.
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        if let Some(status) = loopback.try_wait()? {
            return Err(AudioError::Backend(format!(
                "pw-loopback exited early with {status}"
            )));
        }

        let mut feeder = Command::new("pw-play")
            .args([
                "--raw",
                "--format",
                "s16",
                "--rate",
                &sample_rate_hz.to_string(),
                "--channels",
                &channels.to_string(),
                "--latency",
                "10ms",
                "--target",
                &sink_name,
                "-",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()?;

        let stdin = feeder
            .stdin
            .take()
            .ok_or_else(|| AudioError::Backend("pw-play stdin missing".into()))?;

        Ok(Self {
            node_name: node_name.to_owned(),
            loopback,
            feeder,
            stdin,
        })
    }

    /// `PipeWire` node name exposed to OS apps.
    #[must_use]
    pub fn node_name(&self) -> &str {
        &self.node_name
    }

    /// Write raw interleaved S16LE PCM bytes into the virtual microphone.
    pub async fn write_pcm(&mut self, bytes: &[u8]) -> Result<(), AudioError> {
        self.stdin.write_all(bytes).await?;
        Ok(())
    }

    /// Cleanly terminate the virtual microphone so the OS source vanishes immediately.
    pub async fn close(mut self) {
        let _ = self.feeder.kill().await;
        let _ = self.loopback.kill().await;
    }
}

/// Live `PipeWire` audio capture (`pw-record`) supporting any physical mic or sink monitor.
#[derive(Debug)]
pub struct LinuxAudioCapture {
    _child: Child,
    stdout: ChildStdout,
}

impl LinuxAudioCapture {
    /// Start capturing raw S16LE PCM from `target` (or the default `PipeWire` source/monitor).
    pub fn spawn(
        target: Option<&str>,
        capture_sink_monitor: bool,
        sample_rate_hz: u32,
        channels: u8,
    ) -> Result<Self, AudioError> {
        let mut cmd = Command::new("pw-record");
        cmd.args([
            "--raw",
            "--format",
            "s16",
            "--rate",
            &sample_rate_hz.to_string(),
            "--channels",
            &channels.to_string(),
            "--latency",
            "10ms",
        ]);
        if capture_sink_monitor {
            cmd.args(["-P", "stream.capture.sink=true"]);
        }
        if let Some(t) = target {
            cmd.args(["--target", t]);
        }
        cmd.arg("-")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);

        let mut child = cmd.spawn()?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| AudioError::Backend("pw-record stdout missing".into()))?;
        Ok(Self {
            _child: child,
            stdout,
        })
    }

    /// Read one exact-sized PCM frame chunk.
    pub async fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), AudioError> {
        self.stdout.read_exact(buf).await?;
        Ok(())
    }
}

/// Live `PipeWire` audio playback (`pw-play`) into any explicit sink or default output.
#[derive(Debug)]
pub struct LinuxAudioPlayback {
    _child: Child,
    stdin: ChildStdin,
}

impl LinuxAudioPlayback {
    /// Open a raw S16LE playback stream into `target` (or default `PipeWire` output sink).
    pub fn spawn(
        target: Option<&str>,
        sample_rate_hz: u32,
        channels: u8,
    ) -> Result<Self, AudioError> {
        let mut cmd = Command::new("pw-play");
        cmd.args([
            "--raw",
            "--format",
            "s16",
            "--rate",
            &sample_rate_hz.to_string(),
            "--channels",
            &channels.to_string(),
            "--latency",
            "10ms",
        ]);
        if let Some(t) = target {
            cmd.args(["--target", t]);
        }
        cmd.arg("-")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);

        let mut child = cmd.spawn()?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| AudioError::Backend("pw-play stdin missing".into()))?;
        Ok(Self {
            _child: child,
            stdin,
        })
    }

    /// Write raw interleaved S16LE PCM bytes to local output.
    pub async fn write_pcm(&mut self, bytes: &[u8]) -> Result<(), AudioError> {
        self.stdin.write_all(bytes).await?;
        Ok(())
    }
}
