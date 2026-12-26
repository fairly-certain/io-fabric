//! Live OS peripheral discovery and pure output parsers for Linux and macOS.

use io_fabric_protocol::{
    AudioCodec, AudioFormat, BluetoothDeviceInfo, CapabilityManifest, EndpointDescriptor,
    EndpointDirection, EndpointId, EndpointKind, OsKind, PeerId, ProtocolError,
};
use serde_json::Value;
use std::collections::BTreeSet;
use std::fs::File;
use std::io::Read;
use std::process::{Command, Stdio};
use std::sync::{OnceLock, mpsc};
use std::thread;
use std::time::{Duration, Instant};
use thiserror::Error;

const MAX_HOSTNAME_FILE_BYTES: u64 = 256;
const DEFAULT_CMD_TIMEOUT: Duration = Duration::from_secs(5);
const SYSTEM_PROFILER_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_CMD_OUTPUT_BYTES: u64 = 1024 * 1024;
const CMD_WAIT_POLL_INTERVAL: Duration = Duration::from_millis(20);

static HOSTNAME_CACHE: OnceLock<String> = OnceLock::new();

/// Errors returned while probing local OS audio or Bluetooth subsystems.
#[derive(Debug, Error)]
pub enum DiscoverError {
    #[error(transparent)]
    Protocol(#[from] ProtocolError),
    #[error("failed to parse macOS audio JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported host OS for automatic discovery")]
    UnsupportedOs,
}

/// Raw audio device metadata collected from `CoreAudio` (`cpal`) on macOS.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MacOsAudioDevice {
    pub name: String,
    pub is_input: bool,
    pub is_default: bool,
    pub sample_rate_hz: u32,
    pub channels: u16,
}

/// Enumerate live local audio input and output endpoints without Bluetooth discovery.
///
/// On macOS this queries `CoreAudio` in-process via `cpal` (no subprocesses).
/// On Linux this runs `pactl` only (no `bluetoothctl`).
pub fn discover_local_audio_endpoints() -> Result<Vec<EndpointDescriptor>, DiscoverError> {
    if cfg!(target_os = "linux") {
        let default_sink = run_cmd("pactl", &["get-default-sink"])
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        let default_source = run_cmd("pactl", &["get-default-source"])
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());

        let mut endpoints = Vec::new();
        if let Some(sinks) = run_cmd("pactl", &["list", "short", "sinks"]) {
            endpoints.extend(parse_linux_pactl_short(
                &sinks,
                &EndpointKind::AudioOut,
                EndpointDirection::Sink,
                default_sink.as_deref(),
            ));
        }
        if let Some(sources) = run_cmd("pactl", &["list", "short", "sources"]) {
            endpoints.extend(parse_linux_pactl_short(
                &sources,
                &EndpointKind::AudioIn,
                EndpointDirection::Source,
                default_source.as_deref(),
            ));
        }
        Ok(endpoints)
    } else if cfg!(target_os = "macos") {
        Ok(discover_macos_audio_endpoints())
    } else {
        Err(DiscoverError::UnsupportedOs)
    }
}

/// Discover local paired and connected Bluetooth devices.
///
/// On Linux this invokes `bluetoothctl`. On macOS this runs the slower
/// `system_profiler SPBluetoothDataType -json` probe.
pub fn discover_local_bluetooth_devices() -> Vec<BluetoothDeviceInfo> {
    if cfg!(target_os = "linux") {
        run_cmd("bluetoothctl", &["devices"]).map_or_default(|raw| {
            let connected = run_cmd("bluetoothctl", &["devices", "Connected"]).unwrap_or_default();
            parse_linux_bluetoothctl_devices(&raw, &connected)
        })
    } else if cfg!(target_os = "macos") {
        let json = run_cmd_bounded(
            "system_profiler",
            &["SPBluetoothDataType", "-json"],
            SYSTEM_PROFILER_TIMEOUT,
            MAX_CMD_OUTPUT_BYTES,
        )
        .unwrap_or_default();
        if json.trim().is_empty() {
            Vec::new()
        } else {
            parse_macos_spbluetooth_json(&json).unwrap_or_default()
        }
    } else {
        Vec::new()
    }
}

/// Probe the current machine on the fast path and build a live [`CapabilityManifest`].
///
/// On macOS this uses in-process `cpal` audio enumeration and leaves `bluetooth_devices`
/// empty to avoid spawning slow `system_profiler` subprocesses. On Linux it also calls
/// `bluetoothctl` to preserve existing `io-fabric discover` behaviour.
pub fn discover_local_manifest(
    peer_override: Option<&str>,
) -> Result<CapabilityManifest, DiscoverError> {
    let (peer_id, hostname, os) = local_peer_identity(peer_override)?;
    let endpoints = discover_local_audio_endpoints()?;
    let bluetooth_devices = if cfg!(target_os = "linux") {
        discover_local_bluetooth_devices()
    } else {
        Vec::new()
    };

    Ok(CapabilityManifest {
        peer_id,
        hostname,
        os,
        endpoints,
        bluetooth_devices,
    })
}

/// Probe the current machine including slower Bluetooth discovery on all supported OSes.
pub fn discover_local_manifest_full(
    peer_override: Option<&str>,
) -> Result<CapabilityManifest, DiscoverError> {
    let (peer_id, hostname, os) = local_peer_identity(peer_override)?;
    let endpoints = discover_local_audio_endpoints()?;
    let bluetooth_devices = discover_local_bluetooth_devices();

    Ok(CapabilityManifest {
        peer_id,
        hostname,
        os,
        endpoints,
        bluetooth_devices,
    })
}

/// Convert raw macOS `CoreAudio` device metadata into typed [`EndpointDescriptor`]s.
///
/// Sanitises names into stable IDs, disambiguates colliding IDs with `-2`, `-3`, … suffixes,
/// and marks `"Plugged-In"` / `"IO Fabric"` endpoints as supporting virtual injection.
pub fn build_macos_audio_endpoints(devices: &[MacOsAudioDevice]) -> Vec<EndpointDescriptor> {
    let mut seen_ids = BTreeSet::new();
    let mut out = Vec::with_capacity(devices.len());

    for dev in devices {
        let (kind, direction, suffix, codec) = if dev.is_input {
            (
                EndpointKind::AudioIn,
                EndpointDirection::Source,
                "in",
                AudioCodec::Opus5ms,
            )
        } else {
            (
                EndpointKind::AudioOut,
                EndpointDirection::Sink,
                "out",
                AudioCodec::Opus10ms,
            )
        };

        let base_id = format!("{}-{suffix}", sanitise_id(&dev.name));
        let candidate = if seen_ids.insert(base_id.clone()) {
            base_id
        } else {
            let mut n = 2usize;
            loop {
                let next = format!("{base_id}-{n}");
                if seen_ids.insert(next.clone()) {
                    break next;
                }
                n += 1;
            }
        };

        let Ok(id) = EndpointId::new(candidate) else {
            continue;
        };

        out.push(EndpointDescriptor {
            id,
            label: dev.name.clone(),
            kind,
            direction,
            supports_virtual_injection: dev.name.contains("Plugged-In")
                || dev.name.contains("IO Fabric"),
            audio_format: Some(AudioFormat {
                sample_rate_hz: dev.sample_rate_hz,
                channels: dev.channels.clamp(1, 255) as u8,
                codec,
            }),
            bluetooth_mac: None,
            tags: Vec::new(),
            is_default: dev.is_default,
        });
    }

    out
}

/// Parse `pactl list short sinks` or `pactl list short sources` into typed [`EndpointDescriptor`]s.
pub fn parse_linux_pactl_short(
    stdout: &str,
    kind: &EndpointKind,
    direction: EndpointDirection,
    default_name: Option<&str>,
) -> Vec<EndpointDescriptor> {
    let mut out = Vec::new();
    for line in stdout.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 4 {
            continue;
        }
        let name = cols[1].trim();
        // Skip PipeWire monitor mirror sources when listing physical microphones.
        if *kind == EndpointKind::AudioIn && name.ends_with(".monitor") {
            continue;
        }
        let Ok(id) = EndpointId::new(sanitise_id(name)) else {
            continue;
        };
        let audio_format = Some(parse_pactl_sample_spec(cols[3], kind));
        let bluetooth_mac = extract_bluez_mac(name);
        out.push(EndpointDescriptor {
            id,
            label: name.to_owned(),
            kind: kind.clone(),
            direction,
            supports_virtual_injection: name.contains("plugged") || name.contains("io-fabric"),
            audio_format,
            bluetooth_mac,
            tags: Vec::new(),
            is_default: default_name == Some(name),
        });
    }
    out
}

/// Parse `bluetoothctl devices` alongside `bluetoothctl devices Connected`.
pub fn parse_linux_bluetoothctl_devices(
    all_stdout: &str,
    connected_stdout: &str,
) -> Vec<BluetoothDeviceInfo> {
    let connected_macs: Vec<String> = connected_stdout
        .lines()
        .filter_map(|line| {
            let mut parts = line.split_whitespace();
            let prefix = parts.next()?;
            let mac = parts.next()?;
            (prefix == "Device").then(|| mac.to_ascii_uppercase())
        })
        .collect();

    all_stdout
        .lines()
        .filter_map(|line| {
            let rest = line.strip_prefix("Device ")?;
            let (mac, name) = rest.split_once(' ')?;
            let mac_up = mac.to_ascii_uppercase();
            Some(BluetoothDeviceInfo {
                connected: connected_macs.contains(&mac_up),
                mac_address: mac_up,
                name: name.trim().to_owned(),
                multipoint: false,
                supports_a2dp: true,
                supports_hfp: true,
            })
        })
        .collect()
}

/// Parse `system_profiler SPAudioDataType -json` output into typed macOS [`EndpointDescriptor`]s.
pub fn parse_macos_spaudio_json(json_str: &str) -> Result<Vec<EndpointDescriptor>, DiscoverError> {
    let root: Value = serde_json::from_str(json_str)?;
    let mut out = Vec::new();
    let Some(groups) = root.get("SPAudioDataType").and_then(Value::as_array) else {
        return Ok(out);
    };

    for group in groups {
        let Some(items) = group.get("_items").and_then(Value::as_array) else {
            continue;
        };
        for item in items {
            let Some(name) = item.get("_name").and_then(Value::as_str) else {
                continue;
            };
            let sample_rate_hz = item
                .get("coreaudio_device_srate")
                .and_then(Value::as_u64)
                .map_or(48_000, |v| v as u32);
            let is_bt = item
                .get("coreaudio_device_transport")
                .and_then(Value::as_str)
                .is_some_and(|t| t.contains("bluetooth"));

            if let Some(out_ch) = item.get("coreaudio_device_output").and_then(Value::as_u64)
                && out_ch > 0
                && let Ok(id) = EndpointId::new(format!("{}-out", sanitise_id(name)))
            {
                let is_default = item
                    .get("coreaudio_default_audio_output_device")
                    .and_then(Value::as_str)
                    == Some("spaudio_yes");
                out.push(EndpointDescriptor {
                    id,
                    label: name.to_owned(),
                    kind: EndpointKind::AudioOut,
                    direction: EndpointDirection::Sink,
                    supports_virtual_injection: name.contains("Plugged-In")
                        || name.contains("IO Fabric"),
                    audio_format: Some(AudioFormat {
                        sample_rate_hz,
                        channels: out_ch.min(255) as u8,
                        codec: AudioCodec::Opus10ms,
                    }),
                    bluetooth_mac: is_bt.then(|| "macos-bluetooth-paired".to_owned()),
                    tags: Vec::new(),
                    is_default,
                });
            }

            if let Some(in_ch) = item.get("coreaudio_device_input").and_then(Value::as_u64)
                && in_ch > 0
                && let Ok(id) = EndpointId::new(format!("{}-in", sanitise_id(name)))
            {
                let is_default = item
                    .get("coreaudio_default_audio_input_device")
                    .and_then(Value::as_str)
                    == Some("spaudio_yes");
                out.push(EndpointDescriptor {
                    id,
                    label: name.to_owned(),
                    kind: EndpointKind::AudioIn,
                    direction: EndpointDirection::Source,
                    supports_virtual_injection: name.contains("Plugged-In")
                        || name.contains("IO Fabric"),
                    audio_format: Some(AudioFormat {
                        sample_rate_hz,
                        channels: in_ch.min(255) as u8,
                        codec: AudioCodec::Opus5ms,
                    }),
                    bluetooth_mac: is_bt.then(|| "macos-bluetooth-paired".to_owned()),
                    tags: Vec::new(),
                    is_default,
                });
            }
        }
    }
    Ok(out)
}

/// Parse `system_profiler SPBluetoothDataType -json` output into [`BluetoothDeviceInfo`] entries.
pub fn parse_macos_spbluetooth_json(
    json_str: &str,
) -> Result<Vec<BluetoothDeviceInfo>, DiscoverError> {
    let root: Value = serde_json::from_str(json_str)?;
    let mut out = Vec::new();
    let Some(groups) = root.get("SPBluetoothDataType").and_then(Value::as_array) else {
        return Ok(out);
    };

    for group in groups {
        for (key, connected) in [("device_connected", true), ("device_not_connected", false)] {
            let Some(entries) = group.get(key).and_then(Value::as_array) else {
                continue;
            };
            for entry in entries {
                let Some(obj) = entry.as_object() else {
                    continue;
                };
                for (name, details) in obj {
                    let Some(addr) = details
                        .get("device_address")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    else {
                        continue;
                    };
                    out.push(BluetoothDeviceInfo {
                        connected,
                        mac_address: addr.to_ascii_uppercase(),
                        name: name.trim().to_owned(),
                        multipoint: false,
                        supports_a2dp: true,
                        supports_hfp: true,
                    });
                }
            }
        }
    }

    Ok(out)
}

fn local_peer_identity(
    peer_override: Option<&str>,
) -> Result<(PeerId, String, OsKind), DiscoverError> {
    let os = if cfg!(target_os = "linux") {
        OsKind::Linux
    } else if cfg!(target_os = "macos") {
        OsKind::MacOs
    } else {
        return Err(DiscoverError::UnsupportedOs);
    };
    let hostname = read_hostname();
    let peer_raw = peer_override.unwrap_or(&hostname);
    let peer_id = PeerId::new(sanitise_id(peer_raw))?;
    Ok((peer_id, hostname, os))
}

#[cfg(target_os = "macos")]
fn discover_macos_audio_endpoints() -> Vec<EndpointDescriptor> {
    use cpal::traits::{DeviceTrait, HostTrait};

    let host = cpal::default_host();
    let default_out_name = host
        .default_output_device()
        .and_then(|d| d.description().ok().map(|desc| desc.name().to_owned()));
    let default_in_name = host
        .default_input_device()
        .and_then(|d| d.description().ok().map(|desc| desc.name().to_owned()));

    let mut devices = Vec::new();
    let mut default_out_marked = false;
    if let Ok(outputs) = host.output_devices() {
        for dev in outputs {
            let Ok(desc) = dev.description() else {
                continue;
            };
            let name = desc.name().to_owned();
            let (sample_rate_hz, channels) = dev
                .default_output_config()
                .map_or((48_000, 2), |cfg| (cfg.sample_rate(), cfg.channels()));
            let is_default =
                !default_out_marked && default_out_name.as_deref() == Some(name.as_str());
            if is_default {
                default_out_marked = true;
            }
            devices.push(MacOsAudioDevice {
                name,
                is_input: false,
                is_default,
                sample_rate_hz,
                channels,
            });
        }
    }

    let mut default_in_marked = false;
    if let Ok(inputs) = host.input_devices() {
        for dev in inputs {
            let Ok(desc) = dev.description() else {
                continue;
            };
            let name = desc.name().to_owned();
            let (sample_rate_hz, channels) = dev
                .default_input_config()
                .map_or((48_000, 1), |cfg| (cfg.sample_rate(), cfg.channels()));
            let is_default =
                !default_in_marked && default_in_name.as_deref() == Some(name.as_str());
            if is_default {
                default_in_marked = true;
            }
            devices.push(MacOsAudioDevice {
                name,
                is_input: true,
                is_default,
                sample_rate_hz,
                channels,
            });
        }
    }

    build_macos_audio_endpoints(&devices)
}

#[cfg(not(target_os = "macos"))]
fn discover_macos_audio_endpoints() -> Vec<EndpointDescriptor> {
    Vec::new()
}

fn parse_pactl_sample_spec(spec: &str, kind: &EndpointKind) -> AudioFormat {
    let mut channels = 2u8;
    let mut sample_rate_hz = 48_000u32;
    for token in spec.split_whitespace() {
        if let Some(ch) = token.strip_suffix("ch")
            && let Ok(parsed) = ch.parse::<u8>()
        {
            channels = parsed;
        }
        if let Some(hz) = token.strip_suffix("Hz")
            && let Ok(parsed) = hz.parse::<u32>()
        {
            sample_rate_hz = parsed;
        }
    }
    AudioFormat {
        sample_rate_hz,
        channels,
        codec: if *kind == EndpointKind::AudioIn {
            AudioCodec::Opus5ms
        } else {
            AudioCodec::Opus10ms
        },
    }
}

fn extract_bluez_mac(device_name: &str) -> Option<String> {
    let rest = device_name
        .strip_prefix("bluez_output.")
        .or_else(|| device_name.strip_prefix("bluez_input."))?;
    let mac_part = rest.split('.').next()?;
    let parts: Vec<&str> = mac_part.split('_').collect();
    if parts.len() == 6 && parts.iter().all(|p| p.len() == 2) {
        Some(parts.join(":").to_ascii_uppercase())
    } else {
        None
    }
}

fn read_hostname() -> String {
    HOSTNAME_CACHE
        .get_or_init(|| {
            if let Ok(env_host) = std::env::var("HOSTNAME") {
                let trimmed = env_host.trim();
                if !trimmed.is_empty() {
                    return trimmed.to_owned();
                }
            }
            if let Some(file_host) = read_etc_hostname() {
                return file_host;
            }
            run_cmd("hostname", &[])
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "local-peer".to_owned())
        })
        .clone()
}

fn read_etc_hostname() -> Option<String> {
    let file = File::open("/etc/hostname").ok()?;
    let mut buf = String::new();
    file.take(MAX_HOSTNAME_FILE_BYTES)
        .read_to_string(&mut buf)
        .ok()?;
    let trimmed = buf.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

fn run_cmd(program: &str, args: &[&str]) -> Option<String> {
    run_cmd_bounded(program, args, DEFAULT_CMD_TIMEOUT, MAX_CMD_OUTPUT_BYTES)
}

/// Run a subprocess with a wall-clock timeout and strict stdout byte cap.
///
/// Kills and reaps the child if it exceeds `timeout`, writes more than `max_bytes`
/// to stdout, or fails to read stdout. Returns `None` on non-zero exit status.
pub(crate) fn run_cmd_bounded(
    program: &str,
    args: &[&str],
    timeout: Duration,
    max_bytes: u64,
) -> Option<String> {
    let deadline = Instant::now() + timeout;
    #[expect(
        clippy::disallowed_methods,
        reason = "home(subprocess): bounded timeout and stdout byte-cap subprocess helper"
    )]
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    let Some(stdout) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return None;
    };

    let read_limit = max_bytes.saturating_add(1);
    let (tx, rx) = mpsc::channel();
    #[expect(
        clippy::disallowed_methods,
        reason = "home(subprocess): stdout reader thread detached on timeout to avoid blocking past deadline"
    )]
    let reader = thread::spawn(move || {
        let mut buf = Vec::new();
        let res = stdout.take(read_limit).read_to_end(&mut buf).map(|_| buf);
        let _ = tx.send(res);
    });

    let remaining = deadline.saturating_duration_since(Instant::now());
    let Ok(Ok(bytes)) = rx.recv_timeout(remaining) else {
        let _ = child.kill();
        let _ = child.wait();
        // Detach the reader thread on timeout/error: a descendant process may still hold
        // the inherited stdout fd open after the direct child is reaped, and joining here
        // would block the caller past the deadline.
        drop(reader);
        return None;
    };

    if bytes.len() as u64 > max_bytes {
        let _ = child.kill();
        let _ = child.wait();
        let _ = reader.join();
        return None;
    }

    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                let sleep_for = deadline
                    .saturating_duration_since(Instant::now())
                    .min(CMD_WAIT_POLL_INTERVAL);
                #[expect(
                    clippy::disallowed_methods,
                    reason = "home(subprocess): bounded poll interval waiting for child exit before deadline"
                )]
                thread::sleep(sleep_for);
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };

    let _ = reader.join();
    status
        .filter(std::process::ExitStatus::success)
        .map(|_| String::from_utf8_lossy(&bytes).into_owned())
}

fn sanitise_id(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.' | ':') {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('-') {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches('-').to_owned();
    if trimmed.is_empty() {
        "endpoint".to_owned()
    } else {
        trimmed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_linux_pipewire_pactl_and_bluez_output() {
        let sinks = "\
38\talsa_output.pci-0000_c4_00.6.analog-stereo\tPipeWire\tfloat32le 2ch 48000Hz\tRUNNING
99\tbluez_output.AA_BB_CC_DD_EE_01.1\tPipeWire\ts16le 2ch 48000Hz\tIDLE
";
        let eps = parse_linux_pactl_short(
            sinks,
            &EndpointKind::AudioOut,
            EndpointDirection::Sink,
            Some("alsa_output.pci-0000_c4_00.6.analog-stereo"),
        );
        assert_eq!(eps.len(), 2);
        assert!(eps[0].is_default);
        assert_eq!(eps[1].bluetooth_mac.as_deref(), Some("AA:BB:CC:DD:EE:01"));

        let bt = parse_linux_bluetoothctl_devices(
            "Device AA:BB:CC:DD:EE:01 HUAWEI FreeBuds 7i\n",
            "Device AA:BB:CC:DD:EE:01 HUAWEI FreeBuds 7i\n",
        );
        assert_eq!(bt.len(), 1);
        assert!(bt[0].connected);
        assert_eq!(bt[0].name, "HUAWEI FreeBuds 7i");
    }

    #[test]
    fn parses_macos_spaudio_json_for_freebuds_and_macbook_mic() {
        let fixture = r#"{
            "SPAudioDataType": [{
                "_items": [
                    {
                        "_name": "HUAWEI FreeBuds 7i",
                        "coreaudio_device_output": 2,
                        "coreaudio_device_srate": 44100,
                        "coreaudio_device_transport": "coreaudio_device_type_bluetooth",
                        "coreaudio_default_audio_output_device": "spaudio_yes"
                    },
                    {
                        "_name": "MacBook Pro Microphone",
                        "coreaudio_device_input": 1,
                        "coreaudio_device_srate": 48000,
                        "coreaudio_device_transport": "coreaudio_device_type_builtin"
                    }
                ]
            }]
        }"#;
        let eps = parse_macos_spaudio_json(fixture).unwrap();
        assert_eq!(eps.len(), 2);
        assert_eq!(eps[0].kind, EndpointKind::AudioOut);
        assert!(eps[0].is_default);
        assert!(eps[0].bluetooth_mac.is_some());
        assert_eq!(eps[1].kind, EndpointKind::AudioIn);
        assert_eq!(eps[1].audio_format.unwrap().sample_rate_hz, 48_000);
    }

    #[test]
    fn builds_macos_audio_endpoints_with_dedup_default_and_virtual_flag() {
        let raw = vec![
            MacOsAudioDevice {
                name: "HUAWEI FreeBuds 7i".to_owned(),
                is_input: false,
                is_default: true,
                sample_rate_hz: 44_100,
                channels: 2,
            },
            MacOsAudioDevice {
                name: "USB Headset".to_owned(),
                is_input: false,
                is_default: false,
                sample_rate_hz: 48_000,
                channels: 2,
            },
            MacOsAudioDevice {
                name: "USB Headset".to_owned(),
                is_input: false,
                is_default: false,
                sample_rate_hz: 48_000,
                channels: 2,
            },
            MacOsAudioDevice {
                name: "USB Headset!".to_owned(),
                is_input: false,
                is_default: false,
                sample_rate_hz: 48_000,
                channels: 2,
            },
            MacOsAudioDevice {
                name: "Plugged-In Virtual Mic".to_owned(),
                is_input: true,
                is_default: true,
                sample_rate_hz: 48_000,
                channels: 1,
            },
            MacOsAudioDevice {
                name: "IO Fabric Sink".to_owned(),
                is_input: false,
                is_default: false,
                sample_rate_hz: 48_000,
                channels: 2,
            },
        ];

        let eps = build_macos_audio_endpoints(&raw);
        assert_eq!(eps.len(), 6);

        assert_eq!(eps[0].id.as_str(), "huawei-freebuds-7i-out");
        assert!(eps[0].is_default);
        assert!(!eps[0].supports_virtual_injection);
        assert_eq!(eps[0].kind, EndpointKind::AudioOut);
        assert_eq!(eps[0].direction, EndpointDirection::Sink);
        let fmt0 = eps[0].audio_format.unwrap();
        assert_eq!(fmt0.sample_rate_hz, 44_100);
        assert_eq!(fmt0.channels, 2);
        assert_eq!(fmt0.codec, AudioCodec::Opus10ms);

        assert_eq!(eps[1].id.as_str(), "usb-headset-out");
        assert_eq!(eps[2].id.as_str(), "usb-headset-out-2");
        assert_eq!(eps[3].id.as_str(), "usb-headset-out-3");

        assert_eq!(eps[4].id.as_str(), "plugged-in-virtual-mic-in");
        assert!(eps[4].is_default);
        assert!(eps[4].supports_virtual_injection);
        assert_eq!(eps[4].kind, EndpointKind::AudioIn);
        assert_eq!(eps[4].direction, EndpointDirection::Source);
        assert_eq!(eps[4].audio_format.unwrap().codec, AudioCodec::Opus5ms);

        assert_eq!(eps[5].id.as_str(), "io-fabric-sink-out");
        assert!(eps[5].supports_virtual_injection);
    }

    #[test]
    fn parses_macos_spbluetooth_json_connected_and_paired() {
        let fixture = r#"{
            "SPBluetoothDataType": [{
                "device_connected": [
                    {
                        "HUAWEI FreeBuds 7i": {
                            "device_address": "aa:bb:cc:dd:ee:01",
                            "device_minorType": "Headphones"
                        }
                    }
                ],
                "device_not_connected": [
                    {
                        "AirPods Pro": {
                            "device_address": "11:22:33:44:55:66"
                        }
                    },
                    {
                        "Broken Entry": {}
                    }
                ]
            }]
        }"#;

        let bt = parse_macos_spbluetooth_json(fixture).unwrap();
        assert_eq!(bt.len(), 2);
        assert!(bt[0].connected);
        assert_eq!(bt[0].name, "HUAWEI FreeBuds 7i");
        assert_eq!(bt[0].mac_address, "AA:BB:CC:DD:EE:01");
        assert!(!bt[1].connected);
        assert_eq!(bt[1].name, "AirPods Pro");
        assert_eq!(bt[1].mac_address, "11:22:33:44:55:66");
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn discover_local_audio_endpoints_succeeds_on_supported_host() {
        let eps = discover_local_audio_endpoints();
        assert!(
            eps.is_ok(),
            "expected Ok from local audio discovery: {eps:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn run_cmd_bounded_enforces_exit_code_timeout_and_stdout_cap() {
        let ok = run_cmd_bounded("sh", &["-c", "printf hello"], Duration::from_secs(2), 64);
        assert_eq!(ok.as_deref(), Some("hello"));

        let nonzero = run_cmd_bounded(
            "sh",
            &["-c", "printf oops; exit 3"],
            Duration::from_secs(2),
            64,
        );
        assert_eq!(nonzero, None);

        let exact_cap = run_cmd_bounded("sh", &["-c", "printf 12345"], Duration::from_secs(2), 5);
        assert_eq!(exact_cap.as_deref(), Some("12345"));

        let truncated = run_cmd_bounded("sh", &["-c", "printf 123456"], Duration::from_secs(2), 5);
        assert_eq!(truncated, None);

        let start = Instant::now();
        let timed_out = run_cmd_bounded("sh", &["-c", "sleep 1"], Duration::from_millis(120), 64);
        assert_eq!(timed_out, None);
        assert!(
            start.elapsed() < Duration::from_millis(700),
            "expected timeout kill to return promptly even if a child forks, elapsed={:?}",
            start.elapsed()
        );
    }
}
