//! Live OS peripheral discovery and pure output parsers for Linux and macOS.

use io_fabric_protocol::{
    AudioCodec, AudioFormat, BluetoothDeviceInfo, CapabilityManifest, EndpointDescriptor,
    EndpointDirection, EndpointId, EndpointKind, OsKind, PeerId, ProtocolError,
};
use serde_json::Value;
use std::process::Command;
use thiserror::Error;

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

/// Probe the current machine and build a live [`CapabilityManifest`].
pub fn discover_local_manifest(
    peer_override: Option<&str>,
) -> Result<CapabilityManifest, DiscoverError> {
    let hostname = read_hostname();
    let peer_raw = peer_override.unwrap_or(&hostname);
    let peer_id = PeerId::new(sanitise_id(peer_raw))?;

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

        let bluetooth_devices = run_cmd("bluetoothctl", &["devices"]).map_or_default(|raw| {
            let connected = run_cmd("bluetoothctl", &["devices", "Connected"]).unwrap_or_default();
            parse_linux_bluetoothctl_devices(&raw, &connected)
        });

        Ok(CapabilityManifest {
            peer_id,
            hostname,
            os: OsKind::Linux,
            endpoints,
            bluetooth_devices,
        })
    } else if cfg!(target_os = "macos") {
        let json = run_cmd("system_profiler", &["SPAudioDataType", "-json"]).unwrap_or_default();
        let endpoints = if json.trim().is_empty() {
            Vec::new()
        } else {
            parse_macos_spaudio_json(&json)?
        };
        Ok(CapabilityManifest {
            peer_id,
            hostname,
            os: OsKind::MacOs,
            endpoints,
            bluetooth_devices: Vec::new(),
        })
    } else {
        Err(DiscoverError::UnsupportedOs)
    }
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
    run_cmd("hostname", &[])
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "local-peer".to_owned())
}

fn run_cmd(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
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
}
