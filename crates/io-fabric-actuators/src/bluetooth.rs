//! Guarded Tier 1 Bluetooth radio handoff planner for Linux (`BlueZ` + `PipeWire`),
//! macOS (`IOBluetooth` / `blueutil` + `CoreAudio`), and iPadOS (multipoint yield + Shortcuts).

use io_fabric_protocol::{OsKind, PeerId};
use serde::{Deserialize, Serialize};

/// One concrete, auditable radio handoff step on a target peer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BluetoothStep {
    pub peer: PeerId,
    pub os: OsKind,
    pub summary: String,
    pub command_hint: String,
}

/// Complete ordered handoff plan moving a Bluetooth headset cleanly from one peer to another.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BluetoothSwapPlan {
    pub bluetooth_mac: String,
    pub prefer_a2dp_only: bool,
    pub estimated_handoff_ms: u32,
    pub steps: Vec<BluetoothStep>,
}

/// Synthesise an ordered, non-destructive Bluetooth handoff plan from `from_peer` to `to_peer`.
pub fn plan_bluetooth_swap(
    from_peer: &PeerId,
    from_os: OsKind,
    to_peer: &PeerId,
    to_os: OsKind,
    bluetooth_mac: &str,
    prefer_a2dp_only: bool,
) -> BluetoothSwapPlan {
    let mut steps = Vec::new();

    // Step 1: Politely yield the active radio link on the current owner.
    let yield_hint = match from_os {
        OsKind::Linux => format!("bluetoothctl disconnect {bluetooth_mac}"),
        OsKind::MacOs => format!("blueutil --disconnect {bluetooth_mac}"),
        OsKind::IPadOs | OsKind::IOs => {
            "Pause active AVAudioSession on iPadOS/iOS companion to yield multipoint".to_owned()
        }
        _ => format!("Release Bluetooth link {bluetooth_mac}"),
    };
    steps.push(BluetoothStep {
        peer: from_peer.clone(),
        os: from_os,
        summary: format!("Yield Bluetooth audio link {bluetooth_mac} on {from_peer}"),
        command_hint: yield_hint,
    });

    // Step 2: Claim the headset on the target peer with profile hygiene.
    let card_slug = bluetooth_mac.replace(':', "_");
    match to_os {
        OsKind::Linux => {
            steps.push(BluetoothStep {
                peer: to_peer.clone(),
                os: to_os,
                summary: format!("Connect {bluetooth_mac} via BlueZ"),
                command_hint: format!("bluetoothctl connect {bluetooth_mac}"),
            });
            let profile = if prefer_a2dp_only {
                "a2dp-sink"
            } else {
                "headset-head-unit"
            };
            steps.push(BluetoothStep {
                peer: to_peer.clone(),
                os: to_os,
                summary: format!(
                    "Pin PipeWire card profile to {profile} to avoid accidental 16 kHz HFP drop"
                ),
                command_hint: format!("pactl set-card-profile bluez_card.{card_slug} {profile}"),
            });
        }
        OsKind::MacOs => {
            steps.push(BluetoothStep {
                peer: to_peer.clone(),
                os: to_os,
                summary: format!("Connect {bluetooth_mac} via IOBluetooth / blueutil"),
                command_hint: format!("blueutil --connect {bluetooth_mac}"),
            });
            steps.push(BluetoothStep {
                peer: to_peer.clone(),
                os: to_os,
                summary: "Set CoreAudio default output to headset (keep MacBook/USB mic separate to stay in A2DP)"
                    .to_owned(),
                command_hint: "SwitchAudioSource -t output -s \"<Headset Name>\"".to_owned(),
            });
        }
        OsKind::IPadOs | OsKind::IOs => {
            steps.push(BluetoothStep {
                peer: to_peer.clone(),
                os: to_os,
                summary: "Claim multipoint / H1-H2 audio route via iPadOS AVAudioSession or Shortcuts"
                    .to_owned(),
                command_hint:
                    "Shortcuts: Set Playback Destination -> <Headset Name> (or activate companion AVAudioSession)"
                        .to_owned(),
            });
        }
        _ => {
            steps.push(BluetoothStep {
                peer: to_peer.clone(),
                os: to_os,
                summary: format!("Connect Bluetooth headset {bluetooth_mac}"),
                command_hint: format!("connect {bluetooth_mac}"),
            });
        }
    }

    BluetoothSwapPlan {
        bluetooth_mac: bluetooth_mac.to_owned(),
        prefer_a2dp_only,
        estimated_handoff_ms: 1_500,
        steps,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linux_handoff_pins_a2dp_profile_when_requested() {
        let mac = PeerId::new("mac").unwrap();
        let linux = PeerId::new("actuallymaybe-linux").unwrap();
        let plan = plan_bluetooth_swap(
            &mac,
            OsKind::MacOs,
            &linux,
            OsKind::Linux,
            "AA:BB:CC:DD:EE:01",
            true,
        );
        assert_eq!(plan.steps.len(), 3);
        assert!(plan.steps[0].command_hint.contains("blueutil --disconnect"));
        assert!(plan.steps[2].command_hint.contains("a2dp-sink"));
    }

    #[test]
    fn ipad_handoff_yields_on_mac_and_guides_ios_claim() {
        let mac = PeerId::new("mac").unwrap();
        let ipad = PeerId::new("ipad").unwrap();
        let plan = plan_bluetooth_swap(
            &mac,
            OsKind::MacOs,
            &ipad,
            OsKind::IPadOs,
            "AA:BB:CC:DD:EE:01",
            true,
        );
        assert_eq!(plan.steps.len(), 2);
        assert_eq!(plan.steps[1].os, OsKind::IPadOs);
        assert!(
            plan.steps[1]
                .command_hint
                .contains("Set Playback Destination")
        );
    }
}
