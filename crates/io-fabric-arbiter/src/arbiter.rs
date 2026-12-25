//! Deterministic single-source-of-truth lease arbiter, call auto-pinning guard,
//! WASN best-mic selector, and three-tier handoff planner.

use crate::focus::{FocusError, FocusTransition, SpatialFocusGraph};
use io_fabric_protocol::{
    ActiveLease, CapabilityManifest, EndpointDescriptor, EndpointDirection, EndpointId,
    EndpointKind, Epoch, HandoffTier, LeaseId, LeaseSpec, MicSignalReport, PeerId, ProtocolError,
    RouteAction, RoutingPolicy, SpatialEdge,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

/// Errors emitted by [`LeaseArbiter`].
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ArbiterError {
    #[error(transparent)]
    Protocol(#[from] ProtocolError),
    #[error(transparent)]
    Focus(#[from] FocusError),
    #[error("peer {0} has no registered capability manifest")]
    UnknownManifest(PeerId),
    #[error("parent lease {0} is missing or expired")]
    UnknownParentLease(LeaseId),
    #[error("endpoint {endpoint} on peer {peer} does not exist")]
    UnknownEndpoint { peer: PeerId, endpoint: EndpointId },
}

/// Tuning knobs for `RoutingPolicy::AutoBestMic` (WASN per-utterance mic arbitration).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BestMicConfig {
    /// Minimum SNR improvement (in tenths of a dB) required to switch away from the
    /// currently elected mic, preventing rapid flapping between desk devices.
    pub switch_hysteresis_tenths_db: i16,
    /// Reports older than this window (ms) are ignored.
    pub freshness_window_ms: u64,
    /// Penalty per millisecond of network latency in tenths of a dB.
    pub latency_penalty_tenths_db_per_ms: i16,
}

impl Default for BestMicConfig {
    fn default() -> Self {
        Self {
            switch_hysteresis_tenths_db: 35, // 3.5 dB hysteresis
            freshness_window_ms: 2_000,
            latency_penalty_tenths_db_per_ms: 1,
        }
    }
}

/// Logical role binding configured on the desk (for example "my headset output" or
/// "my active dictation/call mic").
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoleBinding {
    pub role_name: String,
    pub kind: EndpointKind,
    pub anchor_peer: PeerId,
    pub anchor_endpoint: EndpointId,
    pub policy: RoutingPolicy,
}

/// Chosen handoff mechanism and explanation for routing an endpoint to a target peer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandoffDecision {
    pub tier: HandoffTier,
    pub target_peer: PeerId,
    pub reason: String,
}

/// Output of evaluating the full desk routing state at a monotonic timestamp.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeskRoutePlan {
    pub epoch: Epoch,
    pub focused_peer: PeerId,
    pub mic_pinned_peer: Option<PeerId>,
    pub elected_best_mic: Option<(PeerId, EndpointId)>,
    pub handoff_decisions: Vec<HandoffDecision>,
    pub actions: Vec<RouteAction>,
}

/// Deterministic control-plane arbiter for a personal multi-device I/O fabric.
#[derive(Clone, Debug)]
pub struct LeaseArbiter {
    focus: SpatialFocusGraph,
    manifests: BTreeMap<PeerId, CapabilityManifest>,
    leases: BTreeMap<LeaseId, ActiveLease>,
    next_lease_id: u64,
    epoch: Epoch,
    /// Endpoints currently held by an active call or live recording.
    busy_endpoints: BTreeSet<(PeerId, EndpointId)>,
    /// Peer pinned automatically because a call became busy while it held the mic.
    auto_pinned_mic_peer: Option<PeerId>,
    /// Configured high-level roles (e.g. headset output, primary microphone).
    roles: Vec<RoleBinding>,
    /// Latest microphone signal telemetry per `(PeerId, EndpointId)`.
    mic_signals: BTreeMap<(PeerId, EndpointId), MicSignalReport>,
    /// Last elected mic for hysteresis under `AutoBestMic`.
    last_elected_mic: Option<(PeerId, EndpointId)>,
    best_mic_cfg: BestMicConfig,
}

impl LeaseArbiter {
    /// Create a new arbiter anchored on `initial_peer`.
    pub fn new(initial_peer: PeerId) -> Self {
        Self {
            focus: SpatialFocusGraph::new(initial_peer),
            manifests: BTreeMap::new(),
            leases: BTreeMap::new(),
            next_lease_id: 1,
            epoch: Epoch(1),
            busy_endpoints: BTreeSet::new(),
            auto_pinned_mic_peer: None,
            roles: Vec::new(),
            mic_signals: BTreeMap::new(),
            last_elected_mic: None,
            best_mic_cfg: BestMicConfig::default(),
        }
    }

    /// Borrow the underlying N-peer spatial focus graph.
    pub fn focus_graph(&self) -> &SpatialFocusGraph {
        &self.focus
    }

    /// Register or refresh a peer's capability manifest.
    pub fn register_manifest(&mut self, manifest: CapabilityManifest) {
        self.focus.add_peer(manifest.peer_id.clone());
        self.manifests.insert(manifest.peer_id.clone(), manifest);
    }

    /// Link two peers spatially so edge drags cross between them.
    pub fn link_peers(
        &mut self,
        from: PeerId,
        edge: SpatialEdge,
        to: PeerId,
    ) -> Result<(), ArbiterError> {
        self.focus.link_bidirectional(from, edge, to)?;
        Ok(())
    }

    /// Add or replace a logical desk role binding (e.g. `headphones`, `microphone`).
    pub fn set_role(&mut self, binding: RoleBinding) {
        if let Some(existing) = self
            .roles
            .iter_mut()
            .find(|r| r.role_name == binding.role_name)
        {
            *existing = binding;
        } else {
            self.roles.push(binding);
        }
    }

    /// Update the routing policy of an existing named role.
    pub fn set_role_policy(&mut self, role_name: &str, policy: RoutingPolicy) -> bool {
        if let Some(existing) = self.roles.iter_mut().find(|r| r.role_name == role_name) {
            existing.policy = policy;
            self.epoch = self.epoch.next();
            true
        } else {
            false
        }
    }

    /// Move focus along a physical display edge.
    pub fn move_focus_edge(&mut self, edge: SpatialEdge) -> Option<FocusTransition> {
        let transition = self.focus.move_edge(edge)?;
        self.epoch = self.epoch.next();
        Some(transition)
    }

    /// Focus a peer directly (click pill or hotkey).
    pub fn focus_peer(
        &mut self,
        target: &PeerId,
        expected_epoch: Option<Epoch>,
    ) -> Result<Option<FocusTransition>, ArbiterError> {
        let transition = self.focus.focus_peer(target, expected_epoch)?;
        if transition.is_some() {
            self.epoch = self.epoch.next();
        }
        Ok(transition)
    }

    /// Mark an endpoint as busy (for example Zoom/`FaceTime` holding a microphone).
    /// When `busy == true` on an `AudioIn` endpoint, `FollowFocusUnlessBusy` pins
    /// the mic to `peer` until the call ends or the user explicitly overrides it.
    pub fn set_endpoint_busy(&mut self, peer: PeerId, endpoint: EndpointId, busy: bool) {
        if busy {
            self.busy_endpoints.insert((peer.clone(), endpoint));
            if self.auto_pinned_mic_peer.is_none() {
                self.auto_pinned_mic_peer = Some(peer);
            }
        } else {
            self.busy_endpoints.remove(&(peer.clone(), endpoint));
            if self.auto_pinned_mic_peer.as_ref() == Some(&peer)
                && !self.busy_endpoints.iter().any(|(p, _)| p == &peer)
            {
                self.auto_pinned_mic_peer = None;
            }
        }
        self.epoch = self.epoch.next();
    }

    /// Record a microphone signal telemetry sample for `AutoBestMic` election.
    pub fn report_mic_signal(&mut self, report: MicSignalReport) {
        self.mic_signals
            .insert((report.peer_id.clone(), report.endpoint_id.clone()), report);
    }

    /// Grant a new TTL-bounded lease after validating manifests and invariants.
    pub fn grant_lease(
        &mut self,
        spec: LeaseSpec,
        now_ms: u64,
    ) -> Result<(ActiveLease, RouteAction), ArbiterError> {
        spec.validate()?;
        self.verify_endpoint_exists(&spec.source_peer, &spec.source_endpoint)?;
        self.verify_endpoint_exists(&spec.sink_peer, &spec.sink_endpoint)?;

        let id = LeaseId(self.next_lease_id);
        self.next_lease_id = self.next_lease_id.saturating_add(1);
        self.epoch = self.epoch.next();

        let lease = ActiveLease {
            id,
            expires_at_ms: now_ms.saturating_add(spec.ttl_ms),
            granted_at_ms: now_ms,
            epoch: self.epoch,
            spec: spec.clone(),
        };
        self.leases.insert(id, lease.clone());

        let action = RouteAction::AttachQuicPatch {
            lease_id: id,
            epoch: lease.epoch,
            source_peer: spec.source_peer,
            source_endpoint: spec.source_endpoint,
            sink_peer: spec.sink_peer,
            sink_endpoint: spec.sink_endpoint,
            kind: spec.kind,
            privacy: spec.privacy,
        };
        Ok((lease, action))
    }

    /// Attenuate an existing active lease into a strictly narrower child lease
    /// (for example delegating a 60 s semantic-only mic tap to a coding agent).
    pub fn delegate_lease(
        &mut self,
        parent_id: LeaseId,
        child_spec: LeaseSpec,
        now_ms: u64,
    ) -> Result<(ActiveLease, RouteAction), ArbiterError> {
        let parent = self
            .leases
            .get(&parent_id)
            .filter(|l| l.expires_at_ms > now_ms)
            .cloned()
            .ok_or(ArbiterError::UnknownParentLease(parent_id))?;

        parent.spec.can_attenuate_to(&child_spec)?;
        let remaining_parent_ttl = parent.expires_at_ms.saturating_sub(now_ms);
        let bounded_child = LeaseSpec {
            ttl_ms: child_spec.ttl_ms.min(remaining_parent_ttl),
            ..child_spec
        };
        self.grant_lease(bounded_child, now_ms)
    }

    /// Immediately revoke a lease (deadman kill-switch) regardless of peer cooperation.
    pub fn revoke_lease(&mut self, lease_id: LeaseId, reason: &str) -> Option<RouteAction> {
        self.leases.remove(&lease_id)?;
        self.epoch = self.epoch.next();
        Some(RouteAction::DetachQuicPatch {
            lease_id,
            reason: reason.to_owned(),
        })
    }

    /// Advance monotonic time and reap every expired lease deterministically.
    pub fn tick(&mut self, now_ms: u64) -> Vec<RouteAction> {
        let expired: Vec<LeaseId> = self
            .leases
            .iter()
            .filter_map(|(id, lease)| (lease.expires_at_ms <= now_ms).then_some(*id))
            .collect();
        let mut actions = Vec::with_capacity(expired.len());
        for id in expired {
            if let Some(action) = self.revoke_lease(id, "ttl_expired") {
                actions.push(action);
            }
        }
        actions
    }

    /// Active unexpired leases at `now_ms`.
    pub fn active_leases(&self, now_ms: u64) -> Vec<&ActiveLease> {
        self.leases
            .values()
            .filter(|l| l.expires_at_ms > now_ms)
            .collect()
    }

    /// Elect the highest-clarity physical microphone across fresh reports with hysteresis.
    pub fn elect_best_mic(&mut self, now_ms: u64) -> Option<(PeerId, EndpointId)> {
        let fresh: Vec<&MicSignalReport> = self
            .mic_signals
            .values()
            .filter(|r| {
                r.vad_active
                    && now_ms.saturating_sub(r.observed_at_ms)
                        <= self.best_mic_cfg.freshness_window_ms
            })
            .collect();
        if fresh.is_empty() {
            return self.last_elected_mic.clone();
        }

        let score = |r: &MicSignalReport| -> i32 {
            i32::from(r.snr_tenths_db)
                - i32::from(r.latency_ms)
                    * i32::from(self.best_mic_cfg.latency_penalty_tenths_db_per_ms)
        };

        let best = fresh.iter().copied().max_by_key(|r| score(r))?;
        let best_key = (best.peer_id.clone(), best.endpoint_id.clone());

        if let Some(current_key) = &self.last_elected_mic
            && current_key != &best_key
            && let Some(current_report) = fresh
                .iter()
                .find(|r| r.peer_id == current_key.0 && r.endpoint_id == current_key.1)
        {
            let delta = score(best) - score(current_report);
            if delta < i32::from(self.best_mic_cfg.switch_hysteresis_tenths_db) {
                return Some(current_key.clone());
            }
        }

        self.last_elected_mic = Some(best_key.clone());
        Some(best_key)
    }

    /// Select the optimal handoff tier for routing `kind` between `anchor_peer` and `target_peer`.
    pub fn plan_handoff_tier(
        &self,
        anchor_peer: &PeerId,
        anchor_endpoint: &EndpointId,
        target_peer: &PeerId,
        kind: EndpointKind,
    ) -> HandoffDecision {
        let target_manifest = self.manifests.get(target_peer);
        let anchor_manifest = self.manifests.get(anchor_peer);

        // Check if target has an attached USB-C hardware bridge for OS-restricted virtual devices.
        if let Some(tm) = target_manifest
            && tm
                .endpoints
                .iter()
                .any(|e| e.kind == EndpointKind::UsbGadgetBridge)
            && !tm.os.supports_software_virtual_mic()
            && kind == EndpointKind::AudioIn
        {
            return HandoffDecision {
                tier: HandoffTier::UsbGadgetBridge,
                target_peer: target_peer.clone(),
                reason: format!(
                    "{:?} blocks software virtual mics; routing via attached USB-C UAC2 bridge",
                    tm.os
                ),
            };
        }

        // For headphones targeting a peer that cannot capture/mix DRM system audio (e.g. iPadOS),
        // prefer orchestrated Bluetooth radio handoff if both peers share the headset MAC.
        if kind == EndpointKind::AudioOut
            && let (Some(am), Some(tm)) = (anchor_manifest, target_manifest)
            && !tm.os.supports_system_audio_capture()
            && let Some(bt_mac) = Self::shared_bluetooth_mac(am, anchor_endpoint, tm)
        {
            return HandoffDecision {
                tier: HandoffTier::BluetoothRadioSwap,
                target_peer: target_peer.clone(),
                reason: format!(
                    "{:?} restricts DRM system audio capture; handing off Bluetooth headset {bt_mac} natively",
                    tm.os
                ),
            };
        }

        HandoffDecision {
            tier: HandoffTier::VirtualQuicPatch,
            target_peer: target_peer.clone(),
            reason: "direct low-latency QUIC Opus patch with multi-peer mixing".to_owned(),
        }
    }

    /// Compute the complete set of routing and indicator actions for the current desk state.
    pub fn evaluate_desk(&mut self, now_ms: u64) -> DeskRoutePlan {
        let focused = self.focus.focused().clone();
        let mut actions = self.tick(now_ms);
        let mut handoff_decisions = Vec::new();
        let elected_best_mic = self.elect_best_mic(now_ms);

        let roles_snapshot = self.roles.clone();
        for role in roles_snapshot {
            match (&role.kind, &role.policy) {
                (
                    EndpointKind::AudioOut,
                    RoutingPolicy::MixAll {
                        duck_unfocused_tenths_db,
                    },
                ) => {
                    // Mix every other peer's audio into the anchor headset, ducking unfocused peers.
                    for peer_id in self.manifests.keys() {
                        if peer_id == &role.anchor_peer {
                            continue;
                        }
                        let gain = if peer_id == &focused {
                            0
                        } else {
                            *duck_unfocused_tenths_db
                        };
                        let decision = self.plan_handoff_tier(
                            &role.anchor_peer,
                            &role.anchor_endpoint,
                            peer_id,
                            EndpointKind::AudioOut,
                        );
                        if decision.tier == HandoffTier::VirtualQuicPatch {
                            actions.push(RouteAction::SetMixGain {
                                peer_id: peer_id.clone(),
                                endpoint_id: role.anchor_endpoint.clone(),
                                gain_tenths_db: gain,
                            });
                        }
                        handoff_decisions.push(decision);
                    }
                    actions.push(RouteAction::SetHardwareIndicator {
                        peer_id: role.anchor_peer.clone(),
                        kind: EndpointKind::AudioOut,
                        active: true,
                        pinned: false,
                        label: format!("Mix -> {} (focus: {focused})", role.anchor_peer),
                    });
                }
                (EndpointKind::AudioOut, RoutingPolicy::Pinned { target }) => {
                    let decision = self.plan_handoff_tier(
                        &role.anchor_peer,
                        &role.anchor_endpoint,
                        target,
                        EndpointKind::AudioOut,
                    );
                    if decision.tier == HandoffTier::BluetoothRadioSwap
                        && let (Some(am), Some(tm)) = (
                            self.manifests.get(&role.anchor_peer),
                            self.manifests.get(target),
                        )
                        && let Some(bt_mac) =
                            Self::shared_bluetooth_mac(am, &role.anchor_endpoint, tm)
                    {
                        actions.push(RouteAction::TriggerBluetoothYield {
                            from_peer: role.anchor_peer.clone(),
                            bluetooth_mac: bt_mac.clone(),
                            to_peer: target.clone(),
                        });
                        actions.push(RouteAction::TriggerBluetoothConnect {
                            target_peer: target.clone(),
                            bluetooth_mac: bt_mac,
                            prefer_a2dp_only: true,
                        });
                    }
                    actions.push(RouteAction::SetHardwareIndicator {
                        peer_id: target.clone(),
                        kind: EndpointKind::AudioOut,
                        active: true,
                        pinned: true,
                        label: format!("Audio pinned -> {target}"),
                    });
                    handoff_decisions.push(decision);
                }
                (EndpointKind::AudioIn, policy) => {
                    let (target_peer, pinned) = match policy {
                        RoutingPolicy::Pinned { target } => (target.clone(), true),
                        RoutingPolicy::FollowFocus | RoutingPolicy::MixAll { .. } => {
                            (focused.clone(), false)
                        }
                        RoutingPolicy::FollowFocusUnlessBusy => {
                            if let Some(pin) = &self.auto_pinned_mic_peer {
                                (pin.clone(), true)
                            } else {
                                (focused.clone(), false)
                            }
                        }
                        RoutingPolicy::AutoBestMic => {
                            let target = self
                                .auto_pinned_mic_peer
                                .clone()
                                .unwrap_or_else(|| focused.clone());
                            (target, self.auto_pinned_mic_peer.is_some())
                        }
                    };

                    let decision = self.plan_handoff_tier(
                        &role.anchor_peer,
                        &role.anchor_endpoint,
                        &target_peer,
                        EndpointKind::AudioIn,
                    );
                    if decision.tier == HandoffTier::UsbGadgetBridge {
                        actions.push(RouteAction::AttachUsbGadgetBridge {
                            bridge_peer: target_peer.clone(),
                            target_peer: target_peer.clone(),
                            kind: EndpointKind::AudioIn,
                        });
                    }
                    let source_label = if matches!(policy, RoutingPolicy::AutoBestMic) {
                        elected_best_mic.as_ref().map_or_else(
                            || role.anchor_peer.to_string(),
                            |(p, e)| format!("{p}:{e}"),
                        )
                    } else {
                        format!("{}:{}", role.anchor_peer, role.anchor_endpoint)
                    };
                    actions.push(RouteAction::SetHardwareIndicator {
                        peer_id: target_peer.clone(),
                        kind: EndpointKind::AudioIn,
                        active: true,
                        pinned,
                        label: format!("Mic {source_label} -> {target_peer}"),
                    });
                    handoff_decisions.push(decision);
                }
                _ => {}
            }
        }

        DeskRoutePlan {
            epoch: self.epoch,
            focused_peer: focused,
            mic_pinned_peer: self.auto_pinned_mic_peer.clone(),
            elected_best_mic,
            handoff_decisions,
            actions,
        }
    }

    fn verify_endpoint_exists(
        &self,
        peer: &PeerId,
        endpoint: &EndpointId,
    ) -> Result<&EndpointDescriptor, ArbiterError> {
        let manifest = self
            .manifests
            .get(peer)
            .ok_or_else(|| ArbiterError::UnknownManifest(peer.clone()))?;
        manifest
            .endpoints
            .iter()
            .find(|e| &e.id == endpoint)
            .ok_or_else(|| ArbiterError::UnknownEndpoint {
                peer: peer.clone(),
                endpoint: endpoint.clone(),
            })
    }

    fn shared_bluetooth_mac(
        anchor: &CapabilityManifest,
        anchor_endpoint: &EndpointId,
        target: &CapabilityManifest,
    ) -> Option<String> {
        let ep_mac = anchor
            .endpoints
            .iter()
            .find(|e| &e.id == anchor_endpoint)
            .and_then(|e| e.bluetooth_mac.as_deref())?;
        let target_has_it = target
            .bluetooth_devices
            .iter()
            .any(|d| d.mac_address.eq_ignore_ascii_case(ep_mac));
        target_has_it.then(|| ep_mac.to_owned())
    }
}

/// Helper to construct a standard virtual endpoint descriptor for manifests.
pub fn virtual_endpoint(
    id: &str,
    label: &str,
    kind: EndpointKind,
    direction: EndpointDirection,
) -> Result<EndpointDescriptor, ProtocolError> {
    Ok(EndpointDescriptor {
        id: EndpointId::new(id)?,
        label: label.to_owned(),
        kind,
        direction,
        supports_virtual_injection: true,
        audio_format: None,
        bluetooth_mac: None,
        is_default: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use io_fabric_protocol::{
        AudioCodec, AudioFormat, BluetoothDeviceInfo, EgressScope, MediaPrivacyMode, OsKind,
    };

    fn build_real_desk_arbiter() -> LeaseArbiter {
        let mac = PeerId::new("mac").unwrap();
        let linux = PeerId::new("actuallymaybe-linux").unwrap();
        let ipad = PeerId::new("ipad").unwrap();
        let bt_mac = "AA:BB:CC:DD:EE:01".to_owned();

        let mut arbiter = LeaseArbiter::new(mac.clone());
        arbiter.register_manifest(CapabilityManifest {
            peer_id: mac.clone(),
            hostname: "mac".to_owned(),
            os: OsKind::MacOs,
            endpoints: vec![
                EndpointDescriptor {
                    id: EndpointId::new("freebuds-7i-out").unwrap(),
                    label: "HUAWEI FreeBuds 7i".to_owned(),
                    kind: EndpointKind::AudioOut,
                    direction: EndpointDirection::Sink,
                    supports_virtual_injection: false,
                    audio_format: Some(AudioFormat {
                        sample_rate_hz: 44_100,
                        channels: 2,
                        codec: AudioCodec::Opus10ms,
                    }),
                    bluetooth_mac: Some(bt_mac.clone()),
                    is_default: true,
                },
                EndpointDescriptor {
                    id: EndpointId::new("macbook-pro-mic").unwrap(),
                    label: "MacBook Pro Microphone".to_owned(),
                    kind: EndpointKind::AudioIn,
                    direction: EndpointDirection::Source,
                    supports_virtual_injection: false,
                    audio_format: Some(AudioFormat {
                        sample_rate_hz: 48_000,
                        channels: 1,
                        codec: AudioCodec::Opus5ms,
                    }),
                    bluetooth_mac: None,
                    is_default: false,
                },
            ],
            bluetooth_devices: vec![BluetoothDeviceInfo {
                mac_address: bt_mac.clone(),
                name: "HUAWEI FreeBuds 7i".to_owned(),
                connected: true,
                multipoint: true,
                supports_a2dp: true,
                supports_hfp: true,
            }],
        });

        arbiter.register_manifest(CapabilityManifest {
            peer_id: linux.clone(),
            hostname: "actuallymaybe-linux".to_owned(),
            os: OsKind::Linux,
            endpoints: vec![
                virtual_endpoint(
                    "pipewire-monitor",
                    "PipeWire System Monitor",
                    EndpointKind::AudioOut,
                    EndpointDirection::Source,
                )
                .unwrap(),
                virtual_endpoint(
                    "io-fabric-virtual-mic",
                    "IO Fabric Virtual Mic",
                    EndpointKind::AudioIn,
                    EndpointDirection::Sink,
                )
                .unwrap(),
            ],
            bluetooth_devices: vec![],
        });

        arbiter.register_manifest(CapabilityManifest {
            peer_id: ipad.clone(),
            hostname: "ipad".to_owned(),
            os: OsKind::IPadOs,
            endpoints: vec![EndpointDescriptor {
                id: EndpointId::new("ipad-speaker").unwrap(),
                label: "iPad Speakers".to_owned(),
                kind: EndpointKind::AudioOut,
                direction: EndpointDirection::Sink,
                supports_virtual_injection: false,
                audio_format: None,
                bluetooth_mac: None,
                is_default: true,
            }],
            bluetooth_devices: vec![BluetoothDeviceInfo {
                mac_address: bt_mac,
                name: "HUAWEI FreeBuds 7i".to_owned(),
                connected: false,
                multipoint: true,
                supports_a2dp: true,
                supports_hfp: true,
            }],
        });

        arbiter
            .link_peers(linux, SpatialEdge::Right, mac.clone())
            .unwrap();
        arbiter
            .link_peers(mac.clone(), SpatialEdge::Right, ipad)
            .unwrap();

        arbiter.set_role(RoleBinding {
            role_name: "headphones".to_owned(),
            kind: EndpointKind::AudioOut,
            anchor_peer: mac.clone(),
            anchor_endpoint: EndpointId::new("freebuds-7i-out").unwrap(),
            policy: RoutingPolicy::MixAll {
                duck_unfocused_tenths_db: -60,
            },
        });
        arbiter.set_role(RoleBinding {
            role_name: "microphone".to_owned(),
            kind: EndpointKind::AudioIn,
            anchor_peer: mac,
            anchor_endpoint: EndpointId::new("macbook-pro-mic").unwrap(),
            policy: RoutingPolicy::FollowFocusUnlessBusy,
        });

        arbiter
    }

    #[test]
    fn active_call_auto_pins_mic_while_cursor_moves_to_linux() {
        let mut arbiter = build_real_desk_arbiter();
        let mac = PeerId::new("mac").unwrap();
        let linux = PeerId::new("actuallymaybe-linux").unwrap();

        // Zoom call starts on Mac.
        arbiter.set_endpoint_busy(
            mac.clone(),
            EndpointId::new("macbook-pro-mic").unwrap(),
            true,
        );
        // User drags mouse left onto Linux to read code.
        let transition = arbiter.move_focus_edge(SpatialEdge::Left).unwrap();
        assert_eq!(transition.current, linux);

        let plan = arbiter.evaluate_desk(1_000);
        assert_eq!(plan.focused_peer, linux);
        assert_eq!(plan.mic_pinned_peer, Some(mac.clone()));
        assert!(plan.actions.iter().any(|a| matches!(
            a,
            RouteAction::SetHardwareIndicator {
                peer_id,
                kind: EndpointKind::AudioIn,
                pinned: true,
                ..
            } if peer_id == &mac
        )));

        // Call ends -> mic immediately follows focus to Linux for Hex dictation.
        arbiter.set_endpoint_busy(mac, EndpointId::new("macbook-pro-mic").unwrap(), false);
        let plan_after = arbiter.evaluate_desk(2_000);
        assert_eq!(plan_after.mic_pinned_peer, None);
        assert!(plan_after.actions.iter().any(|a| matches!(
            a,
            RouteAction::SetHardwareIndicator {
                peer_id,
                kind: EndpointKind::AudioIn,
                pinned: false,
                ..
            } if peer_id == &linux
        )));
    }

    #[test]
    fn pinning_headphones_to_ipad_selects_bluetooth_radio_handoff() {
        let mut arbiter = build_real_desk_arbiter();
        let ipad = PeerId::new("ipad").unwrap();

        assert!(arbiter.set_role_policy(
            "headphones",
            RoutingPolicy::Pinned {
                target: ipad.clone(),
            },
        ));
        let plan = arbiter.evaluate_desk(1_000);

        assert!(
            plan.handoff_decisions
                .iter()
                .any(|d| { d.target_peer == ipad && d.tier == HandoffTier::BluetoothRadioSwap })
        );
        assert!(plan.actions.iter().any(
            |a| matches!(a, RouteAction::TriggerBluetoothYield { to_peer, .. } if to_peer == &ipad)
        ));
        assert!(plan
            .actions
            .iter()
            .any(|a| matches!(a, RouteAction::TriggerBluetoothConnect { target_peer, prefer_a2dp_only: true, .. } if target_peer == &ipad)));
    }

    #[test]
    fn leases_enforce_ttl_reaping_and_strict_attenuation() {
        let mut arbiter = build_real_desk_arbiter();
        let root_spec = LeaseSpec {
            source_peer: PeerId::new("mac").unwrap(),
            source_endpoint: EndpointId::new("macbook-pro-mic").unwrap(),
            sink_peer: PeerId::new("actuallymaybe-linux").unwrap(),
            sink_endpoint: EndpointId::new("io-fabric-virtual-mic").unwrap(),
            kind: EndpointKind::AudioIn,
            ttl_ms: 10_000,
            privacy: MediaPrivacyMode::Raw,
            max_redelegation: 2,
            egress: EgressScope::LocalMeshOnly,
        };

        let (root, _) = arbiter.grant_lease(root_spec.clone(), 1_000).unwrap();
        assert_eq!(arbiter.active_leases(5_000).len(), 1);

        // Valid attenuated delegation to a semantic-only sub-lease.
        let child_spec = LeaseSpec {
            ttl_ms: 4_000,
            privacy: MediaPrivacyMode::SemanticOnly,
            max_redelegation: 1,
            ..root_spec
        };
        let (child, _) = arbiter.delegate_lease(root.id, child_spec, 2_000).unwrap();
        assert_eq!(child.expires_at_ms, 6_000);

        // At t = 6_000 child expires automatically while root remains live.
        let reaped = arbiter.tick(6_000);
        assert_eq!(reaped.len(), 1);
        assert!(matches!(
            reaped[0],
            RouteAction::DetachQuicPatch { lease_id, .. } if lease_id == child.id
        ));
        assert_eq!(arbiter.active_leases(6_000).len(), 1);
    }

    #[test]
    fn best_mic_election_applies_hysteresis() {
        let mut arbiter = build_real_desk_arbiter();
        let mac = PeerId::new("mac").unwrap();
        let linux = PeerId::new("actuallymaybe-linux").unwrap();

        arbiter.report_mic_signal(MicSignalReport {
            peer_id: mac.clone(),
            endpoint_id: EndpointId::new("macbook-pro-mic").unwrap(),
            vad_active: true,
            snr_tenths_db: 220, // 22.0 dB
            latency_ms: 2,
            observed_at_ms: 1_000,
        });
        assert_eq!(
            arbiter.elect_best_mic(1_050),
            Some((mac.clone(), EndpointId::new("macbook-pro-mic").unwrap()))
        );

        // Slightly louder Linux mic (23.5 dB vs 22.0 dB -> < 3.5 dB hysteresis) does NOT flap.
        arbiter.report_mic_signal(MicSignalReport {
            peer_id: linux.clone(),
            endpoint_id: EndpointId::new("io-fabric-virtual-mic").unwrap(),
            vad_active: true,
            snr_tenths_db: 235,
            latency_ms: 1,
            observed_at_ms: 1_100,
        });
        assert_eq!(
            arbiter.elect_best_mic(1_150),
            Some((mac, EndpointId::new("macbook-pro-mic").unwrap()))
        );

        // Clear winner (28.0 dB) crosses hysteresis and wins cleanly.
        arbiter.report_mic_signal(MicSignalReport {
            peer_id: linux.clone(),
            endpoint_id: EndpointId::new("io-fabric-virtual-mic").unwrap(),
            vad_active: true,
            snr_tenths_db: 280,
            latency_ms: 1,
            observed_at_ms: 1_200,
        });
        assert_eq!(
            arbiter.elect_best_mic(1_250),
            Some((linux, EndpointId::new("io-fabric-virtual-mic").unwrap()))
        );
    }
}
