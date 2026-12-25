//! Deterministic single-source-of-truth lease arbiter, per-endpoint busy auto-pinning,
//! WASN best-mic selector, and three-tier handoff planner.
//!
//! Designed without fixed device-count assumptions: a peer may expose 0 keyboards,
//! 5 cameras, 3 microphones, 2 Bluetooth headsets, or custom peripheral classes.

use crate::focus::{FocusError, FocusTransition, SpatialFocusGraph};
use io_fabric_protocol::{
    ActiveLease, CapabilityManifest, EndpointDescriptor, EndpointDirection, EndpointId,
    EndpointKind, EndpointSelector, Epoch, HandoffTier, LeaseId, LeaseSpec, MicSignalReport,
    PeerId, ProtocolError, RouteAction, RouteRule, RoutingPolicy, SpatialEdge,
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

/// Chosen handoff mechanism and explanation for routing an endpoint to a target peer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandoffDecision {
    pub rule_id: String,
    pub source_peer: PeerId,
    pub source_endpoint: EndpointId,
    pub tier: HandoffTier,
    pub target_peer: PeerId,
    pub reason: String,
}

/// Output of evaluating the full mesh routing state at a monotonic timestamp.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeskRoutePlan {
    pub epoch: Epoch,
    pub focused_peer: PeerId,
    /// Active per-rule busy pins (`rule_id -> pinned_peer`).
    pub pinned_rules: BTreeMap<String, PeerId>,
    pub elected_best_mic: Option<(PeerId, EndpointId)>,
    pub handoff_decisions: Vec<HandoffDecision>,
    pub actions: Vec<RouteAction>,
}

/// Deterministic control-plane arbiter for an arbitrary N-device I/O fabric.
#[derive(Clone, Debug)]
pub struct LeaseArbiter {
    focus: SpatialFocusGraph,
    manifests: BTreeMap<PeerId, CapabilityManifest>,
    leases: BTreeMap<LeaseId, ActiveLease>,
    next_lease_id: u64,
    epoch: Epoch,
    /// Endpoints currently held by an active call, stream, or recording.
    busy_endpoints: BTreeSet<(PeerId, EndpointId)>,
    /// Per-rule automatic pins when an endpoint matched by a `FollowFocusUnlessBusy` rule is busy.
    auto_pinned_rules: BTreeMap<String, PeerId>,
    /// Open-ended list of routing rules (zero assumptions on device counts or kinds).
    rules: Vec<RouteRule>,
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
            auto_pinned_rules: BTreeMap::new(),
            rules: Vec::new(),
            mic_signals: BTreeMap::new(),
            last_elected_mic: None,
            best_mic_cfg: BestMicConfig::default(),
        }
    }

    /// Open-ended list of routing rules (zero assumptions on device counts or kinds).
    pub fn rules(&self) -> &[RouteRule] {
        &self.rules
    }

    /// Current per-rule busy pins.
    pub fn pinned_rules(&self) -> &BTreeMap<String, PeerId> {
        &self.auto_pinned_rules
    }

    /// Borrow the underlying N-peer spatial focus graph.
    pub fn focus_graph(&self) -> &SpatialFocusGraph {
        &self.focus
    }

    /// Register a peer in the spatial focus graph before its capability manifest arrives.
    pub fn register_peer(&mut self, peer_id: PeerId) {
        self.focus.add_peer(peer_id);
    }

    /// Register or refresh a peer's capability manifest.
    pub fn register_manifest(&mut self, manifest: CapabilityManifest) {
        self.focus.add_peer(manifest.peer_id.clone());
        self.manifests.insert(manifest.peer_id.clone(), manifest);
    }

    /// Query every `(PeerId, &EndpointDescriptor)` across the mesh matching `selector`.
    pub fn resolve_endpoints<'a>(
        &'a self,
        selector: &EndpointSelector,
    ) -> Vec<(PeerId, &'a EndpointDescriptor)> {
        let mut matches = Vec::new();
        for (peer_id, manifest) in &self.manifests {
            for ep in &manifest.endpoints {
                if selector.matches(peer_id, ep) {
                    matches.push((peer_id.clone(), ep));
                }
            }
        }
        matches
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

    /// Add or replace a flexible routing rule.
    pub fn set_rule(&mut self, rule: RouteRule) {
        if let Some(existing) = self.rules.iter_mut().find(|r| r.rule_id == rule.rule_id) {
            *existing = rule;
        } else {
            self.rules.push(rule);
        }
        self.epoch = self.epoch.next();
    }

    /// Remove a routing rule by ID.
    pub fn remove_rule(&mut self, rule_id: &str) -> bool {
        let before = self.rules.len();
        self.rules.retain(|r| r.rule_id != rule_id);
        self.auto_pinned_rules.remove(rule_id);
        if self.rules.len() == before {
            false
        } else {
            self.epoch = self.epoch.next();
            true
        }
    }

    /// Update the routing policy of an existing named rule.
    pub fn set_rule_policy(&mut self, rule_id: &str, policy: RoutingPolicy) -> bool {
        if let Some(existing) = self.rules.iter_mut().find(|r| r.rule_id == rule_id) {
            existing.policy = policy;
            self.auto_pinned_rules.remove(rule_id);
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

    /// Mark a specific `(peer, endpoint)` as busy (for example Zoom/`FaceTime` holding mic #1
    /// or OBS capturing camera #2).
    ///
    /// Only rules matching that specific endpoint under `FollowFocusUnlessBusy` are pinned;
    /// unrelated microphones, cameras, or headsets remain completely unaffected.
    pub fn set_endpoint_busy(&mut self, peer: &PeerId, endpoint: &EndpointId, busy: bool) {
        let key = (peer.clone(), endpoint.clone());
        let focused = self.focus.focused().clone();

        if busy {
            self.busy_endpoints.insert(key);
            for rule in &self.rules {
                if !matches!(rule.policy, RoutingPolicy::FollowFocusUnlessBusy) {
                    continue;
                }
                let matched = self
                    .manifests
                    .get(peer)
                    .and_then(|m| m.endpoints.iter().find(|e| &e.id == endpoint))
                    .is_some_and(|ep| rule.selector.matches(peer, ep));
                if matched {
                    self.auto_pinned_rules
                        .entry(rule.rule_id.clone())
                        .or_insert_with(|| focused.clone());
                }
            }
        } else {
            self.busy_endpoints.remove(&key);
            let mut to_unpin = Vec::new();
            for rule in &self.rules {
                if !self.auto_pinned_rules.contains_key(&rule.rule_id) {
                    continue;
                }
                let any_still_busy = self
                    .resolve_endpoints(&rule.selector)
                    .into_iter()
                    .any(|(p, ep)| self.busy_endpoints.contains(&(p, ep.id.clone())));
                if !any_still_busy {
                    to_unpin.push(rule.rule_id.clone());
                }
            }
            for id in to_unpin {
                self.auto_pinned_rules.remove(&id);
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

    /// Select the optimal handoff tier for routing `kind` between `source_peer` and `target_peer`.
    pub fn plan_handoff_tier(
        &self,
        rule_id: &str,
        source_peer: &PeerId,
        source_endpoint: &EndpointId,
        target_peer: &PeerId,
        kind: &EndpointKind,
    ) -> HandoffDecision {
        let target_manifest = self.manifests.get(target_peer);
        let source_manifest = self.manifests.get(source_peer);

        // Check if target has an attached USB-C hardware bridge for OS-restricted virtual devices.
        if let Some(tm) = target_manifest
            && tm
                .endpoints
                .iter()
                .any(|e| e.kind == EndpointKind::UsbGadgetBridge)
            && !tm.os.supports_software_virtual_mic()
            && *kind == EndpointKind::AudioIn
        {
            return HandoffDecision {
                rule_id: rule_id.to_owned(),
                source_peer: source_peer.clone(),
                source_endpoint: source_endpoint.clone(),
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
        if *kind == EndpointKind::AudioOut
            && let (Some(sm), Some(tm)) = (source_manifest, target_manifest)
            && !tm.os.supports_system_audio_capture()
            && let Some(bt_mac) = Self::shared_bluetooth_mac(sm, source_endpoint, tm)
        {
            return HandoffDecision {
                rule_id: rule_id.to_owned(),
                source_peer: source_peer.clone(),
                source_endpoint: source_endpoint.clone(),
                tier: HandoffTier::BluetoothRadioSwap,
                target_peer: target_peer.clone(),
                reason: format!(
                    "{:?} restricts DRM system audio capture; handing off Bluetooth headset {bt_mac} natively",
                    tm.os
                ),
            };
        }

        HandoffDecision {
            rule_id: rule_id.to_owned(),
            source_peer: source_peer.clone(),
            source_endpoint: source_endpoint.clone(),
            tier: HandoffTier::VirtualQuicPatch,
            target_peer: target_peer.clone(),
            reason: "direct low-latency QUIC patch".to_owned(),
        }
    }

    /// Compute the complete set of routing and indicator actions for the current mesh state.
    pub fn evaluate_desk(&mut self, now_ms: u64) -> DeskRoutePlan {
        let focused = self.focus.focused().clone();
        let mut actions = self.tick(now_ms);
        let mut handoff_decisions = Vec::new();
        let elected_best_mic = self.elect_best_mic(now_ms);

        let rules_snapshot = self.rules.clone();
        for rule in rules_snapshot {
            let matched: Vec<(PeerId, EndpointDescriptor)> = self
                .resolve_endpoints(&rule.selector)
                .into_iter()
                .map(|(p, e)| (p, e.clone()))
                .collect();

            for (source_peer, ep) in matched {
                match (&ep.kind, &rule.policy) {
                    (
                        EndpointKind::AudioOut,
                        RoutingPolicy::MixAll {
                            duck_unfocused_tenths_db,
                        },
                    ) => {
                        for peer_id in self.manifests.keys() {
                            if peer_id == &source_peer {
                                continue;
                            }
                            let gain = if peer_id == &focused {
                                0
                            } else {
                                *duck_unfocused_tenths_db
                            };
                            let decision = self.plan_handoff_tier(
                                &rule.rule_id,
                                &source_peer,
                                &ep.id,
                                peer_id,
                                &ep.kind,
                            );
                            if decision.tier == HandoffTier::VirtualQuicPatch {
                                actions.push(RouteAction::SetMixGain {
                                    peer_id: peer_id.clone(),
                                    endpoint_id: ep.id.clone(),
                                    gain_tenths_db: gain,
                                });
                            }
                            handoff_decisions.push(decision);
                        }
                        actions.push(RouteAction::SetHardwareIndicator {
                            peer_id: source_peer.clone(),
                            kind: ep.kind.clone(),
                            active: true,
                            pinned: false,
                            label: format!(
                                "[{}] Mix -> {}:{} (focus: {focused})",
                                rule.rule_id, source_peer, ep.id
                            ),
                        });
                    }
                    (EndpointKind::AudioOut, RoutingPolicy::Pinned { targets }) => {
                        for target in targets {
                            let decision = self.plan_handoff_tier(
                                &rule.rule_id,
                                &source_peer,
                                &ep.id,
                                target,
                                &ep.kind,
                            );
                            if decision.tier == HandoffTier::BluetoothRadioSwap
                                && let (Some(sm), Some(tm)) =
                                    (self.manifests.get(&source_peer), self.manifests.get(target))
                                && let Some(bt_mac) = Self::shared_bluetooth_mac(sm, &ep.id, tm)
                            {
                                actions.push(RouteAction::TriggerBluetoothYield {
                                    from_peer: source_peer.clone(),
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
                                kind: ep.kind.clone(),
                                active: true,
                                pinned: true,
                                label: format!("[{}] {} -> {target}", rule.rule_id, ep.id),
                            });
                            handoff_decisions.push(decision);
                        }
                    }
                    (_, policy) => {
                        let (targets, pinned) = match policy {
                            RoutingPolicy::Pinned { targets } => (targets.clone(), true),
                            RoutingPolicy::FollowFocus | RoutingPolicy::MixAll { .. } => {
                                (vec![focused.clone()], false)
                            }
                            RoutingPolicy::FollowFocusUnlessBusy => {
                                if let Some(pin) = self.auto_pinned_rules.get(&rule.rule_id) {
                                    (vec![pin.clone()], true)
                                } else {
                                    (vec![focused.clone()], false)
                                }
                            }
                            RoutingPolicy::AutoBestMic => {
                                let pin = self.auto_pinned_rules.get(&rule.rule_id);
                                (
                                    vec![pin.cloned().unwrap_or_else(|| focused.clone())],
                                    pin.is_some(),
                                )
                            }
                        };

                        for target_peer in targets {
                            let decision = self.plan_handoff_tier(
                                &rule.rule_id,
                                &source_peer,
                                &ep.id,
                                &target_peer,
                                &ep.kind,
                            );
                            if decision.tier == HandoffTier::UsbGadgetBridge {
                                actions.push(RouteAction::AttachUsbGadgetBridge {
                                    bridge_peer: target_peer.clone(),
                                    target_peer: target_peer.clone(),
                                    kind: ep.kind.clone(),
                                });
                            }
                            let source_label = if matches!(policy, RoutingPolicy::AutoBestMic) {
                                elected_best_mic.as_ref().map_or_else(
                                    || format!("{source_peer}:{}", ep.id),
                                    |(p, e)| format!("{p}:{e}"),
                                )
                            } else {
                                format!("{source_peer}:{}", ep.id)
                            };
                            actions.push(RouteAction::SetHardwareIndicator {
                                peer_id: target_peer.clone(),
                                kind: ep.kind.clone(),
                                active: true,
                                pinned,
                                label: format!(
                                    "[{}] {source_label} -> {target_peer}",
                                    rule.rule_id
                                ),
                            });
                            handoff_decisions.push(decision);
                        }
                    }
                }
            }
        }

        DeskRoutePlan {
            epoch: self.epoch,
            focused_peer: focused,
            pinned_rules: self.auto_pinned_rules.clone(),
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
        source: &CapabilityManifest,
        source_endpoint: &EndpointId,
        target: &CapabilityManifest,
    ) -> Option<String> {
        let ep_mac = source
            .endpoints
            .iter()
            .find(|e| &e.id == source_endpoint)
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
        tags: Vec::new(),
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
                    tags: vec!["headset".to_owned()],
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
                    tags: vec!["primary-mic".to_owned()],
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
                tags: Vec::new(),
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

        arbiter.set_rule(RouteRule {
            rule_id: "headphones".to_owned(),
            selector: EndpointSelector::exact(
                mac.clone(),
                EndpointId::new("freebuds-7i-out").unwrap(),
            ),
            policy: RoutingPolicy::MixAll {
                duck_unfocused_tenths_db: -60,
            },
        });
        arbiter.set_rule(RouteRule {
            rule_id: "microphone".to_owned(),
            selector: EndpointSelector::exact(mac, EndpointId::new("macbook-pro-mic").unwrap()),
            policy: RoutingPolicy::FollowFocusUnlessBusy,
        });

        arbiter
    }

    #[test]
    fn active_call_auto_pins_only_busy_rule_while_cursor_moves_to_linux() {
        let mut arbiter = build_real_desk_arbiter();
        let mac = PeerId::new("mac").unwrap();
        let linux = PeerId::new("actuallymaybe-linux").unwrap();

        arbiter.set_endpoint_busy(&mac, &EndpointId::new("macbook-pro-mic").unwrap(), true);
        let transition = arbiter.move_focus_edge(SpatialEdge::Left).unwrap();
        assert_eq!(transition.current, linux);

        let plan = arbiter.evaluate_desk(1_000);
        assert_eq!(plan.focused_peer, linux);
        assert_eq!(plan.pinned_rules.get("microphone"), Some(&mac));
        assert!(plan.actions.iter().any(|a| matches!(
            a,
            RouteAction::SetHardwareIndicator {
                peer_id,
                kind: EndpointKind::AudioIn,
                pinned: true,
                ..
            } if peer_id == &mac
        )));

        arbiter.set_endpoint_busy(&mac, &EndpointId::new("macbook-pro-mic").unwrap(), false);
        let plan_after = arbiter.evaluate_desk(2_000);
        assert!(plan_after.pinned_rules.is_empty());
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
    fn arbitrary_five_cameras_two_mics_zero_keyboards_route_independently() {
        let studio = PeerId::new("studio-rig").unwrap();
        let linux = PeerId::new("actuallymaybe-linux").unwrap();
        let mac = PeerId::new("mac").unwrap();

        let mut endpoints = Vec::new();
        for i in 1..=5 {
            endpoints.push(EndpointDescriptor {
                id: EndpointId::new(format!("cam-{i}")).unwrap(),
                label: format!("Camera {i}"),
                kind: EndpointKind::Camera,
                direction: EndpointDirection::Source,
                supports_virtual_injection: false,
                audio_format: None,
                bluetooth_mac: None,
                tags: vec![if i % 2 == 0 { "overhead" } else { "face" }.to_owned()],
                is_default: i == 1,
            });
        }
        for i in 1..=2 {
            endpoints.push(EndpointDescriptor {
                id: EndpointId::new(format!("mic-{i}")).unwrap(),
                label: format!("Desk Mic {i}"),
                kind: EndpointKind::AudioIn,
                direction: EndpointDirection::Source,
                supports_virtual_injection: false,
                audio_format: None,
                bluetooth_mac: None,
                tags: vec![format!("mic-slot-{i}")],
                is_default: i == 1,
            });
        }

        let mut arbiter = LeaseArbiter::new(studio.clone());
        arbiter.register_manifest(CapabilityManifest {
            peer_id: studio.clone(),
            hostname: "studio-rig".to_owned(),
            os: OsKind::Linux,
            endpoints,
            bluetooth_devices: vec![],
        });
        arbiter.register_manifest(CapabilityManifest {
            peer_id: linux.clone(),
            hostname: "actuallymaybe-linux".to_owned(),
            os: OsKind::Linux,
            endpoints: vec![],
            bluetooth_devices: vec![],
        });
        arbiter.register_manifest(CapabilityManifest {
            peer_id: mac.clone(),
            hostname: "mac".to_owned(),
            os: OsKind::MacOs,
            endpoints: vec![],
            bluetooth_devices: vec![],
        });

        // Route all "overhead" cameras (cam-2 and cam-4) to BOTH linux and mac simultaneously!
        arbiter.set_rule(RouteRule {
            rule_id: "overhead-cams".to_owned(),
            selector: EndpointSelector {
                peer: Some(studio.clone()),
                kind: Some(EndpointKind::Camera),
                required_tags: vec!["overhead".to_owned()],
                ..EndpointSelector::default()
            },
            policy: RoutingPolicy::Pinned {
                targets: vec![linux.clone(), mac.clone()],
            },
        });
        // Two independent mics with independent busy pinning.
        arbiter.set_rule(RouteRule {
            rule_id: "call-mic".to_owned(),
            selector: EndpointSelector::exact(studio.clone(), EndpointId::new("mic-1").unwrap()),
            policy: RoutingPolicy::FollowFocusUnlessBusy,
        });
        arbiter.set_rule(RouteRule {
            rule_id: "dictation-mic".to_owned(),
            selector: EndpointSelector::exact(studio.clone(), EndpointId::new("mic-2").unwrap()),
            policy: RoutingPolicy::FollowFocusUnlessBusy,
        });

        // mic-1 becomes busy on studio-rig, then focus moves to linux.
        arbiter.set_endpoint_busy(&studio, &EndpointId::new("mic-1").unwrap(), true);
        let _ = arbiter.focus_peer(&linux, None).unwrap();

        let plan = arbiter.evaluate_desk(1_000);
        // 2 overhead cameras * 2 target peers = 4 camera handoff decisions.
        let cam_decisions: Vec<_> = plan
            .handoff_decisions
            .iter()
            .filter(|d| d.rule_id == "overhead-cams")
            .collect();
        assert_eq!(cam_decisions.len(), 4);
        // call-mic stays pinned on studio-rig, while dictation-mic follows focus to linux!
        assert_eq!(plan.pinned_rules.get("call-mic"), Some(&studio));
        assert!(!plan.pinned_rules.contains_key("dictation-mic"));
        assert!(
            plan.handoff_decisions
                .iter()
                .any(|d| { d.rule_id == "dictation-mic" && d.target_peer == linux })
        );
    }

    #[test]
    fn pinning_headphones_to_ipad_selects_bluetooth_radio_handoff() {
        let mut arbiter = build_real_desk_arbiter();
        let ipad = PeerId::new("ipad").unwrap();

        assert!(arbiter.set_rule_policy(
            "headphones",
            RoutingPolicy::Pinned {
                targets: vec![ipad.clone()],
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
        assert!(plan.actions.iter().any(|a| matches!(
            a,
            RouteAction::TriggerBluetoothConnect {
                target_peer,
                prefer_a2dp_only: true,
                ..
            } if target_peer == &ipad
        )));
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

        let child_spec = LeaseSpec {
            ttl_ms: 4_000,
            privacy: MediaPrivacyMode::SemanticOnly,
            max_redelegation: 1,
            ..root_spec
        };
        let (child, _) = arbiter.delegate_lease(root.id, child_spec, 2_000).unwrap();
        assert_eq!(child.expires_at_ms, 6_000);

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
            snr_tenths_db: 220,
            latency_ms: 2,
            observed_at_ms: 1_000,
        });
        assert_eq!(
            arbiter.elect_best_mic(1_050),
            Some((mac.clone(), EndpointId::new("macbook-pro-mic").unwrap()))
        );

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
