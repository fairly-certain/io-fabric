//! N-peer 2D spatial focus graph replacing binary 1:1 `Local | Remote` focus tracking.

use io_fabric_protocol::{AdjacencyLink, Epoch, PeerId, SpatialEdge};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

/// Result of moving cursor/keyboard focus across peers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FocusTransition {
    pub previous: PeerId,
    pub current: PeerId,
    pub via_edge: Option<SpatialEdge>,
    pub epoch: Epoch,
}

/// Errors emitted by [`SpatialFocusGraph`].
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum FocusError {
    #[error("peer {0} is not registered in the spatial graph")]
    UnknownPeer(PeerId),
    #[error("cannot link peer {0} to itself")]
    SelfLink(PeerId),
    #[error("stale focus epoch {received:?} (current {current:?})")]
    StaleEpoch { received: Epoch, current: Epoch },
}

/// Epoch-fenced N-peer spatial focus graph (e.g. `linux <-> mac <-> ipad`).
#[derive(Clone, Debug)]
pub struct SpatialFocusGraph {
    peers: BTreeSet<PeerId>,
    edges: BTreeMap<(PeerId, SpatialEdge), PeerId>,
    focused: PeerId,
    epoch: Epoch,
}

impl SpatialFocusGraph {
    /// Initialise a focus graph with a starting local peer.
    pub fn new(initial_peer: PeerId) -> Self {
        let mut peers = BTreeSet::new();
        peers.insert(initial_peer.clone());
        Self {
            peers,
            edges: BTreeMap::new(),
            focused: initial_peer,
            epoch: Epoch(1),
        }
    }

    /// Register a peer in the desk graph.
    pub fn add_peer(&mut self, peer: PeerId) {
        self.peers.insert(peer);
    }

    /// Add a symmetric spatial adjacency (`a --edge--> b` and `b --edge.opposite()--> a`).
    pub fn link_bidirectional(
        &mut self,
        from: PeerId,
        edge: SpatialEdge,
        to: PeerId,
    ) -> Result<(), FocusError> {
        if from == to {
            return Err(FocusError::SelfLink(from));
        }
        self.peers.insert(from.clone());
        self.peers.insert(to.clone());
        self.edges.insert((from.clone(), edge), to.clone());
        self.edges.insert((to, edge.opposite()), from);
        Ok(())
    }

    /// Current focused peer.
    pub fn focused(&self) -> &PeerId {
        &self.focused
    }

    /// Current focus epoch.
    pub const fn epoch(&self) -> Epoch {
        self.epoch
    }

    /// List all directed adjacency links.
    pub fn links(&self) -> Vec<AdjacencyLink> {
        self.edges
            .iter()
            .map(|((from, edge), to)| AdjacencyLink {
                from: from.clone(),
                edge: *edge,
                to: to.clone(),
            })
            .collect()
    }

    /// Look up the neighbour across `edge` from the currently focused peer.
    pub fn neighbour(&self, peer: &PeerId, edge: SpatialEdge) -> Option<&PeerId> {
        self.edges.get(&(peer.clone(), edge))
    }

    /// Push the cursor across `edge` from the currently focused peer.
    /// Returns `Ok(None)` if there is no peer along that edge (physical bezel stop).
    pub fn move_edge(&mut self, edge: SpatialEdge) -> Option<FocusTransition> {
        let next = self.edges.get(&(self.focused.clone(), edge))?.clone();
        let previous = std::mem::replace(&mut self.focused, next.clone());
        self.epoch = self.epoch.next();
        Some(FocusTransition {
            previous,
            current: next,
            via_edge: Some(edge),
            epoch: self.epoch,
        })
    }

    /// Jump focus directly to a peer (for example clicking an iPad pill or hotkey).
    /// Rejects stale epochs if `expected_epoch` is supplied and does not match.
    pub fn focus_peer(
        &mut self,
        target: &PeerId,
        expected_epoch: Option<Epoch>,
    ) -> Result<Option<FocusTransition>, FocusError> {
        if let Some(expected) = expected_epoch
            && expected < self.epoch
        {
            return Err(FocusError::StaleEpoch {
                received: expected,
                current: self.epoch,
            });
        }
        if !self.peers.contains(target) {
            return Err(FocusError::UnknownPeer(target.clone()));
        }
        if &self.focused == target {
            return Ok(None);
        }
        let previous = std::mem::replace(&mut self.focused, target.clone());
        self.epoch = self.epoch.next();
        Ok(Some(FocusTransition {
            previous,
            current: target.clone(),
            via_edge: None,
            epoch: self.epoch,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_peer_chain_navigates_both_directions_and_stops_at_bezels() {
        let linux = PeerId::new("actuallymaybe-linux").unwrap();
        let mac = PeerId::new("mac").unwrap();
        let ipad = PeerId::new("ipad").unwrap();

        let mut graph = SpatialFocusGraph::new(linux.clone());
        graph
            .link_bidirectional(linux.clone(), SpatialEdge::Right, mac.clone())
            .unwrap();
        graph
            .link_bidirectional(mac.clone(), SpatialEdge::Right, ipad.clone())
            .unwrap();

        assert!(graph.move_edge(SpatialEdge::Left).is_none());

        let t1 = graph.move_edge(SpatialEdge::Right).unwrap();
        assert_eq!(t1.previous, linux);
        assert_eq!(t1.current, mac);
        assert_eq!(t1.epoch, Epoch(2));

        let t2 = graph.move_edge(SpatialEdge::Right).unwrap();
        assert_eq!(t2.previous, mac);
        assert_eq!(t2.current, ipad);
        assert_eq!(t2.epoch, Epoch(3));

        assert!(graph.move_edge(SpatialEdge::Right).is_none());

        let t3 = graph.move_edge(SpatialEdge::Left).unwrap();
        assert_eq!(t3.current, mac);
        assert_eq!(t3.epoch, Epoch(4));
    }

    #[test]
    fn stale_epoch_click_is_rejected() {
        let linux = PeerId::new("linux").unwrap();
        let mac = PeerId::new("mac").unwrap();
        let mut graph = SpatialFocusGraph::new(linux.clone());
        graph
            .link_bidirectional(linux.clone(), SpatialEdge::Right, mac.clone())
            .unwrap();

        let _ = graph.move_edge(SpatialEdge::Right).unwrap(); // now Epoch(2)
        let err = graph.focus_peer(&linux, Some(Epoch(1))).unwrap_err();
        assert_eq!(
            err,
            FocusError::StaleEpoch {
                received: Epoch(1),
                current: Epoch(2)
            }
        );
    }
}
