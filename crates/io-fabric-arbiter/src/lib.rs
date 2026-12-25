//! Pure deterministic control-plane arbiter for `io-fabric`.
//!
//! Owns:
//! - [`SpatialFocusGraph`]: N-peer 2D monitor adjacency and epoch-fenced focus transitions.
//! - [`LeaseArbiter`]: TTL-bounded lease custody, attenuation enforcement, call auto-pinning,
//!   WASN best-mic election with hysteresis, and 3-tier handoff planning.
//!
//! Zero OS, network, filesystem, or wall-clock syscalls.

#![forbid(unsafe_code)]

pub mod arbiter;
pub mod focus;

pub use arbiter::{
    ArbiterError, BestMicConfig, DeskRoutePlan, HandoffDecision, LeaseArbiter, virtual_endpoint,
};
pub use focus::{FocusError, FocusTransition, SpatialFocusGraph};
pub use io_fabric_protocol::RouteRule;
