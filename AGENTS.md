# IO Fabric — Agent Instructions

## Repository Invariants

- **Pure core (`io-fabric-protocol`, `io-fabric-arbiter`):** `#![forbid(unsafe_code)]`, zero filesystem, network, OS, or wall-clock I/O. Every time-dependent transition accepts an explicit monotonic `now_ms: u64`.
- **Zero UI and zero video coupling:** Never add `wgpu`, UI frameworks, or screen-capture dependencies to core crates. Screen streaming is an external consumer endpoint, never the owner of audio, mic, or camera leases.
- **Lease safety:** Leases must be TTL-bounded and strictly attenuating (`parent.can_attenuate_to(child)`). Never allow ambient authority or widening re-delegation.
- **Call protection:** `RoutingPolicy::FollowFocusUnlessBusy` must never hijack an endpoint marked busy (for example an active call microphone) when cursor focus moves.
- **Exact-pinned dependencies:** Pin every external crate in root `Cargo.toml` with a reason comment.
- **Mandatory gate before committing:** Run `RUSTUP_TOOLCHAIN=ohm make check` locally (or stock `make check` in CI):
  - `cargo fmt --all -- --check` (`make fmt` is check-only; `make fmt-fix` rewrites formatting)
  - `cargo clippy --locked --all-targets -- -D warnings`
  - `cargo nextest run --locked --no-tests=fail`
  - `cargo test --locked --doc`
- **Local Rust builds (Ohm):** Use `RUSTUP_TOOLCHAIN=ohm make check` with no `RUSTC_WRAPPER`. Keep stock `cargo` (`1.100.0`) for `make release` and CI.
- **Perfetto benchmark traces:** `io-fabric bench --perfetto-out <path.json>` exports Chrome Trace JSON (`{"traceEvents":[...]}`) for both the local DSP/QUIC/discovery suite and `--peer <ADDR>` live probes.
- **Shared-working-tree hygiene:** Stage only explicit paths you touched; never run `git add -A` or `git stash`.
