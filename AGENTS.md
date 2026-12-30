# IO Fabric — Agent Instructions

## Repository Invariants

- **Pure core (`io-fabric-protocol`, `io-fabric-arbiter`):** `#![forbid(unsafe_code)]`, zero filesystem, network, OS, or wall-clock I/O. Every time-dependent transition accepts an explicit monotonic `now_ms: u64`.
- **Canonical owners & boundary lints:** `io-fabric-actuators` owns bounded subprocesses and watchers, `io-fabric-transport` owns QUIC/TLS/identity, `io-fabric-audio` owns DSP/PipeWire/CoreAudio loops, and `io-fabric-client` owns `io-fabric.sock` RPC plus `FakeFabricClient`. Root `clippy.toml` bans raw `Command::new` (`std`/`tokio`), `std::thread::spawn`, and `std::thread::sleep` (allowing `unwrap`/`expect` in tests); `bash lint/planted/check.sh` proves every entry fires.
- **Deterministic & fault testing:** Drive `io-fabric-arbiter` state transitions with explicit monotonic `now_ms` values, test IPC/UI flows against `FakeFabricClient`, and test call-probe timeout/oversized-output/error fault paths to verify busy-state fail-safe preservation.
- **Zero UI and zero video coupling:** Never add `wgpu`, UI frameworks, or screen-capture dependencies to core crates. Screen streaming is an external consumer endpoint, never the owner of audio, mic, or camera leases.
- **Lease safety:** Leases must be TTL-bounded and strictly attenuating (`parent.can_attenuate_to(child)`). Never allow ambient authority or widening re-delegation.
- **Call protection:** `RoutingPolicy::FollowFocusUnlessBusy` must never hijack an endpoint marked busy (for example an active call microphone) when cursor focus moves.
- **Bounded subprocesses:** Use the bounded subprocess helpers in `io-fabric-actuators` (`discover.rs::run_cmd_bounded` / `call_activity.rs::run_cmd_bounded_async`, which enforce a wall-clock timeout, cap stdout bytes, kill/reap the direct child on timeout, and detach rather than block-join timed-out pipe readers). Never use raw `Command::new`, unbounded `.output()`, or unconditional blocking stdout joins after child kill.
- **Call-probe fail-safe:** Timeout, command failure, or oversized output from a call-activity probe must preserve the last confirmed busy state and schedule a retry, never synthesise an idle/default snapshot.
- **Exact-pinned dependencies:** Pin every external crate in root `Cargo.toml` with a reason comment.
- **Mandatory gate before committing:** Run `RUSTUP_TOOLCHAIN=ohm make check` locally (or stock `make check` in CI), governed by root `clippy.toml` (`disallowed-methods`, `allow-unwrap-in-tests`) and `sgconfig.yml`:
  - `cargo fmt --all -- --check` (`make fmt` is check-only; `make fmt-fix` rewrites formatting)
  - `cargo clippy --locked --all-targets -- -D warnings` (plus on Linux CI: `cargo clippy --locked -p io-fabric-audio -p io-fabric-cli --features pipewire-native --all-targets -- -D warnings`)
  - `make ast-grep` (`bash scripts/ast-grep.sh`, verifying `ast-grep >= 0.51.1`, rule fixtures, and `--error=unused-suppression`)
  - `cargo nextest run --locked --no-tests=fail`
  - `cargo test --locked --doc`
- **Local Rust builds (Ohm):** Use `RUSTUP_TOOLCHAIN=ohm make check` with no `RUSTC_WRAPPER`. Keep stock `cargo` (`1.100.0`) for `make release` and CI.
- **Perfetto benchmark traces:** `io-fabric bench --perfetto-out <path.json>` exports Chrome Trace JSON (`{"traceEvents":[...]}`) for both the local DSP/QUIC/discovery suite and `--peer <ADDR>` live probes.
- **Shared-working-tree hygiene:** Stage only explicit paths you touched; never run `git add -A` or `git stash`.
