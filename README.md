# IO Fabric (`io-fabric`)

An embeddable, zero-UI, personal I/O routing fabric in Rust (`Apache-2.0`) that turns every device you own (Linux workstation, MacBook, iPad, phone, USB-C gadget bridge, or headless `somewhere` sandbox) into one composable peripheral patchbay.

## Thesis

Moving your headphones, microphone, camera, keyboard, clipboard, or biometric approval between devices should feel like plugging them into the next machine, without coupling audio or mic to a screen-sharing session.

- **Pure, deterministic control plane (`io-fabric-protocol`, `io-fabric-arbiter`):** `#![forbid(unsafe_code)]`, zero clock or OS syscalls, explicit monotonic timestamps, N-peer 2D spatial focus graph, per-endpoint policies (`MixAll`, `FollowFocus`, `FollowFocusUnlessBusy`, `Pinned`, `AutoBestMic`), attenuated TTL-bounded leases, and instant deadman revocation.
- **Three-tier seamless actuation:**
  1. **Tier 0 (`VirtualQuicPatch`):** Instant (<10 ms) Opus/PCM patching over mutually pinned QUIC (`plugged-in-transport` + `plugged-in-media`) with ASRC drift compensation and full multi-peer audio mixing.
  2. **Tier 1 (`BluetoothRadioSwap`):** Orchestrated Bluetooth radio handoff (`BlueZ` D-Bus on Linux, `IOBluetooth` on macOS, multipoint yield + Shortcuts/App Intent on iPadOS) for native DRM playback and FaceTime/Zoom when software virtual devices hit OS ceilings.
  3. **Tier 2 (`UsbGadgetBridge`):** Driverless Linux `libcomposite` (`uac2` + `hid`) USB-C bridge for iPadOS virtual mics and locked-down corporate laptops.
- **Two-plane agent safety:** AI agents propose intent-driven routes, semantic taps, and deterministic protocol bridges. The local deterministic arbiter owns hardware gates, TTL leases, and physical indicators.

## Workspace Layout

| Crate | Role |
| :--- | :--- |
| `io-fabric-protocol` | `#![forbid(unsafe_code)]` wire contracts, capability manifests, open-ended endpoint kinds, selectors, routing policies, attenuated lease specs, spatial adjacency |
| `io-fabric-arbiter` | `#![forbid(unsafe_code)]` deterministic N-peer focus graph, N-device lease arbiter, per-rule call auto-pinning, WASN best-mic election, 3-tier handoff planner |
| `io-fabric-actuators` | OS-local discovery (`PipeWire`/`BlueZ` on Linux, `CoreAudio`/Bluetooth on macOS) and guarded Bluetooth handoff plans |
| `io-fabric-transport` | `#![forbid(unsafe_code)]` post-quantum `ML-DSA-65` RFC 7250 RPK mutual-TLS 1.3 QUIC transport with RFC 9221 `IOA1` audio datagrams and framed control streams |
| `io-fabric-audio` | `#![forbid(unsafe_code)]` ASRC drift-compensating ring buffer with 40 ms deadman, N-track mixer, zero-root Linux `PipeWire` virtual mic/capture/playback, and native macOS `CoreAudio` (`cpal`) |
| `io-fabric-client` | `#![forbid(unsafe_code)]` ultra-thin Unix socket client (`UnixFabricClient`) and deterministic `FakeFabricClient` (zero `quinn`/`rustls`/`cpal`/`tokio`) for embedding into desktop apps (`plugged-in-desktop`, `somewhere-desktop`) |
| `io-fabric-cli` | `io-fabric` CLI and single-owner local daemon (`daemon`, `status`, `trust`, `connect`, `serve`, `patch`, `discover`, `sim`, `bt-plan`) |

## Quickstart

```sh
RUSTUP_TOOLCHAIN=ohm make check
RUSTUP_TOOLCHAIN=ohm make discover
RUSTUP_TOOLCHAIN=ohm make sim
```

Live duplex audio and microphone link between Linux and macOS (zero screen sharing):

```sh
# On Linux (streams system audio out, creates zero-root PipeWire "IO Fabric Microphone")
io-fabric serve --bind 0.0.0.0:45454 --capture-system-audio --virtual-mic

# On macOS (plays Linux audio in any headset, sends any chosen mic to Linux)
io-fabric patch --connect <LINUX_IP>:45454 --pin <FINGERPRINT> \
  --play-remote-audio --out-device "WH-1000XM4" \
  --send-mic --mic-device "MacBook Pro Microphone"
```

See [AGENTS.md](AGENTS.md) for repository invariants and development checks.
