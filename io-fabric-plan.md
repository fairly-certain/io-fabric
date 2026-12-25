# IO Fabric Plan (`io-fabric`)

**Status:** Active — Phase 1 in progress
**Owner:** Fairly Certain (`fairly-certain/io-fabric`, Apache-2.0)

## Goal

Build a standalone, embeddable, zero-UI personal I/O routing fabric in Rust that lets any personal device (Linux, macOS, iPadOS, iOS, Android, USB-C gadget bridge, or headless `somewhere` sandbox) share and compose microphones, headphones, cameras, HID input, clipboard, virtual filesystems, biometrics, and hardware radio handoffs as effortlessly as moving a mouse cursor across monitors.

---

## Phases & Testable Outcomes

### Phase 1: Standalone Protocol, Deterministic Arbiter, Local Discovery & Desk Sim (Current)
- **Deliverables:**
  - `io-fabric-protocol`: Wire contracts for `CapabilityManifest`, `EndpointDescriptor`, `EndpointKind`, `RoutingPolicy`, `LeaseSpec` (attenuation + TTL), `SpatialEdge`, `HandoffTier`, and `RouteAction`.
  - `io-fabric-arbiter`: Pure deterministic `SpatialFocusGraph` (N-peer 2D monitor adjacency, epoch-fenced), `LeaseArbiter` (TTL reaping, call auto-pinning, attenuation enforcement, `AutoBestMic` WASN SNR/VAD election with hysteresis), and 3-tier handoff planner (`VirtualQuicPatch` vs `BluetoothRadioSwap` vs `UsbGadgetBridge`).
  - `io-fabric-actuators`: Live local device discovery on Linux (PipeWire/WirePlumber + BlueZ) and macOS (`system_profiler`/CoreAudio + Bluetooth), plus dry-run guarded Bluetooth swap plan generation.
  - `io-fabric-cli`: `io-fabric discover [--json]` and `io-fabric sim` reproducing the real desk (`mac` with Bluetooth headphones + MacBook Pro Mic, `actuallymaybe-linux` with PipeWire + Hex dictation, `ipad` with native playback + BT handoff).
- **Testable outcomes:**
  - `RUSTUP_TOOLCHAIN=ohm make check` passes (`fmt-check`, `clippy -D warnings`, `nextest`, doctests).
  - Unit tests verify N-peer edge navigation, epoch fencing, TTL lease expiry, attenuation rejection on widening, call auto-pin protection, best-mic hysteresis, and 3-tier handoff selection.
  - `io-fabric discover` prints real PipeWire sinks/sources on `actuallymaybe-linux` and parses macOS `SPAudioDataType` output cleanly.

### Phase 2: Real QUIC Audio/Mic Data Plane (Mac <-> Linux Duplex Headset Sharing)
- **Deliverables:**
  - `io-fabric-transport` adapter wrapping `plugged-in-transport` (`ML-DSA-65` RPK pinning, 3-tier LAN/Thunderbolt/Tailscale/sovereign `iroh` Happy-Eyeballs) with zero video/screen coupling.
  - `io-fabric-media` runner wrapping `plugged-in-media` (PipeWire monitor capture + zero-root `"Plugged-In Microphone"` on Linux; ScreenCaptureKit/CoreAudio playback + `PluggedInAudio.driver` on macOS; 5 ms Opus uplink, 48 kHz stereo downlink, adaptive resampling ASRC for 20–100 ppm crystal drift).
  - Live `io-fabric daemon` + `io-fabric attach --peer mac --mix-audio --mic-to linux` enabling immediate daily use of Mac headphones (e.g. FreeBuds 7i) + MacBook Pro/OBSBOT mic with Linux (`hex`, browser, calls) and Linux audio mixed into Mac headphones.
- **Testable outcomes:**
  - 15-minute live Mac <-> `actuallymaybe-linux` duplex audio/mic soak with zero buffer underrun clicks, measured clock-drift stability, <25 ms LAN audio latency, and verified 40 ms deadman silence on kill/mute.
  - Asymmetric split verified live: A2DP stereo output on FreeBuds 7i while capturing 48 kHz MacBook Pro Mic into Linux PipeWire virtual mic (avoiding 16 kHz HFP degradation).

### Phase 3: Smart Hardware Swap Actuators (Bluetooth Handoff + USB-C Gadget Bridge)
- **Deliverables:**
  - Live BlueZ D-Bus (`org.bluez.Device1`) + WirePlumber A2DP profile pinning on Linux, `IOBluetooth` + CoreAudio default-device handoff on macOS, and polite yield + Shortcuts/App Intent coordination for iPadOS native DRM/FaceTime listening.
  - `fabric-bridge` target for a Raspberry Pi Zero 2 W (`dwc2` + `libcomposite` UAC2 + HID composite USB-C gadget) acting as a driverless virtual mic/DAC/keyboard bridge for iPadOS and locked-down laptops.
- **Testable outcomes:**
  - Measured Bluetooth handoff cycle (Linux <-> Mac <-> iPad yield) with automatic rollback if connect times out.
  - `fabric-bridge` enumerates as a native UAC2 microphone + speaker on iPadOS and streams Opus audio over `io-fabric` with <20 ms LAN latency.

### Phase 4: N-Peer Edge-Focus Integration, `plugged-in` / `somewhere` Embedding & Agentic Control Plane
- **Deliverables:**
  - Embed `io-fabric-arbiter` into `plugged-in-core` / `plugged-in-desktop` (floating I/O wiring pill, N-peer edge traversal) and `somewhere` (`swd` `SeatGate`, `sw lease io --mic --ttl 3m <sandbox>`).
  - MCP capability export (`fabric.topology.v1`, `fabric.route.propose`, `fabric.lease.request`) with CaMeL provenance separation, ephemeral RAM-only semantic taps, and calm 3D spatial earcons for background coding agents.
  - Distributed reference-stream AEC3 for open-speaker + split-mic desk setups.
- **Testable outcomes:**
  - `somewhere` headless sandbox leases a scoped virtual mic for 60 s, receives audio, and loses hardware access within 40 ms on TTL expiry or host kill-switch.
  - `plugged-in-desktop` embeds `io-fabric` with zero `wgpu`/Rune dependency conflicts.

---

## What's Next

Finish Phase 1 (`io-fabric-protocol`, `io-fabric-arbiter`, `io-fabric-actuators`, `io-fabric-cli`), verify `RUSTUP_TOOLCHAIN=ohm make check` and live host discovery, then start Phase 2 wiring the standalone QUIC duplex audio/mic runner between `mac` and `actuallymaybe-linux`.
