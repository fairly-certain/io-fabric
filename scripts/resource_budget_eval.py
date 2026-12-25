#!/usr/bin/env -S uv run --no-project --python 3.14 --with numpy --with matplotlib --with loguru
"""Idle vs Active Cross-Machine Resource, Wakeup & Packet Budget Eval.

Modes:
  --live        Sample local Linux (/proc + io-fabric status --json) and
                optional remote Mac (SSH ps + io-fabric status --json) over
                a fixed duration, check advisory budgets, and write JSON + PNG.
  --compare     Compare two or more saved snapshot JSON files (for example
                idle vs audio-active vs screen-active) and render a delta table
                JSON + side-by-side 4-panel PNG.
  --self-test   Exercise /proc, macOS ps, and io-fabric status JSON parsers,
                delta math, counter-reset handling, and advisory warnings on
                deterministic fixtures, then render single + comparison reports.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import textwrap
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from loguru import logger
import numpy as np

SCHEMA_VERSION = 1

DEFAULT_PROCESSES = (
    "io-fabric",
    "plugged-in-desktop",
    "plugged-in-agent",
    "somewhere-desktop",
    "swd",
)
VALID_STATES = ("idle", "audio-active", "screen-active")
DEFAULT_MAC_HOST = "mac"
DEFAULT_MAC_IO_FABRIC_BIN = "/Users/micheal/.local/bin/io-fabric"
DEFAULT_LOCAL_IO_FABRIC_BIN = "io-fabric"
DEFAULT_TIMEOUT_S = 5.0
DEFAULT_SECONDS = 10.0
DEFAULT_INTERVAL_S = 1.0

# Advisory budget defaults (warn only; never cause a non-zero exit code).
DEFAULT_WARN_IDLE_CPU_PCT = 3.0
DEFAULT_WARN_IDLE_TX_PKT_S = 15.0
DEFAULT_WARN_RSS_MIB = 150.0

DEFAULT_SELFTEST_DIR = Path("/tmp/resource-budget-selftest")
DEFAULT_LIVE_DIR = Path("/tmp/resource-budget-eval")

# Clean editorial high-contrast palette on white background.
COL_BG = "#FFFFFF"
COL_INK = "#18181B"
COL_MUTED = "#52525B"
COL_GRID = "#E4E4E7"
COL_LINUX = "#1D4ED8"
COL_MAC = "#0F766E"
COL_WARN = "#B45309"
COL_WARN_BG = "#FFFBEB"
COL_WARN_BORDER = "#D97706"
COL_TX = "#1D4ED8"
COL_RX = "#0F766E"
COL_DTX = "#C2410C"
STATE_COLORS = (
    "#1D4ED8",  # baseline / idle
    "#0F766E",  # audio-active
    "#C2410C",  # screen-active
    "#334155",  # additional state
)

_VM_RSS_RE = re.compile(r"^VmRSS:\s*(\d+)\s*kB$", re.MULTILINE)
_VOL_CTXT_RE = re.compile(r"^voluntary_ctxt_switches:\s*(\d+)$", re.MULTILINE)
_NONVOL_CTXT_RE = re.compile(r"^nonvoluntary_ctxt_switches:\s*(\d+)$", re.MULTILINE)


@dataclass(frozen=True)
class BudgetThresholds:
    idle_cpu_pct: float = DEFAULT_WARN_IDLE_CPU_PCT
    idle_tx_pkt_s: float = DEFAULT_WARN_IDLE_TX_PKT_S
    rss_mib: float = DEFAULT_WARN_RSS_MIB
    wakeups_per_s: float | None = None


@dataclass(frozen=True)
class ProcStatSample:
    pid: int
    comm: str
    state: str
    utime: int
    stime: int
    starttime: int

    @property
    def total_ticks(self) -> int:
        return self.utime + self.stime


@dataclass(frozen=True)
class ProcStatusSample:
    vm_rss_kib: int
    voluntary_ctxt_switches: int | None
    nonvoluntary_ctxt_switches: int | None

    @property
    def rss_mib(self) -> float:
        return self.vm_rss_kib / 1024.0

    @property
    def total_ctxt_switches(self) -> int | None:
        if (
            self.voluntary_ctxt_switches is None
            and self.nonvoluntary_ctxt_switches is None
        ):
            return None
        return (self.voluntary_ctxt_switches or 0) + (
            self.nonvoluntary_ctxt_switches or 0
        )


@dataclass(frozen=True)
class LinuxPidSnapshot:
    pid: int
    name: str
    stat: ProcStatSample
    status: ProcStatusSample


@dataclass(frozen=True)
class MacPidSnapshot:
    pid: int
    name: str
    pcpu: float
    rss_kib: int
    comm: str

    @property
    def rss_mib(self) -> float:
        return self.rss_kib / 1024.0


@dataclass(frozen=True)
class FabricPeerTotals:
    peer_count: int
    tx_packets: int
    rx_packets: int
    dtx_suppressed_frames: int
    rtt_mean_ms: float | None
    active_profile: str
    fec_enabled: bool
    audio_underruns: int = 0
    audio_overruns: int = 0
    reordered_recovered: int = 0
    fec_recovered: int = 0
    plc_concealed: int = 0


@dataclass(frozen=True)
class FabricDelta:
    dt_s: float
    tx_delta: int | None
    rx_delta: int | None
    dtx_suppressed_delta: int | None
    tx_pkt_per_s: float | None
    rx_pkt_per_s: float | None
    dtx_suppressed_per_s: float | None
    dtx_suppression_pct: float | None
    counter_reset: bool = False


@dataclass
class ProcessSummary:
    present_samples: int
    total_samples: int
    max_pids: int
    cpu_mean_pct: float | None
    cpu_peak_pct: float | None
    rss_mean_mib: float | None
    rss_peak_mib: float | None
    wakeups_mean_per_s: float | None
    wakeups_peak_per_s: float | None


@dataclass
class FabricSummary:
    available: bool
    error: str | None = None
    peer_count: int | None = None
    active_profile: str | None = None
    fec_enabled: bool | None = None
    rtt_mean_ms: float | None = None
    dtx_observed: bool = False
    tx_pkt_per_s: float | None = None
    rx_pkt_per_s: float | None = None
    dtx_suppressed_per_s: float | None = None
    dtx_suppression_pct: float | None = None
    total_tx_delta: int | None = None
    total_rx_delta: int | None = None
    total_dtx_suppressed_delta: int | None = None
    counter_resets: int = 0


@dataclass
class HostSummary:
    host: str
    available: bool
    error: str | None
    processes: dict[str, ProcessSummary] = field(default_factory=dict)
    fabric: FabricSummary = field(default_factory=lambda: FabricSummary(available=False))


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _safe_max(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.max(np.asarray(values, dtype=np.float64)))


def parse_proc_stat(text: str) -> ProcStatSample:
    """Parse Linux /proc/<pid>/stat safely even if comm contains spaces or parens."""
    stripped = text.strip()
    lparen = stripped.find("(")
    rparen = stripped.rfind(")")
    if lparen == -1 or rparen == -1 or rparen <= lparen:
        raise ValueError(f"Malformed /proc/<pid>/stat line: {stripped!r}")

    pid_str = stripped[:lparen].strip()
    if not pid_str.isdigit():
        raise ValueError(f"Invalid PID in /proc/<pid>/stat: {pid_str!r}")
    pid = int(pid_str)
    comm = stripped[lparen + 1 : rparen]
    rest = stripped[rparen + 1 :].split()
    # Field 3 (state) is rest[0]; field 14 (utime) is rest[11];
    # field 15 (stime) is rest[12]; field 22 (starttime) is rest[19].
    if len(rest) <= 19:
        raise ValueError(
            f"Truncated /proc/{pid}/stat fields (expected >=20 after comm, got {len(rest)})"
        )
    try:
        state = rest[0]
        utime = int(rest[11])
        stime = int(rest[12])
        starttime = int(rest[19])
    except ValueError as exc:
        raise ValueError(f"Non-integer timing field in /proc/{pid}/stat") from exc

    return ProcStatSample(
        pid=pid,
        comm=comm,
        state=state,
        utime=utime,
        stime=stime,
        starttime=starttime,
    )


def parse_proc_status(text: str) -> ProcStatusSample:
    """Parse VmRSS and context-switch counters from Linux /proc/<pid>/status."""
    rss_match = _VM_RSS_RE.search(text)
    vol_match = _VOL_CTXT_RE.search(text)
    nonvol_match = _NONVOL_CTXT_RE.search(text)
    return ProcStatusSample(
        vm_rss_kib=int(rss_match.group(1)) if rss_match else 0,
        voluntary_ctxt_switches=int(vol_match.group(1)) if vol_match else None,
        nonvoluntary_ctxt_switches=int(nonvol_match.group(1)) if nonvol_match else None,
    )


def match_linux_process_name(
    comm: str,
    cmdline_argv0: str | None,
    targets: tuple[str, ...],
) -> str | None:
    """Match a Linux process against tracked names, handling 15-char comm truncation."""
    argv0_base = PurePosixPath(cmdline_argv0).name if cmdline_argv0 else ""
    if argv0_base and argv0_base in targets:
        return argv0_base
    if comm in targets:
        return comm
    # Linux TASK_COMM_LEN truncates comm to 15 chars (+ NUL).
    if len(comm) == 15:
        matches = [t for t in targets if len(t) > 15 and t[:15] == comm]
        if len(matches) == 1:
            return matches[0]
    return None


def compute_linux_process_deltas(
    prev: dict[int, LinuxPidSnapshot],
    curr: dict[int, LinuxPidSnapshot],
    dt_s: float,
    clk_tck: int,
    targets: tuple[str, ...],
) -> dict[str, dict[str, float | int | None]]:
    """Compute per-process CPU %, RSS MiB, and wakeups/s between two Linux snapshots."""
    if dt_s <= 0:
        raise ValueError(f"dt_s must be positive, got {dt_s}")
    if clk_tck <= 0:
        raise ValueError(f"clk_tck must be positive, got {clk_tck}")

    result: dict[str, dict[str, float | int | None]] = {}
    for target in targets:
        curr_pids = [snap for snap in curr.values() if snap.name == target]
        rss_mib = sum(snap.status.rss_mib for snap in curr_pids)
        cpu_pct_sum = 0.0
        cpu_pairs = 0
        wakeups_sum = 0.0
        wakeup_pairs = 0

        for snap in curr_pids:
            old = prev.get(snap.pid)
            if old is None or old.name != target:
                continue
            # Guard against PID reuse between samples.
            if old.stat.starttime != snap.stat.starttime:
                continue

            tick_delta = snap.stat.total_ticks - old.stat.total_ticks
            if tick_delta >= 0:
                cpu_pct_sum += (tick_delta / clk_tck) / dt_s * 100.0
                cpu_pairs += 1

            old_ctxt = old.status.total_ctxt_switches
            new_ctxt = snap.status.total_ctxt_switches
            if old_ctxt is not None and new_ctxt is not None and new_ctxt >= old_ctxt:
                wakeups_sum += (new_ctxt - old_ctxt) / dt_s
                wakeup_pairs += 1

        result[target] = {
            "pid_count": len(curr_pids),
            "cpu_pct": cpu_pct_sum if cpu_pairs > 0 else None,
            "rss_mib": rss_mib if curr_pids else None,
            "wakeups_per_s": wakeups_sum if wakeup_pairs > 0 else None,
        }
    return result


def parse_macos_ps(
    output: str,
    targets: tuple[str, ...],
) -> dict[str, dict[str, float | int | None]]:
    """Parse `ps -axo pid=,pcpu=,rss=,comm=` output from macOS."""
    by_name: dict[str, list[MacPidSnapshot]] = {t: [] for t in targets}
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 3)
        if len(parts) != 4:
            raise ValueError(f"Malformed macOS ps line: {raw_line!r}")
        pid_s, pcpu_s, rss_s, comm = parts
        try:
            pid = int(pid_s)
            pcpu = float(pcpu_s)
            rss_kib = int(rss_s)
        except ValueError as exc:
            raise ValueError(f"Invalid numeric column in macOS ps line: {raw_line!r}") from exc

        base = PurePosixPath(comm).name
        if base in by_name:
            by_name[base].append(
                MacPidSnapshot(
                    pid=pid,
                    name=base,
                    pcpu=pcpu,
                    rss_kib=rss_kib,
                    comm=comm,
                )
            )

    result: dict[str, dict[str, float | int | None]] = {}
    for target in targets:
        snaps = by_name[target]
        if snaps:
            result[target] = {
                "pid_count": len(snaps),
                "cpu_pct": sum(s.pcpu for s in snaps),
                "rss_mib": sum(s.rss_mib for s in snaps),
                "wakeups_per_s": None,  # Unavailable from macOS ps without root/dtrace.
            }
        else:
            result[target] = {
                "pid_count": 0,
                "cpu_pct": None,
                "rss_mib": None,
                "wakeups_per_s": None,
            }
    return result


def parse_fabric_status(raw_json: str) -> FabricPeerTotals:
    """Parse `io-fabric status --json` (`DaemonStatus`) into aggregated peer totals."""
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON from io-fabric status --json: {exc}") from exc

    if not isinstance(data, dict) or not isinstance(data.get("peers"), list):
        raise ValueError(
            "Unexpected io-fabric status JSON shape: expected object with 'peers' list"
        )

    peers = data["peers"]
    if not peers:
        return FabricPeerTotals(
            peer_count=0,
            tx_packets=0,
            rx_packets=0,
            dtx_suppressed_frames=0,
            rtt_mean_ms=None,
            active_profile="none",
            fec_enabled=False,
        )

    tx_packets = 0
    rx_packets = 0
    dtx_suppressed = 0
    rtts: list[float] = []
    profiles: list[str] = []
    fec_enabled = False
    underruns = 0
    overruns = 0
    reordered = 0
    fec_recovered = 0
    plc = 0

    for idx, peer in enumerate(peers):
        if not isinstance(peer, dict):
            raise ValueError(f"Peer entry {idx} is not an object")
        for key in ("tx_packets", "rx_packets"):
            if key not in peer or not isinstance(peer[key], int) or isinstance(peer[key], bool):
                raise ValueError(f"Peer entry {idx} missing integer field {key!r}")
        tx_packets += peer["tx_packets"]
        rx_packets += peer["rx_packets"]

        dtx_val = peer.get("dtx_suppressed_frames", 0)
        if not isinstance(dtx_val, int) or isinstance(dtx_val, bool):
            raise ValueError(f"Peer entry {idx} has invalid dtx_suppressed_frames: {dtx_val!r}")
        dtx_suppressed += dtx_val

        rtt_val = peer.get("rtt_ms")
        if rtt_val is not None:
            if not isinstance(rtt_val, (int, float)) or isinstance(rtt_val, bool):
                raise ValueError(f"Peer entry {idx} has invalid rtt_ms: {rtt_val!r}")
            rtts.append(float(rtt_val))

        profile = peer.get("active_profile")
        if isinstance(profile, str) and profile:
            profiles.append(profile)

        fec_enabled = fec_enabled or bool(peer.get("fec_enabled", False))
        underruns += int(peer.get("audio_underruns", 0))
        overruns += int(peer.get("audio_overruns", 0))
        reordered += int(peer.get("reordered_recovered", 0))
        fec_recovered += int(peer.get("fec_recovered", 0))
        plc += int(peer.get("plc_concealed", 0))

    unique_profiles = sorted(set(profiles))
    profile_label = ", ".join(unique_profiles) if unique_profiles else "unknown"
    return FabricPeerTotals(
        peer_count=len(peers),
        tx_packets=tx_packets,
        rx_packets=rx_packets,
        dtx_suppressed_frames=dtx_suppressed,
        rtt_mean_ms=_safe_mean(rtts),
        active_profile=profile_label,
        fec_enabled=fec_enabled,
        audio_underruns=underruns,
        audio_overruns=overruns,
        reordered_recovered=reordered,
        fec_recovered=fec_recovered,
        plc_concealed=plc,
    )


def compute_fabric_delta(
    prev: FabricPeerTotals,
    curr: FabricPeerTotals,
    dt_s: float,
) -> FabricDelta:
    """Compute exact tx/rx pkt/s and DTX suppression % between two status snapshots."""
    if dt_s <= 0:
        raise ValueError(f"dt_s must be positive, got {dt_s}")

    tx_d = curr.tx_packets - prev.tx_packets
    rx_d = curr.rx_packets - prev.rx_packets
    dtx_d = curr.dtx_suppressed_frames - prev.dtx_suppressed_frames
    if tx_d < 0 or rx_d < 0 or dtx_d < 0:
        return FabricDelta(
            dt_s=dt_s,
            tx_delta=None,
            rx_delta=None,
            dtx_suppressed_delta=None,
            tx_pkt_per_s=None,
            rx_pkt_per_s=None,
            dtx_suppressed_per_s=None,
            dtx_suppression_pct=None,
            counter_reset=True,
        )

    total_frames = tx_d + dtx_d
    dtx_pct = (100.0 * dtx_d / total_frames) if total_frames > 0 else 0.0
    return FabricDelta(
        dt_s=dt_s,
        tx_delta=tx_d,
        rx_delta=rx_d,
        dtx_suppressed_delta=dtx_d,
        tx_pkt_per_s=tx_d / dt_s,
        rx_pkt_per_s=rx_d / dt_s,
        dtx_suppressed_per_s=dtx_d / dt_s,
        dtx_suppression_pct=dtx_pct,
        counter_reset=False,
    )


def aggregate_fabric_summary(
    snapshots: list[FabricPeerTotals],
    deltas: list[FabricDelta],
    error: str | None = None,
) -> FabricSummary:
    if not snapshots:
        return FabricSummary(available=False, error=error or "no snapshots collected")

    valid_deltas = [d for d in deltas if not d.counter_reset]
    resets = sum(1 for d in deltas if d.counter_reset)
    latest = snapshots[-1]
    rtts = [s.rtt_mean_ms for s in snapshots if s.rtt_mean_ms is not None]
    dtx_observed = any(s.dtx_suppressed_frames > 0 for s in snapshots)

    if valid_deltas:
        total_dt = sum(d.dt_s for d in valid_deltas)
        total_tx = sum(d.tx_delta or 0 for d in valid_deltas)
        total_rx = sum(d.rx_delta or 0 for d in valid_deltas)
        total_dtx = sum(d.dtx_suppressed_delta or 0 for d in valid_deltas)
        total_frames = total_tx + total_dtx
        tx_rate = total_tx / total_dt if total_dt > 0 else None
        rx_rate = total_rx / total_dt if total_dt > 0 else None
        dtx_rate = total_dtx / total_dt if total_dt > 0 else None
        dtx_pct = (100.0 * total_dtx / total_frames) if total_frames > 0 else 0.0
    else:
        total_tx = total_rx = total_dtx = None
        tx_rate = rx_rate = dtx_rate = dtx_pct = None

    return FabricSummary(
        available=True,
        error=error,
        peer_count=latest.peer_count,
        active_profile=latest.active_profile,
        fec_enabled=latest.fec_enabled,
        rtt_mean_ms=_safe_mean(rtts),
        dtx_observed=dtx_observed,
        tx_pkt_per_s=tx_rate,
        rx_pkt_per_s=rx_rate,
        dtx_suppressed_per_s=dtx_rate,
        dtx_suppression_pct=dtx_pct,
        total_tx_delta=total_tx,
        total_rx_delta=total_rx,
        total_dtx_suppressed_delta=total_dtx,
        counter_resets=resets,
    )


def evaluate_advisory_warnings(
    state: str,
    hosts: dict[str, HostSummary],
    thresholds: BudgetThresholds,
    assume_dtx: bool = False,
) -> list[str]:
    """Check configurable advisory budgets without ever failing the run."""
    warnings: list[str] = []
    for host_name, host in hosts.items():
        if not host.available:
            continue
        for proc_name, proc in host.processes.items():
            if (
                state == "idle"
                and proc_name == "io-fabric"
                and proc.cpu_mean_pct is not None
                and proc.cpu_mean_pct > thresholds.idle_cpu_pct
            ):
                warnings.append(
                    f"[budget] {host_name} io-fabric idle mean CPU "
                    f"{proc.cpu_mean_pct:.2f}% > {thresholds.idle_cpu_pct:.2f}%"
                )
            if (
                proc.rss_peak_mib is not None
                and proc.rss_peak_mib > thresholds.rss_mib
            ):
                warnings.append(
                    f"[budget] {host_name} {proc_name} peak RSS "
                    f"{proc.rss_peak_mib:.1f} MiB > {thresholds.rss_mib:.1f} MiB"
                )
            if (
                thresholds.wakeups_per_s is not None
                and proc.wakeups_mean_per_s is not None
                and proc.wakeups_mean_per_s > thresholds.wakeups_per_s
            ):
                warnings.append(
                    f"[budget] {host_name} {proc_name} mean wakeups "
                    f"{proc.wakeups_mean_per_s:.1f}/s > {thresholds.wakeups_per_s:.1f}/s"
                )

        fab = host.fabric
        dtx_active = fab.dtx_observed or assume_dtx
        if (
            state == "idle"
            and fab.available
            and dtx_active
            and fab.tx_pkt_per_s is not None
            and fab.tx_pkt_per_s > thresholds.idle_tx_pkt_s
        ):
            warnings.append(
                f"[budget] {host_name} io-fabric idle audio TX "
                f"{fab.tx_pkt_per_s:.1f} pkt/s > {thresholds.idle_tx_pkt_s:.1f} pkt/s (DTX active)"
            )
    return warnings


def read_linux_proc_snapshot(targets: tuple[str, ...]) -> dict[int, LinuxPidSnapshot]:
    """Scan local /proc for tracked process names."""
    snapshots: dict[int, LinuxPidSnapshot] = {}
    proc_root = Path("/proc")
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            stat_text = (entry / "stat").read_text(encoding="utf-8", errors="replace")
            stat = parse_proc_stat(stat_text)
        except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError):
            continue

        cmdline_argv0: str | None = None
        if len(stat.comm) == 15 or stat.comm not in targets:
            try:
                raw_cmd = (entry / "cmdline").read_bytes()
                if raw_cmd:
                    cmdline_argv0 = raw_cmd.split(b"\x00", 1)[0].decode(
                        "utf-8", errors="replace"
                    )
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                cmdline_argv0 = None

        matched = match_linux_process_name(stat.comm, cmdline_argv0, targets)
        if matched is None:
            continue

        try:
            status_text = (entry / "status").read_text(encoding="utf-8", errors="replace")
            status = parse_proc_status(status_text)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue

        snapshots[pid] = LinuxPidSnapshot(
            pid=pid,
            name=matched,
            stat=stat,
            status=status,
        )
    return snapshots


def _run_checked_cmd(
    cmd: list[str],
    timeout_s: float,
) -> subprocess.CompletedProcess[str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Command timed out after {timeout_s:.1f}s: {cmd}") from exc
    except OSError as exc:
        raise RuntimeError(f"Failed to execute {cmd}: {exc}") from exc
    return proc


def poll_local_fabric_status(
    io_fabric_bin: str,
    timeout_s: float,
) -> tuple[FabricPeerTotals | None, str | None]:
    cmd = [io_fabric_bin, "status", "--json"]
    try:
        proc = _run_checked_cmd(cmd, timeout_s)
    except RuntimeError as exc:
        return None, str(exc)
    if proc.returncode != 0:
        stderr = proc.stderr.strip() or proc.stdout.strip() or "(empty stderr)"
        return None, f"{' '.join(cmd)} exited {proc.returncode}: {stderr}"
    if not proc.stdout.strip():
        return None, f"{' '.join(cmd)} exited 0 with empty stdout"
    return parse_fabric_status(proc.stdout), None


def _ssh_run(mac_host: str, remote_cmd: str, timeout_s: float) -> subprocess.CompletedProcess[str]:
    connect_timeout = max(1, int(round(timeout_s)))
    full_cmd = f"export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH; {remote_cmd}"
    cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={connect_timeout}",
        mac_host,
        full_cmd,
    ]
    return _run_checked_cmd(cmd, timeout_s=timeout_s + 1.0)


def poll_remote_mac_ps(
    mac_host: str,
    targets: tuple[str, ...],
    timeout_s: float,
) -> dict[str, dict[str, float | int | None]]:
    proc = _ssh_run(mac_host, "ps -axo pid=,pcpu=,rss=,comm=", timeout_s=timeout_s)
    if proc.returncode != 0:
        stderr = proc.stderr.strip() or proc.stdout.strip() or "(empty stderr)"
        raise RuntimeError(
            f"Remote macOS ps on {mac_host!r} exited {proc.returncode}: {stderr}"
        )
    if not proc.stdout.strip():
        raise RuntimeError(f"Remote macOS ps on {mac_host!r} returned empty output")
    return parse_macos_ps(proc.stdout, targets)


def poll_remote_mac_fabric_status(
    mac_host: str,
    mac_io_fabric_bin: str,
    timeout_s: float,
) -> tuple[FabricPeerTotals | None, str | None]:
    remote_cmd = f"{shlex.quote(mac_io_fabric_bin)} status --json"
    try:
        proc = _ssh_run(mac_host, remote_cmd, timeout_s=timeout_s)
    except RuntimeError as exc:
        return None, str(exc)
    if proc.returncode != 0:
        stderr = proc.stderr.strip() or proc.stdout.strip() or "(empty stderr)"
        return None, f"ssh {mac_host} {remote_cmd} exited {proc.returncode}: {stderr}"
    if not proc.stdout.strip():
        return None, f"ssh {mac_host} {remote_cmd} exited 0 with empty stdout"
    return parse_fabric_status(proc.stdout), None


def _summarize_process_series(
    targets: tuple[str, ...],
    series: list[dict[str, dict[str, float | int | None]]],
) -> dict[str, ProcessSummary]:
    total = len(series)
    out: dict[str, ProcessSummary] = {}
    for target in targets:
        cpu_vals: list[float] = []
        rss_vals: list[float] = []
        wake_vals: list[float] = []
        present = 0
        max_pids = 0
        for row in series:
            entry = row.get(target)
            if not entry:
                continue
            pids = int(entry.get("pid_count") or 0)
            if pids > 0:
                present += 1
                max_pids = max(max_pids, pids)
            if entry.get("cpu_pct") is not None:
                cpu_vals.append(float(entry["cpu_pct"]))
            if entry.get("rss_mib") is not None:
                rss_vals.append(float(entry["rss_mib"]))
            if entry.get("wakeups_per_s") is not None:
                wake_vals.append(float(entry["wakeups_per_s"]))
        out[target] = ProcessSummary(
            present_samples=present,
            total_samples=total,
            max_pids=max_pids,
            cpu_mean_pct=_safe_mean(cpu_vals),
            cpu_peak_pct=_safe_max(cpu_vals),
            rss_mean_mib=_safe_mean(rss_vals),
            rss_peak_mib=_safe_max(rss_vals),
            wakeups_mean_per_s=_safe_mean(wake_vals),
            wakeups_peak_per_s=_safe_max(wake_vals),
        )
    return out


def run_live_eval(args: argparse.Namespace) -> dict[str, Any]:
    targets = tuple(args.processes)
    clk_tck = os.sysconf("SC_CLK_TCK")
    thresholds = BudgetThresholds(
        idle_cpu_pct=args.warn_idle_cpu_pct,
        idle_tx_pkt_s=args.warn_idle_tx_pkt_s,
        rss_mib=args.warn_rss_mib,
        wakeups_per_s=args.warn_wakeups_s,
    )

    logger.info(
        "Starting live resource budget eval: state={}, duration={}s, interval={}s, local_only={}",
        args.state,
        args.seconds,
        args.interval_s,
        args.local_only,
    )

    linux_prev_mono = time.monotonic()
    linux_prev_pids = read_linux_proc_snapshot(targets)
    linux_prev_fab, linux_fab_err = poll_local_fabric_status(
        args.local_io_fabric_bin, args.timeout_s
    )
    if linux_fab_err:
        logger.warning("Local io-fabric status unavailable: {}", linux_fab_err)

    mac_available = not args.local_only
    mac_error: str | None = None
    mac_prev_fab: FabricPeerTotals | None = None
    mac_fab_err: str | None = None
    mac_prev_mono: float | None = None
    mac_series: list[dict[str, dict[str, float | int | None]]] = []
    mac_fab_snaps: list[FabricPeerTotals] = []
    mac_fab_deltas: list[FabricDelta] = []

    if mac_available:
        mac_prev_mono = time.monotonic()
        mac_first = poll_remote_mac_ps(args.mac_host, targets, args.timeout_s)
        mac_series.append(mac_first)
        mac_prev_fab, mac_fab_err = poll_remote_mac_fabric_status(
            args.mac_host, args.mac_io_fabric_bin, args.timeout_s
        )
        if mac_fab_err:
            logger.warning("Remote Mac io-fabric status unavailable: {}", mac_fab_err)
        if mac_prev_fab is not None:
            mac_fab_snaps.append(mac_prev_fab)

    linux_series: list[dict[str, dict[str, float | int | None]]] = []
    linux_fab_snaps: list[FabricPeerTotals] = (
        [linux_prev_fab] if linux_prev_fab is not None else []
    )
    linux_fab_deltas: list[FabricDelta] = []
    raw_samples: list[dict[str, Any]] = []

    num_intervals = max(1, int(round(args.seconds / args.interval_s)))
    start_mono = time.monotonic()

    for idx in range(1, num_intervals + 1):
        target_t = start_mono + idx * args.interval_s
        sleep_s = target_t - time.monotonic()
        if sleep_s > 0:
            time.sleep(sleep_s)

        now_mono = time.monotonic()
        dt_linux = now_mono - linux_prev_mono
        curr_pids = read_linux_proc_snapshot(targets)
        linux_row = compute_linux_process_deltas(
            linux_prev_pids, curr_pids, dt_linux, clk_tck, targets
        )
        linux_series.append(linux_row)
        linux_prev_pids = curr_pids
        linux_prev_mono = now_mono

        curr_linux_fab, l_err = poll_local_fabric_status(
            args.local_io_fabric_bin, args.timeout_s
        )
        if l_err:
            linux_fab_err = l_err
        if curr_linux_fab is not None:
            if linux_prev_fab is not None:
                d = compute_fabric_delta(linux_prev_fab, curr_linux_fab, dt_linux)
                if d.counter_reset:
                    logger.warning("Local io-fabric counter reset detected at sample {}", idx)
                linux_fab_deltas.append(d)
            linux_fab_snaps.append(curr_linux_fab)
            linux_prev_fab = curr_linux_fab

        sample_record: dict[str, Any] = {
            "index": idx,
            "elapsed_s": round(now_mono - start_mono, 3),
            "dt_s": round(dt_linux, 3),
            "linux": linux_row,
        }

        if mac_available and mac_prev_mono is not None:
            mac_now = time.monotonic()
            dt_mac = mac_now - mac_prev_mono
            mac_row = poll_remote_mac_ps(args.mac_host, targets, args.timeout_s)
            mac_series.append(mac_row)
            mac_prev_mono = mac_now
            sample_record["mac"] = mac_row

            curr_mac_fab, m_err = poll_remote_mac_fabric_status(
                args.mac_host, args.mac_io_fabric_bin, args.timeout_s
            )
            if m_err:
                mac_fab_err = m_err
            if curr_mac_fab is not None:
                if mac_prev_fab is not None:
                    d_m = compute_fabric_delta(mac_prev_fab, curr_mac_fab, dt_mac)
                    if d_m.counter_reset:
                        logger.warning(
                            "Remote Mac io-fabric counter reset detected at sample {}", idx
                        )
                    mac_fab_deltas.append(d_m)
                mac_fab_snaps.append(curr_mac_fab)
                mac_prev_fab = curr_mac_fab

        raw_samples.append(sample_record)

    elapsed_total = time.monotonic() - start_mono
    linux_host = HostSummary(
        host="linux",
        available=True,
        error=None,
        processes=_summarize_process_series(targets, linux_series),
        fabric=aggregate_fabric_summary(linux_fab_snaps, linux_fab_deltas, linux_fab_err),
    )
    hosts: dict[str, HostSummary] = {"linux": linux_host}

    if mac_available:
        hosts["mac"] = HostSummary(
            host=f"mac ({args.mac_host})",
            available=True,
            error=mac_error,
            processes=_summarize_process_series(targets, mac_series),
            fabric=aggregate_fabric_summary(mac_fab_snaps, mac_fab_deltas, mac_fab_err),
        )
    else:
        hosts["mac"] = HostSummary(
            host="mac",
            available=False,
            error="skipped (--local-only)",
            processes={},
            fabric=FabricSummary(available=False, error="skipped (--local-only)"),
        )

    warnings = evaluate_advisory_warnings(
        args.state, hosts, thresholds, assume_dtx=args.assume_dtx
    )
    for w in warnings:
        logger.warning(w)

    report = {
        "schema_version": SCHEMA_VERSION,
        "mode": "live",
        "state": args.state,
        "timestamp_utc": _utc_now_iso(),
        "duration_s": round(elapsed_total, 3),
        "interval_s": args.interval_s,
        "sample_count": len(linux_series),
        "tracked_processes": list(targets),
        "budgets": asdict(thresholds),
        "hosts": {k: asdict(v) for k, v in hosts.items()},
        "warnings": warnings,
        "samples": raw_samples,
    }
    return report


def _fmt_num(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}"


def _fmt_delta(base: float | None, curr: float | None, unit: str, digits: int = 1) -> str:
    if base is None or curr is None:
        return ""
    d = curr - base
    sign = "+" if d >= 0 else ""
    return f" ({sign}{d:.{digits}f}{unit})"


def _setup_axes(ax: plt.Axes, title: str, ylabel: str | None = None, xlabel: str | None = None) -> None:
    ax.set_facecolor(COL_BG)
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color=COL_INK, pad=10)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=COL_MUTED)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=COL_MUTED)
    ax.tick_params(colors=COL_INK, labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D4D4D8")
    ax.spines["bottom"].set_color("#D4D4D8")
    ax.grid(axis="y", color=COL_GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def _render_warning_footer(fig: plt.Figure, warnings: list[str]) -> None:
    if not warnings:
        return
    wrapped_lines: list[str] = []
    for w in warnings[:6]:
        wrapped_lines.extend(textwrap.wrap(w, width=125) or [w])
    if len(warnings) > 6:
        wrapped_lines.append(f"... and {len(warnings) - 6} more advisory warning(s)")
    body = "Advisory budget notes (non-fatal):\n" + "\n".join(wrapped_lines)
    fig.text(
        0.055,
        0.015,
        body,
        ha="left",
        va="bottom",
        fontsize=8.0,
        color=COL_WARN,
        bbox=dict(
            boxstyle="round,pad=0.45",
            facecolor=COL_WARN_BG,
            edgecolor=COL_WARN_BORDER,
            linewidth=0.9,
        ),
    )


def render_single_report(report: dict[str, Any], out_png: Path) -> None:
    """Render a crisp 4-panel 2x2 editorial PNG for one snapshot run."""
    state = report["state"]
    targets: list[str] = report["tracked_processes"]
    hosts: dict[str, Any] = report["hosts"]
    budgets: dict[str, Any] = report["budgets"]
    warnings: list[str] = report.get("warnings", [])

    active_host_keys = [k for k in ("linux", "mac") if hosts.get(k, {}).get("available")]
    host_colors = {"linux": COL_LINUX, "mac": COL_MAC}
    host_labels = {"linux": "Linux", "mac": "Mac"}

    fig = plt.figure(figsize=(13.6, 9.9 if warnings else 8.8), facecolor=COL_BG)
    bottom_margin = 0.175 if warnings else 0.09
    gs = gridspec.GridSpec(
        2, 2, figure=fig, left=0.07, right=0.94, top=0.86, bottom=bottom_margin, wspace=0.28, hspace=0.40
    )

    host_str = ", ".join(host_labels[k] for k in active_host_keys) or "none"
    fig.suptitle(
        f"Resource, Wakeup & Packet Budget — {state}",
        x=0.07,
        y=0.96,
        ha="left",
        fontsize=14.5,
        fontweight="bold",
        color=COL_INK,
    )
    fig.text(
        0.07,
        0.922,
        (
            f"Mode: {report['mode']}   |   Hosts: {host_str}   |   "
            f"Window: {report['duration_s']:.1f} s ({report['sample_count']} samples, "
            f"{report['interval_s']:.1f} s step)   |   Warnings: {len(warnings)}"
        ),
        ha="left",
        fontsize=9.2,
        color=COL_MUTED,
    )

    # Panel 1: Mean & Peak CPU % by process & host.
    ax_cpu = fig.add_subplot(gs[0, 0])
    _setup_axes(ax_cpu, "CPU % by Process & Host (bar = mean, diamond = peak)", ylabel="% of one core")
    x = np.arange(len(targets), dtype=np.float64)
    n_h = max(1, len(active_host_keys))
    bar_w = min(0.36, 0.74 / n_h)
    cpu_max = 1.0
    for i, hk in enumerate(active_host_keys):
        offset = (i - (n_h - 1) / 2.0) * (bar_w + 0.03)
        means = []
        peaks = []
        for p in targets:
            pinfo = hosts[hk]["processes"].get(p, {})
            means.append(pinfo.get("cpu_mean_pct") or 0.0)
            peaks.append(pinfo.get("cpu_peak_pct") or 0.0)
        bars = ax_cpu.bar(
            x + offset, means, width=bar_w, color=host_colors[hk], label=host_labels[hk], zorder=3
        )
        for bx, m_val, pk_val, p in zip(x + offset, means, peaks, targets):
            pinfo = hosts[hk]["processes"].get(p, {})
            if pinfo.get("cpu_mean_pct") is None:
                continue
            cpu_max = max(cpu_max, m_val, pk_val)
            ax_cpu.plot([bx, bx], [m_val, pk_val], color=COL_INK, linewidth=1.0, zorder=4)
            ax_cpu.scatter([bx], [pk_val], marker="D", s=20, color=COL_INK, zorder=5)
            ax_cpu.text(
                bx, pk_val + 0.03 * max(cpu_max, 1.0), f"{m_val:.1f}%",
                ha="center", va="bottom", fontsize=7.0, color=COL_INK, zorder=6,
                bbox=dict(facecolor=COL_BG, edgecolor="none", pad=0.5, alpha=0.92),
            )
        _ = bars

    if state == "idle":
        idle_cpu_lim = float(budgets["idle_cpu_pct"])
        cpu_max = max(cpu_max, idle_cpu_lim * 1.15)
        ax_cpu.axhline(
            idle_cpu_lim, color=COL_WARN, linestyle="--", linewidth=1.1, zorder=2,
            label=f"Idle io-fabric budget ({idle_cpu_lim:.1f}%)",
        )
    ax_cpu.set_ylim(0, cpu_max * 1.32)
    ax_cpu.set_xticks(x)
    ax_cpu.set_xticklabels([t.replace("-", "\n", 1) if len(t) > 12 else t for t in targets], fontsize=7.8)
    ax_cpu.legend(loc="upper right", frameon=False, fontsize=7.8)

    # Panel 2: RSS Memory (MiB) by process & host.
    ax_rss = fig.add_subplot(gs[0, 1])
    _setup_axes(ax_rss, "RSS Memory by Process & Host (bar = mean, diamond = peak)", ylabel="MiB")
    rss_max = 10.0
    rss_lim = float(budgets["rss_mib"])
    for i, hk in enumerate(active_host_keys):
        offset = (i - (n_h - 1) / 2.0) * (bar_w + 0.03)
        means = []
        peaks = []
        for p in targets:
            pinfo = hosts[hk]["processes"].get(p, {})
            means.append(pinfo.get("rss_mean_mib") or 0.0)
            peaks.append(pinfo.get("rss_peak_mib") or 0.0)
        ax_rss.bar(
            x + offset, means, width=bar_w, color=host_colors[hk], label=host_labels[hk], zorder=3
        )
        for bx, m_val, pk_val, p in zip(x + offset, means, peaks, targets):
            pinfo = hosts[hk]["processes"].get(p, {})
            if pinfo.get("rss_mean_mib") is None:
                continue
            rss_max = max(rss_max, m_val, pk_val)
            ax_rss.plot([bx, bx], [m_val, pk_val], color=COL_INK, linewidth=1.0, zorder=4)
            ax_rss.scatter([bx], [pk_val], marker="D", s=20, color=COL_INK, zorder=5)
            ax_rss.text(
                bx, pk_val + 0.03 * max(rss_max, rss_lim), f"{m_val:.0f}",
                ha="center", va="bottom", fontsize=7.0, color=COL_INK, zorder=6,
                bbox=dict(facecolor=COL_BG, edgecolor="none", pad=0.5, alpha=0.92),
            )
    rss_max = max(rss_max, rss_lim * 1.1)
    ax_rss.axhline(
        rss_lim, color=COL_WARN, linestyle="--", linewidth=1.1, zorder=2,
        label=f"RSS budget ({rss_lim:.0f} MiB)",
    )
    ax_rss.set_ylim(0, rss_max * 1.28)
    ax_rss.set_xticks(x)
    ax_rss.set_xticklabels([t.replace("-", "\n", 1) if len(t) > 12 else t for t in targets], fontsize=7.8)
    ax_rss.legend(loc="upper right", frameon=False, fontsize=7.8)

    # Panel 3: Linux wakeups/sec (voluntary + nonvoluntary ctxt_switches/s).
    ax_wk = fig.add_subplot(gs[1, 0])
    _setup_axes(ax_wk, "Linux Wakeups / sec (ctxt_switches/s)", ylabel="switches / s")
    linux_procs = hosts.get("linux", {}).get("processes", {})
    wk_means = [linux_procs.get(p, {}).get("wakeups_mean_per_s") for p in targets]
    wk_peaks = [linux_procs.get(p, {}).get("wakeups_peak_per_s") for p in targets]
    wk_vals = [v for v in wk_means if v is not None] + [v for v in wk_peaks if v is not None]
    if wk_vals:
        wk_max = max(wk_vals + [10.0])
        heights = [v if v is not None else 0.0 for v in wk_means]
        ax_wk.bar(x, heights, width=0.52, color=COL_LINUX, zorder=3, label="Mean (peak = diamond)")
        for bx, m_val, pk_val in zip(x, wk_means, wk_peaks):
            if m_val is None or pk_val is None:
                continue
            ax_wk.plot([bx, bx], [m_val, pk_val], color=COL_INK, linewidth=1.0, zorder=4)
            ax_wk.scatter([bx], [pk_val], marker="D", s=22, color=COL_INK, zorder=5)
            ax_wk.text(
                bx, pk_val + 0.03 * wk_max, f"{m_val:.0f}/s",
                ha="center", va="bottom", fontsize=7.2, color=COL_INK, zorder=6,
                bbox=dict(facecolor=COL_BG, edgecolor="none", pad=0.5, alpha=0.92),
            )
        if budgets.get("wakeups_per_s") is not None:
            wlim = float(budgets["wakeups_per_s"])
            wk_max = max(wk_max, wlim * 1.15)
            ax_wk.axhline(wlim, color=COL_WARN, linestyle="--", linewidth=1.1, label=f"Budget ({wlim:.0f}/s)")
        ax_wk.set_ylim(0, wk_max * 1.30)
        ax_wk.legend(loc="upper right", frameon=False, fontsize=7.8)
    else:
        ax_wk.text(0.5, 0.5, "No Linux wakeup counters collected", ha="center", va="center", color=COL_MUTED, transform=ax_wk.transAxes)
    ax_wk.set_xticks(x)
    ax_wk.set_xticklabels([t.replace("-", "\n", 1) if len(t) > 12 else t for t in targets], fontsize=7.8)
    ax_wk.text(
        0.01, -0.20, "Source: /proc/<pid>/status voluntary + nonvoluntary (macOS ps omits this counter)",
        transform=ax_wk.transAxes, fontsize=7.0, color=COL_MUTED,
    )

    # Panel 4: io-fabric audio packet rate (tx/rx pkt/s) & DTX suppression %.
    ax_pkt = fig.add_subplot(gs[1, 1])
    _setup_axes(ax_pkt, "io-fabric Audio Packet Rate & DTX Suppression", ylabel="packets / s")
    fab_hosts = [hk for hk in active_host_keys if hosts[hk]["fabric"]["available"]]
    if fab_hosts:
        fx = np.arange(len(fab_hosts), dtype=np.float64)
        bw = 0.24
        tx_rates = [hosts[hk]["fabric"]["tx_pkt_per_s"] or 0.0 for hk in fab_hosts]
        rx_rates = [hosts[hk]["fabric"]["rx_pkt_per_s"] or 0.0 for hk in fab_hosts]
        dtx_pcts = [hosts[hk]["fabric"]["dtx_suppression_pct"] or 0.0 for hk in fab_hosts]

        ax_pkt.bar(fx - bw, tx_rates, width=bw, color=COL_TX, label="TX pkt/s", zorder=3)
        ax_pkt.bar(fx, rx_rates, width=bw, color=COL_RX, label="RX pkt/s", zorder=3)
        pkt_max = max(tx_rates + rx_rates + [5.0])
        if state == "idle":
            tx_lim = float(budgets["idle_tx_pkt_s"])
            pkt_max = max(pkt_max, tx_lim * 1.15)
            ax_pkt.axhline(
                tx_lim, color=COL_WARN, linestyle="--", linewidth=1.1, zorder=2,
                label=f"Idle TX budget ({tx_lim:.0f} pkt/s)",
            )
        ax_pkt.set_ylim(0, pkt_max * 1.38)

        ax_dtx = ax_pkt.twinx()
        ax_dtx.bar(fx + bw, dtx_pcts, width=bw, color=COL_DTX, alpha=0.88, label="DTX suppressed %", zorder=3)
        ax_dtx.set_ylim(0, 118)
        ax_dtx.set_ylabel("DTX suppression (%)", fontsize=8.8, color=COL_DTX)
        ax_dtx.tick_params(axis="y", colors=COL_DTX, labelsize=8.2)
        ax_dtx.spines["top"].set_visible(False)
        ax_dtx.spines["left"].set_visible(False)
        ax_dtx.spines["right"].set_color("#FDBA74")

        for i, hk in enumerate(fab_hosts):
            fab = hosts[hk]["fabric"]
            ax_pkt.text(
                fx[i] - bw, tx_rates[i] + 0.03 * pkt_max, f"{tx_rates[i]:.1f}",
                ha="center", va="bottom", fontsize=7.4, color=COL_TX, zorder=6,
                bbox=dict(facecolor=COL_BG, edgecolor="none", pad=0.5, alpha=0.92),
            )
            ax_pkt.text(
                fx[i], rx_rates[i] + 0.03 * pkt_max, f"{rx_rates[i]:.1f}",
                ha="center", va="bottom", fontsize=7.4, color=COL_RX, zorder=6,
                bbox=dict(facecolor=COL_BG, edgecolor="none", pad=0.5, alpha=0.92),
            )
            ax_dtx.text(
                fx[i] + bw, dtx_pcts[i] + 2.5, f"{dtx_pcts[i]:.0f}%",
                ha="center", va="bottom", fontsize=7.4, color=COL_DTX, zorder=6,
                bbox=dict(facecolor=COL_BG, edgecolor="none", pad=0.5, alpha=0.92),
            )

        xlabels = []
        for hk in fab_hosts:
            fab = hosts[hk]["fabric"]
            rtt_str = f"rtt {_fmt_num(fab['rtt_mean_ms'], 1)}ms" if fab["rtt_mean_ms"] is not None else "no rtt"
            fec_str = "FEC" if fab["fec_enabled"] else "no FEC"
            xlabels.append(f"{host_labels[hk]}\n{fab['active_profile']} | {rtt_str} | {fec_str}")
        ax_pkt.set_xticks(fx)
        ax_pkt.set_xticklabels(xlabels, fontsize=7.8)

        h1, l1 = ax_pkt.get_legend_handles_labels()
        h2, l2 = ax_dtx.get_legend_handles_labels()
        ax_pkt.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=7.4, ncol=2)
    else:
        err_notes = [
            f"{host_labels[hk]}: {hosts[hk]['fabric'].get('error') or 'unavailable'}"
            for hk in active_host_keys
        ]
        msg = "io-fabric status --json unavailable\n" + "\n".join(textwrap.shorten(n, 58) for n in err_notes)
        ax_pkt.text(0.5, 0.5, msg, ha="center", va="center", fontsize=8.2, color=COL_MUTED, transform=ax_pkt.transAxes)
        ax_pkt.set_xticks([])

    _render_warning_footer(fig, warnings)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, facecolor=COL_BG)
    plt.close(fig)


def build_comparison(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact idle/baseline-to-active deltas across two or more snapshots."""
    if len(reports) < 2:
        raise ValueError("Comparison requires at least 2 snapshot reports")

    baseline = reports[0]
    base_state = baseline["state"]
    state_labels: list[str] = []
    seen_labels: dict[str, int] = {}
    for rep in reports:
        s = rep["state"]
        count = seen_labels.get(s, 0) + 1
        seen_labels[s] = count
        state_labels.append(s if count == 1 else f"{s}#{count}")

    all_processes: list[str] = []
    for rep in reports:
        for p in rep.get("tracked_processes", []):
            if p not in all_processes:
                all_processes.append(p)

    process_deltas: dict[str, dict[str, dict[str, Any]]] = {}
    for hk in ("linux", "mac"):
        if not any(rep["hosts"].get(hk, {}).get("available") for rep in reports):
            continue
        process_deltas[hk] = {}
        for proc in all_processes:
            base_p = baseline["hosts"].get(hk, {}).get("processes", {}).get(proc, {})
            entries: dict[str, Any] = {
                "baseline": {
                    "state": state_labels[0],
                    "cpu_mean_pct": base_p.get("cpu_mean_pct"),
                    "cpu_peak_pct": base_p.get("cpu_peak_pct"),
                    "rss_mean_mib": base_p.get("rss_mean_mib"),
                    "rss_peak_mib": base_p.get("rss_peak_mib"),
                    "wakeups_mean_per_s": base_p.get("wakeups_mean_per_s"),
                },
                "deltas": {},
            }
            for label, rep in zip(state_labels[1:], reports[1:]):
                cur_p = rep["hosts"].get(hk, {}).get("processes", {}).get(proc, {})

                def _diff(key: str) -> float | None:
                    bv = base_p.get(key)
                    cv = cur_p.get(key)
                    if bv is None or cv is None:
                        return None
                    return float(cv) - float(bv)

                entries["deltas"][label] = {
                    "cpu_mean_pct_delta": _diff("cpu_mean_pct"),
                    "cpu_peak_pct_delta": _diff("cpu_peak_pct"),
                    "rss_mean_mib_delta": _diff("rss_mean_mib"),
                    "rss_peak_mib_delta": _diff("rss_peak_mib"),
                    "wakeups_mean_per_s_delta": _diff("wakeups_mean_per_s"),
                }
            process_deltas[hk][proc] = entries

    fabric_deltas: dict[str, dict[str, Any]] = {}
    for hk in ("linux", "mac"):
        if not any(rep["hosts"].get(hk, {}).get("fabric", {}).get("available") for rep in reports):
            continue
        base_f = baseline["hosts"].get(hk, {}).get("fabric", {})
        f_entry: dict[str, Any] = {
            "baseline": {
                "state": state_labels[0],
                "tx_pkt_per_s": base_f.get("tx_pkt_per_s"),
                "rx_pkt_per_s": base_f.get("rx_pkt_per_s"),
                "dtx_suppression_pct": base_f.get("dtx_suppression_pct"),
                "rtt_mean_ms": base_f.get("rtt_mean_ms"),
            },
            "deltas": {},
        }
        for label, rep in zip(state_labels[1:], reports[1:]):
            cur_f = rep["hosts"].get(hk, {}).get("fabric", {})

            def _fdiff(key: str) -> float | None:
                bv = base_f.get(key)
                cv = cur_f.get(key)
                if bv is None or cv is None:
                    return None
                return float(cv) - float(bv)

            f_entry["deltas"][label] = {
                "tx_pkt_per_s_delta": _fdiff("tx_pkt_per_s"),
                "rx_pkt_per_s_delta": _fdiff("rx_pkt_per_s"),
                "dtx_suppression_pct_delta": _fdiff("dtx_suppression_pct"),
                "rtt_mean_ms_delta": _fdiff("rtt_mean_ms"),
            }
        fabric_deltas[hk] = f_entry

    combined_warnings: list[str] = []
    for label, rep in zip(state_labels, reports):
        for w in rep.get("warnings", []):
            combined_warnings.append(f"[{label}] {w}")

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "compare",
        "timestamp_utc": _utc_now_iso(),
        "baseline_state": state_labels[0],
        "states": state_labels,
        "tracked_processes": all_processes,
        "budgets": baseline.get("budgets", asdict(BudgetThresholds())),
        "snapshots": [
            {
                "label": label,
                "state": rep["state"],
                "duration_s": rep["duration_s"],
                "sample_count": rep["sample_count"],
                "hosts": rep["hosts"],
            }
            for label, rep in zip(state_labels, reports)
        ],
        "process_deltas": process_deltas,
        "fabric_deltas": fabric_deltas,
        "warnings": combined_warnings,
        "base_state_raw": base_state,
    }


def render_comparison_report(comparison: dict[str, Any], out_png: Path) -> None:
    """Render a crisp 4-panel horizontal-grouped comparison PNG with exact deltas."""
    labels: list[str] = comparison["states"]
    snapshots: list[dict[str, Any]] = comparison["snapshots"]
    budgets: dict[str, Any] = comparison.get("budgets", {})
    warnings: list[str] = comparison.get("warnings", [])
    n_s = len(labels)

    rows: list[tuple[str, str, str]] = []
    for hk in ("linux", "mac"):
        if any(s["hosts"].get(hk, {}).get("available") for s in snapshots):
            tag = "L" if hk == "linux" else "M"
            for proc in comparison["tracked_processes"]:
                if any(
                    s["hosts"].get(hk, {}).get("processes", {}).get(proc, {}).get("present_samples", 0) > 0
                    for s in snapshots
                ):
                    rows.append((hk, proc, f"{proc} ({tag})"))

    if not rows:
        rows = [("linux", p, f"{p} (L)") for p in comparison["tracked_processes"]]

    fig = plt.figure(figsize=(14.4, max(9.8, 6.5 + 0.42 * len(rows) + (1.0 if warnings else 0.0))), facecolor=COL_BG)
    bottom_margin = 0.175 if warnings else 0.075
    gs = gridspec.GridSpec(
        2, 2, figure=fig, left=0.14, right=0.95, top=0.85, bottom=bottom_margin, wspace=0.38, hspace=0.38
    )

    fig.suptitle(
        "Resource, Wakeup & Packet Budget Comparison — " + " vs ".join(labels),
        x=0.05,
        y=0.96,
        ha="left",
        fontsize=14.0,
        fontweight="bold",
        color=COL_INK,
    )
    fig.text(
        0.05,
        0.922,
        (
            f"Baseline: {comparison['baseline_state']}   |   "
            f"Rows show (L)=Linux, (M)=Mac   |   Values show exact metric (+delta vs baseline)   |   "
            f"Warnings: {len(warnings)}"
        ),
        ha="left",
        fontsize=9.0,
        color=COL_MUTED,
    )

    def _draw_hbar_panel(
        ax: plt.Axes,
        title: str,
        xlabel: str,
        row_list: list[tuple[str, str, str]],
        metric_key: str,
        unit: str,
        digits: int,
        budget_val: float | None = None,
        budget_label: str | None = None,
    ) -> None:
        _setup_axes(ax, title, xlabel=xlabel)
        ax.grid(axis="x", color=COL_GRID, linewidth=0.7, zorder=0)
        ax.grid(axis="y", visible=False)
        if not row_list:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", color=COL_MUTED, transform=ax.transAxes)
            return

        y = np.arange(len(row_list), dtype=np.float64)[::-1]
        bar_h = min(0.32, 0.78 / max(1, n_s))
        xmax = budget_val * 1.1 if budget_val else 1.0
        for si, snap in enumerate(snapshots):
            vals = []
            for hk, proc, _ in row_list:
                v = snap["hosts"].get(hk, {}).get("processes", {}).get(proc, {}).get(metric_key)
                vals.append(float(v) if v is not None else 0.0)
            xmax = max(xmax, max(vals, default=0.0))

        for si, (lbl, snap) in enumerate(zip(labels, snapshots)):
            color = STATE_COLORS[si % len(STATE_COLORS)]
            offset = ((n_s - 1) / 2.0 - si) * (bar_h + 0.02)
            for ri, (hk, proc, _) in enumerate(row_list):
                raw_v = snap["hosts"].get(hk, {}).get("processes", {}).get(proc, {}).get(metric_key)
                if raw_v is None:
                    continue
                val = float(raw_v)
                ax.barh(y[ri] + offset, val, height=bar_h, color=color, zorder=3)
                base_v = snapshots[0]["hosts"].get(hk, {}).get("processes", {}).get(proc, {}).get(metric_key)
                txt = f"{val:.{digits}f}{unit}"
                if si > 0 and base_v is not None:
                    txt += _fmt_delta(float(base_v), val, unit, digits)
                ax.text(
                    val + 0.018 * max(xmax, 1.0),
                    y[ri] + offset,
                    txt,
                    va="center",
                    ha="left",
                    fontsize=6.9,
                    color=COL_INK,
                    zorder=6,
                    bbox=dict(facecolor=COL_BG, edgecolor="none", pad=0.5, alpha=0.92),
                )

        if budget_val is not None and budget_label:
            ax.axvline(budget_val, color=COL_WARN, linestyle="--", linewidth=1.1, zorder=2)
            ax.text(
                budget_val,
                len(row_list) - 0.35,
                f" {budget_label}",
                color=COL_WARN,
                fontsize=7.0,
                va="bottom",
                ha="left",
            )
        ax.set_yticks(y)
        ax.set_yticklabels([r[2] for r in row_list], fontsize=7.8)
        ax.set_xlim(0, max(xmax, 1.0) * 1.48)
        ax.set_ylim(-0.6, len(row_list) - 0.2)

    ax_cpu = fig.add_subplot(gs[0, 0])
    _draw_hbar_panel(
        ax_cpu,
        "Mean CPU % (with delta vs baseline)",
        "% of one core",
        rows,
        "cpu_mean_pct",
        "%",
        1,
        budget_val=float(budgets.get("idle_cpu_pct", DEFAULT_WARN_IDLE_CPU_PCT)),
        budget_label=f"idle budget {budgets.get('idle_cpu_pct', DEFAULT_WARN_IDLE_CPU_PCT):.1f}%",
    )

    ax_rss = fig.add_subplot(gs[0, 1])
    _draw_hbar_panel(
        ax_rss,
        "Mean RSS Memory (MiB, with delta)",
        "MiB",
        rows,
        "rss_mean_mib",
        "",
        0,
        budget_val=float(budgets.get("rss_mib", DEFAULT_WARN_RSS_MIB)),
        budget_label=f"RSS budget {budgets.get('rss_mib', DEFAULT_WARN_RSS_MIB):.0f}",
    )

    ax_wk = fig.add_subplot(gs[1, 0])
    linux_rows = [r for r in rows if r[0] == "linux"]
    _draw_hbar_panel(
        ax_wk,
        "Linux Wakeups / sec (ctxt_switches/s)",
        "switches / s",
        linux_rows,
        "wakeups_mean_per_s",
        "",
        0,
        budget_val=float(budgets["wakeups_per_s"]) if budgets.get("wakeups_per_s") is not None else None,
        budget_label=f"budget {budgets['wakeups_per_s']:.0f}/s" if budgets.get("wakeups_per_s") is not None else None,
    )

    # Panel 4: io-fabric packet rate & DTX suppression % across hosts & states.
    ax_pkt = fig.add_subplot(gs[1, 1])
    _setup_axes(ax_pkt, "io-fabric TX / RX (pkt/s) & DTX %", ylabel="packets / s")
    fab_items: list[tuple[str, str, dict[str, Any]]] = []
    for hk in ("linux", "mac"):
        tag = "Linux" if hk == "linux" else "Mac"
        for lbl, snap in zip(labels, snapshots):
            fab = snap["hosts"].get(hk, {}).get("fabric", {})
            if fab.get("available"):
                fab_items.append((f"{tag}\n{lbl}", hk, fab))

    if fab_items:
        fx = np.arange(len(fab_items), dtype=np.float64)
        bw = 0.25
        txs = [item[2].get("tx_pkt_per_s") or 0.0 for item in fab_items]
        rxs = [item[2].get("rx_pkt_per_s") or 0.0 for item in fab_items]
        dtxs = [item[2].get("dtx_suppression_pct") or 0.0 for item in fab_items]
        pkt_max = max(txs + rxs + [float(budgets.get("idle_tx_pkt_s", DEFAULT_WARN_IDLE_TX_PKT_S)) * 1.15, 5.0])

        ax_pkt.bar(fx - bw, txs, width=bw, color=COL_TX, label="TX pkt/s", zorder=3)
        ax_pkt.bar(fx, rxs, width=bw, color=COL_RX, label="RX pkt/s", zorder=3)
        tx_lim = float(budgets.get("idle_tx_pkt_s", DEFAULT_WARN_IDLE_TX_PKT_S))
        ax_pkt.axhline(tx_lim, color=COL_WARN, linestyle="--", linewidth=1.1, label=f"Idle TX budget ({tx_lim:.0f})")
        ax_pkt.set_ylim(0, pkt_max * 1.38)

        ax_dtx = ax_pkt.twinx()
        ax_dtx.bar(fx + bw, dtxs, width=bw, color=COL_DTX, alpha=0.88, label="DTX %", zorder=3)
        ax_dtx.set_ylim(0, 120)
        ax_dtx.set_ylabel("DTX %", fontsize=8.5, color=COL_DTX)
        ax_dtx.tick_params(axis="y", colors=COL_DTX, labelsize=8.0)
        ax_dtx.spines["top"].set_visible(False)
        ax_dtx.spines["left"].set_visible(False)
        ax_dtx.spines["right"].set_color("#FDBA74")

        for i in range(len(fab_items)):
            ax_pkt.text(
                fx[i] - bw, txs[i] + 0.03 * pkt_max, f"{txs[i]:.1f}",
                ha="center", va="bottom", fontsize=7.0, color=COL_TX, zorder=6,
                bbox=dict(facecolor=COL_BG, edgecolor="none", pad=0.5, alpha=0.92),
            )
            ax_pkt.text(
                fx[i], rxs[i] + 0.03 * pkt_max, f"{rxs[i]:.1f}",
                ha="center", va="bottom", fontsize=7.0, color=COL_RX, zorder=6,
                bbox=dict(facecolor=COL_BG, edgecolor="none", pad=0.5, alpha=0.92),
            )
            ax_dtx.text(
                fx[i] + bw, dtxs[i] + 2.5, f"{dtxs[i]:.0f}%",
                ha="center", va="bottom", fontsize=7.0, color=COL_DTX, zorder=6,
                bbox=dict(facecolor=COL_BG, edgecolor="none", pad=0.5, alpha=0.92),
            )

        ax_pkt.set_xticks(fx)
        ax_pkt.set_xticklabels([item[0] for item in fab_items], fontsize=7.6)
        h1, l1 = ax_pkt.get_legend_handles_labels()
        h2, l2 = ax_dtx.get_legend_handles_labels()
        ax_pkt.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=7.1, ncol=2)
    else:
        ax_pkt.text(0.5, 0.5, "No io-fabric status data in snapshots", ha="center", va="center", color=COL_MUTED, transform=ax_pkt.transAxes)
        ax_pkt.set_xticks([])

    legend_handles = [
        Patch(facecolor=STATE_COLORS[i % len(STATE_COLORS)], label=lbl)
        for i, lbl in enumerate(labels)
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.95, 0.962),
        ncol=len(labels),
        frameon=False,
        fontsize=8.6,
    )

    _render_warning_footer(fig, warnings)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, facecolor=COL_BG)
    plt.close(fig)


def _assert_close(label: str, actual: float | None, expected: float, tol: float = 1e-6) -> None:
    if actual is None or abs(actual - expected) > tol:
        raise AssertionError(f"{label}: expected {expected}, got {actual}")


def run_self_test(out_dir: Path) -> dict[str, Any]:
    """Run deterministic parser/math/warning self-tests and render PNG + JSON reports."""
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = DEFAULT_PROCESSES

    # 1. Linux /proc/<pid>/stat parser resilience (spaces + nested parens in comm).
    stat_line = (
        "4242 (io-fabric (v2)) S 1 4242 4242 0 -1 4194304 "
        "100 0 0 0 120 30 0 0 20 0 4 0 555555 200000000 12000"
    )
    parsed_stat = parse_proc_stat(stat_line)
    assert parsed_stat.pid == 4242
    assert parsed_stat.comm == "io-fabric (v2)"
    assert parsed_stat.utime == 120 and parsed_stat.stime == 30
    assert parsed_stat.starttime == 555555

    # 2. Linux truncation matching (15-char comm vs cmdline argv0).
    assert match_linux_process_name("plugged-in-desk", "/usr/bin/plugged-in-desktop", targets) == "plugged-in-desktop"
    assert match_linux_process_name("plugged-in-desk", None, targets) == "plugged-in-desktop"
    assert match_linux_process_name("io-fabric", None, targets) == "io-fabric"
    assert match_linux_process_name("unrelated-app", None, targets) is None

    # 3. Linux /proc/<pid>/status parser + delta math (clk_tck=100, dt_s=2.0).
    st0 = parse_proc_status("Name:\tio-fabric\nVmRSS:\t  65536 kB\nvoluntary_ctxt_switches:\t1000\nnonvoluntary_ctxt_switches:\t50\n")
    st1 = parse_proc_status("Name:\tio-fabric\nVmRSS:\t  69632 kB\nvoluntary_ctxt_switches:\t1120\nnonvoluntary_ctxt_switches:\t70\n")
    assert abs(st0.rss_mib - 64.0) < 1e-9
    assert abs(st1.rss_mib - 68.0) < 1e-9

    p0 = {
        101: LinuxPidSnapshot(101, "io-fabric", ProcStatSample(101, "io-fabric", "S", 100, 20, 999), st0),
        202: LinuxPidSnapshot(202, "swd", ProcStatSample(202, "swd", "S", 500, 100, 888), st0),
    }
    p1 = {
        # io-fabric: +9 ticks over 2.0s @ 100 Hz => 4.5% CPU (exceeds 3.0% idle budget!)
        # wakeups: (1190 - 1050) / 2.0 => 70.0 /s
        101: LinuxPidSnapshot(101, "io-fabric", ProcStatSample(101, "io-fabric", "S", 106, 23, 999), st1),
        # swd: PID reused (starttime changed 888 -> 9999) => CPU & wakeups MUST be None
        202: LinuxPidSnapshot(202, "swd", ProcStatSample(202, "swd", "S", 900, 200, 9999), st1),
    }
    linux_delta = compute_linux_process_deltas(p0, p1, dt_s=2.0, clk_tck=100, targets=targets)
    _assert_close("linux io-fabric cpu_pct", linux_delta["io-fabric"]["cpu_pct"], 4.5)
    _assert_close("linux io-fabric rss_mib", linux_delta["io-fabric"]["rss_mib"], 68.0)
    _assert_close("linux io-fabric wakeups_per_s", linux_delta["io-fabric"]["wakeups_per_s"], 70.0)
    assert linux_delta["swd"]["cpu_pct"] is None, "PID reuse must skip CPU delta"
    assert linux_delta["swd"]["wakeups_per_s"] is None, "PID reuse must skip wakeup delta"

    # 4. macOS ps parser with spaces in path and multi-PID aggregation.
    mac_ps_fixture = "\n".join([
        "  301   1.4  49152 /Users/micheal/.local/bin/io-fabric",
        "  302   2.1  98304 /Applications/Somewhere Desktop.app/Contents/MacOS/somewhere-desktop",
        "  303   0.9  81920 /Applications/Somewhere Desktop.app/Contents/MacOS/somewhere-desktop",
        "  304   0.5 186368 /Applications/Plugged In.app/Contents/MacOS/plugged-in-desktop",
        "  999  12.0  40960 /usr/sbin/syslogd",
    ])
    mac_parsed = parse_macos_ps(mac_ps_fixture, targets)
    _assert_close("mac io-fabric cpu", mac_parsed["io-fabric"]["cpu_pct"], 1.4)
    _assert_close("mac io-fabric rss", mac_parsed["io-fabric"]["rss_mib"], 48.0)
    _assert_close("mac somewhere-desktop cpu sum", mac_parsed["somewhere-desktop"]["cpu_pct"], 3.0)
    _assert_close("mac somewhere-desktop rss sum", mac_parsed["somewhere-desktop"]["rss_mib"], 176.0)
    _assert_close("mac plugged-in-desktop rss", mac_parsed["plugged-in-desktop"]["rss_mib"], 182.0)
    assert mac_parsed["swd"]["pid_count"] == 0

    # 5. io-fabric status --json parser & DTX delta math.
    fab_json_0 = json.dumps({
        "protocol_version": 1,
        "local_fingerprint": "aa:bb",
        "listen_addr": "0.0.0.0:9000",
        "peers": [{
            "peer_id": "mac",
            "remote_addr": "192.168.1.2:9000",
            "state": "Connected",
            "rtt_ms": 4,
            "tx_packets": 1000,
            "rx_packets": 980,
            "dtx_suppressed_frames": 500,
            "active_profile": "LAN Opus",
            "fec_enabled": True,
        }],
    })
    fab_json_1 = json.dumps({
        "protocol_version": 1,
        "local_fingerprint": "aa:bb",
        "listen_addr": "0.0.0.0:9000",
        "peers": [{
            "peer_id": "mac",
            "remote_addr": "192.168.1.2:9000",
            "state": "Connected",
            "rtt_ms": 6,
            "tx_packets": 1010,
            "rx_packets": 992,
            "dtx_suppressed_frames": 590,
            "active_profile": "LAN Opus",
            "fec_enabled": True,
        }],
    })
    fab_json_reset = json.dumps({
        "protocol_version": 1,
        "local_fingerprint": "aa:bb",
        "listen_addr": "0.0.0.0:9000",
        "peers": [{
            "peer_id": "mac",
            "remote_addr": "192.168.1.2:9000",
            "state": "Connected",
            "rtt_ms": 5,
            "tx_packets": 4,
            "rx_packets": 3,
            "dtx_suppressed_frames": 0,
            "active_profile": "LAN Opus",
            "fec_enabled": True,
        }],
    })
    f0 = parse_fabric_status(fab_json_0)
    f1 = parse_fabric_status(fab_json_1)
    f_reset = parse_fabric_status(fab_json_reset)
    fd = compute_fabric_delta(f0, f1, dt_s=2.0)
    _assert_close("tx_pkt_per_s", fd.tx_pkt_per_s, 5.0)
    _assert_close("rx_pkt_per_s", fd.rx_pkt_per_s, 6.0)
    _assert_close("dtx_suppression_pct", fd.dtx_suppression_pct, 90.0)
    fd_reset = compute_fabric_delta(f1, f_reset, dt_s=2.0)
    assert fd_reset.counter_reset is True and fd_reset.tx_pkt_per_s is None

    # 6. Build synthetic Idle report that intentionally trips ALL 3 advisory budgets
    #    (idle io-fabric CPU > 3%, idle audio TX > 15 pkt/s with DTX active, RSS > 150 MiB).
    thresholds = BudgetThresholds()
    idle_hosts = {
        "linux": HostSummary(
            host="linux",
            available=True,
            error=None,
            processes={
                "io-fabric": ProcessSummary(10, 10, 1, 4.5, 5.8, 66.0, 68.0, 70.0, 92.0),
                "plugged-in-desktop": ProcessSummary(10, 10, 1, 0.8, 1.4, 142.0, 148.0, 38.0, 56.0),
                "plugged-in-agent": ProcessSummary(10, 10, 1, 0.3, 0.6, 28.0, 30.0, 19.0, 28.0),
                "somewhere-desktop": ProcessSummary(10, 10, 2, 1.1, 2.0, 118.0, 124.0, 44.0, 68.0),
                "swd": ProcessSummary(10, 10, 1, 0.4, 0.8, 42.0, 45.0, 24.0, 34.0),
            },
            fabric=FabricSummary(
                available=True, peer_count=1, active_profile="LAN Opus", fec_enabled=True,
                rtt_mean_ms=5.0, dtx_observed=True,
                tx_pkt_per_s=20.0, rx_pkt_per_s=6.0,
                dtx_suppressed_per_s=30.0, dtx_suppression_pct=60.0,
                total_tx_delta=200, total_rx_delta=60, total_dtx_suppressed_delta=300,
                counter_resets=0,
            ),
        ),
        "mac": HostSummary(
            host="mac (fixture)",
            available=True,
            error=None,
            processes={
                "io-fabric": ProcessSummary(10, 10, 1, 1.4, 2.1, 48.0, 50.0, None, None),
                "plugged-in-desktop": ProcessSummary(10, 10, 1, 0.9, 1.5, 174.0, 182.0, None, None),
                "plugged-in-agent": ProcessSummary(10, 10, 1, 0.2, 0.4, 24.0, 26.0, None, None),
                "somewhere-desktop": ProcessSummary(10, 10, 2, 2.6, 3.3, 134.0, 141.0, None, None),
                "swd": ProcessSummary(0, 10, 0, None, None, None, None, None, None),
            },
            fabric=FabricSummary(
                available=True, peer_count=1, active_profile="LAN Opus", fec_enabled=True,
                rtt_mean_ms=5.0, dtx_observed=True,
                tx_pkt_per_s=5.0, rx_pkt_per_s=19.8,
                dtx_suppressed_per_s=45.0, dtx_suppression_pct=90.0,
                total_tx_delta=50, total_rx_delta=198, total_dtx_suppressed_delta=450,
                counter_resets=0,
            ),
        ),
    }
    idle_warnings = evaluate_advisory_warnings("idle", idle_hosts, thresholds)
    assert any("io-fabric idle mean CPU" in w for w in idle_warnings), f"Missing CPU warning: {idle_warnings}"
    assert any("idle audio TX" in w for w in idle_warnings), f"Missing TX warning: {idle_warnings}"
    assert any("peak RSS" in w for w in idle_warnings), f"Missing RSS warning: {idle_warnings}"

    idle_report = {
        "schema_version": SCHEMA_VERSION,
        "mode": "self-test",
        "state": "idle",
        "timestamp_utc": _utc_now_iso(),
        "duration_s": 10.0,
        "interval_s": 1.0,
        "sample_count": 10,
        "tracked_processes": list(targets),
        "budgets": asdict(thresholds),
        "hosts": {k: asdict(v) for k, v in idle_hosts.items()},
        "warnings": idle_warnings,
        "self_test_checks": {
            "linux_io_fabric_cpu_pct": linux_delta["io-fabric"]["cpu_pct"],
            "linux_io_fabric_rss_mib": linux_delta["io-fabric"]["rss_mib"],
            "linux_io_fabric_wakeups_per_s": linux_delta["io-fabric"]["wakeups_per_s"],
            "pid_reuse_guarded": True,
            "mac_somewhere_desktop_cpu_pct": mac_parsed["somewhere-desktop"]["cpu_pct"],
            "mac_somewhere_desktop_rss_mib": mac_parsed["somewhere-desktop"]["rss_mib"],
            "fabric_tx_pkt_per_s": fd.tx_pkt_per_s,
            "fabric_rx_pkt_per_s": fd.rx_pkt_per_s,
            "fabric_dtx_suppression_pct": fd.dtx_suppression_pct,
            "counter_reset_guarded": fd_reset.counter_reset,
            "warning_count": len(idle_warnings),
        },
        "samples": [],
    }

    # 7. Synthetic Audio-Active report for comparison check.
    active_hosts = {
        "linux": HostSummary(
            host="linux",
            available=True,
            error=None,
            processes={
                "io-fabric": ProcessSummary(10, 10, 1, 7.8, 10.4, 74.0, 78.0, 215.0, 260.0),
                "plugged-in-desktop": ProcessSummary(10, 10, 1, 1.0, 1.6, 144.0, 149.0, 46.0, 62.0),
                "plugged-in-agent": ProcessSummary(10, 10, 1, 0.3, 0.6, 28.0, 30.0, 20.0, 29.0),
                "somewhere-desktop": ProcessSummary(10, 10, 2, 1.2, 2.2, 120.0, 126.0, 48.0, 71.0),
                "swd": ProcessSummary(10, 10, 1, 0.4, 0.9, 43.0, 46.0, 25.0, 35.0),
            },
            fabric=FabricSummary(
                available=True, peer_count=1, active_profile="LAN Opus", fec_enabled=True,
                rtt_mean_ms=5.2, dtx_observed=True,
                tx_pkt_per_s=48.0, rx_pkt_per_s=44.5,
                dtx_suppressed_per_s=2.0, dtx_suppression_pct=4.0,
                total_tx_delta=480, total_rx_delta=445, total_dtx_suppressed_delta=20,
                counter_resets=0,
            ),
        ),
        "mac": HostSummary(
            host="mac (fixture)",
            available=True,
            error=None,
            processes={
                "io-fabric": ProcessSummary(10, 10, 1, 5.1, 7.2, 56.0, 59.0, None, None),
                "plugged-in-desktop": ProcessSummary(10, 10, 1, 1.1, 1.8, 175.0, 183.0, None, None),
                "plugged-in-agent": ProcessSummary(10, 10, 1, 0.2, 0.4, 24.0, 26.0, None, None),
                "somewhere-desktop": ProcessSummary(10, 10, 2, 2.8, 3.6, 136.0, 143.0, None, None),
                "swd": ProcessSummary(0, 10, 0, None, None, None, None, None, None),
            },
            fabric=FabricSummary(
                available=True, peer_count=1, active_profile="LAN Opus", fec_enabled=True,
                rtt_mean_ms=5.2, dtx_observed=True,
                tx_pkt_per_s=44.5, rx_pkt_per_s=47.8,
                dtx_suppressed_per_s=5.5, dtx_suppression_pct=11.0,
                total_tx_delta=445, total_rx_delta=478, total_dtx_suppressed_delta=55,
                counter_resets=0,
            ),
        ),
    }
    active_warnings = evaluate_advisory_warnings("audio-active", active_hosts, thresholds)
    active_report = {
        "schema_version": SCHEMA_VERSION,
        "mode": "self-test",
        "state": "audio-active",
        "timestamp_utc": _utc_now_iso(),
        "duration_s": 10.0,
        "interval_s": 1.0,
        "sample_count": 10,
        "tracked_processes": list(targets),
        "budgets": asdict(thresholds),
        "hosts": {k: asdict(v) for k, v in active_hosts.items()},
        "warnings": active_warnings,
        "samples": [],
    }

    comparison = build_comparison([idle_report, active_report])
    _assert_close(
        "delta linux io-fabric cpu",
        comparison["process_deltas"]["linux"]["io-fabric"]["deltas"]["audio-active"]["cpu_mean_pct_delta"],
        3.3,
    )
    _assert_close(
        "delta linux io-fabric wakeups",
        comparison["process_deltas"]["linux"]["io-fabric"]["deltas"]["audio-active"]["wakeups_mean_per_s_delta"],
        145.0,
    )
    _assert_close(
        "delta linux tx_pkt_per_s",
        comparison["fabric_deltas"]["linux"]["deltas"]["audio-active"]["tx_pkt_per_s_delta"],
        28.0,
    )

    selftest_json = out_dir / "resource-budget-selftest.json"
    selftest_png = out_dir / "resource-budget-selftest.png"
    compare_json = out_dir / "resource-budget-selftest-compare.json"
    compare_png = out_dir / "resource-budget-selftest-compare.png"

    selftest_json.write_text(json.dumps(idle_report, indent=2) + "\n", encoding="utf-8")
    render_single_report(idle_report, selftest_png)
    compare_json.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    render_comparison_report(comparison, compare_png)

    logger.info(
        "Self-test passed: warnings={}, png={} ({} bytes), compare_png={} ({} bytes)",
        len(idle_warnings),
        selftest_png,
        selftest_png.stat().st_size,
        compare_png,
        compare_png.stat().st_size,
    )
    return {
        "selftest_json": str(selftest_json),
        "selftest_png": str(selftest_png),
        "compare_json": str(compare_json),
        "compare_png": str(compare_png),
        "checks": idle_report["self_test_checks"],
        "warnings": idle_warnings,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Idle vs Active Cross-Machine Resource, Wakeup & Packet Budget Eval"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true", help="Run live sampling on Linux (+ optional Mac)")
    mode.add_argument(
        "--compare",
        nargs="+",
        metavar="JSON",
        help="Compare two or more saved snapshot JSON files",
    )
    mode.add_argument("--self-test", action="store_true", help="Run deterministic parser/math self-test")

    parser.add_argument("--seconds", type=float, default=DEFAULT_SECONDS, help="Sampling duration in seconds (default: 10)")
    parser.add_argument("--interval-s", type=float, default=DEFAULT_INTERVAL_S, help="Sample interval in seconds (default: 1.0)")
    parser.add_argument("--state", choices=VALID_STATES, default="idle", help="Tag live run state (default: idle)")
    parser.add_argument("--mac-host", default=DEFAULT_MAC_HOST, help="SSH host alias for Mac (default: mac)")
    parser.add_argument("--local-only", action="store_true", help="Skip remote Mac SSH telemetry")
    parser.add_argument("--mac-io-fabric-bin", default=DEFAULT_MAC_IO_FABRIC_BIN, help="Remote Mac io-fabric path")
    parser.add_argument("--local-io-fabric-bin", default=DEFAULT_LOCAL_IO_FABRIC_BIN, help="Local io-fabric binary/path")
    parser.add_argument("--processes", nargs="+", default=list(DEFAULT_PROCESSES), help="Process names to track")
    parser.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S, help="Subprocess/SSH timeout in seconds (default: 5)")

    parser.add_argument("--warn-idle-cpu-pct", type=float, default=DEFAULT_WARN_IDLE_CPU_PCT, help="Advisory idle io-fabric CPU %% threshold")
    parser.add_argument("--warn-idle-tx-pkt-s", type=float, default=DEFAULT_WARN_IDLE_TX_PKT_S, help="Advisory idle audio TX pkt/s threshold (DTX active)")
    parser.add_argument("--warn-rss-mib", type=float, default=DEFAULT_WARN_RSS_MIB, help="Advisory peak RSS MiB threshold")
    parser.add_argument("--warn-wakeups-s", type=float, default=None, help="Optional advisory Linux wakeups/s threshold")
    parser.add_argument("--assume-dtx", action="store_true", help="Apply idle TX pkt/s advisory budget even if dtx_suppressed_frames is 0")

    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for JSON and PNG reports")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logger.remove()
    logger.add(sys.stderr, level="DEBUG" if args.verbose else "INFO")

    if args.seconds <= 0 or args.interval_s <= 0 or args.timeout_s <= 0:
        logger.error("--seconds, --interval-s, and --timeout-s must be positive")
        return 2

    if args.self_test:
        out_dir = args.out_dir or DEFAULT_SELFTEST_DIR
        summary = run_self_test(out_dir)
        print(json.dumps(summary, indent=2))
        return 0

    if args.compare is not None:
        if len(args.compare) < 2:
            logger.error("--compare requires at least 2 JSON files")
            return 2
        reports = []
        for path_str in args.compare:
            p = Path(path_str)
            reports.append(json.loads(p.read_text(encoding="utf-8")))
        comparison = build_comparison(reports)
        out_dir = args.out_dir or DEFAULT_LIVE_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        out_json = out_dir / "resource-budget-comparison.json"
        out_png = out_dir / "resource-budget-comparison.png"
        out_json.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
        render_comparison_report(comparison, out_png)
        logger.info("Wrote comparison JSON {} and PNG {}", out_json, out_png)
        return 0

    report = run_live_eval(args)
    out_dir = args.out_dir or DEFAULT_LIVE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"resource-budget-{args.state}.json"
    out_png = out_dir / f"resource-budget-{args.state}.png"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    render_single_report(report, out_png)
    logger.info("Wrote JSON {} and PNG {}", out_json, out_png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
