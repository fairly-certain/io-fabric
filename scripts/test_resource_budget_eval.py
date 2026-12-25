#!/usr/bin/env -S uv run --no-project --python 3.14 --with numpy --with matplotlib --with loguru --with pytest
"""Unit tests for resource_budget_eval.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT_PATH = Path(__file__).resolve().parent / "resource_budget_eval.py"
_SPEC = importlib.util.spec_from_file_location("resource_budget_eval", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
rbe = importlib.util.module_from_spec(_SPEC)
sys.modules["resource_budget_eval"] = rbe
_SPEC.loader.exec_module(rbe)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _make_stat_line(
    pid: int,
    comm: str,
    utime: int,
    stime: int,
    starttime: int = 1000,
    state: str = "S",
) -> str:
    # Build fields 3..22 (20 fields total after ')').
    fields = [state] + ["0"] * 10 + [str(utime), str(stime)] + ["0"] * 6 + [str(starttime)]
    return f"{pid} ({comm}) " + " ".join(fields) + " 123456 4096"


def test_parse_proc_stat_handles_spaces_and_nested_parens() -> None:
    sample = rbe.parse_proc_stat(_make_stat_line(4242, "io-fabric (worker 1)", 120, 30, 5555))
    assert sample.pid == 4242
    assert sample.comm == "io-fabric (worker 1)"
    assert sample.state == "S"
    assert sample.utime == 120
    assert sample.stime == 30
    assert sample.total_ticks == 150
    assert sample.starttime == 5555


@pytest.mark.parametrize(
    "bad_line",
    [
        "not a stat line",
        "abc (io-fabric) S 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20",
        "123 (io-fabric) S 1 2 3",
        "123 (io-fabric) S 0 0 0 0 0 0 0 0 0 0 nope 0 0 0 0 0 0 0 100",
    ],
)
def test_parse_proc_stat_rejects_malformed(bad_line: str) -> None:
    with pytest.raises(ValueError):
        rbe.parse_proc_stat(bad_line)


def test_parse_proc_status_variants() -> None:
    full = rbe.parse_proc_status(
        "Name:\tio-fabric\nVmRSS:\t  102400 kB\n"
        "voluntary_ctxt_switches:\t500\nnonvoluntary_ctxt_switches:\t25\n"
    )
    assert full.vm_rss_kib == 102400
    assert full.rss_mib == pytest.approx(100.0)
    assert full.total_ctxt_switches == 525

    minimal = rbe.parse_proc_status("Name:\t[kthreadd]\nState:\tS\n")
    assert minimal.vm_rss_kib == 0
    assert minimal.rss_mib == 0.0
    assert minimal.total_ctxt_switches is None


def test_match_linux_process_name_truncation_and_ambiguity() -> None:
    targets = rbe.DEFAULT_PROCESSES
    assert (
        rbe.match_linux_process_name("plugged-in-desk", "/opt/bin/plugged-in-desktop", targets)
        == "plugged-in-desktop"
    )
    assert rbe.match_linux_process_name("plugged-in-desk", None, targets) == "plugged-in-desktop"
    assert rbe.match_linux_process_name("somewhere-deskt", None, targets) == "somewhere-desktop"
    assert rbe.match_linux_process_name("io-fabric", None, targets) == "io-fabric"
    assert rbe.match_linux_process_name("bash", "/bin/bash", targets) is None

    # Ambiguous 15-char prefix without matching cmdline must not guess.
    ambig_targets = ("alpha-beta-gam-one", "alpha-beta-gam-two")
    assert rbe.match_linux_process_name("alpha-beta-gam-", None, ambig_targets) is None
    assert (
        rbe.match_linux_process_name(
            "alpha-beta-gam-", "/usr/bin/alpha-beta-gam-two", ambig_targets
        )
        == "alpha-beta-gam-two"
    )


def test_compute_linux_process_deltas_multi_pid_and_pid_reuse() -> None:
    targets = ("io-fabric", "swd")
    st0 = rbe.ProcStatusSample(vm_rss_kib=32768, voluntary_ctxt_switches=100, nonvoluntary_ctxt_switches=10)
    st1 = rbe.ProcStatusSample(vm_rss_kib=36864, voluntary_ctxt_switches=140, nonvoluntary_ctxt_switches=30)

    prev = {
        1: rbe.LinuxPidSnapshot(1, "io-fabric", rbe.ProcStatSample(1, "io-fabric", "S", 10, 5, 100), st0),
        2: rbe.LinuxPidSnapshot(2, "io-fabric", rbe.ProcStatSample(2, "io-fabric", "S", 20, 0, 200), st0),
        3: rbe.LinuxPidSnapshot(3, "swd", rbe.ProcStatSample(3, "swd", "S", 50, 50, 300), st0),
    }
    curr = {
        # pid 1: +6 ticks / 2s @ 100Hz = 3.0%, +60 ctxt / 2s = 30/s
        1: rbe.LinuxPidSnapshot(1, "io-fabric", rbe.ProcStatSample(1, "io-fabric", "S", 14, 7, 100), st1),
        # pid 2: +4 ticks / 2s @ 100Hz = 2.0%, +60 ctxt / 2s = 30/s
        2: rbe.LinuxPidSnapshot(2, "io-fabric", rbe.ProcStatSample(2, "io-fabric", "S", 23, 1, 200), st1),
        # pid 3: starttime changed => PID reuse => must ignore CPU and wakeups
        3: rbe.LinuxPidSnapshot(3, "swd", rbe.ProcStatSample(3, "swd", "S", 500, 500, 999), st1),
    }
    out = rbe.compute_linux_process_deltas(prev, curr, dt_s=2.0, clk_tck=100, targets=targets)
    assert out["io-fabric"]["pid_count"] == 2
    assert out["io-fabric"]["cpu_pct"] == pytest.approx(5.0)
    assert out["io-fabric"]["rss_mib"] == pytest.approx(72.0)
    assert out["io-fabric"]["wakeups_per_s"] == pytest.approx(60.0)
    assert out["swd"]["pid_count"] == 1
    assert out["swd"]["cpu_pct"] is None
    assert out["swd"]["wakeups_per_s"] is None
    assert out["swd"]["rss_mib"] == pytest.approx(36.0)


def test_parse_macos_ps_spaces_and_aggregation() -> None:
    ps_out = "\n".join(
        [
            "  101  1.5  32768 /Users/micheal/.local/bin/io-fabric",
            "  102  2.2  65536 /Applications/Somewhere Desktop.app/Contents/MacOS/somewhere-desktop",
            "  103  0.8  32768 /Applications/Somewhere Desktop.app/Contents/MacOS/somewhere-desktop",
            "  200  9.9  16384 /usr/sbin/mDNSResponder",
        ]
    )
    parsed = rbe.parse_macos_ps(ps_out, rbe.DEFAULT_PROCESSES)
    assert parsed["io-fabric"]["cpu_pct"] == pytest.approx(1.5)
    assert parsed["io-fabric"]["rss_mib"] == pytest.approx(32.0)
    assert parsed["io-fabric"]["wakeups_per_s"] is None
    assert parsed["somewhere-desktop"]["pid_count"] == 2
    assert parsed["somewhere-desktop"]["cpu_pct"] == pytest.approx(3.0)
    assert parsed["somewhere-desktop"]["rss_mib"] == pytest.approx(96.0)
    assert parsed["swd"]["pid_count"] == 0
    assert parsed["swd"]["cpu_pct"] is None


def test_parse_macos_ps_rejects_bad_lines() -> None:
    with pytest.raises(ValueError):
        rbe.parse_macos_ps("101 1.5\n", rbe.DEFAULT_PROCESSES)
    with pytest.raises(ValueError):
        rbe.parse_macos_ps("101 nope 100 /bin/io-fabric\n", rbe.DEFAULT_PROCESSES)


def test_parse_fabric_status_and_dtx_delta_math() -> None:
    p0 = rbe.parse_fabric_status(
        json.dumps(
            {
                "protocol_version": 1,
                "peers": [
                    {
                        "peer_id": "a",
                        "rtt_ms": 4,
                        "tx_packets": 100,
                        "rx_packets": 90,
                        "dtx_suppressed_frames": 200,
                        "active_profile": "LAN Opus",
                        "fec_enabled": True,
                    },
                    {
                        "peer_id": "b",
                        "rtt_ms": 8,
                        "tx_packets": 50,
                        "rx_packets": 60,
                        "dtx_suppressed_frames": 100,
                        "active_profile": "LAN PCM",
                        "fec_enabled": False,
                    },
                ],
            }
        )
    )
    assert p0.peer_count == 2
    assert p0.tx_packets == 150
    assert p0.rx_packets == 150
    assert p0.dtx_suppressed_frames == 300
    assert p0.rtt_mean_ms == pytest.approx(6.0)
    assert p0.active_profile == "LAN Opus, LAN PCM"
    assert p0.fec_enabled is True

    p1 = rbe.parse_fabric_status(
        json.dumps(
            {
                "protocol_version": 1,
                "peers": [
                    {
                        "peer_id": "a",
                        "rtt_ms": 6,
                        "tx_packets": 112,
                        "rx_packets": 106,
                        "dtx_suppressed_frames": 268,
                        "active_profile": "LAN Opus",
                        "fec_enabled": True,
                    },
                    {
                        "peer_id": "b",
                        "rtt_ms": 6,
                        "tx_packets": 58,
                        "rx_packets": 64,
                        "dtx_suppressed_frames": 112,
                        "active_profile": "LAN PCM",
                        "fec_enabled": False,
                    },
                ],
            }
        )
    )
    delta = rbe.compute_fabric_delta(p0, p1, dt_s=2.0)
    # tx delta = 20 (10/s), rx delta = 20 (10/s), dtx delta = 80 (40/s), total = 100 -> 80%
    assert delta.counter_reset is False
    assert delta.tx_pkt_per_s == pytest.approx(10.0)
    assert delta.rx_pkt_per_s == pytest.approx(10.0)
    assert delta.dtx_suppressed_per_s == pytest.approx(40.0)
    assert delta.dtx_suppression_pct == pytest.approx(80.0)

    # Empty peers list is valid.
    empty = rbe.parse_fabric_status('{"peers": []}')
    assert empty.peer_count == 0
    assert empty.active_profile == "none"

    # Reset handling.
    reset_delta = rbe.compute_fabric_delta(p1, empty, dt_s=1.0)
    assert reset_delta.counter_reset is True
    assert reset_delta.tx_pkt_per_s is None

    summary = rbe.aggregate_fabric_summary([p0, p1, empty], [delta, reset_delta])
    assert summary.available is True
    assert summary.counter_resets == 1
    assert summary.tx_pkt_per_s == pytest.approx(10.0)

    # Unavailable daemon never fakes zero pkt/s.
    unavail = rbe.aggregate_fabric_summary([], [], error="daemon offline")
    assert unavail.available is False
    assert unavail.tx_pkt_per_s is None
    assert unavail.error == "daemon offline"


def test_parse_fabric_status_rejects_malformed() -> None:
    with pytest.raises(ValueError):
        rbe.parse_fabric_status("{bad json")
    with pytest.raises(ValueError):
        rbe.parse_fabric_status('{"no_peers_key": true}')
    with pytest.raises(ValueError):
        rbe.parse_fabric_status('{"peers": [{"tx_packets": "10", "rx_packets": 1}]}')


def test_advisory_warnings_non_fatal_and_state_scoped() -> None:
    hosts = {
        "linux": rbe.HostSummary(
            host="linux",
            available=True,
            error=None,
            processes={
                "io-fabric": rbe.ProcessSummary(5, 5, 1, 3.8, 4.9, 160.0, 165.0, 250.0, 300.0),
            },
            fabric=rbe.FabricSummary(
                available=True,
                peer_count=1,
                active_profile="LAN Opus",
                fec_enabled=False,
                rtt_mean_ms=3.0,
                dtx_observed=True,
                tx_pkt_per_s=18.5,
                rx_pkt_per_s=2.0,
                dtx_suppression_pct=63.0,
            ),
        )
    }
    thresholds = rbe.BudgetThresholds(
        idle_cpu_pct=3.0, idle_tx_pkt_s=15.0, rss_mib=150.0, wakeups_per_s=200.0
    )
    idle_warnings = rbe.evaluate_advisory_warnings("idle", hosts, thresholds)
    assert len(idle_warnings) == 4

    # Active state must NOT trigger idle CPU or idle TX warnings.
    active_warnings = rbe.evaluate_advisory_warnings("audio-active", hosts, thresholds)
    assert not any("idle mean CPU" in w for w in active_warnings)
    assert not any("idle audio TX" in w for w in active_warnings)
    assert any("peak RSS" in w for w in active_warnings)
    assert any("mean wakeups" in w for w in active_warnings)


def test_advisory_idle_tx_requires_dtx_unless_assumed() -> None:
    hosts = {
        "linux": rbe.HostSummary(
            host="linux",
            available=True,
            error=None,
            processes={},
            fabric=rbe.FabricSummary(
                available=True,
                peer_count=1,
                dtx_observed=False,
                tx_pkt_per_s=50.0,
                rx_pkt_per_s=50.0,
                dtx_suppression_pct=0.0,
            ),
        )
    }
    assert rbe.evaluate_advisory_warnings("idle", hosts, rbe.BudgetThresholds()) == []
    assert len(rbe.evaluate_advisory_warnings("idle", hosts, rbe.BudgetThresholds(), assume_dtx=True)) == 1


def test_poll_local_and_remote_subprocess_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    data, err = rbe.poll_local_fabric_status("/nonexistent/io-fabric-missing-bin", 1.0)
    assert data is None and err is not None

    def _fake_fail(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=["ssh"], returncode=255, stdout="", stderr="Connection refused"
        )

    monkeypatch.setattr(subprocess, "run", _fake_fail)
    with pytest.raises(RuntimeError, match="Connection refused"):
        rbe.poll_remote_mac_ps("mac", rbe.DEFAULT_PROCESSES, 2.0)

    fab_data, fab_err = rbe.poll_remote_mac_fabric_status("mac", "/Users/micheal/.local/bin/io-fabric", 2.0)
    assert fab_data is None
    assert fab_err is not None and "Connection refused" in fab_err


def test_selftest_and_compare_cli_end_to_end(tmp_path: Path) -> None:
    st_dir = tmp_path / "selftest"
    assert rbe.main(["--self-test", "--out-dir", str(st_dir)]) == 0

    single_png = st_dir / "resource-budget-selftest.png"
    single_json = st_dir / "resource-budget-selftest.json"
    comp_png = st_dir / "resource-budget-selftest-compare.png"
    comp_json = st_dir / "resource-budget-selftest-compare.json"

    for png in (single_png, comp_png):
        assert png.exists()
        assert png.stat().st_size > 20_000
        assert png.read_bytes()[:8] == PNG_MAGIC

    rep = json.loads(single_json.read_text(encoding="utf-8"))
    assert len(rep["warnings"]) >= 3
    assert rep["self_test_checks"]["pid_reuse_guarded"] is True
    assert rep["self_test_checks"]["counter_reset_guarded"] is True

    # Build a 3rd synthetic snapshot and run --compare via CLI.
    screen_rep = json.loads(single_json.read_text(encoding="utf-8"))
    screen_rep["state"] = "screen-active"
    screen_rep["hosts"]["linux"]["processes"]["io-fabric"]["cpu_mean_pct"] = 9.2
    screen_rep["hosts"]["linux"]["fabric"]["tx_pkt_per_s"] = 49.0
    screen_json = tmp_path / "screen.json"
    screen_json.write_text(json.dumps(screen_rep), encoding="utf-8")

    cmp_dir = tmp_path / "compare"
    assert (
        rbe.main(["--compare", str(single_json), str(screen_json), "--out-dir", str(cmp_dir)])
        == 0
    )
    out_cmp_png = cmp_dir / "resource-budget-comparison.png"
    out_cmp_json = cmp_dir / "resource-budget-comparison.json"
    assert out_cmp_png.stat().st_size > 20_000
    assert out_cmp_png.read_bytes()[:8] == PNG_MAGIC
    cmp_data = json.loads(out_cmp_json.read_text(encoding="utf-8"))
    assert cmp_data["states"] == ["idle", "screen-active"]
    assert (
        cmp_data["process_deltas"]["linux"]["io-fabric"]["deltas"]["screen-active"][
            "cpu_mean_pct_delta"
        ]
        == pytest.approx(4.7)
    )
