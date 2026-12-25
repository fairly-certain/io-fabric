#!/usr/bin/env -S uv run --no-project --python 3.14 --with numpy --with scipy --with matplotlib --with loguru
"""Audio Crackle/Glitch Detector, DTX Wake, Ducking-Ramp & Impairment Matrix Eval.

Modes:
  --self-test           Synthesise clean vs impaired 6 s 48 kHz tracks with known
                        crackles, dropout, DTX wake clipping, smooth vs clicky
                        -6.0 dB ducking ramps; assert detection tolerances; and
                        render a 4-panel PNG + JSON report.
  --live                Play the deterministic multi-tone + DTX + ducking stimulus
                        via PipeWire `pw-play`, capture via `io-fabric capture-wav`,
                        optionally exercise live `io-fabric duck <peer> -60` (always
                        restored to 0 in `finally`), analyze impairments, and write
                        PNG + JSON reports.
  --impairment-matrix   Run `io-fabric bench --json` and parse its 3-way pipeline
                        matrix (legacy vs PLC vs FEC across jitter/loss scenarios)
                        into the JSON report and Panel 4 bar chart.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any
import wave

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from loguru import logger
import numpy as np
from scipy import signal as sp_signal

SAMPLE_RATE_HZ = 48_000
DEFAULT_DURATION_S = 6.0
DEFAULT_HP_CUTOFF_HZ = 4_500.0
DEFAULT_TONE_FREQS_HZ = (440.0, 1_000.0)
TONE_PEAK = 0.60
BURST_PEAK = 0.55
TONE_FADE_MS = 10.0

# Self-test injection ground truths
SELFTEST_CRACKLE_TIMES_S = (1.250, 2.800)
SELFTEST_DROPOUT_START_S = 3.600
SELFTEST_DROPOUT_DURATION_MS = 8.0
SELFTEST_DTX_CLIP_MS = 12.0
SELFTEST_DUCK_TARGET_DB = -6.0
SELFTEST_DUCK_RAMP_MS = 40.0

# Tolerances
SELFTEST_CRACKLE_TOL_MS = 3.0
SELFTEST_DROPOUT_TOL_MS = 5.0
SELFTEST_DTX_CLIP_TOL_MS = 2.0
SELFTEST_DUCK_TOL_DB = 0.5

# Detection defaults
HP_FILTER_ORDER = 4
MIN_DROPOUT_MS = 2.0
GLITCH_MERGE_GAP_MS = 5.0
GLITCH_REL_DB = 18.0
GLITCH_ABS_HP_MIN = 0.008
GLITCH_ABS_D2_MIN = 0.025
DROPOUT_REL_RMS = 0.05
DROPOUT_EDGE_GUARD_MS = 10.0
SEGMENT_EDGE_GUARD_MS = 15.0
DUCK_RMS_WIN_MS = 10.0
DUCK_RMS_HOP_MS = 2.0

# Colour palette (aligned with av-latency-eval.py: clean editorial on white)
COL_BG = "#FFFFFF"
COL_INK = "#18181B"
COL_MUTED = "#52525B"
COL_GRID = "#E4E4E7"
COL_LINUX = "#1D4ED8"
COL_DIGITAL = "#0F766E"
COL_ACOUSTIC = "#C2410C"
COL_REPORTED = "#64748B"
COL_RESIDUAL = "#B91C1C"
COL_AMBER = "#B45309"
COL_BAND_SOFT = "#FEE2E2"
COL_DTX_BAND = "#DBEAFE"


@dataclass(slots=True)
class StimulusLayout:
    """Exact segment boundaries (seconds) for the deterministic quality stimulus."""

    sample_rate_hz: int
    duration_s: float
    pre_silence_end_s: float
    tone_start_s: float
    tone_end_s: float
    dtx_silence_start_s: float
    dtx_burst_start_s: float
    dtx_burst_end_s: float
    duck_tone_start_s: float
    duck_start_s: float
    duck_hold_start_s: float
    duck_hold_end_s: float
    unduck_end_s: float
    duck_tone_end_s: float


@dataclass(slots=True)
class GlitchEvent:
    """Detected micro-crackle/click transient."""

    timestamp_s: float
    duration_ms: float
    peak_residual_db: float
    peak_hp_amp: float
    peak_d2_amp: float
    kind: str = "crackle"


@dataclass(slots=True)
class DropoutEvent:
    """Detected short-time unexpected silence inside an active tone."""

    start_s: float
    end_s: float
    duration_ms: float
    min_rms_dbfs: float


@dataclass(slots=True)
class ZipperClickEvent:
    """Detected zipper-click discontinuity during a duck/unduck transition."""

    transition: str
    timestamp_s: float
    peak_residual_db: float
    peak_hp_amp: float
    peak_d2_amp: float


@dataclass(slots=True)
class GlitchAnalysisResult:
    """Output of `analyze_glitches`."""

    sample_rate_hz: int
    hp_cutoff_hz: float
    segment_start_s: float
    segment_end_s: float
    hp_median_floor: float
    hp_threshold: float
    d2_median_floor: float
    d2_threshold: float
    glitches: list[GlitchEvent]
    dropouts: list[DropoutEvent]
    glitch_count: int
    dropout_count: int
    thdn_db: float
    thdn_pct: float
    snr_db: float
    fundamental_rms_dbfs: float


@dataclass(slots=True)
class DtxWakeResult:
    """Output of `analyze_dtx_wake`."""

    expected_onset_s: float
    detected_onset_s: float | None
    burst_detected: bool
    pre_silence_ms: float
    onset_lag_ms: float | None
    clipped_ms: float | None
    silence_floor_dbfs: float
    burst_rms_dbfs: float
    threshold_dbfs: float


@dataclass(slots=True)
class DuckingResult:
    """Output of `analyze_ducking_envelope`."""

    baseline_db: float
    ducked_db: float
    recovered_db: float
    achieved_duck_db: float
    unduck_return_delta_db: float
    duck_settle_ms: float | None
    unduck_settle_ms: float | None
    zipper_click_detected: bool
    zipper_clicks: list[ZipperClickEvent]
    envelope_times_s: list[float]
    envelope_rel_db: list[float]


def build_layout(
    duration_s: float = DEFAULT_DURATION_S,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> StimulusLayout:
    """Construct canonical stimulus segment timings for a given duration (>= 6.0 s)."""
    if duration_s < 6.0:
        raise ValueError(f"duration_s must be >= 6.0 s, got {duration_s}")
    tail_pad = duration_s - 6.0
    duck_tone_start_s = 5.050
    duck_tone_end_s = 5.950 + tail_pad
    # Place ducking window cleanly inside the trailing tone segment.
    duck_start_s = 5.300 if tail_pad < 0.5 else 5.050 + 0.500
    duck_hold_start_s = duck_start_s + 0.040
    duck_hold_end_s = duck_hold_start_s + (0.300 if tail_pad < 0.5 else min(1.000, (duck_tone_end_s - duck_hold_start_s) * 0.50))
    unduck_end_s = duck_hold_end_s + 0.040
    return StimulusLayout(
        sample_rate_hz=sample_rate_hz,
        duration_s=duration_s,
        pre_silence_end_s=0.300,
        tone_start_s=0.300,
        tone_end_s=4.000,
        dtx_silence_start_s=4.000,
        dtx_burst_start_s=4.650,
        dtx_burst_end_s=4.950,
        duck_tone_start_s=duck_tone_start_s,
        duck_start_s=duck_start_s,
        duck_hold_start_s=duck_hold_start_s,
        duck_hold_end_s=duck_hold_end_s,
        unduck_end_s=unduck_end_s,
        duck_tone_end_s=duck_tone_end_s,
    )


def _apply_hann_fades(sig: np.ndarray, sample_rate_hz: int, fade_ms: float) -> np.ndarray:
    out = sig.copy()
    fade_len = min(int(round(fade_ms * sample_rate_hz / 1_000.0)), len(out) // 2)
    if fade_len > 0:
        w = np.hanning(2 * fade_len)
        out[:fade_len] *= w[:fade_len]
        out[-fade_len:] *= w[fade_len:]
    return out


def make_dual_tone(
    duration_s: float,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    freqs_hz: tuple[float, float] = DEFAULT_TONE_FREQS_HZ,
    peak: float = TONE_PEAK,
    fade_ms: float = TONE_FADE_MS,
) -> np.ndarray:
    """Generate a Hann-faded continuous multi-tone (`440 Hz + 1000 Hz`)."""
    n_samples = int(round(duration_s * sample_rate_hz))
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate_hz)
    sig = np.sin(2.0 * np.pi * freqs_hz[0] * t) + np.sin(2.0 * np.pi * freqs_hz[1] * t)
    sig *= peak / max(float(np.max(np.abs(sig))), 1e-12)
    return _apply_hann_fades(sig, sample_rate_hz, fade_ms)


def make_speech_like_burst(
    duration_s: float,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    peak: float = BURST_PEAK,
) -> np.ndarray:
    """Generate a deterministic harmonic speech-like burst confined below 4.5 kHz."""
    n_samples = int(round(duration_s * sample_rate_hz))
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate_hz)
    f0 = 180.0
    harmonics = [
        (1, 1.00, 0.0),
        (2, 0.65, 0.3),
        (3, 0.45, 0.7),
        (4, 0.32, 1.1),
        (6, 0.22, 1.5),
        (9, 0.14, 2.0),
        (13, 0.08, 2.4),
    ]
    sig = np.zeros(n_samples, dtype=np.float64)
    for mult, amp, phase in harmonics:
        if mult * f0 < 4_000.0:
            sig += amp * np.sin(2.0 * np.pi * mult * f0 * t + phase)
    # Slow syllabic amplitude modulation (kept crisp at attack so onset is unambiguous).
    env = 0.85 + 0.15 * np.sin(2.0 * np.pi * 6.0 * t)
    sig *= env
    sig *= peak / max(float(np.max(np.abs(sig))), 1e-12)
    return _apply_hann_fades(sig, sample_rate_hz, fade_ms=1.5)


def make_ducking_gain_envelope(
    n_samples: int,
    sample_rate_hz: int,
    start_offset_s: float,
    duck_start_s: float,
    duck_hold_end_s: float,
    target_db: float = SELFTEST_DUCK_TARGET_DB,
    ramp_ms: float = SELFTEST_DUCK_RAMP_MS,
) -> np.ndarray:
    """Build a linear gain curve dipping to `target_db` smoothly (`ramp_ms > 0`) or instantaneously (`ramp_ms == 0`)."""
    gain = np.ones(n_samples, dtype=np.float64)
    target_lin = 10.0 ** (target_db / 20.0)
    t_abs = start_offset_s + np.arange(n_samples, dtype=np.float64) / float(sample_rate_hz)

    if ramp_ms <= 0.0:
        mask = (t_abs >= duck_start_s) & (t_abs < duck_hold_end_s)
        gain[mask] = target_lin
        return gain

    ramp_s = ramp_ms / 1_000.0
    duck_end = duck_start_s + ramp_s
    unduck_end = duck_hold_end_s + ramp_s

    down_mask = (t_abs >= duck_start_s) & (t_abs < duck_end)
    if np.any(down_mask):
        u = (t_abs[down_mask] - duck_start_s) / ramp_s
        gain[down_mask] = 1.0 + (target_lin - 1.0) * 0.5 * (1.0 - np.cos(np.pi * u))

    hold_mask = (t_abs >= duck_end) & (t_abs < duck_hold_end_s)
    gain[hold_mask] = target_lin

    up_mask = (t_abs >= duck_hold_end_s) & (t_abs < unduck_end)
    if np.any(up_mask):
        u = (t_abs[up_mask] - duck_hold_end_s) / ramp_s
        gain[up_mask] = target_lin + (1.0 - target_lin) * 0.5 * (1.0 - np.cos(np.pi * u))

    return gain


def generate_quality_stimulus(
    duration_s: float = DEFAULT_DURATION_S,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    apply_internal_duck: bool = False,
    duck_target_db: float = SELFTEST_DUCK_TARGET_DB,
    duck_ramp_ms: float = SELFTEST_DUCK_RAMP_MS,
) -> tuple[np.ndarray, StimulusLayout]:
    """Generate the deterministic multi-tone + DTX wake + ducking stimulus."""
    layout = build_layout(duration_s=duration_s, sample_rate_hz=sample_rate_hz)
    total_samples = int(round(layout.duration_s * sample_rate_hz))
    out = np.zeros(total_samples, dtype=np.float64)

    def s(sec: float) -> int:
        return int(round(sec * sample_rate_hz))

    tone_main = make_dual_tone(layout.tone_end_s - layout.tone_start_s, sample_rate_hz)
    out[s(layout.tone_start_s) : s(layout.tone_start_s) + len(tone_main)] = tone_main

    burst = make_speech_like_burst(layout.dtx_burst_end_s - layout.dtx_burst_start_s, sample_rate_hz)
    out[s(layout.dtx_burst_start_s) : s(layout.dtx_burst_start_s) + len(burst)] = burst

    duck_tone = make_dual_tone(layout.duck_tone_end_s - layout.duck_tone_start_s, sample_rate_hz)
    if apply_internal_duck:
        gain = make_ducking_gain_envelope(
            len(duck_tone),
            sample_rate_hz=sample_rate_hz,
            start_offset_s=layout.duck_tone_start_s,
            duck_start_s=layout.duck_start_s,
            duck_hold_end_s=layout.duck_hold_end_s,
            target_db=duck_target_db,
            ramp_ms=duck_ramp_ms,
        )
        duck_tone = duck_tone * gain
    out[s(layout.duck_tone_start_s) : s(layout.duck_tone_start_s) + len(duck_tone)] = duck_tone

    return out, layout


def quantize_s16le(samples: np.ndarray) -> np.ndarray:
    """Round-trip float64 [-1, 1] signal through signed 16-bit PCM quantization."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = np.rint(clipped * 32_767.0).astype(np.int16)
    return pcm.astype(np.float64) / 32_768.0


def write_wav_s16le(
    path: Path,
    samples: np.ndarray,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    channels: int = 2,
) -> None:
    """Write mono or stereo float64 [-1, 1] samples to an S16LE WAV file."""
    if channels not in (1, 2):
        raise ValueError(f"Unsupported channel count: {channels}")
    clipped = np.clip(samples, -1.0, 1.0)
    pcm_mono = np.rint(clipped * 32_767.0).astype("<i2")
    pcm = np.column_stack((pcm_mono, pcm_mono)).reshape(-1) if channels == 2 else pcm_mono
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate_hz)
        wf.writeframes(pcm.tobytes())


def read_wav_mono_f64(path: Path) -> tuple[np.ndarray, int]:
    """Read a PCM WAV file and return (mono float64 in [-1, 1], sample_rate_hz)."""
    if not path.is_file():
        raise FileNotFoundError(f"WAV file not found: {path}")
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate_hz = wf.getframerate()
        n_frames = wf.getnframes()
        if channels <= 0 or n_frames <= 0:
            raise ValueError(f"Empty or invalid WAV file: {path} (channels={channels}, frames={n_frames})")
        raw = wf.readframes(n_frames)

    if sample_width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32_768.0
    elif sample_width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2_147_483_648.0
    elif sample_width == 3:
        raw_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            raw_u8[:, 0].astype(np.int32)
            | (raw_u8[:, 1].astype(np.int32) << 8)
            | (raw_u8[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800_000, signed - 0x1_000_000, signed)
        data = signed.astype(np.float64) / 8_388_608.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sample_width} bytes in {path}")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, sample_rate_hz


def _db(val: float, floor: float = 1e-12) -> float:
    return float(20.0 * np.log10(max(val, floor)))


def _rms(arr: np.ndarray) -> float:
    if len(arr) == 0:
        return 0.0
    return float(np.sqrt(np.mean(arr * arr)))


def highpass_residual(
    samples: np.ndarray,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    cutoff_hz: float = DEFAULT_HP_CUTOFF_HZ,
    order: int = HP_FILTER_ORDER,
) -> np.ndarray:
    """Zero-phase Butterworth high-pass filter isolating clicks/crackles above the stimulus band."""
    nyquist = sample_rate_hz * 0.5
    if not (0.0 < cutoff_hz < nyquist):
        raise ValueError(f"High-pass cutoff {cutoff_hz} Hz must be in (0, {nyquist})")
    sos = sp_signal.butter(order, cutoff_hz, btype="highpass", fs=sample_rate_hz, output="sos")
    return sp_signal.sosfiltfilt(sos, samples)


def inject_micro_crackle(
    samples: np.ndarray,
    at_s: float,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    amplitude: float = 0.28,
) -> np.ndarray:
    """Inject a 3-sample discontinuity simulating a buffer/ring crackle."""
    out = samples.copy()
    idx = int(round(at_s * sample_rate_hz))
    if idx < 1 or idx + 2 >= len(out):
        raise ValueError(f"Crackle timestamp {at_s} s is out of bounds")
    sign = 1.0 if out[idx] <= 0.0 else -1.0
    out[idx] = np.clip(out[idx] + sign * amplitude, -0.99, 0.99)
    out[idx + 1] = np.clip(out[idx + 1] - sign * amplitude * 0.85, -0.99, 0.99)
    out[idx + 2] = np.clip(out[idx + 2] + sign * amplitude * 0.45, -0.99, 0.99)
    return out


def inject_dropout(
    samples: np.ndarray,
    start_s: float,
    duration_ms: float,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> np.ndarray:
    """Inject an exact zero-fill dropout of `duration_ms` starting at `start_s`."""
    out = samples.copy()
    i0 = int(round(start_s * sample_rate_hz))
    i1 = i0 + int(round(duration_ms * sample_rate_hz / 1_000.0))
    if i0 < 0 or i1 > len(out):
        raise ValueError(f"Dropout [{start_s} s, +{duration_ms} ms] is out of bounds")
    out[i0:i1] = 0.0
    return out


def _detect_dropouts(
    segment: np.ndarray,
    sample_rate_hz: int,
    segment_start_s: float,
    min_dropout_ms: float = MIN_DROPOUT_MS,
    rel_rms_thresh: float = DROPOUT_REL_RMS,
) -> list[DropoutEvent]:
    """Detect contiguous low-energy dropouts (`>= min_dropout_ms`) inside an active tone."""
    win = max(8, int(round(0.001 * sample_rate_hz)))  # 1 ms RMS window
    hop = max(4, int(round(0.00025 * sample_rate_hz)))  # 0.25 ms hop
    if len(segment) < win * 4:
        return []

    sq = segment * segment
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    starts = np.arange(0, len(segment) - win + 1, hop)
    win_rms = np.sqrt((csum[starts + win] - csum[starts]) / float(win))
    median_rms = float(np.median(win_rms))
    if median_rms < 1e-4:
        return []

    thresh = median_rms * rel_rms_thresh
    low = win_rms < thresh
    if not np.any(low):
        return []

    dropouts: list[DropoutEvent] = []
    idx = 0
    while idx < len(low):
        if not low[idx]:
            idx += 1
            continue
        run_end = idx
        while run_end + 1 < len(low) and low[run_end + 1]:
            run_end += 1

        rough_i0 = int(starts[idx])
        rough_i1 = int(starts[run_end] + win)

        # Refine edges to exact sample boundaries where |x| drops below threshold.
        amp_thresh = median_rms * rel_rms_thresh
        i0 = rough_i0
        while i0 > 0 and abs(segment[i0 - 1]) <= amp_thresh:
            i0 -= 1
        while i0 < rough_i1 and abs(segment[i0]) > amp_thresh:
            i0 += 1
        i1 = rough_i1
        while i1 < len(segment) and abs(segment[i1]) <= amp_thresh:
            i1 += 1
        while i1 > i0 and abs(segment[i1 - 1]) > amp_thresh:
            i1 -= 1

        dur_ms = (i1 - i0) / float(sample_rate_hz) * 1_000.0
        if dur_ms >= min_dropout_ms:
            dropouts.append(
                DropoutEvent(
                    start_s=segment_start_s + i0 / float(sample_rate_hz),
                    end_s=segment_start_s + i1 / float(sample_rate_hz),
                    duration_ms=dur_ms,
                    min_rms_dbfs=_db(float(np.min(win_rms[idx : run_end + 1]))),
                )
            )
        idx = run_end + 1

    return dropouts


def _measure_thdn_snr(
    segment: np.ndarray,
    sample_rate_hz: int,
    tone_freqs_hz: tuple[float, float],
    exclude_ranges: list[tuple[int, int]],
) -> tuple[float, float, float, float]:
    """Compute (thd_n_db, thd_n_pct, snr_db, fundamental_rms_dbfs) on the longest clean slice."""
    n = len(segment)
    mask = np.ones(n, dtype=bool)
    for i0, i1 in exclude_ranges:
        mask[max(0, i0) : min(n, i1)] = False

    # Find longest contiguous clean span.
    best_start = 0
    best_len = 0
    cur_start = 0
    in_run = False
    for i in range(n):
        if mask[i] and not in_run:
            cur_start = i
            in_run = True
        elif not mask[i] and in_run:
            if i - cur_start > best_len:
                best_start, best_len = cur_start, i - cur_start
            in_run = False
    if in_run and (n - cur_start) > best_len:
        best_start, best_len = cur_start, n - cur_start

    max_slice = min(best_len, sample_rate_hz)  # up to 1.0 s for crisp 1 Hz resolution
    if max_slice < int(0.1 * sample_rate_hz):
        # Fallback to full segment if heavily impaired.
        chunk = segment
    else:
        chunk = segment[best_start : best_start + max_slice]

    win = np.hanning(len(chunk))
    # Remove DC offset before spectral analysis.
    chunk_ac = chunk - float(np.mean(chunk))
    spec = np.fft.rfft(chunk_ac * win)
    power = (np.abs(spec) ** 2) / max(float(np.sum(win * win)), 1e-12) * 2.0
    if len(power) > 0:
        power[0] *= 0.5
        if len(chunk) % 2 == 0:
            power[-1] *= 0.5
    freqs = np.fft.rfftfreq(len(chunk), d=1.0 / float(sample_rate_hz))

    nyq = sample_rate_hz * 0.5
    sig_mask = np.zeros_like(freqs, dtype=bool)
    for f0 in tone_freqs_hz:
        sig_mask |= np.abs(freqs - f0) <= 15.0

    harm_mask = np.zeros_like(freqs, dtype=bool)
    for f0 in tone_freqs_hz:
        k = 2
        while k * f0 < nyq - 20.0:
            harm_mask |= np.abs(freqs - k * f0) <= 15.0
            k += 1
    harm_mask &= ~sig_mask

    in_band = freqs >= 20.0
    p_sig = float(np.sum(power[sig_mask & in_band]))
    p_tot = float(np.sum(power[in_band]))
    p_harm = float(np.sum(power[harm_mask & in_band]))
    p_nd = max(p_tot - p_sig, 1e-18)
    p_noise = max(p_nd - p_harm, 1e-18)
    p_sig_safe = max(p_sig, 1e-18)

    thdn_db = float(10.0 * np.log10(p_nd / p_sig_safe))
    thdn_pct = float(100.0 * np.sqrt(p_nd / p_sig_safe))
    snr_db = float(10.0 * np.log10(p_sig_safe / p_noise))
    fund_rms_dbfs = float(10.0 * np.log10(p_sig_safe))
    return thdn_db, thdn_pct, snr_db, fund_rms_dbfs


def analyze_glitches(
    samples: np.ndarray,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    segment_start_s: float = 0.300,
    segment_end_s: float = 4.000,
    hp_cutoff_hz: float = DEFAULT_HP_CUTOFF_HZ,
    tone_freqs_hz: tuple[float, float] = DEFAULT_TONE_FREQS_HZ,
    min_dropout_ms: float = MIN_DROPOUT_MS,
    rel_db_thresh: float = GLITCH_REL_DB,
    abs_hp_min: float = GLITCH_ABS_HP_MIN,
    abs_d2_min: float = GLITCH_ABS_D2_MIN,
    merge_gap_ms: float = GLITCH_MERGE_GAP_MS,
) -> tuple[GlitchAnalysisResult, np.ndarray]:
    """Detect micro-crackles, sample discontinuities, dropouts, and THD+N/SNR.

    Returns `(result, hp_residual_for_full_signal)`.
    """
    if len(samples) < 64:
        raise ValueError("Signal too short for glitch analysis")
    hp_full = highpass_residual(samples, sample_rate_hz=sample_rate_hz, cutoff_hz=hp_cutoff_hz)

    guard_s = SEGMENT_EDGE_GUARD_MS / 1_000.0
    a_start_s = max(0.0, segment_start_s + guard_s)
    a_end_s = min(len(samples) / float(sample_rate_hz), segment_end_s - guard_s)
    i0 = int(round(a_start_s * sample_rate_hz))
    i1 = int(round(a_end_s * sample_rate_hz))
    if i1 <= i0 + 64:
        raise ValueError(f"Active segment [{a_start_s}, {a_end_s}] is too short")

    seg = samples[i0:i1]
    hp_seg = hp_full[i0:i1]
    d2_seg = np.zeros_like(seg)
    d2_seg[1:-1] = np.diff(seg, n=2)

    # 1. Detect dropouts first so their abrupt edges are masked from crackle events.
    dropouts = _detect_dropouts(
        seg,
        sample_rate_hz=sample_rate_hz,
        segment_start_s=a_start_s,
        min_dropout_ms=min_dropout_ms,
    )
    dropout_pad = int(round(DROPOUT_EDGE_GUARD_MS * sample_rate_hz / 1_000.0))
    exclude_ranges: list[tuple[int, int]] = []
    crackle_valid = np.ones(len(seg), dtype=bool)
    for d in dropouts:
        di0 = int(round((d.start_s - a_start_s) * sample_rate_hz)) - dropout_pad
        di1 = int(round((d.end_s - a_start_s) * sample_rate_hz)) + dropout_pad
        crackle_valid[max(0, di0) : min(len(seg), di1)] = False
        exclude_ranges.append((max(0, di0), min(len(seg), di1)))

    # 2. Compute robust median noise floors on valid tone region.
    hp_abs = np.abs(hp_seg)
    d2_abs = np.abs(d2_seg)
    valid_hp = hp_abs[crackle_valid] if np.any(crackle_valid) else hp_abs
    valid_d2 = d2_abs[crackle_valid] if np.any(crackle_valid) else d2_abs

    hp_med = max(float(np.median(valid_hp)), 1e-7)
    d2_med = max(float(np.median(valid_d2)), 1e-7)
    rel_mult = 10.0 ** (rel_db_thresh / 20.0)
    hp_thresh = max(abs_hp_min, hp_med * rel_mult)
    d2_thresh = max(abs_d2_min, d2_med * rel_mult)

    flagged = crackle_valid & ((hp_abs >= hp_thresh) | (d2_abs >= d2_thresh))
    flagged_idx = np.flatnonzero(flagged)

    # 3. Cluster flagged samples into discrete crackle events.
    glitches: list[GlitchEvent] = []
    merge_gap = max(1, int(round(merge_gap_ms * sample_rate_hz / 1_000.0)))
    if len(flagged_idx) > 0:
        cluster_start = int(flagged_idx[0])
        cluster_end = cluster_start
        for k in range(1, len(flagged_idx) + 1):
            is_end = k == len(flagged_idx)
            if not is_end and int(flagged_idx[k]) - cluster_end <= merge_gap:
                cluster_end = int(flagged_idx[k])
                continue
            sub_hp = hp_abs[cluster_start : cluster_end + 1]
            sub_d2 = d2_abs[cluster_start : cluster_end + 1]
            peak_rel = int(np.argmax(sub_hp))
            peak_hp = float(sub_hp[peak_rel])
            peak_d2 = float(np.max(sub_d2))
            peak_s = a_start_s + (cluster_start + peak_rel) / float(sample_rate_hz)
            dur_ms = max(1, cluster_end - cluster_start + 1) / float(sample_rate_hz) * 1_000.0
            severity_db = float(20.0 * np.log10(max(peak_hp, 1e-12) / hp_med))
            glitches.append(
                GlitchEvent(
                    timestamp_s=peak_s,
                    duration_ms=dur_ms,
                    peak_residual_db=severity_db,
                    peak_hp_amp=peak_hp,
                    peak_d2_amp=peak_d2,
                    kind="crackle",
                )
            )
            exclude_ranges.append((max(0, cluster_start - dropout_pad), min(len(seg), cluster_end + dropout_pad)))
            if not is_end:
                cluster_start = int(flagged_idx[k])
                cluster_end = cluster_start

    # 4. Compute THD+N and SNR on cleanest active tone stretch.
    thdn_db, thdn_pct, snr_db, fund_rms_dbfs = _measure_thdn_snr(
        seg,
        sample_rate_hz=sample_rate_hz,
        tone_freqs_hz=tone_freqs_hz,
        exclude_ranges=exclude_ranges,
    )

    res = GlitchAnalysisResult(
        sample_rate_hz=sample_rate_hz,
        hp_cutoff_hz=hp_cutoff_hz,
        segment_start_s=a_start_s,
        segment_end_s=a_end_s,
        hp_median_floor=hp_med,
        hp_threshold=hp_thresh,
        d2_median_floor=d2_med,
        d2_threshold=d2_thresh,
        glitches=glitches,
        dropouts=dropouts,
        glitch_count=len(glitches),
        dropout_count=len(dropouts),
        thdn_db=thdn_db,
        thdn_pct=thdn_pct,
        snr_db=snr_db,
        fundamental_rms_dbfs=fund_rms_dbfs,
    )
    return res, hp_full


def analyze_dtx_wake(
    samples: np.ndarray,
    layout: StimulusLayout,
) -> DtxWakeResult:
    """Measure active envelope onset vs expected burst start after `>= 600 ms` silence."""
    sr = layout.sample_rate_hz
    pre_silence_ms = (layout.dtx_burst_start_s - layout.dtx_silence_start_s) * 1_000.0

    sil_i0 = int(round((layout.dtx_silence_start_s + 0.050) * sr))
    sil_i1 = int(round((layout.dtx_burst_start_s - 0.020) * sr))
    sil_seg = samples[max(0, sil_i0) : max(0, sil_i1)]
    silence_rms = _rms(sil_seg)

    steady_i0 = int(round((layout.dtx_burst_start_s + 0.060) * sr))
    steady_i1 = int(round((layout.dtx_burst_end_s - 0.020) * sr))
    steady_seg = samples[max(0, steady_i0) : min(len(samples), steady_i1)]
    burst_rms = _rms(steady_seg)

    if burst_rms < 1e-4 or burst_rms <= silence_rms * 2.0:
        return DtxWakeResult(
            expected_onset_s=layout.dtx_burst_start_s,
            detected_onset_s=None,
            burst_detected=False,
            pre_silence_ms=pre_silence_ms,
            onset_lag_ms=None,
            clipped_ms=None,
            silence_floor_dbfs=_db(silence_rms),
            burst_rms_dbfs=_db(burst_rms),
            threshold_dbfs=_db(max(silence_rms * 8.0, 1e-4)),
        )

    thresh_rms = min(burst_rms * 0.45, max(silence_rms * (10.0 ** (18.0 / 20.0)), burst_rms * 0.12))
    scan_i0 = max(0, int(round((layout.dtx_burst_start_s - 0.020) * sr)))
    scan_i1 = min(len(samples), int(round(layout.dtx_burst_end_s * sr)))
    scan = samples[scan_i0:scan_i1]

    win = max(8, int(round(0.001 * sr)))  # 1 ms RMS window
    hop = max(4, int(round(0.00025 * sr)))  # 0.25 ms hop
    sq = scan * scan
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    starts = np.arange(0, len(scan) - win + 1, hop)
    win_rms = np.sqrt((csum[starts + win] - csum[starts]) / float(win))
    above = win_rms >= thresh_rms

    # Require sustained activity (>= 4 ms) so stray ticks do not false-trigger.
    need_hops = max(1, int(round(0.004 / (hop / float(sr)))))
    onset_hop: int | None = None
    run = 0
    for i, flag in enumerate(above):
        run = run + 1 if flag else 0
        if run >= need_hops:
            onset_hop = i - need_hops + 1
            break

    if onset_hop is None:
        return DtxWakeResult(
            expected_onset_s=layout.dtx_burst_start_s,
            detected_onset_s=None,
            burst_detected=False,
            pre_silence_ms=pre_silence_ms,
            onset_lag_ms=None,
            clipped_ms=None,
            silence_floor_dbfs=_db(silence_rms),
            burst_rms_dbfs=_db(burst_rms),
            threshold_dbfs=_db(thresh_rms),
        )

    rough_idx = int(starts[onset_hop])
    # Refine backwards inside the leading 1.5 ms window to the exact first active sample.
    amp_thresh = max(silence_rms * 6.0, burst_rms * 0.04)
    refine_start = max(0, rough_idx - int(round(0.0015 * sr)))
    refine_end = min(len(scan), rough_idx + win)
    detected_local = rough_idx
    for j in range(refine_start, refine_end):
        if abs(scan[j]) >= amp_thresh:
            detected_local = j
            break

    detected_onset_s = (scan_i0 + detected_local) / float(sr)
    lag_ms = (detected_onset_s - layout.dtx_burst_start_s) * 1_000.0
    return DtxWakeResult(
        expected_onset_s=layout.dtx_burst_start_s,
        detected_onset_s=detected_onset_s,
        burst_detected=True,
        pre_silence_ms=pre_silence_ms,
        onset_lag_ms=lag_ms,
        clipped_ms=max(0.0, lag_ms),
        silence_floor_dbfs=_db(silence_rms),
        burst_rms_dbfs=_db(burst_rms),
        threshold_dbfs=_db(thresh_rms),
    )


def _compute_rms_envelope(
    segment: np.ndarray,
    sample_rate_hz: int,
    start_s: float,
    win_ms: float = DUCK_RMS_WIN_MS,
    hop_ms: float = DUCK_RMS_HOP_MS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute sliding RMS envelope in dBFS using `win_ms` window and `hop_ms` hop."""
    win = max(16, int(round(win_ms * sample_rate_hz / 1_000.0)))
    hop = max(8, int(round(hop_ms * sample_rate_hz / 1_000.0)))
    sq = segment * segment
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    starts = np.arange(0, max(1, len(segment) - win + 1), hop)
    rms_vals = np.sqrt((csum[starts + win] - csum[starts]) / float(win))
    times_s = start_s + (starts + win * 0.5) / float(sample_rate_hz)
    return times_s, 20.0 * np.log10(np.maximum(rms_vals, 1e-12))


def _measure_settling_time_ms(
    times_s: np.ndarray,
    env_db: np.ndarray,
    search_start_s: float,
    search_end_s: float,
    start_level_db: float,
    end_level_db: float,
    tol_db: float = 0.5,
) -> float | None:
    """Measure time from leaving `start_level_db` (±0.5 dB) to settling within `±tol_db` of `end_level_db`."""
    mask = (times_s >= search_start_s) & (times_s <= search_end_s)
    t_win = times_s[mask]
    e_win = env_db[mask]
    if len(t_win) < 3:
        return None

    direction = -1.0 if end_level_db < start_level_db else 1.0
    leave_idx: int | None = None
    for i, val in enumerate(e_win):
        if direction * (val - start_level_db) >= tol_db:
            leave_idx = i
            break
    if leave_idx is None:
        return None

    # First index after leave_idx that enters ±tol_db of end_level_db and stays there.
    in_band = np.abs(e_win - end_level_db) <= tol_db
    for i in range(leave_idx, len(in_band)):
        if in_band[i] and bool(np.all(in_band[i : min(len(in_band), i + 4)])):
            return float((t_win[i] - t_win[leave_idx]) * 1_000.0)
    return None


def analyze_ducking_envelope(
    samples: np.ndarray,
    layout: StimulusLayout,
    hp_cutoff_hz: float = DEFAULT_HP_CUTOFF_HZ,
    rel_db_thresh: float = GLITCH_REL_DB,
    abs_hp_min: float = GLITCH_ABS_HP_MIN,
    abs_d2_min: float = GLITCH_ABS_D2_MIN,
) -> DuckingResult:
    """Track 10 ms RMS envelope across ducking & un-ducking and detect zipper clicks."""
    sr = layout.sample_rate_hz
    t0 = max(0.0, layout.duck_tone_start_s + 0.020)
    t1 = min(len(samples) / float(sr), layout.duck_tone_end_s - 0.020)
    i0 = int(round(t0 * sr))
    i1 = int(round(t1 * sr))
    seg = samples[i0:i1]
    times_s, env_db = _compute_rms_envelope(seg, sr, start_s=t0)

    base_mask = (times_s >= t0 + 0.015) & (times_s <= layout.duck_start_s - 0.020)
    hold_mask = (times_s >= layout.duck_hold_start_s + 0.025) & (times_s <= layout.duck_hold_end_s - 0.020)
    rec_mask = (times_s >= layout.unduck_end_s + 0.025) & (times_s <= t1 - 0.015)

    baseline_db = float(np.median(env_db[base_mask])) if np.any(base_mask) else float(np.median(env_db))
    ducked_db = float(np.median(env_db[hold_mask])) if np.any(hold_mask) else float(np.min(env_db))
    recovered_db = float(np.median(env_db[rec_mask])) if np.any(rec_mask) else float(np.median(env_db))

    achieved_duck_db = ducked_db - baseline_db
    unduck_return_delta_db = recovered_db - baseline_db

    duck_settle_ms = _measure_settling_time_ms(
        times_s,
        env_db,
        search_start_s=layout.duck_start_s - 0.020,
        search_end_s=layout.duck_hold_start_s + 0.120,
        start_level_db=baseline_db,
        end_level_db=ducked_db,
    )
    unduck_settle_ms = _measure_settling_time_ms(
        times_s,
        env_db,
        search_start_s=layout.duck_hold_end_s - 0.020,
        search_end_s=layout.unduck_end_s + 0.120,
        start_level_db=ducked_db,
        end_level_db=recovered_db,
    )

    # Zipper-click scan using baseline steady region as the clean residual floor.
    hp_seg = highpass_residual(seg, sample_rate_hz=sr, cutoff_hz=hp_cutoff_hz)
    d2_seg = np.zeros_like(seg)
    d2_seg[1:-1] = np.diff(seg, n=2)
    b_i0 = max(0, int(round((t0 + 0.015 - t0) * sr)))
    b_i1 = max(b_i0 + 16, int(round((layout.duck_start_s - 0.025 - t0) * sr)))
    hp_med = max(float(np.median(np.abs(hp_seg[b_i0:b_i1]))), 1e-7)
    d2_med = max(float(np.median(np.abs(d2_seg[b_i0:b_i1]))), 1e-7)
    rel_mult = 10.0 ** (rel_db_thresh / 20.0)
    hp_thresh = max(abs_hp_min, hp_med * rel_mult)
    d2_thresh = max(abs_d2_min, d2_med * rel_mult)

    zipper_clicks: list[ZipperClickEvent] = []
    windows = [
        ("duck", layout.duck_start_s - 0.020, layout.duck_hold_start_s + 0.040),
        ("unduck", layout.duck_hold_end_s - 0.020, layout.unduck_end_s + 0.040),
    ]
    for label, ws, we in windows:
        wi0 = max(0, int(round((ws - t0) * sr)))
        wi1 = min(len(seg), int(round((we - t0) * sr)))
        if wi1 <= wi0 + 4:
            continue
        sub_hp = np.abs(hp_seg[wi0:wi1])
        sub_d2 = np.abs(d2_seg[wi0:wi1])
        peak_hp = float(np.max(sub_hp))
        peak_d2 = float(np.max(sub_d2))
        if peak_hp >= hp_thresh or peak_d2 >= d2_thresh:
            peak_rel = int(np.argmax(sub_hp)) if peak_hp >= hp_thresh else int(np.argmax(sub_d2))
            zipper_clicks.append(
                ZipperClickEvent(
                    transition=label,
                    timestamp_s=t0 + (wi0 + peak_rel) / float(sr),
                    peak_residual_db=float(20.0 * np.log10(max(peak_hp, 1e-12) / hp_med)),
                    peak_hp_amp=peak_hp,
                    peak_d2_amp=peak_d2,
                )
            )

    rel_env = env_db - baseline_db
    return DuckingResult(
        baseline_db=baseline_db,
        ducked_db=ducked_db,
        recovered_db=recovered_db,
        achieved_duck_db=achieved_duck_db,
        unduck_return_delta_db=unduck_return_delta_db,
        duck_settle_ms=duck_settle_ms,
        unduck_settle_ms=unduck_settle_ms,
        zipper_click_detected=len(zipper_clicks) > 0,
        zipper_clicks=zipper_clicks,
        envelope_times_s=[float(x) for x in times_s],
        envelope_rel_db=[float(x) for x in rel_env],
    )


def resolve_local_bin(override: str | None = None) -> str:
    """Locate local `io-fabric` executable in override, PATH, ~/.local/bin, or target/{release,debug}."""
    if override:
        p = Path(override)
        if not (p.is_file() and os.access(p, os.X_OK)):
            raise FileNotFoundError(f"--local-bin is not an executable file: {override}")
        return str(p)

    found = shutil.which("io-fabric")
    if found:
        return found

    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        Path.home() / ".local" / "bin" / "io-fabric",
        repo_root / "target" / "release" / "io-fabric",
        repo_root / "target" / "debug" / "io-fabric",
    ]
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)

    raise FileNotFoundError(
        "Could not find local `io-fabric` binary in PATH, ~/.local/bin, or target/{release,debug}."
    )


def _run_checked(cmd: list[str], timeout_s: float = 30.0, label: str | None = None) -> subprocess.CompletedProcess[str]:
    desc = label or " ".join(cmd)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{desc} timed out after {timeout_s:.1f}s") from exc
    if proc.returncode != 0:
        raise RuntimeError(
            f"{desc} exited with code {proc.returncode}\n"
            f"stdout: {proc.stdout.strip()}\n"
            f"stderr: {proc.stderr.strip()}"
        )
    return proc


def _parse_json_output(stdout_text: str, label: str) -> dict[str, Any]:
    stripped = stdout_text.strip()
    if not stripped:
        raise RuntimeError(f"{label} produced empty stdout (expected JSON)")
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    for line in reversed(stripped.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    raise RuntimeError(f"Could not parse JSON from {label}: {stripped[:400]!r}")


def _terminate_proc(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=3.0)
    except (subprocess.TimeoutExpired, ProcessLookupError):
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except (subprocess.TimeoutExpired, ProcessLookupError):
            pass


def parse_bench_matrix(payload: dict[str, Any]) -> dict[str, Any]:
    """Parse `io-fabric bench --json` output into a structured 3-way pipeline comparison matrix."""
    pipeline_map = [
        ("legacy", "dsp"),
        ("plc", "live_pipeline"),
        ("fec", "fec_pipeline"),
    ]
    scenarios_by_name: dict[str, dict[str, Any]] = {}
    scenario_order: list[str] = []
    pipelines_summary: dict[str, dict[str, Any]] = {}

    for label, key in pipeline_map:
        rows = payload.get(key)
        if not isinstance(rows, list):
            raise ValueError(f"`io-fabric bench` JSON missing list field `{key}`")
        snr_vals: list[float] = []
        impaired_snr_vals: list[float] = []
        total_glitches = 0
        total_underruns = 0
        total_fec_recovered = 0
        total_plc_frames = 0
        total_reordered_recovered = 0

        for row in rows:
            if not isinstance(row, dict) or "name" not in row:
                raise ValueError(f"Malformed scenario entry in `{key}`: {row!r}")
            name = str(row["name"])
            if name not in scenarios_by_name:
                scenarios_by_name[name] = {
                    "name": name,
                    "jitter_ms": int(row.get("jitter_ms", 0)),
                    "loss_pct": float(row.get("loss_pct", 0.0)),
                    "pipelines": {},
                }
                scenario_order.append(name)

            snr_db = float(row.get("snr_db", 0.0))
            glitch_count = int(row.get("glitch_count", 0))
            underruns = int(row.get("underruns", 0))
            fec_rec = int(row.get("fec_recovered", 0))
            plc_frames = int(row.get("plc_frames", 0))
            reord_rec = int(row.get("reordered_recovered", 0))

            scenarios_by_name[name]["pipelines"][label] = {
                "snr_db": snr_db,
                "glitch_count": glitch_count,
                "max_sample_jump": float(row.get("max_sample_jump", 0.0)),
                "packets_sent": int(row.get("packets_sent", 0)),
                "packets_dropped": int(row.get("packets_dropped", 0)),
                "underruns": underruns,
                "overruns": int(row.get("overruns", 0)),
                "out_of_order_dropped": int(row.get("out_of_order_dropped", 0)),
                "reordered_recovered": reord_rec,
                "gaps_declared": int(row.get("gaps_declared", 0)),
                "plc_frames": plc_frames,
                "fec_recovered": fec_rec,
            }

            snr_vals.append(snr_db)
            if int(row.get("jitter_ms", 0)) > 0 or float(row.get("loss_pct", 0.0)) > 0.0:
                impaired_snr_vals.append(snr_db)
            total_glitches += glitch_count
            total_underruns += underruns
            total_fec_recovered += fec_rec
            total_plc_frames += plc_frames
            total_reordered_recovered += reord_rec

        pipelines_summary[label] = {
            "source_key": key,
            "scenario_count": len(rows),
            "mean_snr_db": float(np.mean(snr_vals)) if snr_vals else 0.0,
            "min_snr_db": float(np.min(snr_vals)) if snr_vals else 0.0,
            "mean_impaired_snr_db": float(np.mean(impaired_snr_vals)) if impaired_snr_vals else 0.0,
            "total_glitches": total_glitches,
            "total_underruns": total_underruns,
            "total_reordered_recovered": total_reordered_recovered,
            "total_plc_frames": total_plc_frames,
            "total_fec_recovered": total_fec_recovered,
        }

    return {
        "duration_ms": int(payload.get("duration_ms", 0)),
        "scenario_order": scenario_order,
        "scenarios": [scenarios_by_name[name] for name in scenario_order],
        "summary": pipelines_summary,
        "quic_loopback": payload.get("quic_loopback"),
        "discovery": payload.get("discovery"),
    }


def run_io_fabric_bench(
    local_bin: str | None = None,
    duration_ms: int = 1_000,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Execute `io-fabric bench --json` and parse its 3-way pipeline matrix."""
    bin_path = resolve_local_bin(local_bin)
    cmd = [bin_path, "bench", "--json", "--duration-ms", str(duration_ms)]
    logger.info("Running network impairment matrix: {}", " ".join(cmd))
    proc = _run_checked(cmd, timeout_s=timeout_s, label="io-fabric bench")
    payload = _parse_json_output(proc.stdout, "io-fabric bench")
    matrix = parse_bench_matrix(payload)
    matrix["binary"] = bin_path
    return matrix


def align_capture_to_stimulus(
    capture: np.ndarray,
    reference: np.ndarray,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    max_shift_s: float = 2.0,
) -> tuple[np.ndarray, float]:
    """Align a live capture to the stimulus via smoothed-envelope cross-correlation."""
    step = max(1, int(round(0.002 * sample_rate_hz)))  # 2 ms RMS envelope blocks
    n_c = (len(capture) // step) * step
    n_r = (len(reference) // step) * step
    if n_c < step * 10 or n_r < step * 10:
        return capture, 0.0

    env_c = np.sqrt(np.mean(capture[:n_c].reshape(-1, step) ** 2, axis=1))
    env_r = np.sqrt(np.mean(reference[:n_r].reshape(-1, step) ** 2, axis=1))
    env_c -= float(np.mean(env_c))
    env_r -= float(np.mean(env_r))

    corr = sp_signal.correlate(env_c, env_r, mode="full", method="fft")
    lags = sp_signal.correlation_lags(len(env_c), len(env_r), mode="full")
    max_lag_bins = int(round(max_shift_s * sample_rate_hz / step))
    valid = np.abs(lags) <= max_lag_bins
    if not np.any(valid):
        return capture, 0.0
    corr_valid = corr[valid]
    lags_valid = lags[valid]
    best_lag_bins = int(lags_valid[int(np.argmax(corr_valid))])
    shift_samples = best_lag_bins * step
    shift_ms = shift_samples / float(sample_rate_hz) * 1_000.0

    aligned = np.zeros_like(reference, dtype=np.float64)
    if shift_samples >= 0:
        avail = min(len(capture) - shift_samples, len(reference))
        if avail > 0:
            aligned[:avail] = capture[shift_samples : shift_samples + avail]
    else:
        src_skip = 0
        dst_skip = -shift_samples
        avail = min(len(capture), len(reference) - dst_skip)
        if avail > 0:
            aligned[dst_skip : dst_skip + avail] = capture[src_skip : src_skip + avail]
    return aligned, shift_ms


def _short_scenario_label(sc: dict[str, Any]) -> str:
    j = sc["jitter_ms"]
    l = sc["loss_pct"]
    l_str = f"{l:.0f}%" if abs(l - round(l)) < 1e-6 else f"{l:.1f}%"
    return f"{j}ms\n{l_str}"


def render_quality_report_png(
    out_path: Path,
    title: str,
    subtitle: str,
    samples: np.ndarray,
    hp_residual: np.ndarray,
    layout: StimulusLayout,
    glitch_res: GlitchAnalysisResult,
    dtx_res: DtxWakeResult,
    duck_res: DuckingResult,
    clean_samples: np.ndarray | None = None,
    clicky_duck_res: DuckingResult | None = None,
    impairment_matrix: dict[str, Any] | None = None,
) -> None:
    """Render crisp 4-panel editorial PNG report on white background."""
    sr = layout.sample_rate_hz
    fig = plt.figure(figsize=(14.2, 9.6), dpi=180, facecolor=COL_BG)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.edgecolor": "#D4D4D8",
            "axes.linewidth": 0.8,
            "xtick.color": COL_MUTED,
            "ytick.color": COL_MUTED,
            "text.color": COL_INK,
        }
    )

    outer = gridspec.GridSpec(
        2,
        2,
        hspace=0.42,
        wspace=0.31,
        left=0.065,
        right=0.975,
        top=0.865,
        bottom=0.085,
    )
    fig.text(0.065, 0.962, title, fontsize=15, fontweight="bold", color=COL_INK, ha="left", va="top")
    fig.text(0.065, 0.926, subtitle, fontsize=9.2, color=COL_MUTED, ha="left", va="top")

    # ── Panel 1: High-pass glitch/crackle residual timeline ─────────────────
    ax1 = fig.add_subplot(outer[0, 0])
    i0 = int(round(glitch_res.segment_start_s * sr))
    i1 = int(round(glitch_res.segment_end_s * sr))
    t_seg = np.arange(i0, i1, dtype=np.float64) / float(sr)
    hp_abs = np.abs(hp_residual[i0:i1])

    # Downsample by max-pooling per 2 ms bin so narrow spikes never alias away.
    bin_n = max(1, int(round(0.002 * sr)))
    n_bins = len(hp_abs) // bin_n
    t_plot = t_seg[: n_bins * bin_n].reshape(n_bins, bin_n).mean(axis=1)
    hp_plot = hp_abs[: n_bins * bin_n].reshape(n_bins, bin_n).max(axis=1)

    ax1.plot(t_plot, hp_plot, color=COL_LINUX, linewidth=0.9, label="|HP residual| (peak/2 ms)")
    ax1.axhline(
        glitch_res.hp_threshold,
        color=COL_MUTED,
        linestyle="--",
        linewidth=1.0,
        label=f"Threshold ({glitch_res.hp_threshold:.3f})",
    )

    for d in glitch_res.dropouts:
        ax1.axvspan(d.start_s, d.end_s, color=COL_BAND_SOFT, alpha=0.85, zorder=1)
        ax1.annotate(
            f"dropout\n{d.duration_ms:.1f} ms",
            xy=((d.start_s + d.end_s) * 0.5, glitch_res.hp_threshold * 1.15),
            xytext=((d.start_s + d.end_s) * 0.5, max(float(np.max(hp_plot)) * 0.60, glitch_res.hp_threshold * 3.0)),
            fontsize=7.6,
            color=COL_AMBER,
            fontweight="bold",
            ha="center",
            va="bottom",
            arrowprops={"arrowstyle": "-", "color": COL_AMBER, "lw": 0.9},
        )

    prev_glitch_s: float | None = None
    stagger_idx = 0
    for g in glitch_res.glitches:
        ax1.scatter([g.timestamp_s], [g.peak_hp_amp], color=COL_RESIDUAL, s=34, zorder=5)
        if prev_glitch_s is not None and abs(g.timestamp_s - prev_glitch_s) < 0.45:
            stagger_idx = (stagger_idx + 1) % 2
        else:
            stagger_idx = 0
        y_off = 10 + stagger_idx * 16
        ax1.annotate(
            f"{g.timestamp_s:.3f}s\n(+{g.peak_residual_db:.0f} dB)",
            xy=(g.timestamp_s, g.peak_hp_amp),
            xytext=(0, y_off),
            textcoords="offset points",
            fontsize=7.5,
            color=COL_RESIDUAL,
            fontweight="bold",
            ha="center",
            va="bottom",
        )
        prev_glitch_s = g.timestamp_s

    c_word = "crackle" if glitch_res.glitch_count == 1 else "crackles"
    d_word = "dropout" if glitch_res.dropout_count == 1 else "dropouts"
    y_max = max(float(np.max(hp_plot)) * 1.42, glitch_res.hp_threshold * 3.8, 0.04)
    ax1.set_ylim(0.0, y_max)
    ax1.set_xlim(glitch_res.segment_start_s, glitch_res.segment_end_s)
    ax1.set_xlabel("Time (s)", fontsize=9, color=COL_INK)
    ax1.set_ylabel("HP Residual |amp|", fontsize=9, color=COL_INK)
    ax1.set_title(
        f"1. High-Pass Residual (>{glitch_res.hp_cutoff_hz / 1000:.1f} kHz)   |   "
        f"{glitch_res.glitch_count} {c_word}, {glitch_res.dropout_count} {d_word}",
        fontsize=10,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax1.grid(axis="y", color=COL_GRID, linewidth=0.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=False, fontsize=7.8)

    # ── Panel 2: Zoomed waveform around worst glitch (or clean reference) ───
    ax2 = fig.add_subplot(outer[0, 1])
    if glitch_res.glitches:
        worst = max(glitch_res.glitches, key=lambda g: g.peak_hp_amp)
        center_s = worst.timestamp_s
        half_ms = 3.0
        z0 = max(0, int(round((center_s - half_ms / 1_000.0) * sr)))
        z1 = min(len(samples), int(round((center_s + half_ms / 1_000.0) * sr)))
        t_ms = (np.arange(z0, z1, dtype=np.float64) / float(sr) - center_s) * 1_000.0
        if clean_samples is not None and len(clean_samples) >= z1:
            ax2.plot(t_ms, clean_samples[z0:z1], color=COL_DIGITAL, linewidth=1.1, alpha=0.85, label="Clean reference")
        ax2.plot(t_ms, samples[z0:z1], color=COL_RESIDUAL, linewidth=1.15, label="Observed waveform")
        ax2.plot(t_ms, hp_residual[z0:z1], color=COL_LINUX, linewidth=0.85, alpha=0.8, label="HP residual")
        ax2.axvline(0.0, color=COL_RESIDUAL, linestyle=":", linewidth=0.9, alpha=0.75)
        ax2.set_title(
            f"2. Zoomed Worst Crackle @ {worst.timestamp_s:.3f}s   |   "
            f"+{worst.peak_residual_db:.1f} dB, Δ²={worst.peak_d2_amp:.2f}",
            fontsize=10,
            fontweight="bold",
            loc="left",
            pad=8,
        )
        ax2.set_xlabel("Offset from glitch peak (ms)", fontsize=9, color=COL_INK)
    else:
        center_s = 0.5 * (glitch_res.segment_start_s + glitch_res.segment_end_s)
        half_ms = 5.0
        z0 = max(0, int(round((center_s - half_ms / 1_000.0) * sr)))
        z1 = min(len(samples), int(round((center_s + half_ms / 1_000.0) * sr)))
        t_ms = (np.arange(z0, z1, dtype=np.float64) / float(sr) - center_s) * 1_000.0
        ax2.plot(t_ms, samples[z0:z1], color=COL_DIGITAL, linewidth=1.2, label="Clean waveform")
        ax2.plot(t_ms, hp_residual[z0:z1], color=COL_LINUX, linewidth=0.85, alpha=0.8, label="HP residual")
        ax2.set_title(
            f"2. Clean Reference Slice @ {center_s:.2f}s   |   "
            f"SNR {glitch_res.snr_db:.1f} dB, THD+N {glitch_res.thdn_db:.1f} dB",
            fontsize=10,
            fontweight="bold",
            loc="left",
            pad=8,
        )
        ax2.set_xlabel("Offset from slice center (ms)", fontsize=9, color=COL_INK)

    ax2.set_ylabel("Amplitude", fontsize=9, color=COL_INK)
    ax2.grid(color=COL_GRID, linewidth=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=False, fontsize=7.8, ncol=1)

    # ── Panel 3: Split DTX Wake onset + Ducking -6 dB envelope ──────────────
    p3_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], wspace=0.32)
    ax3a = fig.add_subplot(p3_gs[0, 0])
    w0 = max(0, int(round((layout.dtx_burst_start_s - 0.025) * sr)))
    w1 = min(len(samples), int(round((layout.dtx_burst_start_s + 0.045) * sr)))
    tw_ms = (np.arange(w0, w1, dtype=np.float64) / float(sr) - layout.dtx_burst_start_s) * 1_000.0
    if clean_samples is not None and len(clean_samples) >= w1:
        ax3a.plot(tw_ms, clean_samples[w0:w1], color=COL_REPORTED, linewidth=0.85, alpha=0.55, label="Expected")
    ax3a.plot(tw_ms, samples[w0:w1], color=COL_LINUX, linewidth=0.95, label="Captured")
    ax3a.axvline(0.0, color=COL_DIGITAL, linestyle="--", linewidth=1.1, label="Expected onset")
    if dtx_res.burst_detected and dtx_res.onset_lag_ms is not None:
        if dtx_res.onset_lag_ms > 0.5:
            ax3a.axvspan(0.0, dtx_res.onset_lag_ms, color=COL_DTX_BAND, alpha=0.9, zorder=0)
        ax3a.axvline(dtx_res.onset_lag_ms, color=COL_RESIDUAL, linestyle="-", linewidth=1.2, label="Measured onset")
        dtx_sub = f"clip {dtx_res.clipped_ms:.1f} ms"
    else:
        dtx_sub = "burst missing"
    ax3a.set_xlim(-20.0, 40.0)
    ax3a.set_xlabel("Relative to expected burst (ms)", fontsize=8.6, color=COL_INK)
    ax3a.set_ylabel("Amplitude", fontsize=8.6, color=COL_INK)
    ax3a.set_title(f"3a. DTX Wake ({dtx_sub})", fontsize=9.6, fontweight="bold", loc="left", pad=8)
    ax3a.grid(axis="y", color=COL_GRID, linewidth=0.7)
    ax3a.spines["top"].set_visible(False)
    ax3a.spines["right"].set_visible(False)
    ax3a.legend(loc="upper left", frameon=True, facecolor=COL_BG, edgecolor=COL_GRID, fontsize=6.6)

    ax3b = fig.add_subplot(p3_gs[0, 1])
    t_env = np.asarray(duck_res.envelope_times_s) - layout.duck_start_s
    e_env = np.asarray(duck_res.envelope_rel_db)
    if clicky_duck_res is not None:
        tc_env = np.asarray(clicky_duck_res.envelope_times_s) - layout.duck_start_s
        ec_env = np.asarray(clicky_duck_res.envelope_rel_db)
        click_tag = "click!" if clicky_duck_res.zipper_click_detected else "no click"
        ax3b.plot(
            tc_env * 1_000.0,
            ec_env,
            color=COL_ACOUSTIC,
            linewidth=1.1,
            linestyle="--",
            label=f"Step ({click_tag})",
        )
    ax3b.plot(
        t_env * 1_000.0,
        e_env,
        color=COL_DIGITAL,
        linewidth=1.6,
        label=f"Smooth ({duck_res.achieved_duck_db:.2f} dB)",
    )
    ax3b.axhline(-6.0, color=COL_MUTED, linestyle=":", linewidth=1.0, label="Target -6.0 dB")
    for zc in duck_res.zipper_clicks:
        ax3b.axvline((zc.timestamp_s - layout.duck_start_s) * 1_000.0, color=COL_RESIDUAL, linewidth=1.0, alpha=0.8)
    ax3b.set_ylim(-9.0, 2.0)
    ax3b.set_xlabel("Relative to duck start (ms)", fontsize=8.6, color=COL_INK)
    ax3b.set_ylabel("10 ms RMS (dB rel)", fontsize=8.6, color=COL_INK)
    settle_txt = f"{duck_res.duck_settle_ms:.0f} ms" if duck_res.duck_settle_ms is not None else "n/a"
    ax3b.set_title(f"3b. Ducking (settle {settle_txt})", fontsize=9.6, fontweight="bold", loc="left", pad=8)
    ax3b.grid(axis="y", color=COL_GRID, linewidth=0.7)
    ax3b.spines["top"].set_visible(False)
    ax3b.spines["right"].set_visible(False)
    ax3b.legend(loc="lower center", frameon=True, facecolor=COL_BG, edgecolor=COL_GRID, fontsize=7.0)

    # ── Panel 4: Impairment Matrix bar chart OR Summary metrics panel ───────
    ax4 = fig.add_subplot(outer[1, 1])
    if impairment_matrix is not None and impairment_matrix.get("scenarios"):
        scenarios = impairment_matrix["scenarios"]
        x = np.arange(len(scenarios), dtype=np.float64)
        width = 0.25
        series = [
            ("legacy", "Legacy (dsp)", COL_ACOUSTIC),
            ("plc", "PLC (live)", COL_LINUX),
            ("fec", "FEC", COL_DIGITAL),
        ]
        for s_idx, (p_key, p_label, p_col) in enumerate(series):
            vals = [float(sc["pipelines"][p_key]["snr_db"]) for sc in scenarios]
            bars = ax4.bar(x + (s_idx - 1) * width, vals, width=width, color=p_col, label=p_label, edgecolor="none")
            for b, sc in zip(bars, scenarios):
                gl = sc["pipelines"][p_key]["glitch_count"]
                if gl > 0:
                    y_pos = max(b.get_height(), 0.0) + 1.5
                    ax4.text(
                        b.get_x() + b.get_width() * 0.5,
                        y_pos,
                        f"{gl}g",
                        ha="center",
                        va="bottom",
                        fontsize=6.5,
                        color=COL_RESIDUAL,
                        fontweight="bold",
                    )

        ax4.axhline(0.0, color=COL_MUTED, linewidth=0.7)
        ax4.set_xticks(x)
        ax4.set_xticklabels([_short_scenario_label(sc) for sc in scenarios], fontsize=7.8)
        ax4.set_ylabel("SNR (dB)", fontsize=9, color=COL_INK)
        ax4.set_title(
            "4. Impairment Matrix: Legacy vs PLC vs FEC (g = glitches)",
            fontsize=10,
            fontweight="bold",
            loc="left",
            pad=8,
        )
        ax4.set_ylim(min(-10.0, float(ax4.get_ylim()[0]) - 2.0), max(98.0, float(ax4.get_ylim()[1]) + 8.0))
        ax4.grid(axis="y", color=COL_GRID, linewidth=0.7)
        ax4.spines["top"].set_visible(False)
        ax4.spines["right"].set_visible(False)
        ax4.legend(loc="upper right", frameon=False, fontsize=7.6, ncol=3)
    else:
        # Plot strictly dB-unit metrics as bars; show timing / boolean checks cleanly below.
        rows = [
            ("Active-tone SNR", glitch_res.snr_db, COL_DIGITAL),
            ("Active-tone |THD+N|", abs(glitch_res.thdn_db), COL_LINUX),
            ("Worst crackle peak", max((g.peak_residual_db for g in glitch_res.glitches), default=0.0), COL_RESIDUAL),
            ("Ducking |depth|", abs(duck_res.achieved_duck_db), COL_REPORTED),
        ]
        labels = [r[0] for r in rows][::-1]
        vals = [r[1] for r in rows][::-1]
        cols = [r[2] for r in rows][::-1]
        y_pos = np.arange(len(labels))
        bars = ax4.barh(y_pos, vals, color=cols, height=0.56)
        max_v = max(max(vals), 10.0)
        for b, v in zip(bars, vals):
            ax4.text(
                v + max_v * 0.02,
                b.get_y() + b.get_height() * 0.5,
                f"{v:.1f} dB",
                va="center",
                fontsize=8.3,
                color=COL_INK,
            )
        ax4.set_yticks(y_pos)
        ax4.set_yticklabels(labels, fontsize=8.4, color=COL_INK)
        ax4.set_xlim(0.0, max_v * 1.24)
        ax4.set_ylim(-1.15, len(labels) - 0.35)
        ax4.set_xlabel("Magnitude (dB)", fontsize=8.8, color=COL_INK)
        dtx_txt = f"{dtx_res.clipped_ms:.1f} ms" if dtx_res.clipped_ms is not None else "n/a"
        settle_s = f"{duck_res.duck_settle_ms:.0f} ms" if duck_res.duck_settle_ms is not None else "n/a"
        zip_txt = "yes" if duck_res.zipper_click_detected else "no"
        clicky_txt = ""
        if clicky_duck_res is not None:
            clicky_txt = f"  |  Step click: {'yes' if clicky_duck_res.zipper_click_detected else 'no'}"
        ax4.text(
            0.0,
            -0.78,
            f"DTX wake clip: {dtx_txt}  |  Duck settle: {settle_s}  |  Smooth click: {zip_txt}{clicky_txt}",
            fontsize=7.9,
            color=COL_MUTED,
            va="center",
            ha="left",
        )
        ax4.set_title("4. Quality Summary Metrics (dB)", fontsize=10, fontweight="bold", loc="left", pad=8)
        ax4.grid(axis="x", color=COL_GRID, linewidth=0.7)
        ax4.spines["top"].set_visible(False)
        ax4.spines["right"].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=COL_BG)
    plt.close(fig)


def run_self_test(
    out_dir: Path,
    include_impairment_matrix: bool = False,
    local_bin: str | None = None,
    bench_duration_ms: int = 1_000,
) -> int:
    """Run deterministic self-test with synthetic crackles, dropout, DTX clipping, and ducking ramps."""
    logger.info("Running audio quality self-test (out_dir={})", out_dir)
    clean_raw, layout = generate_quality_stimulus(
        duration_s=DEFAULT_DURATION_S,
        sample_rate_hz=SAMPLE_RATE_HZ,
        apply_internal_duck=True,
        duck_target_db=SELFTEST_DUCK_TARGET_DB,
        duck_ramp_ms=SELFTEST_DUCK_RAMP_MS,
    )
    clean = quantize_s16le(clean_raw)

    # Impaired track: 2 crackles, 1 dropout, 12 ms clipped DTX onset, smooth ducking ramp.
    impaired = clean_raw.copy()
    for ts in SELFTEST_CRACKLE_TIMES_S:
        impaired = inject_micro_crackle(impaired, at_s=ts, sample_rate_hz=SAMPLE_RATE_HZ, amplitude=0.28)
    impaired = inject_dropout(
        impaired,
        start_s=SELFTEST_DROPOUT_START_S,
        duration_ms=SELFTEST_DROPOUT_DURATION_MS,
        sample_rate_hz=SAMPLE_RATE_HZ,
    )
    # Clip leading 12 ms of DTX burst onset after silence.
    clip_i0 = int(round(layout.dtx_burst_start_s * SAMPLE_RATE_HZ))
    clip_i1 = clip_i0 + int(round(SELFTEST_DTX_CLIP_MS * SAMPLE_RATE_HZ / 1_000.0))
    impaired[clip_i0:clip_i1] = 0.0
    impaired = quantize_s16le(impaired)

    # Clicky step ducking comparison track.
    clicky_raw, _ = generate_quality_stimulus(
        duration_s=DEFAULT_DURATION_S,
        sample_rate_hz=SAMPLE_RATE_HZ,
        apply_internal_duck=True,
        duck_target_db=SELFTEST_DUCK_TARGET_DB,
        duck_ramp_ms=0.0,
    )
    clicky = quantize_s16le(clicky_raw)

    # Run analyzers.
    clean_glitch, _ = analyze_glitches(
        clean,
        sample_rate_hz=SAMPLE_RATE_HZ,
        segment_start_s=layout.tone_start_s,
        segment_end_s=layout.tone_end_s,
    )
    imp_glitch, imp_hp = analyze_glitches(
        impaired,
        sample_rate_hz=SAMPLE_RATE_HZ,
        segment_start_s=layout.tone_start_s,
        segment_end_s=layout.tone_end_s,
    )
    dtx_clean = analyze_dtx_wake(clean, layout)
    dtx_imp = analyze_dtx_wake(impaired, layout)
    duck_smooth = analyze_ducking_envelope(impaired, layout)
    duck_clicky = analyze_ducking_envelope(clicky, layout)

    # Assert strict self-test criteria.
    if clean_glitch.glitch_count != 0 or clean_glitch.dropout_count != 0:
        raise AssertionError(
            f"Clean track false positives: glitches={clean_glitch.glitch_count}, dropouts={clean_glitch.dropout_count}"
        )
    if imp_glitch.glitch_count != len(SELFTEST_CRACKLE_TIMES_S):
        raise AssertionError(
            f"Expected {len(SELFTEST_CRACKLE_TIMES_S)} crackles, detected {imp_glitch.glitch_count}: {imp_glitch.glitches}"
        )
    for expected_s, event in zip(SELFTEST_CRACKLE_TIMES_S, sorted(imp_glitch.glitches, key=lambda g: g.timestamp_s)):
        err_ms = abs(event.timestamp_s - expected_s) * 1_000.0
        if err_ms > SELFTEST_CRACKLE_TOL_MS:
            raise AssertionError(
                f"Crackle timestamp error {err_ms:.2f} ms > ±{SELFTEST_CRACKLE_TOL_MS} ms "
                f"(expected {expected_s:.3f}s, got {event.timestamp_s:.4f}s)"
            )
    if imp_glitch.dropout_count != 1:
        raise AssertionError(f"Expected 1 dropout, detected {imp_glitch.dropout_count}: {imp_glitch.dropouts}")
    drop = imp_glitch.dropouts[0]
    drop_start_err_ms = abs(drop.start_s - SELFTEST_DROPOUT_START_S) * 1_000.0
    drop_dur_err_ms = abs(drop.duration_ms - SELFTEST_DROPOUT_DURATION_MS)
    if drop_start_err_ms > SELFTEST_DROPOUT_TOL_MS or drop_dur_err_ms > SELFTEST_DROPOUT_TOL_MS:
        raise AssertionError(
            f"Dropout measurement outside ±{SELFTEST_DROPOUT_TOL_MS} ms: "
            f"start_err={drop_start_err_ms:.2f} ms, dur_err={drop_dur_err_ms:.2f} ms"
        )
    if not dtx_imp.burst_detected or dtx_imp.clipped_ms is None:
        raise AssertionError("DTX burst not detected on impaired self-test track")
    dtx_err_ms = abs(dtx_imp.clipped_ms - SELFTEST_DTX_CLIP_MS)
    if dtx_err_ms > SELFTEST_DTX_CLIP_TOL_MS:
        raise AssertionError(
            f"DTX clip error {dtx_err_ms:.2f} ms > ±{SELFTEST_DTX_CLIP_TOL_MS} ms "
            f"(expected {SELFTEST_DTX_CLIP_MS:.1f} ms, got {dtx_imp.clipped_ms:.2f} ms)"
        )
    duck_err_db = abs(duck_smooth.achieved_duck_db - SELFTEST_DUCK_TARGET_DB)
    if duck_err_db > SELFTEST_DUCK_TOL_DB:
        raise AssertionError(
            f"Ducking depth error {duck_err_db:.2f} dB > ±{SELFTEST_DUCK_TOL_DB} dB "
            f"(expected {SELFTEST_DUCK_TARGET_DB:.1f} dB, got {duck_smooth.achieved_duck_db:.2f} dB)"
        )
    if duck_smooth.zipper_click_detected:
        raise AssertionError(f"Smooth ducking ramp falsely flagged zipper click: {duck_smooth.zipper_clicks}")
    if not duck_clicky.zipper_click_detected:
        raise AssertionError("Clicky step ducking failed to trigger zipper-click detector")

    impairment_matrix = None
    if include_impairment_matrix:
        impairment_matrix = run_io_fabric_bench(local_bin=local_bin, duration_ms=bench_duration_ms)

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "audio_quality_report.png"
    json_path = out_dir / "audio_quality_report.json"

    render_quality_report_png(
        out_path=png_path,
        title="Audio Quality Eval — Self-Test (Synthetic Ground Truth)",
        subtitle=(
            f"48 kHz S16LE  |  Clean: 0 FP (SNR {clean_glitch.snr_db:.1f} dB)  |  "
            f"Impaired: {imp_glitch.glitch_count} crackles, {imp_glitch.dropout_count} dropout, "
            f"DTX clip {dtx_imp.clipped_ms:.1f} ms, duck {duck_smooth.achieved_duck_db:.2f} dB"
        ),
        samples=impaired,
        hp_residual=imp_hp,
        layout=layout,
        glitch_res=imp_glitch,
        dtx_res=dtx_imp,
        duck_res=duck_smooth,
        clean_samples=clean,
        clicky_duck_res=duck_clicky,
        impairment_matrix=impairment_matrix,
    )

    duck_smooth_dict = asdict(duck_smooth)
    duck_clicky_dict = asdict(duck_clicky)
    # Keep JSON concise while preserving full summary & events.
    duck_smooth_dict.pop("envelope_times_s", None)
    duck_smooth_dict.pop("envelope_rel_db", None)
    duck_clicky_dict.pop("envelope_times_s", None)
    duck_clicky_dict.pop("envelope_rel_db", None)

    report: dict[str, Any] = {
        "mode": "self-test",
        "passed": True,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "duration_s": DEFAULT_DURATION_S,
        "ground_truth": {
            "crackle_times_s": list(SELFTEST_CRACKLE_TIMES_S),
            "dropout_start_s": SELFTEST_DROPOUT_START_S,
            "dropout_duration_ms": SELFTEST_DROPOUT_DURATION_MS,
            "dtx_clip_ms": SELFTEST_DTX_CLIP_MS,
            "duck_target_db": SELFTEST_DUCK_TARGET_DB,
        },
        "clean": asdict(clean_glitch),
        "impaired": asdict(imp_glitch),
        "dtx_clean": asdict(dtx_clean),
        "dtx_impaired": asdict(dtx_imp),
        "ducking_smooth": duck_smooth_dict,
        "ducking_clicky": duck_clicky_dict,
        "impairment_matrix": impairment_matrix,
        "artifacts": {"png": str(png_path), "json": str(json_path)},
    }
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    logger.info("Self-test PASSED")
    logger.info(
        "  Clean:    {} glitches, {} dropouts, SNR={:.1f} dB, THD+N={:.1f} dB ({:.4f}%)",
        clean_glitch.glitch_count,
        clean_glitch.dropout_count,
        clean_glitch.snr_db,
        clean_glitch.thdn_db,
        clean_glitch.thdn_pct,
    )
    logger.info(
        "  Impaired: {} glitches ({}), {} dropout ({:.2f} ms @ {:.4f}s), DTX clip={:.2f} ms, duck={:.2f} dB",
        imp_glitch.glitch_count,
        ", ".join(f"{g.timestamp_s:.4f}s (+{g.peak_residual_db:.1f}dB)" for g in imp_glitch.glitches),
        imp_glitch.dropout_count,
        drop.duration_ms,
        drop.start_s,
        dtx_imp.clipped_ms,
        duck_smooth.achieved_duck_db,
    )
    logger.info("  Wrote {} and {}", png_path, json_path)
    return 0


def run_live(args: argparse.Namespace) -> int:
    """Play stimulus via `pw-play`, capture via `io-fabric capture-wav`, and analyze."""
    bin_path = resolve_local_bin(args.local_bin)
    pw_play = shutil.which("pw-play")
    if not pw_play:
        raise FileNotFoundError("`pw-play` not found in PATH (required for --live playback)")

    duration_s = float(args.duration_s)
    if duration_s < 6.0:
        raise ValueError(f"--duration-s must be >= 6.0 for live quality stimulus, got {duration_s}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stim_raw, layout = generate_quality_stimulus(
        duration_s=duration_s,
        sample_rate_hz=SAMPLE_RATE_HZ,
        apply_internal_duck=False,
    )
    capture_ms = int(round((duration_s + 1.0) * 1_000.0))

    with tempfile.TemporaryDirectory(prefix="io-fabric-audio-eval-") as td:
        td_path = Path(td)
        stim_wav = td_path / "stimulus.wav"
        cap_wav = Path(args.capture_wav) if args.capture_wav else (out_dir / "live_capture.wav")
        write_wav_s16le(stim_wav, stim_raw, sample_rate_hz=SAMPLE_RATE_HZ, channels=2)

        cap_cmd = [
            bin_path,
            "capture-wav",
            "--out",
            str(cap_wav),
            "--duration-ms",
            str(capture_ms),
            "--json",
        ]
        if args.system_audio:
            cap_cmd.append("--system-audio")
        if args.loopback_device:
            cap_cmd.extend(["--device", args.loopback_device])

        play_cmd = [pw_play]
        if args.sink:
            play_cmd.extend(["--target", args.sink])
        play_cmd.append(str(stim_wav))

        duck_engaged = False
        cap_proc: subprocess.Popen[str] | None = None
        play_proc: subprocess.Popen[str] | None = None
        try:
            logger.info("Starting capture: {}", " ".join(cap_cmd))
            cap_proc = subprocess.Popen(cap_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            time.sleep(0.25)

            t_play_start = time.monotonic()
            logger.info("Starting playback: {}", " ".join(play_cmd))
            play_proc = subprocess.Popen(play_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

            if args.duck_peer:
                # Wait until ducking transition time inside steady trailing tone.
                wait_down = max(0.0, layout.duck_start_s - (time.monotonic() - t_play_start))
                time.sleep(wait_down)
                logger.info("Engaging live duck on peer {} (-60 = -6.0 dB)", args.duck_peer)
                _run_checked([bin_path, "duck", args.duck_peer, "-60"], timeout_s=10.0, label="io-fabric duck -60")
                duck_engaged = True

                wait_up = max(0.0, layout.duck_hold_end_s - (time.monotonic() - t_play_start))
                time.sleep(wait_up)
                logger.info("Restoring live gain on peer {} (0 = unity)", args.duck_peer)
                _run_checked([bin_path, "duck", args.duck_peer, "0"], timeout_s=10.0, label="io-fabric duck 0")
                duck_engaged = False

            play_out, play_err = play_proc.communicate(timeout=duration_s + 10.0)
            if play_proc.returncode != 0:
                raise RuntimeError(
                    f"pw-play exited with code {play_proc.returncode}\n"
                    f"stdout: {play_out.strip()}\nstderr: {play_err.strip()}"
                )

            cap_out, cap_err = cap_proc.communicate(timeout=10.0)
            if cap_proc.returncode != 0:
                raise RuntimeError(
                    f"io-fabric capture-wav exited with code {cap_proc.returncode}\n"
                    f"stdout: {cap_out.strip()}\nstderr: {cap_err.strip()}"
                )
            capture_meta = _parse_json_output(cap_out, "io-fabric capture-wav")
        finally:
            if duck_engaged and args.duck_peer:
                try:
                    logger.warning("Finally block: restoring peer {} duck gain to 0", args.duck_peer)
                    _run_checked([bin_path, "duck", args.duck_peer, "0"], timeout_s=10.0, label="io-fabric duck restore")
                except Exception as exc:  # noqa: BLE001
                    logger.error("Failed to restore duck gain for peer {}: {}", args.duck_peer, exc)
            if play_proc is not None:
                _terminate_proc(play_proc)
            if cap_proc is not None:
                _terminate_proc(cap_proc)

    captured_raw, cap_sr = read_wav_mono_f64(cap_wav)
    if cap_sr != SAMPLE_RATE_HZ:
        raise ValueError(f"Expected {SAMPLE_RATE_HZ} Hz capture WAV, got {cap_sr} Hz from {cap_wav}")

    aligned, shift_ms = align_capture_to_stimulus(captured_raw, stim_raw, sample_rate_hz=SAMPLE_RATE_HZ)
    glitch_res, hp_res = analyze_glitches(
        aligned,
        sample_rate_hz=SAMPLE_RATE_HZ,
        segment_start_s=layout.tone_start_s,
        segment_end_s=layout.tone_end_s,
    )
    dtx_res = analyze_dtx_wake(aligned, layout)
    duck_res = analyze_ducking_envelope(aligned, layout)

    impairment_matrix = None
    if args.impairment_matrix:
        impairment_matrix = run_io_fabric_bench(local_bin=bin_path, duration_ms=args.bench_duration_ms)

    png_path = out_dir / "audio_quality_report.png"
    json_path = out_dir / "audio_quality_report.json"
    render_quality_report_png(
        out_path=png_path,
        title=f"Audio Quality Eval — Live Capture ({args.loopback_device or 'default'})",
        subtitle=(
            f"Aligned shift {shift_ms:+.1f} ms  |  {glitch_res.glitch_count} crackles, "
            f"{glitch_res.dropout_count} dropouts  |  SNR {glitch_res.snr_db:.1f} dB, "
            f"DTX clip {dtx_res.clipped_ms if dtx_res.clipped_ms is not None else 'n/a'} ms"
        ),
        samples=aligned,
        hp_residual=hp_res,
        layout=layout,
        glitch_res=glitch_res,
        dtx_res=dtx_res,
        duck_res=duck_res,
        impairment_matrix=impairment_matrix,
    )

    duck_dict = asdict(duck_res)
    duck_dict.pop("envelope_times_s", None)
    duck_dict.pop("envelope_rel_db", None)
    report: dict[str, Any] = {
        "mode": "live",
        "capture_wav": str(cap_wav),
        "capture_meta": capture_meta,
        "alignment_shift_ms": shift_ms,
        "duck_peer": args.duck_peer,
        "glitch_analysis": asdict(glitch_res),
        "dtx_wake": asdict(dtx_res),
        "ducking": duck_dict,
        "impairment_matrix": impairment_matrix,
        "artifacts": {"png": str(png_path), "json": str(json_path)},
    }
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info("Live eval complete. Wrote {} and {}", png_path, json_path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audio crackle/glitch detector, DTX wake, ducking-ramp & impairment matrix eval."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-test", action="store_true", help="Run synthetic ground-truth self-test")
    mode.add_argument("--live", action="store_true", help="Play stimulus via pw-play and analyze live capture")

    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/audio-quality-eval"), help="Output directory")
    parser.add_argument("--impairment-matrix", action="store_true", help="Run `io-fabric bench --json` and include matrix")
    parser.add_argument("--bench-duration-ms", type=int, default=1_000, help="Duration ms passed to `io-fabric bench`")
    parser.add_argument("--local-bin", default=None, help="Explicit path to `io-fabric` executable")

    # Live mode options
    parser.add_argument("--loopback-device", default="io-fabric-mic", help="Capture device substring for capture-wav")
    parser.add_argument("--sink", default=None, help="Optional PipeWire sink target for `pw-play`")
    parser.add_argument("--capture-wav", default=None, help="Optional output path for live capture WAV")
    parser.add_argument("--system-audio", action="store_true", help="Pass --system-audio to capture-wav")
    parser.add_argument("--duck-peer", default=None, help="Peer ID to duck (-60) and restore (0) during live tone")
    parser.add_argument("--duration-s", type=float, default=8.0, help="Live stimulus duration in seconds (>= 6.0)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test(
            out_dir=args.out_dir,
            include_impairment_matrix=args.impairment_matrix,
            local_bin=args.local_bin,
            bench_duration_ms=args.bench_duration_ms,
        )
    if args.live:
        return run_live(args)
    if args.impairment_matrix:
        matrix = run_io_fabric_bench(local_bin=args.local_bin, duration_ms=args.bench_duration_ms)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_json = args.out_dir / "impairment_matrix.json"
        out_json.write_text(json.dumps(matrix, indent=2) + "\n", encoding="utf-8")
        logger.info("Wrote impairment matrix JSON: {}", out_json)
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
