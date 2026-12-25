#!/usr/bin/env -S uv run --no-project --python 3.14 --with numpy --with scipy --with matplotlib --with loguru
"""Automated Chirp + GCC-PHAT Cross-Correlation + Spectrogram A/V Latency Eval.

Modes:
  --self-test   Synthesise known-delay reference, digital, and acoustic tracks,
                verify GCC-PHAT accuracy within 0.25 ms, and render a test PNG.
  --live        Run 7-sample SSH clock sync, query Linux PipeWire & Mac CoreAudio
                reported latencies, simultaneously capture + play stimulus,
                compute delays, and write PNG + JSON reports.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import shlex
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
STIMULUS_DURATION_S = 2.5
STIMULUS_SAMPLES = int(round(SAMPLE_RATE_HZ * STIMULUS_DURATION_S))  # 120_000

# Stimulus segment layout (milliseconds)
PRE_SILENCE_MS = 300.0
BURST_DURATION_MS = 10.0
CHIRP_DURATION_MS = 500.0
INTER_CHIRP_SILENCE_MS = 250.0
CHIRP_F0_HZ = 200.0
CHIRP_F1_HZ = 6_000.0
CHIRP_FADE_MS = 5.0
CHIRP_PEAK = 0.7
BURST_PEAK = 0.85

# Analysis defaults
PHAT_BAND_HZ = (150.0, 7_500.0)
PHAT_TAPER_LOW_HZ = 50.0
PHAT_TAPER_HIGH_HZ = 500.0
MIN_PEAK_SNR = 10.0

# Self-test ground-truth delays
SELFTEST_SW_DELAY_MS = 38.5
SELFTEST_BT_AIR_DELAY_MS = 247.5
SELFTEST_ACOUSTIC_DELAY_MS = SELFTEST_SW_DELAY_MS + SELFTEST_BT_AIR_DELAY_MS
SELFTEST_TOLERANCE_MS = 0.25
SELFTEST_DURATION_S = 3.5
SELFTEST_NOISE_SNR_DB = 24.0
SELFTEST_LOWPASS_HZ = 7_500.0
DEFAULT_SELFTEST_PNG = Path("/tmp/av-eval-selftest.png")

# Colour palette (clean editorial, high contrast on white)
COL_BG = "#FFFFFF"
COL_INK = "#18181B"
COL_MUTED = "#52525B"
COL_GRID = "#E4E4E7"
COL_LINUX = "#1D4ED8"
COL_DIGITAL = "#0F766E"
COL_ACOUSTIC = "#C2410C"
COL_REPORTED = "#64748B"
COL_RESIDUAL = "#B91C1C"
COL_BT_BAND = "#DBEAFE"

# Self-contained macOS CoreAudio latency probe run remotely via `python3 -`.
MAC_COREAUDIO_PROBE_SCRIPT = r"""
import ctypes
import ctypes.util
import json
import sys

def fourcc(code: str) -> int:
    b = code.encode("ascii")
    return (b[0] << 24) | (b[1] << 16) | (b[2] << 8) | b[3]

class AudioObjectPropertyAddress(ctypes.Structure):
    _fields_ = [
        ("mSelector", ctypes.c_uint32),
        ("mScope", ctypes.c_uint32),
        ("mElement", ctypes.c_uint32),
    ]

kAudioObjectSystemObject = 1
kAudioObjectPropertyScopeGlobal = fourcc("glob")
kAudioObjectPropertyScopeOutput = fourcc("outp")
kAudioObjectPropertyElementMain = 0

kAudioHardwarePropertyDevices = fourcc("dev#")
kAudioHardwarePropertyDefaultOutputDevice = fourcc("dOut")
kAudioObjectPropertyName = fourcc("lnam")
kAudioDevicePropertyNominalSampleRate = fourcc("nsrt")
kAudioDevicePropertyLatency = fourcc("ltnc")
kAudioDevicePropertySafetyOffset = fourcc("saft")
kAudioDevicePropertyBufferFrameSize = fourcc("bsiz")
kAudioDevicePropertyStreams = fourcc("stm#")
kAudioStreamPropertyLatency = fourcc("slat")

ca = ctypes.CDLL("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")

ca.AudioObjectGetPropertyDataSize.argtypes = [
    ctypes.c_uint32,
    ctypes.POINTER(AudioObjectPropertyAddress),
    ctypes.c_uint32,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint32),
]
ca.AudioObjectGetPropertyDataSize.restype = ctypes.c_int32

ca.AudioObjectGetPropertyData.argtypes = [
    ctypes.c_uint32,
    ctypes.POINTER(AudioObjectPropertyAddress),
    ctypes.c_uint32,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_void_p,
]
ca.AudioObjectGetPropertyData.restype = ctypes.c_int32

kCFStringEncodingUTF8 = 0x08000100
cf.CFStringGetLength.argtypes = [ctypes.c_void_p]
cf.CFStringGetLength.restype = ctypes.c_long
cf.CFStringGetMaximumSizeForEncoding.argtypes = [ctypes.c_long, ctypes.c_uint32]
cf.CFStringGetMaximumSizeForEncoding.restype = ctypes.c_long
cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
cf.CFStringGetCString.restype = ctypes.c_bool
cf.CFRelease.argtypes = [ctypes.c_void_p]
cf.CFRelease.restype = None

def get_prop_data(obj_id: int, selector: int, scope: int, out_buf):
    addr = AudioObjectPropertyAddress(selector, scope, kAudioObjectPropertyElementMain)
    size = ctypes.c_uint32(ctypes.sizeof(out_buf))
    st = ca.AudioObjectGetPropertyData(obj_id, ctypes.byref(addr), 0, None, ctypes.byref(size), ctypes.byref(out_buf))
    if st != 0:
        raise OSError(f"CoreAudio status {st} for obj={obj_id} sel={selector:#x} scope={scope:#x}")
    return out_buf

def get_prop_array(obj_id: int, selector: int, scope: int, elem_type):
    addr = AudioObjectPropertyAddress(selector, scope, kAudioObjectPropertyElementMain)
    size = ctypes.c_uint32(0)
    st = ca.AudioObjectGetPropertyDataSize(obj_id, ctypes.byref(addr), 0, None, ctypes.byref(size))
    if st != 0:
        return []
    count = size.value // ctypes.sizeof(elem_type)
    if count == 0:
        return []
    arr = (elem_type * count)()
    st = ca.AudioObjectGetPropertyData(obj_id, ctypes.byref(addr), 0, None, ctypes.byref(size), ctypes.byref(arr))
    if st != 0:
        return []
    return list(arr)

def get_cfstring(obj_id: int, selector: int) -> str:
    ptr = ctypes.c_void_p()
    get_prop_data(obj_id, selector, kAudioObjectPropertyScopeGlobal, ptr)
    if not ptr.value:
        return ""
    try:
        length = cf.CFStringGetLength(ptr)
        max_bytes = cf.CFStringGetMaximumSizeForEncoding(length, kCFStringEncodingUTF8) + 1
        buf = ctypes.create_string_buffer(max(max_bytes, 1))
        ok = cf.CFStringGetCString(ptr, buf, max_bytes, kCFStringEncodingUTF8)
        return buf.value.decode("utf-8", errors="replace") if ok else ""
    finally:
        cf.CFRelease(ptr)

def get_u32(obj_id: int, selector: int, scope: int) -> int | None:
    try:
        return int(get_prop_data(obj_id, selector, scope, ctypes.c_uint32(0)).value)
    except OSError:
        return None

def get_f64(obj_id: int, selector: int, scope: int) -> float | None:
    try:
        return float(get_prop_data(obj_id, selector, scope, ctypes.c_double(0.0)).value)
    except OSError:
        return None

target = sys.argv[1] if len(sys.argv) > 1 else ""
target_l = target.lower()

device_ids = get_prop_array(kAudioObjectSystemObject, kAudioHardwarePropertyDevices, kAudioObjectPropertyScopeGlobal, ctypes.c_uint32)
default_out = get_u32(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultOutputDevice, kAudioObjectPropertyScopeGlobal)

chosen_id = None
chosen_name = ""
matched_requested = False

for dev_id in device_ids:
    out_streams = get_prop_array(dev_id, kAudioDevicePropertyStreams, kAudioObjectPropertyScopeOutput, ctypes.c_uint32)
    if not out_streams:
        continue
    try:
        name = get_cfstring(dev_id, kAudioObjectPropertyName)
    except OSError:
        continue
    if target_l and target_l in name.lower():
        chosen_id = dev_id
        chosen_name = name
        matched_requested = True
        break

if chosen_id is None and default_out is not None:
    chosen_id = default_out
    try:
        chosen_name = get_cfstring(default_out, kAudioObjectPropertyName)
    except OSError:
        chosen_name = f"device-{default_out}"

if chosen_id is None:
    print(json.dumps({"ok": False, "error": "No CoreAudio output device found"}))
    sys.exit(0)

sample_rate = get_f64(chosen_id, kAudioDevicePropertyNominalSampleRate, kAudioObjectPropertyScopeGlobal)
device_latency = get_u32(chosen_id, kAudioDevicePropertyLatency, kAudioObjectPropertyScopeOutput) or 0
safety_offset = get_u32(chosen_id, kAudioDevicePropertySafetyOffset, kAudioObjectPropertyScopeOutput) or 0
buffer_frame_size = (
    get_u32(chosen_id, kAudioDevicePropertyBufferFrameSize, kAudioObjectPropertyScopeOutput)
    or get_u32(chosen_id, kAudioDevicePropertyBufferFrameSize, kAudioObjectPropertyScopeGlobal)
    or 0
)

out_streams = get_prop_array(chosen_id, kAudioDevicePropertyStreams, kAudioObjectPropertyScopeOutput, ctypes.c_uint32)
stream_latencies = []
for sid in out_streams:
    sl = get_u32(sid, kAudioStreamPropertyLatency, kAudioObjectPropertyScopeGlobal)
    if sl is not None:
        stream_latencies.append(sl)
stream_latency = max(stream_latencies) if stream_latencies else 0

total_frames = device_latency + safety_offset + buffer_frame_size + stream_latency
reported_ms = (total_frames / sample_rate * 1000.0) if (sample_rate and sample_rate > 0) else None

print(json.dumps({
    "ok": reported_ms is not None,
    "device_id": int(chosen_id),
    "device_name": chosen_name,
    "requested_device": target,
    "matched_requested": matched_requested,
    "sample_rate_hz": sample_rate,
    "device_latency_frames": device_latency,
    "safety_offset_frames": safety_offset,
    "buffer_frame_size_frames": buffer_frame_size,
    "stream_latency_frames": stream_latency,
    "total_frames": total_frames,
    "mac_coreaudio_reported_latency_ms": reported_ms,
}))
"""


@dataclass(slots=True)
class ClockSyncResult:
    """7-sample SSH RTT midpoint clock offset estimate."""

    samples: list[dict[str, float]]
    clock_offset_ms: float
    clock_uncertainty_ms: float
    min_rtt_ms: float
    median_rtt_ms: float


@dataclass(slots=True)
class TrackPlotData:
    """Processed audio and GCC-PHAT window for one track."""

    label: str
    colour: str
    samples: np.ndarray
    sample_rate_hz: int
    onset_in_wav_ms: float
    display_offset_ms: float  # onset relative to Linux onset (0.0 ms)
    peak_snr: float
    lags_ms: np.ndarray
    cc: np.ndarray
    delta_annotation: str


def generate_stimulus(sample_rate_hz: int = SAMPLE_RATE_HZ) -> np.ndarray:
    """Generate the deterministic 2.5 s 48 kHz impulse + dual log-chirp stimulus.

    Layout:
      0..300 ms:    silence
      300..310 ms:  10 ms Hann-windowed deterministic broadband burst
      310..810 ms:  500 ms log chirp 200 -> 6000 Hz (5 ms Hann fade, peak 0.7)
      810..1060 ms: 250 ms silence
      1060..1560 ms: 2nd 500 ms log chirp 200 -> 6000 Hz (5 ms Hann fade, peak 0.7)
      1560..2500 ms: 940 ms silence
    """
    total_samples = int(round(STIMULUS_DURATION_S * sample_rate_hz))
    out = np.zeros(total_samples, dtype=np.float64)

    def ms_to_samples(ms: float) -> int:
        return int(round(ms * sample_rate_hz / 1_000.0))

    burst_start = ms_to_samples(PRE_SILENCE_MS)
    burst_len = ms_to_samples(BURST_DURATION_MS)
    rng = np.random.default_rng(20_261_225)
    burst = rng.standard_normal(burst_len)
    # Normalise before windowing so the peak stays crisp and deterministic.
    burst /= max(float(np.max(np.abs(burst))), 1e-12)
    burst *= np.hanning(burst_len)
    burst *= BURST_PEAK / max(float(np.max(np.abs(burst))), 1e-12)
    out[burst_start : burst_start + burst_len] = burst

    chirp_len = ms_to_samples(CHIRP_DURATION_MS)
    fade_len = ms_to_samples(CHIRP_FADE_MS)
    t_chirp = np.arange(chirp_len, dtype=np.float64) / float(sample_rate_hz)
    window = np.ones(chirp_len, dtype=np.float64)
    fade_hann = np.hanning(2 * fade_len)
    window[:fade_len] = fade_hann[:fade_len]
    window[-fade_len:] = fade_hann[fade_len:]

    chirp_up = sp_signal.chirp(
        t_chirp,
        f0=CHIRP_F0_HZ,
        t1=CHIRP_DURATION_MS / 1_000.0,
        f1=CHIRP_F1_HZ,
        method="logarithmic",
    ) * window
    chirp_up *= CHIRP_PEAK / max(float(np.max(np.abs(chirp_up))), 1e-12)

    # Descending second chirp (6000 -> 200 Hz) is orthogonal to the ascending chirp,
    # eliminating +/- 750 ms GCC-PHAT sidelobe aliasing in reverberant acoustic captures.
    chirp_down = sp_signal.chirp(
        t_chirp,
        f0=CHIRP_F1_HZ,
        t1=CHIRP_DURATION_MS / 1_000.0,
        f1=CHIRP_F0_HZ,
        method="logarithmic",
    ) * window
    chirp_down *= CHIRP_PEAK / max(float(np.max(np.abs(chirp_down))), 1e-12)

    chirp1_start = burst_start + burst_len
    out[chirp1_start : chirp1_start + chirp_len] = chirp_up

    chirp2_start = chirp1_start + chirp_len + ms_to_samples(INTER_CHIRP_SILENCE_MS)
    out[chirp2_start : chirp2_start + chirp_len] = chirp_down

    return out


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
    if channels == 2:
        pcm = np.column_stack((pcm_mono, pcm_mono)).reshape(-1)
    else:
        pcm = pcm_mono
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


def _bandpass_weight(freqs_hz: np.ndarray, band_hz: tuple[float, float]) -> np.ndarray:
    """Smooth raised-cosine bandpass weight preserving flat phase inside band_hz."""
    f_low, f_high = band_hz
    f_low_stop = max(0.0, f_low - PHAT_TAPER_LOW_HZ)
    f_high_stop = f_high + PHAT_TAPER_HIGH_HZ
    weights = np.zeros_like(freqs_hz, dtype=np.float64)

    pass_mask = (freqs_hz >= f_low) & (freqs_hz <= f_high)
    weights[pass_mask] = 1.0

    low_taper = (freqs_hz >= f_low_stop) & (freqs_hz < f_low)
    if np.any(low_taper) and f_low > f_low_stop:
        u = (freqs_hz[low_taper] - f_low_stop) / (f_low - f_low_stop)
        weights[low_taper] = 0.5 * (1.0 - np.cos(np.pi * u))

    high_taper = (freqs_hz > f_high) & (freqs_hz <= f_high_stop)
    if np.any(high_taper) and f_high_stop > f_high:
        u = (f_high_stop - freqs_hz[high_taper]) / (f_high_stop - f_high)
        weights[high_taper] = 0.5 * (1.0 - np.cos(np.pi * u))

    return weights


def gcc_phat_delay_ms(
    reference: np.ndarray,
    captured: np.ndarray,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    max_lag_ms: float | None = None,
    band_hz: tuple[float, float] | None = PHAT_BAND_HZ,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Compute subsample delay (ms) of `captured` relative to `reference` via GCC-PHAT.

    Positive lag `k` means `captured[t + k] ≈ reference[t]`.

    Returns:
      (delay_ms, peak_snr, lags_ms_window, cc_window)
    """
    ref = np.asarray(reference, dtype=np.float64)
    cap = np.asarray(captured, dtype=np.float64)
    if ref.size == 0 or cap.size == 0:
        raise ValueError("Cannot compute GCC-PHAT on an empty signal")

    min_len = ref.size + cap.size - 1
    nfft = 1 << (min_len - 1).bit_length()

    ref_fft = np.fft.rfft(ref, n=nfft)
    cap_fft = np.fft.rfft(cap, n=nfft)
    cross_spec = cap_fft * np.conj(ref_fft)

    mag = np.abs(cross_spec)
    max_mag = float(np.max(mag))
    if max_mag <= 0.0:
        raise ValueError("Cannot compute GCC-PHAT on a completely silent signal")

    denom = mag + 1e-12 * max_mag
    weighted = cross_spec / denom

    if band_hz is not None:
        freqs = np.fft.rfftfreq(nfft, d=1.0 / float(sample_rate_hz))
        weighted = weighted * _bandpass_weight(freqs, band_hz)

    cc_full = np.fft.irfft(weighted, n=nfft)
    cc_shifted = np.fft.fftshift(cc_full)
    lags = np.arange(-(nfft // 2), nfft // 2, dtype=np.int64)

    # Search non-negative lags inside the valid capture range.
    center = nfft // 2
    max_possible_lag = min(cap.size - 1, (nfft // 2) - 1)
    if max_lag_ms is not None:
        if max_lag_ms <= 0.0:
            raise ValueError(f"max_lag_ms must be positive, got {max_lag_ms}")
        req_lag = int(round(max_lag_ms * sample_rate_hz / 1_000.0))
        max_lag_samples = min(req_lag, max_possible_lag)
    else:
        max_lag_samples = max_possible_lag

    search_start = center
    search_end = center + max_lag_samples + 1  # exclusive
    cc_window = cc_shifted[search_start:search_end].astype(np.float64)
    lags_window = lags[search_start:search_end]
    lags_ms_window = lags_window.astype(np.float64) * 1_000.0 / float(sample_rate_hz)

    if cc_window.size == 0:
        raise ValueError("GCC-PHAT search window is empty")

    peak_local_idx = int(np.argmax(cc_window))
    peak_idx = search_start + peak_local_idx
    peak_val = float(cc_shifted[peak_idx])

    # 3-point parabolic subsample interpolation.
    delta = 0.0
    if 0 < peak_idx < cc_shifted.size - 1:
        y_m1 = float(cc_shifted[peak_idx - 1])
        y_0 = peak_val
        y_p1 = float(cc_shifted[peak_idx + 1])
        curv = y_m1 - 2.0 * y_0 + y_p1
        if abs(curv) > 1e-18:
            raw_delta = 0.5 * (y_m1 - y_p1) / curv
            delta = float(np.clip(raw_delta, -0.5, 0.5))

    delay_samples = float(lags[peak_idx]) + delta
    delay_ms = delay_samples * 1_000.0 / float(sample_rate_hz)

    # Robust peak-to-median/MAD SNR excluding +/- 5 ms around the peak.
    guard_samples = max(1, int(round(0.005 * sample_rate_hz)))
    bg_mask = np.ones(cc_window.size, dtype=bool)
    lo = max(0, peak_local_idx - guard_samples)
    hi = min(cc_window.size, peak_local_idx + guard_samples + 1)
    bg_mask[lo:hi] = False
    bg = cc_window[bg_mask] if np.any(bg_mask) else cc_window
    med = float(np.median(bg))
    mad = float(np.median(np.abs(bg - med)))
    robust_sigma = 1.4826 * mad
    peak_snr = (peak_val - med) / max(robust_sigma, 1e-12)

    return delay_ms, float(peak_snr), lags_ms_window, cc_window


def delay_signal(
    sig: np.ndarray,
    delay_ms: float,
    total_samples: int,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> np.ndarray:
    """Place `sig` into a zero-padded buffer delayed by `delay_ms` (exact FFT shift for fractional)."""
    shift_samples = delay_ms * sample_rate_hz / 1_000.0
    int_shift = int(round(shift_samples))
    frac_shift = shift_samples - int_shift

    if abs(frac_shift) < 1e-9:
        shifted = sig
    else:
        nfft = 1 << max(1, (sig.size + 64 - 1).bit_length())
        spec = np.fft.rfft(sig, n=nfft)
        freqs = np.fft.rfftfreq(nfft, d=1.0)
        shifted = np.fft.irfft(spec * np.exp(-2j * np.pi * freqs * frac_shift), n=nfft)[: sig.size]

    out = np.zeros(total_samples, dtype=np.float64)
    dst_start = max(0, int_shift)
    src_start = max(0, -int_shift)
    copy_len = min(shifted.size - src_start, total_samples - dst_start)
    if copy_len > 0:
        out[dst_start : dst_start + copy_len] = shifted[src_start : src_start + copy_len]
    return out


def _add_noise_at_snr(sig: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add deterministic zero-mean Gaussian noise at the requested SNR (dB) vs active RMS."""
    active = sig[np.abs(sig) > 1e-4]
    sig_rms = float(np.sqrt(np.mean((active if active.size > 0 else sig) ** 2)))
    noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    return sig + rng.normal(0.0, noise_rms, size=sig.size)


def _format_ms(val: float | None, signed: bool = False) -> str:
    if val is None:
        return "n/a"
    return f"{val:+.2f} ms" if signed else f"{val:.2f} ms"


def render_report_png(
    out_path: Path,
    title: str,
    subtitle: str,
    tracks: list[TrackPlotData],
    metrics: dict[str, Any],
    xlim_ms: tuple[float, float] = (-100.0, 2_050.0),
) -> None:
    """Render stacked spectrograms, GCC-PHAT peaks, and latency budget breakdown PNG."""
    n_spec = len(tracks)
    fig = plt.figure(figsize=(13.5, 5.1 + 2.4 * n_spec), dpi=180, facecolor=COL_BG)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.edgecolor": "#D4D4D8",
            "axes.linewidth": 0.8,
            "xtick.color": COL_MUTED,
            "ytick.color": COL_MUTED,
            "text.color": COL_INK,
        }
    )

    height_ratios = [1.0] * n_spec + [1.15, 1.35]
    gs = gridspec.GridSpec(
        n_spec + 2,
        2,
        width_ratios=[46, 1],
        height_ratios=height_ratios,
        hspace=0.68,
        wspace=0.03,
        left=0.19,
        right=0.925,
        top=0.875,
        bottom=0.06,
    )

    fig.text(0.19, 0.96, title, fontsize=15, fontweight="bold", color=COL_INK, ha="left", va="top")
    fig.text(0.19, 0.924, subtitle, fontsize=9.3, color=COL_MUTED, ha="left", va="top")

    # 1. Stacked Spectrograms aligned so Linux onset sits at t = 0 ms.
    spec_axes: list[plt.Axes] = []
    last_pcm = None
    for idx, track in enumerate(tracks):
        ax = fig.add_subplot(gs[idx, 0], sharex=spec_axes[0] if spec_axes else None)
        spec_axes.append(ax)

        freqs, times_s, sxx = sp_signal.spectrogram(
            track.samples,
            fs=track.sample_rate_hz,
            window="hann",
            nperseg=512,
            noverlap=384,
            scaling="spectrum",
        )
        # Shift time axis so Linux onset = 0 ms.
        ref_zero_ms = track.onset_in_wav_ms - track.display_offset_ms
        times_rel_ms = times_s * 1_000.0 - ref_zero_ms

        freq_mask = freqs <= 8_000.0
        sxx_db = 10.0 * np.log10(np.maximum(sxx[freq_mask, :], 1e-12))
        last_pcm = ax.pcolormesh(
            times_rel_ms,
            freqs[freq_mask] / 1_000.0,
            sxx_db,
            shading="auto",
            cmap="magma",
            vmin=-80.0,
            vmax=-5.0,
            rasterized=True,
        )

        # Reference vertical line at Linux onset (0 ms) and measured track onset.
        ax.axvline(0.0, color="#FFFFFF", linestyle=":", linewidth=1.0, alpha=0.7)
        ax.axvline(
            track.display_offset_ms,
            color="#38BDF8" if idx == 0 else "#FDE047",
            linestyle="--",
            linewidth=1.6,
        )
        ax.set_ylabel("Freq (kHz)", fontsize=9, color=COL_INK)
        ax.set_ylim(0.0, 8.0)
        ax.set_xlim(*xlim_ms)
        ax.set_title(
            f"{track.label}   |   {track.delta_annotation}   (GCC-PHAT SNR {track.peak_snr:,.0f}x)",
            fontsize=10,
            fontweight="bold",
            color=COL_INK,
            loc="left",
            pad=5,
        )
        if idx < n_spec - 1:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Time relative to Linux onset (ms)", fontsize=9, color=COL_INK)

    if last_pcm is not None:
        cax = fig.add_subplot(gs[:n_spec, 1])
        cbar = fig.colorbar(last_pcm, cax=cax)
        cbar.set_label("Power (dB)", fontsize=8.5, color=COL_MUTED)
        cbar.ax.tick_params(labelsize=8, colors=COL_MUTED)

    # 2. GCC-PHAT Cross-Correlation Peaks (zoomed around detected lags).
    ax_cc = fig.add_subplot(gs[n_spec, 0])
    min_onset = min(t.onset_in_wav_ms for t in tracks)
    max_onset = max(t.onset_in_wav_ms for t in tracks)
    zoom_lo = min_onset - 18.0 if min_onset < 45.0 else min_onset - 45.0
    zoom_hi = max_onset + 55.0

    for track in tracks:
        mask = (track.lags_ms >= zoom_lo) & (track.lags_ms <= zoom_hi)
        lags_z = track.lags_ms[mask]
        cc_z = track.cc[mask]
        peak_abs = max(float(np.max(np.abs(cc_z))), 1e-12)
        cc_norm = cc_z / peak_abs
        ax_cc.plot(
            lags_z,
            cc_norm,
            color=track.colour,
            linewidth=1.35,
            label=f"{track.label}: {track.onset_in_wav_ms:.2f} ms",
        )
        ax_cc.axvline(track.onset_in_wav_ms, color=track.colour, linestyle="--", linewidth=0.9, alpha=0.65)
        ax_cc.annotate(
            f"{track.onset_in_wav_ms:.2f} ms\nSNR {track.peak_snr:,.0f}x",
            xy=(track.onset_in_wav_ms, 1.0),
            xytext=(5, -2),
            textcoords="offset points",
            fontsize=7.7,
            fontweight="bold",
            color=track.colour,
            va="top",
        )

    ax_cc.set_xlim(zoom_lo, zoom_hi)
    ax_cc.set_ylim(-0.25, 1.24)
    ax_cc.grid(True, axis="y", color=COL_GRID, linewidth=0.7)
    ax_cc.spines["top"].set_visible(False)
    ax_cc.spines["right"].set_visible(False)
    ax_cc.set_ylabel("Normalised\nPHAT corr.", fontsize=9, color=COL_INK)
    ax_cc.set_xlabel("Lag inside capture WAV (ms)", fontsize=9, color=COL_INK)
    ax_cc.set_title("GCC-PHAT Cross-Correlation Peaks (150 Hz–7.5 kHz bandpass)", fontsize=10, fontweight="bold", loc="left", pad=20)
    ax_cc.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=len(tracks),
        frameon=False,
        fontsize=7.6,
        handlelength=1.4,
        columnspacing=1.2,
    )

    # 3. Latency Budget Breakdown horizontal bars.
    ax_bar = fig.add_subplot(gs[n_spec + 1, 0])
    budget_rows: list[tuple[str, float, str]] = []

    sw_delay = metrics.get("io_fabric_sw_delay_ms")
    bt_delay = metrics.get("bluetooth_air_delay_ms")
    total_delay = metrics.get("total_audio_delay_ms")
    is_loopback = bool(metrics.get("acoustic_loopback_mode"))
    linux_rep = metrics.get("linux_reported_sink_latency_ms")
    mac_rep = metrics.get("mac_coreaudio_reported_latency_ms")
    residual = metrics.get("residual_av_lipsync_error_ms")

    if sw_delay is not None:
        budget_rows.append(("io-fabric SW delay", float(sw_delay), COL_DIGITAL))
    if bt_delay is not None:
        budget_rows.append(("Bluetooth air delay", float(bt_delay), COL_ACOUSTIC))
    if total_delay is not None:
        total_label = "Acoustic round-trip (incl. mic return)" if is_loopback else "Total measured delay"
        budget_rows.append((total_label, float(total_delay), COL_LINUX))
    if linux_rep is not None:
        budget_rows.append(("Linux reported sink latency (1-way)", float(linux_rep), COL_REPORTED))
    if mac_rep is not None:
        mac_label = "Mac CoreAudio (external idle query)" if is_loopback else "Mac CoreAudio reported latency"
        budget_rows.append((mac_label, float(mac_rep), "#94A3B8"))
    if residual is not None and not is_loopback:
        budget_rows.append(("Residual A/V lip-sync error", float(residual), COL_RESIDUAL if abs(residual) > 45.0 else "#15803D"))

    if budget_rows:
        y_pos = np.arange(len(budget_rows))[::-1]
        vals = [r[1] for r in budget_rows]
        labels = [r[0] for r in budget_rows]
        colours = [r[2] for r in budget_rows]

        # Subtle +/- 45 ms ITU-R BT.1359 reference band.
        ax_bar.axvspan(-45.0, 45.0, color=COL_BT_BAND, alpha=0.55, zorder=0, label="ITU-R BT.1359 ±45 ms lip-sync window")
        ax_bar.axvline(0.0, color=COL_MUTED, linewidth=0.8, zorder=1)
        ax_bar.barh(y_pos, vals, color=colours, height=0.62, zorder=2, edgecolor="none")
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(labels, fontsize=9, color=COL_INK)

        span_min = min(min(vals), -45.0)
        span_max = max(max(vals), 45.0)
        pad = max(25.0, 0.14 * (span_max - span_min))
        ax_bar.set_xlim(span_min - (pad * 0.35 if span_min < -45.0 else 15.0), span_max + pad)

        for y, label, v in zip(y_pos, labels, vals):
            text = f"{v:+.2f} ms" if "Residual" in label else f"{v:.2f} ms"
            if v >= 0:
                ax_bar.text(v + 0.015 * (span_max - span_min), y, text, va="center", ha="left", fontsize=8.5, fontweight="bold", color=COL_INK)
            else:
                ax_bar.text(v - 0.015 * (span_max - span_min), y, text, va="center", ha="right", fontsize=8.5, fontweight="bold", color=COL_INK)

        ax_bar.legend(
            loc="lower right",
            bbox_to_anchor=(1.0, 1.02),
            frameon=False,
            fontsize=8.0,
        )

    ax_bar.grid(True, axis="x", color=COL_GRID, linewidth=0.7, zorder=0)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.set_xlabel("Latency / error (ms)", fontsize=9, color=COL_INK)
    ax_bar.set_title("Latency Budget Breakdown", fontsize=10, fontweight="bold", loc="left", pad=5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=COL_BG)
    plt.close(fig)


def run_self_test(out_dir: Path | None) -> int:
    """Synthesise delayed tracks, verify GCC-PHAT precision (< 0.25 ms), render PNG."""
    logger.info("Generating deterministic 2.5 s 48 kHz stimulus ({} samples)", STIMULUS_SAMPLES)
    stimulus = generate_stimulus(SAMPLE_RATE_HZ)
    capture_len = int(round(SELFTEST_DURATION_S * SAMPLE_RATE_HZ))

    linux_sig = quantize_s16le(delay_signal(stimulus, 0.0, capture_len, SAMPLE_RATE_HZ))
    mac_digital_sig = quantize_s16le(delay_signal(stimulus, SELFTEST_SW_DELAY_MS, capture_len, SAMPLE_RATE_HZ))

    # Acoustic simulation: total delay + zero-phase 4th-order Butterworth LPF at 7.5 kHz + Gaussian noise (SNR ~24 dB)
    acoustic_delayed = delay_signal(stimulus, SELFTEST_ACOUSTIC_DELAY_MS, capture_len, SAMPLE_RATE_HZ)
    sos = sp_signal.butter(4, SELFTEST_LOWPASS_HZ, btype="low", fs=SAMPLE_RATE_HZ, output="sos")
    acoustic_filtered = sp_signal.sosfiltfilt(sos, acoustic_delayed)
    rng = np.random.default_rng(42)
    acoustic_noisy = _add_noise_at_snr(acoustic_filtered, SELFTEST_NOISE_SNR_DB, rng)
    mac_acoustic_sig = quantize_s16le(acoustic_noisy)

    max_lag_ms = 900.0
    linux_ms, linux_snr, linux_lags, linux_cc = gcc_phat_delay_ms(stimulus, linux_sig, SAMPLE_RATE_HZ, max_lag_ms=max_lag_ms)
    digital_ms, digital_snr, digital_lags, digital_cc = gcc_phat_delay_ms(stimulus, mac_digital_sig, SAMPLE_RATE_HZ, max_lag_ms=max_lag_ms)
    acoustic_ms, acoustic_snr, acoustic_lags, acoustic_cc = gcc_phat_delay_ms(stimulus, mac_acoustic_sig, SAMPLE_RATE_HZ, max_lag_ms=max_lag_ms)

    io_fabric_sw_delay_ms = digital_ms - linux_ms
    bluetooth_air_delay_ms = acoustic_ms - digital_ms
    total_audio_delay_ms = acoustic_ms - linux_ms

    # Synthetic reported latencies for demonstrating the budget chart.
    syn_linux_reported_ms = 290.0
    syn_mac_coreaudio_ms = 247.0
    syn_residual_ms = total_audio_delay_ms - syn_linux_reported_ms

    logger.info(
        "Measured: linux_monitor={:.4f} ms (SNR {:.1f}x), mac_digital={:.4f} ms (err {:+.4f} ms, SNR {:.1f}x), "
        "mac_acoustic={:.4f} ms (err {:+.4f} ms, SNR {:.1f}x)",
        linux_ms,
        linux_snr,
        digital_ms,
        digital_ms - SELFTEST_SW_DELAY_MS,
        digital_snr,
        acoustic_ms,
        acoustic_ms - SELFTEST_ACOUSTIC_DELAY_MS,
        acoustic_snr,
    )
    logger.info(
        "Derived: io_fabric_sw_delay={:.4f} ms (err {:+.4f} ms), bluetooth_air_delay={:.4f} ms (err {:+.4f} ms)",
        io_fabric_sw_delay_ms,
        io_fabric_sw_delay_ms - SELFTEST_SW_DELAY_MS,
        bluetooth_air_delay_ms,
        bluetooth_air_delay_ms - SELFTEST_BT_AIR_DELAY_MS,
    )

    assert abs(digital_ms - SELFTEST_SW_DELAY_MS) < SELFTEST_TOLERANCE_MS, (
        f"mac_digital_ms={digital_ms:.4f} outside ±{SELFTEST_TOLERANCE_MS} ms of {SELFTEST_SW_DELAY_MS}"
    )
    assert abs(acoustic_ms - SELFTEST_ACOUSTIC_DELAY_MS) < SELFTEST_TOLERANCE_MS, (
        f"mac_acoustic_ms={acoustic_ms:.4f} outside ±{SELFTEST_TOLERANCE_MS} ms of {SELFTEST_ACOUSTIC_DELAY_MS}"
    )
    assert abs(bluetooth_air_delay_ms - SELFTEST_BT_AIR_DELAY_MS) < SELFTEST_TOLERANCE_MS, (
        f"bluetooth_air_delay_ms={bluetooth_air_delay_ms:.4f} outside ±{SELFTEST_TOLERANCE_MS} ms of {SELFTEST_BT_AIR_DELAY_MS}"
    )
    assert abs(io_fabric_sw_delay_ms - SELFTEST_SW_DELAY_MS) < SELFTEST_TOLERANCE_MS, (
        f"io_fabric_sw_delay_ms={io_fabric_sw_delay_ms:.4f} outside ±{SELFTEST_TOLERANCE_MS} ms of {SELFTEST_SW_DELAY_MS}"
    )
    assert min(linux_snr, digital_snr, acoustic_snr) > MIN_PEAK_SNR, "Self-test peak SNR unexpectedly low"

    png_path = (out_dir / "av-eval-selftest.png") if out_dir is not None else DEFAULT_SELFTEST_PNG
    tracks = [
        TrackPlotData(
            label="Linux Monitor (Reference)",
            colour=COL_LINUX,
            samples=linux_sig,
            sample_rate_hz=SAMPLE_RATE_HZ,
            onset_in_wav_ms=linux_ms,
            display_offset_ms=0.0,
            peak_snr=linux_snr,
            lags_ms=linux_lags,
            cc=linux_cc,
            delta_annotation="baseline 0.00 ms",
        ),
        TrackPlotData(
            label="Mac Digital (Pre-Bluetooth)",
            colour=COL_DIGITAL,
            samples=mac_digital_sig,
            sample_rate_hz=SAMPLE_RATE_HZ,
            onset_in_wav_ms=digital_ms,
            display_offset_ms=io_fabric_sw_delay_ms,
            peak_snr=digital_snr,
            lags_ms=digital_lags,
            cc=digital_cc,
            delta_annotation=f"+{io_fabric_sw_delay_ms:.2f} ms vs Linux",
        ),
        TrackPlotData(
            label="Mac Acoustic (Bluetooth Mic, 24 dB SNR + 7.5 kHz LPF)",
            colour=COL_ACOUSTIC,
            samples=mac_acoustic_sig,
            sample_rate_hz=SAMPLE_RATE_HZ,
            onset_in_wav_ms=acoustic_ms,
            display_offset_ms=total_audio_delay_ms,
            peak_snr=acoustic_snr,
            lags_ms=acoustic_lags,
            cc=acoustic_cc,
            delta_annotation=f"+{total_audio_delay_ms:.2f} ms vs Linux (BT +{bluetooth_air_delay_ms:.2f} ms)",
        ),
    ]
    metrics = {
        "io_fabric_sw_delay_ms": io_fabric_sw_delay_ms,
        "bluetooth_air_delay_ms": bluetooth_air_delay_ms,
        "total_audio_delay_ms": total_audio_delay_ms,
        "linux_reported_sink_latency_ms": syn_linux_reported_ms,
        "mac_coreaudio_reported_latency_ms": syn_mac_coreaudio_ms,
        "residual_av_lipsync_error_ms": syn_residual_ms,
    }
    render_report_png(
        png_path,
        title="io-fabric A/V Latency Evaluation — Self-Test (Synthetic)",
        subtitle=(
            f"48 kHz stimulus (10 ms burst + 2× 500 ms log chirps 200 Hz–6 kHz)  •  "
            f"Truth: SW {SELFTEST_SW_DELAY_MS:.1f} ms, BT {SELFTEST_BT_AIR_DELAY_MS:.1f} ms  •  "
            f"Reported bars synthetic for layout check"
        ),
        tracks=tracks,
        metrics=metrics,
    )

    if not png_path.is_file():
        raise RuntimeError(f"Self-test PNG was not created: {png_path}")
    png_size = png_path.stat().st_size
    if png_size <= 10_000:
        raise RuntimeError(f"Self-test PNG unexpectedly small ({png_size} bytes): {png_path}")

    print(
        "SELF-TEST PASS\n"
        f"  linux_monitor_ms       = {linux_ms:8.4f}  (SNR {linux_snr:.1f}x)\n"
        f"  mac_digital_ms         = {digital_ms:8.4f}  (truth {SELFTEST_SW_DELAY_MS:.2f}, err {digital_ms - SELFTEST_SW_DELAY_MS:+.4f}, SNR {digital_snr:.1f}x)\n"
        f"  mac_acoustic_ms        = {acoustic_ms:8.4f}  (truth {SELFTEST_ACOUSTIC_DELAY_MS:.2f}, err {acoustic_ms - SELFTEST_ACOUSTIC_DELAY_MS:+.4f}, SNR {acoustic_snr:.1f}x)\n"
        f"  io_fabric_sw_delay_ms  = {io_fabric_sw_delay_ms:8.4f}  (truth {SELFTEST_SW_DELAY_MS:.2f}, err {io_fabric_sw_delay_ms - SELFTEST_SW_DELAY_MS:+.4f})\n"
        f"  bluetooth_air_delay_ms = {bluetooth_air_delay_ms:8.4f}  (truth {SELFTEST_BT_AIR_DELAY_MS:.2f}, err {bluetooth_air_delay_ms - SELFTEST_BT_AIR_DELAY_MS:+.4f})\n"
        f"  png                    = {png_path} ({png_size:,} bytes)"
    )
    return 0


def _run_checked(
    cmd: list[str],
    timeout_s: float,
    *,
    stdin_text: str | None = None,
    desc: str = "command",
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess with explicit timeout and loud failure on non-zero exit."""
    try:
        proc = subprocess.run(
            cmd,
            input=stdin_text,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{desc} timed out after {timeout_s:.1f}s: {cmd}") from exc
    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        stdout = (proc.stdout or "").strip()
        detail = stderr if stderr else stdout
        raise RuntimeError(f"{desc} failed (exit {proc.returncode}): {detail}")
    return proc


def _ssh_cmd(mac_host: str, remote_command: str) -> list[str]:
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=5",
        mac_host,
        remote_command,
    ]


def ssh_clock_sync(mac_host: str, n_samples: int = 10) -> ClockSyncResult:
    """Persistent single-connection SSH RTT midpoint clock offset probe against mac_host."""
    remote_cmd = (
        r"""perl -MTime::HiRes=time -e '$|=1; while(<STDIN>){ printf "%.0f\n", time()*1e9 }'"""
    )
    proc = subprocess.Popen(
        _ssh_cmd(mac_host, remote_cmd),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    samples: list[dict[str, float]] = []
    try:
        assert proc.stdin is not None and proc.stdout is not None
        # Warm up the persistent SSH channel with one discarded handshake ping.
        proc.stdin.write("w\n")
        proc.stdin.flush()
        warm = proc.stdout.readline().strip()
        if not re.fullmatch(r"\d+", warm):
            stderr_tail = (proc.stderr.read() if proc.stderr else "").strip()
            raise RuntimeError(
                f"Unexpected clock sync warmup output from {mac_host}: {warm!r} ({stderr_tail})"
            )

        for idx in range(n_samples):
            t0_ns = time.time_ns()
            proc.stdin.write("p\n")
            proc.stdin.flush()
            raw = proc.stdout.readline().strip()
            t1_ns = time.time_ns()
            if not re.fullmatch(r"\d+", raw):
                raise RuntimeError(f"Unexpected clock sync output from {mac_host}: {raw!r}")
            t_mac_ns = int(raw)
            rtt_ms = (t1_ns - t0_ns) / 1e6
            midpoint_linux_ms = (t0_ns + t1_ns) / 2e6
            offset_ms = (t_mac_ns / 1e6) - midpoint_linux_ms
            samples.append(
                {
                    "sample": float(idx + 1),
                    "t0_ms": t0_ns / 1e6,
                    "t_mac_ms": t_mac_ns / 1e6,
                    "t1_ms": t1_ns / 1e6,
                    "rtt_ms": rtt_ms,
                    "offset_ms": offset_ms,
                }
            )
        proc.stdin.close()
        proc.wait(timeout=5.0)
    finally:
        if proc.poll() is None:
            _terminate_proc(proc)

    best = min(samples, key=lambda s: s["rtt_ms"])
    rtts = [s["rtt_ms"] for s in samples]
    median_rtt_ms = float(np.median(rtts))
    result = ClockSyncResult(
        samples=samples,
        clock_offset_ms=best["offset_ms"],
        clock_uncertainty_ms=best["rtt_ms"] / 2.0,
        min_rtt_ms=best["rtt_ms"],
        median_rtt_ms=median_rtt_ms,
    )
    logger.info(
        "Clock sync ({} samples): offset={:+.3f} ms ± {:.3f} ms (min RTT {:.3f} ms, median RTT {:.3f} ms)",
        n_samples,
        result.clock_offset_ms,
        result.clock_uncertainty_ms,
        result.min_rtt_ms,
        result.median_rtt_ms,
    )
    return result


def query_linux_sink_latency(linux_sink: str | None) -> dict[str, Any]:
    """Query PipeWire / PulseAudio sink reported latency via `pactl` and `pw-dump`."""
    info: dict[str, Any] = {
        "sink_name": linux_sink,
        "linux_reported_sink_latency_ms": None,
        "pactl_latency_ms": None,
        "pactl_configured_latency_ms": None,
        "pw_dump_latency_internal_ms": None,
        "pw_dump_node_latency": None,
        "pw_dump_process_latency": None,
        "reasons": [],
    }

    sink_name = linux_sink
    if not sink_name:
        if shutil.which("pactl") is None:
            info["reasons"].append("pactl not found in PATH")
        else:
            try:
                proc = _run_checked(["pactl", "get-default-sink"], timeout_s=5.0, desc="pactl get-default-sink")
                sink_name = proc.stdout.strip() or None
                info["sink_name"] = sink_name
            except RuntimeError as exc:
                logger.warning("{}", exc)
                info["reasons"].append(str(exc))

    # 1. pactl list sinks
    if shutil.which("pactl") is None:
        info["reasons"].append("pactl unavailable for sink latency query")
    elif sink_name:
        try:
            proc = _run_checked(["pactl", "list", "sinks"], timeout_s=5.0, desc="pactl list sinks")
            blocks = re.split(r"(?m)^Sink #\d+\s*$", proc.stdout)
            matched_block = None
            for blk in blocks:
                name_match = re.search(r"(?m)^\s*Name:\s*(\S+)\s*$", blk)
                if name_match and name_match.group(1) == sink_name:
                    matched_block = blk
                    break
            if matched_block is None:
                info["reasons"].append(f"Sink {sink_name!r} not found in pactl list sinks")
            else:
                lat_match = re.search(
                    r"(?m)^\s*Latency:\s*(\d+)\s*usec,\s*configured\s*(\d+)\s*usec\s*$",
                    matched_block,
                )
                if lat_match:
                    lat_usec = int(lat_match.group(1))
                    cfg_usec = int(lat_match.group(2))
                    info["pactl_latency_ms"] = lat_usec / 1_000.0
                    info["pactl_configured_latency_ms"] = cfg_usec / 1_000.0
                else:
                    info["reasons"].append(f"No Latency line found for sink {sink_name!r}")
        except RuntimeError as exc:
            logger.warning("{}", exc)
            info["reasons"].append(str(exc))

    # 2. pw-dump
    info["pw_dump_process_latency_ms"] = None
    if shutil.which("pw-dump") is None:
        info["reasons"].append("pw-dump unavailable for PipeWire node inspection")
    elif sink_name:
        try:
            proc = _run_checked(["pw-dump"], timeout_s=5.0, desc="pw-dump")
            nodes = json.loads(proc.stdout)
            matched_node = None
            for obj in nodes:
                if obj.get("type") != "PipeWire:Interface:Node":
                    continue
                props = obj.get("info", {}).get("props", {})
                if props.get("node.name") == sink_name:
                    matched_node = obj
                    break
            if matched_node is None:
                info["reasons"].append(f"Node {sink_name!r} not found in pw-dump")
            else:
                props = matched_node.get("info", {}).get("props", {})
                params = matched_node.get("info", {}).get("params", {})
                info["pw_dump_node_latency"] = props.get("node.latency")
                lat_ns = props.get("latency.internal.ns")
                if isinstance(lat_ns, (int, float)) and lat_ns > 0:
                    info["pw_dump_latency_internal_ms"] = float(lat_ns) / 1e6
                if params.get("ProcessLatency"):
                    info["pw_dump_process_latency"] = params.get("ProcessLatency")
                    for entry in params["ProcessLatency"]:
                        ns_val = entry.get("ns") if isinstance(entry, dict) else None
                        if isinstance(ns_val, (int, float)) and ns_val > 0:
                            info["pw_dump_process_latency_ms"] = float(ns_val) / 1e6
                            break
                if params.get("Latency"):
                    info["pw_dump_latency_params"] = params.get("Latency")
                    if info["pw_dump_process_latency_ms"] is None:
                        for entry in params["Latency"]:
                            if not isinstance(entry, dict):
                                continue
                            if entry.get("direction") == "Input":
                                min_ns = entry.get("minNs")
                                if isinstance(min_ns, (int, float)) and min_ns > 0:
                                    info["pw_dump_process_latency_ms"] = float(min_ns) / 1e6
                                    break
        except (RuntimeError, json.JSONDecodeError) as exc:
            logger.warning("pw-dump query failed: {}", exc)
            info["reasons"].append(f"pw-dump error: {exc}")

    # Pick best non-zero reported value (live PipeWire ProcessLatency/Latency(Input) first).
    if info["pw_dump_process_latency_ms"] is not None and info["pw_dump_process_latency_ms"] > 0.0:
        info["linux_reported_sink_latency_ms"] = info["pw_dump_process_latency_ms"]
    elif info["pactl_latency_ms"] is not None and info["pactl_latency_ms"] > 0.0:
        info["linux_reported_sink_latency_ms"] = info["pactl_latency_ms"]
    elif info["pw_dump_latency_internal_ms"] is not None and info["pw_dump_latency_internal_ms"] > 0.0:
        info["linux_reported_sink_latency_ms"] = info["pw_dump_latency_internal_ms"]
    elif info["pactl_configured_latency_ms"] is not None and info["pactl_configured_latency_ms"] > 0.0:
        info["linux_reported_sink_latency_ms"] = info["pactl_configured_latency_ms"]
        info["reasons"].append("Using pactl configured latency (current latency reported 0)")
    else:
        info["reasons"].append("Linux sink reported 0 ms or unknown latency")
        logger.warning("Linux reported sink latency is unknown/0 ms ({})", "; ".join(info["reasons"]))

    return info


def query_mac_coreaudio_latency(mac_host: str, mac_output: str) -> dict[str, Any]:
    """Query macOS CoreAudio output latency properties over SSH via Python ctypes."""
    remote_cmd = (
        "export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH; "
        f"python3 - {shlex.quote(mac_output)}"
    )
    try:
        proc = _run_checked(
            _ssh_cmd(mac_host, remote_cmd),
            timeout_s=10.0,
            stdin_text=MAC_COREAUDIO_PROBE_SCRIPT,
            desc="Mac CoreAudio latency probe",
        )
        data = json.loads(proc.stdout.strip())
        if not data.get("ok"):
            logger.warning("Mac CoreAudio probe returned non-ok: {}", data)
        else:
            logger.info(
                "Mac CoreAudio output {!r} (matched={}): {:.2f} ms (dev={} + safety={} + buf={} + stream={} frames @ {} Hz)",
                data.get("device_name"),
                data.get("matched_requested"),
                data.get("mac_coreaudio_reported_latency_ms") or 0.0,
                data.get("device_latency_frames"),
                data.get("safety_offset_frames"),
                data.get("buffer_frame_size_frames"),
                data.get("stream_latency_frames"),
                data.get("sample_rate_hz"),
            )
        return data
    except (RuntimeError, json.JSONDecodeError) as exc:
        logger.warning("Mac CoreAudio latency probe failed: {}", exc)
        return {"ok": False, "mac_coreaudio_reported_latency_ms": None, "error": str(exc)}


def resolve_local_bin(override: str | None) -> str:
    """Locate local `io-fabric` executable."""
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
        "Could not find local `io-fabric` binary in PATH, ~/.local/bin, or target/{release,debug}. "
        "Pass --local-bin or --use-pw-record."
    )


def _parse_capture_json(stdout_text: str, label: str) -> dict[str, Any]:
    """Parse JSON emitted by `io-fabric capture-wav --json`."""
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
    raise RuntimeError(f"Could not parse JSON from {label} stdout: {stripped!r}")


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


def run_live(args: argparse.Namespace) -> int:
    """Run live cross-machine A/V latency evaluation."""
    if args.capture_ms < 3_000:
        raise ValueError(f"--capture-ms must be >= 3000 ms to cover the 2.5 s stimulus + pre-roll, got {args.capture_ms}")

    if shutil.which("pw-play") is None:
        raise FileNotFoundError("`pw-play` not found in PATH")

    local_bin: str | None = None
    if args.use_pw_record:
        if shutil.which("pw-record") is None:
            raise FileNotFoundError("`pw-record` not found in PATH (required by --use-pw-record)")
    else:
        local_bin = resolve_local_bin(args.local_bin)

    remote_bin = args.remote_bin or "io-fabric"
    out_dir = Path(args.out_dir) if args.out_dir is not None else Path("./av-latency-eval-out")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Clock sync.
    clock_sync = ssh_clock_sync(args.mac_host, n_samples=7)

    # 2. Reported latencies.
    linux_lat_info = query_linux_sink_latency(args.linux_sink)
    mac_lat_info = query_mac_coreaudio_latency(args.mac_host, args.mac_output)

    linux_reported_ms = linux_lat_info.get("linux_reported_sink_latency_ms")
    mac_reported_ms = mac_lat_info.get("mac_coreaudio_reported_latency_ms")

    # 3. Simultaneous capture + playback.
    capture_mac_digital = not args.skip_mac_digital
    use_local_acoustic_loopback = bool(args.acoustic_loopback_device)
    if not capture_mac_digital and not args.acoustic and not use_local_acoustic_loopback:
        raise ValueError("--skip-mac-digital requires --acoustic or --acoustic-loopback-device")

    run_id = f"{time.time_ns()}-{os.getpid()}"
    remote_digital_wav = f"/tmp/io-fabric-eval-{run_id}-digital.wav" if capture_mac_digital else None
    remote_acoustic_wav = (
        f"/tmp/io-fabric-eval-{run_id}-acoustic.wav"
        if (args.acoustic and not use_local_acoustic_loopback)
        else None
    )
    remote_files_to_clean = [p for p in (remote_digital_wav, remote_acoustic_wav) if p is not None]

    procs: list[tuple[str, subprocess.Popen[str]]] = []
    stimulus = generate_stimulus(SAMPLE_RATE_HZ)

    with tempfile.TemporaryDirectory(prefix="io-fabric-av-eval-") as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        stimulus_wav = tmpdir / "stimulus.wav"
        linux_wav = tmpdir / "linux_monitor.wav"
        local_digital_wav = tmpdir / "mac_digital.wav"
        local_acoustic_wav = tmpdir / "mac_acoustic.wav"

        write_wav_s16le(stimulus_wav, stimulus, SAMPLE_RATE_HZ, channels=2)

        try:
            # Spawn Linux capture.
            pw_record_started_ms: float | None = None
            if args.use_pw_record:
                linux_cmd = [
                    "pw-record",
                    "--rate",
                    str(SAMPLE_RATE_HZ),
                    "--channels",
                    "2",
                    "--format",
                    "s16",
                    "-P",
                    "stream.capture.sink=true",
                ]
                if args.linux_sink:
                    linux_cmd.extend(["--target", args.linux_sink])
                linux_cmd.append(str(linux_wav))
                pw_record_started_ms = time.time_ns() / 1e6
            else:
                assert local_bin is not None
                linux_cmd = [
                    local_bin,
                    "capture-wav",
                    "--out",
                    str(linux_wav),
                    "--duration-ms",
                    str(args.capture_ms),
                    "--system-audio",
                    "--json",
                ]
                if args.linux_sink:
                    linux_cmd.extend(["--device", args.linux_sink])

            linux_proc = subprocess.Popen(linux_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            procs.append(("linux_monitor", linux_proc))

            # Spawn Mac digital pre-Bluetooth capture (optional when --skip-mac-digital).
            if capture_mac_digital and remote_digital_wav is not None:
                remote_digital_cmd = (
                    "export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH; "
                    f"{shlex.quote(remote_bin)} capture-wav "
                    f"--out {shlex.quote(remote_digital_wav)} "
                    f"--duration-ms {int(args.capture_ms)} "
                    "--system-audio --json"
                )
                mac_digital_proc = subprocess.Popen(
                    _ssh_cmd(args.mac_host, remote_digital_cmd),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                procs.append(("mac_digital", mac_digital_proc))

            # Optionally spawn acoustic mic capture (remote Mac mic or local PipeWire loopback device such as `io-fabric-mic`).
            mac_acoustic_proc: subprocess.Popen[str] | None = None
            if use_local_acoustic_loopback:
                assert local_bin is not None
                local_acoustic_cmd = [
                    local_bin,
                    "capture-wav",
                    "--out",
                    str(local_acoustic_wav),
                    "--duration-ms",
                    str(args.capture_ms),
                    "--device",
                    args.acoustic_loopback_device,
                    "--json",
                ]
                mac_acoustic_proc = subprocess.Popen(
                    local_acoustic_cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                procs.append(("mac_acoustic", mac_acoustic_proc))
            elif args.acoustic and remote_acoustic_wav is not None:
                remote_acoustic_cmd = (
                    "export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH; "
                    f"{shlex.quote(remote_bin)} capture-wav "
                    f"--out {shlex.quote(remote_acoustic_wav)} "
                    f"--duration-ms {int(args.capture_ms)} "
                    f"--device {shlex.quote(args.mac_mic)} --json"
                )
                mac_acoustic_proc = subprocess.Popen(
                    _ssh_cmd(args.mac_host, remote_acoustic_cmd),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                procs.append(("mac_acoustic", mac_acoustic_proc))

            # Pre-roll so SSH + CoreAudio Process Tap / PipeWire streams are active before stimulus playback.
            capture_spawn_monotonic = time.monotonic()
            time.sleep(0.75)

            play_cmd = ["pw-play"]
            if args.linux_sink:
                play_cmd.extend(["--target", args.linux_sink])
            play_cmd.append(str(stimulus_wav))

            play_start_unix_ms = time.time_ns() / 1e6
            logger.info("Playing 2.5 s stimulus via {}", " ".join(shlex.quote(c) for c in play_cmd))
            _run_checked(play_cmd, timeout_s=15.0, desc="pw-play stimulus playback")

            wait_timeout_s = (args.capture_ms / 1_000.0) + 15.0

            # If using pw-record, stop cleanly after capture_ms elapsed.
            if args.use_pw_record:
                remaining_s = (args.capture_ms / 1_000.0) - (time.monotonic() - capture_spawn_monotonic)
                if remaining_s > 0:
                    time.sleep(remaining_s)
                if linux_proc.poll() is None:
                    linux_proc.send_signal(signal.SIGINT)

            # Collect capture process outputs and verify exit codes.
            capture_meta: dict[str, dict[str, Any]] = {}
            for name, proc in procs:
                try:
                    stdout, stderr = proc.communicate(timeout=wait_timeout_s)
                except subprocess.TimeoutExpired as exc:
                    _terminate_proc(proc)
                    raise RuntimeError(f"Capture process {name!r} timed out after {wait_timeout_s:.1f}s") from exc

                if name == "linux_monitor" and args.use_pw_record:
                    # pw-record exits with -SIGINT (or 0 / 130) when cleanly stopped.
                    if proc.returncode not in (0, -signal.SIGINT, 130):
                        raise RuntimeError(f"pw-record failed (exit {proc.returncode}): {(stderr or '').strip()}")
                    assert pw_record_started_ms is not None
                    capture_meta[name] = {
                        "source": "pw-record",
                        "started_unix_ms": pw_record_started_ms,
                    }
                else:
                    if proc.returncode != 0:
                        detail = (stderr or stdout or "").strip()
                        raise RuntimeError(f"Capture process {name!r} failed (exit {proc.returncode}): {detail}")
                    parsed = _parse_capture_json(stdout, name)
                    if "started_unix_ms" not in parsed:
                        raise RuntimeError(f"Capture JSON from {name!r} missing `started_unix_ms`: {parsed}")
                    capture_meta[name] = parsed

            # Pull remote WAV(s) via scp.
            if capture_mac_digital and remote_digital_wav is not None:
                _run_checked(
                    [
                        "scp",
                        "-o",
                        "BatchMode=yes",
                        "-o",
                        "ConnectTimeout=5",
                        f"{args.mac_host}:{remote_digital_wav}",
                        str(local_digital_wav),
                    ],
                    timeout_s=15.0,
                    desc="scp mac_digital WAV",
                )
            if args.acoustic and not use_local_acoustic_loopback and remote_acoustic_wav is not None:
                _run_checked(
                    [
                        "scp",
                        "-o",
                        "BatchMode=yes",
                        "-o",
                        "ConnectTimeout=5",
                        f"{args.mac_host}:{remote_acoustic_wav}",
                        str(local_acoustic_wav),
                    ],
                    timeout_s=15.0,
                    desc="scp mac_acoustic WAV",
                )

            # 4. Load WAVs and run GCC-PHAT cross-correlation.
            linux_samples, linux_sr = read_wav_mono_f64(linux_wav)
            linux_peak = float(np.max(np.abs(linux_samples))) if linux_samples.size else 0.0
            logger.info("linux_monitor loaded: {} samples @ {} Hz, peak={:.5f}", linux_samples.size, linux_sr, linux_peak)
            if linux_sr != SAMPLE_RATE_HZ:
                raise RuntimeError(f"linux_monitor sample rate mismatch: expected {SAMPLE_RATE_HZ}, got {linux_sr}")

            max_lag_ms = max(500.0, float(args.capture_ms) - 500.0)
            try:
                linux_wav_onset_ms, linux_snr, linux_lags, linux_cc = gcc_phat_delay_ms(
                    stimulus, linux_samples, SAMPLE_RATE_HZ, max_lag_ms=max_lag_ms
                )
            except ValueError as exc:
                raise RuntimeError(f"linux_monitor GCC-PHAT failed (peak={linux_peak:.5f}): {exc}") from exc
            if linux_snr < MIN_PEAK_SNR:
                raise RuntimeError(f"linux_monitor GCC-PHAT SNR too low ({linux_snr:.2f}x < {MIN_PEAK_SNR}x) — silent or corrupted capture")

            linux_meta = capture_meta["linux_monitor"]
            linux_started_ms = float(linux_meta.get("first_frame_unix_ms") or linux_meta["started_unix_ms"])
            linux_onset_wall_ms = linux_started_ms + linux_wav_onset_ms

            digital_samples: np.ndarray | None = None
            digital_wav_onset_ms: float | None = None
            digital_snr: float | None = None
            digital_lags: np.ndarray | None = None
            digital_cc: np.ndarray | None = None
            mac_digital_onset_wall_ms: float | None = None
            mac_digital_skip_reason: str | None = None

            if capture_mac_digital:
                digital_samples, digital_sr = read_wav_mono_f64(local_digital_wav)
                if digital_sr != SAMPLE_RATE_HZ:
                    raise RuntimeError(f"mac_digital sample rate mismatch: expected {SAMPLE_RATE_HZ}, got {digital_sr}")
                try:
                    d_onset, d_snr, d_lags, d_cc = gcc_phat_delay_ms(
                        stimulus, digital_samples, SAMPLE_RATE_HZ, max_lag_ms=max_lag_ms
                    )
                    if d_snr < MIN_PEAK_SNR:
                        raise ValueError(f"SNR too low ({d_snr:.2f}x < {MIN_PEAK_SNR}x)")
                    digital_wav_onset_ms = d_onset
                    digital_snr = d_snr
                    digital_lags = d_lags
                    digital_cc = d_cc
                    digital_meta = capture_meta["mac_digital"]
                    digital_started_ms = float(digital_meta.get("first_frame_unix_ms") or digital_meta["started_unix_ms"])
                    mac_digital_onset_wall_ms = (digital_started_ms - clock_sync.clock_offset_ms) + digital_wav_onset_ms
                except ValueError as exc:
                    if args.acoustic:
                        mac_digital_skip_reason = (
                            f"mac_digital skipped ({exc}; macOS sshd typically lacks System Audio Recording Only TCC consent)"
                        )
                        logger.warning("{}", mac_digital_skip_reason)
                        digital_samples = None
                    else:
                        raise RuntimeError(f"mac_digital GCC-PHAT failed: {exc}") from exc
            else:
                mac_digital_skip_reason = "skipped via --skip-mac-digital"

            acoustic_samples: np.ndarray | None = None
            acoustic_wav_onset_ms: float | None = None
            acoustic_snr: float | None = None
            acoustic_lags: np.ndarray | None = None
            acoustic_cc: np.ndarray | None = None
            mac_acoustic_onset_wall_ms: float | None = None

            if args.acoustic or use_local_acoustic_loopback:
                acoustic_samples, acoustic_sr = read_wav_mono_f64(local_acoustic_wav)
                acoustic_peak = float(np.max(np.abs(acoustic_samples))) if acoustic_samples.size else 0.0
                logger.info("mac_acoustic loaded: {} samples @ {} Hz, peak={:.5f}", acoustic_samples.size, acoustic_sr, acoustic_peak)
                if acoustic_sr != SAMPLE_RATE_HZ:
                    raise RuntimeError(f"mac_acoustic sample rate mismatch: expected {SAMPLE_RATE_HZ}, got {acoustic_sr}")
                try:
                    acoustic_wav_onset_ms, acoustic_snr, acoustic_lags, acoustic_cc = gcc_phat_delay_ms(
                        stimulus, acoustic_samples, SAMPLE_RATE_HZ, max_lag_ms=max_lag_ms
                    )
                except ValueError as exc:
                    raise RuntimeError(f"mac_acoustic GCC-PHAT failed (peak={acoustic_peak:.5f}): {exc}") from exc
                if acoustic_snr < MIN_PEAK_SNR:
                    raise RuntimeError(
                        f"mac_acoustic GCC-PHAT SNR too low ({acoustic_snr:.2f}x < {MIN_PEAK_SNR}x) — silent or noisy mic capture"
                    )
                acoustic_meta = capture_meta["mac_acoustic"]
                acoustic_started_ms = float(acoustic_meta.get("first_frame_unix_ms") or acoustic_meta["started_unix_ms"])
                if use_local_acoustic_loopback:
                    # Captured on the same Linux clock (zero clock-offset uncertainty).
                    mac_acoustic_onset_wall_ms = acoustic_started_ms + acoustic_wav_onset_ms
                else:
                    mac_acoustic_onset_wall_ms = (acoustic_started_ms - clock_sync.clock_offset_ms) + acoustic_wav_onset_ms

        finally:
            for _, proc in procs:
                _terminate_proc(proc)
            # Always clean up temporary WAV files on Mac.
            if remote_files_to_clean:
                rm_targets = " ".join(shlex.quote(p) for p in remote_files_to_clean)
                try:
                    _run_checked(
                        _ssh_cmd(args.mac_host, f"rm -f {rm_targets}"),
                        timeout_s=10.0,
                        desc="cleanup remote temp WAVs",
                    )
                except RuntimeError as exc:
                    logger.warning("Failed to clean up remote temp WAVs ({}): {}", rm_targets, exc)

    # Metrics computation.
    linux_capture_ms = linux_onset_wall_ms - play_start_unix_ms
    mac_digital_ms = (mac_digital_onset_wall_ms - play_start_unix_ms) if mac_digital_onset_wall_ms is not None else None
    mac_acoustic_ms = (mac_acoustic_onset_wall_ms - play_start_unix_ms) if mac_acoustic_onset_wall_ms is not None else None
    io_fabric_sw_delay_ms = (
        (mac_digital_onset_wall_ms - linux_onset_wall_ms) if mac_digital_onset_wall_ms is not None else None
    )
    bluetooth_air_delay_ms = (
        (mac_acoustic_onset_wall_ms - mac_digital_onset_wall_ms)
        if (mac_acoustic_onset_wall_ms is not None and mac_digital_onset_wall_ms is not None)
        else None
    )
    if mac_acoustic_onset_wall_ms is not None:
        total_audio_delay_ms = mac_acoustic_onset_wall_ms - linux_onset_wall_ms
    elif io_fabric_sw_delay_ms is not None:
        total_audio_delay_ms = io_fabric_sw_delay_ms
    else:
        raise RuntimeError("Neither mac_digital nor mac_acoustic produced a valid measurement")

    residual_av_lipsync_error_ms = (
        (total_audio_delay_ms - float(linux_reported_ms)) if linux_reported_ms is not None else None
    )

    metrics: dict[str, Any] = {
        "linux_capture_ms": linux_capture_ms,
        "mac_digital_ms": mac_digital_ms,
        "mac_acoustic_ms": mac_acoustic_ms,
        "io_fabric_sw_delay_ms": io_fabric_sw_delay_ms,
        "bluetooth_air_delay_ms": bluetooth_air_delay_ms,
        "total_audio_delay_ms": total_audio_delay_ms,
        "acoustic_loopback_mode": use_local_acoustic_loopback,
        "linux_reported_sink_latency_ms": linux_reported_ms,
        "mac_coreaudio_reported_latency_ms": mac_reported_ms,
        "residual_av_lipsync_error_ms": None if use_local_acoustic_loopback else residual_av_lipsync_error_ms,
        "mac_digital_skip_reason": mac_digital_skip_reason,
    }

    report_tracks: list[TrackPlotData] = [
        TrackPlotData(
            label="Linux Monitor (Reference)",
            colour=COL_LINUX,
            samples=linux_samples,
            sample_rate_hz=SAMPLE_RATE_HZ,
            onset_in_wav_ms=linux_wav_onset_ms,
            display_offset_ms=0.0,
            peak_snr=linux_snr,
            lags_ms=linux_lags,
            cc=linux_cc,
            delta_annotation=f"baseline 0.00 ms (play+{linux_capture_ms:.1f} ms)",
        ),
    ]
    if (
        digital_samples is not None
        and digital_wav_onset_ms is not None
        and digital_snr is not None
        and digital_lags is not None
        and digital_cc is not None
        and io_fabric_sw_delay_ms is not None
    ):
        report_tracks.append(
            TrackPlotData(
                label="Mac Digital (Pre-Bluetooth)",
                colour=COL_DIGITAL,
                samples=digital_samples,
                sample_rate_hz=SAMPLE_RATE_HZ,
                onset_in_wav_ms=digital_wav_onset_ms,
                display_offset_ms=io_fabric_sw_delay_ms,
                peak_snr=digital_snr,
                lags_ms=digital_lags,
                cc=digital_cc,
                delta_annotation=f"{io_fabric_sw_delay_ms:+.2f} ms vs Linux",
            )
        )
    if (args.acoustic or use_local_acoustic_loopback) and acoustic_samples is not None and acoustic_wav_onset_ms is not None and acoustic_snr is not None and acoustic_lags is not None and acoustic_cc is not None:
        if use_local_acoustic_loopback:
            acoustic_label = f"Acoustic Loopback (via {args.acoustic_loopback_device})"
            acoustic_note = f"{total_audio_delay_ms:+.2f} ms round-trip (same Linux clock)"
        else:
            acoustic_label = f"Mac Acoustic ({args.mac_mic})"
            acoustic_note = (
                f"{total_audio_delay_ms:+.2f} ms vs Linux (BT {bluetooth_air_delay_ms:+.2f} ms)"
                if bluetooth_air_delay_ms is not None
                else f"{total_audio_delay_ms:+.2f} ms end-to-end vs Linux"
            )
        report_tracks.append(
            TrackPlotData(
                label=acoustic_label,
                colour=COL_ACOUSTIC,
                samples=acoustic_samples,
                sample_rate_hz=SAMPLE_RATE_HZ,
                onset_in_wav_ms=acoustic_wav_onset_ms,
                display_offset_ms=total_audio_delay_ms,
                peak_snr=acoustic_snr,
                lags_ms=acoustic_lags,
                cc=acoustic_cc,
                delta_annotation=acoustic_note,
            )
        )

    png_path = out_dir / "av-latency-report.png"
    json_path = out_dir / "av-latency-report.json"

    subtitle_text = (
        f"Same Linux clock (0 ms skew)  •  "
        f"Acoustic round-trip {total_audio_delay_ms:+.2f} ms (fwd + BT + mic return)  •  "
        f"Linux 1-way sink {_format_ms(linux_reported_ms)}"
        if use_local_acoustic_loopback
        else (
            f"Clock offset {clock_sync.clock_offset_ms:+.2f} ± {clock_sync.clock_uncertainty_ms:.2f} ms  •  "
            f"Total acoustic {total_audio_delay_ms:+.2f} ms  •  "
            f"Linux reported {_format_ms(linux_reported_ms)}  •  "
            f"Residual lip-sync {_format_ms(residual_av_lipsync_error_ms, signed=True)}"
        )
    )
    render_report_png(
        png_path,
        title=f"io-fabric A/V Latency Report — Live ({args.mac_host})",
        subtitle=subtitle_text,
        tracks=report_tracks,
        metrics=metrics,
    )

    payload = {
        "mode": "live",
        "mac_host": args.mac_host,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "capture_ms": args.capture_ms,
        "play_start_unix_ms": play_start_unix_ms,
        "clock_sync": asdict(clock_sync),
        "metrics": metrics,
        "gcc_phat": {
            "linux_monitor": {"wav_onset_ms": linux_wav_onset_ms, "peak_snr": linux_snr, "onset_wall_ms": linux_onset_wall_ms},
            "mac_digital": (
                {
                    "wav_onset_ms": digital_wav_onset_ms,
                    "peak_snr": digital_snr,
                    "onset_wall_ms": mac_digital_onset_wall_ms,
                }
                if mac_digital_onset_wall_ms is not None
                else None
            ),
            "mac_acoustic": (
                {
                    "wav_onset_ms": acoustic_wav_onset_ms,
                    "peak_snr": acoustic_snr,
                    "onset_wall_ms": mac_acoustic_onset_wall_ms,
                }
                if (args.acoustic or use_local_acoustic_loopback)
                else None
            ),
        },
        "capture_metadata": capture_meta,
        "linux_reported_latency": linux_lat_info,
        "mac_coreaudio_reported_latency": mac_lat_info,
        "artifacts": {
            "png": str(png_path),
            "json": str(json_path),
        },
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"LIVE EVAL COMPLETE\n"
        f"  clock_offset_ms        = {clock_sync.clock_offset_ms:+.3f} ± {clock_sync.clock_uncertainty_ms:.3f}\n"
        f"  io_fabric_sw_delay_ms  = {_format_ms(io_fabric_sw_delay_ms, signed=True)}\n"
        f"  bluetooth_air_delay_ms = {_format_ms(bluetooth_air_delay_ms, signed=True)}\n"
        f"  total_audio_delay_ms   = {total_audio_delay_ms:+.3f}\n"
        f"  linux_reported_ms      = {_format_ms(linux_reported_ms)}\n"
        f"  mac_coreaudio_ms       = {_format_ms(mac_reported_ms)}\n"
        f"  residual_lipsync_ms    = {_format_ms(residual_av_lipsync_error_ms, signed=True)}\n"
        f"  report_png             = {png_path}\n"
        f"  report_json            = {json_path}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="av-latency-eval.py",
        description="Automated Chirp + GCC-PHAT Cross-Correlation + Spectrogram A/V Latency Eval.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="Run synthetic delay verification and render test PNG.")
    mode.add_argument("--live", action="store_true", help="Run live Linux <-> Mac capture and latency report.")

    parser.add_argument("--mac-host", default="mac", help="SSH host alias for the Mac receiver (default: mac).")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for PNG/JSON reports (default: /tmp for --self-test, ./av-latency-eval-out for --live).",
    )
    parser.add_argument("--acoustic", action="store_true", help="Also capture Mac microphone for Bluetooth air delay.")
    parser.add_argument(
        "--acoustic-loopback-device",
        default=None,
        help="Capture the Mac microphone locally via an io-fabric virtual mic (e.g. io-fabric-mic) on the same Linux clock.",
    )
    parser.add_argument(
        "--skip-mac-digital",
        action="store_true",
        help="Skip Mac --system-audio capture (useful over SSH without System Audio Recording Only TCC consent).",
    )
    parser.add_argument("--linux-sink", default=None, help="Explicit Linux PipeWire sink target name.")
    parser.add_argument("--mac-mic", default="MacBook Pro Microphone", help="Mac microphone device name for --acoustic.")
    parser.add_argument(
        "--mac-output",
        default="WH-1000XM4",
        help="Mac CoreAudio output device name for reported latency query (default: WH-1000XM4).",
    )
    parser.add_argument("--capture-ms", type=int, default=5_000, help="Total capture duration in ms (default: 5000).")
    parser.add_argument("--local-bin", default=None, help="Override path to local `io-fabric` binary.")
    parser.add_argument("--remote-bin", default=None, help="Override path/name of remote Mac `io-fabric` binary.")
    parser.add_argument(
        "--use-pw-record",
        action="store_true",
        help="Fallback to `pw-record` instead of `io-fabric capture-wav` for Linux monitor capture.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir) if args.out_dir is not None else None
    try:
        if args.self_test:
            return run_self_test(out_dir)
        return run_live(args)
    except Exception as exc:
        logger.error("{}", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
