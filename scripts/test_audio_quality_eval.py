#!/usr/bin/env -S uv run --no-project --python 3.14 --with numpy --with scipy --with matplotlib --with loguru --with pytest
"""Unit tests for audio_quality_eval.py."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

SCRIPT_PATH = Path(__file__).resolve().parent / "audio_quality_eval.py"
_SPEC = importlib.util.spec_from_file_location("audio_quality_eval", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
aqe = importlib.util.module_from_spec(_SPEC)
sys.modules["audio_quality_eval"] = aqe
_SPEC.loader.exec_module(aqe)


def _write_fake_exec(path: Path, body: str) -> Path:
    path.write_text("#!/usr/bin/env python3\n" + body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


class TestAudioQualityEval(unittest.TestCase):
    def test_clean_track_zero_false_positives_and_high_snr(self) -> None:
        raw, layout = aqe.generate_quality_stimulus(apply_internal_duck=True)
        clean = aqe.quantize_s16le(raw)
        res, _ = aqe.analyze_glitches(
            clean,
            sample_rate_hz=layout.sample_rate_hz,
            segment_start_s=layout.tone_start_s,
            segment_end_s=layout.tone_end_s,
        )
        self.assertEqual(res.glitch_count, 0)
        self.assertEqual(res.dropout_count, 0)
        self.assertGreater(res.snr_db, 85.0)
        self.assertLess(res.thdn_db, -80.0)

    def test_detects_micro_crackles_and_dropout_accurately(self) -> None:
        raw, layout = aqe.generate_quality_stimulus(apply_internal_duck=True)
        sig = aqe.inject_micro_crackle(raw, at_s=1.250, amplitude=0.28)
        sig = aqe.inject_micro_crackle(sig, at_s=2.800, amplitude=0.28)
        sig = aqe.inject_dropout(sig, start_s=3.600, duration_ms=8.0)
        sig = aqe.quantize_s16le(sig)

        res, _ = aqe.analyze_glitches(
            sig,
            sample_rate_hz=layout.sample_rate_hz,
            segment_start_s=layout.tone_start_s,
            segment_end_s=layout.tone_end_s,
        )
        self.assertEqual(res.glitch_count, 2)
        times = sorted(g.timestamp_s for g in res.glitches)
        self.assertAlmostEqual(times[0], 1.250, delta=0.003)
        self.assertAlmostEqual(times[1], 2.800, delta=0.003)
        for g in res.glitches:
            self.assertGreater(g.peak_residual_db, 30.0)

        self.assertEqual(res.dropout_count, 1)
        d = res.dropouts[0]
        self.assertAlmostEqual(d.start_s, 3.600, delta=0.002)
        self.assertAlmostEqual(d.duration_ms, 8.0, delta=0.5)

    def test_detects_short_2ms_dropout_ignores_1ms_dip(self) -> None:
        raw, layout = aqe.generate_quality_stimulus(apply_internal_duck=False)
        sig_short = aqe.quantize_s16le(aqe.inject_dropout(raw, start_s=1.500, duration_ms=1.0))
        res_short, _ = aqe.analyze_glitches(
            sig_short,
            sample_rate_hz=layout.sample_rate_hz,
            segment_start_s=layout.tone_start_s,
            segment_end_s=layout.tone_end_s,
        )
        self.assertEqual(res_short.dropout_count, 0)

        sig_drop = aqe.quantize_s16le(aqe.inject_dropout(raw, start_s=1.500, duration_ms=2.5))
        res_drop, _ = aqe.analyze_glitches(
            sig_drop,
            sample_rate_hz=layout.sample_rate_hz,
            segment_start_s=layout.tone_start_s,
            segment_end_s=layout.tone_end_s,
        )
        self.assertEqual(res_drop.dropout_count, 1)
        self.assertGreaterEqual(res_drop.dropouts[0].duration_ms, 2.0)

    def test_detects_crackles_in_presence_of_moderate_noise(self) -> None:
        rng = np.random.default_rng(12345)
        raw, layout = aqe.generate_quality_stimulus(apply_internal_duck=False)
        noise = rng.normal(0.0, 10.0 ** (-42.0 / 20.0), size=len(raw))
        clean_noisy = aqe.quantize_s16le(raw + noise)
        res_clean, _ = aqe.analyze_glitches(
            clean_noisy,
            sample_rate_hz=layout.sample_rate_hz,
            segment_start_s=layout.tone_start_s,
            segment_end_s=layout.tone_end_s,
        )
        self.assertEqual(res_clean.glitch_count, 0)

        imp_noisy = aqe.quantize_s16le(aqe.inject_micro_crackle(raw + noise, at_s=2.100, amplitude=0.35))
        res_imp, _ = aqe.analyze_glitches(
            imp_noisy,
            sample_rate_hz=layout.sample_rate_hz,
            segment_start_s=layout.tone_start_s,
            segment_end_s=layout.tone_end_s,
        )
        self.assertEqual(res_imp.glitch_count, 1)
        self.assertAlmostEqual(res_imp.glitches[0].timestamp_s, 2.100, delta=0.003)

    def test_dtx_wake_exact_clipped_and_missing(self) -> None:
        raw, layout = aqe.generate_quality_stimulus(apply_internal_duck=False)
        res_clean = aqe.analyze_dtx_wake(raw, layout)
        self.assertTrue(res_clean.burst_detected)
        self.assertGreaterEqual(res_clean.pre_silence_ms, 600.0)
        assert res_clean.onset_lag_ms is not None
        self.assertLess(abs(res_clean.onset_lag_ms), 1.5)

        for clip_ms in (12.0, 25.0):
            sig = raw.copy()
            i0 = int(round(layout.dtx_burst_start_s * layout.sample_rate_hz))
            i1 = i0 + int(round(clip_ms * layout.sample_rate_hz / 1_000.0))
            sig[i0:i1] = 0.0
            res = aqe.analyze_dtx_wake(sig, layout)
            self.assertTrue(res.burst_detected)
            assert res.clipped_ms is not None
            self.assertAlmostEqual(res.clipped_ms, clip_ms, delta=2.0)

        muted = raw.copy()
        b0 = int(round(layout.dtx_burst_start_s * layout.sample_rate_hz))
        b1 = int(round(layout.dtx_burst_end_s * layout.sample_rate_hz))
        muted[b0:b1] = 0.0
        res_missing = aqe.analyze_dtx_wake(muted, layout)
        self.assertFalse(res_missing.burst_detected)
        self.assertIsNone(res_missing.clipped_ms)

    def test_ducking_smooth_vs_clicky_step(self) -> None:
        smooth_raw, layout = aqe.generate_quality_stimulus(
            apply_internal_duck=True, duck_target_db=-6.0, duck_ramp_ms=40.0
        )
        clicky_raw, _ = aqe.generate_quality_stimulus(
            apply_internal_duck=True, duck_target_db=-6.0, duck_ramp_ms=0.0
        )
        res_smooth = aqe.analyze_ducking_envelope(aqe.quantize_s16le(smooth_raw), layout)
        res_clicky = aqe.analyze_ducking_envelope(aqe.quantize_s16le(clicky_raw), layout)

        self.assertAlmostEqual(res_smooth.achieved_duck_db, -6.0, delta=0.5)
        self.assertAlmostEqual(res_smooth.unduck_return_delta_db, 0.0, delta=0.3)
        self.assertFalse(res_smooth.zipper_click_detected)
        assert res_smooth.duck_settle_ms is not None
        self.assertGreater(res_smooth.duck_settle_ms, 15.0)
        self.assertLess(res_smooth.duck_settle_ms, 60.0)

        self.assertAlmostEqual(res_clicky.achieved_duck_db, -6.0, delta=0.5)
        self.assertTrue(res_clicky.zipper_click_detected)
        self.assertGreaterEqual(len(res_clicky.zipper_clicks), 1)

    def test_parse_bench_matrix_three_pipelines(self) -> None:
        sample = {
            "duration_ms": 500,
            "dsp": [
                {"name": "jitter_0ms_loss_0pct", "jitter_ms": 0, "loss_pct": 0.0, "snr_db": 90.0, "glitch_count": 0},
                {"name": "jitter_5ms_loss_1pct", "jitter_ms": 5, "loss_pct": 1.0, "snr_db": 16.5, "glitch_count": 3},
            ],
            "live_pipeline": [
                {"name": "jitter_0ms_loss_0pct", "jitter_ms": 0, "loss_pct": 0.0, "snr_db": 90.1, "glitch_count": 0},
                {
                    "name": "jitter_5ms_loss_1pct",
                    "jitter_ms": 5,
                    "loss_pct": 1.0,
                    "snr_db": 39.2,
                    "glitch_count": 0,
                    "plc_frames": 2,
                },
            ],
            "fec_pipeline": [
                {"name": "jitter_0ms_loss_0pct", "jitter_ms": 0, "loss_pct": 0.0, "snr_db": 46.8, "glitch_count": 0},
                {
                    "name": "jitter_5ms_loss_1pct",
                    "jitter_ms": 5,
                    "loss_pct": 1.0,
                    "snr_db": 45.4,
                    "glitch_count": 0,
                    "fec_recovered": 2,
                },
            ],
        }
        parsed = aqe.parse_bench_matrix(sample)
        self.assertEqual(len(parsed["scenarios"]), 2)
        self.assertEqual(parsed["summary"]["legacy"]["total_glitches"], 3)
        self.assertEqual(parsed["summary"]["plc"]["total_plc_frames"], 2)
        self.assertEqual(parsed["summary"]["fec"]["total_fec_recovered"], 2)
        self.assertAlmostEqual(parsed["summary"]["fec"]["mean_impaired_snr_db"], 45.4, delta=0.01)

        with self.assertRaises(ValueError):
            aqe.parse_bench_matrix({"duration_ms": 500, "dsp": []})

    def test_run_io_fabric_bench_fails_loudly_on_nonzero_exit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_bin = _write_fake_exec(
                Path(td) / "io-fabric",
                "import sys\nsys.stderr.write('simulated bench boom\\n')\nsys.exit(7)\n",
            )
            with self.assertRaises(RuntimeError) as ctx:
                aqe.run_io_fabric_bench(local_bin=str(fake_bin), duration_ms=100)
            self.assertIn("7", str(ctx.exception))
            self.assertIn("simulated bench boom", str(ctx.exception))

    def test_align_capture_to_stimulus_recovers_shift(self) -> None:
        stim, layout = aqe.generate_quality_stimulus(apply_internal_duck=False)
        sr = layout.sample_rate_hz
        # Positive shift: capture has 134 ms leading silence.
        lead = int(round(0.134 * sr))
        delayed = np.concatenate((np.zeros(lead), stim))
        _, shift_pos_ms = aqe.align_capture_to_stimulus(delayed, stim, sample_rate_hz=sr)
        self.assertAlmostEqual(shift_pos_ms, 134.0, delta=4.0)

        # Negative shift: capture starts 48 ms into the stimulus.
        skip = int(round(0.048 * sr))
        early = stim[skip:]
        _, shift_neg_ms = aqe.align_capture_to_stimulus(early, stim, sample_rate_hz=sr)
        self.assertAlmostEqual(shift_neg_ms, -48.0, delta=4.0)

    def test_run_live_always_restores_duck_gain_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            log_file = td_path / "duck_calls.log"
            fake_io = _write_fake_exec(
                td_path / "io-fabric",
                f"""import json, sys, time
args = sys.argv[1:]
if args[0] == "duck":
    with open({str(log_file)!r}, "a", encoding="utf-8") as f:
        f.write(" ".join(args) + "\\n")
    sys.exit(0)
if args[0] == "capture-wav":
    time.sleep(0.4)
    print(json.dumps({{"ok": True}}))
    sys.exit(0)
sys.exit(2)
""",
            )
            fake_pw = _write_fake_exec(
                td_path / "pw-play",
                "import sys, time\ntime.sleep(0.3)\nsys.stderr.write('pw-play crashed\\n')\nsys.exit(3)\n",
            )
            args = aqe.build_parser().parse_args(
                [
                    "--live",
                    "--local-bin",
                    str(fake_io),
                    "--duck-peer",
                    "peer-alpha",
                    "--duration-s",
                    "6.0",
                    "--out-dir",
                    str(td_path / "out"),
                ]
            )
            # Patch layout so duck engages immediately, and interrupt the hold sleep
            # to verify the `finally:` block restores duck gain to 0.
            orig_build = aqe.build_layout
            orig_sleep = aqe.time.sleep
            sleep_calls = 0

            def fast_layout(*a, **kw):
                lay = orig_build(*a, **kw)
                lay.duck_start_s = 0.01
                lay.duck_hold_end_s = 2.0
                return lay

            def interrupt_hold_sleep(seconds: float) -> None:
                nonlocal sleep_calls
                sleep_calls += 1
                if seconds > 1.0:
                    raise RuntimeError("simulated interrupt while ducked")
                orig_sleep(min(seconds, 0.05))

            with (
                mock.patch.object(aqe.shutil, "which", return_value=str(fake_pw)),
                mock.patch.object(aqe, "build_layout", side_effect=fast_layout),
                mock.patch.object(aqe.time, "sleep", side_effect=interrupt_hold_sleep),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    aqe.run_live(args)
            self.assertIn("simulated interrupt while ducked", str(ctx.exception))
            calls = log_file.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(calls, ["duck peer-alpha -60", "duck peer-alpha 0"])

    def test_wav_roundtrip_and_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav_path = Path(td) / "tone.wav"
            tone = aqe.make_dual_tone(0.1, sample_rate_hz=aqe.SAMPLE_RATE_HZ)
            aqe.write_wav_s16le(wav_path, tone, sample_rate_hz=aqe.SAMPLE_RATE_HZ, channels=2)
            readback, sr = aqe.read_wav_mono_f64(wav_path)
            self.assertEqual(sr, aqe.SAMPLE_RATE_HZ)
            self.assertEqual(len(readback), len(tone))
            self.assertLess(float(np.max(np.abs(readback - tone))), 2e-4)

            with self.assertRaises(FileNotFoundError):
                aqe.read_wav_mono_f64(Path(td) / "does-not-exist.wav")

    def test_cli_self_test_and_clean_render(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "st"
            rc = aqe.main(["--self-test", "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            png = out_dir / "audio_quality_report.png"
            js = out_dir / "audio_quality_report.json"
            self.assertTrue(png.is_file())
            self.assertGreater(png.stat().st_size, 20_000)
            self.assertEqual(png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            data = json.loads(js.read_text(encoding="utf-8"))
            self.assertTrue(data["passed"])
            self.assertEqual(data["clean"]["glitch_count"], 0)
            self.assertEqual(data["impaired"]["glitch_count"], 2)
            self.assertEqual(data["impaired"]["dropout_count"], 1)

            # Also cover the 0-glitch clean-slice branch of render_quality_report_png.
            raw, layout = aqe.generate_quality_stimulus(apply_internal_duck=True)
            clean_res, hp_clean = aqe.analyze_glitches(
                aqe.quantize_s16le(raw),
                sample_rate_hz=layout.sample_rate_hz,
                segment_start_s=layout.tone_start_s,
                segment_end_s=layout.tone_end_s,
            )
            clean_png = Path(td) / "clean.png"
            aqe.render_quality_report_png(
                out_path=clean_png,
                title="Clean Reference",
                subtitle="0 glitches",
                samples=raw,
                hp_residual=hp_clean,
                layout=layout,
                glitch_res=clean_res,
                dtx_res=aqe.analyze_dtx_wake(raw, layout),
                duck_res=aqe.analyze_ducking_envelope(raw, layout),
            )
            self.assertGreater(clean_png.stat().st_size, 20_000)


if __name__ == "__main__":
    unittest.main()
