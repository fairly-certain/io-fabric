//! Arbitrary N-track PCM audio mixer with per-track tenths-of-dB gain/ducking.

use std::collections::BTreeMap;

/// Convert tenths of a dB (e.g. `0` = unity, `-60` = `-6.0 dB`) to a linear multiplier.
#[must_use]
pub fn tenths_db_to_linear(tenths_db: i16) -> f32 {
    if tenths_db <= -960 {
        return 0.0;
    }
    10.0_f32.powf(f32::from(tenths_db) / 200.0)
}

/// Multi-peer audio mixer supporting any number of concurrent tracks.
#[derive(Clone, Debug, Default)]
pub struct AudioMixer {
    gains_tenths_db: BTreeMap<u32, i16>,
}

impl AudioMixer {
    /// Set gain/ducking in tenths of a dB for `track_id` (`0` = 0 dB, `-60` = -6 dB).
    pub fn set_track_gain(&mut self, track_id: u32, gain_tenths_db: i16) {
        self.gains_tenths_db.insert(track_id, gain_tenths_db);
    }

    /// Mix an arbitrary slice of `(track_id, samples)` buffers into `out` with saturating headroom.
    pub fn mix_into(&self, tracks: &[(u32, &[i16])], out: &mut [i16]) {
        let mut accum = vec![0i32; out.len()];
        for &(track_id, samples) in tracks {
            let db = self.gains_tenths_db.get(&track_id).copied().unwrap_or(0);
            let gain = tenths_db_to_linear(db);
            for (acc, &s) in accum.iter_mut().zip(samples.iter()) {
                let scaled = (f32::from(s) * gain).round() as i32;
                *acc = acc.saturating_add(scaled);
            }
        }
        for (dst, acc) in out.iter_mut().zip(accum) {
            *dst = acc.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixes_multiple_tracks_with_ducking_and_saturates_cleanly() {
        let mut mixer = AudioMixer::default();
        mixer.set_track_gain(1, 0); // unity
        mixer.set_track_gain(2, -60); // ~0.5x (-6 dB)

        let t1 = [10_000i16; 4];
        let t2 = [10_000i16; 4];
        let mut out = [0i16; 4];
        mixer.mix_into(&[(1, &t1), (2, &t2)], &mut out);
        assert!(out[0] > 14_900 && out[0] < 15_100);

        // Clipping saturation must never wrap.
        let loud = [30_000i16; 4];
        mixer.mix_into(&[(1, &loud), (1, &loud)], &mut out);
        assert_eq!(out[0], i16::MAX);
    }
}
