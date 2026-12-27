//! Dynamic tone bands: brief cuts at 2, 4 and 8 kHz when a moment is harsher than masters get
//! (sibilance, a cymbal crash, a bright synth stab).
//!
//! The static tone fit already corrects lasting brightness every 200 ms; this stage only catches
//! moments. The detector is the band's share of the broadband power on a fast envelope, so a
//! full-band jump (a drop) leaves the share alone and is not cut. A band is cut only while its
//! share is above what [`THRESHOLD_DB`] says real masters reach.
//!
//! The audio path is `x + Σ (g - 1) · BP(x)`, a band-pass bell whose gain moves per sample
//! without recomputing coefficients. At amount 0 the stage is skipped.

use crate::tone::CENTERS;
use std::f32::consts::TAU;

/// The ten-band indices this stage works on: 2, 4 and 8 kHz.
pub const BANDS: [usize; 3] = [6, 7, 8];
/// Same width as the tone meter's bands.
const BAND_Q: f32 = 1.4;
/// Per band, p99 of the fast share (dB) over the SonicMaster masters, from
/// `neural-track-train dyn-stats data/sonicmaster --max-seconds 45` (143 songs; p95 sits 2-4 dB lower).
// shortcut: fixed to the built-in master set, a loaded reference does not move them; derive them
// from the reference curve once references carry more than a ten-band average.
pub const THRESHOLD_DB: [f32; 3] = [-4.4, -5.6, -5.3];
const RATIO: f32 = 4.0;
const MAX_CUT_DB: f32 = 6.0;
const ATTACK_S: f32 = 0.002;
const RELEASE_S: f32 = 0.060;
/// dB to log2 of the linear gain.
const DB_TO_LOG2: f32 = 0.166_096_4;

#[inline]
fn flush(v: f32) -> f32 {
    if v.abs() < 1e-30 {
        0.0
    } else {
        v
    }
}

pub struct DynTone {
    /// RBJ band-pass (peak gain 1) per band: `b0, b2, a1, a2`, `b1` is zero.
    coeff: [[f32; 4]; 3],
    z: [[[f32; 2]; 3]; 2],
    env_band: [f32; 3],
    env_all: f32,
    a_attack: f32,
    a_release: f32,
    /// Current cut per band in dB (<= 0).
    cut_db: [f32; 3],
    /// Samples before the envelopes are trusted after a reset; a cold start reads as a spike.
    warm: usize,
    warm_len: usize,
}

impl DynTone {
    pub fn new(sample_rate: f32) -> Self {
        let mut this = Self {
            coeff: [[0.0; 4]; 3],
            z: [[[0.0; 2]; 3]; 2],
            env_band: [0.0; 3],
            env_all: 0.0,
            a_attack: 0.0,
            a_release: 0.0,
            cut_db: [0.0; 3],
            warm: 0,
            warm_len: 0,
        };
        this.prepare(sample_rate);
        this
    }

    pub fn prepare(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(1.0);
        for (c, k) in self.coeff.iter_mut().zip(BANDS) {
            let w = TAU * CENTERS[k].min(sr * 0.45) / sr;
            let (sin, cos) = w.sin_cos();
            let alpha = sin / (2.0 * BAND_Q);
            let a0 = 1.0 + alpha;
            *c = [alpha / a0, -alpha / a0, -2.0 * cos / a0, (1.0 - alpha) / a0];
        }
        let coeff = |s: f32| 1.0 - (-1.0 / (s * sr)).exp();
        (self.a_attack, self.a_release) = (coeff(ATTACK_S), coeff(RELEASE_S));
        self.warm_len = (0.010 * sr) as usize;
        self.reset();
    }

    pub fn reset(&mut self) {
        self.z = [[[0.0; 2]; 3]; 2];
        (self.env_band, self.env_all, self.cut_db) = ([0.0; 3], 0.0, [0.0; 3]);
        self.warm = self.warm_len;
    }

    /// Cut per band in dB, 2 kHz first.
    pub fn cuts_db(&self) -> [f32; 3] {
        self.cut_db
    }

    #[inline]
    fn follow(env: &mut f32, power: f32, attack: f32, release: f32) {
        let a = if power > *env { attack } else { release };
        *env = flush(*env + a * (power - *env));
    }

    /// Run the filters and detector on one sample; returns the three band signals per channel.
    #[inline]
    fn detect(&mut self, l: f32, r: f32) -> [[f32; 3]; 2] {
        let mut bands = [[0.0f32; 3]; 2];
        let mut power = [0.0f32; 3];
        for (ch, x) in [l, r].into_iter().enumerate() {
            for k in 0..3 {
                let [b0, b2, a1, a2] = self.coeff[k];
                let z = &mut self.z[ch][k];
                let y = flush(b0 * x + z[0]);
                z[0] = flush(-a1 * y + z[1]);
                z[1] = flush(b2 * x - a2 * y);
                bands[ch][k] = y;
                power[k] += 0.5 * y * y;
            }
        }
        let (att, rel) = (self.a_attack, self.a_release);
        Self::follow(&mut self.env_all, 0.5 * (l * l + r * r), att, rel);
        for (env, p) in self.env_band.iter_mut().zip(power) {
            Self::follow(env, p, att, rel);
        }
        bands
    }

    /// Each band's share of the broadband power in dB, or `None` in silence.
    pub fn shares_db(&self) -> Option<[f32; 3]> {
        (self.env_all > 1e-10).then(|| self.env_band.map(|b| 10.0 * (b.max(1e-20) / self.env_all).log10()))
    }

    /// Feed the detector only; for measuring thresholds offline.
    pub fn measure(&mut self, l: f32, r: f32) -> Option<[f32; 3]> {
        self.detect(l, r);
        self.shares_db()
    }

    #[inline]
    pub fn process(&mut self, l: f32, r: f32, amount: f32) -> (f32, f32) {
        if amount < 1e-4 {
            // Clear the state once on the way off, so a later start warms up from silence.
            if self.warm < self.warm_len {
                self.reset();
            }
            return (l, r);
        }
        let bands = self.detect(l, r);
        if self.warm > 0 {
            self.warm -= 1;
            return (l, r);
        }
        let shares = self.shares_db();
        let mut g = [1.0f32; 3];
        for k in 0..3 {
            let over = shares.map_or(0.0, |s| s[k] - THRESHOLD_DB[k]);
            self.cut_db[k] = if over > 0.0 {
                -amount * (over * (1.0 - 1.0 / RATIO)).min(MAX_CUT_DB)
            } else {
                0.0
            };
            g[k] = (self.cut_db[k] * DB_TO_LOG2).exp2();
        }
        let mut out = [l, r];
        for (ch, o) in out.iter_mut().enumerate() {
            for k in 0..3 {
                *o += (g[k] - 1.0) * bands[ch][k];
            }
        }
        (out[0], out[1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(seed: &mut u32) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        *seed as f32 / u32::MAX as f32 - 0.5
    }

    /// A dull, steady mix: lowpassed noise plus a bass tone, well under every threshold.
    struct Mix {
        seed: u32,
        lp: f32,
    }

    impl Mix {
        fn next(&mut self, i: usize) -> f32 {
            self.lp += 0.05 * (noise(&mut self.seed) - self.lp);
            0.5 * self.lp + 0.2 * (TAU * 80.0 * i as f32 / 48_000.0).sin()
        }
    }

    #[test]
    fn a_dull_mix_is_bit_exact_with_the_stage_on() {
        let mut d = DynTone::new(48_000.0);
        let mut mix = Mix { seed: 7, lp: 0.0 };
        for i in 0..48_000 {
            let x = mix.next(i);
            assert_eq!(d.process(x, x, 1.0), (x, x), "sample {i}");
        }
    }

    #[test]
    fn a_sibilant_burst_is_cut_at_8k_and_not_at_2k() {
        let mut d = DynTone::new(48_000.0);
        let mut mix = Mix { seed: 7, lp: 0.0 };
        let mut seed = 99u32;
        let mut deepest = [0.0f32; 3];
        for i in 0..48_000 {
            // 100 ms at 0.5 s of a noisy 7.5 kHz tone: an "s". The share can never pass 0 dB, so 8 kHz can be
            // at most 5.3 dB over its threshold and the cut at most 4 dB.
            let s = (TAU * 7_500.0 * i as f32 / 48_000.0).sin() * (1.0 + 0.5 * noise(&mut seed));
            let burst = if (24_000..28_800).contains(&i) { 0.8 * s } else { 0.0 };
            let x = mix.next(i) + burst;
            d.process(x, x, 1.0);
            for (m, c) in deepest.iter_mut().zip(d.cuts_db()) {
                *m = m.min(c);
            }
        }
        assert!(deepest[2] < -3.0 && deepest[0] > -1.0, "{deepest:?}");
    }

    /// A drop: everything 20 dB louder at once. The shares do not move, so nothing is cut.
    #[test]
    fn a_full_band_jump_is_not_cut() {
        let mut d = DynTone::new(48_000.0);
        let mut mix = Mix { seed: 7, lp: 0.0 };
        let mut deepest = 0.0f32;
        for i in 0..96_000 {
            let x = mix.next(i) * if i < 48_000 { 0.1 } else { 1.0 };
            d.process(x, x, 1.0);
            deepest = d.cuts_db().iter().fold(deepest, |m, c| m.min(*c));
        }
        assert!(deepest > -0.5, "{deepest}");
    }

    #[test]
    fn amount_zero_is_the_input_exactly() {
        let mut d = DynTone::new(48_000.0);
        let mut seed = 3u32;
        for i in 0..10_000 {
            let x = noise(&mut seed);
            assert_eq!(d.process(x, -x, 0.0), (x, -x), "sample {i}");
        }
    }

    /// Switching off drops the cut at once, and switching back on warms up from silence.
    #[test]
    fn switching_off_resets_the_cut() {
        let mut d = DynTone::new(48_000.0);
        let tone = |i: usize| 0.4 * (TAU * 7_500.0 * i as f32 / 48_000.0).sin();
        for i in 0..24_000 {
            d.process(tone(i), tone(i), 1.0);
        }
        assert!(d.cuts_db()[2] < 0.0, "{:?}", d.cuts_db());
        d.process(0.0, 0.0, 0.0);
        assert_eq!(d.cuts_db(), [0.0; 3]);
        for i in 24_000..24_000 + 480 {
            let x = tone(i);
            assert_eq!(d.process(x, x, 1.0), (x, x), "sample {i}");
        }
    }
}
