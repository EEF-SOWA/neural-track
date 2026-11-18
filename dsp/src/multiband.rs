//! Three-band downward compressor in front of the glue stage.
//!
//! An LR4 crossover tree splits the audio: low = LP1, mid = LP2(HP1), high = HP2(HP1), with the
//! low band passed through the LR4 allpass at the high crossover so all three line up. The bands
//! then sum to an allpass of the input, flat in level, and each band's own signal drives its
//! detector. At amount 0 the stage is skipped, so the neutral chain stays a bit-exact wire; turning
//! it on or off crossfades over 20 ms, which hides the allpass's phase step.
//!
//! Like the glue, a band is compressed only when it rises above its own reference level, so the
//! stage acts the same at any input level. The reference rises over 0.2 s and falls over 3 s, so
//! a band that was empty does not duck what enters it. There is no makeup: the analyzer and tone fit never see this
//! stage, so a per-band makeup would leave a tilt nothing corrects; the loudness loop restores
//! the overall level instead. `amount` scales the gain reduction, so the onset is continuous.

use std::f32::consts::{FRAC_1_SQRT_2, TAU};

pub const XOVER_LOW_HZ: f32 = 150.0;
pub const XOVER_HIGH_HZ: f32 = 3_000.0;
/// A band is compressed above its 3 s level plus this.
const THRESHOLD_DB: f32 = 2.0;
const RATIO: f32 = 3.0;
const KNEE_DB: f32 = 6.0;
const MAX_GR_DB: f32 = 12.0;

#[inline]
fn flush(v: f32) -> f32 {
    if v.abs() < 1e-30 {
        0.0
    } else {
        v
    }
}

/// Transposed direct-form II biquad with `a0 = 1`.
#[derive(Clone, Copy, Default)]
struct Bq {
    b: [f32; 3],
    a: [f32; 2],
}

impl Bq {
    /// RBJ allpass with Q = 1/sqrt 2: the phase of an LR4 crossover at `f`.
    fn allpass(f: f32, sample_rate: f32) -> Self {
        let w = TAU * f.min(sample_rate * 0.45) / sample_rate;
        let (sin, cos) = w.sin_cos();
        let alpha = sin * FRAC_1_SQRT_2;
        let a0 = 1.0 + alpha;
        let (a1, a2) = (-2.0 * cos / a0, (1.0 - alpha) / a0);
        Self { b: [a2, a1, 1.0], a: [a1, a2] }
    }

    /// RBJ Butterworth (Q = 1/sqrt 2) low- or high-pass.
    fn butterworth(f: f32, sample_rate: f32, high: bool) -> Self {
        let w = TAU * f.min(sample_rate * 0.45) / sample_rate;
        let (sin, cos) = w.sin_cos();
        let alpha = sin * FRAC_1_SQRT_2;
        let a0 = 1.0 + alpha;
        let (b0, b1) = if high {
            ((1.0 + cos) * 0.5, -(1.0 + cos))
        } else {
            ((1.0 - cos) * 0.5, 1.0 - cos)
        };
        Self { b: [b0 / a0, b1 / a0, b0 / a0], a: [-2.0 * cos / a0, (1.0 - alpha) / a0] }
    }

    #[inline]
    fn run(&self, z: &mut [f32; 2], x: f32) -> f32 {
        let y = self.b[0] * x + z[0];
        z[0] = flush(self.b[1] * x - self.a[0] * y + z[1]);
        z[1] = flush(self.b[2] * x - self.a[1] * y);
        y
    }
}

/// A Linkwitz-Riley 4th-order filter: the same Butterworth twice, with its own state per channel.
#[derive(Clone, Copy, Default)]
struct Lr4 {
    bq: Bq,
    z: [[[f32; 2]; 2]; 2],
}

impl Lr4 {
    fn new(f: f32, sample_rate: f32, high: bool) -> Self {
        Self { bq: Bq::butterworth(f, sample_rate, high), z: [[[0.0; 2]; 2]; 2] }
    }

    #[inline]
    fn run(&mut self, ch: usize, x: f32) -> f32 {
        let y = self.bq.run(&mut self.z[ch][0], x);
        self.bq.run(&mut self.z[ch][1], y)
    }

    fn reset(&mut self) {
        self.z = [[[0.0; 2]; 2]; 2];
    }
}

/// One band's level detector and gain envelope.
#[derive(Clone, Copy, Default)]
struct Band {
    a_rms: f32,
    a_attack: f32,
    a_release: f32,
    rms_sq: f32,
    lvl_sq: f32,
    /// Samples left in the warm-up, during which the 3 s level follows ten times faster so a
    /// fresh start is not read as a level jump.
    warm: usize,
    /// Smoothed gain reduction in dB (<= 0).
    env_db: f32,
}

impl Band {
    fn set_times(&mut self, sr: f32, rms_s: f32, attack_s: f32, release_s: f32) {
        let coeff = |s: f32| 1.0 - (-1.0 / (s * sr)).exp();
        (self.a_rms, self.a_attack, self.a_release) = (coeff(rms_s), coeff(attack_s), coeff(release_s));
    }

    fn reset(&mut self, warm: usize) {
        (self.rms_sq, self.lvl_sq, self.env_db, self.warm) = (0.0, 0.0, 0.0, warm);
    }

    /// Feed one detector sample's power; returns the band gain (linear). `a_lvl` is the
    /// reference level's (rise, fall) coefficient pair.
    #[inline]
    fn step(&mut self, power: f32, a_lvl: (f32, f32), amount: f32) -> f32 {
        self.rms_sq = flush(self.rms_sq + self.a_rms * (power - self.rms_sq));
        // The reference rises fast and falls slowly: a band that was empty (a breakdown) must
        // not read the next entry as a 30 dB jump and duck it for seconds.
        let a_lvl = if self.rms_sq > self.lvl_sq { a_lvl.0 } else { a_lvl.1 };
        let a_lvl = if self.warm > 0 {
            self.warm -= 1;
            (10.0 * a_lvl).min(1.0)
        } else {
            a_lvl
        };
        self.lvl_sq = flush(self.lvl_sq + a_lvl * (self.rms_sq - self.lvl_sq));
        let target = if self.rms_sq < 1e-12 || self.lvl_sq < 1e-12 {
            0.0
        } else {
            amount * gain_reduction_db(10.0 * (self.rms_sq / self.lvl_sq).log10())
        };
        let a = if target < self.env_db { self.a_attack } else { self.a_release };
        self.env_db = flush(self.env_db + a * (target - self.env_db));
        10f32.powf(self.env_db / 20.0)
    }
}

/// Soft-knee downward curve: gain reduction (dB, <= 0) for a band `level_db` over its 3 s level.
fn gain_reduction_db(level_db: f32) -> f32 {
    let over = level_db - THRESHOLD_DB;
    let slope = 1.0 / RATIO - 1.0;
    let gr = if 2.0 * over < -KNEE_DB {
        0.0
    } else if 2.0 * over <= KNEE_DB {
        slope * (over + 0.5 * KNEE_DB).powi(2) / (2.0 * KNEE_DB)
    } else {
        slope * over
    };
    gr.max(-MAX_GR_DB)
}

pub struct Multiband {
    low_lp: Lr4,
    hp: Lr4,
    mid_lp: Lr4,
    high_hp: Lr4,
    /// The high crossover's allpass on the low band, per channel.
    low_ap: Bq,
    low_ap_z: [[f32; 2]; 2],
    bands: [Band; 3],
    /// Reference level coefficients: rise over 0.2 s, fall over 3 s.
    a_lvl: (f32, f32),
    warm_len: usize,
    /// Crossfade from the input (0) to the band sum (1).
    mix: f32,
    a_mix: f32,
}

impl Multiband {
    pub fn new(sample_rate: f32) -> Self {
        let mut this = Self {
            low_lp: Lr4::default(),
            hp: Lr4::default(),
            mid_lp: Lr4::default(),
            high_hp: Lr4::default(),
            low_ap: Bq::default(),
            low_ap_z: [[0.0; 2]; 2],
            bands: [Band::default(); 3],
            a_lvl: (0.0, 0.0),
            warm_len: 0,
            mix: 0.0,
            a_mix: 0.0,
        };
        this.prepare(sample_rate);
        this
    }

    pub fn prepare(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(1.0);
        self.low_lp = Lr4::new(XOVER_LOW_HZ, sr, false);
        self.hp = Lr4::new(XOVER_LOW_HZ, sr, true);
        self.mid_lp = Lr4::new(XOVER_HIGH_HZ, sr, false);
        self.high_hp = Lr4::new(XOVER_HIGH_HZ, sr, true);
        self.low_ap = Bq::allpass(XOVER_HIGH_HZ, sr);
        // The low band averages over 50 ms and moves slowly, or the gain would follow the
        // waveform of the bass and distort it.
        self.bands[0].set_times(sr, 0.050, 0.030, 0.300);
        self.bands[1].set_times(sr, 0.010, 0.005, 0.150);
        self.bands[2].set_times(sr, 0.010, 0.005, 0.150);
        let coeff = |s: f32| 1.0 - (-1.0 / (s * sr)).exp();
        self.a_lvl = (coeff(0.2), coeff(3.0));
        self.warm_len = (0.5 * sr) as usize;
        self.a_mix = 1.0 - (-1.0 / (0.020 * sr / 5.0)).exp();
        self.reset();
    }

    pub fn reset(&mut self) {
        for f in [&mut self.low_lp, &mut self.hp, &mut self.mid_lp, &mut self.high_hp] {
            f.reset();
        }
        self.low_ap_z = [[0.0; 2]; 2];
        for b in &mut self.bands {
            b.reset(self.warm_len);
        }
        self.mix = 0.0;
    }

    /// Band gain reductions in dB, low to high.
    pub fn gains_db(&self) -> [f32; 3] {
        self.bands.map(|b| b.env_db)
    }

    #[inline]
    pub fn process(&mut self, l: f32, r: f32, amount: f32) -> (f32, f32) {
        let on = amount > 1e-4;
        if !on && self.mix < 1e-4 {
            if self.mix != 0.0 {
                // Fully faded out: start cold next time, like a fresh instance.
                self.reset();
            }
            return (l, r);
        }
        self.mix += self.a_mix * (if on { 1.0 } else { 0.0 } - self.mix);
        let mut split = [[0.0f32; 3]; 2];
        let mut power = [0.0f32; 3];
        for (ch, x) in [l, r].into_iter().enumerate() {
            let low = self.low_ap.run(&mut self.low_ap_z[ch], self.low_lp.run(ch, x));
            let upper = self.hp.run(ch, x);
            let mid = self.mid_lp.run(ch, upper);
            let high = self.high_hp.run(ch, upper);
            split[ch] = [low, mid, high];
            for k in 0..3 {
                power[k] += 0.5 * split[ch][k] * split[ch][k];
            }
        }
        let mut gain = [1.0f32; 3];
        for (k, band) in self.bands.iter_mut().enumerate() {
            gain[k] = band.step(power[k], self.a_lvl, amount);
        }
        let mut out = [l, r];
        for (ch, o) in out.iter_mut().enumerate() {
            let wet: f32 = (0..3).map(|k| gain[k] * split[ch][k]).sum();
            *o += self.mix * (wet - *o);
        }
        (out[0], out[1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(i: usize, f: f32, amp: f32) -> f32 {
        amp * (TAU * f * i as f32 / 48_000.0).sin()
    }

    #[test]
    fn amount_zero_is_the_input_exactly() {
        let mut m = Multiband::new(48_000.0);
        for i in 0..20_000 {
            let x = sine(i, 80.0, 0.5) + sine(i, 1_000.0, 0.3) + sine(i, 9_000.0, 0.1);
            assert_eq!(m.process(x, -x, 0.0), (x, -x), "sample {i}");
        }
    }

    /// The bands sum to an allpass: every frequency keeps its level when nothing compresses.
    #[test]
    fn the_band_sum_is_flat() {
        for f in [40.0, 150.0, 600.0, 3_000.0, 12_000.0] {
            let mut m = Multiband::new(48_000.0);
            let (mut out, mut inp) = (0.0f64, 0.0f64);
            for i in 0..48_000 {
                // Quiet and steady: below every threshold once the 3 s level has warmed up.
                let x = sine(i, f, 0.1);
                let (y, _) = m.process(x, x, 1e-3);
                if i >= 24_000 {
                    (out, inp) = (out + (y * y) as f64, inp + (x * x) as f64);
                }
            }
            let db = 10.0 * (out / inp).log10();
            assert!(db.abs() < 0.05, "{f} Hz: {db:+.3} dB");
        }
    }

    /// A kick burst must be caught by the low band alone: the mid detector is a true LR4 band,
    /// so the kick does not pump the 1 kHz content above it.
    #[test]
    fn a_bass_burst_compresses_only_the_low_band() {
        let mut m = Multiband::new(48_000.0);
        let (mut low_min, mut mid_min) = (0.0f32, 0.0f32);
        for i in 0..48_000 * 6 {
            let t = (i % 24_000) as f32 / 48_000.0;
            // Bursts only after 3 s of steady material, so the 3 s level has settled.
            let kick = if i > 48_000 * 3 && t < 0.15 { sine(i, 60.0, 0.8) } else { 0.0 };
            let x = kick + sine(i, 1_000.0, 0.2);
            m.process(x, x, 1.0);
            if i > 48_000 * 3 {
                let g = m.gains_db();
                (low_min, mid_min) = (low_min.min(g[0]), mid_min.min(g[1]));
            }
        }
        assert!(low_min < -2.0, "low band {low_min} dB");
        assert!(mid_min > -0.5, "mid band {mid_min} dB");
    }

    /// A drop: the bass enters a band that held nothing for seconds. It must not be ducked hard
    /// and then swell in.
    #[test]
    fn a_band_that_was_empty_does_not_duck_a_new_entry() {
        let mut m = Multiband::new(48_000.0);
        let entry = 48_000 * 6;
        let mut at = Vec::new();
        for i in 0..entry + 48_000 * 3 {
            let bass = if i >= entry { sine(i, 60.0, 0.5) } else { 0.0 };
            let x = sine(i, 1_000.0, 0.2) + bass;
            m.process(x, x, 1.0);
            for (k, s) in [0.1f32, 0.5, 1.0, 2.0].iter().enumerate() {
                if i == entry + (s * 48_000.0) as usize {
                    at.push((k, *s, m.gains_db()[0]));
                }
            }
        }
        // A compressor still catches the entry itself (about -5 dB for 100 ms); what must not
        // happen is the old multi-second swell (-7 dB at 0.5 s, -4 dB at 1 s).
        assert!(at[1].2 > -2.0 && at[2].2 > -0.5, "low band after the entry: {at:?}");
    }

    #[test]
    fn a_steady_bass_tone_is_left_clean() {
        let mut m = Multiband::new(48_000.0);
        let n = 48_000;
        let mut out = Vec::with_capacity(n);
        for i in 0..3 * n {
            let (y, _) = m.process(sine(i, 50.0, 0.7), sine(i, 50.0, 0.7), 1.0);
            if i >= 2 * n {
                out.push(y as f64);
            }
        }
        let total = out.iter().map(|v| v * v).sum::<f64>() / n as f64;
        let w = std::f64::consts::TAU * 50.0 / 48_000.0;
        let (re, im) = out.iter().enumerate().fold((0.0, 0.0), |(re, im), (i, v)| {
            (re + v * (w * i as f64).cos(), im + v * (w * i as f64).sin())
        });
        let fund = 2.0 * (re * re + im * im) / (n * n) as f64;
        let thd = ((total - fund).max(0.0) / fund).sqrt();
        assert!(thd < 0.003, "THD {:.3} %", thd * 100.0);
    }

    #[test]
    fn the_curve_is_continuous_and_bounded() {
        assert_eq!(gain_reduction_db(-10.0), 0.0);
        assert!(gain_reduction_db(THRESHOLD_DB) < 0.0, "inside the knee");
        let mut last = 0.0;
        for i in 0..400 {
            let g = gain_reduction_db(-10.0 + i as f32 * 0.1);
            assert!(g <= last + 1e-6 && g >= -MAX_GR_DB, "{i}: {g}");
            last = g;
        }
    }
}
