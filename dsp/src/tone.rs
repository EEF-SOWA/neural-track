//! Ten-band tone profile, target curves and the fit onto the three-band EQ.
//!
//! The profile is a filter-bank decomposition, not an FFT: ten constant-Q band-passes at
//! [`CENTERS`] run on the signal and their energies are normalised by the sum. That keeps the
//! meter allocation-free and cheap enough for the audio thread, and — more important — makes a
//! measured curve and a target curve comparable by construction, because both are read through
//! the same bank.
//!
//! The bands are an octave wide (Q 1.4), so one shelf moves two or three of them. That is what
//! [`fit_eq_gains`] is for: it solves for the three filter gains that best explain the ten-band
//! error instead of pretending the bands are independent.

use std::f32::consts::TAU;

pub const N_BANDS: usize = 10;

/// Nominal band centre, used for the filters, the EQ response fit and display.
pub const CENTERS: [f32; N_BANDS] = [
    31.5, 63.0, 125.0, 250.0, 500.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0, 16_000.0,
];

/// Band-pass quality factor: about one octave wide.
const BAND_Q: f32 = 1.4;

/// Largest correction the reference match may add per EQ band.
pub const MAX_MATCH_DB: f32 = 3.0;

/// Relative band weight in the fit. The two extremes are trusted less: the sub band holds few
/// cycles in a short window and the top band sits close to Nyquist at 44.1 kHz.
const BAND_WEIGHT: [f32; N_BANDS] = [0.5, 0.8, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.9, 0.6];

/// Default target: the median ten-band shape of the 143 SonicMaster masters in
/// `data/sonicmaster`, measured with [`ToneMeter`] over the first 45 s of each. The eleven
/// Ozone masters in `data/ozone/out` land within 3 dB of it on every band. Regenerate with
/// `cargo run -p neural-master-train -- tone-target data/sonicmaster`.
pub const DEFAULT_TARGET_DB: [f32; N_BANDS] = [
    -14.5, -8.6, -6.9, -7.3, -8.0, -10.1, -12.9, -16.5, -19.6, -29.0,
];

#[inline]
fn flush(x: f32) -> f32 {
    if x.abs() < 1e-20 {
        0.0
    } else {
        x
    }
}

/// Band energy relative to the total, in dB. The ten linear values sum to one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToneProfile {
    pub db: [f32; N_BANDS],
}

impl ToneProfile {
    pub const FLAT: Self = Self { db: [0.0; N_BANDS] };

    pub const fn from_db(db: [f32; N_BANDS]) -> Self {
        Self { db }
    }

    /// Build from per-band energies, which may be in any common scale.
    pub fn from_energy(energy: &[f32; N_BANDS]) -> Self {
        let total: f32 = energy.iter().sum();
        if !(total.is_finite() && total > 1e-20) {
            return Self::FLAT;
        }
        Self {
            db: std::array::from_fn(|k| {
                (10.0 * (energy[k] / total).max(1e-9).log10()).clamp(-60.0, 6.0)
            }),
        }
    }

    /// `target - self` per band, in dB.
    pub fn error_to(&self, target: &Self) -> [f32; N_BANDS] {
        std::array::from_fn(|k| target.db[k] - self.db[k])
    }

    /// True when every band carries the same energy. Silence reads as flat, which is how the
    /// reference match tells "no measurement yet" from a real curve.
    pub fn is_flat(&self) -> bool {
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for d in self.db {
            lo = lo.min(d);
            hi = hi.max(d);
        }
        hi - lo < 1e-4
    }

    /// Largest absolute deviation from `target`, in dB.
    pub fn max_error_to(&self, target: &Self) -> f32 {
        self.error_to(target)
            .iter()
            .fold(0.0f32, |m, e| m.max(e.abs()))
    }
}

/// Running ten-band meter. `snapshot` is a 500 ms average for the audio thread;
/// `integrated` is a plain average over everything since the last reset, for whole files.
pub struct ToneMeter {
    /// Per band: `b0, b2, a1, a2`; `b1` is zero for a band-pass and stays implicit.
    coeff: [[f32; 4]; N_BANDS],
    a_smooth: f32,
    sample_rate: f32,
    /// Per channel, per band, two transposed-direct-form-II states.
    z: [[[f32; 2]; N_BANDS]; 2],
    ema: [f32; N_BANDS],
    /// f64: an f32 sum stops absorbing new samples after about 2^24 of them.
    sum: [f64; N_BANDS],
    count: u64,
}

impl ToneMeter {
    pub fn new(sample_rate: f32) -> Self {
        let mut meter = Self {
            coeff: [[0.0; 4]; N_BANDS],
            a_smooth: 0.0,
            sample_rate: sample_rate.max(1.0),
            z: [[[0.0; 2]; N_BANDS]; 2],
            ema: [0.0; N_BANDS],
            sum: [0.0; N_BANDS],
            count: 0,
        };
        meter.set_sample_rate(sample_rate);
        meter
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(1.0);
        self.sample_rate = sr;
        for (coeff, f) in self.coeff.iter_mut().zip(CENTERS) {
            // RBJ band-pass (constant skirt gain, peak gain 1) at the band centre.
            let w = TAU * f.min(sr * 0.45) / sr;
            let (sin, cos) = w.sin_cos();
            let alpha = sin / (2.0 * BAND_Q);
            let a0 = 1.0 + alpha;
            *coeff = [alpha / a0, -alpha / a0, -2.0 * cos / a0, (1.0 - alpha) / a0];
        }
        self.a_smooth = 1.0 - (-1.0 / (0.5 * sr)).exp();
        self.reset();
    }

    pub fn reset(&mut self) {
        self.z = [[[0.0; 2]; N_BANDS]; 2];
        self.ema = [0.0; N_BANDS];
        self.sum = [0.0; N_BANDS];
        self.count = 0;
    }

    #[inline]
    pub fn process(&mut self, l: f32, r: f32) {
        let mut band = [0.0f32; N_BANDS];
        for (c, x) in [l, r].into_iter().enumerate() {
            for k in 0..N_BANDS {
                let [b0, b2, a1, a2] = self.coeff[k];
                let z = &mut self.z[c][k];
                let y = flush(b0 * x + z[0]);
                z[0] = flush(-a1 * y + z[1]);
                z[1] = flush(b2 * x - a2 * y);
                band[k] += y * y;
            }
        }
        for k in 0..N_BANDS {
            self.ema[k] += self.a_smooth * (band[k] - self.ema[k]);
            self.sum[k] += band[k] as f64;
        }
        self.count = self.count.saturating_add(1);
    }

    /// Recent shape (500 ms average). Safe to call at any point on the audio thread.
    pub fn snapshot(&self) -> ToneProfile {
        ToneProfile::from_energy(&self.ema)
    }

    /// Whole-signal shape since the last [`reset`](Self::reset).
    pub fn integrated(&self) -> ToneProfile {
        ToneProfile::from_energy(&self.sum.map(|e| e as f32))
    }

    /// Restart [`integrated`](Self::integrated) without touching the filters or the 500 ms
    /// average, so the live curve does not glitch.
    pub fn reset_integrated(&mut self) {
        self.sum = [0.0; N_BANDS];
        self.count = 0;
    }

    pub fn samples(&self) -> u64 {
        self.count
    }

    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }
}

/// Fit the ten band gains (dB) to a ten-band error, for the ten peaking filters in the chain.
///
/// Solves the weighted least-squares problem `min ||W (R g - e)||²` where each column of `R` is
/// one peaking filter's response at the ten band centres, with a small ridge so a single-band
/// error cannot demand a huge gain. The result is clamped to ±[`MAX_MATCH_DB`].
pub fn fit_band_gains(error_db: &[f32; N_BANDS], sample_rate: f32) -> [f32; N_BANDS] {
    let mut response = [[0.0f32; N_BANDS]; N_BANDS];
    for (k, row) in response.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = band_response_db(CENTERS[k], j, sample_rate);
        }
    }

    let mut a = [[0.0f32; N_BANDS]; N_BANDS];
    let mut b = [0.0f32; N_BANDS];
    for k in 0..N_BANDS {
        let w = BAND_WEIGHT[k];
        for i in 0..N_BANDS {
            b[i] += w * response[k][i] * error_db[k];
            for j in 0..N_BANDS {
                a[i][j] += w * response[k][i] * response[k][j];
            }
        }
    }
    let trace: f32 = (0..N_BANDS).map(|i| a[i][i]).sum();
    let ridge = 0.02 * trace / N_BANDS as f32;
    for (i, row) in a.iter_mut().enumerate() {
        row[i] += ridge;
    }

    solve(a, b).map_or([0.0; N_BANDS], |g| {
        g.map(|gain| gain.clamp(-MAX_MATCH_DB, MAX_MATCH_DB))
    })
}

/// Magnitude response of band `j`'s peaking filter alone, in dB. Shares the coefficient maths
/// with the chain through `chain::band_response_db`.
fn band_response_db(f: f32, band: usize, sample_rate: f32) -> f32 {
    crate::chain::band_response_db(f, band, sample_rate)
}

/// Gaussian elimination with partial pivoting for a small dense system; `None` when the matrix
/// is numerically singular.
fn solve(mut a: [[f32; N_BANDS]; N_BANDS], mut b: [f32; N_BANDS]) -> Option<[f32; N_BANDS]> {
    for col in 0..N_BANDS {
        let pivot = (col..N_BANDS)
            .max_by(|r1, r2| a[*r1][col].abs().total_cmp(&a[*r2][col].abs()))
            .unwrap();
        if !a[pivot][col].abs().is_finite() || a[pivot][col].abs() < 1e-9 {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in (col + 1)..N_BANDS {
            let factor = a[row][col] / a[col][col];
            if factor == 0.0 {
                continue;
            }
            for j in col..N_BANDS {
                a[row][j] -= factor * a[col][j];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0; N_BANDS];
    for row in (0..N_BANDS).rev() {
        let rhs: f32 = (row + 1..N_BANDS)
            .map(|j| a[row][j] * x[j])
            .sum::<f32>()
            .clamp(-f32::MAX, f32::MAX);
        x[row] = (b[row] - rhs) / a[row][row];
        if !x[row].is_finite() {
            return None;
        }
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: f32 = 48_000.0;

    fn tone(freq: f32, amp: f32, i: usize) -> (f32, f32) {
        let s = amp * (TAU * freq * i as f32 / SR).sin();
        (s, s)
    }

    #[test]
    fn a_profile_is_a_distribution_over_the_bands() {
        let energy = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let profile = ToneProfile::from_energy(&energy);
        let total: f32 = profile.db.iter().map(|d| 10f32.powf(d / 10.0)).sum();
        assert!((total - 1.0).abs() < 1e-4, "{total}");
        assert!(profile.db[9] > profile.db[0]);
    }

    #[test]
    fn silence_yields_a_flat_profile_instead_of_nan() {
        let meter = ToneMeter::new(SR);
        assert_eq!(meter.integrated(), ToneProfile::FLAT);
        assert!(meter.snapshot().db.iter().all(|d| d.is_finite()));
    }

    #[test]
    fn the_meter_puts_a_tone_in_the_band_that_contains_it() {
        let mut low = ToneMeter::new(SR);
        let mut high = ToneMeter::new(SR);
        for i in 0..96_000 {
            let (l, r) = tone(63.0, 0.2, i);
            low.process(l, r);
            let (l, r) = tone(8_000.0, 0.2, i);
            high.process(l, r);
        }
        let (low, high) = (low.integrated(), high.integrated());
        let argmax = |p: &ToneProfile| {
            (0..N_BANDS)
                .max_by(|a, b| p.db[*a].total_cmp(&p.db[*b]))
                .unwrap()
        };
        assert_eq!(argmax(&low), 1, "{:?}", low.db);
        assert_eq!(argmax(&high), 8, "{:?}", high.db);
        assert!(low.db[9] < high.db[9] - 20.0);
    }

    #[test]
    fn a_bright_signal_has_more_top_band_energy_than_a_dark_one() {
        let mut dark = ToneMeter::new(SR);
        let mut bright = ToneMeter::new(SR);
        let a = 1.0 - (-TAU * 300.0 / SR).exp();
        let (mut dark_lp, mut bright_lp) = (0.0f32, 0.0f32);
        let mut rng = 0x2545_f491u32;
        for _ in 0..96_000 {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            let white = (rng as f32 / u32::MAX as f32) - 0.5;
            dark_lp += a * (white - dark_lp);
            bright_lp += a * (white - bright_lp);
            let bright_high = white - bright_lp;
            dark.process(dark_lp, dark_lp);
            bright.process(bright_high, bright_high);
        }
        let (dark, bright) = (dark.integrated(), bright.integrated());
        assert!(
            bright.db[8] > dark.db[8] + 6.0,
            "dark {:?} bright {:?}",
            dark.db,
            bright.db
        );
        assert!(
            dark.db[1] > bright.db[1],
            "the dark signal should own the low bands"
        );
    }

    #[test]
    fn the_fit_recovers_a_known_gain_set() {
        for gains in [
            [2.0, -1.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, -2.5, 0.0, 2.0, 0.0, 0.0],
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        ] {
            let error: [f32; N_BANDS] = std::array::from_fn(|k| {
                (0..N_BANDS)
                    .map(|j| gains[j] * band_response_db(CENTERS[k], j, SR))
                    .sum()
            });
            let fitted = fit_band_gains(&error, SR);
            for (fitted, wanted) in fitted.iter().zip(gains) {
                assert!((fitted - wanted).abs() < 0.15, "{gains:?} -> {fitted:?}");
            }
        }
    }

    #[test]
    fn a_zero_error_needs_no_correction() {
        assert_eq!(fit_band_gains(&[0.0; N_BANDS], SR), [0.0; N_BANDS]);
    }

    #[test]
    fn a_single_band_spike_stays_inside_the_limit() {
        let mut error = [0.0; N_BANDS];
        error[3] = 24.0;
        let gains = fit_band_gains(&error, SR);
        assert!(
            gains.iter().all(|g| g.abs() <= MAX_MATCH_DB + 1e-6),
            "{gains:?}"
        );
        assert!(
            gains[3] > 0.0,
            "a 250 Hz excess should ask for gain there: {gains:?}"
        );
    }

    #[test]
    fn matching_profiles_need_no_correction() {
        let target = ToneProfile::from_db(DEFAULT_TARGET_DB);
        assert_eq!(target.error_to(&target), [0.0; N_BANDS]);
        assert_eq!(target.max_error_to(&target), 0.0);
    }
}
