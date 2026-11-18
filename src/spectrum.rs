//! GUI-side output spectrum: Hann-windowed FFT of the newest audio samples (mid, (L+R)/2),
//! averaged over 1/6 octave onto a log-frequency grid and smoothed along frequency, with a 40 ms
//! rise and a slow fall, plus a peak-hold trace that falls slower still. The audio thread only appends samples to
//! `Telemetry`'s ring; all FFT work happens here, once per GUI frame.

use crate::Telemetry;
use std::f32::consts::TAU;
use std::sync::atomic::Ordering;

// shortcut: 4096 points give 12 Hz bins at 48 kHz (85 ms window); a longer window resolves bass
// better but reacts slower and needs a bigger ring.
pub(crate) const FFT_N: usize = 4096;
/// Display points, log-spaced from 20 Hz to 20 kHz (see `freq`).
pub(crate) const POINTS: usize = 256;
const FALL_DB_PER_S: f32 = 30.0;
/// Rise time constant (s): long enough that single noisy frames do not flicker.
const RISE_TAU: f32 = 0.040;
/// [1 2 1]/4 passes along the frequency grid, about +-0.1 octave in total.
const SMOOTH_PASSES: usize = 4;
const PEAK_FALL_DB_PER_S: f32 = 6.0;
const FLOOR_DB: f32 = -120.0;

pub(crate) fn freq(i: usize) -> f32 {
    20.0 * 1000f32.powf(i as f32 / (POINTS - 1) as f32)
}

pub(crate) struct Spectrum {
    window: Vec<f32>,
    twiddle: Vec<(f32, f32)>,
    samples: Vec<f32>,
    right: Vec<f32>,
    re: Vec<f32>,
    im: Vec<f32>,
    power: Vec<f32>,
    /// Level at each `freq(i)` point in dBFS.
    pub(crate) db: [f32; POINTS],
    /// Peak hold of `db`, falling at `PEAK_FALL_DB_PER_S`.
    pub(crate) peak: [f32; POINTS],
    /// False until the first frame, which sets `db` directly instead of rising into it.
    primed: bool,
}

impl Spectrum {
    pub(crate) fn new() -> Self {
        Self {
            window: (0..FFT_N)
                .map(|i| 0.5 - 0.5 * (TAU * i as f32 / FFT_N as f32).cos())
                .collect(),
            twiddle: (0..FFT_N / 2)
                .map(|k| {
                    let a = TAU * k as f32 / FFT_N as f32;
                    (a.cos(), -a.sin())
                })
                .collect(),
            samples: vec![0.0; FFT_N],
            right: vec![0.0; FFT_N],
            re: vec![0.0; FFT_N],
            im: vec![0.0; FFT_N],
            power: vec![0.0; FFT_N / 2 + 1],
            db: [FLOOR_DB; POINTS],
            peak: [FLOOR_DB; POINTS],
            primed: false,
        }
    }

    /// Pull the newest samples from the audio thread and refresh `db`; `dt` is the frame time (s).
    pub(crate) fn update(&mut self, t: &Telemetry, dt: f32) {
        t.scope_read_stereo(&mut self.samples, &mut self.right);
        for (m, r) in self.samples.iter_mut().zip(&self.right) {
            *m = 0.5 * (*m + r);
        }
        self.analyze(t.sample_rate.load(Ordering::Relaxed), dt);
    }

    /// Same as [`Self::update`] but reads the pre-chain (input) ring, so the input spectrum can
    /// be drawn behind the processed one.
    pub(crate) fn update_input(&mut self, t: &Telemetry, dt: f32) {
        t.scope_read_input_stereo(&mut self.samples, &mut self.right);
        for (m, r) in self.samples.iter_mut().zip(&self.right) {
            *m = 0.5 * (*m + r);
        }
        self.analyze(t.sample_rate.load(Ordering::Relaxed), dt);
    }

    fn analyze(&mut self, sample_rate: f32, dt: f32) {
        for (r, (s, w)) in self
            .re
            .iter_mut()
            .zip(self.samples.iter().zip(&self.window))
        {
            *r = s * w;
        }
        self.im.fill(0.0);
        fft(&mut self.re, &mut self.im, &self.twiddle);

        // A bin-centred full-scale sine reads 1.0 (0 dBFS): Hann coherent gain 0.5, and a real
        // input splits its amplitude over +/- frequency, another 0.5.
        let norm = (FFT_N as f32 / 4.0).powi(2);
        for (p, (r, i)) in self.power.iter_mut().zip(self.re.iter().zip(&self.im)) {
            *p = (r * r + i * i) / norm;
        }

        let last = FFT_N / 2;
        let bins_per_hz = FFT_N as f32 / sample_rate;
        let mut raw = [FLOOR_DB; POINTS];
        for (i, out) in raw.iter_mut().enumerate() {
            let f = freq(i);
            // 1/6 octave wide: f * 2^(-1/12) .. f * 2^(1/12).
            let lo = (f * 0.943_874_3 * bins_per_hz).ceil() as usize;
            let hi = (f * 1.059_463_1 * bins_per_hz).floor() as usize;
            let p = if lo <= hi {
                let (lo, hi) = (lo.min(last), hi.min(last));
                self.power[lo..=hi].iter().sum::<f32>() / (hi - lo + 1) as f32
            } else {
                // Narrower than one bin (bass): interpolate between the neighbours.
                let b = (f * bins_per_hz).min(last as f32);
                let k = b.floor() as usize;
                let frac = b - k as f32;
                self.power[k] * (1.0 - frac) + self.power[(k + 1).min(last)] * frac
            };
            // Clamped so a non-finite value can never reach the painter.
            *out = (10.0 * p.max(1e-12).log10()).clamp(FLOOR_DB, 20.0);
        }
        for _ in 0..SMOOTH_PASSES {
            let prev = raw;
            for i in 0..POINTS {
                let (a, b) = (prev[i.saturating_sub(1)], prev[(i + 1).min(POINTS - 1)]);
                raw[i] = 0.25 * a + 0.5 * prev[i] + 0.25 * b;
            }
        }
        let rise = if self.primed { 1.0 - (-dt / RISE_TAU).exp() } else { 1.0 };
        self.primed = true;
        for (i, &new) in raw.iter().enumerate() {
            let cur = self.db[i];
            self.db[i] = if new > cur {
                cur + rise * (new - cur)
            } else {
                new.max(cur - FALL_DB_PER_S * dt)
            };
            self.peak[i] = self.db[i].max(self.peak[i] - PEAK_FALL_DB_PER_S * dt);
        }
    }
}

/// In-place iterative radix-2 FFT. `twiddle[k]` is e^(-2*pi*i*k/N) for k < N/2.
fn fft(re: &mut [f32], im: &mut [f32], twiddle: &[(f32, f32)]) {
    let n = re.len();
    let shift = usize::BITS - n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> shift;
        if j > i {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let (half, step) = (len / 2, n / len);
        for start in (0..n).step_by(len) {
            for k in 0..half {
                let (wr, wi) = twiddle[k * step];
                let (a, b) = (start + k, start + k + half);
                let tr = re[b] * wr - im[b] * wi;
                let ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 48 kHz sine; f64 so the test signal itself carries no phase error.
    fn sine(f: f32, n: usize) -> impl Iterator<Item = f32> {
        (0..n).map(move |i| (std::f64::consts::TAU * f as f64 * i as f64 / 48_000.0).sin() as f32)
    }

    #[test]
    fn ring_returns_the_newest_samples_oldest_first() {
        let t = Telemetry::default();
        let (mut l, mut r) = ([0.0; 8], [0.0; 8]);
        t.scope_read_stereo(&mut l, &mut r); // fewer samples than requested: must not underflow
        for i in 0..10_000 {
            t.scope_push(i as f32, -(i as f32)); // more than one ring, so the read wraps
        }
        t.scope_read_stereo(&mut l, &mut r);
        assert_eq!(l, std::array::from_fn(|i| (9992 + i) as f32));
        assert_eq!(r, std::array::from_fn(|i| -((9992 + i) as f32)));
    }

    #[test]
    fn bin_centred_unit_sine_reads_0_db() {
        let t = Telemetry::default();
        let f = 64.0 * 48_000.0 / FFT_N as f32; // exactly bin 64
        for s in sine(f, FFT_N) {
            t.scope_push(s, s);
        }
        let mut spec = Spectrum::new();
        spec.update(&t, 0.0);
        assert!((spec.power[64] - 1.0).abs() < 0.01, "{}", spec.power[64]);
        // A periodic Hann window leaves only the two neighbours, at half amplitude.
        assert!((spec.power[63] - 0.25).abs() < 0.01, "{}", spec.power[63]);
        assert!((spec.power[65] - 0.25).abs() < 0.01, "{}", spec.power[65]);
        assert!(spec.power[70] < 1e-6, "{}", spec.power[70]);
    }

    #[test]
    fn peak_lands_on_the_sine_frequency() {
        // Position only: averaging over 1/6 octave lowers a pure tone's level towards the treble.
        for f in [100.0, 440.0, 1000.0, 5000.0, 15_000.0] {
            let t = Telemetry::default();
            for s in sine(f, 5000) {
                t.scope_push(s, s);
            }
            let mut spec = Spectrum::new();
            spec.update(&t, 0.0);
            let peak = (0..POINTS)
                .max_by(|&a, &b| spec.db[a].total_cmp(&spec.db[b]))
                .unwrap();
            let octaves = (freq(peak) / f).log2().abs();
            assert!(octaves < 1.0 / 6.0, "{f} Hz peaked at {} Hz", freq(peak));
        }
    }

    #[test]
    fn level_falls_slowly_after_the_signal_stops() {
        let t = Telemetry::default();
        for s in sine(1000.0, FFT_N) {
            t.scope_push(s, s);
        }
        let mut spec = Spectrum::new();
        spec.update(&t, 0.0);
        let max = |v: &[f32]| v.iter().cloned().fold(f32::MIN, f32::max);
        let loud = max(&spec.db);
        for _ in 0..FFT_N {
            t.scope_push(0.0, 0.0);
        }
        spec.update(&t, 0.1);
        let after = max(&spec.db);
        assert!(
            (loud - after - FALL_DB_PER_S * 0.1).abs() < 0.01,
            "{loud} -> {after}"
        );
        let held = max(&spec.peak);
        assert!(
            (loud - held - PEAK_FALL_DB_PER_S * 0.1).abs() < 0.01,
            "peak hold {loud} -> {held}"
        );
    }
}
