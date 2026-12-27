//! GUI-side spectrum of the newest audio samples (mid, (L+R)/2), on a 1/6-octave log grid.
//!
//! Two Hann-windowed FFTs run on every frame: a short one (about 85 ms) for the mids and highs,
//! where it reacts fast, and one four times longer for the bass, where the short one has only a
//! few bins per band. They are blended in power across one octave around [`XOVER_HZ`]. Window
//! lengths follow the sample rate, so every rate shows the same resolution.
//!
//! Each point is the power in its 1/6-octave band, not the power per bin, so a sine reads its
//! level wherever it sits, pink noise reads flat, and the two FFT lengths agree on noise. That is
//! the same band-energy view as the tone curve and REF.
//!
//! The trace rises with a 40 ms time constant and falls slowly; a peak-hold trace falls slower
//! still. The audio thread only appends samples to `Telemetry`'s ring; all FFT work happens here.

use crate::Telemetry;
use std::f32::consts::TAU;
use std::sync::atomic::Ordering;

/// Short window length in seconds, rounded up to a power of two of samples.
const SHORT_S: f32 = 0.085;
/// The bass window is this many times longer.
const LONG_FACTOR: usize = 4;
/// Longest FFT at any sample rate: 32768 points is 5.9 Hz bins at 192 kHz.
pub(crate) const MAX_FFT: usize = 32_768;
/// Centre of the one-octave blend from the long to the short FFT.
const XOVER_HZ: f32 = 300.0;
/// Display points, log-spaced from 20 Hz to 20 kHz (see `freq`).
pub(crate) const POINTS: usize = 256;
const FALL_DB_PER_S: f32 = 30.0;
/// Rise time constant (s): long enough that single noisy frames do not flicker.
const RISE_TAU: f32 = 0.040;
/// [1 2 1]/4 passes along the frequency grid in power, about +-0.1 octave in total.
const SMOOTH_PASSES: usize = 4;
const PEAK_FALL_DB_PER_S: f32 = 6.0;
const FLOOR_DB: f32 = -120.0;
/// Band edges: f * 2^(-1/12) .. f * 2^(1/12).
const BAND_LO: f32 = 0.943_874_3;
const BAND_HI: f32 = 1.059_463_1;
/// Equivalent noise bandwidth of the Hann window, in bins: a sine spreads this much power.
const HANN_ENBW: f32 = 1.5;

/// Below -120 dBFS nothing reaches the display.
pub(crate) fn silent(samples: &[f32]) -> bool {
    samples.iter().all(|s| s.abs() < 1e-6)
}

pub(crate) fn freq(i: usize) -> f32 {
    20.0 * 1000f32.powf(i as f32 / (POINTS - 1) as f32)
}

/// FFT lengths `(short, long)` for a sample rate.
fn sizes(sample_rate: f32) -> (usize, usize) {
    let short = ((sample_rate * SHORT_S) as usize).next_power_of_two().clamp(1024, MAX_FFT);
    (short, (short * LONG_FACTOR).min(MAX_FFT))
}

/// One windowed FFT and its power spectrum.
struct Fft {
    window: Vec<f32>,
    twiddle: Vec<(f32, f32)>,
    re: Vec<f32>,
    im: Vec<f32>,
    /// Per bin, scaled so a bin-centred full-scale sine reads 1.0.
    power: Vec<f32>,
}

impl Fft {
    fn new(n: usize) -> Self {
        Self {
            window: (0..n).map(|i| 0.5 - 0.5 * (TAU * i as f32 / n as f32).cos()).collect(),
            twiddle: (0..n / 2)
                .map(|k| {
                    let a = TAU * k as f32 / n as f32;
                    (a.cos(), -a.sin())
                })
                .collect(),
            re: vec![0.0; n],
            im: vec![0.0; n],
            power: vec![0.0; n / 2 + 1],
        }
    }

    fn len(&self) -> usize {
        self.re.len()
    }

    /// Transform the newest `len()` of `samples`.
    fn run(&mut self, samples: &[f32]) {
        let newest = &samples[samples.len() - self.len()..];
        for (r, (s, w)) in self.re.iter_mut().zip(newest.iter().zip(&self.window)) {
            *r = s * w;
        }
        self.im.fill(0.0);
        fft(&mut self.re, &mut self.im, &self.twiddle);
        // Hann coherent gain 0.5, and a real input splits its amplitude over +/- frequency.
        let norm = (self.len() as f32 / 4.0).powi(2);
        for (p, (r, i)) in self.power.iter_mut().zip(self.re.iter().zip(&self.im)) {
            *p = (r * r + i * i) / norm;
        }
    }

    /// Power in the 1/6-octave band around `f`: mean bin power times the band width in bins,
    /// over the window's noise bandwidth. Independent of the FFT length for sines and noise.
    fn band_power(&self, f: f32, sample_rate: f32) -> f32 {
        let last = self.len() / 2;
        let bins_per_hz = self.len() as f32 / sample_rate;
        let lo = (f * BAND_LO * bins_per_hz).ceil() as usize;
        let hi = (f * BAND_HI * bins_per_hz).floor() as usize;
        let mean = if lo <= hi {
            let (lo, hi) = (lo.min(last), hi.min(last));
            self.power[lo..=hi].iter().sum::<f32>() / (hi - lo + 1) as f32
        } else {
            // Narrower than one bin: interpolate between the neighbours.
            let b = (f * bins_per_hz).min(last as f32);
            let k = b.floor() as usize;
            let frac = b - k as f32;
            self.power[k] * (1.0 - frac) + self.power[(k + 1).min(last)] * frac
        };
        mean * f * (BAND_HI - BAND_LO) * bins_per_hz / HANN_ENBW
    }
}

pub(crate) struct Spectrum {
    sample_rate: f32,
    short: Fft,
    long: Fft,
    samples: Vec<f32>,
    right: Vec<f32>,
    /// Level at each `freq(i)` point in dB relative to a full-scale sine.
    pub(crate) db: [f32; POINTS],
    /// Peak hold of `db`, falling at `PEAK_FALL_DB_PER_S`.
    pub(crate) peak: [f32; POINTS],
    /// False until the first frame, which sets `db` directly instead of rising into it.
    primed: bool,
    /// Ring position of the last analysis and its result, which `db` moves towards.
    last_pos: Option<usize>,
    raw: [f32; POINTS],
}

impl Spectrum {
    pub(crate) fn new() -> Self {
        let mut spectrum = Self {
            sample_rate: 0.0,
            short: Fft::new(2),
            long: Fft::new(2),
            samples: Vec::new(),
            right: Vec::new(),
            db: [FLOOR_DB; POINTS],
            peak: [FLOOR_DB; POINTS],
            primed: false,
            last_pos: None,
            raw: [FLOOR_DB; POINTS],
        };
        spectrum.set_sample_rate(48_000.0);
        spectrum
    }

    /// Rebuild the FFTs for a new rate. GUI thread only, so allocating is fine.
    fn set_sample_rate(&mut self, sample_rate: f32) {
        let sample_rate = sample_rate.max(8_000.0);
        if sample_rate == self.sample_rate {
            return;
        }
        let (short, long) = sizes(sample_rate);
        self.sample_rate = sample_rate;
        self.short = Fft::new(short);
        self.long = Fft::new(long);
        self.samples = vec![0.0; long];
        self.right = vec![0.0; long];
        self.last_pos = None;
    }

    /// Pull the newest samples from the audio thread and refresh `db`; `dt` is the frame time (s).
    /// Returns whether the traces are still moving.
    pub(crate) fn update(&mut self, t: &Telemetry, dt: f32) -> bool {
        self.set_sample_rate(t.sample_rate.load(Ordering::Relaxed));
        let pos = t.scope_pos.load(Ordering::Acquire);
        if self.last_pos != Some(pos) {
            t.scope_read_stereo(&mut self.samples, &mut self.right);
        }
        self.advance(pos, dt)
    }

    /// Same as [`Self::update`] but reads the pre-chain (input) ring, so the input spectrum can
    /// be drawn behind the processed one.
    pub(crate) fn update_input(&mut self, t: &Telemetry, dt: f32) -> bool {
        self.set_sample_rate(t.sample_rate.load(Ordering::Relaxed));
        let pos = t.scope_in_pos.load(Ordering::Acquire);
        if self.last_pos != Some(pos) {
            t.scope_read_input_stereo(&mut self.samples, &mut self.right);
        }
        self.advance(pos, dt)
    }

    /// The FFTs run only on new, audible samples; the traces keep falling without them.
    fn advance(&mut self, pos: usize, dt: f32) -> bool {
        let fresh = self.last_pos.replace(pos) != Some(pos);
        let audible = fresh && !(silent(&self.samples) && silent(&self.right));
        if audible {
            self.transform();
        } else if fresh {
            self.raw = [FLOOR_DB; POINTS];
        }
        self.settle(dt) || audible
    }

    fn transform(&mut self) {
        for (m, r) in self.samples.iter_mut().zip(&self.right) {
            *m = 0.5 * (*m + r);
        }
        self.short.run(&self.samples);
        self.long.run(&self.samples);

        let sr = self.sample_rate;
        let mut raw = [0.0f32; POINTS];
        for (i, out) in raw.iter_mut().enumerate() {
            let f = freq(i);
            // 0 at half an octave below the crossover, 1 at half an octave above.
            let t = ((f / XOVER_HZ).log2() + 0.5).clamp(0.0, 1.0);
            let p = if t <= 0.0 {
                self.long.band_power(f, sr)
            } else if t >= 1.0 {
                self.short.band_power(f, sr)
            } else {
                (1.0 - t) * self.long.band_power(f, sr) + t * self.short.band_power(f, sr)
            };
            *out = p;
        }
        // Smoothed in power: in dB the silent neighbours of a pure tone would drag it down by
        // 20 dB wherever the spectrum has no leakage to fill them.
        for _ in 0..SMOOTH_PASSES {
            let prev = raw;
            for i in 0..POINTS {
                let (a, b) = (prev[i.saturating_sub(1)], prev[(i + 1).min(POINTS - 1)]);
                raw[i] = 0.25 * a + 0.5 * prev[i] + 0.25 * b;
            }
        }
        // Clamped so a non-finite value can never reach the painter.
        self.raw = raw.map(|p| (10.0 * p.max(1e-12).log10()).clamp(FLOOR_DB, 20.0));
    }

    /// Move the traces towards `raw`. Returns whether any point moved visibly.
    fn settle(&mut self, dt: f32) -> bool {
        let mut moved = false;
        let rise = if self.primed { 1.0 - (-dt / RISE_TAU).exp() } else { 1.0 };
        self.primed = true;
        for (i, &new) in self.raw.iter().enumerate() {
            let (cur, cur_peak) = (self.db[i], self.peak[i]);
            self.db[i] = if new > cur {
                cur + rise * (new - cur)
            } else {
                new.max(cur - FALL_DB_PER_S * dt)
            };
            self.peak[i] = self.db[i].max(self.peak[i] - PEAK_FALL_DB_PER_S * dt);
            moved |= (self.db[i] - cur).abs() > 1e-3 || (self.peak[i] - cur_peak).abs() > 1e-3;
        }
        moved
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
    use crate::SCOPE_LEN;

    fn telemetry(sample_rate: f32) -> Telemetry {
        let t = Telemetry::default();
        t.sample_rate.store(sample_rate, Ordering::Relaxed);
        t
    }

    /// Sum of sines at `sample_rate`; f64 so the test signal itself carries no phase error.
    fn push_sines(t: &Telemetry, freqs: &[f32], sample_rate: f32, n: usize) {
        for i in 0..n {
            let s: f64 = freqs
                .iter()
                .map(|&f| (std::f64::consts::TAU * f as f64 * i as f64 / sample_rate as f64).sin())
                .sum();
            t.scope_push(s as f32, s as f32);
        }
    }

    fn spectrum_of(t: &Telemetry) -> Spectrum {
        let mut spec = Spectrum::new();
        spec.update(t, 0.0);
        spec
    }

    fn point(f: f32) -> usize {
        (0..POINTS)
            .min_by(|&a, &b| (freq(a) / f).log2().abs().total_cmp(&(freq(b) / f).log2().abs()))
            .unwrap()
    }

    #[test]
    fn ring_returns_the_newest_samples_oldest_first() {
        let t = Telemetry::default();
        let (mut l, mut r) = ([0.0; 8], [0.0; 8]);
        t.scope_read_stereo(&mut l, &mut r); // fewer samples than requested: must not underflow
        let n = SCOPE_LEN + 1000; // more than one ring, so the read wraps
        for i in 0..n {
            t.scope_push(i as f32, -(i as f32));
        }
        t.scope_read_stereo(&mut l, &mut r);
        assert_eq!(l, std::array::from_fn(|i| (n - 8 + i) as f32));
        assert_eq!(r, std::array::from_fn(|i| -((n - 8 + i) as f32)));
    }

    #[test]
    fn window_lengths_follow_the_sample_rate() {
        assert_eq!(sizes(44_100.0), (4096, 16_384));
        assert_eq!(sizes(48_000.0), (4096, 16_384));
        assert_eq!(sizes(96_000.0), (8192, 32_768));
        assert_eq!(sizes(192_000.0), (16_384, MAX_FFT));
    }

    #[test]
    fn bin_centred_unit_sine_reads_0_db() {
        let t = telemetry(48_000.0);
        push_sines(&t, &[64.0 * 48_000.0 / 4096.0], 48_000.0, 4096); // exactly bin 64
        let spec = spectrum_of(&t);
        let power = &spec.short.power;
        assert!((power[64] - 1.0).abs() < 0.01, "{}", power[64]);
        // A periodic Hann window leaves only the two neighbours, at half amplitude.
        assert!((power[63] - 0.25).abs() < 0.01, "{}", power[63]);
        assert!((power[65] - 0.25).abs() < 0.01, "{}", power[65]);
        assert!(power[70] < 1e-6, "{}", power[70]);
    }

    /// Band power makes a sine read its own level at every frequency and both sample rates.
    #[test]
    fn a_unit_sine_reads_0_db_across_the_range() {
        for sr in [48_000.0, 96_000.0] {
            for f in [60.0, 100.0, 300.0, 1000.0, 5000.0, 15_000.0] {
                let t = telemetry(sr);
                push_sines(&t, &[f], sr, SCOPE_LEN);
                let spec = spectrum_of(&t);
                let level = spec.db.iter().cloned().fold(f32::MIN, f32::max);
                let peak = (0..POINTS).max_by(|&a, &b| spec.db[a].total_cmp(&spec.db[b])).unwrap();
                assert!(level.abs() < 1.5, "{f} Hz at {sr}: {level} dB");
                assert!((freq(peak) / f).log2().abs() < 1.0 / 6.0, "{f} Hz peaked at {}", freq(peak));
            }
        }
    }

    /// Per-bin power would put the long FFT 6 dB under the short one on noise; band power must
    /// not, or the trace steps at the crossover.
    #[test]
    fn both_window_lengths_agree_on_noise() {
        for sr in [48_000.0, 96_000.0] {
            let t = telemetry(sr);
            let mut seed = 0x1234_5678u32;
            for _ in 0..SCOPE_LEN {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let s = seed as f32 / u32::MAX as f32 - 0.5;
                t.scope_push(s, s);
            }
            let spec = spectrum_of(&t);
            let mean_db = |fft: &Fft| {
                let pts: Vec<f32> = (point(1000.0)..point(4000.0))
                    .map(|i| 10.0 * fft.band_power(freq(i), sr).log10())
                    .collect();
                pts.iter().sum::<f32>() / pts.len() as f32
            };
            let (short, long) = (mean_db(&spec.short), mean_db(&spec.long));
            assert!((short - long).abs() < 1.0, "{sr}: short {short} dB, long {long} dB");
        }
    }

    /// The point of the long window: a 50 Hz and a 60 Hz tone show as two peaks.
    #[test]
    fn the_bass_resolves_tones_a_few_hertz_apart() {
        let t = telemetry(48_000.0);
        push_sines(&t, &[50.0, 60.0], 48_000.0, SCOPE_LEN);
        let spec = spectrum_of(&t);
        let (a, gap, b) = (spec.db[point(50.0)], spec.db[point(54.8)], spec.db[point(60.0)]);
        assert!(gap < a.min(b) - 1.5, "50 Hz {a}, 54.8 Hz {gap}, 60 Hz {b}");
    }

    #[test]
    fn level_falls_slowly_after_the_signal_stops() {
        let t = telemetry(48_000.0);
        push_sines(&t, &[1000.0], 48_000.0, SCOPE_LEN);
        let mut spec = spectrum_of(&t);
        let max = |v: &[f32]| v.iter().cloned().fold(f32::MIN, f32::max);
        let loud = max(&spec.db);
        for _ in 0..SCOPE_LEN {
            t.scope_push(0.0, 0.0);
        }
        spec.update(&t, 0.1);
        let after = max(&spec.db);
        assert!((loud - after - FALL_DB_PER_S * 0.1).abs() < 0.01, "{loud} -> {after}");
        let held = max(&spec.peak);
        assert!(
            (loud - held - PEAK_FALL_DB_PER_S * 0.1).abs() < 0.01,
            "peak hold {loud} -> {held}"
        );
    }

    /// Per-frame cost on the host UI thread, both spectra: `cargo test --release -- --ignored
    /// --nocapture frame_cost`.
    #[test]
    #[ignore]
    fn frame_cost() {
        for sr in [48_000.0, 192_000.0] {
            let t = telemetry(sr);
            push_sines(&t, &[100.0, 1000.0], sr, SCOPE_LEN);
            let (mut a, mut b) = (Spectrum::new(), Spectrum::new());
            a.update(&t, 0.016);
            let start = std::time::Instant::now();
            for _ in 0..100 {
                // Without a new sample the FFTs would be skipped.
                t.scope_push(0.1, 0.1);
                t.scope_push_in(0.1, 0.1);
                a.update(&t, 0.016);
                b.update_input(&t, 0.016);
            }
            println!("{sr} Hz: {:.2} ms per frame", start.elapsed().as_secs_f64() * 10.0);
        }
    }
}
