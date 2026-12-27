//! 4x oversampled soft clipper, placed before the limiter so it can take the top off transients
//! the limiter would otherwise duck.
//!
//! Only the clipper's residual `f(u) - u` is oversampled: the signal is upsampled to find what the
//! curve removes, and that difference is filtered back down and added to the delayed input. Below
//! the knee the residual is exactly zero, so the stage is a bit-exact delay of [`CLIP_DELAY`]
//! samples, and unclipped content never passes through the filters.

/// Base-rate delay of the stage: half the up- and downsampler length each.
pub const CLIP_DELAY: usize = 24;
const OS: usize = 4;
/// Linear-phase FIR at the 4x rate, shared by the up- and the downsampler.
const TAPS: usize = OS * CLIP_DELAY + 1;
/// Cutoff in cycles per 4x sample; the Kaiser transition ends at the base-rate Nyquist (0.125).
const CUTOFF: f32 = 0.10;
const KAISER_BETA: f32 = 8.0;
/// The curve is linear up to this fraction of the threshold (-6 dB) and bends smoothly above it.
const KNEE: f32 = 0.501_187_2;

fn bessel_i0(x: f32) -> f32 {
    let (mut sum, mut term) = (1.0f64, 1.0f64);
    let q = (x as f64 / 2.0).powi(2);
    for k in 1..30 {
        term *= q / (k * k) as f64;
        sum += term;
    }
    sum as f32
}

fn lowpass() -> [f32; TAPS] {
    let mid = (TAPS - 1) as f32 / 2.0;
    let mut h = [0.0f32; TAPS];
    for (k, v) in h.iter_mut().enumerate() {
        let t = k as f32 - mid;
        let sinc = if t == 0.0 {
            2.0 * CUTOFF
        } else {
            (std::f32::consts::TAU * CUTOFF * t).sin() / (std::f32::consts::PI * t)
        };
        let w = bessel_i0(KAISER_BETA * (1.0 - (t / mid).powi(2)).max(0.0).sqrt()) / bessel_i0(KAISER_BETA);
        *v = sinc * w;
    }
    let sum: f32 = h.iter().sum();
    h.map(|v| v / sum)
}

/// The soft-clip curve's residual for threshold `t`: zero below the knee, then tanh into `t`.
#[inline]
fn residual(u: f32, t: f32) -> f32 {
    let a = t * KNEE;
    let x = u.abs();
    if x <= a {
        return 0.0;
    }
    let span = t - a;
    let y = a + span * ((x - a) / span).tanh();
    -(x - y).copysign(u)
}

pub struct Clipper {
    h: [f32; TAPS],
    /// Worst-case OS-scaled gain of one interpolated phase, with a margin for f32 rounding.
    bound: f32,
    /// Base-rate input history per channel, newest at `x_idx`.
    x_hist: [[f32; CLIP_DELAY + 1]; 2],
    x_idx: usize,
    /// 4x-rate residual history per channel, newest at `r_idx`.
    r_hist: [[f32; TAPS]; 2],
    r_idx: usize,
    /// 4x samples since the last non-zero residual; past `TAPS` the downsampler has nothing to add.
    quiet: usize,
}

impl Default for Clipper {
    fn default() -> Self {
        Self::new()
    }
}

impl Clipper {
    pub fn new() -> Self {
        let h = lowpass();
        // The 0.1 % margin is far above the f32 error of a 25-term sum.
        let phase_gain = (0..OS)
            .map(|p| h[p..].iter().step_by(OS).map(|w| w.abs()).sum::<f32>())
            .fold(0.0, f32::max);
        Self {
            h,
            bound: OS as f32 * phase_gain * 1.001,
            x_hist: [[0.0; CLIP_DELAY + 1]; 2],
            x_idx: 0,
            r_hist: [[0.0; TAPS]; 2],
            r_idx: 0,
            quiet: TAPS,
        }
    }

    pub fn reset(&mut self) {
        *self = Self { h: self.h, ..Self::new() };
    }

    /// Every residual is exactly zero, so the upsampler can be skipped (`bound` caps each phase).
    fn below_knee(&self, threshold: f32) -> bool {
        let a = threshold * KNEE;
        self.x_hist.iter().flatten().all(|v| v.abs() * self.bound <= a)
    }

    /// One stereo sample in, the sample from `CLIP_DELAY` ago out, clipped at `threshold`
    /// (linear) when it is `Some`.
    #[inline]
    pub fn process(&mut self, l: f32, r: f32, threshold: Option<f32>) -> (f32, f32) {
        const H: usize = CLIP_DELAY + 1;
        self.x_idx = (self.x_idx + 1) % H;
        let mut delayed = [0.0f32; 2];
        for (c, x) in [l, r].into_iter().enumerate() {
            // The slot being overwritten holds the sample from CLIP_DELAY + 1 ago; the next one
            // after it is the oldest kept, CLIP_DELAY ago.
            self.x_hist[c][self.x_idx] = x;
            delayed[c] = self.x_hist[c][(self.x_idx + 1) % H];
        }

        // Below the knee every residual is zero: skip the upsampler and record the same zeros.
        let threshold = threshold.filter(|&t| !self.below_knee(t));
        let mut any = false;
        let base = self.r_idx;
        for p in 0..OS {
            let slot = (base + 1 + p) % TAPS;
            for c in 0..2 {
                let res = match threshold {
                    Some(t) => {
                        // Polyphase interpolation: phase p uses taps p, p + 4, p + 8, ...
                        let mut u = 0.0;
                        let mut k = p;
                        let mut m = 0;
                        while k < TAPS {
                            u += self.h[k] * self.x_hist[c][(self.x_idx + H - m) % H];
                            k += OS;
                            m += 1;
                        }
                        residual(OS as f32 * u, t)
                    }
                    None => 0.0,
                };
                any |= res != 0.0;
                self.r_hist[c][slot] = res;
            }
        }
        self.r_idx = (base + OS) % TAPS;
        self.quiet = if any { 0 } else { (self.quiet + OS).min(TAPS + OS) };
        if self.quiet >= TAPS + OS {
            return (delayed[0], delayed[1]);
        }

        // Downsample at the phase-0 sample of this step, which lines up with `delayed`.
        let newest0 = (base + 1) % TAPS;
        let mut out = delayed;
        for (c, o) in out.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (k, w) in self.h.iter().enumerate() {
                acc += w * self.r_hist[c][(newest0 + TAPS - k) % TAPS];
            }
            *o += acc;
        }
        (out[0], out[1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn sine(i: usize, f: f32, amp: f32) -> f32 {
        amp * (TAU * f * i as f32 / 48_000.0).sin()
    }

    /// Clip a 7 kHz sine hard and return (harmonic, inharmonic) power of the output; with the
    /// downsampler bypassed the inharmonic part is the aliasing.
    fn clipped_spectrum(oversampled: bool) -> (f64, f64) {
        let n = 8192;
        let f = 48_000.0 / n as f32 * 1195.0; // about 7 kHz, on a bin
        let mut c = Clipper::new();
        let mut out = Vec::new();
        for i in 0..n * 2 {
            let x = sine(i, f, 2.0);
            let y = if oversampled {
                c.process(x, x, Some(1.0)).0
            } else {
                x + residual(x, 1.0)
            };
            out.push(y);
        }
        let out = &out[n..];
        let (mut harm, mut alias) = (0.0f64, 0.0f64);
        for k in 1..n / 2 {
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (i, y) in out.iter().enumerate() {
                let w = 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos();
                let a = std::f64::consts::TAU * (k * i) as f64 / n as f64;
                re += *y as f64 * w * a.cos();
                im -= *y as f64 * w * a.sin();
            }
            let p = re * re + im * im;
            // Harmonics of bin 1195 below Nyquist: only the fundamental and the 3rd (bin 3585).
            if [1195usize, 3585].iter().any(|&h| k.abs_diff(h) <= 3) {
                harm += p;
            } else {
                alias += p;
            }
        }
        (harm, alias)
    }

    #[test]
    fn the_curve_is_odd_monotonic_and_bounded() {
        let mut last = f32::MIN;
        for i in -4000..=4000 {
            let x = i as f32 / 500.0;
            let y = x + residual(x, 1.0);
            assert!(y >= last - 1e-6 && y.abs() <= 1.0 && (y + (-x + residual(-x, 1.0))).abs() < 1e-6, "{x}: {y}");
            last = y;
        }
    }

    #[test]
    fn without_a_threshold_it_is_an_exact_delay() {
        let mut c = Clipper::new();
        for i in 0..2000 {
            let (l, r) = c.process(sine(i, 997.0, 4.0), -sine(i, 997.0, 4.0), None);
            let want = if i < CLIP_DELAY { 0.0 } else { sine(i - CLIP_DELAY, 997.0, 4.0) };
            assert_eq!((l, r), (want, -want), "sample {i}");
        }
    }

    #[test]
    fn below_the_knee_it_is_bit_exact_with_the_clipper_on() {
        let mut c = Clipper::new();
        for i in 0..4000 {
            let x = sine(i, 1000.0, 0.45);
            let want = if i < CLIP_DELAY { 0.0 } else { sine(i - CLIP_DELAY, 1000.0, 0.45) };
            assert_eq!(c.process(x, x, Some(1.0)).0, want, "sample {i}");
        }
    }

    /// The filtered residual must land on the sample it was measured from: compared with the
    /// naive curve on the delayed input, a 1 kHz clip is close, and one sample off it is not.
    #[test]
    fn the_residual_lines_up_with_the_delayed_input() {
        let mut c = Clipper::new();
        let (mut err, mut err_off, mut sig) = (0.0f64, 0.0f64, 0.0f64);
        let naive = |i: usize| {
            let x = sine(i, 1000.0, 1.6);
            x + residual(x, 1.0)
        };
        for i in 0..8000 {
            let y = c.process(sine(i, 1000.0, 1.6), 0.0, Some(1.0)).0;
            if i > 500 {
                let (want, off) = (naive(i - CLIP_DELAY), naive(i - CLIP_DELAY - 1));
                err += ((y - want) as f64).powi(2);
                err_off += ((y - off) as f64).powi(2);
                sig += (want as f64).powi(2);
            }
        }
        let (db, db_off) = (10.0 * (err / sig).log10(), 10.0 * (err_off / sig).log10());
        assert!(db < -35.0 && db_off > db + 10.0, "aligned {db:.1} dB, one off {db_off:.1} dB");
    }

    #[test]
    fn output_stays_under_the_threshold_plus_ringing_and_finite() {
        let mut c = Clipper::new();
        let mut peak = 0.0f32;
        for i in 0..48_000 {
            let x = sine(i, 220.0, 8.0) + sine(i, 3_100.0, 2.0);
            let (l, r) = c.process(x, x, Some(0.8));
            assert!(l.is_finite() && r.is_finite());
            peak = peak.max(l.abs());
        }
        // The band-limited residual rings a little past the curve; the limiter catches the rest.
        assert!(peak < 0.8 * 1.25, "{peak}");
    }

    #[test]
    fn oversampling_keeps_the_aliases_down() {
        let (h_os, a_os) = clipped_spectrum(true);
        let (h_raw, a_raw) = clipped_spectrum(false);
        let os = 10.0 * (a_os / h_os).log10();
        let raw = 10.0 * (a_raw / h_raw).log10();
        println!("inharmonic/harmonic: oversampled {os:.1} dB, naive {raw:.1} dB");
        assert!(os < raw - 20.0, "oversampled {os:.1} dB vs naive {raw:.1} dB");
    }

    /// A twin with `bound` infinite never skips, so the skip must match it bit for bit.
    #[test]
    fn the_upsampler_skip_is_bit_exact() {
        let mut c = Clipper::new();
        let mut twin = Clipper::new();
        twin.bound = f32::INFINITY;
        let mut quiet = 0usize;
        for i in 0..48_000 {
            let s = i as f32 / 48_000.0;
            let x = 1.6 * (0.5 + 0.5 * (TAU * 4.0 * s).sin()) * (TAU * 1_000.0 * s).sin();
            let t = 0.65 + 0.35 * (TAU * 1.5 * s).sin();
            let (l, r) = c.process(x, -0.5 * x, Some(t));
            let (wl, wr) = twin.process(x, -0.5 * x, Some(t));
            assert_eq!((l.to_bits(), r.to_bits()), (wl.to_bits(), wr.to_bits()), "sample {i}");
            quiet += c.below_knee(t) as usize;
        }
        assert!(quiet > 1_000, "the skip must engage: {quiet}");
    }
}
