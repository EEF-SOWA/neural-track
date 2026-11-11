//! The mastering chain: input gain -> 3-band parallel EQ -> glue compressor -> stereo width ->
//! output gain -> true-peak lookahead limiter. Every stage is allocation-free and runs per sample.
//!
//! The EQ uses a parallel one-pole band split (200 Hz / 4 kHz). Because `low + mid + high` is
//! algebraically the input, unity gains are exactly transparent -- and an explicit unity branch
//! passes the input through bit-for-bit when every control is at its default.
//!
//! The limiter detects inter-sample peaks with a 4x Lanczos-windowed sinc interpolator (8 taps,
//! 3 fractional phases), delays the audio by [`LOOKAHEAD_SAMPLES`] and applies a gain envelope
//! computed from the *leading* signal. Hosts must be told about that latency via
//! `InitContext::set_latency_samples`.

use std::f32::consts::{PI, TAU};

/// 2 ms at 48 kHz. Fixed so the host can be given a constant latency.
pub const LOOKAHEAD_SAMPLES: usize = 96;
const TP_TAPS: usize = 8;
const TP_PHASES: usize = 3;

fn flush(v: f32) -> f32 {
    if v.abs() < 1e-30 {
        0.0
    } else {
        v
    }
}

/// 10^(db/20), expressed as a power of two.
#[inline]
fn db_to_gain(db: f32) -> f32 {
    2.0f32.powf(db * 0.166_096_4)
}

fn sinc(x: f32) -> f32 {
    if x.abs() < 1e-6 {
        1.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

fn lanczos(x: f32, a: f32) -> f32 {
    if x.abs() >= a {
        0.0
    } else {
        sinc(x) * sinc(x / a)
    }
}

/// Three fractional-delay FIRs estimating the waveform at 1/4, 1/2 and 3/4 of a sample.
/// Sample-rate independent, so these can be computed once in `prepare()`.
fn interpolation_coeffs() -> [[f32; TP_TAPS]; TP_PHASES] {
    let mut coeffs = [[0.0f32; TP_TAPS]; TP_PHASES];
    let center = (TP_TAPS as f32 - 1.0) * 0.5;
    for p in 0..TP_PHASES {
        let d = (p + 1) as f32 / (TP_PHASES + 1) as f32;
        let mut sum = 0.0;
        for k in 0..TP_TAPS {
            let w = lanczos(k as f32 - center + d, 4.0);
            coeffs[p][k] = w;
            sum += w;
        }
        for v in coeffs[p].iter_mut() {
            *v /= sum;
        }
    }
    coeffs
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChainParams {
    pub input_db: f32,
    pub low_db: f32,
    pub mid_db: f32,
    pub high_db: f32,
    pub output_db: f32,
    pub ceiling_db: f32,
    pub glue: f32,
    pub width: f32,
}

impl Default for ChainParams {
    fn default() -> Self {
        Self {
            input_db: 0.0,
            low_db: 0.0,
            mid_db: 0.0,
            high_db: 0.0,
            output_db: 0.0,
            ceiling_db: -1.0,
            glue: 0.0,
            width: 1.0,
        }
    }
}

impl ChainParams {
    /// True when the chain can be replaced by a wire. The ceiling is excluded: at unity settings
    /// the user has not asked for limiting either.
    pub fn is_unity(&self) -> bool {
        self.input_db.abs() < 1e-4
            && self.low_db.abs() < 1e-4
            && self.mid_db.abs() < 1e-4
            && self.high_db.abs() < 1e-4
            && self.output_db.abs() < 1e-4
            && self.glue.abs() < 1e-4
            && (self.width - 1.0).abs() < 1e-4
    }
}

pub struct MasteringChain {
    sample_rate: f32,
    a_200: f32,
    a_4000: f32,
    /// 30 ms parameter smoothing, 120 ms for glue/width.
    a_smooth: f32,
    a_slow: f32,
    a_env_attack: f32,
    a_env_release: f32,

    target: ChainParams,
    cur: ChainParams,

    g_in: f32,
    g_low: f32,
    g_mid: f32,
    g_high: f32,
    g_out: f32,
    ceiling: f32,
    last_db: [f32; 6],

    lp_200_l: f32,
    lp_4000_l: f32,
    lp_200_r: f32,
    lp_4000_r: f32,
    env: f32,
    gr: f32,

    /// Lookahead delay line. Reading before writing yields a delay of `LOOKAHEAD_SAMPLES`.
    delay_l: [f32; LOOKAHEAD_SAMPLES],
    delay_r: [f32; LOOKAHEAD_SAMPLES],
    delay_idx: usize,

    /// 4x interpolated peak detector state.
    tp_hist_l: [f32; TP_TAPS],
    tp_hist_r: [f32; TP_TAPS],
    tp_idx: usize,
    tp_coeffs: [[f32; TP_TAPS]; TP_PHASES],
    tp_peak: f32,
    tp_last: f32,
    tp_peak_decay: f32,
    lim_gain: f32,
    a_lim_attack: f32,
    a_lim_release: f32,
}

impl Default for MasteringChain {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl MasteringChain {
    pub fn new(sample_rate: f32) -> Self {
        let target = ChainParams::default();
        let mut this = Self {
            sample_rate,
            a_200: 0.0,
            a_4000: 0.0,
            a_smooth: 0.0,
            a_slow: 0.0,
            a_env_attack: 0.0,
            a_env_release: 0.0,
            target,
            cur: target,
            g_in: 1.0,
            g_low: 1.0,
            g_mid: 1.0,
            g_high: 1.0,
            g_out: 1.0,
            ceiling: db_to_gain(target.ceiling_db),
            last_db: [f32::NAN; 6],
            lp_200_l: 0.0,
            lp_4000_l: 0.0,
            lp_200_r: 0.0,
            lp_4000_r: 0.0,
            env: 0.0,
            gr: 1.0,
            delay_l: [0.0; LOOKAHEAD_SAMPLES],
            delay_r: [0.0; LOOKAHEAD_SAMPLES],
            delay_idx: 0,
            tp_hist_l: [0.0; TP_TAPS],
            tp_hist_r: [0.0; TP_TAPS],
            tp_idx: 0,
            tp_coeffs: interpolation_coeffs(),
            tp_peak: 0.0,
            tp_last: 0.0,
            tp_peak_decay: 0.0,
            lim_gain: 1.0,
            a_lim_attack: 0.0,
            a_lim_release: 0.0,
        };
        this.prepare(sample_rate);
        this
    }

    pub fn prepare(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(1.0);
        let sr = self.sample_rate;
        self.a_200 = 1.0 - (-TAU * 200.0 / sr).exp();
        self.a_4000 = 1.0 - (-TAU * 4_000.0 / sr).exp();
        self.a_smooth = 1.0 - (-1.0 / (0.030 * sr)).exp();
        self.a_slow = 1.0 - (-1.0 / (0.120 * sr)).exp();
        self.a_env_attack = 1.0 - (-1.0 / (0.005 * sr)).exp();
        self.a_env_release = 1.0 - (-1.0 / (0.150 * sr)).exp();
        self.tp_peak_decay = 0.25f32.powf(1.0 / (0.050 * sr));
        self.a_lim_attack = 1.0 - (-1.0 / (0.0005 * sr)).exp();
        self.a_lim_release = 1.0 - (-1.0 / (0.050 * sr)).exp();
        self.tp_coeffs = interpolation_coeffs();
        self.last_db = [f32::NAN; 6];
        self.refresh_gains();
        self.reset();
    }

    pub fn reset(&mut self) {
        self.cur = self.target;
        self.lp_200_l = 0.0;
        self.lp_4000_l = 0.0;
        self.lp_200_r = 0.0;
        self.lp_4000_r = 0.0;
        self.env = 0.0;
        self.gr = 1.0;
        self.delay_l = [0.0; LOOKAHEAD_SAMPLES];
        self.delay_r = [0.0; LOOKAHEAD_SAMPLES];
        self.delay_idx = 0;
        self.tp_hist_l = [0.0; TP_TAPS];
        self.tp_hist_r = [0.0; TP_TAPS];
        self.tp_idx = 0;
        self.tp_peak = 0.0;
        self.tp_last = 0.0;
        self.lim_gain = 1.0;
        self.refresh_gains();
    }

    /// Set the (smoothed) target. Values are clamped to safe operating ranges.
    pub fn set_target(&mut self, p: ChainParams) {
        self.target = ChainParams {
            input_db: p.input_db.clamp(-24.0, 24.0),
            low_db: p.low_db.clamp(-12.0, 12.0),
            mid_db: p.mid_db.clamp(-12.0, 12.0),
            high_db: p.high_db.clamp(-12.0, 12.0),
            output_db: p.output_db.clamp(-24.0, 24.0),
            ceiling_db: p.ceiling_db.clamp(-12.0, 0.0),
            glue: p.glue.clamp(0.0, 1.0),
            width: p.width.clamp(0.0, 2.0),
        };
    }

    pub fn current(&self) -> ChainParams {
        self.cur
    }

    pub fn target(&self) -> ChainParams {
        self.target
    }

    /// Most recent 4x-interpolated peak estimate (linear amplitude), for metering.
    pub fn true_peak(&self) -> f32 {
        self.tp_last
    }

    /// Current limiter gain reduction (1.0 = no reduction).
    pub fn limiter_gain(&self) -> f32 {
        self.lim_gain
    }

    /// Recompute gain factors only when a dB value has actually moved. During steady state this
    /// avoids several `exp2f` calls per sample.
    fn refresh_gains(&mut self) {
        let dbs = [
            self.cur.input_db,
            self.cur.low_db,
            self.cur.mid_db,
            self.cur.high_db,
            self.cur.output_db,
            self.cur.ceiling_db,
        ];
        for i in 0..6 {
            if !self.last_db[i].is_finite() || (dbs[i] - self.last_db[i]).abs() > 0.02 {
                self.last_db[i] = dbs[i];
                let g = db_to_gain(dbs[i]);
                match i {
                    0 => self.g_in = g,
                    1 => self.g_low = g,
                    2 => self.g_mid = g,
                    3 => self.g_high = g,
                    4 => self.g_out = g,
                    5 => self.ceiling = g,
                    _ => unreachable!(),
                }
            }
        }
    }

    #[inline]
    fn split(&mut self, x: f32, left: bool) -> (f32, f32, f32) {
        let (lp200, lp4000) = if left {
            (&mut self.lp_200_l, &mut self.lp_4000_l)
        } else {
            (&mut self.lp_200_r, &mut self.lp_4000_r)
        };
        *lp200 = flush(*lp200 + self.a_200 * (x - *lp200));
        *lp4000 = flush(*lp4000 + self.a_4000 * (x - *lp4000));
        (*lp200, *lp4000 - *lp200, x - *lp4000)
    }

    /// Push a sample into the interpolator history and return the largest of the sample peak and
    /// the three 4x interpolated candidates.
    #[inline]
    fn true_peak_candidate(&mut self, l: f32, r: f32) -> f32 {
        self.tp_idx = (self.tp_idx + TP_TAPS - 1) % TP_TAPS;
        self.tp_hist_l[self.tp_idx] = l;
        self.tp_hist_r[self.tp_idx] = r;
        let mut peak = l.abs().max(r.abs());
        for p in 0..TP_PHASES {
            let mut vl = 0.0;
            let mut vr = 0.0;
            for k in 0..TP_TAPS {
                let idx = (self.tp_idx + k) % TP_TAPS;
                let w = self.tp_coeffs[p][k];
                vl += w * self.tp_hist_l[idx];
                vr += w * self.tp_hist_r[idx];
            }
            peak = peak.max(vl.abs()).max(vr.abs());
        }
        peak
    }

    #[inline]
    pub fn process(&mut self, l: f32, r: f32) -> (f32, f32) {
        // 1. Smooth every parameter towards its target.
        let t = self.target;
        let c = &mut self.cur;
        c.input_db += self.a_smooth * (t.input_db - c.input_db);
        c.low_db += self.a_smooth * (t.low_db - c.low_db);
        c.mid_db += self.a_smooth * (t.mid_db - c.mid_db);
        c.high_db += self.a_smooth * (t.high_db - c.high_db);
        c.output_db += self.a_smooth * (t.output_db - c.output_db);
        c.ceiling_db += self.a_smooth * (t.ceiling_db - c.ceiling_db);
        c.glue += self.a_slow * (t.glue - c.glue);
        c.width += self.a_slow * (t.width - c.width);
        self.refresh_gains();

        // 2. Keep the band-split state warm even when bypassed, so re-engaging does not click.
        let (low_l, mid_l, high_l) = self.split(l, true);
        let (low_r, mid_r, high_r) = self.split(r, false);
        if self.target.is_unity() && self.cur.is_unity() {
            // Keep the limiter delay line current in bypass so re-engaging never replays stale audio.
            self.delay_l[self.delay_idx] = l;
            self.delay_r[self.delay_idx] = r;
            self.delay_idx = (self.delay_idx + 1) % LOOKAHEAD_SAMPLES;
            self.tp_last = l.abs().max(r.abs());
            return (l, r);
        }

        // 3. Parallel EQ + input gain.
        let mut out_l =
            (low_l * self.g_low + mid_l * self.g_mid + high_l * self.g_high) * self.g_in;
        let mut out_r =
            (low_r * self.g_low + mid_r * self.g_mid + high_r * self.g_high) * self.g_in;

        // 4. Glue compressor: peak envelope, soft ratio, modest auto-makeup.
        let detector = out_l.abs().max(out_r.abs());
        self.env = flush(if detector > self.env {
            detector
        } else {
            self.env + self.a_env_release * (detector - self.env)
        });
        let threshold = db_to_gain(-6.0 - 24.0 * self.cur.glue);
        let ratio = 2.0 + 8.0 * self.cur.glue;
        let gr_target = if self.cur.glue < 1e-4 || self.env <= threshold {
            1.0
        } else {
            (self.env / threshold).powf(1.0 / ratio - 1.0)
        };
        let a = if gr_target < self.gr {
            self.a_env_attack
        } else {
            self.a_env_release
        };
        self.gr = flush(self.gr + a * (gr_target - self.gr));
        let comp_gain = self.gr * (1.0 + 0.25 * self.cur.glue);
        out_l *= comp_gain;
        out_r *= comp_gain;

        // 5. Mid/side width.
        let mid = 0.5 * (out_l + out_r);
        let side = 0.5 * (out_l - out_r) * self.cur.width;
        out_l = (mid + side) * self.g_out;
        out_r = (mid - side) * self.g_out;

        // 6. True-peak lookahead limiter. Gain is derived from the *leading* signal, then applied
        //    to audio delayed by LOOKAHEAD_SAMPLES. A hard clamp is the final backstop.
        let candidate = self.true_peak_candidate(out_l, out_r);
        self.tp_last = candidate;
        self.tp_peak = flush(if candidate > self.tp_peak {
            candidate
        } else {
            self.tp_peak * self.tp_peak_decay
        });
        let target_gain = if self.tp_peak > self.ceiling {
            (self.ceiling / self.tp_peak).min(1.0)
        } else {
            1.0
        };
        let a_lim = if target_gain < self.lim_gain {
            self.a_lim_attack
        } else {
            self.a_lim_release
        };
        self.lim_gain = flush(self.lim_gain + a_lim * (target_gain - self.lim_gain));

        let delayed_l = self.delay_l[self.delay_idx];
        let delayed_r = self.delay_r[self.delay_idx];
        self.delay_l[self.delay_idx] = out_l;
        self.delay_r[self.delay_idx] = out_r;
        self.delay_idx = (self.delay_idx + 1) % LOOKAHEAD_SAMPLES;

        let mut ol = (delayed_l * self.lim_gain).clamp(-self.ceiling, self.ceiling);
        let mut or = (delayed_r * self.lim_gain).clamp(-self.ceiling, self.ceiling);
        if !ol.is_finite() {
            ol = 0.0;
        }
        if !or.is_finite() {
            or = 0.0;
        }
        (ol, or)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engaged(chain: &mut MasteringChain, p: ChainParams) {
        chain.set_target(p);
        chain.reset();
    }

    #[test]
    fn unity_is_bit_exact() {
        let mut c = MasteringChain::new(48_000.0);
        for i in 0..2048 {
            let l = (i as f32 * 0.031).sin() * 0.7;
            let r = (i as f32 * 0.017).cos() * 0.4;
            let (ol, or) = c.process(l, r);
            assert_eq!(ol, l);
            assert_eq!(or, r);
        }
    }

    #[test]
    fn hot_signal_stays_under_the_ceiling() {
        let mut c = MasteringChain::new(48_000.0);
        engaged(
            &mut c,
            ChainParams {
                input_db: 6.0,
                ceiling_db: -1.0,
                ..ChainParams::default()
            },
        );
        let ceiling = db_to_gain(-1.0);
        for i in 0..8192 {
            let s = 2.5 * (TAU * 110.0 * i as f32 / 48_000.0).sin();
            let (l, r) = c.process(s, -s);
            assert!(l.abs() <= ceiling + 1e-5, "{l} > {ceiling}");
            assert!(r.abs() <= ceiling + 1e-5, "{r} > {ceiling}");
        }
    }

    /// At fs/4 with a 22.5-degree phase offset the sample peaks are 0.9239 but the continuous
    /// waveform reaches 1.0. A sample-peak-only limiter would let this through a 0.949 ceiling.
    #[test]
    fn interpolated_peak_detector_sees_inter_sample_overshoot() {
        let mut c = MasteringChain::new(48_000.0);
        engaged(
            &mut c,
            ChainParams {
                input_db: 0.001, // break the unity bypass without changing the signal materially
                ceiling_db: -0.45,
                ..ChainParams::default()
            },
        );
        let ceiling = db_to_gain(-0.45);
        let phase = PI / 8.0;
        let mut sample_peak = 0.0f32;
        let mut isp_peak = 0.0f32;
        let mut output_peak = 0.0f32;
        for i in 0..8192 {
            let s = (TAU * 12_000.0 * i as f32 / 48_000.0 + phase).sin();
            let (l, _) = c.process(s, s);
            if i > 4096 {
                sample_peak = sample_peak.max(s.abs());
                isp_peak = isp_peak.max(c.true_peak());
                output_peak = output_peak.max(l.abs());
            }
        }
        assert!(sample_peak < 0.94, "sample peak {sample_peak}");
        assert!(
            isp_peak > sample_peak + 0.04,
            "ISP {isp_peak} vs {sample_peak}"
        );
        assert!(c.limiter_gain() < 0.999, "gain {}", c.limiter_gain());
        assert!(output_peak <= ceiling + 1e-5, "{output_peak} > {ceiling}");
    }

    #[test]
    fn limiter_releases_back_to_unity() {
        let mut c = MasteringChain::new(48_000.0);
        engaged(
            &mut c,
            ChainParams {
                input_db: 6.0,
                ceiling_db: -1.0,
                ..ChainParams::default()
            },
        );
        for _ in 0..4096 {
            c.process(2.0, 2.0);
        }
        assert!(c.limiter_gain() < 0.5);
        for i in 0..48_000 {
            c.process(0.01 * (TAU * 440.0 * i as f32 / 48_000.0).sin(), 0.0);
        }
        assert!(c.limiter_gain() > 0.99, "gain {}", c.limiter_gain());
    }

    #[test]
    fn glue_compressor_reduces_a_hot_sine() {
        let mut c = MasteringChain::new(48_000.0);
        engaged(
            &mut c,
            ChainParams {
                glue: 1.0,
                ceiling_db: 0.0,
                ..ChainParams::default()
            },
        );
        let mut in_peak = 0.0f32;
        let mut out_peak = 0.0f32;
        for i in 0..8192 {
            let s = 0.9 * (TAU * 220.0 * i as f32 / 48_000.0).sin();
            let (l, _) = c.process(s, s);
            if i > 4096 {
                in_peak = in_peak.max(s.abs());
                out_peak = out_peak.max(l.abs());
            }
        }
        assert!(out_peak < in_peak * 0.9, "in {in_peak} out {out_peak}");
    }

    #[test]
    fn zero_width_is_mono() {
        let mut c = MasteringChain::new(48_000.0);
        engaged(
            &mut c,
            ChainParams {
                width: 0.0,
                ..ChainParams::default()
            },
        );
        for i in 0..512 {
            let s = 0.3 * (TAU * 330.0 * i as f32 / 48_000.0).sin();
            let (l, r) = c.process(s, -s);
            assert!((l - r).abs() < 1e-6, "{l} vs {r}");
        }
    }

    #[test]
    fn parameter_changes_are_smooth() {
        let mut c = MasteringChain::new(48_000.0);
        c.set_target(ChainParams {
            input_db: 12.0,
            ..ChainParams::default()
        });
        let mut prev = 0.0f32;
        // 30 ms smoothing needs ~10 time constants (300 ms) to settle. Skip the lookahead fill.
        for i in 0..16_384 {
            let (l, _) = c.process(0.1, 0.1);
            if i > LOOKAHEAD_SAMPLES + 1 {
                assert!((l - prev).abs() < 0.02, "step {i}: {} -> {l}", prev);
            }
            prev = l;
        }
        assert!((c.current().input_db - 12.0).abs() < 0.1);
    }
}
