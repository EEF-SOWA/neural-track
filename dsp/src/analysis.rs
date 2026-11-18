//! Streaming, allocation-free analysis of the input signal.
//!
//! Loudness uses the two BS.1770 K-weighting biquads (RBJ-derived coefficients for the running
//! sample rate), 400 ms blocks with 75 % overlap, and the -70 LUFS absolute / -10 LU relative
//! gates over a bounded 51.2 s block history. This is structurally BS.1770-style but uses RBJ
//! coefficients rather than the ITU tabulated ones, so it is a control feature, not a certified
//! broadcast meter.
//!
//! All state lives in fixed-size arrays: `snapshot()` can be called from the audio thread.

use crate::features::{Features, FEATURE_MAX, FEATURE_MIN};
use std::f32::consts::TAU;

const EPS: f32 = 1e-12;
/// 512 blocks x 100 ms hop = 51.2 s of integrated loudness history.
const BLOCK_HISTORY: usize = 512;
const ABSOLUTE_GATE_LUFS: f32 = -70.0;
const RELATIVE_GATE_LU: f32 = 10.0;

fn flush(v: f32) -> f32 {
    if v.abs() < 1e-30 {
        0.0
    } else {
        v
    }
}

fn ema(state: &mut f32, value: f32, coeff: f32) {
    *state = flush(*state + coeff * (value - *state));
}

fn lu(mean_square: f32) -> f32 {
    -0.691 + 10.0 * (mean_square + EPS).log10()
}

/// Direct-form I biquad, transposed-normalised coefficients (a0 = 1).
#[derive(Clone, Copy)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl Biquad {
    const fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn set(&mut self, c: [f32; 5]) {
        self.b0 = c[0];
        self.b1 = c[1];
        self.b2 = c[2];
        self.a1 = c[3];
        self.a2 = c[4];
    }

    fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = flush(self.x1);
        self.x1 = x;
        self.y2 = flush(self.y1);
        self.y1 = flush(y);
        y
    }
}

/// RBJ high shelf, S = 1. BS.1770 stage 1: +3.9898 dB at 1681.974 Hz.
fn k_shelf(sample_rate: f32) -> [f32; 5] {
    let a = 10.0f32.powf(3.989_843_8 / 40.0);
    let w0 = TAU * 1_681.974_5 / sample_rate;
    let (sin_w, cos_w) = w0.sin_cos();
    let alpha = sin_w * 0.5 * 2.0f32.sqrt();
    let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

    let b0 = a * ((a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha);
    let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w);
    let b2 = a * ((a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha);
    let a0 = (a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha;
    let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w);
    let a2 = (a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha;
    [b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0]
}

/// RBJ high-pass, Q = 0.5. BS.1770 stage 2 (RLB high-pass at 38.135 Hz).
fn k_highpass(sample_rate: f32) -> [f32; 5] {
    let w0 = TAU * 38.135_1 / sample_rate;
    let (sin_w, cos_w) = w0.sin_cos();
    let alpha = sin_w / (2.0 * 0.5);
    let a0 = 1.0 + alpha;
    let b0 = (1.0 + cos_w) * 0.5;
    let b1 = -(1.0 + cos_w);
    [
        b0 / a0,
        b1 / a0,
        b0 / a0,
        -2.0 * cos_w / a0,
        (1.0 - alpha) / a0,
    ]
}

pub struct Analyzer {
    sample_rate: f32,
    /// One-pole coefficients for the 200 Hz / 4 kHz band split.
    a_200: f32,
    a_4000: f32,
    /// Long (400 ms) and short (20 ms) level envelopes.
    a_slow: f32,
    a_fast: f32,
    peak_decay: f32,

    /// K-weighting chain (shelf -> high-pass) for each channel.
    k_l: [Biquad; 2],
    k_r: [Biquad; 2],

    lp_200: f32,
    lp_4000: f32,

    e_low: f32,
    e_mid: f32,
    e_high: f32,
    e_short: f32,
    e_long: f32,
    e_l2: f32,
    e_r2: f32,
    e_lr: f32,
    peak: f32,

    /// Gated loudness state.
    subblock_samples: usize,
    subblock_count: usize,
    subblock_sum: f32,
    subblocks: [f32; 4],
    subblock_head: usize,
    subblock_filled: usize,
    momentary_db: f32,
    block_energies: [f32; BLOCK_HISTORY],
    block_head: usize,
    block_count: usize,

    transient_count: u32,
    sample_count: u32,
    transient_density: f32,
}

impl Default for Analyzer {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl Analyzer {
    pub fn new(sample_rate: f32) -> Self {
        let mut this = Self {
            sample_rate,
            a_200: 0.0,
            a_4000: 0.0,
            a_slow: 0.0,
            a_fast: 0.0,
            peak_decay: 0.0,
            k_l: [Biquad::identity(); 2],
            k_r: [Biquad::identity(); 2],
            lp_200: 0.0,
            lp_4000: 0.0,
            e_low: 0.0,
            e_mid: 0.0,
            e_high: 0.0,
            e_short: 0.0,
            e_long: 0.0,
            e_l2: 0.0,
            e_r2: 0.0,
            e_lr: 0.0,
            peak: 0.0,
            subblock_samples: 4_800,
            subblock_count: 0,
            subblock_sum: 0.0,
            subblocks: [0.0; 4],
            subblock_head: 0,
            subblock_filled: 0,
            momentary_db: ABSOLUTE_GATE_LUFS,
            block_energies: [0.0; BLOCK_HISTORY],
            block_head: 0,
            block_count: 0,
            transient_count: 0,
            sample_count: 0,
            transient_density: 0.0,
        };
        this.prepare(sample_rate);
        this
    }

    /// Called from `initialize()`. Recomputes filter coefficients; no allocation.
    pub fn prepare(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(1.0);
        let sr = self.sample_rate;
        self.a_200 = 1.0 - (-TAU * 200.0 / sr).exp();
        self.a_4000 = 1.0 - (-TAU * 4_000.0 / sr).exp();
        self.a_slow = 1.0 - (-1.0 / (0.400 * sr)).exp();
        self.a_fast = 1.0 - (-1.0 / (0.020 * sr)).exp();
        // ~-12 dB in 150 ms
        self.peak_decay = 0.25f32.powf(1.0 / (0.150 * sr));

        let shelf = k_shelf(sr);
        let hp = k_highpass(sr);
        for chain in [&mut self.k_l, &mut self.k_r] {
            chain[0].set(shelf);
            chain[1].set(hp);
        }
        self.subblock_samples = ((sr * 0.100) as usize).max(1);
        self.reset();
    }

    pub fn reset(&mut self) {
        for b in self.k_l.iter_mut().chain(self.k_r.iter_mut()) {
            b.reset();
        }
        self.lp_200 = 0.0;
        self.lp_4000 = 0.0;
        self.e_low = 0.0;
        self.e_mid = 0.0;
        self.e_high = 0.0;
        self.e_short = 0.0;
        self.e_long = 0.0;
        self.e_l2 = 0.0;
        self.e_r2 = 0.0;
        self.e_lr = 0.0;
        self.peak = 0.0;
        self.subblock_count = 0;
        self.subblock_sum = 0.0;
        self.subblocks = [0.0; 4];
        self.subblock_head = 0;
        self.subblock_filled = 0;
        self.momentary_db = ABSOLUTE_GATE_LUFS;
        self.block_energies = [0.0; BLOCK_HISTORY];
        self.block_head = 0;
        self.block_count = 0;
        self.transient_count = 0;
        self.sample_count = 0;
        self.transient_density = 0.0;
    }

    #[inline]
    fn push_block(&mut self, sub_mean_square: f32) {
        self.subblocks[self.subblock_head] = sub_mean_square;
        self.subblock_head = (self.subblock_head + 1) & 3;
        self.subblock_filled = (self.subblock_filled + 1).min(4);

        let mut sum = 0.0;
        for v in self.subblocks {
            sum += v;
        }
        let block_ms = sum / self.subblock_filled as f32;
        self.momentary_db = lu(block_ms);

        if self.momentary_db > ABSOLUTE_GATE_LUFS {
            self.block_energies[self.block_head] = block_ms;
            self.block_head = (self.block_head + 1) % BLOCK_HISTORY;
            self.block_count = (self.block_count + 1).min(BLOCK_HISTORY);
        }
    }

    /// Integrated, gated loudness in LUFS-like dB. `-70` when there is no gated block yet.
    fn gated_loudness_db(&self) -> f32 {
        if self.block_count == 0 {
            return ABSOLUTE_GATE_LUFS;
        }
        let mut total = 0.0;
        for i in 0..self.block_count {
            total += self.block_energies[i];
        }
        let ungated = lu(total / self.block_count as f32);
        let threshold = (ungated - RELATIVE_GATE_LU).max(ABSOLUTE_GATE_LUFS);

        let mut sum = 0.0;
        let mut count = 0usize;
        for i in 0..self.block_count {
            let e = self.block_energies[i];
            if lu(e) > threshold {
                sum += e;
                count += 1;
            }
        }
        if count > 0 {
            lu(sum / count as f32)
        } else {
            ABSOLUTE_GATE_LUFS
        }
    }

    /// Feed one stereo sample. `l`/`r` must already be finite.
    #[inline]
    pub fn process_sample(&mut self, l: f32, r: f32) {
        let mono = 0.5 * (l + r);

        // BS.1770 K-weighting: two biquads per channel, energy averaged across channels.
        let shelf_l = self.k_l[0].process(l);
        let kl = self.k_l[1].process(shelf_l);
        let shelf_r = self.k_r[0].process(r);
        let kr = self.k_r[1].process(shelf_r);
        let k_ms = 0.5 * (kl * kl + kr * kr);
        self.subblock_sum += k_ms;
        self.subblock_count += 1;
        if self.subblock_count >= self.subblock_samples {
            let sub_ms = self.subblock_sum / self.subblock_count as f32;
            self.subblock_sum = 0.0;
            self.subblock_count = 0;
            self.push_block(sub_ms);
        }

        self.lp_200 = flush(self.lp_200 + self.a_200 * (mono - self.lp_200));
        self.lp_4000 = flush(self.lp_4000 + self.a_4000 * (mono - self.lp_4000));
        let low = self.lp_200;
        let mid = self.lp_4000 - self.lp_200;
        let high = mono - self.lp_4000;

        ema(&mut self.e_low, low * low, self.a_slow);
        ema(&mut self.e_mid, mid * mid, self.a_slow);
        ema(&mut self.e_high, high * high, self.a_slow);
        ema(&mut self.e_short, mono * mono, self.a_fast);
        ema(&mut self.e_long, mono * mono, self.a_slow);
        ema(&mut self.e_l2, l * l, self.a_slow);
        ema(&mut self.e_r2, r * r, self.a_slow);
        ema(&mut self.e_lr, l * r, self.a_slow);

        let abs_peak = l.abs().max(r.abs());
        self.peak = flush(if abs_peak > self.peak {
            abs_peak
        } else {
            self.peak * self.peak_decay
        });

        let short_rms = self.e_short.sqrt();
        if mono.abs() > 1.8 * short_rms + 1e-6 {
            self.transient_count += 1;
        }
        self.sample_count = self.sample_count.saturating_add(1);
    }

    /// Take a measurement. The returned `target_lufs` is the default; the plugin overwrites it
    /// with the user's parameter before inference.
    pub fn snapshot(&mut self) -> Features {
        if self.sample_count > 0 {
            self.transient_density = (self.transient_count as f32 / self.sample_count as f32)
                .clamp(FEATURE_MIN[8], FEATURE_MAX[8]);
        }
        self.transient_count = 0;
        self.sample_count = 0;

        let loudness = if self.block_count < 4 {
            // Warm-up: four 100 ms hops are needed before relative gating is meaningful.
            self.momentary_db
        } else {
            self.gated_loudness_db()
        };

        let band_sum = self.e_low + self.e_mid + self.e_high + EPS;
        Features::from_array(
            Features {
                loudness_db: loudness.clamp(-60.0, 6.0),
                crest_db: (20.0 * ((self.peak + 1e-9) / (self.e_long.sqrt() + 1e-9)).log10())
                    .clamp(0.0, 30.0),
                low_ratio: self.e_low / band_sum,
                mid_ratio: self.e_mid / band_sum,
                high_ratio: self.e_high / band_sum,
                dynamics_db: (10.0 * ((self.e_short + EPS) / (self.e_long + EPS)).log10())
                    .clamp(-6.0, 12.0),
                correlation: (self.e_lr / (self.e_l2 * self.e_r2 + EPS).sqrt()).clamp(-1.0, 1.0),
                peak_db: (20.0 * (self.peak + 1e-9).log10()).clamp(-60.0, 6.0),
                transient_density: self.transient_density,
                centroid: (0.15 * self.e_low + 0.50 * self.e_mid + 0.85 * self.e_high) / band_sum,
                target_lufs: -14.0,
            }
            .as_array(),
        )
    }
}

/// Short-term loudness: the same K-weighting and channel averaging as [`Analyzer`], but an
/// ungated exponential average (about 3 s) instead of the gated 51 s integration. It follows the
/// music quickly enough to compare two signals; like the analyzer it is an estimate, not a
/// certified meter.
pub struct LoudnessMeter {
    k_l: [Biquad; 2],
    k_r: [Biquad; 2],
    mean_square: f32,
    coeff: f32,
}

impl LoudnessMeter {
    pub fn new(sample_rate: f32) -> Self {
        let mut this = Self {
            k_l: [Biquad::identity(); 2],
            k_r: [Biquad::identity(); 2],
            mean_square: 0.0,
            coeff: 0.0,
        };
        this.prepare(sample_rate);
        this
    }

    /// Called from `initialize()`. Recomputes filter coefficients; no allocation.
    pub fn prepare(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(1.0);
        let (shelf, hp) = (k_shelf(sr), k_highpass(sr));
        for chain in [&mut self.k_l, &mut self.k_r] {
            chain[0].set(shelf);
            chain[1].set(hp);
        }
        // tau = 1.5 s weighs the past like a 3 s window.
        self.coeff = 1.0 - (-1.0 / (1.5 * sr)).exp();
        self.reset();
    }

    pub fn reset(&mut self) {
        for b in self.k_l.iter_mut().chain(self.k_r.iter_mut()) {
            b.reset();
        }
        self.mean_square = 0.0;
    }

    /// Feed one stereo sample. `l`/`r` must already be finite.
    #[inline]
    pub fn process_sample(&mut self, l: f32, r: f32) {
        let shelf_l = self.k_l[0].process(l);
        let kl = self.k_l[1].process(shelf_l);
        let shelf_r = self.k_r[0].process(r);
        let kr = self.k_r[1].process(shelf_r);
        ema(&mut self.mean_square, 0.5 * (kl * kl + kr * kr), self.coeff);
    }

    /// LUFS-like dB, about -121 for silence.
    pub fn loudness_db(&self) -> f32 {
        lu(self.mean_square)
    }
}

/// Histogram bins of the streaming integrated meter: 0.05 LU from the -70 LUFS gate up to +6.
const HIST_BIN_LU: f32 = 0.05;
const HIST_BINS: usize = 1_520;

/// Streaming integrated loudness since the last reset: the same K-weighting, 400 ms blocks with
/// 75 % overlap and the -70 / -10 LU gates as [`integrated_lufs`], without its allocation. Gated
/// blocks go into a 0.05 LU histogram, so the gate is resolved to one bin and the memory is fixed.
pub struct IntegratedMeter {
    k_l: [Biquad; 2],
    k_r: [Biquad; 2],
    hop: usize,
    hop_count: usize,
    hop_sum: f64,
    subblocks: [f64; 4],
    subblock_head: usize,
    subblock_filled: usize,
    /// Per bin: summed block mean square and block count.
    energy: [f64; HIST_BINS],
    count: [u32; HIST_BINS],
}

impl IntegratedMeter {
    pub fn new(sample_rate: f32) -> Self {
        let mut this = Self {
            k_l: [Biquad::identity(); 2],
            k_r: [Biquad::identity(); 2],
            hop: 4_800,
            hop_count: 0,
            hop_sum: 0.0,
            subblocks: [0.0; 4],
            subblock_head: 0,
            subblock_filled: 0,
            energy: [0.0; HIST_BINS],
            count: [0; HIST_BINS],
        };
        this.prepare(sample_rate);
        this
    }

    pub fn prepare(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(1.0);
        let (shelf, hp) = (k_shelf(sr), k_highpass(sr));
        for chain in [&mut self.k_l, &mut self.k_r] {
            chain[0].set(shelf);
            chain[1].set(hp);
        }
        self.hop = ((sr * 0.1) as usize).max(1);
        self.reset();
    }

    pub fn reset(&mut self) {
        for b in self.k_l.iter_mut().chain(self.k_r.iter_mut()) {
            b.reset();
        }
        self.hop_count = 0;
        self.hop_sum = 0.0;
        self.subblocks = [0.0; 4];
        self.subblock_head = 0;
        self.subblock_filled = 0;
        self.energy = [0.0; HIST_BINS];
        self.count = [0; HIST_BINS];
    }

    /// Feed one stereo sample. `l`/`r` must already be finite.
    #[inline]
    pub fn process_sample(&mut self, l: f32, r: f32) {
        let shelf_l = self.k_l[0].process(l);
        let kl = self.k_l[1].process(shelf_l);
        let shelf_r = self.k_r[0].process(r);
        let kr = self.k_r[1].process(shelf_r);
        self.hop_sum += 0.5 * (kl * kl + kr * kr) as f64;
        self.hop_count += 1;
        if self.hop_count < self.hop {
            return;
        }
        self.subblocks[self.subblock_head] = self.hop_sum / self.hop as f64;
        self.subblock_head = (self.subblock_head + 1) & 3;
        self.subblock_filled = (self.subblock_filled + 1).min(4);
        (self.hop_sum, self.hop_count) = (0.0, 0);
        if self.subblock_filled < 4 {
            return;
        }
        let block = self.subblocks.iter().sum::<f64>() / 4.0;
        let db = lu(block as f32);
        if db > ABSOLUTE_GATE_LUFS {
            let bin = (((db - ABSOLUTE_GATE_LUFS) / HIST_BIN_LU) as usize).min(HIST_BINS - 1);
            self.energy[bin] += block;
            self.count[bin] += 1;
        }
    }

    /// Integrated LUFS-like dB since the last reset; -70 before the first gated block.
    pub fn loudness_db(&self) -> f32 {
        let gated_mean = |from: usize| {
            let (mut e, mut n) = (0.0f64, 0u64);
            for bin in from..HIST_BINS {
                e += self.energy[bin];
                n += self.count[bin] as u64;
            }
            (n > 0).then(|| (e / n as f64) as f32)
        };
        let Some(ungated) = gated_mean(0) else {
            return ABSOLUTE_GATE_LUFS;
        };
        let threshold = lu(ungated) - RELATIVE_GATE_LU;
        // A bin counts when its centre is above the relative gate.
        let from = ((threshold - ABSOLUTE_GATE_LUFS) / HIST_BIN_LU - 0.5).ceil().max(0.0) as usize;
        gated_mean(from.min(HIST_BINS)).map_or(ABSOLUTE_GATE_LUFS, lu)
    }
}

/// Integrated, gated loudness of a whole stereo signal: the [`Analyzer`]'s K-weighting and channel
/// averaging, 400 ms blocks with 75 % overlap, -70 LUFS / -10 LU gates, over the whole signal
/// instead of the analyzer's last 51.2 s. Offline only: it allocates.
pub fn integrated_lufs(frames: &[[f32; 2]], sample_rate: f32) -> f32 {
    let sr = sample_rate.max(1.0);
    let (shelf, hp) = (k_shelf(sr), k_highpass(sr));
    let mut k = [[Biquad::identity(); 2]; 2];
    for chain in &mut k {
        chain[0].set(shelf);
        chain[1].set(hp);
    }
    let hop = ((sr * 0.1) as usize).max(1);
    let (mut subblocks, mut sum, mut count) = (Vec::new(), 0.0f64, 0usize);
    for frame in frames {
        for (c, chain) in k.iter_mut().enumerate() {
            let shelved = chain[0].process(frame[c]);
            let y = chain[1].process(shelved);
            sum += 0.5 * (y * y) as f64;
        }
        count += 1;
        if count == hop {
            subblocks.push(sum / hop as f64);
            (sum, count) = (0.0, 0);
        }
    }
    let blocks: Vec<f64> = subblocks.windows(4).map(|w| w.iter().sum::<f64>() / 4.0).collect();
    let lu = |ms: f64| -0.691 + 10.0 * (ms + EPS as f64).log10();
    let gated_mean = |threshold: f64| {
        let kept: Vec<f64> = blocks.iter().copied().filter(|&b| lu(b) > threshold).collect();
        (!kept.is_empty()).then(|| kept.iter().sum::<f64>() / kept.len() as f64)
    };
    let Some(ungated) = gated_mean(ABSOLUTE_GATE_LUFS as f64) else {
        return ABSOLUTE_GATE_LUFS;
    };
    gated_mean(lu(ungated) - RELATIVE_GATE_LU as f64).map_or(ABSOLUTE_GATE_LUFS, |ms| lu(ms) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(analyzer: &mut Analyzer, seconds: f32, f: impl Fn(usize) -> (f32, f32)) {
        let n = (48_000.0 * seconds) as usize;
        for i in 0..n {
            let (l, r) = f(i);
            analyzer.process_sample(l, r);
        }
    }

    fn tone_loudness(freq: f32, amplitude: f32, seconds: f32) -> f32 {
        let mut a = Analyzer::new(48_000.0);
        render(&mut a, seconds, |i| {
            let s = amplitude * (TAU * freq * i as f32 / 48_000.0).sin();
            (s, s)
        });
        a.snapshot().loudness_db
    }

    #[test]
    fn streaming_integrated_loudness_matches_the_offline_meter() {
        // A quiet intro, a loud body and a near-silent tail exercise both gates.
        let frames: Vec<[f32; 2]> = (0..48_000 * 20)
            .map(|i| {
                let t = i as f32 / 48_000.0;
                let amp = if t < 4.0 { 0.02 } else if t < 16.0 { 0.3 } else { 0.001 };
                let s = amp * (TAU * 220.0 * t).sin() + 0.5 * amp * (TAU * 3_100.0 * t).sin();
                [s, 0.8 * s]
            })
            .collect();
        let mut meter = IntegratedMeter::new(48_000.0);
        assert_eq!(meter.loudness_db(), ABSOLUTE_GATE_LUFS);
        for f in &frames {
            meter.process_sample(f[0], f[1]);
        }
        let (stream, offline) = (meter.loudness_db(), integrated_lufs(&frames, 48_000.0));
        assert!((stream - offline).abs() < 0.1, "{stream} vs {offline}");
        meter.reset();
        assert_eq!(meter.loudness_db(), ABSOLUTE_GATE_LUFS);
    }

    #[test]
    fn silence_produces_finite_bounded_features() {
        let mut a = Analyzer::new(48_000.0);
        render(&mut a, 0.5, |_| (0.0, 0.0));
        let f = a.snapshot();
        for v in f.as_array() {
            assert!(v.is_finite(), "{f:?}");
        }
        assert!(f.loudness_db <= -39.0, "{}", f.loudness_db);
        assert_eq!(f.correlation, 0.0);
        assert_eq!(f.transient_density, 0.0);
    }

    #[test]
    fn sine_loudness_crest_and_correlation_are_plausible() {
        let mut a = Analyzer::new(48_000.0);
        render(&mut a, 1.0, |i| {
            let s = 0.1 * (TAU * 440.0 * i as f32 / 48_000.0).sin();
            (s, s)
        });
        let f = a.snapshot();
        assert!(f.loudness_db > -32.0 && f.loudness_db < -18.0, "{f:?}");
        assert!(f.crest_db > 1.0 && f.crest_db < 8.0, "{f:?}");
        assert!(f.correlation > 0.95, "{f:?}");
        assert!((f.low_ratio + f.mid_ratio + f.high_ratio - 1.0).abs() < 1e-3);
    }

    #[test]
    fn k_weighting_attenuates_sub_bass() {
        let sub = tone_loudness(20.0, 0.1, 1.0);
        let mid = tone_loudness(1_000.0, 0.1, 1.0);
        assert!(sub < mid - 5.0, "20 Hz {sub} vs 1 kHz {mid}");
        assert!((-24.0..-18.0).contains(&mid), "1 kHz {mid}");
    }

    #[test]
    fn absolute_gate_excludes_silence() {
        let mut a = Analyzer::new(48_000.0);
        render(&mut a, 1.0, |_| (0.0, 0.0));
        render(&mut a, 1.0, |i| {
            let s = 0.1 * (TAU * 1_000.0 * i as f32 / 48_000.0).sin();
            (s, s)
        });
        let f = a.snapshot();
        assert!(f.loudness_db > -30.0, "{f:?}");
    }

    #[test]
    fn relative_gate_excludes_quiet_passages() {
        let mut a = Analyzer::new(48_000.0);
        render(&mut a, 1.0, |i| {
            let s = 0.1 * (TAU * 1_000.0 * i as f32 / 48_000.0).sin();
            (s, s)
        });
        render(&mut a, 1.0, |i| {
            let s = 0.005 * (TAU * 1_000.0 * i as f32 / 48_000.0).sin();
            (s, s)
        });
        let f = a.snapshot();
        assert!(f.loudness_db > -28.0, "{f:?}");
    }

    #[test]
    fn antiphase_stereo_has_negative_correlation() {
        let mut a = Analyzer::new(48_000.0);
        render(&mut a, 0.5, |i| {
            let s = 0.2 * (TAU * 1_000.0 * i as f32 / 48_000.0).sin();
            (s, -s)
        });
        let f = a.snapshot();
        assert!(f.correlation < -0.9, "{f:?}");
    }

    #[test]
    fn reset_clears_history() {
        let mut a = Analyzer::new(48_000.0);
        render(&mut a, 0.5, |i| {
            let s = 0.5 * (TAU * 100.0 * i as f32 / 48_000.0).sin();
            (s, s)
        });
        a.reset();
        let f = a.snapshot();
        assert!(f.peak_db <= -35.9, "{f:?}");
    }

    #[test]
    fn coefficients_are_finite_at_common_sample_rates() {
        for sr in [44_100.0, 48_000.0, 88_200.0, 96_000.0, 192_000.0] {
            for c in [k_shelf(sr), k_highpass(sr)] {
                for v in c {
                    assert!(v.is_finite(), "sr {sr}: {c:?}");
                }
            }
        }
    }

    #[test]
    fn short_term_meter_agrees_with_the_analyzer_on_a_steady_tone() {
        for (freq, amplitude) in [(1_000.0, 0.1), (100.0, 0.2), (8_000.0, 0.05)] {
            let mut meter = LoudnessMeter::new(48_000.0);
            for i in 0..(48_000.0 * 8.0) as usize {
                let s = amplitude * (TAU * freq * i as f32 / 48_000.0).sin();
                meter.process_sample(s, s);
            }
            let expected = tone_loudness(freq, amplitude, 8.0);
            let got = meter.loudness_db();
            assert!(
                (got - expected).abs() < 0.3,
                "{freq} Hz: meter {got} vs analyzer {expected}"
            );
        }
    }

    #[test]
    fn integrated_loudness_matches_the_analyzer_and_covers_the_whole_signal() {
        let tone = |amplitude: f32, seconds: f32| -> Vec<[f32; 2]> {
            (0..(48_000.0 * seconds) as usize)
                .map(|i| [amplitude * (TAU * 1_000.0 * i as f32 / 48_000.0).sin(); 2])
                .collect()
        };
        let steady = integrated_lufs(&tone(0.1, 8.0), 48_000.0);
        assert!((steady - tone_loudness(1_000.0, 0.1, 8.0)).abs() < 0.1, "{steady}");
        // 60 s at -10 dB relative then 60 s at -20 dB: the analyzer only remembers the quiet
        // half; the whole-signal measure must sit between the two.
        let mut two = tone(0.316, 60.0);
        two.extend(tone(0.1, 60.0));
        let whole = integrated_lufs(&two, 48_000.0);
        assert!(whole > steady + 5.0 && whole < steady + 10.0, "{whole} vs {steady}");
    }
}
