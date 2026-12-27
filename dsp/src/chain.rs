//! The mastering chain: input gain -> EQ -> glue compressor -> stereo width -> output gain ->
//! true-peak lookahead limiter. Every stage is allocation-free and runs per sample.
//!
//! The EQ is two series cascades: the user's three-band trim (low shelf 200 Hz, bell 900 Hz,
//! high shelf 4 kHz) and the ten tone-target bells (one peaking filter per octave band, Q √2).
//! Neutral coefficients are exactly identity in both, and an explicit unity branch passes the
//! input through bit-for-bit when every control is at its default.
//!
//! The limiter detects inter-sample peaks with a 4x Lanczos-windowed sinc interpolator (8 taps,
//! 3 fractional phases), delays the audio by [`LOOKAHEAD_SAMPLES`] and applies a gain envelope
//! computed from the *leading* signal: the required gain gets a hold and a two-stage release,
//! then a sliding minimum and a moving average over the lookahead, so the gain is fully down when
//! the peak leaves the delay line. The hard clamp after it is a counted backstop. Every path,
//! the unity wire included, is delayed by the same amount. Hosts must be told about that latency
//! via `InitContext::set_latency_samples`.

use crate::clip::Clipper;
use crate::dyntone::DynTone;
use crate::multiband::Multiband;
use crate::tone::{CENTERS, N_BANDS};
use std::f32::consts::{PI, TAU};

/// 2 ms at 48 kHz. Fixed so the host can be given a constant latency.
pub const LOOKAHEAD_SAMPLES: usize = 96;
/// Total delay of the chain, on every path: the clipper's resampling plus the limiter lookahead.
pub const LATENCY_SAMPLES: usize = LOOKAHEAD_SAMPLES + crate::clip::CLIP_DELAY;
const TP_TAPS: usize = 8;
const TP_PHASES: usize = 3;
/// The interpolator reports peaks up to this many samples behind the newest one.
const TP_LAG: usize = TP_TAPS / 2;
/// Sliding-minimum and moving-average lengths. Together with `TP_LAG` they fit the lookahead
/// exactly, so the averaged gain is at or below every required gain the delayed sample needs.
const MIN_W: usize = LOOKAHEAD_SAMPLES + 1;
const AVG_W: usize = LOOKAHEAD_SAMPLES + 1 - TP_LAG;
/// Glue compressor knee width (dB) and the fraction of the average gain reduction made up.
const GLUE_KNEE_DB: f32 = 6.0;
const GLUE_MAKEUP: f32 = 0.5;
/// Required gain is aimed 0.001 dB under the ceiling so rounding never reaches the clamp.
const LIM_MARGIN: f32 = 0.999_885;
/// Once every smoothed parameter is this close to its target the smoothing loop is skipped and
/// the values are snapped, which is inaudible and saves the per-sample work in steady state.
const SETTLE_DB: f32 = 1e-4;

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

/// Three-band EQ corner/centre frequencies and the mid bell width.
/// Default corner and centre frequencies and mid Q of the manual three-band EQ.
pub const EQ_LOW_HZ: f32 = 200.0;
pub const EQ_MID_HZ: f32 = 900.0;
pub const EQ_HIGH_HZ: f32 = 4_000.0;
pub const EQ_MID_Q: f32 = 0.7;

/// Q of the ten tone-target bells. One bell per octave band, and a peaking filter whose
/// bandwidth is one octave has Q = f0/(f0·(√2−1/√2)) = √2, matching the meter's band split.
const BAND_Q: f32 = std::f32::consts::SQRT_2;

/// Direct-form II transposed biquad coefficients. `a0` is normalised to 1.
#[derive(Clone, Copy)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
}

impl Biquad {
    const IDENTITY: Self = Self { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0 };

    #[inline]
    fn process(&self, z: &mut [f32; 2], x: f32) -> f32 {
        let y = self.b0 * x + z[0];
        z[0] = self.b1 * x - self.a1 * y + z[1];
        z[1] = self.b2 * x - self.a2 * y;
        y
    }
}

fn normalised(b0: f32, b1: f32, b2: f32, a0: f32, a1: f32, a2: f32) -> Biquad {
    let inv = 1.0 / a0;
    Biquad {
        b0: b0 * inv,
        b1: b1 * inv,
        b2: b2 * inv,
        a1: a1 * inv,
        a2: a2 * inv,
    }
}

/// RBJ low shelf with slope S = 1.
fn low_shelf(db: f32, cos: f32, sin: f32) -> Biquad {
    let a = db_to_gain(db * 0.5);
    let sqrt_a = db_to_gain(db * 0.25);
    let alpha = sin * std::f32::consts::FRAC_1_SQRT_2;
    let two_sqrt_alpha = 2.0 * sqrt_a * alpha;
    normalised(
        a * ((a + 1.0) - (a - 1.0) * cos + two_sqrt_alpha),
        2.0 * a * ((a - 1.0) - (a + 1.0) * cos),
        a * ((a + 1.0) - (a - 1.0) * cos - two_sqrt_alpha),
        (a + 1.0) + (a - 1.0) * cos + two_sqrt_alpha,
        -2.0 * ((a - 1.0) + (a + 1.0) * cos),
        (a + 1.0) + (a - 1.0) * cos - two_sqrt_alpha,
    )
}

/// RBJ high shelf with slope S = 1.
fn high_shelf(db: f32, cos: f32, sin: f32) -> Biquad {
    let a = db_to_gain(db * 0.5);
    let sqrt_a = db_to_gain(db * 0.25);
    let alpha = sin * std::f32::consts::FRAC_1_SQRT_2;
    let two_sqrt_alpha = 2.0 * sqrt_a * alpha;
    normalised(
        a * ((a + 1.0) + (a - 1.0) * cos + two_sqrt_alpha),
        -2.0 * a * ((a - 1.0) + (a + 1.0) * cos),
        a * ((a + 1.0) + (a - 1.0) * cos - two_sqrt_alpha),
        (a + 1.0) - (a - 1.0) * cos + two_sqrt_alpha,
        2.0 * ((a - 1.0) - (a + 1.0) * cos),
        (a + 1.0) - (a - 1.0) * cos - two_sqrt_alpha,
    )
}

/// RBJ peaking EQ.
fn peaking(db: f32, cos: f32, sin: f32, q: f32) -> Biquad {
    let a = db_to_gain(db * 0.5);
    let alpha = sin / (2.0 * q);
    normalised(
        1.0 + alpha * a,
        -2.0 * cos,
        1.0 - alpha * a,
        1.0 + alpha / a,
        -2.0 * cos,
        1.0 - alpha / a,
    )
}

fn eq_filters(p: &ChainParams, sample_rate: f32) -> [Biquad; 3] {
    let coeffs = |f: f32| {
        // Kept under Nyquist, so a high corner set for 48 kHz stays stable at 44.1 kHz.
        let w = TAU * f.min(sample_rate * 0.45) / sample_rate;
        (w.cos(), w.sin())
    };
    let (lc, ls) = coeffs(p.low_hz);
    let (mc, ms) = coeffs(p.mid_hz);
    let (hc, hs) = coeffs(p.high_hz);
    [
        low_shelf(p.low_db, lc, ls),
        peaking(p.mid_db, mc, ms, p.mid_q),
        high_shelf(p.high_db, hc, hs),
    ]
}

/// The ten tone-target bells, one peaking filter per octave band.
fn band_filters(bands: &[f32; N_BANDS], sample_rate: f32) -> [Biquad; N_BANDS] {
    let mut filters: [Biquad; N_BANDS] = std::array::from_fn(|_| Biquad::IDENTITY);
    for (j, db) in bands.iter().enumerate() {
        let w = TAU * CENTERS[j] / sample_rate;
        filters[j] = peaking(*db, w.cos(), w.sin(), BAND_Q);
    }
    filters
}

/// Magnitude of one biquad at `f`, in dB.
fn biquad_db(filter: &Biquad, w: f32) -> f32 {
    let (cos, sin) = (w.cos(), w.sin());
    let z1 = (cos, -sin);
    let z2 = (cos * cos - sin * sin, -2.0 * cos * sin);
    let num = (
        filter.b0 + filter.b1 * z1.0 + filter.b2 * z2.0,
        filter.b1 * z1.1 + filter.b2 * z2.1,
    );
    let den = (
        1.0 + filter.a1 * z1.0 + filter.a2 * z2.0,
        filter.a1 * z1.1 + filter.a2 * z2.1,
    );
    let mag2 = (num.0 * num.0 + num.1 * num.1) / (den.0 * den.0 + den.1 * den.1).max(1e-20);
    10.0 * mag2.max(1e-20).log10()
}

/// Magnitude response of the manual three-band EQ in `p` at `f`, in dB.
pub fn eq_response_db(f: f32, p: &ChainParams, sample_rate: f32) -> f32 {
    let nyquist = sample_rate * 0.5;
    let f = f.clamp(1.0, (nyquist - 1.0).max(1.0));
    let w = TAU * f / sample_rate;
    eq_filters(p, sample_rate)
        .iter()
        .map(|filter| biquad_db(filter, w))
        .sum()
}

/// Magnitude response of tone band `band`'s bell at `f` for a +1 dB gain, in dB. The RBJ peaking
/// response is linear in the gain only near 0 dB, so the fit treats 1 dB as its unit and the
/// small-signal error is well inside the ±3 dB clamp.
pub fn band_response_db(f: f32, band: usize, sample_rate: f32) -> f32 {
    let nyquist = sample_rate * 0.5;
    let f = f.clamp(1.0, (nyquist - 1.0).max(1.0));
    let w = TAU * f / sample_rate;
    let centre = TAU * CENTERS[band] / sample_rate;
    biquad_db(&peaking(1.0, centre.cos(), centre.sin(), BAND_Q), w)
}

/// Magnitude response of the ten tone-target bells at `f`, in dB.
pub fn bands_response_db(f: f32, bands: &[f32; N_BANDS], sample_rate: f32) -> f32 {
    let nyquist = sample_rate * 0.5;
    let f = f.clamp(1.0, (nyquist - 1.0).max(1.0));
    let w = TAU * f / sample_rate;
    band_filters(bands, sample_rate)
        .iter()
        .map(|filter| biquad_db(filter, w))
        .sum()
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

/// Three fractional-delay FIRs estimating the waveform at 1/4, 1/2 and 3/4 of the way between
/// the two centre taps.
/// Sample-rate independent, so these can be computed once in `prepare()`.
fn interpolation_coeffs() -> [[f32; TP_TAPS]; TP_PHASES] {
    let mut coeffs = [[0.0f32; TP_TAPS]; TP_PHASES];
    let center = (TP_TAPS as f32 - 1.0) * 0.5;
    for p in 0..TP_PHASES {
        // Offsets around the half-sample centre: -1/4, 0, +1/4.
        let d = (p + 1) as f32 / (TP_PHASES + 1) as f32 - 0.5;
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
    /// Low shelf corner, mid bell centre and width, high shelf corner.
    pub low_hz: f32,
    pub mid_hz: f32,
    pub mid_q: f32,
    pub high_hz: f32,
    /// Tone-target gains in dB, one per octave band. The reference match fits these; the manual
    /// knobs above are a separate trim the user owns.
    pub bands: [f32; N_BANDS],
    pub output_db: f32,
    pub ceiling_db: f32,
    pub glue: f32,
    pub width: f32,
    /// Soft clipper before the limiter, 0 (off) to 1 (bends from 6 dB under the ceiling).
    pub clip: f32,
    /// Three-band compressor before the glue, 0 (off) to 1.
    pub mb_amount: f32,
    /// Brief 2-8 kHz cuts on moments harsher than masters, 0 (off) to 1.
    pub dyn_tone: f32,
}

impl Default for ChainParams {
    fn default() -> Self {
        Self {
            input_db: 0.0,
            low_db: 0.0,
            mid_db: 0.0,
            high_db: 0.0,
            low_hz: EQ_LOW_HZ,
            mid_hz: EQ_MID_HZ,
            mid_q: EQ_MID_Q,
            high_hz: EQ_HIGH_HZ,
            bands: [0.0; N_BANDS],
            output_db: 0.0,
            ceiling_db: -1.0,
            glue: 0.0,
            width: 1.0,
            clip: 0.0,
            mb_amount: 0.0,
            dyn_tone: 0.0,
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
            && self.bands.iter().all(|b| b.abs() < 1e-4)
            && self.output_db.abs() < 1e-4
            && self.glue.abs() < 1e-4
            && (self.width - 1.0).abs() < 1e-4
            && self.clip.abs() < 1e-4
            && self.mb_amount.abs() < 1e-4
            && self.dyn_tone.abs() < 1e-4
    }
}

/// Sliding minimum over the last `MIN_W` values, amortised O(1) per push.
///
/// Values live in a ring; a monotonic deque of absolute sample positions holds candidates with
/// strictly increasing values, so the front is always the window minimum. A full scan over the
/// window cost about 100 compares per sample.
struct SlidingMin {
    ring: [f32; MIN_W],
    deque: [u64; MIN_W],
    head: usize,
    len: usize,
    pos: u64,
}

impl SlidingMin {
    const fn new() -> Self {
        Self { ring: [1.0; MIN_W], deque: [0; MIN_W], head: 0, len: 0, pos: 0 }
    }

    fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    fn push(&mut self, v: f32) -> f32 {
        let pos = self.pos;
        // Drop entries that have left the window `(pos - MIN_W, pos]`.
        while self.len > 0 && self.deque[self.head] + MIN_W as u64 <= pos {
            self.head = (self.head + 1) % MIN_W;
            self.len -= 1;
        }
        // Drop entries at the back that the new value makes redundant.
        while self.len > 0 {
            let back = (self.head + self.len - 1) % MIN_W;
            let back_slot = (self.deque[back] % MIN_W as u64) as usize;
            if self.ring[back_slot] >= v {
                self.len -= 1;
            } else {
                break;
            }
        }
        let slot = (self.head + self.len) % MIN_W;
        self.ring[(pos % MIN_W as u64) as usize] = v;
        self.deque[slot] = pos;
        self.len += 1;
        self.pos = pos + 1;
        self.ring[(self.deque[self.head] % MIN_W as u64) as usize]
    }
}

pub struct MasteringChain {
    sample_rate: f32,
    /// 30 ms parameter smoothing, 120 ms for glue/width.
    a_smooth: f32,
    a_slow: f32,
    a_env_attack: f32,
    a_env_release: f32,
    /// Glue detector: 100 Hz sidechain high-pass, 10 ms RMS, 3 s level tracker, 1 s makeup average.
    a_hp: f32,
    a_rms: f32,
    a_lvl: f32,
    a_mk: f32,
    /// Side-signal 4th-order Linkwitz-Riley high-pass at 120 Hz. The low side is faded to mono
    /// as the widener opens, without letting bass into the side image.
    side_hp_b: [f32; 3],
    side_hp_a: [f32; 3],
    side_hp_z: [[f32; 2]; 2],
    /// Slow stereo-correlation estimate (300 ms) for backing off the widener.
    corr_l: f32,
    corr_r: f32,
    corr_lr: f32,
    a_corr: f32,

    target: ChainParams,
    cur: ChainParams,
    /// True once every smoothed value sits within `SETTLE_DB` of its target, so the per-sample
    /// smoothing and coefficient refresh can be skipped until a target moves.
    settled: bool,

    g_in: f32,
    g_out: f32,
    ceiling: f32,
    last_db: [f32; 6],
    /// EQ frequencies and Q the coefficients were last built for.
    last_shape: [f32; 4],

    /// Three serial biquads (low shelf, mid bell, high shelf) and their state per channel.
    eq: [Biquad; 3],
    eq_z: [[[f32; 2]; 2]; 3],
    /// Ten serial peaking bells realising the tone target, and their state per channel.
    band_eq: [Biquad; N_BANDS],
    band_z: [[[f32; 2]; 2]; N_BANDS],
    last_bands: [f32; N_BANDS],

    sc: [f32; 4],
    rms_sq: f32,
    lvl_sq: f32,
    gr_db_avg: f32,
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
    tp_last: f32,
    /// Candidates delayed with the audio, so the output's true peak is candidate x applied gain.
    tp_delay: [f32; LOOKAHEAD_SAMPLES],
    tp_out: f32,

    /// Required-gain envelopes: fast (hold, then fast release) and slow (slow attack and release).
    lim_fast: f32,
    lim_slow: f32,
    lim_hold: usize,
    hold_len: usize,
    a_lim_fast: f32,
    a_slow_attack: f32,
    a_slow_release: f32,
    /// Sliding minimum over the lookahead, amortised O(1) per sample.
    min: SlidingMin,
    avg_ring: [f32; AVG_W],
    avg_idx: usize,
    avg_sum: f64,
    /// Gain applied to the last output sample (1.0 at the unity wire).
    lim_gain: f32,
    /// Limit even when every control is at unity (the assistant is on but has not suggested yet).
    always_limit: bool,
    /// Output samples the hard clamp had to change. Zero when the gain envelope did its job.
    clamps: u64,
    clipper: Clipper,
    multiband: Multiband,
    dyn_tone: DynTone,
    /// The last sample took the unity wire, which skips the color stages.
    was_unity: bool,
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
            a_smooth: 0.0,
            a_slow: 0.0,
            a_env_attack: 0.0,
            a_env_release: 0.0,
            a_hp: 0.0,
            a_rms: 0.0,
            a_lvl: 0.0,
            a_mk: 0.0,
            side_hp_b: [0.0; 3],
            side_hp_a: [0.0; 3],
            side_hp_z: [[0.0; 2]; 2],
            corr_l: 0.0,
            corr_r: 0.0,
            corr_lr: 0.0,
            a_corr: 0.0,
            target,
            cur: target,
            settled: false,
            g_in: 1.0,
            g_out: 1.0,
            ceiling: db_to_gain(target.ceiling_db),
            last_db: [f32::NAN; 6],
            last_shape: [f32::NAN; 4],
            eq: [Biquad::IDENTITY; 3],
            eq_z: [[[0.0; 2]; 2]; 3],
            band_eq: [Biquad::IDENTITY; N_BANDS],
            band_z: [[[0.0; 2]; 2]; N_BANDS],
            last_bands: [f32::NAN; N_BANDS],
            sc: [0.0; 4],
            rms_sq: 0.0,
            lvl_sq: 0.0,
            gr_db_avg: 0.0,
            gr: 1.0,
            delay_l: [0.0; LOOKAHEAD_SAMPLES],
            delay_r: [0.0; LOOKAHEAD_SAMPLES],
            delay_idx: 0,
            tp_hist_l: [0.0; TP_TAPS],
            tp_hist_r: [0.0; TP_TAPS],
            tp_idx: 0,
            tp_coeffs: interpolation_coeffs(),
            tp_last: 0.0,
            tp_delay: [0.0; LOOKAHEAD_SAMPLES],
            tp_out: 0.0,
            lim_fast: 1.0,
            lim_slow: 1.0,
            lim_hold: 0,
            hold_len: 0,
            a_lim_fast: 0.0,
            a_slow_attack: 0.0,
            a_slow_release: 0.0,
            min: SlidingMin::new(),
            avg_ring: [1.0; AVG_W],
            avg_idx: 0,
            avg_sum: AVG_W as f64,
            lim_gain: 1.0,
            always_limit: false,
            clamps: 0,
            clipper: Clipper::new(),
            multiband: Multiband::new(sample_rate),
            dyn_tone: DynTone::new(sample_rate),
            was_unity: false,
        };
        this.prepare(sample_rate);
        this
    }

    pub fn prepare(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(1.0);
        let sr = self.sample_rate;
        self.a_smooth = 1.0 - (-1.0 / (0.030 * sr)).exp();
        self.a_slow = 1.0 - (-1.0 / (0.120 * sr)).exp();
        self.a_env_attack = 1.0 - (-1.0 / (0.005 * sr)).exp();
        self.a_env_release = 1.0 - (-1.0 / (0.150 * sr)).exp();
        self.a_hp = 1.0 / (1.0 + TAU * 100.0 / sr);
        self.a_rms = 1.0 - (-1.0 / (0.010 * sr)).exp();
        self.a_lvl = 1.0 - (-1.0 / (3.0 * sr)).exp();
        self.a_mk = 1.0 - (-1.0 / (1.0 * sr)).exp();
        self.a_corr = 1.0 - (-1.0 / (0.300 * sr)).exp();
        let w0 = TAU * 120.0 / sr;
        let (sin, cos) = (w0.sin(), w0.cos());
        let alpha = sin * std::f32::consts::FRAC_1_SQRT_2;
        let a0 = 1.0 + alpha;
        self.side_hp_b = [
            (1.0 + cos) * 0.5 / a0,
            -(1.0 + cos) / a0,
            (1.0 + cos) * 0.5 / a0,
        ];
        self.side_hp_a = [1.0, -2.0 * cos / a0, (1.0 - alpha) / a0];
        // A 20 ms hold bridges the half-cycles of bass down to 25 Hz.
        self.hold_len = (0.020 * sr) as usize;
        self.a_lim_fast = 1.0 - (-1.0 / (0.040 * sr)).exp();
        self.a_slow_attack = 1.0 - (-1.0 / (0.080 * sr)).exp();
        self.a_slow_release = 1.0 - (-1.0 / (0.250 * sr)).exp();
        self.tp_coeffs = interpolation_coeffs();
        self.multiband.prepare(sr);
        self.dyn_tone.prepare(sr);
        self.last_db = [f32::NAN; 6];
        self.last_shape = [f32::NAN; 4];
        self.refresh_gains();
        self.reset();
    }

    pub fn reset(&mut self) {
        self.cur = self.target;
        self.settled = false;
        self.eq_z = [[[0.0; 2]; 2]; 3];
        self.band_z = [[[0.0; 2]; 2]; N_BANDS];
        (self.corr_l, self.corr_r, self.corr_lr) = (0.0, 0.0, 0.0);
        (self.sc, self.rms_sq, self.lvl_sq, self.gr_db_avg) = ([0.0; 4], 0.0, 0.0, 0.0);
        self.gr = 1.0;
        self.side_hp_z = [[0.0; 2]; 2];
        self.delay_l = [0.0; LOOKAHEAD_SAMPLES];
        self.delay_r = [0.0; LOOKAHEAD_SAMPLES];
        self.delay_idx = 0;
        self.tp_hist_l = [0.0; TP_TAPS];
        self.tp_hist_r = [0.0; TP_TAPS];
        self.tp_idx = 0;
        self.tp_last = 0.0;
        self.tp_delay = [0.0; LOOKAHEAD_SAMPLES];
        self.tp_out = 0.0;
        (self.lim_fast, self.lim_slow, self.lim_hold) = (1.0, 1.0, 0);
        self.min.reset();
        (self.avg_ring, self.avg_idx, self.avg_sum) = ([1.0; AVG_W], 0, AVG_W as f64);
        self.lim_gain = 1.0;
        self.clipper.reset();
        self.multiband.reset();
        self.dyn_tone.reset();
        self.refresh_gains();
    }

    /// Set the (smoothed) target. Values are clamped to safe operating ranges.
    pub fn set_target(&mut self, p: ChainParams) {
        let next = ChainParams {
            input_db: p.input_db.clamp(-24.0, 24.0),
            low_db: p.low_db.clamp(-12.0, 12.0),
            mid_db: p.mid_db.clamp(-12.0, 12.0),
            high_db: p.high_db.clamp(-12.0, 12.0),
            low_hz: p.low_hz.clamp(20.0, 1_000.0),
            mid_hz: p.mid_hz.clamp(40.0, 16_000.0),
            mid_q: p.mid_q.clamp(0.2, 6.0),
            high_hz: p.high_hz.clamp(1_000.0, 20_000.0),
            bands: p.bands.map(|b| b.clamp(-12.0, 12.0)),
            output_db: p.output_db.clamp(-24.0, 24.0),
            ceiling_db: p.ceiling_db.clamp(-12.0, 0.0),
            glue: p.glue.clamp(0.0, 1.0),
            width: p.width.clamp(0.0, 2.0),
            clip: p.clip.clamp(0.0, 1.0),
            mb_amount: p.mb_amount.clamp(0.0, 1.0),
            dyn_tone: p.dyn_tone.clamp(0.0, 1.0),
        };
        // Called once per buffer with the same values most of the time; a no-op must not force
        // the smoothing loop back on.
        if next != self.target {
            self.target = next;
            self.settled = false;
        }
    }

    /// Keep the limiter on at unity settings. The plugin sets this while the assistant is on, so
    /// the ceiling holds before the first suggestion arrives.
    pub fn set_always_limit(&mut self, on: bool) {
        self.always_limit = on;
    }

    pub fn current(&self) -> ChainParams {
        self.cur
    }

    pub fn target(&self) -> ChainParams {
        self.target
    }

    /// 4x-interpolated peak estimate of the output sample just produced (linear), for metering.
    pub fn true_peak(&self) -> f32 {
        self.tp_out
    }

    /// The same estimate for the signal entering the limiter, before gain reduction.
    pub fn input_true_peak(&self) -> f32 {
        self.tp_last
    }

    /// Limiter gain applied to the last sample (1.0 = no reduction).
    pub fn limiter_gain(&self) -> f32 {
        self.lim_gain
    }

    /// The dynamic tone bands' cuts in dB, 2 kHz first.
    pub fn dyn_tone_cuts_db(&self) -> [f32; 3] {
        self.dyn_tone.cuts_db()
    }

    /// The multiband's per-band gain reduction in dB, low to high.
    pub fn multiband_gains_db(&self) -> [f32; 3] {
        self.multiband.gains_db()
    }

    /// Output samples the hard clamp had to change since construction.
    pub fn clamp_count(&self) -> u64 {
        self.clamps
    }

    /// Recompute gain factors only when a dB value has actually moved. During steady state this
    /// avoids several `exp2f` calls per sample; the EQ coefficients follow in 0.02 dB steps.
    fn refresh_gains(&mut self) {
        let dbs = [
            self.cur.input_db,
            self.cur.low_db,
            self.cur.mid_db,
            self.cur.high_db,
            self.cur.output_db,
            self.cur.ceiling_db,
        ];
        let mut eq_dirty = false;
        for i in 0..6 {
            if !self.last_db[i].is_finite() || (dbs[i] - self.last_db[i]).abs() > 0.02 {
                self.last_db[i] = dbs[i];
                match i {
                    0 => self.g_in = db_to_gain(dbs[i]),
                    1..=3 => eq_dirty = true,
                    4 => self.g_out = db_to_gain(dbs[i]),
                    5 => self.ceiling = db_to_gain(dbs[i]),
                    _ => unreachable!(),
                }
            }
        }
        let shape = [self.cur.low_hz, self.cur.mid_hz, self.cur.mid_q, self.cur.high_hz];
        // 0.2 % steps: well under a semitone, and a sweep still rebuilds smoothly.
        if shape.iter().zip(self.last_shape).any(|(v, last)| !last.is_finite() || (v / last - 1.0).abs() > 0.002) {
            self.last_shape = shape;
            eq_dirty = true;
        }
        if eq_dirty {
            self.eq = eq_filters(&self.cur, self.sample_rate);
        }
        let mut bands_dirty = false;
        for (i, band) in self.cur.bands.iter().enumerate() {
            if !self.last_bands[i].is_finite() || (band - self.last_bands[i]).abs() > 0.02 {
                self.last_bands[i] = *band;
                bands_dirty = true;
            }
        }
        if bands_dirty {
            self.band_eq = band_filters(&self.cur.bands, self.sample_rate);
        }
    }

    /// Two cascaded Butterworth biquads: a 4th-order Linkwitz-Riley high-pass at 120 Hz.
    #[inline]
    fn side_highpass(&mut self, x: f32) -> f32 {
        let (b, a) = (self.side_hp_b, self.side_hp_a);
        let mut y = x;
        for z in &mut self.side_hp_z {
            let out = b[0] * y + z[0];
            z[0] = b[1] * y - a[1] * out + z[1];
            z[1] = b[2] * y - a[2] * out;
            y = out;
        }
        y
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
        // 1. Smooth every parameter towards its target. In steady state the values sit on the
        //    target, so the whole block is skipped until something moves.
        if !self.settled {
            let t = self.target;
            let c = &mut self.cur;
            let before = *c;
            c.input_db += self.a_smooth * (t.input_db - c.input_db);
            c.low_db += self.a_smooth * (t.low_db - c.low_db);
            c.mid_db += self.a_smooth * (t.mid_db - c.mid_db);
            c.high_db += self.a_smooth * (t.high_db - c.high_db);
            c.low_hz += self.a_smooth * (t.low_hz - c.low_hz);
            c.mid_hz += self.a_smooth * (t.mid_hz - c.mid_hz);
            c.mid_q += self.a_smooth * (t.mid_q - c.mid_q);
            c.high_hz += self.a_smooth * (t.high_hz - c.high_hz);
            c.output_db += self.a_smooth * (t.output_db - c.output_db);
            c.ceiling_db += self.a_smooth * (t.ceiling_db - c.ceiling_db);
            c.glue += self.a_slow * (t.glue - c.glue);
            c.width += self.a_slow * (t.width - c.width);
            c.clip += self.a_slow * (t.clip - c.clip);
            c.mb_amount += self.a_slow * (t.mb_amount - c.mb_amount);
            c.dyn_tone += self.a_slow * (t.dyn_tone - c.dyn_tone);
            // The tone-target bands move every analysis step, so smooth them like the knobs.
            for (band, target_band) in c.bands.iter_mut().zip(t.bands) {
                *band += self.a_smooth * (target_band - *band);
            }
            let near = (t.input_db - c.input_db).abs() < SETTLE_DB
                && (t.low_db - c.low_db).abs() < SETTLE_DB
                && (t.mid_db - c.mid_db).abs() < SETTLE_DB
                && (t.high_db - c.high_db).abs() < SETTLE_DB
                && (t.low_hz - c.low_hz).abs() < SETTLE_DB
                && (t.mid_hz - c.mid_hz).abs() < SETTLE_DB
                && (t.mid_q - c.mid_q).abs() < SETTLE_DB
                && (t.high_hz - c.high_hz).abs() < SETTLE_DB
                && (t.output_db - c.output_db).abs() < SETTLE_DB
                && (t.ceiling_db - c.ceiling_db).abs() < SETTLE_DB
                && (t.glue - c.glue).abs() < SETTLE_DB
                && (t.width - c.width).abs() < SETTLE_DB
                && (t.clip - c.clip).abs() < SETTLE_DB
                && (t.mb_amount - c.mb_amount).abs() < SETTLE_DB
                && (t.dyn_tone - c.dyn_tone).abs() < SETTLE_DB
                && c.bands.iter().zip(t.bands).all(|(a, b)| (b - a).abs() < SETTLE_DB);
            // The f32 one-pole stops moving short of the target once each step rounds to zero
            // (1.7e-4 dB short of +3 dB, 1.4 Hz short of 20 kHz), so a sample where nothing moved
            // has settled too.
            if near || *c == before {
                *c = t;
                self.settled = true;
            }
            self.refresh_gains();
        }

        // 2. Input gain and EQ always run, so the filter state stays warm when the wire is
        //    selected and re-engaging does not click.
        let (eq_l, eq_r) = self.eq_process(l, r);
        // Wait for the limiter to release first, or dropping to the wire steps the gain up.
        // 0.999, not 1.0: the f32 one-pole release stalls just short of unity.
        let unity = !self.always_limit
            && self.target.is_unity()
            && self.cur.is_unity()
            && self.lim_gain > 0.999;
        // The wire skips the color stages, so they restart cold instead of resuming mid-state.
        if unity && !self.was_unity {
            self.multiband.reset();
            self.dyn_tone.reset();
        }
        self.was_unity = unity;
        let (out_l, out_r) = if unity {
            (l, r)
        } else {
            self.color(eq_l, eq_r)
        };
        // Soft clipper. It runs on every path, so the reported latency never changes; at clip 0
        // it is an exact delay. The threshold walks from 3 dB over the ceiling down to it.
        let clip = self.cur.clip;
        let threshold = (clip > 1e-4).then(|| self.ceiling * db_to_gain(3.0 * (1.0 - clip)));
        let (out_l, out_r) = self.clipper.process(out_l, out_r, threshold);

        // 6. True-peak lookahead limiter. The detector also runs at unity, so re-engaging finds
        //    the delay line already measured.
        let gain = self.limiter_envelope(out_l, out_r);
        let delayed_l = self.delay_l[self.delay_idx];
        let delayed_r = self.delay_r[self.delay_idx];
        self.delay_l[self.delay_idx] = out_l;
        self.delay_r[self.delay_idx] = out_r;
        let delayed_tp = std::mem::replace(&mut self.tp_delay[self.delay_idx], self.tp_last);
        self.delay_idx = (self.delay_idx + 1) % LOOKAHEAD_SAMPLES;
        if unity {
            self.tp_out = delayed_tp;
            self.lim_gain = 1.0;
            return (delayed_l, delayed_r);
        }
        self.lim_gain = gain;
        self.tp_out = (delayed_tp * gain).min(self.ceiling);

        let (ul, ur) = (delayed_l * gain, delayed_r * gain);
        if ul.abs().max(ur.abs()) > self.ceiling {
            self.clamps += 1;
        }
        let mut ol = ul.clamp(-self.ceiling, self.ceiling);
        let mut or = ur.clamp(-self.ceiling, self.ceiling);
        if !ol.is_finite() {
            ol = 0.0;
        }
        if !or.is_finite() {
            or = 0.0;
        }
        (ol, or)
    }

    /// Steps 1-2: input gain, the manual three-band biquads, then the ten tone-target bells.
    #[inline]
    fn eq_process(&mut self, l: f32, r: f32) -> (f32, f32) {
        let (mut l, mut r) = (l * self.g_in, r * self.g_in);
        for band in 0..3 {
            let filter = self.eq[band];
            l = filter.process(&mut self.eq_z[band][0], l);
            r = filter.process(&mut self.eq_z[band][1], r);
        }
        for band in 0..N_BANDS {
            let filter = self.band_eq[band];
            l = filter.process(&mut self.band_z[band][0], l);
            r = filter.process(&mut self.band_z[band][1], r);
        }
        (l, r)
    }

    /// Steps 3-5: dynamic tone bands, multiband and glue compressor, width and output gain.
    #[inline]
    fn color(&mut self, eq_l: f32, eq_r: f32) -> (f32, f32) {
        // 3. Dynamic tone bands, then the multiband: both exact pass-throughs at amount 0.
        let (eq_l, eq_r) = self.dyn_tone.process(eq_l, eq_r, self.cur.dyn_tone);
        let (mut out_l, mut out_r) = self.multiband.process(eq_l, eq_r, self.cur.mb_amount);

        // 4. Glue compressor: 100 Hz sidechain, stereo-linked 10 ms RMS, soft knee, threshold
        // relative to the 3 s mean level so `glue` acts the same at any input level, makeup from
        // the measured average gain reduction.
        let [xl, yl, xr, yr] = self.sc;
        let (hl, hr) = (self.a_hp * (yl + out_l - xl), self.a_hp * (yr + out_r - xr));
        self.sc = [out_l, hl, out_r, hr];
        let power = 0.5 * (hl * hl + hr * hr);
        self.rms_sq = flush(self.rms_sq + self.a_rms * (power - self.rms_sq));
        if self.lvl_sq == 0.0 {
            self.lvl_sq = power;
        }
        self.lvl_sq = flush(self.lvl_sq + self.a_lvl * (power - self.lvl_sq));
        let glue = self.cur.glue;
        let gr_db = if glue < 1e-4 || self.rms_sq < 1e-12 {
            0.0
        } else {
            let over = 10.0 * (self.rms_sq / self.lvl_sq).log10() + 1.0 + 6.0 * glue;
            let slope = 1.0 / (1.5 + 3.5 * glue) - 1.0;
            if 2.0 * over < -GLUE_KNEE_DB {
                0.0
            } else if 2.0 * over <= GLUE_KNEE_DB {
                slope * (over + 0.5 * GLUE_KNEE_DB).powi(2) / (2.0 * GLUE_KNEE_DB)
            } else {
                slope * over
            }
        };
        let gr_target = db_to_gain(gr_db);
        let a = if gr_target < self.gr {
            self.a_env_attack
        } else {
            self.a_env_release
        };
        self.gr = flush(self.gr + a * (gr_target - self.gr));
        self.gr_db_avg = flush(self.gr_db_avg + self.a_mk * (gr_db - self.gr_db_avg));
        let comp_gain = self.gr * db_to_gain(-GLUE_MAKEUP * self.gr_db_avg);
        out_l *= comp_gain;
        out_r *= comp_gain;

        // 5. Mid/side width. Above unity the low side (below 120 Hz) is faded towards mono as
        // the widening grows, so the bass does not spread. A negative correlation estimate also
        // backs the widening off towards unity; at or below unity the old law holds.
        self.corr_l = flush(self.corr_l + self.a_corr * (out_l * out_l - self.corr_l));
        self.corr_r = flush(self.corr_r + self.a_corr * (out_r * out_r - self.corr_r));
        self.corr_lr = flush(self.corr_lr + self.a_corr * (out_l * out_r - self.corr_lr));
        let corr = (self.corr_lr / (self.corr_l * self.corr_r).max(1e-12).sqrt()).clamp(-1.0, 1.0);
        let mid = 0.5 * (out_l + out_r);
        let side_raw = 0.5 * (out_l - out_r);
        let high_side = self.side_highpass(side_raw);
        let low_side = side_raw - high_side;
        let width = self.cur.width;
        let width = if width > 1.0 && corr < 0.0 {
            1.0 + (width - 1.0) * (1.0 + corr)
        } else {
            width
        };
        let side = if width <= 1.0 {
            side_raw * width
        } else {
            low_side * (2.0 - width).clamp(0.0, 1.0) + high_side * width
        };
        ((mid + side) * self.g_out, (mid - side) * self.g_out)
    }

    /// Gain for the sample leaving the delay line now, from the sample entering it.
    #[inline]
    fn limiter_envelope(&mut self, l: f32, r: f32) -> f32 {
        let candidate = self.true_peak_candidate(l, r);
        self.tp_last = candidate;
        // Trigger at the same level the gain aims for: a peak between ceiling * margin and
        // ceiling / margin would otherwise pass untouched and reach the clamp.
        let req = if candidate > self.ceiling * LIM_MARGIN {
            self.ceiling * LIM_MARGIN / candidate
        } else {
            1.0
        };
        // Fast stage: instant down, hold, then release. Slow stage: rides sustained reduction so
        // the fast stage cannot pump between bass half-cycles. Both only release upwards, so their
        // minimum never exceeds `req`.
        // A peak within 0.1 dB of the held gain re-arms the hold, so repeating peaks do not
        // release between them.
        if req < 1.0 && req <= self.lim_fast * 1.0116 {
            (self.lim_fast, self.lim_hold) = (self.lim_fast.min(req), self.hold_len);
        } else if self.lim_hold > 0 {
            self.lim_hold -= 1;
        } else {
            self.lim_fast += self.a_lim_fast * (req - self.lim_fast);
        }
        let a = if req < self.lim_slow {
            self.a_slow_attack
        } else {
            self.a_slow_release
        };
        self.lim_slow += a * (req - self.lim_slow);
        let g = self.lim_fast.min(self.lim_slow);

        // Sliding minimum, then a moving average: the gain ramps down over the lookahead and is
        // fully down when the peak arrives.
        let held = self.min.push(g);
        self.avg_sum += held as f64 - self.avg_ring[self.avg_idx] as f64;
        self.avg_ring[self.avg_idx] = held;
        self.avg_idx = (self.avg_idx + 1) % AVG_W;
        // f64 keeps the add/subtract running sum exact for f32 gains; LIM_MARGIN covers rounding.
        (self.avg_sum / AVG_W as f64) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engaged(chain: &mut MasteringChain, p: ChainParams) {
        chain.set_target(p);
        chain.reset();
    }

    fn input(i: usize) -> (f32, f32) {
        (
            (i as f32 * 0.031).sin() * 0.7,
            (i as f32 * 0.017).cos() * 0.4,
        )
    }

    /// Every stage engaged at each host rate: output stays finite, under the ceiling, and silence
    /// after loud input decays far below audibility. `cargo test` runs without FTZ, so the tail may
    /// be subnormal here; the plugin flushes its output (`flush_subnormal`) and the wrapper sets FTZ.
    #[test]
    fn engaged_chain_is_finite_limited_and_goes_silent_at_every_rate() {
        for sr in [44_100.0f32, 48_000.0, 96_000.0, 192_000.0] {
            let mut c = MasteringChain::new(sr);
            let p = ChainParams {
                input_db: 12.0,
                low_db: 6.0,
                mid_db: -6.0,
                high_db: 6.0,
                bands: [3.0, -3.0, 3.0, -3.0, 3.0, -3.0, 3.0, -3.0, 3.0, -3.0],
                glue: 0.8,
                width: 1.8,
                clip: 1.0,
                mb_amount: 1.0,
                dyn_tone: 1.0,
                ..ChainParams::default()
            };
            engaged(&mut c, p);
            let ceiling = 10f32.powf(p.ceiling_db / 20.0);
            let n = sr as usize;
            for i in 0..n {
                let (l, r) = input(i);
                let (ol, or) = c.process(l, r);
                assert!(ol.is_finite() && or.is_finite(), "{sr} Hz sample {i}");
                // 0.5 dB of slack: the true-peak detector is a 4x estimate, not a certification.
                assert!(ol.abs().max(or.abs()) <= ceiling * 1.06, "{sr} Hz sample {i}: {ol} {or}");
            }
            let mut last = (1.0f32, 1.0f32);
            for _ in 0..n * 3 {
                last = c.process(0.0, 0.0);
                assert!(last.0.is_finite() && last.1.is_finite(), "{sr} Hz tail");
            }
            assert!(last.0.abs().max(last.1.abs()) < 1e-20, "{sr} Hz tail still {last:?}");
        }
    }

    /// The wire carries the same latency as the processed path, so the reported latency holds.
    #[test]
    fn unity_is_bit_exact_after_the_lookahead() {
        let mut c = MasteringChain::new(48_000.0);
        for i in 0..2048 {
            let (l, r) = input(i);
            let (ol, or) = c.process(l, r);
            let want = if i < LATENCY_SAMPLES {
                (0.0, 0.0)
            } else {
                input(i - LATENCY_SAMPLES)
            };
            assert_eq!((ol, or), want, "sample {i}");
        }
    }

    /// Engaging mid-signal neither repeats nor skips audio: no step bigger than the signal's own.
    #[test]
    fn engaging_from_unity_does_not_jump() {
        let mut c = MasteringChain::new(48_000.0);
        let mut prev = 0.0f32;
        for i in 0..4096 {
            if i == 2000 {
                c.set_always_limit(true);
            }
            let s = 0.5 * (TAU * 100.0 * i as f32 / 48_000.0).sin();
            let (l, _) = c.process(s, s);
            if i > LATENCY_SAMPLES + 1 {
                assert!((l - prev).abs() < 0.01, "step {i}: {prev} -> {l}");
            }
            prev = l;
        }
    }

    /// With the assistant on, a hot signal is limited from the first sample, not after the first
    /// suggestion.
    #[test]
    fn always_limit_holds_the_ceiling_at_unity() {
        let mut c = MasteringChain::new(48_000.0);
        c.set_always_limit(true);
        let ceiling = db_to_gain(-1.0);
        for i in 0..4096 {
            let s = 1.0 * (TAU * 1000.0 * i as f32 / 48_000.0).sin();
            let (l, _) = c.process(s, s);
            assert!(l.abs() <= ceiling, "{l}");
        }
        assert_eq!(c.clamp_count(), 0);
    }

    #[test]
    fn hot_signal_stays_under_the_ceiling() {
        for clip in [0.0, 1.0] {
            hot_signal_case(clip);
        }
    }

    fn hot_signal_case(clip: f32) {
        let mut c = MasteringChain::new(48_000.0);
        engaged(
            &mut c,
            ChainParams {
                input_db: 6.0,
                ceiling_db: -1.0,
                clip,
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
        assert_eq!(
            c.clamp_count(),
            0,
            "the envelope, not the clamp, holds the ceiling"
        );
    }

    /// At fs/4 with a 22.5-degree phase offset the sample peaks are 0.9239 but the continuous
    /// waveform reaches 1.0 a quarter of a sample later; at 45 degrees the samples read 0.7071
    /// and the peak sits halfway between them. A sample-peak-only limiter would let both through
    /// a 0.949 ceiling.
    #[test]
    fn interpolated_peak_detector_sees_inter_sample_overshoot() {
        for phase in [PI / 8.0, PI / 4.0] {
            isp_case(phase);
        }
    }

    fn isp_case(phase: f32) {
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
        let mut sample_peak = 0.0f32;
        let mut isp_peak = 0.0f32;
        let mut output_peak = 0.0f32;
        for i in 0..8192 {
            let s = (TAU * 12_000.0 * i as f32 / 48_000.0 + phase).sin();
            let (l, _) = c.process(s, s);
            if i > 4096 {
                sample_peak = sample_peak.max(s.abs());
                isp_peak = isp_peak.max(c.input_true_peak());
                output_peak = output_peak.max(l.abs());
            }
        }
        assert!(sample_peak < 0.94, "sample peak {sample_peak}");
        assert!(
            isp_peak > 0.97,
            "ISP {isp_peak} vs sample peak {sample_peak}"
        );
        assert!(c.limiter_gain() < 0.999, "gain {}", c.limiter_gain());
        assert!(output_peak <= ceiling + 1e-5, "{output_peak} > {ceiling}");
        assert_eq!(c.clamp_count(), 0);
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
        // The slow stage releases with a 250 ms time constant.
        for i in 0..96_000 {
            c.process(0.01 * (TAU * 440.0 * i as f32 / 48_000.0).sin(), 0.0);
        }
        assert!(c.limiter_gain() > 0.99, "gain {}", c.limiter_gain());
    }

    /// Harmonic distortion of a sine limited by 6 dB, measured over 1 s after 1 s of settling.
    fn limited_sine_thd(freq: f32) -> f32 {
        limited_sine(freq, 0.0).0
    }

    /// THD and mean limiter gain reduction (dB) of a sine 6 dB over the ceiling, with `clip`.
    fn limited_sine(freq: f32, clip: f32) -> (f32, f32) {
        let mut c = MasteringChain::new(48_000.0);
        c.set_always_limit(true);
        engaged(&mut c, ChainParams { clip, ..ChainParams::default() });
        let mut gr_db = 0.0f64;
        let ceiling = db_to_gain(-1.0);
        let n = 48_000usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..2 * n {
            let s = 2.0 * ceiling * (TAU * freq * i as f32 / 48_000.0).sin();
            let (l, _) = c.process(s, s);
            if i >= n {
                out.push(l as f64);
                gr_db += 20.0 * (c.limiter_gain() as f64).log10();
            }
        }
        assert_eq!(c.clamp_count(), 0);
        let total = out.iter().map(|v| v * v).sum::<f64>() / n as f64;
        let w = std::f64::consts::TAU * freq as f64 / 48_000.0;
        let (re, im) = out.iter().enumerate().fold((0.0, 0.0), |(re, im), (i, v)| {
            (re + v * (w * i as f64).cos(), im + v * (w * i as f64).sin())
        });
        let fund = 2.0 * (re * re + im * im) / (n * n) as f64;
        (((total - fund).max(0.0) / fund).sqrt() as f32, (gr_db / n as f64) as f32)
    }

    /// The clipper takes peak reduction off the limiter, and pays for it in distortion.
    #[test]
    fn the_clipper_takes_reduction_off_the_limiter() {
        for freq in [100.0, 1000.0] {
            let rows: Vec<(f32, f32, f32)> = [0.0, 0.5, 1.0]
                .into_iter()
                .map(|clip| {
                    let (thd, gr) = limited_sine(freq, clip);
                    println!("{freq} Hz clip {clip}: THD {:.2} %, limiter {gr:.2} dB", 100.0 * thd);
                    (clip, thd, gr)
                })
                .collect();
            assert!(rows[2].2 > rows[0].2 + 3.0, "{freq} Hz: {rows:?}");
            assert!(rows.windows(2).all(|w| w[1].2 >= w[0].2 - 0.05), "{freq} Hz: {rows:?}");
        }
    }

    /// The previous limiter (peak decay plus one 50 ms release) measured 0.56 % at 50 Hz and
    /// 0.18 % at 100 Hz.
    #[test]
    fn bass_under_6_db_of_limiting_distorts_less_than_before() {
        for (freq, before) in [(50.0, 0.0056), (100.0, 0.0018)] {
            let thd = limited_sine_thd(freq);
            assert!(thd < before * 0.5, "{freq} Hz: THD {:.3} %", 100.0 * thd);
        }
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

    /// Phase E: the same `glue` takes the same gain off a pulsing signal at -30 and -10 dB.
    #[test]
    fn glue_acts_the_same_at_any_input_level() {
        let net_db = |amp: f32| {
            let mut c = MasteringChain::new(48_000.0);
            engaged(
                &mut c,
                ChainParams {
                    glue: 0.7,
                    ceiling_db: 0.0,
                    ..ChainParams::default()
                },
            );
            let (mut i2, mut o2) = (0.0f64, 0.0f64);
            for i in 0..(48_000 * 12) {
                let t = i as f32 / 48_000.0;
                let s = amp * (0.55 + 0.45 * (TAU * 2.0 * t).sin()) * (TAU * 220.0 * t).sin();
                let (l, _) = c.process(s, s);
                if i >= 48_000 * 6 {
                    (i2, o2) = (i2 + (s * s) as f64, o2 + (l * l) as f64);
                }
            }
            10.0 * (o2 / i2).log10()
        };
        let (quiet, loud) = (net_db(0.03), net_db(0.3));
        assert!(
            (quiet - loud).abs() < 1.0,
            "quiet {quiet:.2} dB, loud {loud:.2} dB"
        );
        assert!(loud < -0.3, "it still compresses: {loud:.2} dB");
    }

    /// The meter reads what leaves the limiter: it stays under the ceiling while the input
    /// estimate is above it.
    #[test]
    fn true_peak_meter_reads_the_output() {
        let mut c = MasteringChain::new(48_000.0);
        engaged(
            &mut c,
            ChainParams {
                input_db: 12.0,
                ceiling_db: -3.0,
                ..ChainParams::default()
            },
        );
        let (mut tp_in, mut tp_out) = (0.0f32, 0.0f32);
        for i in 0..16_384 {
            let s = 0.5 * (TAU * 997.0 * i as f32 / 48_000.0).sin();
            c.process(s, s);
            if i > 8192 {
                tp_in = tp_in.max(c.input_true_peak());
                tp_out = tp_out.max(c.true_peak());
            }
        }
        assert!(tp_in > 1.5, "input {tp_in}");
        assert!(
            tp_out <= db_to_gain(-3.0) * 1.0001 && tp_out > 0.5,
            "output {tp_out}"
        );
    }

    /// Returning to unity while limiting must not jump straight to the unlimited wire.
    #[test]
    fn returning_to_unity_waits_for_the_limiter_to_release() {
        let mut c = MasteringChain::new(48_000.0);
        engaged(&mut c, ChainParams { low_db: 0.5, ..ChainParams::default() });
        let mut prev = 0.0f32;
        for i in 0..48_000 {
            if i == 8_000 {
                c.set_target(ChainParams::default());
            }
            let s = 1.5 * (TAU * 100.0 * i as f32 / 48_000.0).sin();
            let (l, _) = c.process(s, s);
            if i > LATENCY_SAMPLES + 1 {
                assert!((l - prev).abs() < 0.05, "step {i}: {prev} -> {l}");
            }
            prev = l;
        }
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
    fn widening_keeps_the_bass_mono_but_spreads_the_treble() {
        let peak_at = |freq: f32| {
            let mut c = MasteringChain::new(48_000.0);
            engaged(
                &mut c,
                ChainParams {
                    width: 2.0,
                    ceiling_db: 0.0,
                    ..ChainParams::default()
                },
            );
            let mut peak = 0.0f32;
            for i in 0..24_000 {
                let s = (TAU * freq * i as f32 / 48_000.0).sin();
                let (l, _) = c.process(0.1 * s + 0.02 * s, 0.1 * s - 0.02 * s);
                if i > 12_000 {
                    peak = peak.max(l.abs());
                }
            }
            peak
        };
        let bass = peak_at(60.0);
        let treble = peak_at(6_000.0);
        assert!(bass < 0.11, "60 Hz side leaked through the widener: {bass}");
        assert!(treble > 0.13, "6 kHz side was not widened: {treble}");
    }

    #[test]
    fn negative_correlation_backs_the_widening_off() {
        let mut c = MasteringChain::new(48_000.0);
        engaged(
            &mut c,
            ChainParams {
                width: 2.0,
                ceiling_db: 0.0,
                ..ChainParams::default()
            },
        );
        let mut peak = 0.0f32;
        for i in 0..96_000 {
            let s = 0.1 * (TAU * 6_000.0 * i as f32 / 48_000.0).sin();
            let (l, _) = c.process(s, -s);
            if i > 48_000 {
                peak = peak.max(l.abs());
            }
        }
        assert!(peak < 0.12, "anti-correlated side was still widened: {peak}");
    }

    /// A moved control must settle again, or the chain smooths on every sample forever. Large
    /// values (+3 dB, 20 kHz) stall short of an absolute tolerance in f32.
    #[test]
    fn moved_controls_settle_at_every_rate() {
        for sr in [48_000.0, 192_000.0] {
            let mut c = MasteringChain::new(sr);
            for high_hz in [20_000.0, EQ_HIGH_HZ] {
                c.set_target(ChainParams { high_db: 3.0, high_hz, glue: 0.7, ..ChainParams::default() });
                for _ in 0..sr as usize * 2 {
                    c.process(0.1, 0.1);
                }
                assert!(c.settled, "{sr} Hz, {high_hz}: still smoothing at {:?}", c.cur);
                assert_eq!(c.cur, c.target);
            }
        }
    }

    #[test]
    fn eq_response_matches_the_biquad_shelves_and_bell() {
        let sr = 48_000.0;
        let eq = |low_db, mid_db, high_db| ChainParams { low_db, mid_db, high_db, ..ChainParams::default() };
        assert!(eq_response_db(1_000.0, &eq(0.0, 0.0, 0.0), sr).abs() < 1e-3);
        assert!((eq_response_db(20.0, &eq(6.0, 0.0, 0.0), sr) - 6.0).abs() < 0.5);
        assert!(eq_response_db(10_000.0, &eq(6.0, 0.0, 0.0), sr).abs() < 0.5);
        assert!((eq_response_db(900.0, &eq(0.0, 6.0, 0.0), sr) - 6.0).abs() < 0.5);
        assert!(eq_response_db(20.0, &eq(0.0, 6.0, 0.0), sr).abs() < 1.0);
        assert!((eq_response_db(15_000.0, &eq(0.0, 0.0, 6.0), sr) - 6.0).abs() < 0.5);
        assert!(eq_response_db(20.0, &eq(0.0, 0.0, 6.0), sr).abs() < 0.5);

        // Moving the bell moves the peak; a higher Q narrows it.
        let moved = ChainParams { mid_db: 6.0, mid_hz: 3_000.0, ..ChainParams::default() };
        assert!((eq_response_db(3_000.0, &moved, sr) - 6.0).abs() < 0.05);
        assert!(eq_response_db(900.0, &moved, sr) < 3.0);
        let narrow = ChainParams { mid_q: 4.0, ..moved };
        assert!(eq_response_db(2_000.0, &narrow, sr) < eq_response_db(2_000.0, &moved, sr) - 1.0);
        // Shelf corners follow their frequency.
        let low = ChainParams { low_db: 6.0, low_hz: 60.0, ..ChainParams::default() };
        assert!(eq_response_db(300.0, &low, sr) < 0.5 && eq_response_db(20.0, &low, sr) > 4.0);
    }

    #[test]
    fn eq_biquads_deliver_the_reported_gain() {
        let measure = |freq: f32, low: f32, mid: f32, high: f32, mid_hz: f32| {
            let mut c = MasteringChain::new(48_000.0);
            engaged(
                &mut c,
                ChainParams {
                    low_db: low,
                    mid_db: mid,
                    high_db: high,
                    mid_hz,
                    ceiling_db: 0.0,
                    ..ChainParams::default()
                },
            );
            let mut peak = 0.0f32;
            for i in 0..24_000 {
                let s = 0.1 * (TAU * freq * i as f32 / 48_000.0).sin();
                let (l, _) = c.process(s, s);
                if i > 12_000 {
                    peak = peak.max(l.abs());
                }
            }
            20.0 * (peak / 0.1).log10()
        };
        // The last row moves the bell, so the chain must build its filter at the new centre.
        for (freq, low, mid, high, mid_hz) in [
            (60.0, 6.0, 0.0, 0.0, EQ_MID_HZ),
            (900.0, 0.0, 6.0, 0.0, EQ_MID_HZ),
            (8_000.0, 0.0, 0.0, 6.0, EQ_MID_HZ),
            (2_500.0, 0.0, 6.0, 0.0, 2_500.0),
        ] {
            let measured = measure(freq, low, mid, high, mid_hz);
            let p = ChainParams { low_db: low, mid_db: mid, high_db: high, mid_hz, ..ChainParams::default() };
            let expected = eq_response_db(freq, &p, 48_000.0);
            assert!(
                (measured - expected).abs() < 0.5,
                "{freq} Hz: measured {measured:.2} dB, response {expected:.2} dB"
            );
        }
    }

    /// The deque must return the same minimum as a full scan over the last `MIN_W` values,
    /// including across wraps and with repeated equal values.
    #[test]
    fn sliding_min_matches_a_full_scan() {
        let mut min = SlidingMin::new();
        let mut history: Vec<f32> = Vec::new();
        let mut rng = 0x2545_f491u32;
        for i in 0..10_000 {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            // Coarse values so equal neighbours happen often.
            let v = ((rng >> 24) % 7) as f32 * 0.1;
            history.push(v);
            let got = min.push(v);
            let start = history.len().saturating_sub(MIN_W);
            let want = history[start..].iter().fold(1.0f32, |m, &x| m.min(x));
            assert_eq!(got, want, "sample {i}");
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
            if i > LATENCY_SAMPLES + 1 {
                assert!((l - prev).abs() < 0.02, "step {i}: {} -> {l}", prev);
            }
            prev = l;
        }
        assert!((c.current().input_db - 12.0).abs() < 0.1);
    }

    /// Coming back from the unity wire must hand back cold stages, not their old state.
    #[test]
    fn the_wire_hands_back_cold_stages() {
        let mut c = MasteringChain::new(48_000.0);
        let tone = |i: usize| 0.4 * (TAU * 7_500.0 * i as f32 / 48_000.0).sin();
        let on = ChainParams { mb_amount: 1.0, dyn_tone: 1.0, ..ChainParams::default() };
        c.set_target(on);
        let mut i = 0;
        for _ in 0..24_000 {
            c.process(tone(i), tone(i));
            i += 1;
        }
        c.set_target(ChainParams::default());
        while !(c.current().is_unity() && c.limiter_gain() > 0.999) {
            assert!(i < 48_000 * 5, "never reached the wire");
            c.process(tone(i), tone(i));
            i += 1;
        }
        for _ in 0..96_000 {
            c.process(0.0, 0.0);
        }
        assert_eq!(c.dyn_tone_cuts_db(), [0.0; 3]);
        assert_eq!(c.multiband_gains_db(), [0.0; 3]);
        c.set_target(on);
        for k in 0..480 {
            let (l, r) = c.process(0.0, 0.0);
            assert!(l.abs() < 1e-6 && r.abs() < 1e-6, "sample {k}: {l} {r}");
        }
    }
}
