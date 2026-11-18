//! Loudness match for A/B listening: the dry input and the processed signal are measured with the
//! same short-term meter, and whichever is louder is attenuated, so switching between them
//! compares tone and not level. It never boosts: a boost after the limiter would break the
//! ceiling. While it is on, the dry path is therefore no longer a pure wire.

use crate::analysis::LoudnessMeter;

/// Below this short-term level a signal counts as silence and the last trim is held, so the
/// level does not pump in the gaps between tracks.
const GATE_LUFS: f32 = -60.0;
const MAX_TRIM_DB: f32 = 24.0;
const RETARGET_SECONDS: f32 = 0.02;
const SMOOTH_SECONDS: f32 = 0.05;

pub struct GainMatch {
    dry: LoudnessMeter,
    wet: LoudnessMeter,
    interval: usize,
    countdown: usize,
    /// Trims in dB, both <= 0 and at most one non-zero.
    trim_dry_db: f32,
    trim_wet_db: f32,
    target_dry: f32,
    target_wet: f32,
    gain_dry: f32,
    gain_wet: f32,
    coeff: f32,
}

fn approach(gain: &mut f32, target: f32, coeff: f32) {
    *gain += coeff * (target - *gain);
    // An f32 one-pole stalls just short of its target; snap so unity stays exactly unity.
    if (target - *gain).abs() < 1e-4 {
        *gain = target;
    }
}

impl GainMatch {
    pub fn new(sample_rate: f32) -> Self {
        let mut this = Self {
            dry: LoudnessMeter::new(sample_rate),
            wet: LoudnessMeter::new(sample_rate),
            interval: 1,
            countdown: 0,
            trim_dry_db: 0.0,
            trim_wet_db: 0.0,
            target_dry: 1.0,
            target_wet: 1.0,
            gain_dry: 1.0,
            gain_wet: 1.0,
            coeff: 0.0,
        };
        this.prepare(sample_rate);
        this
    }

    /// Called from `initialize()`. No allocation.
    pub fn prepare(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(1.0);
        self.dry.prepare(sr);
        self.wet.prepare(sr);
        self.interval = ((sr * RETARGET_SECONDS) as usize).max(1);
        self.coeff = 1.0 - (-1.0 / (SMOOTH_SECONDS * sr)).exp();
        self.reset();
    }

    pub fn reset(&mut self) {
        self.dry.reset();
        self.wet.reset();
        self.countdown = 0;
        self.trim_dry_db = 0.0;
        self.trim_wet_db = 0.0;
        self.target_dry = 1.0;
        self.target_wet = 1.0;
        self.gain_dry = 1.0;
        self.gain_wet = 1.0;
    }

    /// Feed one sample of the dry input and of the processed signal (before any trim or bypass
    /// mix). Returns the gains to apply to the dry and the processed signal. The meters always
    /// run, so switching `enabled` on takes effect at once.
    #[inline]
    pub fn process(&mut self, dry: (f32, f32), wet: (f32, f32), enabled: bool) -> (f32, f32) {
        self.dry.process_sample(dry.0, dry.1);
        self.wet.process_sample(wet.0, wet.1);
        if self.countdown == 0 {
            self.countdown = self.interval;
            self.retarget(enabled);
        }
        self.countdown -= 1;
        approach(&mut self.gain_dry, self.target_dry, self.coeff);
        approach(&mut self.gain_wet, self.target_wet, self.coeff);
        (self.gain_dry, self.gain_wet)
    }

    fn retarget(&mut self, enabled: bool) {
        let (dry_db, wet_db) = (self.dry.loudness_db(), self.wet.loudness_db());
        if !enabled {
            self.trim_dry_db = 0.0;
            self.trim_wet_db = 0.0;
        } else if dry_db > GATE_LUFS && wet_db > GATE_LUFS {
            let diff = wet_db - dry_db;
            self.trim_dry_db = diff.clamp(-MAX_TRIM_DB, 0.0);
            self.trim_wet_db = (-diff).clamp(-MAX_TRIM_DB, 0.0);
        }
        self.target_dry = 10f32.powf(self.trim_dry_db / 20.0);
        self.target_wet = 10f32.powf(self.trim_wet_db / 20.0);
    }

    /// Short-term loudness of the dry input.
    pub fn dry_db(&self) -> f32 {
        self.dry.loudness_db()
    }

    /// Short-term loudness of the processed signal, before the trim.
    pub fn wet_db(&self) -> f32 {
        self.wet.loudness_db()
    }

    /// Current trims `(dry, wet)` in dB, both <= 0.
    pub fn trims_db(&self) -> (f32, f32) {
        (self.trim_dry_db, self.trim_wet_db)
    }
}

/// Most the target loop may add or remove, in dB.
const MAX_TARGET_TRIM_DB: f32 = 12.0;
/// Fraction of the loudness error corrected per step. With 200 ms steps this is a time constant of
/// about 4 s: slow enough to follow the song's level, not its phrases.
const TARGET_RATE: f32 = 0.05;
/// Stop raising the level once the limiter is already taking this much off.
pub const MAX_LIMITING_DB: f32 = 4.0;

/// One step of the closed loop that trims the gain into the limiter until the processed signal's
/// short-term loudness meets `target_lufs`. Call it once per analysis interval with the
/// short-term loudness of the input and of the processed signal and the limiter's current gain
/// reduction (dB, <= 0). Returns the new trim and whether the target is out of reach: more level
/// would only mean more limiting, or the trim is at its limit. Silence holds the trim.
pub fn target_trim_step(
    trim_db: f32,
    target_lufs: f32,
    in_lufs: f32,
    out_lufs: f32,
    limiter_db: f32,
) -> (f32, bool) {
    if in_lufs < GATE_LUFS || out_lufs < GATE_LUFS {
        return (trim_db, false);
    }
    let error = target_lufs - out_lufs;
    if error > 0.0 && limiter_db < -MAX_LIMITING_DB {
        return (trim_db, true);
    }
    let raw = trim_db + TARGET_RATE * error;
    (
        raw.clamp(-MAX_TARGET_TRIM_DB, MAX_TARGET_TRIM_DB),
        raw > MAX_TARGET_TRIM_DB,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chain::{ChainParams, MasteringChain};

    const SR: f32 = 48_000.0;
    const CEILING: f32 = 0.891_251; // -1 dBFS

    /// Seeded, roughly pink noise (Voss-McCartney rows), about -20 dBFS RMS.
    struct Pink {
        rows: [f32; 8],
        count: u32,
        seed: u32,
    }

    impl Pink {
        fn new(seed: u32) -> Self {
            Self {
                rows: [0.0; 8],
                count: 0,
                seed,
            }
        }

        fn white(&mut self) -> f32 {
            self.seed = self
                .seed
                .wrapping_mul(1_664_525)
                .wrapping_add(1_013_904_223);
            (self.seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        }

        fn next(&mut self) -> f32 {
            for k in 0..8 {
                if self.count.is_multiple_of(1 << k) {
                    self.rows[k] = self.white();
                }
            }
            self.count = self.count.wrapping_add(1);
            self.rows.iter().sum::<f32>() * 0.12
        }
    }

    struct Run {
        /// Loudness gap, matched wet minus matched dry, over the last 3 s.
        gap_db: f32,
        gains: (f32, f32),
        wet_peak: f32,
    }

    fn run(input_db: f32, seconds: f32) -> Run {
        let mut chain = MasteringChain::new(SR);
        chain.set_target(ChainParams {
            input_db,
            ..ChainParams::default()
        });
        chain.reset();
        let mut gm = GainMatch::new(SR);
        let (mut left, mut right) = (Pink::new(1), Pink::new(2));
        let (mut dry_meter, mut wet_meter) = (LoudnessMeter::new(SR), LoudnessMeter::new(SR));
        let total = (SR * seconds) as usize;
        let (mut gains, mut wet_peak) = ((1.0, 1.0), 0.0f32);
        for i in 0..total {
            let (l, r) = (left.next(), right.next());
            let (wl, wr) = chain.process(l, r);
            gains = gm.process((l, r), (wl, wr), true);
            if i >= total - (SR * 3.0) as usize {
                dry_meter.process_sample(l * gains.0, r * gains.0);
                wet_meter.process_sample(wl * gains.1, wr * gains.1);
                wet_peak = wet_peak.max((wl * gains.1).abs()).max((wr * gains.1).abs());
            }
        }
        Run {
            gap_db: wet_meter.loudness_db() - dry_meter.loudness_db(),
            gains,
            wet_peak,
        }
    }

    #[test]
    fn louder_processing_is_attenuated_to_the_dry_level() {
        let r = run(6.0, 12.0);
        assert!(r.gap_db.abs() < 0.5, "gap {} dB", r.gap_db);
        assert_eq!(r.gains.0, 1.0, "the dry path must stay untouched");
        assert!(r.gains.1 < 0.7, "{:?}", r.gains);
        assert!(r.wet_peak <= CEILING + 1e-5, "{}", r.wet_peak);
    }

    #[test]
    fn quieter_processing_attenuates_the_dry_path_instead() {
        let r = run(-8.0, 12.0);
        assert!(r.gap_db.abs() < 0.5, "gap {} dB", r.gap_db);
        assert_eq!(r.gains.1, 1.0, "never boost the processed signal");
        assert!(r.gains.0 < 0.5, "{:?}", r.gains);
        assert!(r.wet_peak <= CEILING + 1e-5, "{}", r.wet_peak);
    }

    #[test]
    fn disabling_returns_to_exact_unity() {
        let mut chain = MasteringChain::new(SR);
        chain.set_target(ChainParams {
            input_db: 6.0,
            ..ChainParams::default()
        });
        chain.reset();
        let mut gm = GainMatch::new(SR);
        let mut noise = Pink::new(3);
        let mut gains = (1.0, 1.0);
        for i in 0..(SR * 8.0) as usize {
            let s = noise.next();
            let (wl, wr) = chain.process(s, s);
            gains = gm.process((s, s), (wl, wr), i < (SR * 4.0) as usize);
            if i == (SR * 4.0) as usize - 1 {
                assert!(gains.1 < 0.7, "matching never engaged: {gains:?}");
            }
        }
        assert_eq!(gains, (1.0, 1.0));
    }

    #[test]
    fn the_trim_is_held_through_silence() {
        let mut chain = MasteringChain::new(SR);
        chain.set_target(ChainParams {
            input_db: 6.0,
            ..ChainParams::default()
        });
        chain.reset();
        let mut gm = GainMatch::new(SR);
        let mut noise = Pink::new(4);
        let mut loud = (1.0, 1.0);
        for _ in 0..(SR * 8.0) as usize {
            let s = noise.next();
            let (wl, wr) = chain.process(s, s);
            loud = gm.process((s, s), (wl, wr), true);
        }
        // Long enough for both meters to fall below the gate.
        let mut quiet = loud;
        for _ in 0..(SR * 40.0) as usize {
            let (wl, wr) = chain.process(0.0, 0.0);
            quiet = gm.process((0.0, 0.0), (wl, wr), true);
        }
        assert!(gm.dry_db() < GATE_LUFS, "{}", gm.dry_db());
        assert!((quiet.1 - loud.1).abs() < 1e-3, "{loud:?} -> {quiet:?}");
    }

    /// Runs the loop around the real chain (neutral settings plus the trim) on steady pink noise.
    fn settle(target: f32, scale: f32) -> (f32, bool) {
        let mut chain = MasteringChain::new(SR);
        let mut noise = Pink::new(5);
        let (mut dry, mut wet) = (LoudnessMeter::new(SR), LoudnessMeter::new(SR));
        let (mut trim, mut held) = (0.0, false);
        for i in 0..(SR * 40.0) as usize {
            let s = noise.next() * scale;
            dry.process_sample(s, s);
            let (l, r) = chain.process(s, s);
            wet.process_sample(l, r);
            if i % 9_600 == 9_599 {
                let limiter_db = 20.0 * chain.limiter_gain().log10();
                (trim, held) = target_trim_step(
                    trim,
                    target,
                    dry.loudness_db(),
                    wet.loudness_db(),
                    limiter_db,
                );
                chain.set_target(ChainParams {
                    output_db: trim,
                    ..ChainParams::default()
                });
            }
        }
        (wet.loudness_db() - target, held)
    }

    #[test]
    fn the_target_loop_lands_on_the_target_from_both_sides() {
        for (target, scale) in [(-14.0, 1.0), (-20.0, 1.0), (-20.0, 0.3)] {
            let (miss, held) = settle(target, scale);
            assert!(
                miss.abs() < 0.3,
                "target {target}, scale {scale}: miss {miss} dB"
            );
            assert!(!held);
        }
    }

    #[test]
    fn the_target_loop_stops_when_only_limiting_could_reach_it() {
        let (miss, held) = settle(-3.0, 1.0);
        assert!(held, "should report the target as out of reach");
        assert!(miss < -1.0, "{miss}");
    }

    #[test]
    fn the_target_loop_holds_through_silence() {
        assert_eq!(
            target_trim_step(2.5, -14.0, -90.0, -90.0, 0.0),
            (2.5, false)
        );
    }
}
