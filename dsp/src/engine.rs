//! The whole per-sample path: analyzer, tone meter, model, loudness loop, chain and gain match.
//! The plugin and the offline `render` both run this, so a new stage is added in one place.

use crate::diagnose::{MixStats, MixSummary};
use crate::features::N_FEATURES;
use crate::{
    fit_band_gains, target_trim_step, Analyzer, IntegratedMeter, ChainParams, Features, GainMatch, MasteringChain,
    Model, Settings, ToneMeter, ToneProfile, DEFAULT_TARGET_DB, LATENCY_SAMPLES, N_BANDS,
};

pub const ANALYSIS_INTERVAL_MS: f32 = 200.0;
/// The assistant pushes the clipper in while the limiter takes more than this and the output is
/// still under target, so the clipper starts before the loudness loop's 4 dB budget runs out.
const CLIP_ENGAGE_DB: f32 = 3.0;
/// The clipper backs out while the output is on target and the limiter's peak reduction stays
/// under this; the gap to `CLIP_ENGAGE_DB` keeps the two rules from fighting.
const CLIP_RELEASE_DB: f32 = 1.0;
/// Clip moves per analysis interval: in over 4 s, back out over 10 s.
const CLIP_UP: f32 = 0.05;
const CLIP_DOWN: f32 = 0.02;

/// Hold mode learns from this many non-silent analysis intervals: 50 x 200 ms = 10 s.
pub const LEARN_STEPS: usize = 50;
/// The analyzer reports silence as its -40 dB floor.
const LEARN_GATE_DB: f32 = -39.5;
/// A passage this much louder than the one being learned replaces it, so hold learns from the
/// loudest part of the track instead of wherever playback happened to start.
const LEARN_LOUDER_DB: f32 = 6.0;
/// The louder passage has to last this many intervals (600 ms) before the window restarts, so a
/// single transient does not throw away the measurement.
const LEARN_RESTART_STEPS: u8 = 3;
/// Blocks this far below the passage being learned are skipped instead of averaged in, so a quiet
/// intro or a breakdown does not drag the measurement down.
const LEARN_SPREAD_DB: f32 = 6.0;

/// Averages `LEARN_STEPS` non-silent snapshots from one passage, so the settings come from one
/// stable measurement instead of following the music. The passage is the loudest one seen: a
/// sustained step up restarts the window, and blocks well below it do not count.
#[derive(Default)]
struct Learner {
    sum: [f32; N_FEATURES],
    count: usize,
    done: bool,
    /// Level of the passage being learned.
    anchor_db: f32,
    /// Consecutive intervals above `anchor_db + LEARN_LOUDER_DB`.
    louder: u8,
}

impl Learner {
    /// Returns the averaged features once, on the step that completes the window.
    fn push(&mut self, f: &Features) -> Option<Features> {
        if self.done || f.loudness_db <= LEARN_GATE_DB {
            return None;
        }
        if self.count == 0 {
            self.anchor_db = f.loudness_db;
            self.louder = 0;
        } else if f.loudness_db > self.anchor_db + LEARN_LOUDER_DB {
            self.louder += 1;
            if self.louder >= LEARN_RESTART_STEPS {
                self.sum = [0.0; N_FEATURES];
                self.count = 0;
                self.anchor_db = f.loudness_db;
                self.louder = 0;
            }
        } else {
            self.louder = 0;
        }
        if self.count > 0 && f.loudness_db < self.anchor_db - LEARN_SPREAD_DB {
            return None;
        }
        for (s, v) in self.sum.iter_mut().zip(f.as_array()) {
            *s += v;
        }
        self.count += 1;
        if self.count < LEARN_STEPS {
            return None;
        }
        self.done = true;
        Some(Features::from_array(
            self.sum.map(|s| s / self.count as f32),
        ))
    }
}

/// Everything the host or the user sets. `Default` is the plugin's default state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Controls {
    /// The manual knobs. `bands` is ignored: the tone fit owns it.
    pub manual: ChainParams,
    pub ai_assist: bool,
    pub ai_strength: f32,
    pub target_lufs: f32,
    pub ai_hold: bool,
    pub ref_match: bool,
    /// Ten-band shape of a loaded reference master; `None` uses the built-in curve.
    pub reference: Option<[f32; N_BANDS]>,
    pub bypass_eq: bool,
    pub bypass_dyn: bool,
    pub bypass_img: bool,
    pub bypass_max: bool,
    pub gain_match: bool,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            manual: ChainParams::default(),
            ai_assist: true,
            ai_strength: 0.8,
            target_lufs: -14.0,
            ai_hold: false,
            ref_match: true,
            reference: None,
            bypass_eq: false,
            bypass_dyn: false,
            bypass_img: false,
            bypass_max: false,
            gain_match: false,
        }
    }
}

/// One processed sample. `dry` is delayed like `wet`, so the two can be crossfaded.
pub struct Frame {
    pub dry: (f32, f32),
    pub wet: (f32, f32),
    /// Gain-match trims (linear); 1.0 when gain match is off.
    pub gain_dry: f32,
    pub gain_wet: f32,
    /// An analysis step ran on this sample, so the `last_*` values are new.
    pub analysed: bool,
}

pub struct Engine {
    pub chain: MasteringChain,
    pub matcher: GainMatch,
    /// Ten-band tone meter, fed the same pre-master signal as the analyzer.
    pub tone: ToneMeter,
    pub last_ai: Settings,
    /// Latest input measurement.
    pub last_features: Features,
    /// Latest input tone shape, the left-hand side of the reference match.
    pub last_tone: ToneProfile,
    /// Closed-loop trim (dB) into the limiter that makes the output meet `target_lufs`.
    pub target_trim: f32,
    /// The last analysis step found the loudness target out of reach, with the clipper fully in.
    pub unreachable: bool,
    /// The assistant's clipper amount, loop state like `target_trim`.
    pub ai_clip: f32,
    /// Lowest limiter gain since the last analysis step, so the clip loop sees every peak.
    lim_min: f32,
    /// Mix-check averages over the current playback run.
    pub mix: MixStats,
    /// Integrated loudness of the processed signal over the current playback run.
    pub out_lufs: IntegratedMeter,
    analyzer: Analyzer,
    controls: Controls,
    learner: Learner,
    /// The dry path, delayed like the chain so bypass and its crossfade line up with the wet path.
    dry_delay: [(f32, f32); LATENCY_SAMPLES],
    dry_idx: usize,
    analysis_interval: usize,
    samples_to_analysis: usize,
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

impl Engine {
    pub fn new(sample_rate: f32) -> Self {
        let mut engine = Self {
            chain: MasteringChain::new(sample_rate),
            matcher: GainMatch::new(sample_rate),
            tone: ToneMeter::new(sample_rate),
            last_ai: Settings::default(),
            last_features: Features::default(),
            last_tone: ToneProfile::FLAT,
            target_trim: 0.0,
            unreachable: false,
            ai_clip: 0.0,
            lim_min: 1.0,
            mix: MixStats::default(),
            out_lufs: IntegratedMeter::new(sample_rate),
            analyzer: Analyzer::new(sample_rate),
            controls: Controls::default(),
            learner: Learner::default(),
            dry_delay: [(0.0, 0.0); LATENCY_SAMPLES],
            dry_idx: 0,
            analysis_interval: 1,
            samples_to_analysis: 1,
        };
        engine.set_interval(sample_rate);
        engine
    }

    fn set_interval(&mut self, sample_rate: f32) {
        self.analysis_interval = ((sample_rate * ANALYSIS_INTERVAL_MS / 1000.0) as usize).max(1);
        self.samples_to_analysis = self.analysis_interval;
    }

    pub fn prepare(&mut self, sample_rate: f32) {
        self.analyzer.prepare(sample_rate);
        self.chain.prepare(sample_rate);
        self.matcher.prepare(sample_rate);
        self.tone.set_sample_rate(sample_rate);
        self.out_lufs.prepare(sample_rate);
        self.set_interval(sample_rate);
    }

    pub fn reset(&mut self) {
        self.analyzer.reset();
        self.chain.reset();
        self.matcher.reset();
        self.tone.reset();
        self.last_ai = Settings::default();
        self.last_features = Features::default();
        self.last_tone = ToneProfile::FLAT;
        self.target_trim = 0.0;
        self.unreachable = false;
        self.ai_clip = 0.0;
        self.lim_min = 1.0;
        self.mix.reset();
        self.out_lufs.reset();
        self.learner = Learner::default();
        self.dry_delay = [(0.0, 0.0); LATENCY_SAMPLES];
        self.dry_idx = 0;
        self.samples_to_analysis = self.analysis_interval;
    }

    fn strength(&self) -> f32 {
        if self.controls.ai_assist {
            self.controls.ai_strength
        } else {
            0.0
        }
    }

    /// Hold progress 0..1, or -1 when hold is off.
    pub fn learn_progress(&self) -> f32 {
        if self.controls.ai_hold {
            self.learner.count as f32 / LEARN_STEPS as f32
        } else {
            -1.0
        }
    }

    /// Restart the mix-check averages, e.g. when playback starts.
    pub fn reset_mix(&mut self) {
        self.mix.reset();
        self.tone.reset_integrated();
        self.out_lufs.reset();
    }

    /// The averaged mix measurement, once enough music has played.
    pub fn mix_summary(&self) -> Option<MixSummary> {
        let target = self.controls.reference.unwrap_or(DEFAULT_TARGET_DB);
        self.mix.summary(self.tone.integrated(), ToneProfile::from_db(target))
    }

    /// The ten-band tone-target gains for `last_tone`.
    pub fn bands(&self) -> [f32; N_BANDS] {
        self.tone_bands(&self.last_tone)
    }

    /// The error between `tone` and the target — the loaded reference, or the built-in master
    /// curve — is fitted onto the ten peaking filters, limited to ±3 dB per band. The model does
    /// not predict tone: a measured curve beats a network that only sees three band ratios. Gated
    /// on the assistant and REF being on, not on strength, because it is a measurement rather
    /// than a suggestion to crossfade.
    fn tone_bands(&self, tone: &ToneProfile) -> [f32; N_BANDS] {
        let c = &self.controls;
        if !c.ai_assist || !c.ref_match || tone.is_flat() {
            return [0.0; N_BANDS];
        }
        let target = ToneProfile::from_db(c.reference.unwrap_or(DEFAULT_TARGET_DB));
        fit_band_gains(&tone.error_to(&target), self.tone.sample_rate())
    }

    /// Take the controls and blend them with the network's recommendation. Call once per buffer
    /// so manual and automation changes stay responsive between inferences. Tone is layered on
    /// top of the manual knobs: the knobs are the user's trim, the curve is the measured engine.
    pub fn set_controls(&mut self, controls: &Controls) {
        self.controls = *controls;
        let (c, manual) = (controls, controls.manual);
        let strength = self.strength();
        let ai = self.last_ai;
        let mut target = ChainParams {
            input_db: lerp(manual.input_db, ai.input_db, strength),
            low_db: manual.low_db,
            mid_db: manual.mid_db,
            high_db: manual.high_db,
            low_hz: manual.low_hz,
            mid_hz: manual.mid_hz,
            mid_q: manual.mid_q,
            high_hz: manual.high_hz,
            bands: self.bands(),
            output_db: lerp(manual.output_db, ai.output_db, strength),
            ceiling_db: manual.ceiling_db,
            glue: lerp(manual.glue, ai.glue, strength),
            width: lerp(manual.width, ai.width, strength),
            clip: manual.clip,
            mb_amount: manual.mb_amount,
            dyn_tone: manual.dyn_tone,
        };
        // Like the target trim, the clip loop is not crossfaded: it only ever adds clipping.
        if strength > 0.0 {
            target.clip = target.clip.max(self.ai_clip);
        }
        if c.bypass_eq {
            (target.low_db, target.mid_db, target.high_db, target.dyn_tone) = (0.0, 0.0, 0.0, 0.0);
            target.bands = [0.0; N_BANDS];
        }
        if c.bypass_dyn {
            (target.input_db, target.glue, target.mb_amount) = (0.0, 0.0, 0.0);
        }
        if c.bypass_img {
            target.width = 1.0;
        }
        if c.bypass_max {
            // A ceiling of 0 dBFS is the loosest the limiter allows.
            (target.output_db, target.ceiling_db, target.clip) = (0.0, 0.0, 0.0);
        }
        // The target loop belongs to the assistant, so it is applied whenever the assistant is.
        if strength > 0.0 {
            target.output_db += self.target_trim;
        }
        // Before the first suggestion the AI target is neutral; the ceiling must hold anyway.
        self.chain.set_always_limit(strength > 0.0);
        self.chain.set_target(target);
    }

    /// Analyse the input, run one inference and take one step of the loudness loop. Pure
    /// stack/scalar work, safe on the audio thread.
    pub fn run_analysis(&mut self) {
        let mut features = self.analyzer.snapshot();
        features.target_lufs = self.controls.target_lufs;
        self.last_features = features;
        self.last_tone = self.tone.snapshot();

        if self.controls.ai_hold {
            // Keep the last suggestion while learning, then replace it once with the learned one.
            if let Some(learned) = self.learner.push(&features) {
                self.last_ai = Model::infer_settings(&learned);
            }
        } else {
            self.learner = Learner::default();
            self.last_ai = Model::infer_settings(&features);
        }

        if self.strength() > 0.0 {
            let limiter_db = 20.0 * self.chain.limiter_gain().max(1e-6).log10();
            let out_db = self.matcher.wet_db();
            let short;
            (self.target_trim, short) = target_trim_step(
                self.target_trim,
                self.controls.target_lufs,
                self.matcher.dry_db(),
                out_db,
                limiter_db,
            );
            let peak_db = 20.0 * self.lim_min.max(1e-6).log10();
            self.ai_clip = clip_step(self.ai_clip, self.controls.target_lufs - out_db, peak_db, out_db);
            // A limiter over budget is not the end while the clipper still has room; a trim at its
            // limit is.
            let limiter_bound = limiter_db < -crate::gain_match::MAX_LIMITING_DB;
            self.unreachable = short && (!limiter_bound || self.ai_clip >= 1.0);
        } else {
            self.unreachable = false;
        }
        self.lim_min = 1.0;
        self.mix.push(&features, self.unreachable);
    }

    #[inline]
    pub fn process(&mut self, l: f32, r: f32) -> Frame {
        self.analyzer.process_sample(l, r);
        self.tone.process(l, r);
        let analysed = self.samples_to_analysis <= 1;
        if analysed {
            self.run_analysis();
            self.samples_to_analysis = self.analysis_interval;
        } else {
            self.samples_to_analysis -= 1;
        }
        let wet = self.chain.process(l, r);
        self.lim_min = self.lim_min.min(self.chain.limiter_gain());
        self.out_lufs.process_sample(wet.0, wet.1);
        let dry = std::mem::replace(&mut self.dry_delay[self.dry_idx], (l, r));
        self.dry_idx = (self.dry_idx + 1) % LATENCY_SAMPLES;
        // Both paths are measured before any trim and before the bypass mix.
        let (gain_dry, gain_wet) = self.matcher.process(dry, wet, self.controls.gain_match);
        Frame { dry, wet, gain_dry, gain_wet, analysed }
    }
}

/// One step of the assistant's clipper loop. `error_db` is target minus output loudness and
/// `peak_db` the limiter's largest reduction over the interval (dB, <= 0).
fn clip_step(clip: f32, error_db: f32, peak_db: f32, out_db: f32) -> f32 {
    if out_db < -60.0 {
        clip
    } else if error_db > 0.5 && peak_db < -CLIP_ENGAGE_DB {
        (clip + CLIP_UP).min(1.0)
    } else if error_db < -1.0 || (error_db < 0.5 && peak_db > -CLIP_RELEASE_DB) {
        (clip - CLIP_DOWN).max(0.0)
    } else {
        clip
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(i: usize, amp: f32) -> f32 {
        amp * (std::f32::consts::TAU * 1000.0 * i as f32 / 48_000.0).sin()
    }

    fn engine(controls: Controls) -> Engine {
        let mut e = Engine::new(48_000.0);
        e.set_controls(&controls);
        e
    }

    /// AI is on by default, so the limiter holds the ceiling before the first suggestion.
    #[test]
    fn default_settings_limit_from_the_first_sample() {
        let mut e = engine(Controls::default());
        assert!(e.chain.target().is_unity());
        let ceiling = 10f32.powf(-1.0 / 20.0);
        for i in 0..4096 {
            let (l, _) = e.chain.process(sine(i, 1.0), sine(i, 1.0));
            assert!(l.abs() <= ceiling, "sample {i}: {l}");
        }
        assert_eq!(e.chain.clamp_count(), 0);
    }

    /// With AI off and every control at its default the engine is the input, delayed, on both
    /// the wet and the dry path.
    #[test]
    fn ai_off_defaults_are_a_delayed_wire() {
        let mut e = engine(Controls { ai_assist: false, ..Controls::default() });
        for i in 0..2048 {
            let f = e.process(sine(i, 1.0), 0.0);
            let want = if i < LATENCY_SAMPLES { 0.0 } else { sine(i - LATENCY_SAMPLES, 1.0) };
            assert_eq!((f.wet.0, f.dry.0), (want, want), "sample {i}");
        }
    }

    #[test]
    fn ai_blend_is_a_weighted_crossfade() {
        let mut e = Engine::new(48_000.0);
        e.last_ai = Settings { input_db: 6.0, glue: 0.7, width: 1.2, output_db: -1.0 };
        e.set_controls(&Controls::default());
        let t = e.chain.target();
        // Default AI strength is 0.8, manual input is 0 dB. Tone is not blended at all: the
        // manual knobs own it until REF fits a curve.
        assert!((t.input_db - 4.8).abs() < 1e-4, "{}", t.input_db);
        assert!((t.glue - 0.56).abs() < 1e-4, "{}", t.glue);
        assert!((t.width - 1.16).abs() < 1e-4, "{}", t.width);
        // The delivery ceiling is never predicted by the model.
        assert!((t.ceiling_db + 1.0).abs() < 1e-4);
    }

    #[test]
    fn the_tone_target_fits_bounded_bands() {
        let target = ToneProfile::from_db(DEFAULT_TARGET_DB);
        let e = engine(Controls { reference: Some(DEFAULT_TARGET_DB), ..Controls::default() });

        // A bass-heavy input: 3 dB more low band and 3 dB less top band than the target.
        let mut bass_heavy = target;
        bass_heavy.db[0] += 3.0;
        bass_heavy.db[1] += 3.0;
        bass_heavy.db[8] -= 3.0;
        let out = e.tone_bands(&bass_heavy);
        assert!(out[0] < 0.0 && out[1] < 0.0, "{out:?}");
        assert!(out[8] > 0.0, "{out:?}");
        assert!(out.iter().all(|g| g.abs() <= crate::MAX_MATCH_DB + 1e-4), "{out:?}");

        // An exact match needs no correction, and a flat profile (silence) neither.
        assert_eq!(e.tone_bands(&target), [0.0; N_BANDS]);
        assert_eq!(e.tone_bands(&ToneProfile::FLAT), [0.0; N_BANDS]);

        // REF off, or the assistant off, disables the curve entirely.
        let off = engine(Controls { ref_match: false, ..Controls::default() });
        assert_eq!(off.tone_bands(&bass_heavy), [0.0; N_BANDS]);
        let no_assist = engine(Controls { ai_assist: false, ..Controls::default() });
        assert_eq!(no_assist.tone_bands(&bass_heavy), [0.0; N_BANDS]);
    }

    #[test]
    fn module_bypass_neutralises_only_its_own_controls() {
        let build = |bypass_eq, bypass_dyn, bypass_img, bypass_max| {
            let mut e = Engine::new(48_000.0);
            e.last_ai = Settings { input_db: 6.0, glue: 0.7, width: 1.2, output_db: -1.0 };
            e.set_controls(&Controls {
                manual: ChainParams { mb_amount: 0.6, clip: 0.4, dyn_tone: 0.5, ..ChainParams::default() },
                bypass_eq,
                bypass_dyn,
                bypass_img,
                bypass_max,
                ..Controls::default()
            });
            e.chain.target()
        };
        let t = build(true, false, false, false);
        assert_eq!((t.low_db, t.mid_db, t.high_db), (0.0, 0.0, 0.0));
        assert!(t.input_db > 4.0 && t.glue > 0.5 && t.width > 1.1 && t.output_db < 0.0, "{t:?}");
        assert!(t.mb_amount > 0.5 && t.clip > 0.3, "{t:?}");
        assert_eq!(build(false, true, false, false).mb_amount, 0.0);
        assert_eq!((t.dyn_tone, build(false, false, false, false).dyn_tone), (0.0, 0.5));
        assert!(build(true, true, true, true).is_unity());
        assert_eq!(build(false, false, false, true).ceiling_db, 0.0);
    }

    #[test]
    fn the_clip_loop_rises_on_limiting_and_falls_on_overshoot() {
        assert_eq!(clip_step(0.0, 2.0, -3.5, -12.0), CLIP_UP, "under target, limiter past 3 dB");
        assert_eq!(clip_step(0.5, 2.0, -2.0, -12.0), 0.5, "limiter still has room");
        assert_eq!(clip_step(0.5, 0.2, -5.0, -12.0), 0.5, "close enough to the target");
        assert_eq!(clip_step(0.5, 0.2, -2.0, -12.0), 0.5, "between the thresholds: hold");
        assert_eq!(clip_step(0.5, 0.2, -0.5, -12.0), 0.5 - CLIP_DOWN, "on target, limiter idle");
        assert_eq!(clip_step(0.5, -2.0, -5.0, -12.0), 0.5 - CLIP_DOWN, "overshooting");
        assert_eq!(clip_step(1.0, 2.0, -5.0, -12.0), 1.0, "saturates");
        assert_eq!(clip_step(0.5, 30.0, -5.0, -80.0), 0.5, "silence holds");
    }

    /// Noise with a decaying 60 Hz kick: the crest a limiter has to work for. The period does
    /// not divide the analysis interval, so the analysis phase drifts across the kicks.
    fn kicks(i: usize, seed: &mut u32) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        let t = (i % 23_457) as f32 / 48_000.0;
        0.03 * (*seed as f32 / u32::MAX as f32 - 0.5)
            + 0.6 * (-t * 12.0).exp() * (std::f32::consts::TAU * 60.0 * t).sin()
    }

    /// Run `seconds` with `controls`, returning the clip at every analysis step.
    fn run_clip(e: &mut Engine, controls: &Controls, seconds: usize, seed: &mut u32) -> Vec<f32> {
        let mut clips = Vec::new();
        for i in 0..48_000 * seconds {
            if i % 512 == 0 {
                e.set_controls(controls);
            }
            let s = kicks(i, seed);
            if e.process(s, s).analysed {
                clips.push(e.ai_clip);
            }
        }
        clips
    }

    /// A steady hot signal at a club target: the clipper settles instead of breathing. Then a
    /// streaming target must take it all the way back out.
    #[test]
    fn the_clip_loop_settles_and_lets_go() {
        let mut seed = 0x9e37_79b9u32;
        let mut e = Engine::new(48_000.0);
        let club = Controls { ai_strength: 1.0, target_lufs: -9.0, ..Controls::default() };
        let clips = run_clip(&mut e, &club, 40, &mut seed);
        let tail = &clips[clips.len() - 50..];
        let (lo, hi) = tail.iter().fold((f32::MAX, f32::MIN), |(lo, hi), c| (lo.min(*c), hi.max(*c)));
        assert!(hi > 0.0, "a -9 target on this signal needs the clipper: {hi}");
        assert!(hi - lo <= 0.02 + 1e-6, "clip breathes between {lo} and {hi}");

        let stream = Controls { target_lufs: -14.0, ..club };
        let clips = run_clip(&mut e, &stream, 20, &mut seed);
        let back = clips.iter().position(|c| *c == 0.0).map(|k| k as f32 * 0.2);
        assert!(back.is_some_and(|s| s <= 15.0), "clip at -14 after 20 s: {:?}", clips.last());
    }

    #[test]
    fn hold_learns_once_from_the_average_of_non_silent_snapshots() {
        let mut learner = Learner::default();
        let at = |loudness_db: f32| Features { loudness_db, ..Features::default() };
        assert!(learner.push(&at(-40.0)).is_none(), "silence must not count");
        for i in 0..LEARN_STEPS - 1 {
            assert!(learner.push(&at(if i % 2 == 0 { -20.0 } else { -10.0 })).is_none());
        }
        let learned = learner.push(&at(-15.0)).expect("window complete");
        assert!((learned.loudness_db - -15.0).abs() < 0.3, "{}", learned.loudness_db);
        assert!(learner.push(&at(-5.0)).is_none(), "learns only once");
    }

    #[test]
    fn hold_restarts_on_a_louder_passage_and_skips_a_quiet_one() {
        let mut learner = Learner::default();
        let at = |loudness_db: f32| Features { loudness_db, ..Features::default() };

        // A quiet intro at -30 dB: accepted, but replaced once the body arrives.
        for _ in 0..20 {
            assert!(learner.push(&at(-30.0)).is_none());
        }
        assert_eq!(learner.count, 20);

        // The body is 10 dB louder. The first blocks are averaged in as usual; only a sustained
        // step up restarts the window.
        for _ in 0..LEARN_RESTART_STEPS - 1 {
            assert!(learner.push(&at(-20.0)).is_none());
        }
        assert_eq!(learner.count, 22, "a short step up must not restart the window");
        learner.push(&at(-20.0));
        assert_eq!(learner.count, 1, "the sustained step up restarts the window");

        // A breakdown 10 dB below the body is skipped rather than averaged in.
        for _ in 0..10 {
            assert!(learner.push(&at(-30.0)).is_none());
        }
        assert_eq!(learner.count, 1, "quiet blocks must not count");

        for _ in 0..LEARN_STEPS - 2 {
            assert!(learner.push(&at(-20.0)).is_none());
        }
        let learned = learner.push(&at(-20.0)).expect("window complete");
        assert!(
            (learned.loudness_db - -20.0).abs() < 1e-4,
            "the learned level must come from the loud passage: {}",
            learned.loudness_db
        );
    }
}
