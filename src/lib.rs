#![allow(semicolon_in_expressions_from_non_local_macros, clippy::field_reassign_with_default)]
//! Neural Master -- an AI-assisted mastering plugin built on nice-plug.
//!
//! The "AI" is a small MLP compiled into the binary. Every 200 ms the plugin measures the input
//! signal, runs inference on the audio thread (no allocation, no network) and blends the result
//! into the mastering chain's smoothed targets. Manual parameters and host automation remain in
//! control: AI strength is a crossfade between the two sets of values.

use nice_plug::{editor::dpi::LogicalSize, prelude::*};
use nice_plug_egui::{EguiEditor, EguiEditorState, RepaintNotifier};
use neural_master_dsp::{
    features::N_FEATURES, fit_band_gains, target_trim_step, tone::N_BANDS, Analyzer, ChainParams,
    Features, GainMatch, MasteringChain, Model, Settings, ToneMeter, ToneProfile,
    DEFAULT_TARGET_DB, LOOKAHEAD_SAMPLES,
};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

mod editor;
mod meters;
mod spectrum;
mod vectorscope;

const ANALYSIS_INTERVAL_MS: f32 = 200.0;
const BYPASS_FADE_MS: f32 = 10.0;
/// Stereo samples kept for the GUI spectrum and vectorscope (power of two). The GUI reads the
/// newest 4096 of them.
const SCOPE_LEN: usize = 8192;
/// Loudness history points, one per analysis interval: 150 x 200 ms = 30 s.
const HIST_LEN: usize = 150;
/// Hold mode learns from this many non-silent analysis intervals: 50 x 200 ms = 10 s.
const LEARN_STEPS: usize = 50;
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

/// Tone target for the reference match: the ten-band shape of a master the user loaded, or the
/// built-in default when none is loaded. The editor writes it, the audio thread only reads.
pub struct ReferenceTarget {
    valid: AtomicBool,
    bands: [AtomicF32; N_BANDS],
}

impl ReferenceTarget {
    pub fn new() -> Self {
        Self {
            valid: AtomicBool::new(false),
            bands: std::array::from_fn(|_| AtomicF32::new(0.0)),
        }
    }

    /// Publish a measured shape in dB. Values are clamped to a sane -60..6 dB range.
    pub fn set(&self, bands: [f32; N_BANDS]) {
        for (field, value) in self.bands.iter().zip(bands) {
            field.store(value.clamp(-60.0, 6.0), Ordering::Relaxed);
        }
        self.valid.store(true, Ordering::Release);
    }

    pub fn clear(&self) {
        self.valid.store(false, Ordering::Release);
    }

    pub fn get(&self) -> Option<[f32; N_BANDS]> {
        self.valid.load(Ordering::Acquire).then(|| {
            std::array::from_fn(|i| self.bands[i].load(Ordering::Relaxed))
        })
    }
}

impl Default for ReferenceTarget {
    fn default() -> Self {
        Self::new()
    }
}

/// Lock-free audio -> GUI telemetry. One relaxed store per value per analysis interval / buffer.
pub struct Telemetry {
    pub loudness: AtomicF32,
    pub crest: AtomicF32,
    pub correlation: AtomicF32,
    pub peak_in: AtomicF32,
    pub peak_out: AtomicF32,
    /// 4x-interpolated (true-peak) estimate, linear amplitude.
    pub true_peak: AtomicF32,
    /// Limiter gain, 1.0 = no reduction.
    pub limiter_gain: AtomicF32,
    pub low: AtomicF32,
    pub mid: AtomicF32,
    pub high: AtomicF32,
    pub ai_input: AtomicF32,
    pub ai_low: AtomicF32,
    pub ai_mid: AtomicF32,
    pub ai_high: AtomicF32,
    pub ai_glue: AtomicF32,
    pub ai_width: AtomicF32,
    pub ai_output: AtomicF32,
    pub ai_active: AtomicF32,
    /// Set in `activate`; the GUI needs it to map FFT bins to Hz.
    pub sample_rate: AtomicF32,
    /// Short-term loudness (LUFS-like dB) of the dry input and of the processed signal.
    pub st_in: AtomicF32,
    pub st_out: AtomicF32,
    /// Gain-match trims in dB (<= 0) on the dry and on the processed path.
    pub trim_dry_db: AtomicF32,
    pub trim_wet_db: AtomicF32,
    /// Closed-loop level trim towards the loudness target, and 1.0 when the target is out of reach.
    pub target_trim_db: AtomicF32,
    pub target_unreachable: AtomicF32,
    /// -1 while following the music, 0..1 while learning, 1 once held.
    pub learn_progress: AtomicF32,
    /// Live ten-band input shape in dB, the left-hand side of the reference match.
    pub tone: [AtomicF32; N_BANDS],
    /// Fitted tone-target gains in dB, one per band — what the EQ stage is doing right now.
    pub eq_bands: [AtomicF32; N_BANDS],
    /// Post-chain stereo samples for the GUI spectrum and vectorscope. One writer: the audio thread.
    scope_l: [AtomicF32; SCOPE_LEN],
    scope_r: [AtomicF32; SCOPE_LEN],
    scope_pos: AtomicUsize,
    /// Pre-chain (input) stereo samples for the input spectrum. One writer: the audio thread.
    scope_in_l: [AtomicF32; SCOPE_LEN],
    scope_in_r: [AtomicF32; SCOPE_LEN],
    scope_in_pos: AtomicUsize,
    /// Short-term loudness history of the dry input and of the processed signal.
    hist_in: [AtomicF32; HIST_LEN],
    hist_out: [AtomicF32; HIST_LEN],
    hist_pos: AtomicUsize,
}

impl Default for Telemetry {
    fn default() -> Self {
        Self {
            loudness: AtomicF32::new(-40.0),
            crest: AtomicF32::new(0.0),
            correlation: AtomicF32::new(0.0),
            peak_in: AtomicF32::new(0.0),
            peak_out: AtomicF32::new(0.0),
            true_peak: AtomicF32::new(0.0),
            limiter_gain: AtomicF32::new(1.0),
            low: AtomicF32::new(0.33),
            mid: AtomicF32::new(0.45),
            high: AtomicF32::new(0.22),
            ai_input: AtomicF32::new(0.0),
            ai_low: AtomicF32::new(0.0),
            ai_mid: AtomicF32::new(0.0),
            ai_high: AtomicF32::new(0.0),
            ai_glue: AtomicF32::new(0.0),
            ai_width: AtomicF32::new(1.0),
            ai_output: AtomicF32::new(0.0),
            ai_active: AtomicF32::new(0.0),
            sample_rate: AtomicF32::new(48_000.0),
            scope_l: std::array::from_fn(|_| AtomicF32::new(0.0)),
            scope_r: std::array::from_fn(|_| AtomicF32::new(0.0)),
            scope_pos: AtomicUsize::new(0),
            scope_in_l: std::array::from_fn(|_| AtomicF32::new(0.0)),
            scope_in_r: std::array::from_fn(|_| AtomicF32::new(0.0)),
            scope_in_pos: AtomicUsize::new(0),
            st_in: AtomicF32::new(-70.0),
            st_out: AtomicF32::new(-70.0),
            trim_dry_db: AtomicF32::new(0.0),
            trim_wet_db: AtomicF32::new(0.0),
            target_trim_db: AtomicF32::new(0.0),
            target_unreachable: AtomicF32::new(0.0),
            learn_progress: AtomicF32::new(-1.0),
            tone: std::array::from_fn(|_| AtomicF32::new(0.0)),
            eq_bands: std::array::from_fn(|_| AtomicF32::new(0.0)),
            hist_in: std::array::from_fn(|_| AtomicF32::new(-70.0)),
            hist_out: std::array::from_fn(|_| AtomicF32::new(-70.0)),
            hist_pos: AtomicUsize::new(0),
        }
    }
}

impl Telemetry {
    fn set(&self, field: &AtomicF32, value: f32) {
        field.store(value, Ordering::Relaxed);
    }

    fn get(field: &AtomicF32) -> f32 {
        field.load(Ordering::Relaxed)
    }

    /// Audio thread only. The position is published per sample, so a host block of any size
    /// cannot overwrite the window the GUI is reading (it reads 4096 of the 8192 kept).
    fn scope_push(&self, l: f32, r: f32) {
        let pos = self.scope_pos.load(Ordering::Relaxed);
        self.scope_l[pos & (SCOPE_LEN - 1)].store(l, Ordering::Relaxed);
        self.scope_r[pos & (SCOPE_LEN - 1)].store(r, Ordering::Relaxed);
        self.scope_pos.store(pos.wrapping_add(1), Ordering::Release);
    }

    /// Audio thread only: append one pre-chain (input) stereo sample to the input spectrum ring.
    fn scope_push_in(&self, l: f32, r: f32) {
        let pos = self.scope_in_pos.load(Ordering::Relaxed);
        self.scope_in_l[pos & (SCOPE_LEN - 1)].store(l, Ordering::Relaxed);
        self.scope_in_r[pos & (SCOPE_LEN - 1)].store(r, Ordering::Relaxed);
        self.scope_in_pos.store(pos.wrapping_add(1), Ordering::Release);
    }

    /// GUI thread: the newest `l.len()` pre-chain stereo samples, oldest first.
    fn scope_read_input_stereo(&self, l: &mut [f32], r: &mut [f32]) {
        let start = self
            .scope_in_pos
            .load(Ordering::Acquire)
            .wrapping_sub(l.len());
        for (i, (ol, or)) in l.iter_mut().zip(r.iter_mut()).enumerate() {
            let k = start.wrapping_add(i) & (SCOPE_LEN - 1);
            *ol = self.scope_in_l[k].load(Ordering::Relaxed);
            *or = self.scope_in_r[k].load(Ordering::Relaxed);
        }
    }

    /// GUI thread: the newest `l.len()` stereo samples, oldest first. `r` must be as long.
    fn scope_read_stereo(&self, l: &mut [f32], r: &mut [f32]) {
        let start = self
            .scope_pos
            .load(Ordering::Acquire)
            .wrapping_sub(l.len());
        for (i, (ol, or)) in l.iter_mut().zip(r.iter_mut()).enumerate() {
            let k = start.wrapping_add(i) & (SCOPE_LEN - 1);
            *ol = self.scope_l[k].load(Ordering::Relaxed);
            *or = self.scope_r[k].load(Ordering::Relaxed);
        }
    }

    /// Audio thread only: append one history point.
    fn hist_push(&self, dry_db: f32, wet_db: f32) {
        let pos = self.hist_pos.load(Ordering::Relaxed);
        self.hist_in[pos % HIST_LEN].store(dry_db, Ordering::Relaxed);
        self.hist_out[pos % HIST_LEN].store(wet_db, Ordering::Relaxed);
        self.hist_pos.store(pos.wrapping_add(1), Ordering::Release);
    }

    /// GUI thread: the loudness history `(dry, processed)`, oldest first.
    fn hist_read(&self) -> ([f32; HIST_LEN], [f32; HIST_LEN]) {
        // The next slot to be written holds the oldest point.
        let start = self.hist_pos.load(Ordering::Acquire);
        let at = |i: usize| start.wrapping_add(i) % HIST_LEN;
        (
            std::array::from_fn(|i| self.hist_in[at(i)].load(Ordering::Relaxed)),
            std::array::from_fn(|i| self.hist_out[at(i)].load(Ordering::Relaxed)),
        )
    }
}

/// Encode a loaded reference for the session state: `v1|<file name>|<b0>,<b1>,...`.
/// The name is everything between the prefix and the last `|`, so a name may contain `|`.
pub fn encode_reference(name: &str, bands: &[f32; N_BANDS]) -> String {
    let mut out = format!("v1|{name}|");
    for (i, band) in bands.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!("{band:.2}"));
    }
    out
}

/// Parse what [`encode_reference`] wrote. Anything malformed decodes to `None` rather than a
/// half-applied target.
pub fn decode_reference(text: &str) -> Option<(String, [f32; N_BANDS])> {
    let rest = text.strip_prefix("v1|")?;
    let (name, values) = rest.rsplit_once('|')?;
    let parts: Vec<&str> = values.split(',').collect();
    if parts.len() != N_BANDS {
        return None;
    }
    let mut bands = [0.0f32; N_BANDS];
    for (band, part) in bands.iter_mut().zip(parts) {
        *band = part.trim().parse().ok()?;
        if !band.is_finite() {
            return None;
        }
    }
    Some((name.to_string(), bands))
}

#[derive(Params)]
pub struct NeuralMasterParams {
    #[id = "input"]
    pub input_db: FloatParam,
    #[id = "low"]
    pub low_db: FloatParam,
    #[id = "mid"]
    pub mid_db: FloatParam,
    #[id = "high"]
    pub high_db: FloatParam,
    #[id = "glue"]
    pub glue: FloatParam,
    #[id = "width"]
    pub width: FloatParam,
    #[id = "output"]
    pub output_db: FloatParam,
    #[id = "ceiling"]
    pub ceiling_db: FloatParam,

    #[id = "ai_assist"]
    pub ai_assist: BoolParam,
    #[id = "ai_strength"]
    pub ai_strength: FloatParam,
    #[id = "target_lufs"]
    pub target_lufs: FloatParam,
    /// Learn for 10 s, then hold the suggestion instead of following the music.
    #[id = "ai_hold"]
    pub ai_hold: BoolParam,
    #[id = "bypass"]
    pub bypass: BoolParam,
    #[id = "gain_match"]
    pub gain_match: BoolParam,
    /// Match the ten-band tone target (the loaded reference, or the built-in master curve).
    #[id = "ref_match"]
    pub ref_match: BoolParam,
    /// Per-module bypass: the module's controls (and the AI's suggestion for them) become neutral.
    #[id = "bypass_eq"]
    pub bypass_eq: BoolParam,
    #[id = "bypass_dyn"]
    pub bypass_dyn: BoolParam,
    #[id = "bypass_img"]
    pub bypass_img: BoolParam,
    #[id = "bypass_max"]
    pub bypass_max: BoolParam,

    /// The loaded reference master, saved with the session so a reopened project keeps its target
    /// curve. Encoded by [`encode_reference`]; empty when no reference is loaded.
    #[persist = "reference"]
    pub reference: Arc<Mutex<String>>,
}

fn db_param(name: &'static str, min: f32, max: f32, default: f32) -> FloatParam {
    FloatParam::new(name, default, FloatRange::Linear { min, max })
        .with_unit(" dB")
        .with_step_size(0.1)
}

impl Default for NeuralMasterParams {
    fn default() -> Self {
        Self {
            input_db: db_param("Input", -24.0, 24.0, 0.0),
            low_db: db_param("Low shelf", -12.0, 12.0, 0.0),
            mid_db: db_param("Mid", -12.0, 12.0, 0.0),
            high_db: db_param("High shelf", -12.0, 12.0, 0.0),
            glue: FloatParam::new(
                "Glue",
                0.0,
                FloatRange::Linear { min: 0.0, max: 1.0 },
            )
            .with_value_to_string(formatters::v2s_f32_percentage(0))
            .with_string_to_value(formatters::s2v_f32_percentage()),
            width: FloatParam::new("Width", 1.0, FloatRange::Linear { min: 0.0, max: 2.0 }),
            output_db: db_param("Output", -24.0, 24.0, 0.0),
            ceiling_db: db_param("Ceiling", -12.0, 0.0, -1.0),
            ai_assist: BoolParam::new("AI Assist", true),
            ai_strength: FloatParam::new(
                "AI Strength",
                0.8,
                FloatRange::Linear { min: 0.0, max: 1.0 },
            )
            .with_value_to_string(formatters::v2s_f32_percentage(0))
            .with_string_to_value(formatters::s2v_f32_percentage()),
            target_lufs: db_param("Target LUFS", -24.0, -8.0, -14.0),
            ai_hold: BoolParam::new("AI Hold", false),
            bypass: BoolParam::new("Bypass", false),
            gain_match: BoolParam::new("Gain Match", false),
            ref_match: BoolParam::new("Reference Match", true),
            bypass_eq: BoolParam::new("EQ Bypass", false),
            bypass_dyn: BoolParam::new("Dynamics Bypass", false),
            bypass_img: BoolParam::new("Imager Bypass", false),
            bypass_max: BoolParam::new("Maximizer Bypass", false),
            reference: Arc::new(Mutex::new(String::new())),
        }
    }
}

pub struct NeuralMaster {
    params: Arc<NeuralMasterParams>,
    editor_state: Arc<EguiEditorState>,
    repaint_notifier: RepaintNotifier,
    telemetry: Arc<Telemetry>,
    reference: Arc<ReferenceTarget>,

    analyzer: Analyzer,
    chain: MasteringChain,
    matcher: GainMatch,
    /// Ten-band tone meter, fed the same pre-master signal as the analyzer.
    tone: ToneMeter,
    last_ai: Settings,
    /// Latest input measurement, kept for the learner and for tests.
    last_features: Features,
    /// Latest input tone shape, the left-hand side of the reference match.
    last_tone: ToneProfile,
    /// Closed-loop trim (dB) into the limiter that makes the output meet `target_lufs`.
    target_trim: f32,
    learner: Learner,

    /// The dry path, delayed like the chain so bypass and its crossfade line up with the wet path.
    dry_delay: [(f32, f32); LOOKAHEAD_SAMPLES],
    dry_idx: usize,
    bypass_mix: f32,
    bypass_coeff: f32,
    analysis_interval: usize,
    samples_to_analysis: usize,
    peak_in: f32,
    peak_out: f32,
    true_peak: f32,
}

impl Default for NeuralMaster {
    fn default() -> Self {
        Self {
            params: Arc::new(NeuralMasterParams::default()),
            editor_state: EguiEditorState::from_size(LogicalSize::new(editor::SIZE.0, editor::SIZE.1), 1.0),
            repaint_notifier: RepaintNotifier::new(),
            telemetry: Arc::new(Telemetry::default()),
            reference: Arc::new(ReferenceTarget::new()),
            analyzer: Analyzer::new(48_000.0),
            chain: MasteringChain::new(48_000.0),
            matcher: GainMatch::new(48_000.0),
            tone: ToneMeter::new(48_000.0),
            last_ai: Settings::default(),
            last_features: Features::default(),
            last_tone: ToneProfile::FLAT,
            target_trim: 0.0,
            learner: Learner::default(),
            dry_delay: [(0.0, 0.0); LOOKAHEAD_SAMPLES],
            dry_idx: 0,
            bypass_mix: 1.0,
            bypass_coeff: 0.01,
            analysis_interval: 9_600,
            samples_to_analysis: 9_600,
            peak_in: 0.0,
            peak_out: 0.0,
            true_peak: 0.0,
        }
    }
}

impl NeuralMaster {
    fn manual_settings(&self) -> ChainParams {
        ChainParams {
            input_db: self.params.input_db.value(),
            low_db: self.params.low_db.value(),
            mid_db: self.params.mid_db.value(),
            high_db: self.params.high_db.value(),
            output_db: self.params.output_db.value(),
            ceiling_db: self.params.ceiling_db.value(),
            glue: self.params.glue.value(),
            width: self.params.width.value(),
            ..ChainParams::default()
        }
    }

    /// The ten-band tone-target gains. The error between `tone` and the target — the loaded
    /// reference, or the built-in master curve — is fitted onto the ten peaking filters, limited
    /// to ±3 dB per band. The model no longer predicts tone at all: a measured curve beats a
    /// network that only sees three band ratios. Gated on the assistant and REF being on, not on
    /// strength, because it is a measurement rather than a suggestion to crossfade.
    fn tone_bands(&self, tone: &ToneProfile) -> [f32; N_BANDS] {
        if !self.params.ai_assist.value() || !self.params.ref_match.value() || tone.is_flat() {
            return [0.0; N_BANDS];
        }
        let target = ToneProfile::from_db(self.reference.get().unwrap_or(DEFAULT_TARGET_DB));
        fit_band_gains(&tone.error_to(&target), self.tone.sample_rate())
    }

    /// Blend the manual controls and the network's recommendation. Called once per buffer so
    /// manual/automation changes remain responsive even between inferences. Tone is layered on
    /// top of the manual knobs: the knobs are the user's trim, the curve is the measured engine.
    fn update_chain_target(&mut self) {
        let manual = self.manual_settings();
        let strength = if self.params.ai_assist.value() {
            self.params.ai_strength.value()
        } else {
            0.0
        };
        let ai = self.last_ai;
        let mut target = ChainParams {
            input_db: lerp(manual.input_db, ai.input_db, strength),
            low_db: manual.low_db,
            mid_db: manual.mid_db,
            high_db: manual.high_db,
            bands: self.tone_bands(&self.last_tone),
            output_db: lerp(manual.output_db, ai.output_db, strength),
            ceiling_db: manual.ceiling_db,
            glue: lerp(manual.glue, ai.glue, strength),
            width: lerp(manual.width, ai.width, strength),
        };
        let p = &self.params;
        if p.bypass_eq.value() {
            (target.low_db, target.mid_db, target.high_db) = (0.0, 0.0, 0.0);
            target.bands = [0.0; N_BANDS];
        }
        if p.bypass_dyn.value() {
            (target.input_db, target.glue) = (0.0, 0.0);
        }
        if p.bypass_img.value() {
            target.width = 1.0;
        }
        if p.bypass_max.value() {
            // A ceiling of 0 dBFS is the loosest the limiter allows.
            (target.output_db, target.ceiling_db) = (0.0, 0.0);
        }
        // The target loop belongs to the assistant, so it is applied whenever the assistant is.
        if strength > 0.0 {
            target.output_db += self.target_trim;
        }
        // Before the first suggestion the AI target is neutral; the ceiling must hold anyway.
        self.chain.set_always_limit(strength > 0.0);
        self.chain.set_target(target);
    }

    /// Analyse the input and run one inference. Pure stack/scalar work, safe on the audio thread.
    fn run_analysis(&mut self) {
        let mut features = self.analyzer.snapshot();
        features.target_lufs = self.params.target_lufs.value();
        self.last_features = features;
        self.last_tone = self.tone.snapshot();

        let t = &self.telemetry;
        t.set(&t.loudness, features.loudness_db);
        t.set(&t.crest, features.crest_db);
        t.set(&t.correlation, features.correlation);
        t.set(&t.low, features.low_ratio);
        t.set(&t.mid, features.mid_ratio);
        t.set(&t.high, features.high_ratio);
        for (field, db) in t.tone.iter().zip(self.last_tone.db) {
            t.set(field, db);
        }
        t.set(&t.ai_active, if self.params.ai_assist.value() { 1.0 } else { 0.0 });

        let ai = if self.params.ai_hold.value() {
            // Keep the last suggestion while learning, then replace it once with the learned one.
            if let Some(learned) = self.learner.push(&features) {
                self.last_ai = Model::infer_settings(&learned);
            }
            let progress = self.learner.count as f32 / LEARN_STEPS as f32;
            t.set(&t.learn_progress, progress);
            self.last_ai
        } else {
            self.learner = Learner::default();
            t.set(&t.learn_progress, -1.0);
            Model::infer_settings(&features)
        };
        self.last_ai = ai;
        let bands = self.tone_bands(&self.last_tone);
        t.set(&t.ai_input, ai.input_db);
        // The EQ chips show the fitted tone correction at three anchor bands; the model itself
        // no longer predicts tone.
        t.set(&t.ai_low, bands[2]);
        t.set(&t.ai_mid, bands[5]);
        t.set(&t.ai_high, bands[8]);
        for (field, db) in t.eq_bands.iter().zip(bands) {
            t.set(field, db);
        }
        t.set(&t.ai_glue, ai.glue);
        t.set(&t.ai_width, ai.width);
        t.set(&t.ai_output, ai.output_db);

        let (dry_db, wet_db) = (self.matcher.dry_db(), self.matcher.wet_db());
        let (trim_dry, trim_wet) = self.matcher.trims_db();
        t.set(&t.st_in, dry_db);
        t.set(&t.st_out, wet_db);
        t.set(&t.trim_dry_db, trim_dry);
        t.set(&t.trim_wet_db, trim_wet);
        t.hist_push(dry_db, wet_db);

        if self.params.ai_assist.value() && self.params.ai_strength.value() > 0.0 {
            let limiter_db = 20.0 * self.chain.limiter_gain().max(1e-6).log10();
            let target = self.params.target_lufs.value();
            let (trim, unreachable) =
                target_trim_step(self.target_trim, target, dry_db, wet_db, limiter_db);
            self.target_trim = trim;
            t.set(&t.target_unreachable, if unreachable { 1.0 } else { 0.0 });
        } else {
            t.set(&t.target_unreachable, 0.0);
        }
        t.set(&t.target_trim_db, self.target_trim);
    }
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

#[inline]
fn finite_or_zero(x: f32) -> f32 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

/// Filter tails decay through the subnormal range; hosts and the CLAP validator reject them.
#[inline]
fn flush_subnormal(x: f32) -> f32 {
    if x.abs() < f32::MIN_POSITIVE {
        0.0
    } else {
        x
    }
}

impl Plugin for NeuralMaster {
    const NAME: &'static str = "Neural Master";
    const VENDOR: &'static str = "Sungha";
    const URL: &'static str = "https://example.com/neural-master";
    const EMAIL: &'static str = "contact@example.com";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[AudioIOLayout {
        main_input_channels: NonZeroU32::new(2),
        main_output_channels: NonZeroU32::new(2),
        ..AudioIOLayout::const_default()
    }];

    const SAMPLE_ACCURATE_AUTOMATION: bool = false;

    type Editor = EguiEditor<editor::NeuralMasterEditor>;
    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn editor(&mut self, _async_executor: AsyncExecutor<Self>) -> Option<Self::Editor> {
        editor::create(
            self.params.clone(),
            self.telemetry.clone(),
            self.reference.clone(),
            self.editor_state.clone(),
            self.repaint_notifier.clone(),
        )
    }

    fn activate(
        &mut self,
        _audio_io_layout: &AudioIOLayout,
        buffer_config: &BufferConfig,
        context: &mut impl ActivateContext<Self>,
    ) -> bool {
        let sr = buffer_config.sample_rate;
        self.telemetry.sample_rate.store(sr, Ordering::Relaxed);
        self.analyzer.prepare(sr);
        self.chain.prepare(sr);
        self.matcher.prepare(sr);
        self.tone.set_sample_rate(sr);
        // A session reload restores the persisted reference before this runs, so the target curve
        // is available from the first buffer.
        let restored = self
            .params
            .reference
            .lock()
            .ok()
            .and_then(|text| decode_reference(text.as_str()));
        match restored {
            Some((_, bands)) => self.reference.set(bands),
            None => self.reference.clear(),
        }
        // Every path, the wire and bypass included, is delayed by the lookahead. Report it so the
        // DAW can compensate.
        context.set_latency_samples(LOOKAHEAD_SAMPLES as u32);
        self.analysis_interval = ((sr * ANALYSIS_INTERVAL_MS / 1000.0) as usize).max(1);
        self.samples_to_analysis = self.analysis_interval;
        self.bypass_coeff = 1.0 - (-1.0 / (BYPASS_FADE_MS / 1000.0 * sr)).exp();
        true
    }

    fn reset(&mut self) {
        self.analyzer.reset();
        self.chain.reset();
        self.matcher.reset();
        self.tone.reset();
        self.last_ai = Settings::default();
        self.last_features = Features::default();
        self.last_tone = ToneProfile::FLAT;
        self.target_trim = 0.0;
        self.learner = Learner::default();
        self.dry_delay = [(0.0, 0.0); LOOKAHEAD_SAMPLES];
        self.dry_idx = 0;
        self.bypass_mix = 1.0;
        self.samples_to_analysis = self.analysis_interval;
        self.peak_in = 0.0;
        self.peak_out = 0.0;
        self.true_peak = 0.0;
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let sr = context.transport().sample_rate;
        self.update_chain_target();

        let output = buffer.as_slice();
        if output.len() < 2 {
            return ProcessStatus::Normal;
        }
        let (head, tail) = output.split_at_mut(1);
        let left = &mut head[0];
        let right = &mut tail[0];
        let n = left.len();

        let bypass_target = if self.params.bypass.value() { 0.0 } else { 1.0 };
        let match_on = self.params.gain_match.value();
        let editor_open = self.editor_state.is_open();

        for i in 0..n {
            let l = finite_or_zero(left[i]);
            let r = finite_or_zero(right[i]);

            self.analyzer.process_sample(l, r);
            self.tone.process(l, r);
            self.peak_in = self.peak_in.max(l.abs().max(r.abs()));

            if self.samples_to_analysis <= 1 {
                self.run_analysis();
                self.samples_to_analysis = self.analysis_interval;
            } else {
                self.samples_to_analysis -= 1;
            }

            let (wet_l, wet_r) = self.chain.process(l, r);
            let (l, r) = std::mem::replace(&mut self.dry_delay[self.dry_idx], (l, r));
            self.dry_idx = (self.dry_idx + 1) % LOOKAHEAD_SAMPLES;
            // Both paths are measured before any trim and before the bypass mix.
            let (gain_dry, gain_wet) = self.matcher.process((l, r), (wet_l, wet_r), match_on);
            self.bypass_mix += self.bypass_coeff * (bypass_target - self.bypass_mix);
            let mix = self.bypass_mix;
            left[i] = flush_subnormal(l * gain_dry * (1.0 - mix) + wet_l * gain_wet * mix);
            right[i] = flush_subnormal(r * gain_dry * (1.0 - mix) + wet_r * gain_wet * mix);
            let out_peak = left[i].abs().max(right[i].abs());
            self.peak_out = self.peak_out.max(out_peak);
            // The true peak is never below the sample peak, which also covers the dry path in bypass.
            self.true_peak = self.true_peak.max(self.chain.true_peak() * gain_wet * mix).max(out_peak);
            if editor_open {
                self.telemetry.scope_push_in(l, r);
                self.telemetry.scope_push(left[i], right[i]);
            }
        }

        if editor_open && n > 0 {
            let decay = 0.25f32.powf(n as f32 / (0.150 * sr));
            let t = &self.telemetry;
            let prev_in = Telemetry::get(&t.peak_in);
            let prev_out = Telemetry::get(&t.peak_out);
            let prev_tp = Telemetry::get(&t.true_peak);
            t.set(&t.peak_in, (prev_in * decay).max(self.peak_in));
            t.set(&t.peak_out, (prev_out * decay).max(self.peak_out));
            t.set(&t.true_peak, (prev_tp * decay).max(self.true_peak));
            t.set(&t.limiter_gain, self.chain.limiter_gain());
        }
        self.peak_in = 0.0;
        self.peak_out = 0.0;
        self.true_peak = 0.0;

        ProcessStatus::Normal
    }
}

impl ClapPlugin for NeuralMaster {
    const CLAP_ID: &'static str = "com.sungha.neural-master";
    const CLAP_DESCRIPTION: Option<&'static str> =
        Some("On-device neural mastering assistant with EQ, glue, width and ceiling");
    const CLAP_MANUAL_URL: Option<&'static str> = Some(Self::URL);
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[
        ClapFeature::AudioEffect,
        ClapFeature::Mastering,
        ClapFeature::Equalizer,
        ClapFeature::Compressor,
        ClapFeature::Limiter,
        ClapFeature::Analyzer,
        ClapFeature::Stereo,
    ];
}

impl Vst3Plugin for NeuralMaster {
    const VST3_CLASS_ID: [u8; 16] = *b"NeuralMaster0001";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] = &[
        Vst3SubCategory::Fx,
        Vst3SubCategory::Mastering,
        Vst3SubCategory::Eq,
        Vst3SubCategory::Dynamics,
        Vst3SubCategory::Stereo,
    ];
}

nice_export_clap!(NeuralMaster);
nice_export_vst3!(NeuralMaster);

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(i: usize, amp: f32) -> f32 {
        amp * (std::f32::consts::TAU * 1000.0 * i as f32 / 48_000.0).sin()
    }

    /// AI is on by default, so the limiter holds the ceiling before the first suggestion.
    #[test]
    fn default_settings_limit_from_the_first_sample() {
        let mut plugin = NeuralMaster::default();
        plugin.update_chain_target();
        assert!(plugin.chain.target().is_unity());
        let ceiling = 10f32.powf(-1.0 / 20.0);
        for i in 0..4096 {
            let (l, _) = plugin.chain.process(sine(i, 1.0), sine(i, 1.0));
            assert!(l.abs() <= ceiling, "sample {i}: {l}");
        }
        assert_eq!(plugin.chain.clamp_count(), 0);
    }

    /// The editor draws the live input curve over the target, so the ten-band profile has to
    /// reach telemetry on every analysis step.
    #[test]
    fn the_input_tone_curve_reaches_telemetry() {
        let mut plugin = NeuralMaster::default();
        for i in 0..96_000 {
            let s = sine(i, 0.2);
            plugin.tone.process(s, s);
        }
        plugin.run_analysis();
        let db: [f32; N_BANDS] =
            std::array::from_fn(|k| Telemetry::get(&plugin.telemetry.tone[k]));
        assert!(db.iter().all(|d| d.is_finite()), "{db:?}");
        let loudest = (0..N_BANDS)
            .max_by(|a, b| db[*a].total_cmp(&db[*b]))
            .unwrap();
        assert_eq!(loudest, 5, "1 kHz belongs to the 1 kHz band: {db:?}");
    }

    /// With AI off and every control at its default the chain is the input, delayed.
    #[test]
    fn ai_off_defaults_are_a_delayed_wire() {
        let params = NeuralMasterParams { ai_assist: BoolParam::new("", false), ..Default::default() };
        let mut plugin = NeuralMaster { params: Arc::new(params), ..Default::default() };
        plugin.update_chain_target();
        for i in 0..2048 {
            let (l, _) = plugin.chain.process(sine(i, 1.0), 0.0);
            let want = if i < LOOKAHEAD_SAMPLES { 0.0 } else { sine(i - LOOKAHEAD_SAMPLES, 1.0) };
            assert_eq!(l, want, "sample {i}");
        }
    }

    #[test]
    fn ai_blend_is_a_weighted_crossfade() {
        let mut plugin = NeuralMaster::default();
        plugin.last_ai = Settings {
            input_db: 6.0,
            glue: 0.7,
            width: 1.2,
            output_db: -1.0,
        };
        plugin.update_chain_target();
        let t = plugin.chain.target();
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
        let params = NeuralMasterParams {
            ref_match: BoolParam::new("", true),
            ..Default::default()
        };
        let plugin = NeuralMaster {
            params: Arc::new(params),
            ..Default::default()
        };
        let target = ToneProfile::from_db(DEFAULT_TARGET_DB);
        plugin.reference.set(DEFAULT_TARGET_DB);

        // A bass-heavy input: 3 dB more low band and 3 dB less top band than the target.
        let mut bass_heavy = target;
        bass_heavy.db[0] += 3.0;
        bass_heavy.db[1] += 3.0;
        bass_heavy.db[8] -= 3.0;
        let out = plugin.tone_bands(&bass_heavy);
        assert!(out[0] < 0.0 && out[1] < 0.0, "{out:?}");
        assert!(out[8] > 0.0, "{out:?}");
        assert!(
            out.iter().all(|g| g.abs() <= neural_master_dsp::MAX_MATCH_DB + 1e-4),
            "{out:?}"
        );

        // An exact match needs no correction, and a flat profile (silence) neither.
        assert_eq!(plugin.tone_bands(&target), [0.0; N_BANDS]);
        assert_eq!(plugin.tone_bands(&ToneProfile::FLAT), [0.0; N_BANDS]);

        // REF off, or the assistant off, disables the curve entirely.
        let off = NeuralMaster {
            params: Arc::new(NeuralMasterParams {
                ref_match: BoolParam::new("", false),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(off.tone_bands(&bass_heavy), [0.0; N_BANDS]);
        let no_assist = NeuralMaster {
            params: Arc::new(NeuralMasterParams {
                ai_assist: BoolParam::new("", false),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(no_assist.tone_bands(&bass_heavy), [0.0; N_BANDS]);
    }

    #[test]
    fn module_bypass_neutralises_only_its_own_controls() {
        let ai = Settings { input_db: 6.0, glue: 0.7, width: 1.2, output_db: -1.0 };
        let build = |eq, dyn_, img, max| {
            let params = NeuralMasterParams {
                bypass_eq: BoolParam::new("", eq),
                bypass_dyn: BoolParam::new("", dyn_),
                bypass_img: BoolParam::new("", img),
                bypass_max: BoolParam::new("", max),
                ..Default::default()
            };
            let mut plugin = NeuralMaster { params: Arc::new(params), last_ai: ai, ..Default::default() };
            plugin.update_chain_target();
            plugin.chain.target()
        };
        let t = build(true, false, false, false);
        assert_eq!((t.low_db, t.mid_db, t.high_db), (0.0, 0.0, 0.0));
        assert!(t.input_db > 4.0 && t.glue > 0.5 && t.width > 1.1 && t.output_db < 0.0, "{t:?}");
        assert!(build(true, true, true, true).is_unity());
        assert_eq!(build(false, false, false, true).ceiling_db, 0.0);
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

    #[test]
    fn a_reference_survives_the_session_round_trip() {
        let bands = [
            -14.5, -8.6, -6.9, -7.3, -8.0, -10.1, -12.9, -16.5, -19.6, -29.0,
        ];
        let text = encode_reference("mix|v2 (final).wav", &bands);
        let (name, decoded) = decode_reference(&text).expect("round trip");
        assert_eq!(name, "mix|v2 (final).wav");
        for (a, b) in decoded.iter().zip(bands) {
            assert!((a - b).abs() < 0.01, "{a} vs {b}");
        }

        assert_eq!(decode_reference(""), None, "no reference");
        assert_eq!(decode_reference("v1|name"), None, "no band list");
        assert_eq!(decode_reference("v1|name|1,2,3"), None, "wrong band count");
        assert_eq!(
            decode_reference("v1|name|1,2,3,4,5,6,7,8,9,nan"),
            None,
            "non-finite band"
        );
    }

    #[test]
    fn loudness_history_returns_the_newest_points_oldest_first() {
        let t = Telemetry::default();
        for i in 0..200 {
            t.hist_push(i as f32, -(i as f32));
        }
        let (dry, wet) = t.hist_read();
        assert_eq!(dry[0], 50.0);
        assert_eq!(dry[HIST_LEN - 1], 199.0);
        assert_eq!(wet[0], -50.0);
        assert!(dry.windows(2).all(|w| w[1] == w[0] + 1.0));
    }

    #[test]
    fn non_finite_input_is_silenced() {
        assert_eq!(finite_or_zero(f32::NAN), 0.0);
        assert_eq!(finite_or_zero(f32::INFINITY), 0.0);
        assert_eq!(finite_or_zero(-0.25), -0.25);
        assert_eq!(flush_subnormal(1e-40), 0.0);
        assert_eq!(flush_subnormal(-0.25), -0.25);
    }
}
