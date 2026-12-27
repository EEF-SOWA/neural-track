#![allow(semicolon_in_expressions_from_non_local_macros, clippy::field_reassign_with_default)]
//! Neural Track -- an AI-assisted mastering plugin built on nice-plug.
//!
//! The "AI" is a small MLP compiled into the binary. Every 200 ms the plugin measures the input
//! signal, runs inference on the audio thread (no allocation, no network) and blends the result
//! into the mastering chain's smoothed targets. Manual parameters and host automation remain in
//! control: AI strength is a crossfade between the two sets of values.

use nice_plug::{editor::dpi::LogicalSize, prelude::*};
use nice_plug_egui::{EguiEditor, EguiEditorState, RepaintNotifier};
use neural_track_dsp::{
    diagnose::{diagnose, MAX_FINDINGS, MIN_INTERVALS},
    engine::{Controls, Engine},
    tone::N_BANDS,
    chain::{EQ_HIGH_HZ, EQ_LOW_HZ, EQ_MID_HZ, EQ_MID_Q},
    ChainParams, LATENCY_SAMPLES,
};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

mod editor;
mod meters;
mod spectrum;
mod vectorscope;

const BYPASS_FADE_MS: f32 = 10.0;
/// Stereo samples kept for the GUI spectrum and vectorscope (power of two): twice the spectrum's
/// longest window, so a host block cannot overwrite the window being read.
pub(crate) const SCOPE_LEN: usize = 2 * spectrum::MAX_FFT;
/// Loudness history points, one per analysis interval: 150 x 200 ms = 30 s.
const HIST_LEN: usize = 150;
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
    /// The assistant's clipper amount (0..1).
    pub ai_clip: AtomicF32,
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
    /// Integrated loudness of the processed signal since playback started.
    pub out_integrated: AtomicF32,
    /// Mix check, worst first: `code << 8 | band` (0 = empty slot) and the measured value.
    pub mix_codes: [AtomicU32; MAX_FINDINGS],
    pub mix_values: [AtomicF32; MAX_FINDINGS],
    /// 0..1 while the mix check is still listening, 1 once it reports.
    pub mix_progress: AtomicF32,
    /// Set by the editor to restart the mix check and the integrated meter.
    pub mix_reset: AtomicBool,
    /// Post-chain stereo samples for the GUI spectrum and vectorscope. One writer: the audio thread.
    scope_l: Box<[AtomicF32; SCOPE_LEN]>,
    scope_r: Box<[AtomicF32; SCOPE_LEN]>,
    scope_pos: AtomicUsize,
    /// Pre-chain (input) stereo samples for the input spectrum. One writer: the audio thread.
    scope_in_l: Box<[AtomicF32; SCOPE_LEN]>,
    scope_in_r: Box<[AtomicF32; SCOPE_LEN]>,
    scope_in_pos: AtomicUsize,
    /// Short-term loudness history of the dry input and of the processed signal.
    hist_in: [AtomicF32; HIST_LEN],
    hist_out: [AtomicF32; HIST_LEN],
    hist_pos: AtomicUsize,
}

/// A zeroed ring built on the heap: as an array temporary it would put 256 KB on the stack.
fn ring() -> Box<[AtomicF32; SCOPE_LEN]> {
    let ring: Box<[AtomicF32]> = (0..SCOPE_LEN).map(|_| AtomicF32::new(0.0)).collect();
    match ring.try_into() {
        Ok(ring) => ring,
        Err(_) => unreachable!("built with SCOPE_LEN elements"),
    }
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
            ai_clip: AtomicF32::new(0.0),
            ai_active: AtomicF32::new(0.0),
            sample_rate: AtomicF32::new(48_000.0),
            scope_l: ring(),
            scope_r: ring(),
            scope_pos: AtomicUsize::new(0),
            scope_in_l: ring(),
            scope_in_r: ring(),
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
            out_integrated: AtomicF32::new(-70.0),
            mix_codes: std::array::from_fn(|_| AtomicU32::new(0)),
            mix_values: std::array::from_fn(|_| AtomicF32::new(0.0)),
            mix_progress: AtomicF32::new(0.0),
            mix_reset: AtomicBool::new(false),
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
pub struct NeuralTrackParams {
    #[id = "input"]
    pub input_db: FloatParam,
    #[id = "low"]
    pub low_db: FloatParam,
    #[id = "mid"]
    pub mid_db: FloatParam,
    #[id = "high"]
    pub high_db: FloatParam,
    /// Low shelf corner, mid bell centre and width, high shelf corner of the manual EQ.
    #[id = "low_freq"]
    pub low_freq: FloatParam,
    #[id = "mid_freq"]
    pub mid_freq: FloatParam,
    #[id = "mid_q"]
    pub mid_q: FloatParam,
    #[id = "high_freq"]
    pub high_freq: FloatParam,
    /// Brief 2-8 kHz cuts on moments harsher than masters get.
    #[id = "dyn_tone"]
    pub dyn_tone: FloatParam,
    #[id = "glue"]
    pub glue: FloatParam,
    /// Three-band compressor before the glue.
    #[id = "mb_amount"]
    pub mb_amount: FloatParam,
    #[id = "width"]
    pub width: FloatParam,
    #[id = "output"]
    pub output_db: FloatParam,
    #[id = "ceiling"]
    pub ceiling_db: FloatParam,
    /// Soft clipper before the limiter.
    #[id = "clip"]
    pub clip: FloatParam,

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
    /// Editor zoom from the corner drag, so a reopened session keeps its window size.
    #[persist = "editor-zoom"]
    pub editor_zoom: Arc<Mutex<f32>>,
}

/// A frequency on a log-like scale, shown as Hz or kHz.
fn hz_param(name: &'static str, min: f32, max: f32, default: f32) -> FloatParam {
    FloatParam::new(name, default, FloatRange::Skewed { min, max, factor: FloatRange::skew_factor(-2.0) })
        .with_value_to_string(formatters::v2s_f32_hz_then_khz(1))
        .with_string_to_value(formatters::s2v_f32_hz_then_khz())
}

fn db_param(name: &'static str, min: f32, max: f32, default: f32) -> FloatParam {
    FloatParam::new(name, default, FloatRange::Linear { min, max })
        .with_unit(" dB")
        .with_step_size(0.1)
}

impl Default for NeuralTrackParams {
    fn default() -> Self {
        Self {
            input_db: db_param("Input", -24.0, 24.0, 0.0),
            low_db: db_param("Low shelf", -12.0, 12.0, 0.0),
            mid_db: db_param("Mid", -12.0, 12.0, 0.0),
            high_db: db_param("High shelf", -12.0, 12.0, 0.0),
            low_freq: hz_param("Low Freq", 20.0, 1_000.0, EQ_LOW_HZ),
            mid_freq: hz_param("Mid Freq", 40.0, 16_000.0, EQ_MID_HZ),
            mid_q: FloatParam::new(
                "Mid Q",
                EQ_MID_Q,
                FloatRange::Skewed { min: 0.2, max: 6.0, factor: FloatRange::skew_factor(-1.5) },
            )
            .with_step_size(0.01),
            high_freq: hz_param("High Freq", 1_000.0, 20_000.0, EQ_HIGH_HZ),
            dyn_tone: FloatParam::new("Dynamic EQ", 0.0, FloatRange::Linear { min: 0.0, max: 1.0 })
                .with_unit("%")
                .with_value_to_string(formatters::v2s_f32_percentage(0))
                .with_string_to_value(formatters::s2v_f32_percentage()),
            glue: FloatParam::new(
                "Glue",
                0.0,
                FloatRange::Linear { min: 0.0, max: 1.0 },
            )
            .with_unit("%")
            .with_value_to_string(formatters::v2s_f32_percentage(0))
            .with_string_to_value(formatters::s2v_f32_percentage()),
            mb_amount: FloatParam::new("Multiband", 0.0, FloatRange::Linear { min: 0.0, max: 1.0 })
                .with_unit("%")
                .with_value_to_string(formatters::v2s_f32_percentage(0))
                .with_string_to_value(formatters::s2v_f32_percentage()),
            width: FloatParam::new("Width", 1.0, FloatRange::Linear { min: 0.0, max: 2.0 })
                .with_unit("x")
                .with_value_to_string(formatters::v2s_f32_rounded(2)),
            output_db: db_param("Output", -24.0, 24.0, 0.0),
            ceiling_db: db_param("Ceiling", -12.0, 0.0, -1.0),
            clip: FloatParam::new("Clip", 0.0, FloatRange::Linear { min: 0.0, max: 1.0 })
                .with_unit("%")
                .with_value_to_string(formatters::v2s_f32_percentage(0))
                .with_string_to_value(formatters::s2v_f32_percentage()),
            ai_assist: BoolParam::new("AI Assist", true),
            ai_strength: FloatParam::new(
                "AI Strength",
                0.8,
                FloatRange::Linear { min: 0.0, max: 1.0 },
            )
            .with_unit("%")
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
            editor_zoom: Arc::new(Mutex::new(1.0)),
        }
    }
}

pub struct NeuralTrack {
    params: Arc<NeuralTrackParams>,
    editor_state: Arc<EguiEditorState>,
    repaint_notifier: RepaintNotifier,
    telemetry: Arc<Telemetry>,
    reference: Arc<ReferenceTarget>,

    engine: Engine,

    bypass_mix: f32,
    bypass_coeff: f32,
    peak_in: f32,
    peak_out: f32,
    true_peak: f32,
    /// Transport state of the previous buffer; a start of playback restarts the mix check.
    was_playing: bool,
}

impl Default for NeuralTrack {
    fn default() -> Self {
        Self {
            params: Arc::new(NeuralTrackParams::default()),
            editor_state: EguiEditorState::from_size(LogicalSize::new(editor::SIZE.0, editor::SIZE.1), 1.0),
            repaint_notifier: RepaintNotifier::new(),
            telemetry: Arc::new(Telemetry::default()),
            reference: Arc::new(ReferenceTarget::new()),
            engine: Engine::new(48_000.0),
            bypass_mix: 1.0,
            bypass_coeff: 0.01,
            peak_in: 0.0,
            peak_out: 0.0,
            true_peak: 0.0,
            was_playing: false,
        }
    }
}

impl NeuralTrack {
    fn controls(&self) -> Controls {
        let p = &self.params;
        Controls {
            manual: ChainParams {
                input_db: p.input_db.value(),
                low_db: p.low_db.value(),
                mid_db: p.mid_db.value(),
                high_db: p.high_db.value(),
                low_hz: p.low_freq.value(),
                mid_hz: p.mid_freq.value(),
                mid_q: p.mid_q.value(),
                high_hz: p.high_freq.value(),
                output_db: p.output_db.value(),
                ceiling_db: p.ceiling_db.value(),
                glue: p.glue.value(),
                width: p.width.value(),
                clip: p.clip.value(),
                mb_amount: p.mb_amount.value(),
                dyn_tone: p.dyn_tone.value(),
                ..ChainParams::default()
            },
            ai_assist: p.ai_assist.value(),
            ai_strength: p.ai_strength.value(),
            target_lufs: p.target_lufs.value(),
            ai_hold: p.ai_hold.value(),
            ref_match: p.ref_match.value(),
            reference: self.reference.get(),
            bypass_eq: p.bypass_eq.value(),
            bypass_dyn: p.bypass_dyn.value(),
            bypass_img: p.bypass_img.value(),
            bypass_max: p.bypass_max.value(),
            gain_match: p.gain_match.value(),
        }
    }

    /// Publish the engine's latest analysis step to the editor.
    fn publish_analysis(&self) {
        let (t, e) = (&self.telemetry, &self.engine);
        let features = e.last_features;
        t.set(&t.loudness, features.loudness_db);
        t.set(&t.crest, features.crest_db);
        t.set(&t.correlation, features.correlation);
        t.set(&t.low, features.low_ratio);
        t.set(&t.mid, features.mid_ratio);
        t.set(&t.high, features.high_ratio);
        for (field, db) in t.tone.iter().zip(e.last_tone.db) {
            t.set(field, db);
        }
        t.set(&t.ai_active, if self.params.ai_assist.value() { 1.0 } else { 0.0 });
        t.set(&t.learn_progress, e.learn_progress());

        let (ai, bands) = (e.last_ai, e.bands());
        t.set(&t.ai_input, ai.input_db);
        // The EQ chips show the fitted tone correction at three anchor bands; the model itself
        // does not predict tone.
        t.set(&t.ai_low, bands[2]);
        t.set(&t.ai_mid, bands[5]);
        t.set(&t.ai_high, bands[8]);
        for (field, db) in t.eq_bands.iter().zip(bands) {
            t.set(field, db);
        }
        t.set(&t.ai_glue, ai.glue);
        t.set(&t.ai_width, ai.width);
        t.set(&t.ai_output, ai.output_db);
        t.set(&t.ai_clip, e.ai_clip);

        let (dry_db, wet_db) = (e.matcher.dry_db(), e.matcher.wet_db());
        let (trim_dry, trim_wet) = e.matcher.trims_db();
        t.set(&t.st_in, dry_db);
        t.set(&t.st_out, wet_db);
        t.set(&t.trim_dry_db, trim_dry);
        t.set(&t.trim_wet_db, trim_wet);
        t.hist_push(dry_db, wet_db);
        t.set(&t.target_unreachable, if e.unreachable { 1.0 } else { 0.0 });
        t.set(&t.target_trim_db, e.target_trim);

        t.set(&t.out_integrated, e.out_lufs.loudness_db());
        t.set(&t.mix_progress, (e.mix.count() as f32 / MIN_INTERVALS as f32).min(1.0));
        let findings = e.mix_summary().map(|m| diagnose(&m)).unwrap_or_default();
        for (k, f) in findings.iter().enumerate() {
            let (code, value) = f.map_or((0, 0.0), |f| ((f.code as u32) << 8 | f.band as u32, f.value));
            t.mix_codes[k].store(code, Ordering::Relaxed);
            t.set(&t.mix_values[k], value);
        }
    }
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

impl Plugin for NeuralTrack {
    const NAME: &'static str = "Neural Track";
    const VENDOR: &'static str = "EON Audio";
    const URL: &'static str = "https://github.com/eefsowa-source/neural-track";
    const EMAIL: &'static str = "hello@eon.audio";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[AudioIOLayout {
        main_input_channels: NonZeroU32::new(2),
        main_output_channels: NonZeroU32::new(2),
        ..AudioIOLayout::const_default()
    }];

    const SAMPLE_ACCURATE_AUTOMATION: bool = false;

    type Editor = EguiEditor<editor::NeuralTrackEditor>;
    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn editor(&mut self, _async_executor: AsyncExecutor<Self>) -> Option<Self::Editor> {
        // The layout is fixed, so the editor scales instead of reflowing. Open at the size the
        // last session was left at; the editor then derives its zoom from the real window size.
        let zoom = self
            .params
            .editor_zoom
            .lock()
            .map(|z| z.clamp(editor::ZOOM_RANGE.0, editor::ZOOM_RANGE.1))
            .unwrap_or(1.0);
        self.editor_state = EguiEditorState::from_size(
            LogicalSize::new(
                editor::SIZE.0 * zoom as f64,
                editor::SIZE.1 * zoom as f64,
            ),
            1.0,
        );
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
        self.engine.prepare(sr);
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
        // Every path, the wire and bypass included, is delayed by the clipper and the lookahead.
        // Report it so the DAW can compensate.
        context.set_latency_samples(LATENCY_SAMPLES as u32);
        self.bypass_coeff = 1.0 - (-1.0 / (BYPASS_FADE_MS / 1000.0 * sr)).exp();
        true
    }

    fn reset(&mut self) {
        self.engine.reset();
        self.bypass_mix = 1.0;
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
        let playing = context.transport().playing;
        if (playing && !self.was_playing) || self.telemetry.mix_reset.swap(false, Ordering::Relaxed) {
            self.engine.reset_mix();
        }
        self.was_playing = playing;
        let controls = self.controls();
        self.engine.set_controls(&controls);

        let output = buffer.as_slice();
        if output.len() < 2 {
            return ProcessStatus::Normal;
        }
        let (head, tail) = output.split_at_mut(1);
        let left = &mut head[0];
        let right = &mut tail[0];
        let n = left.len();

        let bypass_target = if self.params.bypass.value() { 0.0 } else { 1.0 };
        let editor_open = self.editor_state.is_open();

        for i in 0..n {
            let l = finite_or_zero(left[i]);
            let r = finite_or_zero(right[i]);

            self.peak_in = self.peak_in.max(l.abs().max(r.abs()));

            let f = self.engine.process(l, r);
            if f.analysed {
                self.publish_analysis();
            }
            let ((l, r), (wet_l, wet_r)) = (f.dry, f.wet);
            let (gain_dry, gain_wet) = (f.gain_dry, f.gain_wet);
            self.bypass_mix += self.bypass_coeff * (bypass_target - self.bypass_mix);
            let mix = self.bypass_mix;
            left[i] = flush_subnormal(l * gain_dry * (1.0 - mix) + wet_l * gain_wet * mix);
            right[i] = flush_subnormal(r * gain_dry * (1.0 - mix) + wet_r * gain_wet * mix);
            let out_peak = left[i].abs().max(right[i].abs());
            self.peak_out = self.peak_out.max(out_peak);
            // The true peak is never below the sample peak, which also covers the dry path in bypass.
            self.true_peak = self.true_peak.max(self.engine.chain.true_peak() * gain_wet * mix).max(out_peak);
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
            t.set(&t.limiter_gain, self.engine.chain.limiter_gain());
        }
        self.peak_in = 0.0;
        self.peak_out = 0.0;
        self.true_peak = 0.0;

        ProcessStatus::Normal
    }
}

impl ClapPlugin for NeuralTrack {
    const CLAP_ID: &'static str = "com.eonaudio.neural-track";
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

impl Vst3Plugin for NeuralTrack {
    const VST3_CLASS_ID: [u8; 16] = *b"EonNeuralTrack01";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] = &[
        Vst3SubCategory::Fx,
        Vst3SubCategory::Mastering,
        Vst3SubCategory::Eq,
        Vst3SubCategory::Dynamics,
        Vst3SubCategory::Stereo,
    ];
}

nice_export_clap!(NeuralTrack);
nice_export_vst3!(NeuralTrack);

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(i: usize, amp: f32) -> f32 {
        amp * (std::f32::consts::TAU * 1000.0 * i as f32 / 48_000.0).sin()
    }

    /// The editor draws the live input curve over the target, so the ten-band profile has to
    /// reach telemetry on every analysis step.
    #[test]
    fn the_input_tone_curve_reaches_telemetry() {
        let mut plugin = NeuralTrack::default();
        for i in 0..96_000 {
            let s = sine(i, 0.2);
            plugin.engine.tone.process(s, s);
        }
        plugin.engine.run_analysis();
        plugin.publish_analysis();
        let db: [f32; N_BANDS] =
            std::array::from_fn(|k| Telemetry::get(&plugin.telemetry.tone[k]));
        assert!(db.iter().all(|d| d.is_finite()), "{db:?}");
        let loudest = (0..N_BANDS)
            .max_by(|a, b| db[*a].total_cmp(&db[*b]))
            .unwrap();
        assert_eq!(loudest, 5, "1 kHz belongs to the 1 kHz band: {db:?}");
    }

    /// A pure tone is nothing like a master, so after 10 s the mix check must report it, and a
    /// reset from the editor must clear it.
    #[test]
    fn the_mix_check_reaches_telemetry_and_resets() {
        let mut plugin = NeuralTrack::default();
        plugin.engine.set_controls(&plugin.controls());
        for i in 0..48_000 * 11 {
            let s = sine(i, 0.2);
            if plugin.engine.process(s, s).analysed {
                plugin.publish_analysis();
            }
        }
        let t = &plugin.telemetry;
        assert_eq!(Telemetry::get(&t.mix_progress), 1.0);
        let first = t.mix_codes[0].load(Ordering::Relaxed);
        assert!(neural_track_dsp::diagnose::Code::from_u8((first >> 8) as u8).is_some(), "{first}");
        assert!(Telemetry::get(&t.out_integrated) > -40.0);

        plugin.engine.reset_mix();
        plugin.engine.run_analysis();
        plugin.publish_analysis();
        assert!(Telemetry::get(&t.mix_progress) < 0.1);
        assert_eq!(t.mix_codes[0].load(Ordering::Relaxed), 0);
    }

    /// `Controls::default()` is what `render` runs, so it has to be the plugin's default state.
    #[test]
    fn default_params_are_the_default_controls() {
        assert_eq!(NeuralTrack::default().controls(), Controls::default());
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
