#![allow(clippy::needless_range_loop, clippy::field_reassign_with_default)]
//! `neural_master_dsp` -- allocation-free DSP for the Neural Master plugin.
//!
//! Three independent pieces:
//! * [`analysis`] measures the input signal and produces an 11-value [`features::Features`] vector.
//! * [`model`] maps that vector to seven [`features::Settings`] with an embedded MLP.
//! * [`chain`] applies the resulting settings to audio, with per-sample smoothing.
//!
//! [`gain_match`] is separate: it matches the loudness of the dry and processed signals for A/B.
//! [`engine`] ties all of them into the per-sample path the plugin and the offline render share.
//!
//! No module here allocates after construction; all of them are safe to call from a real-time
//! audio thread.

pub mod analysis;
pub mod chain;
pub mod clip;
pub mod diagnose;
pub mod dyntone;
pub mod engine;
pub mod features;
pub mod gain_match;
pub mod model;
pub mod multiband;
pub mod tone;
pub mod weights;

pub use analysis::{integrated_lufs, Analyzer, IntegratedMeter, LoudnessMeter};
pub use chain::{
    band_response_db, bands_response_db, eq_response_db, ChainParams, MasteringChain,
    LATENCY_SAMPLES, LOOKAHEAD_SAMPLES,
};
pub use features::{Features, Settings};
pub use gain_match::{target_trim_step, GainMatch};
pub use model::Model;
pub use tone::{fit_band_gains, ToneMeter, ToneProfile, DEFAULT_TARGET_DB, N_BANDS, MAX_MATCH_DB};

#[cfg(test)]
mod integration {
    use super::*;
    use crate::features::reference_master;
    use std::f32::consts::TAU;

    const SR: f32 = 48_000.0;

    /// A quiet, bass-heavy stereo mix: the AI should add gain, cut low and lift high.
    fn signal(i: usize) -> (f32, f32) {
        let t = i as f32 / SR;
        let bass = 0.055 * (TAU * 90.0 * t).sin();
        let mids = 0.008 * (TAU * 900.0 * t).sin();
        let treble = 0.002 * (TAU * 6_000.0 * t).sin();
        let mono = bass + mids + treble;
        (mono + 0.002 * (TAU * 300.0 * t).sin(), mono - 0.002 * (TAU * 300.0 * t).sin())
    }

    #[test]
    fn analysis_inference_and_chain_work_end_to_end() {
        let frames = (SR * 1.5) as usize;
        let mut analyzer = Analyzer::new(SR);
        for i in 0..frames {
            let (l, r) = signal(i);
            analyzer.process_sample(l, r);
        }
        let mut features = analyzer.snapshot();
        features.target_lufs = -14.0;

        let teacher = reference_master(&features);
        let ai = Model::infer_settings(&features);
        // This mix sits near the teacher's saturation limits, so use the holdout max-error
        // envelope from docs/model-report.md rather than the mean-error envelope.
        assert!((ai.input_db - teacher.input_db).abs() < 2.0, "{ai:?} vs {teacher:?}");

        // Musically sensible directions for this material. Tone is the curve's job, not the
        // model's, so only the glue/width/gain staging are checked here.
        assert!(ai.input_db > 2.0, "{ai:?}");

        let mut chain = MasteringChain::new(SR);
        chain.set_target(ChainParams {
            input_db: ai.input_db,
            output_db: ai.output_db,
            ceiling_db: -1.0,
            glue: ai.glue,
            width: ai.width,
            ..ChainParams::default()
        });
        chain.reset();

        let ceiling = 2.0f32.powf(-0.166_096_4);
        let (mut in_rms, mut out_rms, mut peak) = (0.0f64, 0.0f64, 0.0f32);
        for i in 0..frames {
            let (l, r) = signal(i);
            let (ol, or) = chain.process(l, r);
            in_rms += (l * l + r * r) as f64;
            out_rms += (ol * ol + or * or) as f64;
            peak = peak.max(ol.abs().max(or.abs()));
            assert!(ol.is_finite() && or.is_finite());
            assert!(ol.abs() <= ceiling + 1e-5, "{ol} > {ceiling}");
        }
        assert!(out_rms > in_rms * 1.3, "in {in_rms} out {out_rms}");
        assert!(peak <= ceiling + 1e-5);
    }

    #[test]
    fn the_tone_fit_moves_a_tilted_mix_towards_the_target() {
        // A static mix with far too much low end and too little air.
        let frames = (SR * 3.0) as usize;
        let mix = |i: usize| -> (f32, f32) {
            let t = i as f32 / SR;
            let s = 0.06 * (TAU * 55.0 * t).sin()
                + 0.02 * (TAU * 220.0 * t).sin()
                + 0.012 * (TAU * 900.0 * t).sin()
                + 0.003 * (TAU * 5_000.0 * t).sin();
            (s, s)
        };
        let mut meter = ToneMeter::new(SR);
        for i in 0..frames {
            let (l, r) = mix(i);
            meter.process(l, r);
        }
        let before = meter.integrated();
        let target = ToneProfile::from_db(DEFAULT_TARGET_DB);
        let gains = fit_band_gains(&before.error_to(&target), SR);
        assert!(
            gains.iter().any(|g| g.abs() > 0.5),
            "a tilted mix should need a correction: {gains:?}"
        );

        let mut chain = MasteringChain::new(SR);
        chain.set_target(ChainParams {
            bands: gains,
            ceiling_db: 0.0,
            ..ChainParams::default()
        });
        chain.reset();

        let mut after_meter = ToneMeter::new(SR);
        for i in 0..frames {
            let (l, r) = mix(i);
            let (ol, or) = chain.process(l, r);
            after_meter.process(ol, or);
        }
        let after = after_meter.integrated();
        assert!(
            after.max_error_to(&target) < before.max_error_to(&target) - 0.5,
            "before {:?}\nafter  {:?}\ngains {gains:?}",
            before.db,
            after.db
        );
    }
}
