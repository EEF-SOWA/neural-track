//! Feature vector, mastering settings and the reference teacher.
//!
//! The on-device network is trained to reproduce [`reference_master()`] over a synthetic
//! distribution of mix measurements. The teacher is a deterministic, hand-written mastering
//! policy. Its loudness-gain and output-trim constants are calibrated against the *marginal*
//! statistics of the MixCheck Studio dataset (RoEx/QMUL, AES 157th, Zenodo DOI
//! 10.5281/zenodo.13683186; n = 150,271 masters / 67,838 mixes). Marginals only: the dataset
//! has no per-track mix→master pairs and no chain parameters, so band-balance, glue and width
//! constants remain hand-set. See `docs/datasets.md` and `docs/model-report.md`.

pub const N_FEATURES: usize = 11;
pub const N_SETTINGS: usize = 7;

/// Reference low/mid/high energy balance used by the teacher.
pub const REFERENCE_BANDS: [f32; 3] = [0.33, 0.45, 0.22];

/// Per-band gain correction that moves `current` ratios towards `target`.
///
/// 24 dB per unit ratio difference, limited to ±3 dB. The limit keeps a reference match from
/// dominating the model's suggestion; the chain still smooths the result per sample.
pub fn reference_eq_gains(current: [f32; 3], target: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|i| ((target[i] - current[i]) * 24.0).clamp(-3.0, 3.0))
}

/// Physical ranges used to map features and settings to the network's [-1, 1] domain.
pub const FEATURE_MIN: [f32; N_FEATURES] = [
    -40.0, // loudness_db
    0.0,   // crest_db
    0.0,   // low_ratio
    0.0,   // mid_ratio
    0.0,   // high_ratio
    -6.0,  // dynamics_db
    -1.0,  // correlation
    -36.0, // peak_db
    0.0,   // transient_density
    0.0,   // centroid
    -24.0, // target_lufs
];

pub const FEATURE_MAX: [f32; N_FEATURES] = [
    0.0,  // loudness_db
    24.0, // crest_db
    1.0,  // low_ratio
    1.0,  // mid_ratio
    1.0,  // high_ratio
    12.0, // dynamics_db
    1.0,  // correlation
    6.0,  // peak_db
    1.0,  // transient_density
    1.0,  // centroid
    -8.0, // target_lufs
];

pub const SETTING_MIN: [f32; N_SETTINGS] = [
    -12.0, // input_db
    -6.0,  // low_db
    -6.0,  // mid_db
    -6.0,  // high_db
    0.0,   // glue
    0.7,   // width
    -6.0,  // output_db
];

pub const SETTING_MAX: [f32; N_SETTINGS] = [
    12.0, // input_db
    6.0,  // low_db
    6.0,  // mid_db
    6.0,  // high_db
    1.0,  // glue
    1.3,  // width
    6.0,  // output_db
];

/// Measurements of the *input* signal, taken before any mastering is applied. Analysing the
/// input (rather than the output) keeps the inference loop free of feedback.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Features {
    /// K-weighted loudness estimate, in LUFS-like dB. Not BS.1770 compliant.
    pub loudness_db: f32,
    /// Peak-to-RMS ratio in dB over the analysis window.
    pub crest_db: f32,
    pub low_ratio: f32,
    pub mid_ratio: f32,
    pub high_ratio: f32,
    /// Short-term minus long-term RMS level, in dB.
    pub dynamics_db: f32,
    /// Stereo correlation, -1..1.
    pub correlation: f32,
    /// Sample peak in dBFS.
    pub peak_db: f32,
    /// Fraction of samples exceeding the short-term RMS envelope by 1.8x.
    pub transient_density: f32,
    /// Coarse spectral centroid on a 0..1 log-frequency scale.
    pub centroid: f32,
    /// User-selected loudness target, in LUFS-like dB.
    pub target_lufs: f32,
}

impl Default for Features {
    fn default() -> Self {
        Self {
            loudness_db: -24.0,
            crest_db: 10.0,
            low_ratio: REFERENCE_BANDS[0],
            mid_ratio: REFERENCE_BANDS[1],
            high_ratio: REFERENCE_BANDS[2],
            dynamics_db: 3.0,
            correlation: 0.7,
            peak_db: -6.0,
            transient_density: 0.2,
            centroid: 0.45,
            target_lufs: -14.0,
        }
    }
}

/// The seven parameters the network predicts. `ceiling_db` is deliberately not predicted: a
/// delivery ceiling is a user/spec decision, not a musical one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub input_db: f32,
    pub low_db: f32,
    pub mid_db: f32,
    pub high_db: f32,
    pub glue: f32,
    pub width: f32,
    pub output_db: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            input_db: 0.0,
            low_db: 0.0,
            mid_db: 0.0,
            high_db: 0.0,
            glue: 0.0,
            width: 1.0,
            output_db: 0.0,
        }
    }
}

pub fn normalize(value: f32, min: f32, max: f32) -> f32 {
    (2.0 * (value - min) / (max - min) - 1.0).clamp(-1.0, 1.0)
}

pub fn denormalize(value: f32, min: f32, max: f32) -> f32 {
    let t = (value.clamp(-1.0, 1.0) + 1.0) * 0.5;
    min + t * (max - min)
}

impl Features {
    pub fn as_array(&self) -> [f32; N_FEATURES] {
        [
            self.loudness_db,
            self.crest_db,
            self.low_ratio,
            self.mid_ratio,
            self.high_ratio,
            self.dynamics_db,
            self.correlation,
            self.peak_db,
            self.transient_density,
            self.centroid,
            self.target_lufs,
        ]
    }

    /// Build a feature vector from raw physical values, clamping each to its declared range.
    /// Used by the CSV ingestion path so out-of-range measurements cannot saturate the network.
    pub fn from_array(raw: [f32; N_FEATURES]) -> Self {
        let mut clamped = raw;
        for i in 0..N_FEATURES {
            clamped[i] = raw[i].clamp(FEATURE_MIN[i], FEATURE_MAX[i]);
        }
        Self {
            loudness_db: clamped[0],
            crest_db: clamped[1],
            low_ratio: clamped[2],
            mid_ratio: clamped[3],
            high_ratio: clamped[4],
            dynamics_db: clamped[5],
            correlation: clamped[6],
            peak_db: clamped[7],
            transient_density: clamped[8],
            centroid: clamped[9],
            target_lufs: clamped[10],
        }
    }

    pub fn normalized(&self) -> [f32; N_FEATURES] {
        let raw = self.as_array();
        let mut out = [0.0; N_FEATURES];
        for i in 0..N_FEATURES {
            out[i] = normalize(raw[i], FEATURE_MIN[i], FEATURE_MAX[i]);
        }
        out
    }
}

impl Settings {
    pub fn as_array(&self) -> [f32; N_SETTINGS] {
        [
            self.input_db,
            self.low_db,
            self.mid_db,
            self.high_db,
            self.glue,
            self.width,
            self.output_db,
        ]
    }

    pub fn normalized(&self) -> [f32; N_SETTINGS] {
        let raw = self.as_array();
        let mut out = [0.0; N_SETTINGS];
        for i in 0..N_SETTINGS {
            out[i] = normalize(raw[i], SETTING_MIN[i], SETTING_MAX[i]);
        }
        out
    }

    pub fn from_normalized(values: &[f32; N_SETTINGS]) -> Self {
        let mut raw = [0.0; N_SETTINGS];
        for i in 0..N_SETTINGS {
            raw[i] = denormalize(values[i], SETTING_MIN[i], SETTING_MAX[i]);
        }
        Self {
            input_db: raw[0],
            low_db: raw[1],
            mid_db: raw[2],
            high_db: raw[3],
            glue: raw[4],
            width: raw[5],
            output_db: raw[6],
        }
    }

    pub fn clamp_to_ranges(&mut self) {
        let mut raw = self.as_array();
        for i in 0..N_SETTINGS {
            raw[i] = raw[i].clamp(SETTING_MIN[i], SETTING_MAX[i]);
        }
        *self = Self {
            input_db: raw[0],
            low_db: raw[1],
            mid_db: raw[2],
            high_db: raw[3],
            glue: raw[4],
            width: raw[5],
            output_db: raw[6],
        };
    }
}

/// The reference mastering policy. Used offline to generate training labels and in tests; it is
/// never called on the audio thread. All terms are pure scalar arithmetic.
pub fn reference_master(f: &Features) -> Settings {
    // Move most of the way towards the loudness target, leaving headroom for the glue stage.
    // Gain slope and offset calibrated on MixCheck marginals: mixes sit 5.9 dB (median) below
    // the masters they end up as, and masters land near the requested loudness, so the chain
    // must supply a bit more than 0.7x of the loudness error once glue density is accounted
    // for. n = 150,271 masters / 67,838 mixes (Zenodo 10.5281/zenodo.13683186).
    let loudness_error = f.target_lufs - f.loudness_db;
    let input_db = (0.82 * loudness_error - 0.5).clamp(-12.0, 12.0);

    // Correct the tonal balance towards the reference curve. The mean is removed afterwards so
    // the EQ section changes tone, not overall level.
    let low = (REFERENCE_BANDS[0] - f.low_ratio) * 22.0;
    let mid = (REFERENCE_BANDS[1] - f.mid_ratio) * 18.0;
    let high = (REFERENCE_BANDS[2] - f.high_ratio) * 24.0 + (0.5 - f.centroid) * 2.0;
    let mean = (low + mid + high) / 3.0;
    let low_db = (low - mean).clamp(-6.0, 6.0);
    let mid_db = (mid - mean).clamp(-6.0, 6.0);
    let high_db = (high - mean).clamp(-6.0, 6.0);

    // Dense, low-crest material needs little glue; dynamic material benefits from more.
    let glue = ((f.crest_db - 8.0) / 12.0 * 0.8 + f.dynamics_db / 30.0).clamp(0.0, 1.0);

    // Narrow the stereo field slightly when correlation is low (phase risk), widen a near-mono mix.
    let width = (1.0 + (0.90 - f.correlation) * 0.35 - f.transient_density * 0.05).clamp(0.7, 1.3);

    // Trim the output so the predicted peak sits just under the limiter ceiling. Measured
    // masters ride their sample peak at the ceiling (median +0.2 dBFS, i.e. true-peak limited
    // into 0 dBFS), so the trim aims closer to the ceiling than a conservative -1 dB target and
    // lets the lookahead limiter perform the final gain riding.
    let eq_peak_allowance = 0.5 * low_db.max(mid_db).max(high_db).max(0.0);
    let predicted_peak = f.peak_db + input_db + eq_peak_allowance;
    let output_db = (-0.6 - predicted_peak).clamp(-6.0, 6.0) * 0.7;

    Settings {
        input_db,
        low_db,
        mid_db,
        high_db,
        glue,
        width,
        output_db,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_round_trips() {
        let f = Features::default();
        let mut out = [0.0; N_FEATURES];
        for (i, value) in f.as_array().iter().enumerate() {
            out[i] = denormalize(
                normalize(*value, FEATURE_MIN[i], FEATURE_MAX[i]),
                FEATURE_MIN[i],
                FEATURE_MAX[i],
            );
        }
        for (i, value) in f.as_array().iter().enumerate() {
            assert!(
                (out[i] - value).abs() < 1e-5,
                "feature {i}: {} vs {}",
                out[i],
                value
            );
        }
    }

    #[test]
    fn reference_master_is_neutral_on_a_reference_mix() {
        let mut f = Features::default();
        f.loudness_db = -14.0;
        f.crest_db = 8.0;
        f.dynamics_db = 0.0;
        f.correlation = 0.9;
        f.peak_db = -9.0;
        f.transient_density = 0.0;
        f.centroid = 0.5;
        let s = reference_master(&f);
        assert!(s.input_db.abs() < 1.1, "input {}", s.input_db);
        assert!(s.low_db.abs() < 0.01 && s.mid_db.abs() < 0.01 && s.high_db.abs() < 0.01);
        assert!(s.glue.abs() < 0.01, "glue {}", s.glue);
        assert!((s.width - 1.0).abs() < 0.01);
    }

    #[test]
    fn reference_master_stays_in_ranges_for_extremes() {
        for loudness in [-40.0, -24.0, -8.0, 0.0] {
            for crest in [0.0, 12.0, 24.0] {
                for tilt in [0.0, 0.5, 1.0] {
                    let mut f = Features::default();
                    f.loudness_db = loudness;
                    f.crest_db = crest;
                    f.low_ratio = tilt;
                    f.mid_ratio = (1.0 - tilt) * 0.6;
                    f.high_ratio = (1.0 - tilt) * 0.4;
                    let mut s = reference_master(&f);
                    s.clamp_to_ranges();
                    for (i, v) in s.as_array().iter().enumerate() {
                        assert!(v.is_finite());
                        assert!(*v >= SETTING_MIN[i] - 1e-4 && *v <= SETTING_MAX[i] + 1e-4);
                    }
                }
            }
        }
    }

    #[test]
    fn reference_eq_moves_towards_the_target_and_stays_bounded() {
        assert_eq!(reference_eq_gains([0.33, 0.45, 0.22], [0.33, 0.45, 0.22]), [0.0; 3]);

        let gains = reference_eq_gains([0.20, 0.50, 0.30], [0.33, 0.45, 0.22]);
        assert!(gains[0] > 0.0, "a bass-light mix needs low gain: {gains:?}");
        assert!(gains[1] < 0.0, "a mid-heavy mix needs mid cut: {gains:?}");
        assert!(gains[2] < 0.0, "a bright mix needs high cut: {gains:?}");
        assert!(gains.iter().all(|g| g.abs() <= 3.0), "{gains:?}");

        assert_eq!(reference_eq_gains([0.0; 3], [1.0, 0.0, 0.0]), [3.0, 0.0, 0.0]);
    }
}
