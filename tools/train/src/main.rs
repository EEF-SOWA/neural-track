#![allow(clippy::needless_range_loop, clippy::manual_is_multiple_of)]
//! Offline distillation of the reference mastering teacher into the on-device MLP.
//!
//! `cargo run --release -p neural-track-train`
//!
//! Generates `dsp/src/weights.rs` and `docs/model-report.md`. No third-party dependencies: the
//! network, gradients and Adam optimiser are plain Rust, so the trainer and the inference code
//! share exactly the same feature/parameter definitions from `neural_track_dsp`.

use neural_track_dsp::features::{
    normalize, reference_master, denormalize, Features, Settings, FEATURE_MAX, FEATURE_MIN,
    N_FEATURES, N_SETTINGS, SETTING_MAX, SETTING_MIN,
};
use neural_track_dsp::model::{N_HIDDEN1, N_HIDDEN2};
use neural_track_dsp::engine::{Controls, Engine};
use neural_track_dsp::{
    fit_band_gains, integrated_lufs, Analyzer, ChainParams, MasteringChain, ToneMeter,
    ToneProfile, DEFAULT_TARGET_DB, N_BANDS,
};
use std::fs;
use std::process;

const SEED: u64 = 0x2545_F491_4F6C_DD1D;
const HOLDOUT_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
const STEPS: usize = 5_000;
const BATCH: usize = 64;
const LR: f32 = 0.004;
const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
const ADAM_EPS: f32 = 1e-8;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 11) as f32 / (1u64 << 53) as f32
    }
}

/// Draw a plausible mix measurement. The distribution is deliberately broad so the network does
/// not extrapolate wildly on unusual material. `tests::sample` in dsp/src/model.rs mirrors this.
fn sample(rng: &mut Rng) -> Features {
    let loudness_db = -34.0 + rng.next() * 27.0;
    let crest_db = 3.0 + rng.next() * 17.0;
    let a = 0.05 + rng.next() * 1.0;
    let b = 0.05 + rng.next() * 1.0;
    let c = 0.05 + rng.next() * 1.0;
    let sum = a + b + c;
    Features {
        loudness_db,
        crest_db,
        low_ratio: a / sum,
        mid_ratio: b / sum,
        high_ratio: c / sum,
        dynamics_db: -3.0 + rng.next() * 12.0,
        correlation: -0.2 + rng.next() * 1.2,
        peak_db: (loudness_db + crest_db - 3.0).clamp(-36.0, 6.0),
        transient_density: rng.next() * 0.7,
        centroid: 0.2 + rng.next() * 0.6,
        target_lufs: -20.0 + rng.next() * 11.0,
    }
}

struct Layer {
    w: Vec<f32>,
    b: Vec<f32>,
    gw: Vec<f32>,
    gb: Vec<f32>,
    mw: Vec<f32>,
    vw: Vec<f32>,
    mb: Vec<f32>,
    vb: Vec<f32>,
}

impl Layer {
    fn new(rows: usize, cols: usize, rng: &mut Rng) -> Self {
        let scale = (6.0 / (rows + cols) as f32).sqrt();
        let w: Vec<f32> = (0..rows * cols)
            .map(|_| (rng.next() * 2.0 - 1.0) * scale)
            .collect();
        let b = vec![0.0; rows];
        Self {
            gw: vec![0.0; rows * cols],
            gb: vec![0.0; rows],
            mw: vec![0.0; rows * cols],
            vw: vec![0.0; rows * cols],
            mb: vec![0.0; rows],
            vb: vec![0.0; rows],
            w,
            b,
        }
    }

    fn clear_grads(&mut self) {
        self.gw.fill(0.0);
        self.gb.fill(0.0);
    }

    fn adam(&mut self, step: usize) {
        let bc1 = 1.0 - BETA1.powi(step as i32);
        let bc2 = 1.0 - BETA2.powi(step as i32);
        for i in 0..self.w.len() {
            let g = self.gw[i];
            self.mw[i] = BETA1 * self.mw[i] + (1.0 - BETA1) * g;
            self.vw[i] = BETA2 * self.vw[i] + (1.0 - BETA2) * g * g;
            let m = self.mw[i] / bc1;
            let v = self.vw[i] / bc2;
            self.w[i] -= LR * m / (v.sqrt() + ADAM_EPS);
        }
        for i in 0..self.b.len() {
            let g = self.gb[i];
            self.mb[i] = BETA1 * self.mb[i] + (1.0 - BETA1) * g;
            self.vb[i] = BETA2 * self.vb[i] + (1.0 - BETA2) * g * g;
            let m = self.mb[i] / bc1;
            let v = self.vb[i] / bc2;
            self.b[i] -= LR * m / (v.sqrt() + ADAM_EPS);
        }
    }
}

struct Net {
    l1: Layer,
    l2: Layer,
    l3: Layer,
}

impl Net {
    fn new(rng: &mut Rng) -> Self {
        Self {
            l1: Layer::new(N_HIDDEN1, N_FEATURES, rng),
            l2: Layer::new(N_HIDDEN2, N_HIDDEN1, rng),
            l3: Layer::new(N_SETTINGS, N_HIDDEN2, rng),
        }
    }

    fn forward(&self, x: &[f32; N_FEATURES]) -> ([f32; N_HIDDEN1], [f32; N_HIDDEN2], [f32; N_SETTINGS]) {
        let mut a1 = [0.0f32; N_HIDDEN1];
        for i in 0..N_HIDDEN1 {
            let row = i * N_FEATURES;
            let mut sum = self.l1.b[i];
            for j in 0..N_FEATURES {
                sum += self.l1.w[row + j] * x[j];
            }
            a1[i] = sum.tanh();
        }

        let mut a2 = [0.0f32; N_HIDDEN2];
        for k in 0..N_HIDDEN2 {
            let row = k * N_HIDDEN1;
            let mut sum = self.l2.b[k];
            for i in 0..N_HIDDEN1 {
                sum += self.l2.w[row + i] * a1[i];
            }
            a2[k] = sum.tanh();
        }

        let mut y = [0.0f32; N_SETTINGS];
        for o in 0..N_SETTINGS {
            let row = o * N_HIDDEN2;
            let mut sum = self.l3.b[o];
            for k in 0..N_HIDDEN2 {
                sum += self.l3.w[row + k] * a2[k];
            }
            y[o] = sum;
        }
        (a1, a2, y)
    }

    fn clear_grads(&mut self) {
        self.l1.clear_grads();
        self.l2.clear_grads();
        self.l3.clear_grads();
    }

    /// One sample of backpropagation; gradients are accumulated over the batch.
    fn backward(
        &mut self,
        x: &[f32; N_FEATURES],
        a1: &[f32; N_HIDDEN1],
        a2: &[f32; N_HIDDEN2],
        y: &[f32; N_SETTINGS],
        target: &[f32; N_SETTINGS],
    ) -> f32 {
        let inv_batch = 1.0 / BATCH as f32;
        let mut dy = [0.0f32; N_SETTINGS];
        let mut loss = 0.0f32;
        for o in 0..N_SETTINGS {
            let err = y[o] - target[o];
            loss += 0.5 * err * err;
            dy[o] = err * inv_batch;
        }

        for o in 0..N_SETTINGS {
            let row = o * N_HIDDEN2;
            for k in 0..N_HIDDEN2 {
                self.l3.gw[row + k] += dy[o] * a2[k];
            }
            self.l3.gb[o] += dy[o];
        }

        let mut da2 = [0.0f32; N_HIDDEN2];
        for k in 0..N_HIDDEN2 {
            let mut sum = 0.0;
            for o in 0..N_SETTINGS {
                sum += dy[o] * self.l3.w[o * N_HIDDEN2 + k];
            }
            da2[k] = sum * (1.0 - a2[k] * a2[k]);
        }
        for k in 0..N_HIDDEN2 {
            let row = k * N_HIDDEN1;
            for i in 0..N_HIDDEN1 {
                self.l2.gw[row + i] += da2[k] * a1[i];
            }
            self.l2.gb[k] += da2[k];
        }

        let mut da1 = [0.0f32; N_HIDDEN1];
        for i in 0..N_HIDDEN1 {
            let mut sum = 0.0;
            for k in 0..N_HIDDEN2 {
                sum += da2[k] * self.l2.w[k * N_HIDDEN1 + i];
            }
            da1[i] = sum * (1.0 - a1[i] * a1[i]);
        }
        for i in 0..N_HIDDEN1 {
            let row = i * N_FEATURES;
            for j in 0..N_FEATURES {
                self.l1.gw[row + j] += da1[i] * x[j];
            }
            self.l1.gb[i] += da1[i];
        }
        loss
    }

    fn adam(&mut self, step: usize) {
        self.l1.adam(step);
        self.l2.adam(step);
        self.l3.adam(step);
    }
}

fn evaluate(net: &Net, count: usize) -> ([f32; N_SETTINGS], [f32; N_SETTINGS], f32) {
    let mut rng = Rng(HOLDOUT_SEED);
    let mut mae = [0.0f32; N_SETTINGS];
    let mut max_err = [0.0f32; N_SETTINGS];
    let mut mse = 0.0f32;
    for _ in 0..count {
        let f = sample(&mut rng);
        let (_, _, y) = net.forward(&f.normalized());
        let expected = reference_master(&f);
        let expected_n = expected.normalized();
        let predicted = Settings::from_normalized(&y.map(|v| v.clamp(-1.0, 1.0)));
        let predicted_a = predicted.as_array();
        let expected_a = expected.as_array();
        for i in 0..N_SETTINGS {
            let err = (predicted_a[i] - expected_a[i]).abs();
            mae[i] += err / count as f32;
            max_err[i] = max_err[i].max(err);
            let e = y[i].clamp(-1.0, 1.0) - expected_n[i];
            mse += e * e / (count * N_SETTINGS) as f32;
        }
    }
    (mae, max_err, mse)
}

fn array(name: &str, values: &[f32]) -> String {
    let mut out = format!("pub const {name}: [f32; {}] = [\n", values.len());
    for (i, v) in values.iter().enumerate() {
        if i % 8 == 0 {
            out.push_str("    ");
        }
        out.push_str(&format!("{:.9}, ", v));
        if i % 8 == 7 {
            out.push('\n');
        }
    }
    if values.len() % 8 != 0 {
        out.push('\n');
    }
    out.push_str("];\n");
    out
}

type Row = (Features, Settings);

/// One labelled CSV row plus the optional song it came from. The song keeps every row of a
/// track on the same side of the train/holdout split.
#[derive(Clone)]
struct Labelled {
    group: Option<String>,
    row: Row,
}

const FEATURE_HEADER: &str = "loudness_db,crest_db,low_ratio,mid_ratio,high_ratio,dynamics_db,correlation,peak_db,transient_density,centroid,target_lufs";
const SETTING_HEADER: &str = "input_db,glue,width,output_db";

/// One CSV row: 11 measured features followed by 4 mastering settings chosen for that mix.
/// An optional leading `song` column is accepted so the holdout can be split by song. The old
/// 7-setting rows (input, low, mid, high, glue, width, output) are still read; their three EQ
/// columns are ignored because tone now comes from the fitted ten-band curve, not the model.
fn parse_row(line: &str) -> Result<Labelled, String> {
    let parts: Vec<&str> = line.trim().split(',').map(str::trim).collect();
    let (group, values) = if parts.len() == N_FEATURES + N_SETTINGS + 1
        || parts.len() == N_FEATURES + 7 + 1
    {
        (Some(parts[0].to_string()), &parts[1..])
    } else {
        (None, &parts[..])
    };
    if values.len() != N_FEATURES + N_SETTINGS && values.len() != N_FEATURES + 7 {
        return Err(format!(
            "expected {} (4 settings), {} (legacy 7 settings) columns or either with a leading \
             `song`, found {}",
            N_FEATURES + N_SETTINGS,
            N_FEATURES + 7,
            parts.len()
        ));
    }
    let mut raw = [0.0f32; N_FEATURES + 7];
    let column_offset = if group.is_some() { 2 } else { 1 };
    for (i, part) in values.iter().enumerate() {
        let value: f32 = part
            .trim()
            .parse()
            .map_err(|_| format!("column {} is not a number: {part:?}", i + column_offset))?;
        if !value.is_finite() {
            return Err(format!("column {} is not finite", i + column_offset));
        }
        raw[i] = value;
    }
    let mut f_raw = [0.0f32; N_FEATURES];
    f_raw.copy_from_slice(&raw[..N_FEATURES]);
    // New layout: input, glue, width, output. Legacy: input, low, mid, high, glue, width, output.
    let (input_db, glue, width, output_db) = if values.len() == N_FEATURES + N_SETTINGS {
        (raw[11], raw[12], raw[13], raw[14])
    } else {
        (raw[11], raw[15], raw[16], raw[17])
    };
    let mut settings = Settings {
        input_db,
        glue,
        width,
        output_db,
    };
    settings.clamp_to_ranges();
    Ok(Labelled {
        group,
        row: (Features::from_array(f_raw), settings),
    })
}

fn load_csv(path: &str) -> Result<Vec<Labelled>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut rows = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let first = trimmed.split(',').next().unwrap_or("").trim();
        if first.eq_ignore_ascii_case("loudness_db") || first.eq_ignore_ascii_case("song") {
            continue;
        }
        rows.push(parse_row(trimmed).map_err(|e| format!("{path}:{}: {e}", index + 1))?);
    }
    if rows.len() < 16 {
        return Err(format!(
            "need at least 16 labelled rows, found {} in {path}",
            rows.len()
        ));
    }
    Ok(rows)
}

/// Deterministic Fisher-Yates shuffle.
impl Rng {
    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = (self.next() * (i + 1) as f32) as usize;
            items.swap(i, j.min(i));
        }
    }
}

fn row_key(row: &Labelled, index: usize) -> String {
    row.group.clone().unwrap_or_else(|| format!("#{index}"))
}

/// Split rows 4:1 for training and holdout. When a `song` column is present, whole songs go
/// to one side; otherwise rows are shuffled and split, so the split is at least deterministic
/// instead of following file order.
fn split_rows(rows: &[Labelled]) -> (Vec<Labelled>, Vec<Labelled>) {
    let grouped = rows.iter().any(|r| r.group.is_some());
    let mut keys: Vec<String> = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let key = row_key(row, i);
        if !keys.contains(&key) {
            keys.push(key);
        }
    }

    if grouped && keys.len() >= 2 {
        let mut rng = Rng(HOLDOUT_SEED);
        rng.shuffle(&mut keys);
        let target = (rows.len() / 5).max(1);
        let mut holdout_keys = std::collections::HashSet::new();
        let mut count = 0;
        for key in &keys {
            if count >= target {
                break;
            }
            count += rows
                .iter()
                .enumerate()
                .filter(|(i, r)| row_key(r, *i) == *key)
                .count();
            holdout_keys.insert(key.clone());
        }
        let mut train = Vec::new();
        let mut holdout = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            if holdout_keys.contains(&row_key(row, i)) {
                holdout.push(row.clone());
            } else {
                train.push(row.clone());
            }
        }
        (train, holdout)
    } else {
        let mut indices: Vec<usize> = (0..rows.len()).collect();
        let mut rng = Rng(HOLDOUT_SEED);
        rng.shuffle(&mut indices);
        let split = rows.len() * 4 / 5;
        let mut train = Vec::with_capacity(split);
        let mut holdout = Vec::with_capacity(rows.len() - split);
        for (rank, &i) in indices.iter().enumerate() {
            if rank < split {
                train.push(rows[i].clone());
            } else {
                holdout.push(rows[i].clone());
            }
        }
        (train, holdout)
    }
}

struct Wav {
    sample_rate: f32,
    channels: usize,
    /// Interleaved f32 samples in [-1, 1].
    samples: Vec<f32>,
}

fn le_u16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

fn le_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// Minimal RIFF/WAVE reader: PCM 8/16/24/32-bit and 32-bit IEEE float, mono or stereo.
/// WAVE_FORMAT_EXTENSIBLE is accepted by reading the sub-format GUID's first two bytes.
fn read_wav(path: &str) -> Result<Wav, String> {
    let b = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if b.len() < 44 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".into());
    }
    let mut offset = 12usize;
    let mut fmt: Option<(u16, u16, u32, u16)> = None;
    let mut data: Option<(usize, usize)> = None;
    while offset + 8 <= b.len() {
        let id = &b[offset..offset + 4];
        let size = le_u32(&b, offset + 4) as usize;
        let start = offset + 8;
        let end = (start + size).min(b.len());
        if id == b"fmt " && end >= start + 16 {
            let mut tag = le_u16(&b, start);
            // WAVE_FORMAT_EXTENSIBLE: the real format is the first two bytes of the GUID.
            if tag == 0xFFFE && end >= start + 26 {
                tag = le_u16(&b, start + 24);
            }
            fmt = Some((
                tag,
                le_u16(&b, start + 2),
                le_u32(&b, start + 4),
                le_u16(&b, start + 14),
            ));
        } else if id == b"data" {
            data = Some((start, end));
        }
        offset = start + size + (size & 1);
    }
    let (format_tag, channels, sample_rate, bits) = fmt.ok_or("missing fmt chunk")?;
    let (start, end) = data.ok_or("missing data chunk")?;
    if channels == 0 || sample_rate == 0 {
        return Err("invalid channel count or sample rate".into());
    }
    let width = (bits / 8) as usize;
    if width == 0 {
        return Err(format!("unsupported bit depth {bits}"));
    }

    let mut samples = Vec::new();
    let mut p = start;
    while p + width <= end {
        let value = match (format_tag, bits) {
            (3, 32) => f32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]),
            (1, 8) => (b[p] as f32 - 128.0) / 128.0,
            (1, 16) => i16::from_le_bytes([b[p], b[p + 1]]) as f32 / 32_768.0,
            (1, 24) => {
                let raw = (b[p] as i32) | ((b[p + 1] as i32) << 8) | ((b[p + 2] as i32) << 16);
                let signed = if raw & 0x80_0000 != 0 {
                    raw | !0xFF_FFFF
                } else {
                    raw
                };
                signed as f32 / 8_388_608.0
            }
            (1, 32) => {
                i32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]) as f32
                    / 2_147_483_648.0
            }
            _ => return Err(format!("unsupported WAV format {format_tag}/{bits}")),
        };
        samples.push(value);
        p += width;
    }
    Ok(Wav {
        sample_rate: sample_rate as f32,
        channels: channels as usize,
        samples,
    })
}

/// Print one feature row (no labels) for a WAV file, using exactly the runtime analyzer.
fn extract_features(path: &str, target_lufs: f32) -> Result<(), String> {
    let wav = read_wav(path)?;
    let mut analyzer = Analyzer::new(wav.sample_rate);
    for frame in wav.samples.chunks_exact(wav.channels) {
        let l = frame[0];
        let r = if wav.channels > 1 { frame[1] } else { l };
        analyzer.process_sample(l, r);
    }
    let mut features = analyzer.snapshot();
    features.target_lufs = target_lufs;
    println!("{FEATURE_HEADER}");
    let row: Vec<String> = features
        .as_array()
        .iter()
        .map(|v| format!("{v:.6}"))
        .collect();
    println!("{}", row.join(","));
    eprintln!(
        "Append the four label columns ({SETTING_HEADER}) to use this row for --data training."
    );
    Ok(())
}

/// Build a `Settings` from its 4-array form, clamped to the declared ranges.
fn settings_from(a: [f32; N_SETTINGS]) -> Settings {
    let mut s = Settings {
        input_db: a[0],
        glue: a[1],
        width: a[2],
        output_db: a[3],
    };
    s.clamp_to_ranges();
    s
}

fn to_chain_params(s: &Settings, bands: &[f32; N_BANDS]) -> ChainParams {
    ChainParams {
        input_db: s.input_db,
        bands: *bands,
        output_db: s.output_db,
        ceiling_db: -1.0,
        glue: s.glue,
        width: s.width,
        ..ChainParams::default()
    }
}

/// Weighted feature-space distance between the chain output and the ground-truth master,
/// plus a small quadratic pull towards the teacher's proposal. The pull keeps the fit sane
/// when the ground truth is unreachable (e.g. reverb degradations the chain cannot undo).
fn fit_cost(
    inp: &Wav,
    frames: usize,
    gt: &Features,
    params: &ChainParams,
    init: &[f32; N_SETTINGS],
) -> f32 {
    let mut chain = MasteringChain::new(inp.sample_rate);
    chain.set_target(*params);
    let mut analyzer = Analyzer::new(inp.sample_rate);
    let ch = inp.channels;
    for i in 0..frames {
        let l = inp.samples[i * ch];
        let r = if ch > 1 { inp.samples[i * ch + 1] } else { l };
        let (ol, or) = chain.process(l, r);
        analyzer.process_sample(ol, or);
    }
    let out = analyzer.snapshot();
    let dl = out.loudness_db - gt.loudness_db;
    let dlow = out.low_ratio - gt.low_ratio;
    let dmid = out.mid_ratio - gt.mid_ratio;
    let dhigh = out.high_ratio - gt.high_ratio;
    let dc = out.crest_db - gt.crest_db;
    let dcorr = out.correlation - gt.correlation;
    let mut reg = 0.0f32;
    let fitted = settings_from([params.input_db, params.glue, params.width, params.output_db]);
    for i in 0..N_SETTINGS {
        let range = SETTING_MAX[i] - SETTING_MIN[i];
        reg += ((fitted.as_array()[i] - init[i]) / range).powi(2);
    }
    dl * dl
        + 16.0 * (dlow * dlow + dmid * dmid + dhigh * dhigh)
        + 0.25 * dc * dc
        + 2.0 * dcorr * dcorr
        + 0.004 * reg
}

/// Fit the four chain settings for one (degraded input, ground-truth master) pair by
/// coordinate descent, rendering the *actual* runtime chain on the leading 8 s window.
/// Returns the measured input features, the fitted settings and the initial/final cost.
fn fit_pair(input_path: &str, gt_path: &str) -> Result<(Features, Settings, f32, f32), String> {
    let inp = read_wav(input_path)?;
    let gt_wav = read_wav(gt_path)?;

    let mut gt_an = Analyzer::new(gt_wav.sample_rate);
    for frame in gt_wav.samples.chunks_exact(gt_wav.channels) {
        let l = frame[0];
        let r = if gt_wav.channels > 1 { frame[1] } else { l };
        gt_an.process_sample(l, r);
    }
    let gt = gt_an.snapshot();
    let target = gt.loudness_db.clamp(-24.0, -8.0);

    let ch = inp.channels.max(1);
    let total_frames = inp.samples.len() / ch;
    let frames = total_frames.min((inp.sample_rate as usize) * 8);

    let mut in_an = Analyzer::new(inp.sample_rate);
    for i in 0..frames {
        let l = inp.samples[i * ch];
        let r = if ch > 1 { inp.samples[i * ch + 1] } else { l };
        in_an.process_sample(l, r);
    }
    let mut input_f = in_an.snapshot();
    input_f.target_lufs = target;

    // The tone target is fitted once from the measured input towards the ground-truth master's
    // curve and then held fixed; the descent only tunes what the model predicts.
    let mut tone_meter = ToneMeter::new(inp.sample_rate);
    for i in 0..frames {
        let l = inp.samples[i * ch];
        let r = if ch > 1 { inp.samples[i * ch + 1] } else { l };
        tone_meter.process(l, r);
    }
    let mut gt_meter = ToneMeter::new(gt_wav.sample_rate);
    for frame in gt_wav.samples.chunks_exact(gt_wav.channels) {
        let l = frame[0];
        let r = if gt_wav.channels > 1 { frame[1] } else { l };
        gt_meter.process(l, r);
    }
    let bands = fit_band_gains(
        &tone_meter.integrated().error_to(&gt_meter.integrated()),
        inp.sample_rate,
    );

    // Start from the calibrated teacher applied to the measured input.
    let init = reference_master(&input_f).as_array();
    let mut cur = init;
    let mut best_cost = fit_cost(&inp, frames, &gt, &to_chain_params(&settings_from(cur), &bands), &init);

    // Coarse-to-fine coordinate descent, three sweeps over all four parameters.
    const STEPS: [&[f32]; N_SETTINGS] = [
        &[4.0, 1.5, 0.5], // input_db
        &[0.3, 0.1],      // glue
        &[0.15, 0.05],    // width
        &[2.0, 0.7, 0.2], // output_db
    ];
    for _sweep in 0..3 {
        for i in 0..N_SETTINGS {
            let mut best_local = cur;
            for &step in STEPS[i] {
                for sign in [-1.0f32, 1.0] {
                    let mut cand = cur;
                    cand[i] += sign * step;
                    let s = settings_from(cand);
                    let cost = fit_cost(&inp, frames, &gt, &to_chain_params(&s, &bands), &init);
                    if cost < best_cost {
                        best_cost = cost;
                        best_local = cand;
                    }
                }
            }
            cur = best_local;
        }
    }
    let fitted = settings_from(cur);
    let initial_cost =
        fit_cost(&inp, frames, &gt, &to_chain_params(&settings_from(init), &bands), &init);
    Ok((input_f, fitted, initial_cost, best_cost))
}

/// `fit <input.wav> <gt.wav>`: print one complete CSV row (features + fitted settings).
fn fit_command(args: &[String]) -> Result<(), String> {
    let (features, settings, cost0, cost1) = fit_pair(&args[0], &args[1])?;
    eprintln!("cost {cost0:.4} -> {cost1:.4}");
    println!("{FEATURE_HEADER}");
    let vals: Vec<String> = features
        .as_array()
        .iter()
        .chain(settings.as_array().iter())
        .map(|v| format!("{v:.6}"))
        .collect();
    debug_assert_eq!(vals.len(), N_FEATURES + N_SETTINGS);
    println!("{}", vals.join(","));
    Ok(())
}

fn evaluate_rows(net: &Net, rows: &[Labelled]) -> ([f32; N_SETTINGS], [f32; N_SETTINGS], f32) {
    let mut mae = [0.0f32; N_SETTINGS];
    let mut max_err = [0.0f32; N_SETTINGS];
    let mut mse = 0.0f32;
    let count = rows.len().max(1);
    for labelled in rows {
        let (features, expected) = labelled.row;
        let (_, _, y) = net.forward(&features.normalized());
        let expected_n = expected.normalized();
        let predicted = Settings::from_normalized(&y.map(|v| v.clamp(-1.0, 1.0)));
        let predicted_a = predicted.as_array();
        let expected_a = expected.as_array();
        for i in 0..N_SETTINGS {
            let err = (predicted_a[i] - expected_a[i]).abs();
            mae[i] += err / count as f32;
            max_err[i] = max_err[i].max(err);
            let e = y[i].clamp(-1.0, 1.0) - expected_n[i];
            mse += e * e / (count * N_SETTINGS) as f32;
        }
    }
    (mae, max_err, mse)
}

/// Stereo frames of a WAV file (mono is duplicated).
fn stereo_frames(wav: &Wav) -> Vec<[f32; 2]> {
    wav.samples
        .chunks_exact(wav.channels)
        .map(|f| [f[0], if wav.channels > 1 { f[1] } else { f[0] }])
        .collect()
}

fn write_wav(path: &str, frames: &[[f32; 2]], sample_rate: f32) -> Result<(), String> {
    let data_len = (frames.len() * 8) as u32;
    let mut b = Vec::with_capacity(44 + data_len as usize);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data_len).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&(sample_rate as u32).to_le_bytes());
    b.extend_from_slice(&(sample_rate as u32 * 8).to_le_bytes());
    b.extend_from_slice(&8u16.to_le_bytes());
    b.extend_from_slice(&32u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data_len.to_le_bytes());
    for f in frames {
        b.extend_from_slice(&f[0].to_le_bytes());
        b.extend_from_slice(&f[1].to_le_bytes());
    }
    fs::write(path, b).map_err(|e| format!("{path}: {e}"))
}

/// The built-in test set: 30 s of seeded stereo pink noise at four levels, steady and with the
/// level moving at 0.5 Hz like music. Real mixes are passed as WAV paths.
fn synthetic_set() -> Vec<(String, Vec<[f32; 2]>)> {
    let sr = 48_000.0;
    let mut set = Vec::new();
    for moving in [false, true] {
        for scale in [0.1f32, 0.3, 1.0, 3.0] {
            let mut rows = [[0.0f32; 8]; 2];
            let mut seeds = [1u32, 2];
            let frames = (0..(sr * 30.0) as usize)
                .map(|i| {
                    let env = if moving {
                        let s = 0.5 + 0.5 * (std::f32::consts::TAU * 0.5 * i as f32 / sr).sin();
                        0.25 + 0.75 * s.powi(3)
                    } else {
                        1.0
                    };
                    let mut frame = [0.0f32; 2];
                    for c in 0..2 {
                        // Voss-McCartney: row k refreshes every 2^k samples.
                        for k in 0..8 {
                            if i % (1 << k) == 0 {
                                seeds[c] = seeds[c].wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                                rows[c][k] = (seeds[c] >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
                            }
                        }
                        frame[c] = rows[c].iter().sum::<f32>() * 0.12 * scale * env;
                    }
                    frame
                })
                .collect();
            let kind = if moving { "moving" } else { "steady" };
            set.push((format!("pink {kind} x{scale}"), frames));
        }
    }
    set
}

struct Rendered {
    out: Vec<[f32; 2]>,
    /// Max - min of each suggested setting (before the strength blend) after the first 5 s,
    /// plus the widest tone band in the last slot.
    wander: [f32; N_SETTINGS + 1],
    clamps: u64,
    /// Final closed-loop trim and how many analysis steps reported the target out of reach.
    trim: f32,
    /// Final assistant clip amount.
    clip: f32,
    /// Mean multiband gain reduction per band after the first 5 s (dB).
    mb_gr: [f32; 3],
    /// Mean dynamic tone cut per band (2, 4, 8 kHz) after the first 5 s (dB).
    dyn_cut: [f32; 3],
    unreachable_steps: usize,
}

/// Run a signal through the plugin's own engine with manual controls at unity, AI strength
/// `strength` and the default -1 dB ceiling. Controls are re-applied every 512 samples, like a
/// host buffer.
fn render_signal(
    frames: &[[f32; 2]],
    sr: f32,
    target: f32,
    strength: f32,
    ref_match: bool,
    mb_amount: f32,
    dyn_tone: f32,
) -> Rendered {
    let mut engine = Engine::new(sr);
    let controls = Controls {
        manual: ChainParams { mb_amount, dyn_tone, ..ChainParams::default() },
        ai_strength: strength,
        target_lufs: target,
        ref_match,
        ..Controls::default()
    };
    let (mut mb_sum, mut dyn_sum, mut mb_n) = ([0.0f64; 3], [0.0f64; 3], 0usize);
    let settle = (sr * 5.0) as usize;
    let (mut lo, mut hi) = ([f32::MAX; N_SETTINGS], [f32::MIN; N_SETTINGS]);
    let (mut blo, mut bhi) = ([f32::MAX; N_BANDS], [f32::MIN; N_BANDS]);
    let mut unreachable = 0usize;
    let mut out = Vec::with_capacity(frames.len());
    for (i, &[l, r]) in frames.iter().enumerate() {
        if i % 512 == 0 {
            engine.set_controls(&controls);
        }
        let f = engine.process(l, r);
        out.push([f.wet.0, f.wet.1]);
        if i >= settle {
            for (s, g) in mb_sum.iter_mut().zip(engine.chain.multiband_gains_db()) {
                *s += g as f64;
            }
            for (s, g) in dyn_sum.iter_mut().zip(engine.chain.dyn_tone_cuts_db()) {
                *s += g as f64;
            }
            mb_n += 1;
        }
        if f.analysed {
            unreachable += engine.unreachable as usize;
            if i >= settle {
                for (k, v) in engine.last_ai.as_array().into_iter().enumerate() {
                    (lo[k], hi[k]) = (lo[k].min(v), hi[k].max(v));
                }
                for (k, v) in engine.bands().iter().enumerate() {
                    (blo[k], bhi[k]) = (blo[k].min(*v), bhi[k].max(*v));
                }
            }
        }
    }
    let mut wander = [0.0f32; N_SETTINGS + 1];
    for (k, w) in wander.iter_mut().take(N_SETTINGS).enumerate() {
        *w = (hi[k] - lo[k]).max(0.0);
    }
    wander[N_SETTINGS] = (0..N_BANDS)
        .map(|k| (bhi[k] - blo[k]).max(0.0))
        .fold(0.0f32, f32::max);
    Rendered {
        out,
        wander,
        clamps: engine.chain.clamp_count(),
        trim: engine.target_trim,
        clip: engine.ai_clip,
        mb_gr: mb_sum.map(|s| (s / mb_n.max(1) as f64) as f32),
        dyn_cut: dyn_sum.map(|s| (s / mb_n.max(1) as f64) as f32),
        unreachable_steps: unreachable,
    }
}

fn peak_db(frames: &[[f32; 2]]) -> f32 {
    let peak = frames.iter().fold(0.0f32, |m, f| m.max(f[0].abs()).max(f[1].abs()));
    20.0 * (peak + 1e-9).log10()
}

/// `render [--target LUFS] [--strength 0..1] [--mb 0..1] [--dyn 0..1] [--out DIR] [mix.wav ...]`: one metrics row per
/// signal. Without WAV paths it uses the built-in pink-noise set.
fn render_command(args: &[String]) -> Result<(), String> {
    let (mut target, mut strength, mut out_dir, mut paths, mut ref_match, mut mb) =
        (-14.0f32, 0.8f32, None, vec![], true, 0.0f32);
    let mut dyn_tone = 0.0f32;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--target" => target = value()?.parse().map_err(|_| "bad --target")?,
            "--strength" => strength = value()?.parse().map_err(|_| "bad --strength")?,
            "--ref-match" => ref_match = value()?.parse().map_err(|_| "bad --ref-match")?,
            "--mb" => mb = value()?.parse().map_err(|_| "bad --mb")?,
            "--dyn" => dyn_tone = value()?.parse().map_err(|_| "bad --dyn")?,
            "--out" => out_dir = Some(value()?.clone()),
            _ => paths.push(a.clone()),
        }
    }
    let signals: Vec<(String, f32, Vec<[f32; 2]>)> = if paths.is_empty() {
        synthetic_set().into_iter().map(|(n, f)| (n, 48_000.0, f)).collect()
    } else {
        let mut v = vec![];
        for p in &paths {
            let wav = read_wav(p)?;
            v.push((p.clone(), wav.sample_rate, stereo_frames(&wav)));
        }
        v
    };
    println!(
        "target {target} LUFS, AI strength {strength}, tone target {}, ceiling -1 dBFS. Loudness is integrated over the whole signal.",
        if ref_match { "on" } else { "off" }
    );
    println!(
        "{:<28} {:>7} {:>7} {:>6} {:>7} {:>9} {:>6} {:>6} {:>6} {:>6} {:>5} {:>5}",
        "signal", "in", "out", "miss", "peak", "clamps", "dIn", "dEQ", "dOut", "trim", "OOR", "clip"
    );
    for (name, sr, frames) in &signals {
        let r = render_signal(frames, *sr, target, strength, ref_match, mb, dyn_tone);
        let (lin, lout) = (integrated_lufs(frames, *sr), integrated_lufs(&r.out, *sr));
        let w = r.wander;
        println!(
            "{:<28} {:>7.1} {:>7.1} {:>+6.1} {:>7.1} {:>9} {:>6.1} {:>6.1} {:>6.1} {:>+6.1} {:>5} {:>5.2}",
            name,
            lin,
            lout,
            lout - target,
            peak_db(&r.out),
            r.clamps,
            w[0],
            w[N_SETTINGS],
            w[3],
            r.trim,
            r.unreachable_steps,
            r.clip,
        );
        if mb > 0.0 {
            let g = r.mb_gr;
            println!("    multiband mean GR low {:.2} / mid {:.2} / high {:.2} dB", g[0], g[1], g[2]);
        }
        if dyn_tone > 0.0 {
            let c = r.dyn_cut;
            println!("    dynamic tone mean cut 2k {:.2} / 4k {:.2} / 8k {:.2} dB", c[0], c[1], c[2]);
        }
        if let Some(dir) = &out_dir {
            let file = std::path::Path::new(name).file_stem().map_or(name.clone(), |s| s.to_string_lossy().into());
            write_wav(&format!("{dir}/{}.wav", file.replace(' ', "_")), &r.out, *sr)?;
        }
    }
    println!("trim: final closed-loop level trim (dB). OOR: analysis steps with the target out of reach. clip: final assistant clip.");
    println!("dIn/dEQ/dOut: how far input gain, the largest EQ band and output trim move after the first 5 s (dB).");
    Ok(())
}

/// Random degradation and the settings that undo it. Only stages the model can express are
/// used: input gain and width cancel exactly, and glue stays 0 because it cannot be undone.
/// Tone is deliberately absent — the model no longer predicts EQ, so degrading with it would
/// create labels the model cannot learn from. The attenuation keeps the limiter out, so the
/// pair stays linear.
fn synth_settings(rng: &mut Rng, peak_db: f32) -> (ChainParams, Settings) {
    let min_att = (peak_db + 6.0).clamp(1.0, 12.0);
    let att = min_att + rng.next() * (12.0 - min_att).max(0.0);
    let width = 0.77 + rng.next() * 0.23;
    let degradation = ChainParams {
        input_db: -att,
        width,
        ..ChainParams::default()
    };
    let label = Settings {
        input_db: att,
        glue: 0.0,
        width: (1.0 / width).clamp(0.7, 1.3),
        output_db: 0.0,
    };
    (degradation, label)
}

fn analyze_frames(frames: &[[f32; 2]], sample_rate: f32) -> Features {
    let mut analyzer = Analyzer::new(sample_rate);
    for frame in frames {
        analyzer.process_sample(frame[0], frame[1]);
    }
    analyzer.snapshot()
}

/// `synth <in.wav> <out.wav> [--seed N] [--group NAME] [--target LUFS]`
///
/// Writes a degraded copy of a source master and prints the CSV row that teaches the model to
/// undo the degradation. Use it to grow a training set without new labelled audio.
fn synth_command(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err(
            "usage: neural-track-train synth <in.wav> <out.wav> [--seed N] [--group NAME] [--target LUFS]"
                .into(),
        );
    }
    let (input_path, output_path) = (&args[0], &args[1]);
    let mut seed = SEED;
    let mut group = std::path::Path::new(output_path)
        .file_stem()
        .map_or_else(|| "synth".to_string(), |s| s.to_string_lossy().into_owned());
    let mut target_arg = None;
    let mut index = 2;
    while index < args.len() {
        match args[index].as_str() {
            "--seed" => {
                index += 1;
                seed = args
                    .get(index)
                    .and_then(|s| s.parse().ok())
                    .ok_or("--seed needs a number")?;
            }
            "--group" => {
                index += 1;
                group = args.get(index).cloned().ok_or("--group needs a name")?;
            }
            "--target" => {
                index += 1;
                target_arg = Some(
                    args.get(index)
                        .and_then(|s| s.parse::<f32>().ok())
                        .ok_or("--target needs a number")?,
                );
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
        index += 1;
    }

    let wav = read_wav(input_path)?;
    let frames = stereo_frames(&wav);
    let peak_db = peak_db(&frames);
    if peak_db <= -139.0 {
        return Err(format!("{input_path}: input is silent"));
    }
    let source = analyze_frames(&frames, wav.sample_rate);
    let target = target_arg.unwrap_or_else(|| source.loudness_db.clamp(-24.0, -8.0));

    let mut rng = Rng(seed);
    let (degradation, label) = synth_settings(&mut rng, peak_db);

    let mut chain = MasteringChain::new(wav.sample_rate);
    chain.set_target(degradation);
    chain.reset();
    let degraded: Vec<[f32; 2]> = frames
        .iter()
        .map(|f| {
            let (l, r) = chain.process(f[0], f[1]);
            [l, r]
        })
        .collect();
    write_wav(output_path, &degraded, wav.sample_rate)?;

    let mut features = analyze_frames(&degraded, wav.sample_rate);
    features.target_lufs = target;
    let group = group.replace(',', "_");
    let values: Vec<String> = features
        .as_array()
        .iter()
        .chain(label.as_array().iter())
        .map(|v| format!("{v:.6}"))
        .collect();
    println!("song,{FEATURE_HEADER},{SETTING_HEADER}");
    println!("{group},{}", values.join(","));
    eprintln!(
        "degradation: input {:+.1} dB, width {:.3} -> label restores input {:+.1} dB, width \
         {:.3}; glue 0 (not invertible), limiter kept out by headroom",
        degradation.input_db,
        degradation.width,
        label.input_db,
        label.width
    );
    Ok(())
}

fn stats_command(path: &str) -> Result<(), String> {
    let rows = load_csv(path)?;
    let (train, holdout) = split_rows(&rows);
    let songs: std::collections::HashSet<&str> =
        rows.iter().filter_map(|r| r.group.as_deref()).collect();
    let mut leaked = 0;
    for row in &holdout {
        if let Some(group) = row.group.as_deref() {
            if train.iter().any(|r| r.group.as_deref() == Some(group)) {
                leaked += 1;
            }
        }
    }
    println!(
        "rows {} / songs {} / train {} / holdout {} / leaked rows {}",
        rows.len(),
        songs.len(),
        train.len(),
        holdout.len(),
        leaked
    );
    if leaked == 0 && !songs.is_empty() {
        println!("no song crosses the split");
    }
    Ok(())
}

const SPECTRUM_FFT: usize = 4096;
/// 1/6-octave bands from 20 Hz to 20 kHz: 6 * log2(1000) = 59.8, rounded up.
const SPECTRUM_BANDS: usize = 60;

/// In-place radix-2 FFT. `re` and `im` must have the same power-of-two length.
fn fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let angle = -std::f32::consts::TAU / len as f32;
        let (wr, wi) = (angle.cos(), angle.sin());
        for start in (0..n).step_by(len) {
            let (mut cr, mut ci) = (1.0f32, 0.0f32);
            for k in 0..len / 2 {
                let (ur, ui) = (re[start + k], im[start + k]);
                let (vr, vi) = (
                    re[start + k + len / 2] * cr - im[start + k + len / 2] * ci,
                    re[start + k + len / 2] * ci + im[start + k + len / 2] * cr,
                );
                re[start + k] = ur + vr;
                im[start + k] = ui + vi;
                re[start + k + len / 2] = ur - vr;
                im[start + k + len / 2] = ui - vi;
                let next = (cr * wr - ci * wi, cr * wi + ci * wr);
                (cr, ci) = next;
            }
        }
        len <<= 1;
    }
}

/// Mean power per 1/6-octave band, in dB, with the overall level removed. Bands with no FFT
/// bins (the lowest ones at short FFT sizes) are NaN and skipped by the distance.
fn spectral_profile(frames: &[[f32; 2]], sample_rate: f32) -> [f32; SPECTRUM_BANDS] {
    let n = SPECTRUM_FFT;
    let mut band_of = [usize::MAX; SPECTRUM_FFT / 2];
    let mut bins = [0usize; SPECTRUM_BANDS];
    for (i, slot) in band_of.iter_mut().enumerate().skip(1) {
        let f = i as f32 * sample_rate / n as f32;
        if f < 20.0 || f >= 20_000.0 {
            continue;
        }
        let k = (6.0 * (f / 20.0).log2()).floor() as usize;
        if k < SPECTRUM_BANDS {
            *slot = k;
            bins[k] += 1;
        }
    }

    let windows = frames.len() / n;
    let mut power = [0.0f64; SPECTRUM_BANDS];
    let mut re = vec![0.0f32; n];
    let mut im = vec![0.0f32; n];
    for w in 0..windows.max(1) {
        for i in 0..n {
            let frame = frames.get(w * n + i).copied().unwrap_or([0.0; 2]);
            let window = 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / n as f32).cos();
            re[i] = 0.5 * (frame[0] + frame[1]) * window;
            im[i] = 0.0;
        }
        fft(&mut re, &mut im);
        for (i, &k) in band_of.iter().enumerate().skip(1) {
            if k != usize::MAX {
                power[k] += (re[i] * re[i] + im[i] * im[i]) as f64;
            }
        }
    }

    let mut profile = [f32::NAN; SPECTRUM_BANDS];
    let mut sum = 0.0f32;
    let mut count = 0usize;
    for k in 0..SPECTRUM_BANDS {
        if bins[k] > 0 && windows > 0 {
            let mean = power[k] / (windows * bins[k]) as f64;
            profile[k] = 10.0 * ((mean + 1e-12).log10() as f32);
            sum += profile[k];
            count += 1;
        }
    }
    if count > 0 {
        let average = sum / count as f32;
        for value in &mut profile {
            if value.is_finite() {
                *value -= average;
            }
        }
    }
    profile
}

/// RMS of the level-normalised 1/6-octave profiles, in dB.
fn spectral_distance(
    a: &[[f32; 2]],
    a_rate: f32,
    b: &[[f32; 2]],
    b_rate: f32,
) -> f32 {
    let (pa, pb) = (
        spectral_profile(a, a_rate),
        spectral_profile(b, b_rate),
    );
    let mut sum = 0.0f32;
    let mut count = 0usize;
    for (x, y) in pa.iter().zip(&pb) {
        if x.is_finite() && y.is_finite() {
            let d = x - y;
            sum += d * d;
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum / count as f32).sqrt()
    }
}

/// One pair's loudness, peak and band-balance comparison.
struct Comparison {
    lufs: [f32; 2],
    crest: [f32; 2],
    peak: [f32; 2],
    low: [f32; 2],
    mid: [f32; 2],
    high: [f32; 2],
    correlation: [f32; 2],
    band_distance: f32,
    spectral_db: f32,
}

fn compare_files(a_path: &str, b_path: &str) -> Result<Comparison, String> {
    let (a, b) = (read_wav(a_path)?, read_wav(b_path)?);
    let (fa, fb) = (stereo_frames(&a), stereo_frames(&b));
    let (xa, xb) = (
        analyze_frames(&fa, a.sample_rate),
        analyze_frames(&fb, b.sample_rate),
    );
    let band_distance = ((xa.low_ratio - xb.low_ratio).powi(2)
        + (xa.mid_ratio - xb.mid_ratio).powi(2)
        + (xa.high_ratio - xb.high_ratio).powi(2))
    .sqrt();
    Ok(Comparison {
        lufs: [
            integrated_lufs(&fa, a.sample_rate),
            integrated_lufs(&fb, b.sample_rate),
        ],
        crest: [xa.crest_db, xb.crest_db],
        peak: [peak_db(&fa), peak_db(&fb)],
        low: [xa.low_ratio, xb.low_ratio],
        mid: [xa.mid_ratio, xb.mid_ratio],
        high: [xa.high_ratio, xb.high_ratio],
        correlation: [xa.correlation, xb.correlation],
        band_distance,
        spectral_db: spectral_distance(&fa, a.sample_rate, &fb, b.sample_rate),
    })
}

/// `compare <a.wav> <b.wav>`: loudness, crest, peak and band balance side by side. Used to
/// judge the plugin's output against an external master (for example the Ozone reference set).
fn compare_command(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err("usage: neural-track-train compare <a.wav> <b.wav>".into());
    }
    let c = compare_files(&args[0], &args[1])?;
    println!("metric,a,b,diff");
    println!(
        "integrated_lufs,{:.2},{:.2},{:.2}",
        c.lufs[0],
        c.lufs[1],
        c.lufs[1] - c.lufs[0]
    );
    println!(
        "crest_db,{:.2},{:.2},{:.2}",
        c.crest[0],
        c.crest[1],
        c.crest[1] - c.crest[0]
    );
    println!(
        "peak_dbfs,{:.2},{:.2},{:.2}",
        c.peak[0],
        c.peak[1],
        c.peak[1] - c.peak[0]
    );
    println!(
        "low_ratio,{:.3},{:.3},{:.3}",
        c.low[0],
        c.low[1],
        c.low[1] - c.low[0]
    );
    println!(
        "mid_ratio,{:.3},{:.3},{:.3}",
        c.mid[0],
        c.mid[1],
        c.mid[1] - c.mid[0]
    );
    println!(
        "high_ratio,{:.3},{:.3},{:.3}",
        c.high[0],
        c.high[1],
        c.high[1] - c.high[0]
    );
    println!(
        "correlation,{:.3},{:.3},{:.3}",
        c.correlation[0],
        c.correlation[1],
        c.correlation[1] - c.correlation[0]
    );
    println!("band_distance,,,{:.4}", c.band_distance);
    println!("spectral_1_6_db,,,{:.4}", c.spectral_db);
    Ok(())
}

/// `compare-set <in-dir> <out-dir> [--out report.csv]`: one comparison row per matching WAV.
fn compare_set_command(args: &[String]) -> Result<(), String> {
    let mut out_path = None;
    let mut dirs = Vec::new();
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--out" => {
                index += 1;
                out_path = Some(args.get(index).cloned().ok_or("--out needs a path")?);
            }
            other => dirs.push(other.to_string()),
        }
        index += 1;
    }
    if dirs.len() != 2 {
        return Err(
            "usage: neural-track-train compare-set <in-dir> <out-dir> [--out report.csv]".into(),
        );
    }
    let mut names: Vec<String> = fs::read_dir(&dirs[0])
        .map_err(|e| format!("{}: {e}", dirs[0]))?
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let name = entry.file_name().to_string_lossy().into_owned();
            name.to_ascii_lowercase().ends_with(".wav").then_some(name)
        })
        .collect();
    names.sort();

    let mut rows = vec![
        "file,lufs_in,lufs_ref,lufs_diff,peak_in,peak_ref,peak_diff,band_distance,spectral_1_6_db"
            .to_string(),
    ];
    let (mut pairs, mut lufs_sum, mut band_sum, mut spectral_sum) =
        (0usize, 0.0f32, 0.0f32, 0.0f32);
    for name in names {
        let reference = format!("{}/{name}", dirs[1]);
        if !std::path::Path::new(&reference).exists() {
            eprintln!("skip {name}: no reference file");
            continue;
        }
        match compare_files(&format!("{}/{name}", dirs[0]), &reference) {
            Ok(c) => {
                pairs += 1;
                lufs_sum += (c.lufs[1] - c.lufs[0]).abs();
                band_sum += c.band_distance;
                spectral_sum += c.spectral_db;
                rows.push(format!(
                    "{name},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.4},{:.4}",
                    c.lufs[0],
                    c.lufs[1],
                    c.lufs[1] - c.lufs[0],
                    c.peak[0],
                    c.peak[1],
                    c.peak[1] - c.peak[0],
                    c.band_distance,
                    c.spectral_db
                ));
            }
            Err(e) => eprintln!("skip {name}: {e}"),
        }
    }
    let text = rows.join("\n") + "\n";
    match out_path {
        Some(path) => {
            fs::write(&path, text).map_err(|e| format!("{path}: {e}"))?;
            println!("wrote {path}");
        }
        None => print!("{text}"),
    }
    if pairs > 0 {
        eprintln!(
            "{pairs} pairs: mean |LUFS diff| {:.2} dB, mean band distance {:.4}, mean 1/6-octave \
             distance {:.2} dB",
            lufs_sum / pairs as f32,
            band_sum / pairs as f32,
            spectral_sum / pairs as f32
        );
    }
    Ok(())
}

/// Every WAV in `dir` as `(song id, path)`, sorted, so the first file of a song is its master.
fn wav_groups(dir: &str) -> Result<Vec<(String, String)>, String> {
    let mut files: Vec<(String, String)> = Vec::new();
    for entry in fs::read_dir(dir).map_err(|e| format!("{dir}: {e}"))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if !path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
        {
            continue;
        }
        let stem = path
            .file_stem()
            .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
        files.push((group_key(&stem), path.to_string_lossy().into_owned()));
    }
    files.sort();
    if files.is_empty() {
        return Err(format!("{dir}: no WAV files"));
    }
    Ok(files)
}

/// `diagnose-stats <dir> [--max-seconds N]`: how far the masters in `dir` spread around the
/// built-in tone curve, and their correlation and crest factor. The mix-check thresholds in
/// `dsp/src/diagnose.rs` are read off this table.
fn diagnose_stats_command(args: &[String]) -> Result<(), String> {
    let Some(dir) = args.first() else {
        return Err("usage: neural-track-train diagnose-stats <dir> [--max-seconds N]".into());
    };
    let max_seconds: f32 = match args.get(1).map(String::as_str) {
        None => 60.0,
        Some("--max-seconds") => args
            .get(2)
            .and_then(|s| s.parse().ok())
            .ok_or("--max-seconds needs a number")?,
        Some(other) => return Err(format!("unknown argument {other:?}")),
    };
    // Columns: ten band deviations (dB), correlation, crest (dB).
    let mut rows: Vec<[f32; N_BANDS + 2]> = Vec::new();
    let mut last_group = String::new();
    for (group, path) in &wav_groups(dir)? {
        if *group == last_group {
            continue;
        }
        last_group = group.clone();
        let wav = read_wav(path)?;
        let frames = stereo_frames(&wav);
        let limit = ((wav.sample_rate * max_seconds) as usize).min(frames.len());
        let mut engine = Engine::new(wav.sample_rate);
        for frame in frames.iter().take(limit) {
            engine.process(frame[0], frame[1]);
        }
        let Some(m) = engine.mix_summary() else {
            continue;
        };
        let mut row = [0.0; N_BANDS + 2];
        for k in 0..N_BANDS {
            row[k] = m.tone.db[k] - DEFAULT_TARGET_DB[k];
        }
        (row[N_BANDS], row[N_BANDS + 1]) = (m.correlation, m.crest_db);
        rows.push(row);
    }
    if rows.is_empty() {
        return Err(format!("{dir}: no readable audio"));
    }
    println!("{} songs, first {max_seconds:.0} s each", rows.len());
    println!("measure,p5,p10,p50,p90,p95");
    for col in 0..N_BANDS + 2 {
        let mut values: Vec<f32> = rows.iter().map(|r| r[col]).collect();
        values.sort_by(f32::total_cmp);
        let at = |q: usize| values[(values.len() * q / 100).min(values.len() - 1)];
        let name = match col {
            k if k < N_BANDS => format!("band {:.0} Hz dev dB", neural_track_dsp::tone::CENTERS[k]),
            k if k == N_BANDS => "correlation".to_string(),
            _ => "crest dB".to_string(),
        };
        println!("{name},{:.2},{:.2},{:.2},{:.2},{:.2}", at(5), at(10), at(50), at(90), at(95));
    }
    Ok(())
}

/// `dyn-stats <dir> [--max-seconds N]`: how bright the brightest moments of the masters in `dir`
/// get. Runs the dynamic tone stage's own detector and prints percentiles of each band's fast
/// share of the broadband power; `dyntone::THRESHOLD_DB` is the p99 row.
fn dyn_stats_command(args: &[String]) -> Result<(), String> {
    use neural_track_dsp::dyntone::DynTone;
    let Some(dir) = args.first() else {
        return Err("usage: neural-track-train dyn-stats <dir> [--max-seconds N]".into());
    };
    let max_seconds: f32 = match args.get(1).map(String::as_str) {
        None => 60.0,
        Some("--max-seconds") => args.get(2).and_then(|s| s.parse().ok()).ok_or("--max-seconds needs a number")?,
        Some(other) => return Err(format!("unknown argument {other:?}")),
    };
    // 0.1 dB bins from -80 to +5 dB, pooled over every song.
    const BINS: usize = 850;
    let mut hist = [[0u64; BINS]; 3];
    let (mut songs, mut last_group) = (0usize, String::new());
    for (group, path) in &wav_groups(dir)? {
        if *group == last_group {
            continue;
        }
        last_group = group.clone();
        let wav = read_wav(path)?;
        let frames = stereo_frames(&wav);
        let limit = ((wav.sample_rate * max_seconds) as usize).min(frames.len());
        let mut d = DynTone::new(wav.sample_rate);
        for (i, f) in frames.iter().take(limit).enumerate() {
            let Some(shares) = d.measure(f[0], f[1]) else { continue };
            if i % 8 != 0 {
                continue;
            }
            for (h, db) in hist.iter_mut().zip(shares) {
                h[((db + 80.0) * 10.0).clamp(0.0, (BINS - 1) as f32) as usize] += 1;
            }
        }
        songs += 1;
    }
    println!("{songs} songs, first {max_seconds:.0} s each");
    println!("band,p50,p90,p95,p99,p99.9");
    for (k, h) in hist.iter().enumerate() {
        let total: u64 = h.iter().sum();
        let at = |q: f64| {
            let (mut acc, want) = (0u64, (total as f64 * q) as u64);
            for (b, n) in h.iter().enumerate() {
                acc += n;
                if acc >= want {
                    return b as f32 / 10.0 - 80.0;
                }
            }
            5.0
        };
        let hz = neural_track_dsp::tone::CENTERS[neural_track_dsp::dyntone::BANDS[k]];
        println!("{hz:.0} Hz,{:.1},{:.1},{:.1},{:.1},{:.1}", at(0.5), at(0.9), at(0.95), at(0.99), at(0.999));
    }
    Ok(())
}

/// `tone-target <dir> [--max-seconds N]`: median ten-band shape of every master in `dir`.
///
/// Files are grouped by song id so the three degraded variants of one SonicMaster track count
/// once, not three times. Prints a table (median with p10/p90) and a Rust array that can be
/// pasted into `tone::DEFAULT_TARGET_DB`.
fn tone_target_command(args: &[String]) -> Result<(), String> {
    let Some(dir) = args.first() else {
        return Err("usage: neural-track-train tone-target <dir> [--max-seconds N]".into());
    };
    let mut max_seconds = 60.0f32;
    let mut index = 1;
    while index < args.len() {
        match args[index].as_str() {
            "--max-seconds" => {
                index += 1;
                max_seconds = args
                    .get(index)
                    .and_then(|s| s.parse().ok())
                    .ok_or("--max-seconds needs a number")?;
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
        index += 1;
    }

    let files = wav_groups(dir)?;

    let seen = files.len();
    let mut profiles: Vec<[f32; N_BANDS]> = Vec::new();
    let mut last_group = String::new();
    for (group, path) in &files {
        if *group == last_group {
            continue;
        }
        last_group = group.clone();
        let wav = read_wav(path)?;
        let frames = stereo_frames(&wav);
        let limit = ((wav.sample_rate * max_seconds) as usize).min(frames.len());
        let mut meter = ToneMeter::new(wav.sample_rate);
        for frame in frames.iter().take(limit) {
            meter.process(frame[0], frame[1]);
        }
        if meter.samples() == 0 {
            continue;
        }
        profiles.push(meter.integrated().db);
    }
    if profiles.is_empty() {
        return Err(format!("{dir}: no readable audio"));
    }

    println!(
        "{} groups from {seen} files, first {max_seconds:.0} s each",
        profiles.len()
    );
    println!("band,centre_hz,median_db,p10_db,p90_db");
    let mut median = [0.0f32; N_BANDS];
    for k in 0..N_BANDS {
        let mut values: Vec<f32> = profiles.iter().map(|p| p[k]).collect();
        values.sort_by(f32::total_cmp);
        median[k] = values[values.len() / 2];
        let p10 = values[values.len() / 10];
        let p90 = values[values.len() * 9 / 10];
        println!(
            "{k},{:.1},{:.2},{:.2},{:.2}",
            neural_track_dsp::tone::CENTERS[k],
            median[k],
            p10,
            p90
        );
    }
    println!();
    println!("pub const DEFAULT_TARGET_DB: [f32; N_BANDS] = [");
    print!("   ");
    for (k, value) in median.iter().enumerate() {
        print!(" {value:.1},");
        if k % 5 == 4 && k + 1 < N_BANDS {
            print!("\n   ");
        }
    }
    println!("\n];");
    Ok(())
}

/// `tone-match <in-dir> [--ref <dir>] [--max-seconds N]`: fit the ten-band tone target on every
/// WAV, render only the EQ stage and report the band error before and after. With `--ref` the
/// target is the matching file in that directory (a human master), otherwise it is the built-in
/// master curve. This measures the tone stage on its own: no model, no limiter, no level loop.
fn tone_match_command(args: &[String]) -> Result<(), String> {
    let Some(dir) = args.first() else {
        return Err(
            "usage: neural-track-train tone-match <in-dir> [--ref <dir>] [--max-seconds N]".into(),
        );
    };
    let mut ref_dir: Option<String> = None;
    let mut max_seconds = 60.0f32;
    let mut index = 1;
    while index < args.len() {
        match args[index].as_str() {
            "--ref" => {
                index += 1;
                ref_dir = Some(args.get(index).ok_or("--ref needs a directory")?.clone());
            }
            "--max-seconds" => {
                index += 1;
                max_seconds = args
                    .get(index)
                    .and_then(|s| s.parse().ok())
                    .ok_or("--max-seconds needs a number")?;
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
        index += 1;
    }

    let mut files: Vec<String> = Vec::new();
    for entry in fs::read_dir(dir).map_err(|e| format!("{dir}: {e}"))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
        {
            files.push(path.to_string_lossy().into_owned());
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(format!("{dir}: no WAV files"));
    }

    let measure = |path: &str| -> Result<ToneProfile, String> {
        let wav = read_wav(path)?;
        let frames = stereo_frames(&wav);
        let limit = ((wav.sample_rate * max_seconds) as usize).min(frames.len());
        let mut meter = ToneMeter::new(wav.sample_rate);
        for frame in frames.iter().take(limit) {
            meter.process(frame[0], frame[1]);
        }
        Ok(meter.integrated())
    };
    let mean_abs = |p: &ToneProfile, t: &ToneProfile| {
        p.error_to(t).iter().map(|e| e.abs()).sum::<f32>() / N_BANDS as f32
    };

    println!("file,low_db,mid_db,high_db,mean_before_db,mean_after_db,max_before_db,max_after_db");
    let (mut sum_before, mut sum_after, mut worst_before, mut worst_after, mut count) =
        (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0usize);
    for path in &files {
        let wav = read_wav(path)?;
        let frames = stereo_frames(&wav);
        let limit = ((wav.sample_rate * max_seconds) as usize).min(frames.len());
        let audio = &frames[..limit];
        if audio.is_empty() {
            continue;
        }
        let mut meter = ToneMeter::new(wav.sample_rate);
        for frame in audio {
            meter.process(frame[0], frame[1]);
        }
        let before = meter.integrated();
        if before.is_flat() {
            continue;
        }

        let target = match &ref_dir {
            Some(reference_dir) => {
                let name = std::path::Path::new(path)
                    .file_name()
                    .ok_or_else(|| format!("{path}: no file name"))?;
                let reference = std::path::Path::new(reference_dir).join(name);
                measure(&reference.to_string_lossy())?
            }
            None => ToneProfile::from_db(DEFAULT_TARGET_DB),
        };

        let gains = fit_band_gains(&before.error_to(&target), wav.sample_rate);
        let mut chain = MasteringChain::new(wav.sample_rate);
        chain.set_always_limit(false);
        chain.set_target(ChainParams {
            bands: gains,
            ..ChainParams::default()
        });
        let mut after_meter = ToneMeter::new(wav.sample_rate);
        for frame in audio {
            let (l, r) = chain.process(frame[0], frame[1]);
            after_meter.process(l, r);
        }
        let after = after_meter.integrated();

        let (mb, ma) = (mean_abs(&before, &target), mean_abs(&after, &target));
        let (xb, xa) = (before.max_error_to(&target), after.max_error_to(&target));
        let name = std::path::Path::new(path)
            .file_name()
            .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
        println!(
            "{name},{:.2},{:.2},{:.2},{mb:.2},{ma:.2},{xb:.2},{xa:.2}",
            gains[0], gains[1], gains[2]
        );
        sum_before += mb;
        sum_after += ma;
        worst_before = worst_before.max(xb);
        worst_after = worst_after.max(xa);
        count += 1;
    }
    if count == 0 {
        return Err(format!("{dir}: no readable audio"));
    }
    eprintln!(
        "{count} files: mean |band error| {:.2} -> {:.2} dB, worst band {:.2} -> {:.2} dB",
        sum_before / count as f32,
        sum_after / count as f32,
        worst_before,
        worst_after
    );
    Ok(())
}

/// Song id of a corpus filename: `1000079_deg2_gt` -> `1000079`, `01-teardrop` unchanged.
fn group_key(stem: &str) -> String {
    let mut parts: Vec<&str> = stem.split('_').collect();
    if matches!(parts.last(), Some(&"gt") | Some(&"in") | Some(&"out")) {
        parts.pop();
    }
    if parts
        .last()
        .is_some_and(|p| p.strip_prefix("deg").is_some_and(|n| n.parse::<u32>().is_ok()))
    {
        parts.pop();
    }
    parts.join("_")
}

/// One measured stage: consumes a stereo sample.
type StageFn<'a> = Box<dyn FnMut(&(f32, f32)) + 'a>;

/// Per-stage cost of the runtime path on synthetic stereo material. The chain is measured with
/// every stage engaged (EQ, ten tone bells, dynamic bands, multiband, glue, width, clipper, limiter), which is the worst case.
fn profile_command(args: &[String]) -> Result<(), String> {
    use std::time::Instant;
    let seconds: f32 = args
        .first()
        .map(|s| s.parse::<f32>())
        .transpose()
        .map_err(|_| "usage: neural-track-train profile [seconds]")?
        .unwrap_or(10.0)
        .clamp(0.1, 600.0);
    let sr = 48_000.0f32;
    let n = (seconds * sr) as usize;

    // A repeatable stereo signal with content across the spectrum.
    let mut rng = 0x2545_f491u32;
    let mut noise = || {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        (rng as f32 / u32::MAX as f32) - 0.5
    };
    let signal: Vec<(f32, f32)> = (0..n)
        .map(|i| {
            let t = i as f32 / sr;
            let tone = 0.2 * (std::f32::consts::TAU * 220.0 * t).sin()
                + 0.1 * (std::f32::consts::TAU * 3_000.0 * t).sin();
            (0.15 * noise() + tone, 0.15 * noise() + 0.8 * tone)
        })
        .collect();

    let bench = |label: &str, mut run: StageFn<'_>| {
        // One warm-up pass over a tenth of the signal so caches and branch predictors settle.
        for s in signal.iter().take(n / 10) {
            run(s);
        }
        // Three passes, best one: the machine is noisy and the minimum is the least polluted.
        let mut best = f64::MAX;
        for _ in 0..3 {
            let start = Instant::now();
            for s in &signal {
                run(s);
            }
            best = best.min(start.elapsed().as_nanos() as f64 / n as f64);
        }
        println!(
            "{label:<22} {best:>8.1} ns/sample  {:>6.1} % of one core",
            best / 20_833.0 * 100.0
        );
    };

    let params = ChainParams {
        input_db: 3.0,
        low_db: 2.0,
        mid_db: -1.0,
        high_db: 1.5,
        bands: [0.5, -0.5, 1.0, -1.0, 0.5, 0.0, -0.5, 1.0, -1.0, 0.5],
        output_db: -1.0,
        ceiling_db: -1.0,
        glue: 0.4,
        width: 1.2,
        clip: 0.5,
        mb_amount: 0.5,
        dyn_tone: 0.5,
        ..ChainParams::default()
    };

    let mut chain = MasteringChain::new(sr);
    chain.set_target(params);
    chain.set_always_limit(true);
    bench("chain (all engaged)", Box::new(move |&(l, r)| {
        chain.process(l, r);
    }));

    let mut analyzer = Analyzer::new(sr);
    bench("analyzer", Box::new(move |&(l, r)| {
        analyzer.process_sample(l, r);
    }));

    let mut tone = ToneMeter::new(sr);
    bench("tone meter", Box::new(move |&(l, r)| {
        tone.process(l, r);
    }));

    let mut chain = MasteringChain::new(sr);
    chain.set_target(params);
    chain.set_always_limit(true);
    let mut analyzer = Analyzer::new(sr);
    let mut tone = ToneMeter::new(sr);
    bench("combined (process path)", Box::new(move |&(l, r)| {
        analyzer.process_sample(l, r);
        tone.process(l, r);
        chain.process(l, r);
    }));

    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("features") {
        if args.len() < 2 {
            eprintln!("usage: neural-track-train features <mix.wav> [target_lufs]");
            process::exit(2);
        }
        let target = args
            .get(2)
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(-14.0);
        if let Err(e) = extract_features(&args[1], target) {
            eprintln!("error: {e}");
            process::exit(1);
        }
        return;
    }
    if args.first().map(String::as_str) == Some("profile") {
        if let Err(e) = profile_command(&args[1..]) {
            eprintln!("error: {e}");
            process::exit(1);
        }
        return;
    }
    if args.first().map(String::as_str) == Some("render") {
        if let Err(e) = render_command(&args[1..]) {
            eprintln!("error: {e}");
            process::exit(1);
        }
        return;
    }
    if args.first().map(String::as_str) == Some("fit") {
        if args.len() < 3 {
            eprintln!("usage: neural-track-train fit <input.wav> <gt_master.wav>");
            eprintln!(
                "Prints one CSV row: 11 measured input features + 4 chain settings fitted by\n\
                 coordinate descent so the runtime chain output matches the master's features."
            );
            process::exit(2);
        }
        if let Err(e) = fit_command(&args[1..]) {
            eprintln!("error: {e}");
            process::exit(1);
        }
        return;
    }

    if args.first().map(String::as_str) == Some("compare-set") {
        if let Err(e) = compare_set_command(&args[1..]) {
            eprintln!("error: {e}");
            process::exit(1);
        }
        return;
    }
    if args.first().map(String::as_str) == Some("compare") {
        if let Err(e) = compare_command(&args[1..]) {
            eprintln!("error: {e}");
            process::exit(1);
        }
        return;
    }
    if args.first().map(String::as_str) == Some("stats") {
        if args.len() < 2 {
            eprintln!("usage: neural-track-train stats <labels.csv>");
            process::exit(2);
        }
        if let Err(e) = stats_command(&args[1]) {
            eprintln!("error: {e}");
            process::exit(1);
        }
        return;
    }
    if args.first().map(String::as_str) == Some("dyn-stats") {
        if let Err(e) = dyn_stats_command(&args[1..]) {
            eprintln!("error: {e}");
            process::exit(1);
        }
        return;
    }
    if args.first().map(String::as_str) == Some("diagnose-stats") {
        if let Err(e) = diagnose_stats_command(&args[1..]) {
            eprintln!("error: {e}");
            process::exit(1);
        }
        return;
    }
    if args.first().map(String::as_str) == Some("tone-target") {
        if let Err(e) = tone_target_command(&args[1..]) {
            eprintln!("error: {e}");
            process::exit(1);
        }
        return;
    }
    if args.first().map(String::as_str) == Some("tone-match") {
        if let Err(e) = tone_match_command(&args[1..]) {
            eprintln!("error: {e}");
            process::exit(1);
        }
        return;
    }
    if args.first().map(String::as_str) == Some("synth") {
        if let Err(e) = synth_command(&args[1..]) {
            eprintln!("error: {e}");
            process::exit(1);
        }
        return;
    }

    let mut data_path: Option<String> = None;
    let mut eval_only = false;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--data" => {
                index += 1;
                data_path = args.get(index).cloned();
                if data_path.is_none() {
                    eprintln!("--data needs a CSV path");
                    process::exit(2);
                }
            }
            "--eval-only" => eval_only = true,
            other => {
                eprintln!(
                    "unknown argument {other:?}; usage: neural-track-train [--data labels.csv] [--eval-only]"
                );
                process::exit(2);
            }
        }
        index += 1;
    }

    let labelled: Option<Vec<Labelled>> = data_path.as_ref().map(|path| {
        load_csv(path).unwrap_or_else(|e| {
            eprintln!("error: {e}");
            process::exit(1);
        })
    });
    let (train_rows, holdout_rows): (Vec<Labelled>, Vec<Labelled>) = match &labelled {
        Some(rows) => {
            let (train, holdout) = split_rows(rows);
            let songs = rows
                .iter()
                .filter_map(|r| r.group.as_deref())
                .collect::<std::collections::HashSet<_>>()
                .len();
            println!(
                "Real-data mode: {} labelled rows from {} ({} train / {} holdout{})",
                rows.len(),
                data_path.as_deref().unwrap_or("?"),
                train.len(),
                holdout.len(),
                if songs > 0 {
                    format!(", {songs} songs split by group")
                } else {
                    String::new()
                }
            );
            (train, holdout)
        }
        None => (Vec::new(), Vec::new()),
    };

    let mut rng = Rng(SEED);
    let mut net = Net::new(&mut rng);
    // Training samples use a separate stream so the holdout seed stays independent.
    let mut train_rng = Rng(SEED ^ 0xA5A5_A5A5_A5A5_A5A5);

    println!(
        "Training {N_FEATURES}-{N_HIDDEN1}-{N_HIDDEN2}-{N_SETTINGS} MLP: {STEPS} steps x {BATCH} samples"
    );
    for step in 0..STEPS {
        net.clear_grads();
        let mut loss = 0.0f32;
        for _ in 0..BATCH {
            let (f, target_settings) = if train_rows.is_empty() {
                let f = sample(&mut train_rng);
                (f, reference_master(&f))
            } else {
                let idx = ((train_rng.next() * train_rows.len() as f32) as usize)
                    .min(train_rows.len() - 1);
                train_rows[idx].row
            };
            let x = f.normalized();
            let target = target_settings.normalized();
            let (a1, a2, y) = net.forward(&x);
            loss += net.backward(&x, &a1, &a2, &y, &target);
        }
        net.adam(step + 1);
        if step % 500 == 0 || step + 1 == STEPS {
            println!("  step {:>5}  batch loss {:.6}", step + 1, loss / BATCH as f32);
        }
    }

    let (mae, max_err, mse) = if holdout_rows.is_empty() {
        evaluate(&net, 8_192)
    } else {
        evaluate_rows(&net, &holdout_rows)
    };
    let holdout_songs = holdout_rows
        .iter()
        .filter_map(|r| r.group.as_deref())
        .collect::<std::collections::HashSet<_>>()
        .len();
    let holdout_label = if holdout_rows.is_empty() {
        "8,192 unseen synthetic mixes".to_string()
    } else if holdout_songs > 0 {
        format!(
            "{} held-out labelled rows from {} songs",
            holdout_rows.len(),
            holdout_songs
        )
    } else {
        format!("{} held-out labelled rows", holdout_rows.len())
    };
    let names = ["input_db", "glue", "width", "output_db"];
    let units = ["dB", "0-1", "x", "dB"];
    println!("\nHoldout ({holdout_label}), normalized MSE {mse:.6}");
    for i in 0..N_SETTINGS {
        println!(
            "  {:<10} MAE {:>7.4} {:>3}   max {:>7.4}",
            names[i], mae[i], units[i], max_err[i]
        );
    }
    if eval_only {
        println!("\n--eval-only: weights and model report were not written.");
        return;
    }

    let provenance = match &data_path {
        Some(path) => format!("user-supplied labelled CSV {path}"),
        None => "synthetic reference teacher".to_string(),
    };
    let mut weights = format!(
        "#![allow(clippy::excessive_precision)]\n\
         // @generated by tools/train. Do not edit by hand.\n\
         // 11 -> 24 -> 24 -> 7 MLP, tanh hidden layers, row-major (output index major).\n\
         // Training data: {provenance}\n\
         // Regenerate with: cargo run --release -p neural-track-train\n"
    );
    weights.push_str(&array("W1", &net.l1.w));
    weights.push_str(&array("B1", &net.l1.b));
    weights.push_str(&array("W2", &net.l2.w));
    weights.push_str(&array("B2", &net.l2.b));
    weights.push_str(&array("W3", &net.l3.w));
    weights.push_str(&array("B3", &net.l3.b));

    let manifest = env!("CARGO_MANIFEST_DIR");
    let weights_path = format!("{manifest}/../../dsp/src/weights.rs");
    fs::write(&weights_path, &weights).expect("write weights.rs");
    println!("\nWrote {weights_path}");

    let provenance_note = match &data_path {
        Some(path) => format!(
            "**Training data:** user-supplied labelled CSV `{path}` ({} rows). The labels are\n\
             supplied by the user; no real-world dataset is bundled with this repository and the\n\
             trainer cannot verify how those decisions were made. See `docs/real-data.md`.\n",
            labelled.as_ref().map(|r| r.len()).unwrap_or(0)
        ),
        None => "**Provenance caveat:** the labels come from `features::reference_master()`, a\n\
         deterministic hand-written mastering policy, evaluated on synthetically sampled feature\n\
         vectors. The weights are NOT trained on human-mastered audio or on paired mix/master\n\
         audio. The policy's loudness-gain and output-trim constants are calibrated against the\n\
         marginal statistics of the MixCheck Studio dataset (RoEx/QMUL, AES 157th, Zenodo\n\
         10.5281/zenodo.13683186; 150,271 masters / 67,838 mixes) -- marginals only: no per-track\n\
         pairs and no chain parameters exist in that dataset. The `--data` path described in\n\
         `docs/real-data.md` is the upgrade route when labelled data exists.\n"
            .to_string(),
    };
    let mut report = format!(
        "# On-device model report\n\n\
         Generated by `cargo run --release -p neural-track-train`. This file is a build artefact.\n\n\
         ## What the model is\n\n\
         A fully connected 11-24-24-4 MLP with tanh hidden layers and a linear output. It maps a\n\
         measurement of the input mix (loudness, crest, 3-band balance, dynamics, correlation,\n\
         peak, transient density, centroid, target LUFS) to four mastering settings (input gain,\n\
         glue amount, stereo width, output trim). Tone is deliberately absent: the ten-band\n\
         target curve fitted from the measured spectrum owns the EQ, because a curve measured\n\
         from the audio beats a network that only sees three band ratios. The delivery ceiling\n\
         is a user parameter, not a model output.\n\n\
         {provenance_note}\n\
         ## Cost\n\n"
    );
    report.push_str(&format!(
        "- Parameters: {} f32 ({:.1} KiB)\n- Multiply-adds per inference: {}\n- Inference cadence: every 200 ms (~5 Hz)\n- Runtime dependencies: none (no BLAS, no ONNX, no allocations, no network)\n\n",
        neural_track_dsp::model::PARAMETER_COUNT,
        neural_track_dsp::model::PARAMETER_COUNT as f32 * 4.0 / 1024.0,
        neural_track_dsp::model::MACS_PER_INFERENCE
    ));
    report.push_str(&format!(
        "## Training\n\n- Optimiser: Adam (lr {LR}, beta1 {BETA1}, beta2 {BETA2})\n- {STEPS} steps x {BATCH} samples = {} sampled training examples\n- Xavier uniform initialisation, fixed seed {SEED:#x}\n- Training source: {provenance}\n- Holdout: {holdout_label}\n\n",
        STEPS * BATCH
    ));
    report.push_str(&format!(
        "## Holdout accuracy on {holdout_label} (normalized MSE {mse:.6})\n\n| Output | MAE | Max abs error | Unit |\n|---|---:|---:|---|\n"
    ));
    for i in 0..N_SETTINGS {
        report.push_str(&format!(
            "| {} | {:.4} | {:.4} | {} |\n",
            names[i], mae[i], max_err[i], units[i]
        ));
    }
    report.push_str(
        "\nErrors are in physical units (dB / 0-1 / width multiplier). `cargo test -p neural_track_dsp`\n\
         checks the mean absolute error against these figures on an independent sample set.\n",
    );
    let report_path = format!("{manifest}/../../docs/model-report.md");
    fs::write(&report_path, &report).expect("write model report");
    println!("Wrote {report_path}");

    // Sanity: ranges and normalization helpers are shared with the runtime crate.
    assert!(normalize(FEATURE_MIN[0], FEATURE_MIN[0], FEATURE_MAX[0]) == -1.0);
    assert!((denormalize(1.0, SETTING_MAX[1], SETTING_MIN[1]) - 0.0).abs() < 1e-6);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_at_zero_strength_is_a_wire_and_measures_the_whole_signal() {
        let (name, frames) = synthetic_set().swap_remove(1); // steady pink, x0.3
        let r = render_signal(&frames, 48_000.0, -14.0, 0.0, false, 0.0, 0.0);
        let lag = neural_track_dsp::LATENCY_SAMPLES;
        assert!(r.out[..lag].iter().all(|f| *f == [0.0, 0.0]));
        assert!(
            r.out[lag..] == frames[..frames.len() - lag],
            "{name}: neutral settings must pass audio through untouched, delayed by the chain latency"
        );
        let lufs = integrated_lufs(&frames, 48_000.0);
        assert!((-31.0..-28.0).contains(&lufs), "{lufs}");
    }

    fn csv_line(group: Option<&str>) -> String {
        let mut values = [0.0f32; N_FEATURES + N_SETTINGS];
        values[N_FEATURES + 2] = 1.0; // width
        let body = values
            .iter()
            .map(|v| format!("{v:.6}"))
            .collect::<Vec<_>>()
            .join(",");
        match group {
            Some(name) => format!("{name},{body}"),
            None => body,
        }
    }

    #[test]
    fn parses_optional_song_column() {
        let plain = parse_row(&csv_line(None)).unwrap();
        assert_eq!(plain.group, None);
        assert_eq!(plain.row.0, Features::from_array([0.0; N_FEATURES]));

        let grouped = parse_row(&csv_line(Some("song-a"))).unwrap();
        assert_eq!(grouped.group.as_deref(), Some("song-a"));
        assert_eq!(grouped.row.1.width, 1.0);

        assert!(parse_row(&format!("song-a,{}", csv_line(None))).is_ok());
        assert!(parse_row("song-a,1,2,3").is_err());
    }

    #[test]
    fn holdout_split_keeps_every_song_on_one_side() {
        let rows: Vec<Labelled> = (0..5)
            .flat_map(|song| {
                (0..4).map(move |_| Labelled {
                    group: Some(format!("song-{song}")),
                    row: (Features::default(), Settings::default()),
                })
            })
            .collect();
        let (train, holdout) = split_rows(&rows);
        assert_eq!(train.len() + holdout.len(), rows.len());
        assert!(!train.is_empty() && !holdout.is_empty());
        for song in 0..5 {
            let name = format!("song-{song}");
            let in_train = train.iter().any(|r| r.group.as_deref() == Some(&name));
            let in_holdout = holdout.iter().any(|r| r.group.as_deref() == Some(&name));
            assert!(in_train != in_holdout, "{name} leaked across the split");
        }
    }

    #[test]
    fn ungrouped_rows_are_shuffled_before_the_split() {
        let rows: Vec<Labelled> = (0..20)
            .map(|_| Labelled {
                group: None,
                row: (Features::default(), Settings::default()),
            })
            .collect();
        let (train, holdout) = split_rows(&rows);
        assert_eq!(train.len(), 16);
        assert_eq!(holdout.len(), 4);
    }

    #[test]
    fn synth_labels_undo_the_invertible_stages() {
        let mut rng = Rng(SEED);
        for _ in 0..64 {
            let (degradation, label) = synth_settings(&mut rng, -0.2);
            assert!(degradation.input_db + label.input_db < 1e-5);
            assert!((degradation.width * label.width - 1.0).abs() < 0.01);
            assert_eq!(degradation.glue, 0.0);
            assert!(degradation.bands.iter().all(|b| b.abs() < 1e-6));
            assert!(label.input_db >= 1.0 && label.input_db <= 12.0);
            assert!(label.width >= 0.7 && label.width <= 1.3);
        }
    }

    #[test]
    fn spectral_profile_peaks_at_a_tone_and_distance_is_zero_for_identical_input() {
        let sr = 48_000.0;
        let tone: Vec<[f32; 2]> = (0..48_000)
            .map(|i| {
                let s = 0.2 * (std::f32::consts::TAU * 1_000.0 * i as f32 / sr).sin();
                [s, s]
            })
            .collect();
        let profile = spectral_profile(&tone, sr);
        let peak = profile
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap();
        // 1 kHz is band floor(6 * log2(1000 / 20)) = 33.
        assert!((32..=34).contains(&peak), "peak band {peak}");

        assert_eq!(spectral_distance(&tone, sr, &tone, sr), 0.0);

        let mut seed = 1u32;
        let noise: Vec<[f32; 2]> = (0..48_000)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let s = (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
                [s, s]
            })
            .collect();
        let distance = spectral_distance(&tone, sr, &noise, sr);
        assert!(distance > 3.0, "tone vs noise: {distance} dB");
    }
}
