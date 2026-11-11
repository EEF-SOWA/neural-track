#![allow(clippy::needless_range_loop, clippy::manual_is_multiple_of)]
//! Offline distillation of the reference mastering teacher into the on-device MLP.
//!
//! `cargo run --release -p neural-master-train`
//!
//! Generates `dsp/src/weights.rs` and `docs/model-report.md`. No third-party dependencies: the
//! network, gradients and Adam optimiser are plain Rust, so the trainer and the inference code
//! share exactly the same feature/parameter definitions from `neural_master_dsp`.

use neural_master_dsp::features::{
    normalize, reference_master, denormalize, Features, Settings, FEATURE_MAX, FEATURE_MIN,
    N_FEATURES, N_SETTINGS, SETTING_MAX, SETTING_MIN,
};
use neural_master_dsp::model::{N_HIDDEN1, N_HIDDEN2};
use neural_master_dsp::{
    integrated_lufs, target_trim_step, Analyzer, ChainParams, LoudnessMeter, MasteringChain, Model,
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

const FEATURE_HEADER: &str = "loudness_db,crest_db,low_ratio,mid_ratio,high_ratio,dynamics_db,correlation,peak_db,transient_density,centroid,target_lufs";
const SETTING_HEADER: &str = "input_db,low_db,mid_db,high_db,glue,width,output_db";

/// One CSV row: 11 measured features followed by 7 mastering settings chosen for that mix.
fn parse_row(line: &str) -> Result<Row, String> {
    let parts: Vec<&str> = line.trim().split(',').collect();
    if parts.len() != N_FEATURES + N_SETTINGS {
        return Err(format!(
            "expected {} columns, found {}",
            N_FEATURES + N_SETTINGS,
            parts.len()
        ));
    }
    let mut values = [0.0f32; N_FEATURES + N_SETTINGS];
    for (i, part) in parts.iter().enumerate() {
        let value: f32 = part
            .trim()
            .parse()
            .map_err(|_| format!("column {} is not a number: {part:?}", i + 1))?;
        if !value.is_finite() {
            return Err(format!("column {} is not finite", i + 1));
        }
        values[i] = value;
    }
    let mut f_raw = [0.0f32; N_FEATURES];
    f_raw.copy_from_slice(&values[..N_FEATURES]);
    let mut s_raw = [0.0f32; N_SETTINGS];
    s_raw.copy_from_slice(&values[N_FEATURES..]);
    let mut settings = Settings {
        input_db: s_raw[0],
        low_db: s_raw[1],
        mid_db: s_raw[2],
        high_db: s_raw[3],
        glue: s_raw[4],
        width: s_raw[5],
        output_db: s_raw[6],
    };
    settings.clamp_to_ranges();
    Ok((Features::from_array(f_raw), settings))
}

fn load_csv(path: &str) -> Result<Vec<Row>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut rows = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("loudness_db") {
            continue;
        }
        rows.push(
            parse_row(trimmed).map_err(|e| format!("{path}:{}: {e}", index + 1))?,
        );
    }
    if rows.len() < 16 {
        return Err(format!(
            "need at least 16 labelled rows, found {} in {path}",
            rows.len()
        ));
    }
    Ok(rows)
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
            fmt = Some((
                le_u16(&b, start),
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
        "Append the seven label columns ({SETTING_HEADER}) to use this row for --data training."
    );
    Ok(())
}

/// Build a `Settings` from its 7-array form, clamped to the declared ranges.
fn settings_from(a: [f32; N_SETTINGS]) -> Settings {
    let mut s = Settings {
        input_db: a[0],
        low_db: a[1],
        mid_db: a[2],
        high_db: a[3],
        glue: a[4],
        width: a[5],
        output_db: a[6],
    };
    s.clamp_to_ranges();
    s
}

fn to_chain_params(s: &Settings) -> ChainParams {
    ChainParams {
        input_db: s.input_db,
        low_db: s.low_db,
        mid_db: s.mid_db,
        high_db: s.high_db,
        output_db: s.output_db,
        ceiling_db: -1.0,
        glue: s.glue,
        width: s.width,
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
    let fitted = settings_from([
        params.input_db,
        params.low_db,
        params.mid_db,
        params.high_db,
        params.glue,
        params.width,
        params.output_db,
    ]);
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

/// Fit the seven chain settings for one (degraded input, ground-truth master) pair by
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

    // Start from the calibrated teacher applied to the measured input.
    let init = reference_master(&input_f).as_array();
    let mut cur = init;
    let mut best_cost = fit_cost(&inp, frames, &gt, &to_chain_params(&settings_from(cur)), &init);

    // Coarse-to-fine coordinate descent, three sweeps over all seven parameters.
    const STEPS: [&[f32]; N_SETTINGS] = [
        &[4.0, 1.5, 0.5], // input_db
        &[2.5, 1.0, 0.3], // low_db
        &[2.5, 1.0, 0.3], // mid_db
        &[2.5, 1.0, 0.3], // high_db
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
                    let cost = fit_cost(&inp, frames, &gt, &to_chain_params(&s), &init);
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
        fit_cost(&inp, frames, &gt, &to_chain_params(&settings_from(init)), &init);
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

fn evaluate_rows(net: &Net, rows: &[Row]) -> ([f32; N_SETTINGS], [f32; N_SETTINGS], f32) {    let mut mae = [0.0f32; N_SETTINGS];
    let mut max_err = [0.0f32; N_SETTINGS];
    let mut mse = 0.0f32;
    let count = rows.len().max(1);
    for (features, expected) in rows {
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
    /// Max - min of each suggested setting (before the strength blend) after the first 5 s.
    wander: [f32; N_SETTINGS],
    clamps: u64,
    /// Final closed-loop trim and how many analysis steps reported the target out of reach.
    trim: f32,
    unreachable_steps: usize,
}

/// Run a signal through the plugin's own path: analyzer -> model every 200 ms -> chain, with
/// manual controls at unity, AI strength `strength` and the default -1 dB ceiling.
/// shortcut: mirrors `NeuralMaster::process` by hand, so a change there must be repeated here.
fn render_signal(frames: &[[f32; 2]], sr: f32, target: f32, strength: f32) -> Rendered {
    let mut analyzer = Analyzer::new(sr);
    let mut chain = MasteringChain::new(sr);
    chain.set_always_limit(strength > 0.0);
    let interval = ((sr * 0.2) as usize).max(1);
    let settle = (sr * 5.0) as usize;
    let neutral = Settings::default().as_array();
    let (mut lo, mut hi) = ([f32::MAX; N_SETTINGS], [f32::MIN; N_SETTINGS]);
    let mut ai = Settings::default();
    let (mut dry, mut wet) = (LoudnessMeter::new(sr), LoudnessMeter::new(sr));
    let (mut trim, mut unreachable) = (0.0f32, 0usize);
    let mut out = Vec::with_capacity(frames.len());
    for (i, &[l, r]) in frames.iter().enumerate() {
        analyzer.process_sample(l, r);
        dry.process_sample(l, r);
        if i % interval == interval - 1 {
            let mut f = analyzer.snapshot();
            f.target_lufs = target;
            ai = Model::infer_settings(&f);
            if strength > 0.0 {
                let limiter_db = 20.0 * chain.limiter_gain().max(1e-6).log10();
                let step = target_trim_step(trim, target, dry.loudness_db(), wet.loudness_db(), limiter_db);
                trim = step.0;
                unreachable += step.1 as usize;
            }
            if i >= settle {
                for (k, v) in ai.as_array().into_iter().enumerate() {
                    (lo[k], hi[k]) = (lo[k].min(v), hi[k].max(v));
                }
            }
        }
        if i % 512 == 0 {
            let a = ai.as_array();
            let blend: [f32; N_SETTINGS] =
                std::array::from_fn(|k| neutral[k] + (a[k] - neutral[k]) * strength);
            let mut params = to_chain_params(&settings_from(blend));
            if strength > 0.0 {
                params.output_db += trim;
            }
            chain.set_target(params);
        }
        let (ol, or) = chain.process(l, r);
        wet.process_sample(ol, or);
        out.push([ol, or]);
    }
    let wander = std::array::from_fn(|k| (hi[k] - lo[k]).max(0.0));
    Rendered { out, wander, clamps: chain.clamp_count(), trim, unreachable_steps: unreachable }
}

fn peak_db(frames: &[[f32; 2]]) -> f32 {
    let peak = frames.iter().fold(0.0f32, |m, f| m.max(f[0].abs()).max(f[1].abs()));
    20.0 * (peak + 1e-9).log10()
}

/// `render [--target LUFS] [--strength 0..1] [--out DIR] [mix.wav ...]`: one metrics row per
/// signal. Without WAV paths it uses the built-in pink-noise set.
fn render_command(args: &[String]) -> Result<(), String> {
    let (mut target, mut strength, mut out_dir, mut paths) = (-14.0f32, 0.8f32, None, vec![]);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--target" => target = value()?.parse().map_err(|_| "bad --target")?,
            "--strength" => strength = value()?.parse().map_err(|_| "bad --strength")?,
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
        "target {target} LUFS, AI strength {strength}, ceiling -1 dBFS. Loudness is integrated over the whole signal."
    );
    println!(
        "{:<28} {:>7} {:>7} {:>6} {:>7} {:>9} {:>6} {:>6} {:>6} {:>6} {:>5}",
        "signal", "in", "out", "miss", "peak", "clamps", "dIn", "dEQ", "dOut", "trim", "OOR"
    );
    for (name, sr, frames) in &signals {
        let r = render_signal(frames, *sr, target, strength);
        let (lin, lout) = (integrated_lufs(frames, *sr), integrated_lufs(&r.out, *sr));
        let w = r.wander;
        println!(
            "{:<28} {:>7.1} {:>7.1} {:>+6.1} {:>7.1} {:>9} {:>6.1} {:>6.1} {:>6.1} {:>+6.1} {:>5}",
            name,
            lin,
            lout,
            lout - target,
            peak_db(&r.out),
            r.clamps,
            w[0],
            w[1].max(w[2]).max(w[3]),
            w[6],
            r.trim,
            r.unreachable_steps,
        );
        if let Some(dir) = &out_dir {
            let file = std::path::Path::new(name).file_stem().map_or(name.clone(), |s| s.to_string_lossy().into());
            write_wav(&format!("{dir}/{}.wav", file.replace(' ', "_")), &r.out, *sr)?;
        }
    }
    println!("trim: final closed-loop level trim (dB). OOR: analysis steps with the target out of reach.");
    println!("dIn/dEQ/dOut: how far input gain, the largest EQ band and output trim move after the first 5 s (dB).");
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("features") {
        if args.len() < 2 {
            eprintln!("usage: neural-master-train features <mix.wav> [target_lufs]");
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
    if args.first().map(String::as_str) == Some("render") {
        if let Err(e) = render_command(&args[1..]) {
            eprintln!("error: {e}");
            process::exit(1);
        }
        return;
    }
    if args.first().map(String::as_str) == Some("fit") {
        if args.len() < 3 {
            eprintln!("usage: neural-master-train fit <input.wav> <gt_master.wav>");
            eprintln!(
                "Prints one CSV row: 11 measured input features + 7 chain settings fitted by\n\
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

    let mut data_path: Option<String> = None;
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
            other => {
                eprintln!("unknown argument {other:?}; usage: neural-master-train [--data labels.csv]");
                process::exit(2);
            }
        }
        index += 1;
    }

    let labelled: Option<Vec<Row>> = data_path.as_ref().map(|path| {
        load_csv(path).unwrap_or_else(|e| {
            eprintln!("error: {e}");
            process::exit(1);
        })
    });
    let (train_rows, holdout_rows): (Vec<Row>, Vec<Row>) = match &labelled {
        Some(rows) => {
            let split = rows.len() * 4 / 5;
            println!(
                "Real-data mode: {} labelled rows from {} ({} train / {} holdout)",
                rows.len(),
                data_path.as_deref().unwrap_or("?"),
                split,
                rows.len() - split
            );
            (rows[..split].to_vec(), rows[split..].to_vec())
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
                train_rows[idx]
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
    let holdout_label = if holdout_rows.is_empty() {
        "8,192 unseen synthetic mixes".to_string()
    } else {
        format!("{} held-out labelled rows", holdout_rows.len())
    };
    let names = [
        "input_db", "low_db", "mid_db", "high_db", "glue", "width", "output_db",
    ];
    let units = ["dB", "dB", "dB", "dB", "0-1", "x", "dB"];
    println!("\nHoldout ({holdout_label}), normalized MSE {mse:.6}");
    for i in 0..N_SETTINGS {
        println!(
            "  {:<10} MAE {:>7.4} {:>3}   max {:>7.4}",
            names[i], mae[i], units[i], max_err[i]
        );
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
         // Regenerate with: cargo run --release -p neural-master-train\n"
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
         Generated by `cargo run --release -p neural-master-train`. This file is a build artefact.\n\n\
         ## What the model is\n\n\
         A fully connected 11-24-24-7 MLP with tanh hidden layers and a linear output. It maps a\n\
         measurement of the input mix (loudness, crest, 3-band balance, dynamics, correlation,\n\
         peak, transient density, centroid, target LUFS) to seven mastering settings (input gain,\n\
         low/mid/high EQ, glue amount, stereo width, output trim). The delivery ceiling is a user\n\
         parameter, not a model output.\n\n\
         {provenance_note}\n\
         ## Cost\n\n"
    );
    report.push_str(&format!(
        "- Parameters: {} f32 ({:.1} KiB)\n- Multiply-adds per inference: {}\n- Inference cadence: every 200 ms (~5 Hz)\n- Runtime dependencies: none (no BLAS, no ONNX, no allocations, no network)\n\n",
        neural_master_dsp::model::PARAMETER_COUNT,
        neural_master_dsp::model::PARAMETER_COUNT as f32 * 4.0 / 1024.0,
        neural_master_dsp::model::MACS_PER_INFERENCE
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
        "\nErrors are in physical units (dB / 0-1 / width multiplier). `cargo test -p neural_master_dsp`\n\
         checks the mean absolute error against these figures on an independent sample set.\n",
    );
    let report_path = format!("{manifest}/../../docs/model-report.md");
    fs::write(&report_path, &report).expect("write model report");
    println!("Wrote {report_path}");

    // Sanity: ranges and normalization helpers are shared with the runtime crate.
    assert!(normalize(FEATURE_MIN[0], FEATURE_MIN[0], FEATURE_MAX[0]) == -1.0);
    assert!((denormalize(1.0, SETTING_MIN[4], SETTING_MAX[4]) - 1.0).abs() < 1e-6);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_at_zero_strength_is_a_wire_and_measures_the_whole_signal() {
        let (name, frames) = synthetic_set().swap_remove(1); // steady pink, x0.3
        let r = render_signal(&frames, 48_000.0, -14.0, 0.0);
        let lag = neural_master_dsp::LOOKAHEAD_SAMPLES;
        assert!(r.out[..lag].iter().all(|f| *f == [0.0, 0.0]));
        assert!(
            r.out[lag..] == frames[..frames.len() - lag],
            "{name}: neutral settings must pass audio through untouched, delayed by the lookahead"
        );
        let lufs = integrated_lufs(&frames, 48_000.0);
        assert!((-31.0..-28.0).contains(&lufs), "{lufs}");
    }
}
