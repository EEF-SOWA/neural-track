# Training on real mastering decisions

The shipped weights are distilled from a synthetic teacher (see `model-report.md`). This document
describes how to replace them with weights learned from real mixes and real mastering decisions.

**No real dataset is bundled with this repository.** The trainer only provides the ingestion path;
the labels must come from you (a mastering engineer's settings, a recall sheet, or a DAW project
export). The trainer cannot verify that labels are correct or that the audio was actually mastered.

## 1. Measure a mix with the runtime analyzer

```bash
cargo run --release -p neural-master-train -- features /path/to/mix.wav -14 > row.csv
```

`features` prints a header and one row of the 11 features, measured with exactly the same
`Analyzer` the plugin uses (BS.1770-style K-weighted gated loudness, 200 ms inference cadence).
The optional second argument is `target_lufs` (default `-14`). Supported WAV: PCM 8/16/24/32-bit
and 32-bit IEEE float, mono or stereo. Mono is duplicated to both channels. `target_lufs` is part
of the model input, so use the same target you intend to master to.

Example row:

```
loudness_db,crest_db,low_ratio,mid_ratio,high_ratio,dynamics_db,correlation,peak_db,transient_density,centroid,target_lufs
-24.612505,4.296954,0.187185,0.805254,0.007561,0.366920,0.980060,-20.045601,0.008479,0.437131,-14.000000
```

## 2. Append the seven labels

Each row needs the settings used to master that mix, in the plugin's own units:

| Column | Meaning | Valid range |
|---|---|---|
| `input_db` | Input gain | -12..12 dB |
| `low_db` | Low EQ | -6..6 dB |
| `mid_db` | Mid EQ | -6..6 dB |
| `high_db` | High EQ | -6..6 dB |
| `glue` | Compressor amount | 0..1 |
| `width` | Stereo width | 0.7..1.3 |
| `output_db` | Output trim | -6..6 dB |

Full header (18 columns):

```
loudness_db,crest_db,low_ratio,mid_ratio,high_ratio,dynamics_db,correlation,peak_db,transient_density,centroid,target_lufs,input_db,low_db,mid_db,high_db,glue,width,output_db
```

Out-of-range values are clamped to the ranges above; non-finite values and malformed rows are
rejected with a file/line error. Header lines and `#` comments are ignored. At least 16 labelled
rows are required; a 4:1 train/holdout split is applied in file order, so **shuffle your rows
before writing the CSV** if they are grouped by source or genre.

The ceiling is deliberately not a label: it is a delivery specification, not a musical decision.

## 2b. Or derive labels automatically from an (input, master) audio pair

When you have a degraded/pre-master recording *and* its reference master, `fit` derives the
seven labels by coordinate descent: it renders the input through the actual runtime
`MasteringChain` and searches for the settings whose output features best match the master's
features (loudness and band balance weighted highest, small regularisation pull towards the
teacher's proposal).

```bash
cargo build --release -p neural-master-train
./target/release/neural-master-train fit input.wav reference_master.wav
# stderr: cost <initial> -> <final>;  stdout: header + one full 18-column CSV row
```

- Fit window: leading 8 s (≈3 s per pair in release). Ground-truth features are measured over
  the whole master file; the emitted feature row is measured over the same 8 s window.
- Pairs whose master the chain cannot approach (reverb-heavy degradations, targets beyond
  ±12 dB input gain) leave a high residual cost — check the stderr cost before trusting a row.
- Inputs whose measured loudness saturates the analyzer floor (-40 dB) produce blind, unreliable
  fits; drop those rows.
- `data/fetch_sonicmaster.py` + `data/make_labels.py` run this end-to-end over the SonicMaster
  dataset (see `data/README.md` for the experiment this produced).

## 3. Train

```bash
cargo run --release -p neural-master-train -- --data labels.csv
cargo test --workspace
cargo xtask bundle neural_master --release
```

The trainer rewrites `dsp/src/weights.rs` and `docs/model-report.md`, reporting holdout MAE and
max error in physical units. The generated weight file records the CSV path in its header.

To fall back to the synthetic teacher:

```bash
cargo run --release -p neural-master-train
```

## Caveats

- This is supervised regression on 11 scalar features. It cannot learn timbral decisions that the
  analyzer does not measure, and it does not process audio.
- Audio-derived labels must be paired with the *pre-master* mix measurement, not the mastered
  output, or the model learns a feedback mapping.
- With a few hundred rows the network will mostly memorise the labels. Aim for thousands of
  diverse rows, and inspect the holdout max error rather than only the mean.
- `dsp/src/model.rs` contains a parity test against `reference_master()`. After training on real
  data that test will fail by design: it asserts the model tracks the synthetic teacher. Replace it
  with a test that checks the model against your own held-out labels.
- Swap `dsp/src/weights.rs` alone to change the decision model; no plugin code changes are needed
  as long as the six constants keep their names and dimensions.
