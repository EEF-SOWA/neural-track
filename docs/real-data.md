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
The optional second argument is `target_lufs` (default `-14`). Supported WAV: PCM 8/16/24/32-bit,
32-bit IEEE float and `WAVE_FORMAT_EXTENSIBLE`, mono or stereo. Mono is duplicated to both
channels. `target_lufs` is part of the model input, so use the same target you intend to master
to.

Example row:

```
loudness_db,crest_db,low_ratio,mid_ratio,high_ratio,dynamics_db,correlation,peak_db,transient_density,centroid,target_lufs
-24.612505,4.296954,0.187185,0.805254,0.007561,0.366920,0.980060,-20.045601,0.008479,0.437131,-14.000000
```

## 2. Append the four labels

Each row needs the settings the model predicts, in the plugin's own units. Tone is not one of
them: the ten-band curve is fitted from the measured audio at run time, so EQ columns are
neither predicted nor trained.

| Column | Meaning | Valid range |
|---|---|---|
| `input_db` | Input gain | -12..12 dB |
| `glue` | Compressor amount | 0..1 |
| `width` | Stereo width | 0.7..1.3 |
| `output_db` | Output trim | -6..6 dB |

Full header (15 columns):

```
loudness_db,crest_db,low_ratio,mid_ratio,high_ratio,dynamics_db,correlation,peak_db,transient_density,centroid,target_lufs,input_db,glue,width,output_db
```

The old 18-column rows (with `low_db,mid_db,high_db` between `input_db` and `glue`) are still
read; the trainer ignores the three EQ columns. An optional `song` column may come first (16
columns, or 19 in the old layout). The trainer then keeps every row of a song on the same side
of the train/holdout split. Without it, rows are shuffled and split 4:1, so **add the song
column or shuffle your rows** if they are grouped by source or genre.

```
song,loudness_db,...,output_db
1000079,-18.190210,...,2.897449
```

Out-of-range values are clamped to the ranges above; non-finite values and malformed rows are
rejected with a file/line error. Header lines and `#` comments are ignored. At least 16 labelled
rows are required. `stats labels.csv` prints the row, song and split counts plus how many rows
leak across the split.

The ceiling is deliberately not a label: it is a delivery specification, not a musical decision.

## 2b. Or derive labels automatically from an (input, master) audio pair

When you have a degraded/pre-master recording *and* its reference master, `fit` derives the
four labels by coordinate descent: it fits the ten-band curve from the input towards the
master's measured curve once, then renders the input through the actual runtime
`MasteringChain` and searches for glue/width/gain settings whose output features best match the
master's features (loudness and band balance weighted highest, small regularisation pull
towards the teacher's proposal).

```bash
cargo build --release -p neural-master-train
./target/release/neural-master-train fit input.wav reference_master.wav
# stderr: cost <initial> -> <final>;  stdout: header + one full 15-column CSV row
```

- Fit window: leading 8 s (≈3 s per pair in release). Ground-truth features are measured over
  the whole master file; the emitted feature row is measured over the same 8 s window.
- Pairs whose master the chain cannot approach (reverb-heavy degradations, targets beyond
  ±12 dB input gain) leave a high residual cost — check the stderr cost before trusting a row.
- Inputs whose measured loudness saturates the analyzer floor (-40 dB) produce blind, unreliable
  fits; drop those rows.
- `data/fetch_sonicmaster.py` + `data/make_labels.py` run this end-to-end over the SonicMaster
  dataset (see `data/README.md` for the experiment this produced).

## 2c. Or synthesize pairs from the chain itself

`synth` applies a random *inverse* chain to a source master, writes the degraded copy and prints
the label row that teaches the model to undo it. No new labelled audio is needed.

```bash
./target/release/neural-master-train synth master.wav degraded.wav \
    [--seed 7] [--group song-a] [--target -14] > row.csv
```

- Only invertible stages are used: input gain and width cancel exactly, EQ approximately
  (negated gains on the serial shelf/bell biquads are not an exact inverse), and glue stays 0
  because it cannot be undone. The input attenuation keeps the limiter out, so the pair stays
  linear.
- The label is the inverse, not a musical decision: it restores the source, it does not master
  it to `target_lufs`. Mix these rows with teacher or fitted rows instead of replacing them.
- The output header starts with `song`, so a directory of synthesized rows can be concatenated
  and split by song. `--group` defaults to the output file stem.

## 2d. Measure a tone target

The tone match aims at a ten-band curve. `tone-target` prints the median curve of a directory of
masters, deduplicated by song id, as a table plus the Rust array for `tone::DEFAULT_TARGET_DB`:

```bash
./target/release/neural-master-train tone-target data/sonicmaster [--max-seconds 45]
```

The shipped default comes from this command over the 143 SonicMaster masters; the eleven Ozone
masters in `data/ozone/out` agree within 3 dB per band.

`tone-match` measures what the fit actually achieves. It fits every WAV in a directory, renders
**only the EQ stage** (no model, no limiter, no level loop) and prints the ten-band error before
and after, one row per file:

```bash
./target/release/neural-master-train tone-match data/ozone/in --ref data/ozone/out
```

`--ref` makes the target the same file name in another directory (a human master); without it the
target is the built-in median curve. `--max-seconds` (default 60) caps how much of each file is
measured and rendered. The last line on stderr is the summary.

Results on the local pairs, first 60 s each:

| Target | Mean \|band error\| | Worst band |
|---|---|---|
| The matching human master (`--ref`) | 1.05 → **0.53 dB** | 4.19 → **2.71 dB** |
| The built-in median curve | 4.00 → 3.47 dB | 18.15 → 18.15 dB |

Two conclusions. Fitting to a real master works: the error roughly halves. Fitting an unmastered
mix to the generic curve barely moves it — the three filters cannot express an 18 dB tilt and
saturate at the ±3 dB clamp. Raising the clamp to ±6 dB changed those numbers only to 3.32 and
0.48, so the limit is the filter shape, not the range; a ten-band actuator is the fix.

## 3. Train

```bash
cargo run --release -p neural-master-train -- --data labels.csv
cargo run --release -p neural-master-train -- --data labels.csv --eval-only  # metrics only
cargo test --workspace
cargo xtask bundle neural_master --release
```

`--eval-only` trains in memory and prints the holdout metrics without rewriting
`dsp/src/weights.rs` or `docs/model-report.md`, so a new CSV can be measured before it replaces
the shipped model.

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
