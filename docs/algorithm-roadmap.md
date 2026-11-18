# Algorithm upgrade roadmap

Written 2026-11-11 from a read of `dsp/src/` and one measurement. The UI track is in
`ui-roadmap.md`. Phases are ordered by audible value per effort; each ships on its own.
Effort figures are estimates.

## Measured baseline: the plugin misses its loudness target

A throwaway probe ran stereo pink noise through analyzer → model → chain (AI strength 100 %,
ceiling -1 dB, 30 s, output measured with `LoudnessMeter` over the last 20 s).

| Input | Target -14: output (miss) | Target -9: output (miss) |
|---|---|---|
| -39 LUFS, steady | -20.6 (-6.6) | -20.1 (-11.1) |
| -30 LUFS, steady | -15.4 (-1.4) | -15.5 (-6.5) |
| -19 LUFS, steady | -15.3 (-1.3) | -17.1 (-8.1) |
| -9.5 LUFS, steady | -15.8 (-1.8) | -17.9 (-8.9) |
| -36 LUFS, level moving | -22.2 (-8.2) | -22.0 (-13.0) |
| -26 LUFS, level moving | -17.6 (-3.6) | -16.0 (-7.0) |

- At -14 the steady cases land 1.3–1.8 dB low. Quiet or moving material lands 3.6–13 dB low.
- At -9 every case misses by 5–18 dB. A -9.5 LUFS input is turned **down** to -17.9.
- The limiter's hard clamp almost never engaged on noise (0.001 % of samples at most).
- The suggested settings moved by about 0.6 dB (high band) and up to 1.5 dB (input gain) while
  the material stayed statistically the same.

Limits of the probe: pink noise only, a short-term meter and not an integrated one, no music.
It is not in the repo. Phase A rebuilds it properly.

Why it misses: loudness is open loop. The model predicts an input gain (limited to ±12 dB) from
the input features, and nothing measures the output and corrects it. The glue compressor and
the limiter then remove level that nobody adds back.

## Phase A: offline render and metrics (built 2026-11-11)

```bash
cargo run --release -p neural-master-train -- render [--target -14] [--strength 0.8] [--out DIR] [mix.wav ...]
```

- Runs WAVs (or, with no paths, a built-in set of 30 s seeded pink noise, steady and moving, at
  four levels) through the plugin's own path: analyzer, model every 200 ms, chain, manual
  controls at unity, ceiling -1 dB. `--out` writes the processed audio as 32-bit float WAV.
- Prints per signal: integrated loudness in and out (new `integrated_lufs`, gated over the whole
  signal), miss against the target, output sample peak, samples the limiter's hard clamp had to change (since Phase D; before, the share of samples at the ceiling), and how
  far input gain, the largest EQ band and output trim move after the first 5 s.
- Spectral distance to the input is not built yet; it comes with Phase G.
- Since 2026-11-18 the render and the plugin run the same `dsp/src/engine.rs` (`Engine`), so a
  chain change is made once. The built-in set, `--target -9` and two WAVs printed identical rows
  before and after the move.

Baseline at the plugin default (strength 0.8, target -14), integrated:

| Signal | In | Out | Miss | Peak | dIn | dEQ | dOut |
|---|---|---|---|---|---|---|---|
| pink steady x0.1 | -39.1 | -24.3 | -10.3 | -12.6 | 0.0 | 1.3 | 0.4 |
| pink steady x0.3 | -29.6 | -16.5 | -2.5 | -4.5 | 0.0 | 1.3 | 0.5 |
| pink steady x1 | -19.1 | -15.7 | -1.7 | -3.5 | 0.1 | 1.3 | 1.6 |
| pink steady x3 | -9.6 | -15.6 | -1.6 | **+0.7** | 0.0 | 1.3 | 2.1 |
| pink moving x1 | -24.2 | -19.4 | -5.4 | -2.4 | 1.2 | 1.0 | 4.6 |
| pink moving x3 | -14.7 | -17.6 | -3.6 | -1.6 | 1.2 | 1.0 | 5.8 |

At target -9 and strength 1.0 every signal misses by 5.5 to 17 dB.

Two findings:

- **The model reacts to the target the wrong way on steady material.** At strength 1.0, raising
  the target from -14 to -9 makes steady pink x1 and x3 come out 1.9–2.1 dB *quieter*
  (-15.7 → -17.6 and -16.2 → -18.3). The moving x1 and x3 signals do get louder, by 1.3 and
  2.6 dB. Phase B must pass this: a louder target never gives a quieter output.
- **The first 200 ms are an unlimited wire.** Excluding the ceiling at unity settings is
  documented design (`ChainParams::is_unity`: the user has not asked for limiting). But with AI
  on by default, the AI target is neutral until the first inference, so for about 200 ms after
  start or reset hot input passes unlimited. The +0.7 dBFS peak came from the synthetic x3
  signal, which is already above 0 dBFS at the input; a real WAV cannot exceed 0 dBFS. Fix in B or
  D by starting from the first inference, or by keeping the limiter on while AI is enabled.

## Phase B: hit the target, closed loop (built 2026-11-11)

- `target_trim_step` (`dsp/src/gain_match.rs`) runs every 200 ms. It compares the processed
  signal's short-term loudness (the gain-match meter) with `target_lufs` and moves a trim into the
  limiter by 5 % of the error per step, a time constant of about 4 s, within ±12 dB.
- It holds during silence. It stops raising the level once the limiter takes more than 4 dB off,
  or the trim is at +12 dB, and then reports the target as out of reach. The rail shows the
  trim, or "TARGET: OUT OF REACH".
- It applies whenever the assistant is on (AI on and strength > 0), not scaled by strength, so the
  target is met at any strength.
- Tested on the real chain: lands within 0.3 dB from both sides; reports out of reach when only
  limiting could get there; holds through silence. `render` mirrors it.

Results (`render --strength 1`, integrated, built-in set):

| Signal | -14 before | -14 now | -9 before | -9 now |
|---|---|---|---|---|
| steady x0.1 | -6.5 | -0.2 | -11.1 | -1.7, out of reach |
| steady x0.3 | -1.7 | +0.4 | -6.9 | -1.6, out of reach |
| steady x1 | -1.7 | +0.3 | -8.6 | -1.7, out of reach |
| steady x3 | -2.2 | +0.1 | -9.3 | -1.8, out of reach |
| moving x0.1 | -12.3 | -1.2, out of reach (+12 dB cap) | -17.4 | -6.0, out of reach |
| moving x0.3 | -7.5 | -0.3 | -12.4 | -2.7, out of reach |
| moving x1 | -3.9 | +0.2 | -7.6 | -2.4, out of reach |
| moving x3 | -3.1 | +0.2 | -5.5 | -2.7, out of reach |

- **-14: met.** Steady within ±0.4, moving within ±0.3, except moving x0.1, which needs more than
  +12 dB and says so.
- **-9: not met, and reported.** Pink noise has about 12 dB of crest, so -9 LUFS under a -1 dBFS
  ceiling needs more than the 4 dB of limiting the loop allows. Raising that limit is a product
  decision. Phase D (a cleaner limiter) is what makes it acceptable.
- **The inverted target response is gone.** Steady x1 now gives -13.7 at -14 and -10.7 at -9.
- **Not fixed:** the first 200 ms after start are still an unlimited wire (see Phase A).

## Phase C: learn, then hold (built 2026-11-11)

- New param `ai_hold` ("HOLD" in the assistant row). On: the plugin averages the analyzer
  snapshots of the next 50 non-silent 200 ms intervals (10 s), infers once from the average and
  keeps that suggestion until HOLD is switched off. While it learns, the previous suggestion
  stays in place. The row shows FOLLOWING, LEARNING n % or HELD.
- Off (default): unchanged, the suggestion follows the music every 200 ms.
- The Phase B level loop keeps running in both modes; it moves level only, slowly.
- Tested: silence is skipped, the average is used, and it learns only once. The settings cannot
  move after learning (there is only one inference), so `render` was not extended to measure it.
- Built 2026-11-18: the window follows the loudest passage instead of the first one. A section
  6 dB above the passage being learned that lasts 600 ms (3 intervals) restarts the window; blocks
  more than 6 dB below it are skipped rather than averaged in. A quiet intro or a breakdown no
  longer drags the measurement down, and the progress readout falls back when a louder section
  restarts learning.

## Phase D: limiter (built 2026-11-12)

Before: one smoothed gain from a decaying peak, one 50 ms release, and a hard clamp when the gain
was late. The clamp was clipping.

- Required gain per sample (0.001 dB under the ceiling) → fast stage (instant down, 20 ms hold,
  40 ms release) and slow stage (80 ms attack, 250 ms release), take the lower → sliding minimum
  over the lookahead → moving average. The window lengths plus the interpolator's 4-sample lag
  fit the 96-sample delay, so the gain is fully down when the peak leaves the delay line. The
  clamp stays as a counted backstop (`MasteringChain::clamp_count`, the `clamps` column in
  `render`).
- **Bug fixed: the true-peak interpolator never looked halfway between samples.** Its three
  phases sat at 0, ¼ and ¾ instead of ¼, ½ and ¾. For a peak halfway between samples at fs/4
  that is about 0.7 dB over the ceiling (worked out, not measured on the old code). The test now covers both cases.
- **Bug fixed: the wire and bypass were 2 ms early.** The processed path was delayed by the
  lookahead and the reported latency, the unity wire and the dry/bypass path were not, so
  switching bypass jumped 2 ms and the 10 ms crossfade summed two offset copies. Every path is now
  delayed by 96 samples; the wire is bit-exact after that delay.
- **Fixed: the first 200 ms were an unlimited wire.** With the assistant on, the chain now limits
  even at unity settings (`set_always_limit`), before the first suggestion.
- Not done: a longer interpolation filter. With the phase fix, the 8-tap filter reads a
  half-sample peak at fs/4 within the test's 3 %.

| Measure | Before | Now |
|---|---|---|
| THD, 50 Hz sine, 6 dB of limiting | 0.56 % | 0.002 % |
| THD, 100 Hz sine, 6 dB of limiting | 0.18 % | 0.003 % |
| Clamped samples, built-in set, target -14 / -9 | up to 52 / 354 per signal | 0 / 0 |
| Output peak, steady x3 (input above 0 dBFS) | +0.7 dBFS | -1.1 dBFS |

- The sine figures are a best case: a steady sine needs the same gain every cycle.
- Loudness at -14 is unchanged (within 0.2 dB). At -9 the rows land 0.2–0.4 dB quieter, because
  the clipping that used to add level is gone. They were already reported out of reach; the 4 dB
  limiting budget in Phase B is unchanged and is still a product decision.
- Not measured: pumping on real music, and CPU (the window scan is about 100 compares per
  sample).

## Phase E: glue compressor (built 2026-11-12)

Was: peak detector, hard knee, threshold fixed in dBFS, no sidechain filter, makeup `1 + 0.25·glue`.

- Detector: 100 Hz sidechain high-pass, stereo-linked 10 ms RMS, 6 dB soft knee.
- Threshold is `mean level (3 s) - 1 dB - 6 dB·glue`, ratio `1.5 + 3.5·glue`, so the same `glue`
  acts the same on quiet and loud mixes.
- Makeup is half of the measured average gain reduction (1 s average).
- Test `glue_acts_the_same_at_any_input_level`: net gain at glue 0.7 differs by less than 1 dB
  between a pulsing signal at -30 and -10 dB.
- Render set at -14 LUFS stays within 0.7 dB of target. Not measured: pumping on real music, CPU
  (two `log10` and two `powf` per sample), and a listening comparison. The constants (1 dB / 6 dB
  offset, ratio, half makeup) are first guesses.

## Phase F: equalizer filters (built 2026-11-18)

Was: one-pole splits at 200 Hz and 4 kHz (6 dB/octave), so each band leaked widely into the others.

- Now: serial RBJ biquads — low shelf at 200 Hz, mid bell at 900 Hz (Q 0.7), high shelf at 4 kHz,
  slope 1. Input gain runs before the filters; glue/width/output follow as before.
- The neutral case stays a wire: at 0 dB the shelf coefficients reduce to identity and the wire
  path is still bit-exact. The filters run even when the wire is selected, so re-engaging does
  not click.
- `eq_response_db` exposes the analytic response; the editor curve and the AI-delta labels use it,
  so the display follows the filters instead of the old one-pole approximation.
- Tested: analytic response at the shelf/bell frequencies, measured sine gain within 0.5 dB of
  the response, unity response within 1e-3 dB, and the existing wire/width/limiter tests.
- The model outputs keep their meaning, so the shipped weights were not retrained. A retrain is
  only needed if the teacher's band-gain calibration should change.
- Existing fitted labels (`fit`/SonicMaster) were produced through the old one-pole EQ; rerun
  `fit` before comparing real-data holdout numbers against the new chain.

## Phase G-lite: reference 3-band match (built 2026-11-18)

A stopgap before Phase G, using the then-three-band analyzer and EQ. Superseded by Phase G below;
kept here as history because the editor's drop-to-measure path started as this.

- The editor accepted a dropped WAV, measured its low/mid/high balance with the runtime
  `Analyzer` (first 60 s) and published it through `ReferenceTarget`.
- While `ref_match` was on, a ±3 dB per-band EQ correction moved the current input towards that
  balance (24 dB per unit ratio difference, `features::reference_eq_gains`).
- Limits were: input-only, no output feedback; three wide bands; the reference was not persisted
  and drag-and-drop was the only loader.
- Removed 2026-11-18: `reference_eq_gains` is gone, `ReferenceTarget` carries a ten-band curve,
  and the editor measures dropped files with `ToneMeter` instead of the three-band analyzer.

## Phase G: tonal-balance target (built 2026-11-18, ten-band actuator)

Was: a three-band ratio match with a hand-set dB-per-ratio slope. Now tone is measured, fitted
onto ten filters, and the model no longer predicts EQ at all.

- `dsp/src/tone.rs`: ten octave band-passes (Q 1.4, 31.5 Hz – 16 kHz), a profile normalised to
  the band total and stored in dB, and `fit_band_gains` — a ridge-regularised least-squares fit
  of the ten-band error onto the ten peaking-bell responses (`chain::band_response_db`), solved
  by Gaussian elimination and clamped to ±3 dB.
- `dsp/src/chain.rs`: the EQ is two series cascades — the user's three-band trim (shelf/bell/
  shelf, unchanged knobs) and ten peaking bells (one per octave band, Q √2). Neutral coefficients
  are identity, so the wire stays bit-exact. `ChainParams` gained `bands: [f32; 10]`.
- The model shrank to 11 → 24 → 24 → 4 (input gain, glue, width, output trim; 988 weights) and
  the weights were re-distilled from the teacher: holdout MSE 0.000343, MAE input 0.096 dB /
  glue 0.0044 / width 0.0043 / output 0.120 dB. A network that only sees three band ratios
  cannot express a ten-band curve, and the measured fit beats its 2.3–2.9 dB EQ error anyway.
- `ref_match` defaults to **on**: with no reference loaded the target is the built-in master
  curve, so the assistant works out of the box. The curve is gated on the assistant and REF, not
  on strength — it is a measurement, not a suggestion to crossfade — and the manual knobs are a
  trim on top of it.
- The editor measures a dropped WAV with the same meter (first 60 s) and publishes the curve
  through `ReferenceTarget`; the header draws it as a ten-bar sparkline, the live input as a
  bright line, and the fitted correction as a dashed amber curve in the EQ panel.
- The reference is persisted with the session (`#[persist = "reference"]`, `v1|name|b0..b9`) and
  restored in `initialize`, so a reopened project keeps its target curve and file name.
- Tested: a tone lands in its own band, the fit recovers a known gain set within 0.15 dB, a
  single-band spike stays inside the limit, a bass-heavy synthetic mix moves measurably
  towards the target through the real chain, and the reference string round-trips (including a
  name with `|` and malformed input).
- Measured on real audio with `tone-match` (the EQ stage alone, no model, no limiter): against a
  human master of the same song the mean |band error| drops to a third, 1.05 → 0.42 dB, and the
  worst band 4.19 → 2.21 dB over the 11 pairs in `data/ozone`. Against the built-in median curve
  an unmastered mix only moves 4.00 → 3.27 dB — those mixes sit up to 18 dB away from a master's
  curve and every band clamps. A ±6 dB clamp only got 3.13 / 0.41, so the clamp stays at ±3.
- Not built: genre curves.

## Phase H: imager (built 2026-11-18)

- Above unity width, the side signal below 120 Hz is faded towards mono with a 4th-order
  Linkwitz-Riley high-pass as the widening grows; at or below unity the old width law is
  unchanged, so the neutral setting stays a wire.
- A slow (300 ms) stereo-correlation estimate backs the widening off towards unity when the
  correlation goes negative. Narrowing below unity is left to the user.
- Tested: at width 2 a 60 Hz side tone is attenuated while a 6 kHz side tone is widened; an
  anti-correlated 6 kHz side is held near unity width. `zero_width_is_mono` still passes.

## Phase I: model and data (open-ended)

- The real-data attempt (`docs/model-report-realdata-141.md`, 141 rows) had a holdout error of
  2–4 dB per EQ band. With tone moved out of the model (Phase G), the remaining four outputs
  distilled from the synthetic teacher hold 0.10–0.12 dB MAE, so the question is whether
  labelled data still beats the teacher for glue/width/gain staging.
- The 2026-11-17 rerun (936 rows over 143 songs, `data/realdata-report.md`) reported EQ MAE
  2.3–2.9 dB on a grouped holdout. Those rows carry seven-setting labels from before the
  ten-band actuator; they are still readable (the trainer drops the three EQ columns) but the EQ
  part of any retrain is now meaningless until `data/make_labels.py` regenerates them.
- If it stays: thousands of mix/master pairs, labels fitted through the real chain, and scoring
  by the Phase A audio metrics instead of parameter error.

## Phase 0: evaluation pipeline (built 2026-11-18)

The real-data experiment grew to 936 rows over 143 songs (`data/sonicmaster-labels.csv`;
results in `data/realdata-report.md`). Holdout EQ MAE is 2.3–2.7 dB against 0.1–0.2 dB for the
synthetic teacher, but the trainer split rows 4:1 in file order and the CSV has about 7 rows
per song, so the holdout leaked songs. Fixed before growing the model.

- Built: `--data` accepts an optional leading `song` column and splits the holdout by song.
  `stats <labels.csv>` prints rows, songs, train/holdout sizes and leaked rows; the local CSV
  reports 936 rows / 143 songs / 749 train / 187 holdout / 0 leaked. CSVs without the column
  are shuffled and row-split as before.
- Built: `synth <in.wav> <out.wav> [--seed N] [--group NAME] [--target LUFS]` applies a random
  inverse chain (input gain, EQ, width) to a source master, writes the degraded WAV and prints
  the exact label row. Glue and the limiter cannot be inverted; those labels stay at 0 and the
  headroom keeps the limiter out. The EQ labels are approximate because the serial shelf/bell
  biquads are not exactly invertible by negated gains.
- Built: the WAV reader accepts `WAVE_FORMAT_EXTENSIBLE`, so the Ozone reference WAVs load.
- Built: `compare <a.wav> <b.wav>` reports integrated LUFS, crest, peak, band ratios, a
  band-balance distance and the 1/6-octave distance; `compare-set <in-dir> <out-dir>
  [--out report.csv]` does the same for every matching WAV, so the `data/ozone/in` ↔ `out`
  pairs can be judged as a set. The local 11 pairs show a mean 9.27 dB LUFS lift, a mean band
  distance of 0.078 and a mean 1/6-octave distance of 4.56 dB.
- Built: `--eval-only` trains in memory and reports the holdout without rewriting
  `dsp/src/weights.rs` or `docs/model-report.md`. The grouped rerun (187 rows from 29 songs)
  gives MSE 0.247 and EQ MAE 2.3–2.9 dB: leakage was not the main cause, the labels are still
  the limit.
- Done when the grouped holdout is reported and `synth` rows train without touching the
  SonicMaster labels.

## Phase M2.1: soft clipper (built 2026-11-19)

- `dsp/src/clip.rs`: tanh soft clipper in front of the limiter, knee 6 dB under its threshold.
  Only the residual `f(u) - u` is 4x oversampled (97-tap Kaiser FIR, beta 8), so below the knee
  the stage is an exact 24-sample delay. Latency went from 96 to 120 samples on every path.
- Aliasing, 7 kHz sine clipped hard at 48 kHz (inharmonic over harmonic power): naive curve
  -27.4 dB, oversampled residual -65.7 dB.
- New host param `clip` (0..1): the threshold walks from 3 dB over the ceiling down to it. The
  assistant raises its own clip (loop state, like the target trim) while the output is under
  target and the limiter's peak reduction over the 200 ms interval passes 3 dB. It backs off on
  overshoot, or when the output is on target and the peak reduction stays under 1 dB, so a lower
  target takes it all the way out. "Out of reach" from limiting now waits for the clipper to be
  fully in.
- Limiter fix found on the way: it triggered above `ceiling / margin` but aimed at
  `ceiling * margin`, so a peak just over the ceiling reached the clamp.

Sine 6 dB over the ceiling (`the_clipper_takes_reduction_off_the_limiter`):

| clip | THD 100 Hz | THD 1 kHz | mean limiter GR |
|---|---|---|---|
| 0 | 0.00 % | 0.04 % | -6.02 dB |
| 0.5 | 16.7 % | 16.7 % | -1.43 dB |
| 1 | 20.9 % | 20.9 % | 0.00 dB |

`render --target -9 --strength 1`, built-in set (miss = output minus target, OOR = out-of-reach
steps):

| signal | miss before | miss after | OOR before | OOR after |
|---|---|---|---|---|
| pink steady x0.3 | -2.1 | -0.1 | 119 | 0 |
| pink steady x1 | -2.1 | -0.1 | 125 | 0 |
| pink steady x3 | -2.1 | -0.2 | 113 | 0 |
| pink moving x1 | -2.1 | -0.2 | 108 | 0 |
| pink moving x3 | -2.1 | -0.2 | 104 | 0 |

Eight SonicMaster mixes (`<id>_deg1_in.wav`), same command, before = e77e9a0 (clipper, no loop).
Peak is -1.0 dBFS and clamps are 0 in every row, before and after.

| song | miss before | miss after | OOR before | OOR after | final clip |
|---|---|---|---|---|---|
| 1000079 | -1.7 | -0.1 | 105 | 0 | 0.02 |
| 1001315 | -9.1 | -9.1 | 141 | 141 | 0.00 |
| 10027 | -1.7 | -0.0 | 94 | 0 | 0.15 |
| 1002757 | -1.7 | +0.0 | 103 | 0 | 0.03 |
| 1003509 | -2.7 | -0.2 | 104 | 0 | 0.10 |
| 1003510 | -2.7 | -0.2 | 96 | 0 | 0.43 |
| 1003761 | -2.3 | +0.0 | 108 | 0 | 0.08 |
| 1003815 | -2.5 | -0.2 | 98 | 0 | 0.67 |

1001315 enters at -43.7 LUFS, so the trim hits +12 dB before the limiter matters. Not yet
listened to: the knee bends from 6 dB under the threshold, the first thing to tune if clip 0.67
sounds dense.

The x0.1 rows and pink moving x0.3 stay out of reach: the trim is at its +12 dB limit, not the
limiter. At `--target -14` the clipper never engages and every row is unchanged. `profile`, all
stages engaged with clip 0.5: chain 304 ns/sample, process path 336 ns/sample (was 183).

## Phase M2.2: multiband dynamics (built 2026-11-19)

- `dsp/src/multiband.rs`: three-band downward compressor before the glue. An LR4 tree splits at
  150 Hz and 3 kHz, with the high crossover's allpass on the low band, so the bands sum to a flat
  allpass. Each band is compressed (3:1, 6 dB knee) when it rises 2 dB over its own reference
  level, so it acts the same at any input level. The reference rises over 0.2 s and falls over
  3 s. The low band detector is slower (50 ms RMS, 30/300 ms) so it does not follow the bass
  waveform: a steady 50 Hz tone stays under 0.3 % THD.
- New host param `mb_amount` ("Multiband", 0..1, default 0), a MULTI knob in DYNAMICS. It scales
  the gain reduction, so the onset is continuous. At 0 the stage is skipped and the render is
  byte-identical; switching it on or off crossfades over 20 ms to hide the allpass phase step.
  The assistant does not set it yet.
- Two designs were dropped on the way. Splitting by subtraction (`x - LP(x)`) gave an exact sum,
  but its mid band kept most of a 50 Hz tone and the fast mid gain distorted the bass (2 % THD).
  A symmetric 3 s reference ducked every entry into an empty band: bass entering after a
  breakdown read -10.6 dB at +0.1 s, -7.1 at 0.5 s, -3.8 at 1 s and -1.3 at 2 s. With the 0.2 s
  rise it reads -5.1, -1.7, -0.4 and -0.1 (`a_band_that_was_empty_does_not_duck_a_new_entry`),
  and a kick over steady mids still takes -5.4 dB on the low band only.
- No makeup per band: the tone fit never sees this stage, so makeup would leave an uncorrected
  tilt. The loudness loop restores the level. The glue uses the same symmetric 3 s reference;
  broadband jumps are smaller there, so it is left alone.

Mean band gain reduction at amount 1, `render --mb 1`, four SonicMaster mixes. The spread between
the bands is the static tone shift, at most 0.2 dB:

| song | low | mid | high |
|---|---|---|---|
| 1000079 | -0.13 | -0.13 | -0.13 |
| 10027 | -0.14 | -0.15 | -0.22 |
| 1003509 | -0.11 | -0.18 | -0.22 |
| 1003815 | -0.13 | -0.25 | -0.32 |

Loudness is unchanged within 0.1 dB at -14 and at -9 (all four within 0.2 dB of -9, no
out-of-reach steps). The -14 rows overshoot by up to +1.1 dB with the multiband off as well:
that comes from the loop at strength 0.8, not from this stage. `profile`, every stage engaged
(clip 0.5, multiband 0.5): chain 396 ns/sample, process path 435 ns/sample (was 336); three
`powf` per sample are most of it.

## Phase M2.3: dynamic tone bands (built 2026-11-19)

- `dsp/src/dyntone.rs`: brief cuts at 2, 4 and 8 kHz on moments harsher than masters get
  (sibilance, crashes, bright stabs). Order in `color()`: dynamic bands, multiband, glue, width.
- The plan said the tone meter makes the detector free. It does not: the meter reads the input,
  averages over 500 ms and is read every 200 ms, while de-essing needs milliseconds; and the
  45 s tone target would fire on every hi-hat. The stage has its own detector: each band's share
  of the broadband power on a 2 ms / 60 ms envelope. A full-band jump (a drop) leaves the shares
  alone, so it is not cut (regression test).
- Thresholds are the p99 of that same share over the SonicMaster masters
  (`neural-master-train dyn-stats data/sonicmaster --max-seconds 45`, 143 songs), cut at 4:1,
  at most 6 dB. A loaded reference does not move them yet (`shortcut:` in the code).

| band | p50 | p90 | p95 | p99 (threshold) | p99.9 |
|---|---|---|---|---|---|
| 2 kHz | -12.4 | -7.3 | -6.3 | -4.4 | -2.9 |
| 4 kHz | -15.5 | -9.0 | -7.9 | -5.6 | -2.0 |
| 8 kHz | -19.4 | -11.5 | -9.4 | -5.3 | -2.7 |

- The audio path is `x + Σ (g - 1) · BP(x)`: no coefficient recompute per sample, and exact
  when nothing is over (a dull mix is bit-exact with the stage on). A share cannot pass 0 dB, so
  the deepest cut is about 4 dB (8 kHz, 5.3 dB over at 4:1); a sibilant 7.5 kHz burst takes
  more than 3 dB at 8 kHz and under 1 dB at 2 kHz.
- New host param `dyn_tone` ("Dynamic EQ", 0..1, default 0), a DYN knob in EQUALIZER; EQ bypass
  zeroes it. The assistant does not set it yet. At 0 the stage is skipped and the render is
  byte-identical.
- On six SonicMaster mixes at amount 1 (`render --dyn 1`) the mean cut is 0.00-0.14 dB per band:
  it acts on rare moments, as the p99 thresholds intend. `profile`, every stage engaged:
  chain 428 ns/sample, process path 464 ns/sample (was 437).

## Phase M2.4: genre curves (deferred 2026-11-19)

No local data pairs genre labels with audio. `data/dataset.csv` (MixCheck) has `musical_style`
but no audio and only LOW/MEDIUM/HIGH tonal categories; the SonicMaster audio has no genre
labels. `docs/dataset-research-2026-11.md` names AcousticBrainz (CC0 band energies) plus Discogs
genres (CC0) as the usable source; that is a large download and a new offline script, left for
a separate decision.

## Performance (measured 2026-11-18)

`cargo run --release -p neural-master-train -- profile 10` measures the runtime path on synthetic
stereo material, best of three passes, at 48 kHz:

| Stage | ns/sample | Share of one core |
|---|---|---|
| chain, every stage engaged | 148 | 0.7 % |
| analyzer | 14 | 0.1 % |
| tone meter | 17 | 0.1 % |
| combined (`process` path) | 183 | 0.9 % |

- The chain is 80 % of the path. Removing the true-peak interpolator entirely saves about 8 ns
  (5 %), so the limiter detector is not the cost; the 13 biquads (three manual + ten tone bells,
  both channels) and the glue compressor's `log10`/`powf` dominate and are required for the sound.
- The limiter's sliding minimum became a monotonic deque (amortised O(1) instead of a 97-sample
  scan), and the parameter smoothing is skipped once every value settles within 1e-4 dB of its
  target. Both are tested but measured within noise: the old scan was already vectorised well.
  They are kept as insurance if the lookahead or the band count grows.
- Headroom is large: the whole path is under 1 % of one core, so the remaining cost is not worth
  trading against sound quality.

## Order and dependencies

A → B → C → D are built. A → B → C first: about a week, and it fixes what users hear first (wrong loudness, moving tone).
D before pushing loudness hard. E and F are independent. G depends on F and is built on top of it.
H is independent. Phase 0 now runs before F–I: the grouped holdout and `synth` rows are the
measurement the later phases are judged on. Phase G's ten-band actuator is the remaining half of
that phase; it needs more filter bands in `Settings`, which changes the model's output layer.

Not planned: multiband dynamics, linear-phase EQ, oversampled processing, certified BS.1770
metering. Each is a larger project than anything above.
