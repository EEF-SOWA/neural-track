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
  signal), miss against the target, output sample peak, share of samples at the ceiling, and how
  far input gain, the largest EQ band and output trim move after the first 5 s.
- Spectral distance to the input is not built yet; it comes with Phase G.
- shortcut: the render mirrors `NeuralMaster::process` by hand, so a change there must be
  repeated in `tools/train`.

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

## Phase B: hit the target, closed loop (1–2 days)

- After the chain, compare the measured output loudness with `target_lufs` and trim the gain
  into the limiter slowly (several seconds), within a limit.
- `GainMatch` already runs a `LoudnessMeter` on the processed signal, so the measurement exists.
- Report when the target cannot be reached under the ceiling instead of pushing the limiter harder.
- Done when the steady cases land within ±0.5 LU and the moving cases within ±1.5 LU, at -14 and -9.

## Phase C: learn, then hold (1–2 days)

Settings that follow the music every 200 ms change the tone during a song. Ozone listens, sets,
and stops.

- A Learn state: average the features over the loudest N seconds, infer once, hold.
- Keep the current continuous mode as an option.
- `APPLY AI` already freezes a suggestion; this makes the suggestion itself stable.
- Done when settings stay within 0.1 dB after Learn on the Phase A set.

## Phase D: limiter (3–4 days)

Now: one smoothed gain from a decaying peak, 2 ms lookahead, one release time, and a hard clamp
when the gain is late. The clamp is clipping.

- Replace it with a sliding-window minimum over the lookahead, smoothed so the gain reaches its
  target exactly when the peak arrives. The clamp then stays as a backstop that never fires.
- Two-stage release (fast for transients, slow for sustained level) to cut pumping.
- Longer interpolation filter for the true-peak estimate (now 8 taps, 3 phases).
- This matters more after Phase B, which will drive the limiter harder.
- Done when the clamp count is zero on the test set and distortion on a bass sine at 6 dB of
  reduction is lower than now.

## Phase E: glue compressor (2–3 days)

Now: peak detector, hard knee, threshold fixed in dBFS (-6 to -30), no sidechain filter, makeup
`1 + 0.25·glue`.

- Threshold relative to the measured loudness, so the same `glue` acts the same on quiet and
  loud mixes.
- RMS detector, soft knee, sidechain high-pass near 100 Hz so the kick does not pump the mix.
- Makeup from the measured gain reduction instead of a constant.
- Done when gain reduction at a given `glue` varies by less than 1 dB across input levels
  from -30 to -10 LUFS.

## Phase F: equalizer filters (3–5 days)

Now: one-pole splits at 200 Hz and 4 kHz (6 dB/octave), so each band leaks widely into the others.

- Low shelf, bell and high shelf biquads, with the unity case still bit-exact.
- The model's three outputs keep their meaning, so the teacher and weights need retraining and
  `eq_db` in the editor needs the new response.
- Done when the retrained parity test passes and the display matches a measured sweep within 0.5 dB.

## Phase G: tonal-balance target (4–6 days)

This is the larger change and the one closest to what Ozone does. It also removes the need for
labelled data for the EQ.

- Measure the long-term spectrum in about 10 bands (the GUI FFT code can move to the DSP crate
  for offline use; the audio thread keeps cheap band filters).
- Compare with a target curve and derive the EQ gains from the difference, limited to a few dB.
- Targets: a few genre curves, or a reference track the user loads.
- The MLP then covers only what a curve cannot: glue, width and gain staging. Or it is retired.
- Done when the band error against the target falls on the test set and you prefer it by ear.

## Phase H: imager (1 day)

- Keep the low end mono: apply width only above about 120 Hz.
- Reduce widening automatically when the correlation goes negative.

## Phase I: model and data (open-ended)

- The real-data attempt (`docs/model-report-realdata-141.md`, 141 rows) has a holdout error of
  2–4 dB per EQ band, against 0.1–0.2 dB for the synthetic teacher. That is too few rows and
  noisy labels, not a model-size problem.
- Before more training, decide whether Phase G makes it unnecessary.
- If it stays: thousands of mix/master pairs, labels fitted through the real chain, and scoring
  by the Phase A audio metrics instead of parameter error.

## Order and dependencies

A → B → C first: about a week, and it fixes what users hear first (wrong loudness, moving tone).
D before pushing loudness hard. E and F are independent. G depends on F. H is independent.

Not planned: multiband dynamics, linear-phase EQ, oversampled processing, certified BS.1770
metering. Each is a larger project than anything above.
