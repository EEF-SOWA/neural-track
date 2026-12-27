# Neural Track

[한국어](README.md) | **English**

**An on-device, AI-assisted mastering plugin for macOS and Windows, written in Rust.**

<p align="center"><img src="docs/neural-track-ui.png" width="860" alt="Neural Track editor: applied EQ over the live spectrum, goniometer, master assistant, four processing modules, mix check, track list and level meters"></p>

*Rendered by the plugin's own editor code with sample settings and levels.*

## Download

**[Get the latest release](https://github.com/EEF-SOWA/neural-track/releases/latest)**

- **macOS** (Apple silicon): `Neural-Track-macOS.zip` (Neural Track VST3, CLAP and standalone app; Neural Track Send VST3 and CLAP). Copy `.vst3` to `~/Library/Audio/Plug-Ins/VST3/`, `.clap` to `~/Library/Audio/Plug-Ins/CLAP/` and `.app` to `/Applications/`.
- **Windows x64**: `Neural-Track-Windows-x64.zip`. Copy `.vst3` to `C:\Program Files\Common Files\VST3\` and `.clap` to `C:\Program Files\Common Files\CLAP\`; the `.exe` runs without installing. Not yet tested in a Windows host.

The macOS builds are ad-hoc signed and not notarized, so macOS may block them at first. `INSTALL.txt` in the ZIP has the fix and all install paths.

Neural Track measures your mix, suggests glue, width and gain staging, fits its tone to a
reference master, and holds the result to a loudness target and a peak ceiling. Every suggestion
is visible, adjustable and can be written into the manual controls. Built with
[nice-plug](https://crates.io/crates/nice-plug) and egui.

- **Master assistant**: follows the music, or listens for 10 s and holds (`HOLD`). `APPLY AI`
  writes the suggestion into the knobs.
- **Tone target**: a fitted ten-band EQ towards a built-in curve or a mastered WAV you drop on the
  editor.
- **Mastering chain**: three-band EQ with draggable nodes, dynamic tone control, three-band and glue
  compression, stereo width, soft clipper and a lookahead limiter with inter-sample peak detection.
- **Metering**: input and output spectrum, goniometer, correlation, loudness, gain reduction and a
  mix check that names the problem worth fixing in the mix.
- **Gain-matched A/B**: compare with bypass at the same loudness.
- **Neural Track Send** (companion plugin): put it on individual tracks and Neural Track lists their
  levels and flags vocal masking and balance problems. It does not change the audio, and exposes
  two parameters: `Role` (`Other`, `Vocal`, `Drums`, `Bass`, `Music`) and `Send` (on/off, default
  on, to pause or resume publishing without removing the plugin).

## Formats & requirements

| | Neural Track | Neural Track Send |
|---|---|---|
| VST3 | yes | yes |
| CLAP | yes | yes |
| Standalone app | yes | no |
| AU / AAX | no | no |

- macOS and Windows x64. Tested on macOS 15.8 on Apple silicon only; Intel Macs, Windows and Linux are
  untested.
- Stereo in, stereo out. Latency is 120 samples (2.5 ms at 48 kHz), reported to the host.
- To build it from source, see [Build and install](#build-and-install).

## How it works

The "AI" is a small MLP compiled into the plugin binary. Every 200 ms the plugin measures the
input signal, runs inference **on the audio thread** and blends the four predicted settings into the
mastering chain. There is no model runtime, no cloud call, no allocation and no network
dependency.

> **Provenance:** the shipped weights are distilled from a deterministic, hand-written reference
> mastering policy over synthetic mix measurements — **not** trained on human-mastered audio or
> paired mix/master files. The policy's loudness-gain and output-trim constants are calibrated
> against the marginal statistics of the **MixCheck Studio dataset** (RoEx/QMUL, AES 157th,
> 150,271 masters / 67,838 mixes; see `data/README.md` and `docs/datasets.md`). Treat this as a
> working RT-safe architecture with a marginal-calibrated decision model, not as a replacement
> for a professionally trained mastering engine. See [`docs/model-report.md`](docs/model-report.md).

### Signal flow

```
input (stereo) ─┬─> Analyzer ──> 11 features ─> MLP (11-24-24-4) ─> glue · width · gain
                │    └─> ToneMeter ─> 10 bands ─> fit to tone target ─> 10 band gains
                │
                └─> in gain ─> 3-band trim ─> 10-band curve ─> dynamic tone ─> 3-band comp
                                ─> glue comp ─> width ─> out gain ─> soft clip ─> true-peak limiter

in gain, glue, width and out gain = manual setting ⟷ AI suggestion, crossfaded by AI strength
```

Analysis reads the **pre-master** signal, so the inference loop has no feedback. Manual
parameters and host automation stay authoritative: `AI Strength` is a crossfade between the
manual controls and the network's recommendation for glue, width and gain staging. Tone is
different: the ten-band curve is fitted from the measured input towards the tone target (REF)
and is gated on the assistant and REF, not on strength — it is a measurement, not a suggestion
to crossfade. The manual EQ knobs are a trim on top of it. The delivery ceiling is a user
parameter and is never predicted by the model.

The output stage is a **true-peak lookahead limiter**: peaks are detected on a 4× windowed-sinc
interpolated signal, and the audio is delayed 96 samples (2 ms at 48 kHz) while a gain envelope
computed from the leading signal pulls it under the ceiling (hold and two-stage release, then a
sliding minimum and a moving average over the lookahead, so the gain is down before the peak
arrives; the hard clamp is only a backstop). In front of it sits an optional **soft clipper**
(`clip`): only its residual is 4× oversampled, so below the knee it is an exact 24-sample delay.
Every path, including the unity wire and bypass, is delayed by the same 120 samples (96 lookahead
+ 24 clipper), and the plugin reports that latency via `set_latency_samples`.
While the assistant is on, the limiter runs even before the first suggestion.

## AI model

| Item | Value |
|---|---|
| Architecture | 11 → 24 → 24 → 4, tanh hidden layers, linear output |
| Parameters | 988 f32 (~3.9 KiB) |
| Cost | 936 multiply-adds, 5 inferences/second |
| Inputs | loudness, crest, low/mid/high energy ratios, dynamics, correlation, peak, transient density, centroid, target LUFS |
| Outputs | input gain, glue amount, stereo width, output trim — tone is the ten-band curve's job |
| Runtime | stack-only Rust, no BLAS / ONNX / allocation / network |

Features and settings are mapped to `[-1, 1]` using the ranges in
[`dsp/src/features.rs`](dsp/src/features.rs). The reference teacher and the feature distribution
live in the same crate, so training and inference cannot drift apart.

### Retrain / replace weights

```bash
cargo run --release -p neural-track-train -- render [--target -14] [mix.wav ...]   # offline render + loudness/peak metrics
cargo run --release -p neural-track-train -- synth mix.wav degraded.wav --group song-a  # inverse-chain pair + label row
cargo run --release -p neural-track-train -- compare ours.wav reference.wav  # LUFS/peak/band side by side
cargo run --release -p neural-track-train -- compare-set in/ out/ --out report.csv  # same, one row per pair
cargo run --release -p neural-track-train -- stats labels.csv    # rows, songs, split and leakage
cargo run --release -p neural-track-train -- tone-target data/sonicmaster  # median master curve
cargo run --release -p neural-track-train -- tone-match in/ --ref out/     # tone fit, band error before/after
cargo run --release -p neural-track-train -- profile 10   # per-stage cost, ns/sample
cargo run --release -p neural-track-train   # rewrites dsp/src/weights.rs + docs/model-report.md
cargo test -p neural_track_dsp              # parity test: model vs teacher
```

Swap in weights trained on real mastered material by keeping the same six constant names
(`W1/B1/W2/B2/W3/B3`) and dimensions. No plugin code changes are required.

## Parameters

| ID | Control | Range | Default |
|---|---|---|---|
| `input` | Input gain | -24..+24 dB | 0 |
| `low` / `mid` / `high` | Three-band EQ trim (low shelf 200 Hz, bell 900 Hz, high shelf 4 kHz) on top of the tone curve | -12..+12 dB | 0 |
| `low_freq` / `mid_freq` / `high_freq` | EQ corner and centre frequencies | 20..1000 / 40..16000 / 1000..20000 Hz | 200 / 900 / 4000 |
| `mid_q` | Mid bell Q | 0.2..6 | 0.7 |
| `dyn_tone` | Brief cuts at 2, 4 and 8 kHz when a moment is harsher than real masters get | 0..100% | 0 |
| `mb_amount` | Three-band compressor before the glue (150 Hz and 3 kHz splits) | 0..100% | 0 |
| `glue` | Glue compressor amount | 0..100% | 0 |
| `width` | Mid/side width; above 1x the low side fades to mono and negative correlation backs off the widening | 0..2x | 1 |
| `output` | Output trim | -24..+24 dB | 0 |
| `clip` | Soft clipper before the limiter; the assistant can add to it to reach the target | 0..100% | 0 |
| `ceiling` | True-peak limiter ceiling | -12..0 dBFS | -1 |
| `ai_assist` | Enable AI blending | on/off | on |
| `ai_strength` | Manual ↔ AI crossfade | 0..100% | 80 |
| `target_lufs` | Loudness target | -24..-8 | -14 |
| `ai_hold` | Learn 10 s of the loudest passage, then hold the AI suggestion | on/off | off |
| `bypass` | 10 ms crossfaded bypass | on/off | off |
| `gain_match` | A/B loudness match (see below) | on/off | off |
| `ref_match` | Match a ten-band tone target — a dropped reference master, or the built-in curve (see below) | on/off | on |
| `bypass_eq` / `bypass_dyn` / `bypass_img` / `bypass_max` | Per-module bypass: that module's controls and the AI suggestion for them become neutral (maximizer: output 0 dB, ceiling 0 dBFS) | on/off | off |

The **DELIVERY** panel in the rail has three factory presets that set only what the model does not
decide on its own: loudness target, ceiling, AI strength, glue, width, clip, multiband and dynamic tone.

| Preset | Target | Ceiling | AI strength | Glue | Width | Clip | Multiband | Dynamic tone |
|---|---|---|---|---|---|---|---|---|
| STREAM | -14 LUFS | -1.0 dB | 80% | 35% | 1.00x | 20% | 30% | 50% |
| CLUB | -9 LUFS | -0.3 dB | 85% | 60% | 1.15x | 60% | 50% | 50% |
| GENTLE | -16 LUFS | -1.5 dB | 50% | 10% | 1.00x | 0% | 10% | 30% |

They go through the parameter setter, so the host sees the change and can undo or automate it.
Input gain, EQ and output trim are left alone: the model and the level loop own those.

With AI off and every control at its default the chain is a bit-exact wire, delayed by the
120-sample latency (gain match is off by default). Enabling AI (the default) or moving any
control engages the processing — with REF on (the default), that includes the fitted tone curve,
which is why an enabled assistant is not a wire even at strength 0. Bypass uses a 10 ms crossfade.

### Gain match

With `gain_match` on, the dry input and the processed signal are measured with the same short-term
K-weighted meter (an ungated average over about 3 s, the same filters as the loudness feature),
and whichever is louder is attenuated to the other's level, so switching bypass compares tone and
not level. It only attenuates, because a boost after the limiter would break the ceiling. That
means **bypass is not a pure wire while gain match is on**: if the processed signal is quieter, the
bypassed signal is turned down. The last trim is held through silence so the level does not pump
between tracks. The editor shows the short-term levels, the active trim and a 30 s history.

## Tone target

The assistant aims the input at a ten-band tone target. A `ToneMeter` (ten octave band-passes)
runs on the same pre-master signal as the analyzer, and the difference between its curve and the
target is fitted onto **ten peaking filters** (one per octave band, Q √2) by ridge least squares,
limited to ±3 dB per band. The model does not predict tone at all: a curve measured from the
audio beats a network that only sees three band ratios, so the MLP covers only glue, width and
gain staging.

With no reference loaded the target is the built-in master curve — the median ten-band shape of
the 143 SonicMaster masters in `data/sonicmaster`. Drop a mastered WAV onto the editor to replace
it: the file is measured with the same meter (first 60 s), the header shows its curve, and `×`
clears it back to the default. While `ref_match` is on, the header draws the target as dim bars
with the live input curve as a bright line over them, so the gap is visible while the track plays.
The manual EQ knobs are a user trim on top of the fitted curve.

The reference is saved with the session (curve and file name) and restored on reopen. There is no
file dialog: drag and drop is the only loader. The actuator is ten octave peaking bells, so a
ten-band target is matched band for band.

Measured with `tone-match` (the EQ stage alone, no model, no limiter), fitting to a real master
of the same song cuts the band error to a third: mean |band error| **1.05 → 0.42 dB**, worst band
**4.19 → 2.21 dB** over the 11 pairs in `data/ozone` (the three-band fit it replaces managed only
1.05 → 0.53 and 4.19 → 2.71). Fitting an unmastered mix to the generic median curve remains weak
(**4.00 → 3.27 dB**): those mixes sit up to 18 dB away from a master's curve, every band clamps
at ±3 dB, and no mastering EQ should chase that. Raising the clamp to ±6 dB moved the two numbers
only to 3.13 and 0.41, so the clamp stays at ±3.

## Build and install

Requires macOS or Windows, and a stable Rust toolchain (tested with rustc 1.99.1).

```bash
cargo run --release -p xtask -- bundle neural_track --release
cargo run --release -p xtask -- bundle neural_track_send --release   # optional companion
```

Bundles are written to `target/bundled/`. To install Neural Track (and optionally Neural Track Send):

```bash
mkdir -p ~/Library/Audio/Plug-Ins/VST3 ~/Library/Audio/Plug-Ins/CLAP
rm -rf ~/Library/Audio/Plug-Ins/VST3/"Neural Track.vst3" ~/Library/Audio/Plug-Ins/CLAP/"Neural Track.clap"
cp -R target/bundled/"Neural Track.vst3" ~/Library/Audio/Plug-Ins/VST3/
cp -R target/bundled/"Neural Track.clap" ~/Library/Audio/Plug-Ins/CLAP/

# Optional companion track sender:
rm -rf ~/Library/Audio/Plug-Ins/VST3/"Neural Track Send.vst3" ~/Library/Audio/Plug-Ins/CLAP/"Neural Track Send.clap"
cp -R target/bundled/"Neural Track Send.vst3" ~/Library/Audio/Plug-Ins/VST3/
cp -R target/bundled/"Neural Track Send.clap" ~/Library/Audio/Plug-Ins/CLAP/
```

Remove the old bundle first, as above: `cp -R` onto an existing bundle nests the new one inside it,
and hosts then silently fail to scan. Bundles are ad-hoc signed and not notarised, so Gatekeeper may
block a copy that was downloaded or moved from another Mac.

## Test and validate

```bash
cargo test --workspace
cargo clippy --workspace --all-targets
pluginval --strictness-level 10 --validate target/bundled/"Neural Track.vst3"
pluginval --strictness-level 10 --validate target/bundled/"Neural Track Send.vst3"
clap-validator validate --only-failed target/bundled/"Neural Track.clap"
clap-validator validate --only-failed target/bundled/"Neural Track Send.clap"
```

The editor is tested without a window: the real UI code is drawn in 18 states at 1x and 2x, and the
tests fail on text that is cut off, overlapping, below 10.5 px or missing a glyph, and on click
targets under 32 px. To render the images:

```bash
NT_RENDER_DIR=/tmp/ui cargo test --release -p neural_track --lib render_ui -- --ignored
```

## Validation

Run on 2026-12-27, macOS 15.8.3, Apple silicon, rustc 1.99.1.

| Check | Neural Track | Neural Track Send |
|---|---|---|
| `cargo test --workspace` | 148 passed, 0 failed, 2 ignored (whole workspace) | same run |
| `cargo clippy --workspace --all-targets` | no warnings (whole workspace) | same run |
| pluginval 1.0.4, strictness 10, VST3 | pass | pass |
| clap-validator 0.4.1, CLAP | 34 passed, 0 failed, 10 skipped | 34 passed, 0 failed, 10 skipped |
| Loaded in a DAW | not tested | not tested |
| Listening test | not done | not done |

The loudness feature uses **BS.1770-style K-weighting** (two-stage RBJ biquads, 400 ms blocks /
100 ms sub-blocks, absolute -70 LUFS and relative -10 LU gating). It is still a streaming
*feature estimate*, not an integrated EBU R128 / BS.1770 programme meter — momentary-loudness
gating only, no overall programme windowing.

## Layout

```
src/editor_snapshot.rs   offscreen UI renderer, layout tests and the README image (tests only)
src/lib.rs               plugin wrapper, params, AI blending, exports
src/editor.rs            egui editor + telemetry readout
src/spectrum.rs          GUI-side output spectrum (radix-2 FFT, 1/6-octave display, peak hold)
src/meters.rs            GUI-side meter ballistics and peak hold
src/vectorscope.rs       GUI-side vectorscope data (auto gain, output phase correlation)
src/main.rs              standalone entry point
dsp/src/analysis.rs      streaming feature extraction (allocation-free)
dsp/src/features.rs      feature/settings ranges + reference teacher
dsp/src/model.rs         MLP inference + parity tests
dsp/src/weights.rs       generated weights (do not edit)
dsp/src/chain.rs         EQ, glue, width, true-peak lookahead limiter + DSP tests
dsp/src/gain_match.rs    A/B loudness match (short-term meters on dry and processed signal)
dsp/src/multiband.rs     three-band compressor
dsp/src/dyntone.rs       dynamic tone bands
dsp/src/clip.rs          soft clipper
dsp/src/tone.rs          ten-band tone meter, default target and fit
link/                    shared-memory table between Neural Track Send and Neural Track
track/                   Neural Track Send plugin
tools/train/             offline Adam trainer, generates weights + report
docs/model-report.md     generated holdout accuracy report
xtask/                   nice-plug bundler
```

## Known limitations

- Early version (0.1.0). It has not been tested in a DAW or in a listening test.
- Stereo in/out only.
- Reference masters load by drag and drop only (WAV, first 60 s); there is no file dialog.
- `TRACKS` lists Neural Track Send instances on the same Mac, whichever project they are in. Its
  hint thresholds are hand-picked, not fitted to multitrack data.
- No AU/AUv2: neither nih-plug nor nice-plug provides a native AU wrapper. An AU version needs
  `clap-wrapper` or a JUCE shell around the Rust DSP.
- The limiter detects inter-sample peaks with 4× oversampling, but that is a 4× approximation of a
  true infinite-resolution peak scan; overshoot above the ceiling is bounded, not zero, and no
  dBTP certification is implied.
- Plugin latency is a constant 120 samples (2.5 ms at 48 kHz) and is reported to the host; changing
  sample rate re-initialises the plugin, so the host re-reports the value.
- Verify preset recall in your DAW before relying on it; only `clap-validator` has checked state.
- Model quality is bounded by the synthetic teacher. Real training data is the main upgrade path —
  see [`docs/real-data.md`](docs/real-data.md) for the `--data` CSV schema and the WAV feature
  extraction command.

## Data and credits

No audio or dataset is included in this repository or in the plugin. Two public datasets shaped
constants that ship with it:

- **MixCheck Studio** (RoEx and Queen Mary University of London), "Exploring Trends in Audio Mixes
  and Masters", [arXiv:2412.03373](https://arxiv.org/abs/2412.03373),
  [Zenodo 13683186](https://doi.org/10.5281/zenodo.13683186): loudness and peak statistics used to
  calibrate the teacher policy.
- **SonicMaster dataset** (AMAAI Lab), [arXiv:2508.03448](https://arxiv.org/abs/2508.03448),
  [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/): the built-in tone curve and the
  mix-check and dynamic-tone thresholds are statistics of 143 of its masters.

See [`data/README.md`](data/README.md) for how each one was used.

## License

All crates and plugins in this repository (`neural_track`, `neural_track_send`, `neural_track_dsp`,
`neural_track_link`, `neural-track-train`, `xtask`) are free and open-source software released
under the **ISC License** — see [`LICENSE`](LICENSE) (Copyright (c) 2026 EON Audio).

Main dependencies:
nice-plug (ISC), egui (MIT or Apache-2.0) and the `vst3` bindings (MIT or Apache-2.0). The editor
embeds egui's default fonts, which include Ubuntu Light (Ubuntu Font Licence), Hack (MIT and
Bitstream Vera licences) and Noto Emoji (SIL OFL 1.1).
