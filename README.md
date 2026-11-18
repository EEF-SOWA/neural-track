# Neural Master

An AI-assisted mastering effect built with [nih-plug](https://github.com/robbert-vdh/nih-plug).
Ships as **VST3**, **CLAP** and a **standalone app** for macOS, with an egui editor.

The "AI" is a small MLP compiled into the plugin binary. Every 200 ms the plugin measures the
input signal, runs inference **on the audio thread** and blends the seven predicted settings into
the mastering chain. There is no model runtime, no cloud call, no allocation and no network
dependency.

> **Provenance:** the shipped weights are distilled from a deterministic, hand-written reference
> mastering policy over synthetic mix measurements — **not** trained on human-mastered audio or
> paired mix/master files. The policy's loudness-gain and output-trim constants are calibrated
> against the marginal statistics of the **MixCheck Studio dataset** (RoEx/QMUL, AES 157th,
> 150,271 masters / 67,838 mixes; see `data/README.md` and `docs/datasets.md`). Treat this as a
> working RT-safe architecture with a marginal-calibrated decision model, not as a replacement
> for a professionally trained mastering engine. See [`docs/model-report.md`](docs/model-report.md).

## Signal flow

```
input (stereo) ─┬─> Analyzer ──> 11 features ─> MLP (11-24-24-4) ─> glue · width · gain ─┐
                │    └─> ToneMeter ─> 10 bands ─> fit to tone target ─> 10 band gains ────┤
                │                                                                        │
                └─> in gain ─> 3-band trim ─> 10-band curve ─> glue comp ─> width ─> out gain ─> true-peak limiter
                      ▲ (manual)                                     ▲                       │
                      └───── AI strength × (AI settings vs manual) ──┴───────────────────────┘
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
arrives; the hard clamp is only a backstop). Every path, including the unity wire and bypass, is
delayed by the same 96 samples, and the plugin reports that latency via `set_latency_samples`.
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
cargo run --release -p neural-master-train -- render [--target -14] [mix.wav ...]   # offline render + loudness/peak metrics
cargo run --release -p neural-master-train -- synth mix.wav degraded.wav --group song-a  # inverse-chain pair + label row
cargo run --release -p neural-master-train -- compare ours.wav reference.wav  # LUFS/peak/band side by side
cargo run --release -p neural-master-train -- compare-set in/ out/ --out report.csv  # same, one row per pair
cargo run --release -p neural-master-train -- stats labels.csv    # rows, songs, split and leakage
cargo run --release -p neural-master-train -- tone-target data/sonicmaster  # median master curve
cargo run --release -p neural-master-train -- tone-match in/ --ref out/     # tone fit, band error before/after
cargo run --release -p neural-master-train -- profile 10   # per-stage cost, ns/sample
cargo run --release -p neural-master-train   # rewrites dsp/src/weights.rs + docs/model-report.md
cargo test -p neural_master_dsp              # parity test: model vs teacher
```

Swap in weights trained on real mastered material by keeping the same six constant names
(`W1/B1/W2/B2/W3/B3`) and dimensions. No plugin code changes are required.

## Parameters

| ID | Control | Range | Default |
|---|---|---|---|
| `input` | Input gain | -24..+24 dB | 0 |
| `low` / `mid` / `high` | Three-band EQ trim (low shelf 200 Hz, bell 900 Hz, high shelf 4 kHz) on top of the tone curve | -12..+12 dB | 0 |
| `glue` | Compressor amount | 0..100% | 0 |
| `width` | Mid/side width; above 1x the low side fades to mono and negative correlation backs off the widening | 0..2x | 1 |
| `output` | Output trim | -24..+24 dB | 0 |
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
decide — loudness target, ceiling, `ai_strength`, `glue` and `width`:

| Preset | Target | Ceiling | Glue | Width |
|---|---|---|---|---|
| STREAM | -14 LUFS | -1.0 dBTP | 35% | 1.00x |
| CLUB | -9 LUFS | -0.3 dBTP | 60% | 1.15x |
| GENTLE | -16 LUFS | -1.5 dBTP | 10% | 1.00x |

They go through the parameter setter, so the host sees the change and can undo or automate it.
Input gain, EQ and output trim are left alone: the model and the level loop own those.

With AI off and every control at its default the chain is a bit-exact wire, delayed by the
96-sample lookahead (gain match is off by default). Enabling AI (the default) or moving any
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

## Build and test

Requires macOS and a stable Rust toolchain (tested with rustc 1.99.1).

```bash
cargo test --workspace
cargo clippy --workspace --all-targets
cargo xtask bundle neural_master --release
```

Bundles are written to `target/bundled/`:

- `Neural Master.vst3`
- `Neural Master.clap`
- `Neural Master.app`

Install manually:

```bash
rm -rf ~/Library/Audio/Plug-Ins/VST3/"Neural Master.vst3"
cp -R target/bundled/"Neural Master.vst3" ~/Library/Audio/Plug-Ins/VST3/
cp -R target/bundled/"Neural Master.clap" ~/Library/Audio/Plug-Ins/CLAP/
```

The `rm -rf` before copying matters: `cp -R src dest` nests bundles if `dest` already exists and
hosts then silently fail to scan. Bundles are ad-hoc signed and not notarised; Gatekeeper may
block them. A Developer ID signature and notarisation are required for distribution.

## Verification (2026-11-18)

| Check | Result |
|---|---|
| `cargo test --workspace` | 85 passed, 0 failed (50 DSP + 29 plugin/editor + 6 trainer) |
| `cargo clippy --workspace --all-targets` | clean, except an upstream `block v0.1.6` future-incompat notice |
| `clap-validator validate "Neural Master.clap"` | 44 tests: **30 passed, 4 failed, 10 skipped** — unchanged after the ten-band actuator, the 4-output model and REF defaulting on |
| Same validator on upstream `Crisp.clap` (same nih-plug rev) | 44 tests: **29 passed, 5 failed, 10 skipped** |
| Standalone `--backend dummy`, 5 s | no panic, no `assert_process_allocs` abort |

The 4 failures are `state-invalid-random` (SIGABRT inside state deserialisation on random bytes)
and the three `state-reproducibility-*` tests. **All four reproduce identically on nih-plug's own
`Crisp` plugin built from the same pinned rev**, so they are framework-level state handling issues,
not this plugin's DSP. All audio-process, denormal, varying-sample-rate, parameter-fuzz and
transport tests pass. `Crisp` additionally fails `process-varying-sample-rates`, which this plugin
passes.

The loudness feature uses **BS.1770-style K-weighting** (two-stage RBJ biquads, 400 ms blocks /
100 ms sub-blocks, absolute -70 LUFS and relative -10 LU gating). It is still a streaming
*feature estimate*, not an integrated EBU R128 / BS.1770 programme meter — momentary-loudness
gating only, no overall programme windowing.

## Layout

```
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
dsp/src/gain_match.rs   A/B loudness match (short-term meters on dry and processed signal)
tools/train/             offline Adam trainer, generates weights + report
docs/model-report.md     generated holdout accuracy report
xtask/                   nih-plug bundler
```

## Known limitations

- Stereo in/out only.
- No AU/AUv2: neither nih-plug nor nice-plug provides a native AU wrapper. An AU version needs
  `clap-wrapper` or a JUCE shell around the Rust DSP.
- The limiter detects inter-sample peaks with 4× oversampling, but that is a 4× approximation of a
  true infinite-resolution peak scan; overshoot above the ceiling is bounded, not zero, and no
  dBTP certification is implied.
- Plugin latency is a constant 96 samples (2 ms at 48 kHz) and is reported to the host; changing
  sample rate re-initialises the plugin, so the host re-reports the value.
- State restore has the four framework-level validator failures described above; verify preset
  recall in your DAW before relying on it.
- Model quality is bounded by the synthetic teacher. Real training data is the main upgrade path —
  see [`docs/real-data.md`](docs/real-data.md) for the `--data` CSV schema and the WAV feature
  extraction command.

## License

GPL-3.0-or-later. nih-plug's VST3 bindings (`vst3-sys`) are GPLv3, so distributed VST3 builds
must comply with GPLv3. The full text is in [`LICENSE`](LICENSE).
