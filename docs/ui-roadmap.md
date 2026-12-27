# UI/UX roadmap (Ozone reference)

As of 2026-11-11, `src/editor.rs` has the Ozone-style layout: a header with the signal flow,
an EQ curve (applied vs AI), the assistant strip, four module cards and an I/O rail. Everything
below builds on it. Phases are ordered by value per effort. Each phase ships on its own.

## Phase 0: confirm the current layout (0.5 day)

- Closed 2026-11-11 without a screen. `screencapture` only returned black frames, so the editor is
  now rendered headlessly: `layout_fits_the_window` runs the real frame code in egui and asserts
  the content fits the window. This found a real bug: the rail stacked left to right and ran
  about 150 px past the right edge. It is fixed.
- To look at the layout, a throwaway software rasteriser (tessellate the egui output, draw the
  triangles, write a PNG) was used. It is not in the repo. The result is approximate; the fit test
  is the hard check.

## Phase 1: assistant UX (1–2 days, GUI only)

Ozone's core loop is: listen → suggest → user adjusts. Here, inference runs continuously, so
the suggestion keeps moving.

- **Apply button**: write the current AI settings into the manual params through `ParamSetter`
  (begin/set/end for each param), then set AI strength to 0. The user then fine-tunes a fixed
  starting point. This is GUI-only and uses the existing `Telemetry::ai_*`.
- **Per-band delta labels** on the EQ curve: the AI minus manual dB at 100 Hz, 1 kHz and 10 kHz.
- Done when the output after Apply equals AI strength 100 % at the moment of the click. If strength
  was below 100 %, the sound jumps to the full suggestion; a blended value is the alternative.
- Not a Phase 1 requirement: one undo step per Apply. nih-plug has no grouped-undo API, so most
  hosts record each parameter change separately (about 8 steps).

## Phase 2: spectrum analyzer (built 2026-11-11, not yet seen on screen)

This was the biggest visual gap against Ozone.

- Audio thread: appends the post-chain mono sum to a ring of 4096 `AtomicF32` in `Telemetry`
  (position published per sample). No FFT on the audio thread.
- GUI thread, once per frame (nih_plug_egui repaints every frame, so there is no 30 fps throttle):
  2048-point Hann FFT, 1/6-octave power averaging on a 128-point log grid, instant attack with a
  30 dB/s fall. Drawn behind the EQ curve on a fixed -90..-10 dBFS scale. The FFT is a small
  radix-2 in `src/spectrum.rs`, so there is no new dependency.
- Built 2026-11-18: the pre-chain spectrum — a second ring in `Telemetry` (`scope_in_*`), pushed
  from the input samples, read by a second `Spectrum` (`update_input`) and drawn as a dim line
  behind the processed trace, so the chain's effect on the spectrum is visible at a glance.
- Tested: ring order and wrap-around, a bin-centred unit sine reads 0 dBFS with the exact Hann
  lobe shape, the peak lands within 1/6 octave of sines from 100 Hz to 15 kHz, and the fall rate.
  Levels of pure tones are not asserted: averaging lowers them towards the treble by design.
- Not verified: how it looks. The dummy backend feeds silence, so the standalone shows only the
  floor; check with real input (the standalone on an audio device, or a DAW).
- The audio-thread code is allocation-free by inspection only: `assert_process_allocs` is active
  only with debug assertions, and the debug standalone panics in baseview.
- CPU: the existing UI already uses about 17 % of one core (release, dummy backend, window
  visible) because it repaints every frame. The spectrum moved that by about +0.3 points, within
  noise. The old "under 5 %" target was never met by the baseline.

## Phase 3: loudness and gain-matched A/B (2–3 days, DSP + GUI)

Built 2026-11-11, seen only in the headless render.

- Short-term meter: `LoudnessMeter` in `dsp/src/analysis.rs` (same K-weighting and channel
  averaging as the `Analyzer`, ungated, about 3 s). `Analyzer::snapshot().loudness_db` was not
  used: it is integrated and gated over up to 51 s, so it lags and saturates at -40..0.
- `GainMatch` (`dsp/src/gain_match.rs`) measures the dry input and the processed signal before
  any trim or bypass mix and attenuates whichever is louder. It never boosts, so the ceiling
  holds; the price is that bypass is not a pure wire while it is on. The last trim is held through
  silence. Gains snap back to exactly 1.0 when it is turned off.
- New param `gain_match` (id is now final). The editor window grew to 900x700 and the persisted
  editor state key became `editor-state-v2`, so sessions saved with v1 reopen at the default size.
- The 30 s history is a ring in `Telemetry` written by the audio thread (150 points, one per
  analysis interval), so it keeps filling while the editor is closed. It sits under the module
  cards instead of in the rail, where it would be 128 px wide.
- Tested: on seeded pink noise the matched dry and processed signals end within 0.5 LU in both
  directions (processing +6 dB and -8 dB), the matched peak stays under the ceiling, the gains
  return to exactly 1.0, the trim is held through 40 s of silence, and the new meter agrees with
  the analyzer within 0.3 dB on steady tones.
- Not verified: how it sounds and how the readouts look with real audio.

## Phase 4: interaction polish (built 2026-11-11)

- EQ nodes: three draggable handles on the curve (60 Hz, 900 Hz, 8 kHz) set the manual low/mid/high
  gain; double-click resets. One host gesture per drag. Tested by simulating pointer input.
- Per-module bypass: four new params (`bypass_eq`, `bypass_dyn`, `bypass_img`, `bypass_max`, IDs now
  final) neutralise a module's controls, including the AI's suggestion for them. Done in the
  plugin, not the DSP: the chain's smoothing makes the switch click-free and an all-bypassed
  plugin is a wire.
- Hover tooltips on the four module titles.
- Skipped: rotary knobs. `ParamSlider` already resets on double-click and fine-tunes with shift,
  so a knob would only change the look.

## Analyzer restyle and vectorscope (built 2026-11-12, Flux Pure Analyzer reference)

- Look: near-black panes, thin grid, monospace readouts, green/yellow/red LED-segment level
  meters (yellow above -6 dBFS, red above -1 dBFS) with a dB scale, square corners.
- Spectrum: dBFS axis on the left, more frequency labels, and a peak-hold trace that falls at
  6 dB/s (the live trace falls at 30 dB/s). It now analyses the mid signal, (L+R)/2, as before.
- Vectorscope beside the spectrum: the newest 1024 output samples as dots (mid up, side
  sideways, L/R on the diagonals), newest brightest; automatic display gain (drops at once,
  rises 12 dB/s, at most +30 dB, shown as AGC); phase-correlation bar of the **output**
  (smoothed 300 ms, held through silence) in green/yellow/red.
- The IMAGER card no longer shows a correlation bar: it read the analyzer's **input**
  correlation, which would disagree with the vectorscope.
- The telemetry ring now holds L and R (`scope_push(l, r)`), filled only while the editor is open.
- Tested: ring order for both channels, peak-hold fall rate, scope orientation, correlation of
  mono (+1), inverted (-1) and silence (held), the display-gain behaviour, and that the layout
  fits 900x700. Seen only in the headless render, not with real audio.

## Higher-quality spectrum and meters (built 2026-11-12)

- Spectrum: 4096-point FFT (12 Hz bins, was 23 Hz) on a 256-point grid (was 128); the ring
  holds 8192 stereo samples. Fill shaded by height, a faint wide stroke under the trace, and a
  log grid at every 1-2-3..9 step. This replaces the 2048-point figures in Phase 2.
- Meters: `src/meters.rs` smooths the block peaks per GUI frame (instant rise, 24 dB/s fall),
  with a peak-hold marker (1.5 s, then 12 dB/s) whose value is the readout. Bars are 1.5 dB
  segments coloured green → yellow from -12 dBFS → red from -3 dBFS (this replaces the hard
  -6 / -1 steps above); the top lit segment lights partially, unlit ones stay faintly visible.
  GR uses 0.5 dB segments and recovers at 12 dB/s on screen.
- Tested: the meter ballistics and the layout fit. Seen only in the headless render.

## Smoother motion (built 2026-11-12)

- Spectrum: four [1 2 1]/4 passes along the frequency grid and a 40 ms rise (was instant), so
  single noisy frames no longer flicker. The fall rates are unchanged. Narrow peaks read a
  little lower and wider than before.
- Vectorscope: 2048 samples (43 ms) with a soft halo, fading with the square of age, so the
  trace glows out across frames; the display gain now drops with a 50 ms time constant instead
  of at once.
- Meters: continuous colour-graded bars (no segments) that rise with a 30 ms time constant; the
  hold marker and the readout still take the true peak at once. GR rises the same way.
- Tested: updated ballistics and gain tests; layout fit. Seen only in the headless render, as a
  still frame, so the motion itself is unseen.

## Reference match (built 2026-11-18, ten-band target)

- Drag a WAV onto the editor to measure its ten-band tone curve (first 60 s, same `ToneMeter` the
  audio thread runs) and load it as the target.
- Header: `REF` pill toggles `ref_match` (**on by default** — with nothing loaded it matches the
  built-in master curve, so the assistant works out of the box); the target shows as a ten-bar
  sparkline with the curve and file name on hover; `×` clears it. A failed load shows `REF ERR`
  with the reason on hover.
- The live ten-band input curve is drawn as a bright line over the dim target bars, so the
  distance to the target is visible while the track plays. The curve reaches the GUI through
  `Telemetry::tone`, one atomic per band, updated every analysis step.
- The fitted gains (±3 dB per band) drive the ten peaking bells in the chain while REF is on,
  gated on the assistant rather than on strength. The EQ panel draws the correction as a dashed
  amber curve over the applied total; the LOW/MID/HIGH chips show the fitted correction at
  125 Hz / 1 kHz / 8 kHz, and the EQ knobs lost their AI halos because the model no longer
  predicts them. APPLY AI bakes only glue/width/gain staging — there is nothing to bake into
  three knobs.
- The reference is saved with the session (curve and file name) and restored when the project is
  reopened.
- Limits: no file dialog, drag-and-drop only; 60 s cap. The reader accepts
  PCM/float/WAVE_FORMAT_EXTENSIBLE and mono or stereo.

## Polish pass (2026-12-27)

- `src/editor_snapshot.rs` draws the real editor offscreen and rasterises it, replacing the
  throwaway rasteriser from Phase 0. It checks 18 states at 1x and 2x for cut-off, overlapping,
  small or missing text, and the click targets for size and overlap.
- Found and fixed: missing glyphs in the EQ legend, knob values wrapping onto a second line,
  percentages without a unit, slider handles over their own value, 15-19 px click targets, and
  DELIVERY buttons that had been drawn disabled and ignored clicks.
- One accent: cyan for the user's controls, amber for the assistant and the target. Cards share one
  neutral material, module widths follow the knob count, the analyzer is taller, and a bypassed
  module is dimmed and struck through in the header. Tab and the arrow keys work on every knob.

Self-scored on the headless render, not on a real screen:

| Item | Before | After | Reason | Next fix |
|---|---|---|---|---|
| Hierarchy | 3 | 4 | The analyzer leads; the rail still carries seven equal readouts | Make one loudness readout dominant |
| Legibility | 2 | 4 | Everything is 10.5 px or more and on one line | Shorten the footnotes |
| Consistency | 2 | 4 | Type and card spacing come from tokens; some meter offsets are literals | Move those to tokens |
| Material and detail | 3 | 4 | One card material and light; knobs are flat | Bevel the knob caps |
| State feedback | 3 | 4 | Hover, press, focus, bypass, clip and hold are visible | Show host automation |
| Identity | 3 | 4 | AI markers on the knobs and the target curve | Give the assistant its own visual |

## Phase 5: state, presets and release (2–3 days)

- Built 2026-11-18: **DELIVERY** panel in the rail with three factory presets — STREAM (-14 LUFS,
  -1.0 dBTP, glue 35 %, width 1.00x), CLUB (-9 LUFS, -0.3 dBTP, glue 60 %, width 1.15x) and
  GENTLE (-16 LUFS, -1.5 dBTP, glue 10 %, width 1.00x). Each sets the loudness target, the
  ceiling, `ai_strength`, `glue` and `width` through the parameter setter, so the host sees the
  change and can undo or automate it. The presets deliberately leave input/EQ/output alone: the
  model and the level loop own those. Defined in code, not JSON — a factory set does not need a
  file, and code keeps it under version control. Button hover shows the exact values.
- The editor window grew to 900x760 and the persisted key became `editor-state-v3`, so sessions
  saved at 900x700 reopen at the default size instead of clipping the new panel.
- Not built: user presets (the host's preset system already saves the full state), and the param
  versioning check.
- `cargo xtask bundle neural_track --release`, then rerun clap-validator and compare with the
  baseline in the README (30 passed, 4 failed, 10 skipped).
- Test inside a real DAW (Reaper or Logic) with automation, resizing and reopening the editor.

## Out of scope for now

- AU (needs clap-wrapper or a JUCE shell, see README).
- Real trained weights. That is the model-quality track (`docs/real-data.md`), separate from the UI.
- Multiband dynamics, a stereo imager per band, Ozone's module reordering. Each needs new DSP stages.

## Risks

- The debug standalone panics in baseview (`macos/view.rs:248`). Release builds work. Test
  the GUI in release builds or in a DAW until the nih-plug rev is updated.
- Every new param changes the plugin state. Add params once, in Phase 3/4, then freeze the IDs.
