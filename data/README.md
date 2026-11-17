# data/

Training-data workspace. Nothing in here is committed; sources are re-downloadable.

## MixCheck Studio mix/master metrics (`dataset.csv`)

- Source: Zenodo record `10.5281/zenodo.13683186` (RoEx Ltd + Queen Mary University of London,
  "Exploring Trends in Audio Mixes and Masters", AES 157th Convention, arXiv:2412.03373).
- File: `dataset.csv`, 24.8 MB, 218,109 rows (150,271 masters / 67,838 mixes), 18 columns.
- MD5: `69aa774f680ca00b1b5c0a4e4f043edd` (matches the Zenodo record page).
- Download: `curl -L -o dataset.csv "https://zenodo.org/records/13683186/files/dataset.csv?download=1"`
- Contains categorical/numeric metrics only — **no audio**.

### Measured marginals used to calibrate `features::reference_master()`

| Quantity | Masters (n=150,271) | Mixes (n=67,838) |
|---|---|---|
| Integrated LUFS, median (p10 / p90) | **-11.1** (-15.6 / -7.9) | -17.0 (-23.1 / -9.6) |
| Sample peak dBFS, median (p10 / p90) | **+0.2** (-2.0 / +1.3) | -1.7 (-7.7 / +1.0) |
| Peak−LUFS crest, median (p10 / p90) | 11.2 (8.5 / 14.6) | 14.3 (10.1 / 17.7) |

Mix→master deltas (marginal medians): **+5.9 dB loudness, −3.1 dB crest**.

Master-only categoricals: stereo BALANCED 43% / WIDE 39% / NARROW 16%; DRC OPTIMAL 51% /
MORE 33% / LESS 15%; tonal profile HIGH never occurs (bass LOW 26%, treble LOW 32%).

Master LUFS median by style spans **-9.7 (techno) … -14.1 (acoustic)** — this spread maps to
the user-facing `target_lufs` control (the model has no genre input); see `docs/datasets.md`.

### How these numbers were applied

- Loudness gain: slope 0.70 → 0.82, offset −1.0 → −0.5 dB (masters land on target; chain +
  glue density must cover the ~5.9 dB typical lift).
- Output trim: aims predicted peak at −0.6 dB with factor 0.7 (masters ride the sample-peak
  ceiling at ~0 dBFS; the lookahead limiter performs final gain riding).
- Band balance / glue / width: **unchanged** — the dataset's LOW/MEDIUM/HIGH tonal and DRC
  categories do not resolve to our numeric band ratios or 0–1 glue amount. Documented as a
  limitation.

## SonicMaster paired-audio subset (`sonicmaster/`, not committed)

- Source: Hugging Face `amaai-lab/SonicMasterDataset` (ICML 2026, arXiv:2508.03448).
- **License verified via the HF API on 2026-11-11: `cardData.license` = `cc-by-2.0`**
  (dataset not gated). Underlying audio originates from Jamendo — cite the SonicMaster paper
  and respect Jamendo terms when redistributing derivatives.
- 150 pairs (30 s, 44.1 kHz, degraded input + original master), fetched with
  `fetch_sonicmaster.py` via the HF datasets-server rows API, decoded to 16-bit stereo WAV
  with ffmpeg.
- Labels derived with `make_labels.py` → `neural-master-train fit` (coordinate descent against
  the runtime chain); 141 rows kept after dropping 11 with analyzer-floor-saturated loudness.
- Training outcome: holdout normalized MSE **0.332** vs 0.001 for the calibrated synthetic
  teacher — 141 pairs are far too few for a 1,063-parameter model. The shipped weights remain
  the teacher-calibrated ones; the experiment is preserved in `docs/model-report-realdata-141.md`
  and `docs/datasets.md`.
- 2026-11-17 rerun: the CSV grew to 936 rows over 143 songs (about 7 rows per song) and the
  EQ holdout MAE is still 2.3–2.7 dB (`realdata-report.md`). Rows from one song share the
  source audio, so the holdout must be split by song; `neural-master-train stats` reports
  leakage. The local CSV carries the `song` column for that reason.
- Notable data finding: fitted glue is 0 for most pairs — master reproduction on this material
  is dominated by level/EQ correction, not added compression. This contradicts the synthetic
  teacher's crest→glue curve and is a target for future recalibration at larger scale.
