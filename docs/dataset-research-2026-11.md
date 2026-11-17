# Dataset research: training and evaluating the mastering assistant (2026-11-11)

Six lanes ran: web, community, platforms, search, academic and codebase. Detailed web-lane notes
are in `research_notes/Mastering assistant training datasets/`.

## Answer

- **No public dataset pairs real unmastered mixes with their real masters under a licence
  that allows commercial use.** Every lane that looked came back empty. Existing "pairs" are
  synthetic, non-commercial, or not released.
- **Recommended route: make our own pairs with our own chain.**
  1. Start from audio we may use: our own masters, or CC BY / CC0 tracks.
  2. Push it through `MasteringChain` with random settings in the inverse direction (for example,
     tilt the EQ and drop the level).
  3. Train features → the settings that undo it.

  Labels come out in the plugin's own units, but they are exact only for the stages that
  re-applying the chain can undo: input gain, EQ, width and output. Glue and the limiter cannot
  be inverted this way. Labels made with today's one-pole EQ must be regenerated if Phase F
  replaces the filters.

  Likely contributors to the current 2–4 dB EQ error are the coarse `fit` (3 band ratios, 0.3 dB
  steps) and the roughly 22 unique songs behind the 141 rows. This is the codebase lane's reading
  of the code; no document states it. The parameter set of LP-Fx (gain, 3-band EQ, compressor,
  limiter, widener) can guide the sampling ranges.
- **Tonal-balance targets (Phase G):** AcousticBrainz (CC0, Bark/energy bands for millions of
  tracks) plus Discogs genres (CC0) is the only open, large, commercially usable source.
  The Pestana et al. curve (about -5 dB/oct, 100 Hz–4 kHz) is the published sanity check.
- **Loudness priors (Phase B):**
  - MixCheck (CC BY 4.0, already local) has a master median of -11.1 LUFS (measured locally),
    with 79 % of masters louder than -14.
  - iZotope's top-hit figures are -8.3 ±1 LUFS, LRA 3.7–6.8 LU.
  - Spotify plays back at -14 LUFS and asks for true peak below -1 dBTP.
- **Evaluation only:**
  - SonicMaster: per-track Jamendo licences, often NC.
  - musdb-XL: a limiter-only "master", and the audio is research-only.
  - The ISMIR 2025 Ozone-vs-human set: 135 pairs, release unclear.

## Details

### (1) Paired mix / master audio

| Dataset | Pairs and size | Licence | Fit | Sources |
|---|---|---|---|---|
| SonicMaster (amaai-lab) | 25k Jamendo clips × 7 synthetic degradations = 175k pairs, 30 s FLAC, about 506 GB, not gated. `meta.degradation_tracking` stores effect parameters (an EQ example has 11-band gains). | HF tag CC BY 2.0, **but** each track keeps its own Jamendo CC licence, often NC/ND (**conflicting**; treat as per track) | Restoration, not mastering. The compression ratios of 6–45 are not glue. Reverb and clipping rows do not match our chain. Good for evaluation and for EQ-inversion experiments. | [web][platforms][academic][community] https://huggingface.co/datasets/amaai-lab/SonicMasterDataset , arXiv 2508.03448 |
| musdb-XL / musdb-XL-train | MUSDB18-HQ through an Ozone 9 limiter. 9.4 GB test set; about 300k 4 s training segments, shipped as gain ratios plus limiter parameters. | Files CC BY 4.0; rebuilt audio inherits MUSDB18-HQ (research only) | Limiter and loudness stage only | [platforms][community][web] https://zenodo.org/records/12194067 , https://github.com/jeonchangbin49/De-limiter |
| HAIM (B1 split) | AI-mastered versions of human tracks, about 250 GB | CC BY-NC 4.0 | Non-commercial; evaluation only | [platforms] https://huggingface.co/datasets/mippia/HAIM |
| ITO-Master, Diff-MST | Recipes, not datasets: random FX chains on MoisesDB, MedleyDB and Cambridge-MT | Bases are NC or education-only | The method is useful; the data is not | [academic][platforms][web] arXiv 2506.16889, 2407.08889 |
| Martínez Ramírez 2021 | 138 real unmastered/mastered pairs (Mixing Secrets) | Not released | — | [academic] arXiv 2105.04752 (single-source) |
| ISMIR 2025 AI Mastering Detector | 135 human-mastered vs Ozone-mastered pairs, 553 min | Not stated | Possible evaluation set | [academic][community] https://ismir2025program.ismir.net/lbd_465.html |

### (2) Parameter labels

- **SolidStateBusComp:** 175 Cambridge-MT songs × 220 SSL bus-comp settings, about 2.5k h. Real
  glue-compressor labels. CC BY-NC 4.0, gated. Could model the glue stage only, non-commercially.
  [platforms][web] https://huggingface.co/datasets/amphion/SolidStateBusComp
- **LP-Fx / LLM2Fx-Tools (ICLR 2026):** 100.8k synthetic chains of gain, 3-band EQ, compressor,
  limiter and widener, almost our exact output set. Release and licence unverified.
  [web, single-source] arXiv 2512.01559
- **MixologyDB** (114 mixes, licence tag conflicts with the paper), **SocialFX** (no licence),
  **SAFE-DB** (host unreachable): weak labels for mixing, not mastering. [web][platforms]
- **None** of these give mastering-chain labels for real songs that may be used commercially.

### (3) Tonal-balance targets

- **AcousticBrainz:** CC0, about 29.5M submissions with Bark bands and energy bands, final dumps
  from 2022 still downloadable. Features are mono and replay-gain-normalised, so no width or
  absolute level. Pair it with Discogs genres (CC0); MusicBrainz genres are NC.
  [web, single-source] https://acousticbrainz.org/download
- **MixCheck:** a 4-band tonal profile, but the released CSV has only LOW/MEDIUM/HIGH categories
  per band, too coarse for a curve. [codebase: data/README.md][academic][platforms]
- **Pestana, Ma, Reiss (AES 135, 2013):** long-term average spectra of 772 commercial songs by
  decade and genre, about -5 dB/oct from 100 Hz to 4 kHz. Plots only; data not released.
  [academic][web] https://joshreiss.github.io/documents/2013/Pestana%20Ma%20Reiss%20-%20AES135.pdf
- **FMA:** metadata CC BY, audio licensed per track (filter out NC). **MTG-Jamendo:** research
  only. **Million Song Dataset, Spotify audio features:** not usable (NC, or ML training banned). [web]
- iZotope's Tonal Balance curves are proprietary. No numeric per-genre curve is published.
  [web][platforms][community]

### (4) Loudness and dynamics statistics

- **MixCheck (AES 157, 2024):** 218k analyses. Master median -11.1 LUFS and mix median -17.0,
  measured locally on the CSV (`data/README.md`). 79 % of masters are louder than -14 LUFS and
  91.6 % louder than -16; 57.5 % of masters clip. CC BY 4.0.
  [academic][community][platforms][codebase] https://zenodo.org/records/13683186
  - The papers describe the masters as clustering "near -14". That is their description, not a
    median; use the local -11.1.
- **RoEx blog (7M tracks):** the same 79 % / 92 % figures; electronic masters bass-heavy,
  folk/acoustic thin in the lows. Not released. [community]
  https://www.roexaudio.com/blog/what-roex-learned-from-7-million-tracks
- **iZotope Mastering Trends:** 54 top hits at -8.3 ±1 LUFS (range -11.1 to -6), LRA 3.7–6.8 LU,
  80 % peaking at ≥0 dBTP, side about 8.5 LU below mid. Summary figures only.
  [web][community] https://www.izotope.com/en/learn/mastering-trends
- **Deruty & Pachet (ISMIR 2015):** 7,200 tracks from 1967–2014 with LUFS, LRA and crest. Year
  predicts these better than genre. No data release found. [academic][web]
- **Spotify:** normalises to -14 LUFS; keep true peak under -1 dBTP, or under -2 dBTP when the
  master is louder than -14. [web, primary source]
  https://support.spotify.com/artists/article/loudness-normalization/

## For this codebase

| Need | Status | Where / what to add |
|---|---|---|
| Ingest labelled rows | exists | `tools/train` `--data`: 18- or 19-column CSV (optional `song` first), at least 16 rows (`real-data.md`) |
| Labels from audio pairs | exists, coarse | `fit` subcommand (`tools/train/src/main.rs` around line 535): 3 coordinate-descent sweeps, 0.3 dB smallest EQ step, a cost on 3 band ratios plus a pull toward the teacher, input features from the first 8 s only |
| Synthetic pairs from our own chain | **built 2026-11-18** | `synth <in.wav> <out.wav>`: random inverse gain/EQ/width, exact label row; glue 0 because it cannot be inverted |
| Holdout grouped by song, shuffled | **built 2026-11-18** | Optional leading `song` column; `stats` reports leaked rows. The local CSV is 936 rows / 143 songs / 0 leaked |
| Offline render and metrics | exists (new) | `render` subcommand, Phase A |
| Tonal-balance curves | **missing** | Phase G. AcousticBrainz bands → per-genre medians, offline script |
| WAV input | partial | PCM/float and WAVE_FORMAT_EXTENSIBLE; nothing is resampled |

## Lane status

| Lane | Status | Notes |
|---|---|---|
| web | partial | Broadest lane. Notes saved to `research_notes/` |
| community | partial | No relevant posts in the last 30 days; Reddit returned 403 |
| platforms | partial | SolidStateBusComp is gated (needs an HF login and an access request) |
| search | needs setup | Bright Data API key (`brightdata login` or `BRIGHTDATA_API_KEY`) |
| academic | partial | AES/JAES papers are paywalled |
| codebase | ok | Explained the cause of the 2–4 dB error |

## Not covered

- Whether SonicMaster's per-track licences allow commercial use: needs a filter over `source_id`.
- Whether LP-Fx is released, and under what licence.
- MoisesDB, MUSDB18-HQ and MedleyDB terms were not re-verified; they are recalled as NC/research.
- Loudness targets for Apple, YouTube, Tidal and Deezer were not verified.
- Unread: the SonicMaster HF discussions and rows API, the Cambridge-MT terms page (403),
  the AES TD1008 and JAES 2014 papers, and SAFE-DB.
