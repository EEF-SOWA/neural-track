# Paired unmastered-mix / mastered audio datasets for training a mastering MLP

Target model: small MLP in a VST. Input = analyzer features (bands, loudness, crest, stereo correlation). Output = input gain, 3-band EQ, glue-comp amount, width, output trim. Research date: 2026-11-11.

## Which public datasets give paired (pre, post) audio, and what are their sizes, labels and download methods?

### Takeaway
No public dataset of *real* unmastered mixes paired with their *real* professional masters was found. The closest released corpus is SonicMaster (AMAAI Lab, 2025/ICML 2026): ~25k clean Jamendo clips, each paired with 7 synthetically degraded versions (EQ, dynamics, reverb, amplitude, stereo), with effect parameters stored as metadata. Every other candidate is either multitrack/mix-only data used to *synthesize* pairs, a single-processor dataset, or unreleased.

### Cited Findings

**SonicMaster dataset (amaai-lab/SonicMasterDataset)**
- HF dataset: 175k rows, 506 GB, columns `id`, `input_flac` (degraded, 30 s), `input_sr`, `gt_flac` (original, 30 s), `gt_sr`, `meta`; FLAC in Parquet; 44.1 kHz in preview rows; no login/gating shown; license tag cc-by-2.0; no explicit commercial-use statement — [HF dataset page](https://huggingface.co/datasets/amaai-lab/SonicMasterDataset)
- `meta` contains track info (genres, Jamendo `source_id`), Audiobox-style quality scores, and degradation info: `degradations`, `degradations_specifics`, `degradation_tracking`, `Dynamics`, `Reverb`, `Amplitude`, `Stereo`, `hidden_clipping`, plus text `prompt`/`alt_prompt` — [HF dataset page](https://huggingface.co/datasets/amaai-lab/SonicMasterDataset)
- Paper: ~580K Jamendo recordings filtered to ~25K 30-s segments (2,500 per genre group, Audiobox Aesthetics 6.5–8); 7 degraded versions per clip (4 single, 2 double, 1 triple degradation); ~175K pairs; 7K-sample test set with 1K clean references; 19 degradation functions in 5 groups — EQ (shelving, band-pass, X-band), dynamics (compression, punch), reverb, amplitude (clipping, volume), stereo (mono-summing); "all random effect parameters are stored as metadata" to support parameter prediction; no license filter on Jamendo tracks mentioned — [arXiv 2508.03448 (HTML)](https://arxiv.org/html/2508.03448)
- GitHub repo: code Apache-2.0; describes data as "25k paired clean and degraded music segments totaling 208 hours"; no dataset license or commercial-use statement — [GitHub AMAAI-Lab/SonicMaster](https://github.com/AMAAI-Lab/SonicMaster)
- Size figures differ by source: 175k pairs (HF/paper) vs 168k clean–degraded pairs reported by a July 2026 downstream paper — [arXiv 2607.12872](https://arxiv.org/html/2607.12872); earlier v1 preprint text differs from later versions — [arXiv 2508.03448v1](https://arxiv.org/pdf/2508.03448v1)
- Listed as ICML 2026 poster — [ICML 2026](https://icml.cc/virtual/2026/poster/63870)

**Solid State Bus-Comp (formerly Diff-SSL-G-Comp), DAFx 2025**
- 175 unmastered songs manually selected from the Cambridge Multitrack Library, processed through a hardware SSL 500 G-Bus compressor at 220 parameter combinations, ~2,528 hours — [arXiv 2504.04589](https://arxiv.org/html/2504.04589v1); [DAFx25 paper](https://dafx25.dii.univpm.it/wp-content/uploads/2025/09/DAFx25_paper_13.pdf)
- HF dataset is gated (must agree to share contact info); CC-BY-NC, and users must also follow Cambridge-MT terms — [HF amphion/SolidStateBusComp](https://huggingface.co/datasets/amphion/SolidStateBusComp)

**MUSDB18-HQ (used as mix source for synthetic mastering pairs)**
- 150 full songs (100 train / 50 test), 22.7 GB zip, direct download on Zenodo, license "Other (Non-Commercial)", "provided for educational purposes only" — [Zenodo 3338373](https://zenodo.org/records/3338373)

**MoisesDB**
- 240 tracks, ~14 h 24 min, stereo stems + mixes; mixes are unmastered (~-15 LUFS, higher dynamic range than commercial releases) — [EmergentMind summary](https://www.emergentmind.com/topics/moisesdb-dataset); [arXiv 2307.15913](https://arxiv.org/pdf/2307.15913)
- Non-commercial research only; press release says CC BY-NC-SA 4.0, GitHub lists NC-RCL (Non-Commercial Research Community License) — [Music.ai blog](https://music.ai/blog/news/introducing-moisesdb-the-ultimate-multitrack-dataset-for-source-separation-beyond-4-stems); [GitHub moises-db](https://github.com/moises-ai/moises-db)

**ITO-Master (Sony AI, ISMIR 2025) — method, not a dataset**
- Trains on MoisesDB, validates on MUSDB18; "these mixtures are not fully mastered", so random Fx manipulation creates synthetic mastered samples; evaluates on 200 random MTG-Jamendo songs; open-source repo + HF demo — [arXiv 2506.16889](https://arxiv.org/pdf/2506.16889); [HF Space demo](https://jhtonykoo-ito-master.hf.space)

**Diff-MST (ISMIR 2024) — method, not a dataset**
- Trained on MedleyDB multitracks and Cambridge.mt multitracks; ethics statement: MedleyDB is CC-BY-NC-SA, Cambridge.mt permits educational and non-commercial research usage; code is CC-BY-NC-SA 4.0 — [arXiv 2407.08889](https://arxiv.org/pdf/2407.08889)

**MixAssist / MixParams (COLM 2025) — mixing, not mastering**
- Audio-language dataset from 7 collaborative mixing sessions with 12 producers; MixParams = parameter settings from DAW sessions, built on The Mix Evaluation Dataset songs; code and dataset stated as available — [arXiv 2507.06329](https://arxiv.org/abs/2507.06329)

**The Mix Evaluation Dataset (De Man & Reiss, DAFx 2017)**
- Multiple mixes of the same multitracks gathered in realistic settings, with perceptual ratings — [DAFx archive](https://dafx.de/paper-archive/details/UnYR1t0GX1zguWmAtrpMFg)

**RoEx / MixCheck Studio (AES 157, 2024) — statistics, no audio pairs**
- Zenodo record: single `dataset.csv` (24.8 MB), CC BY 4.0, covers mixes and masters (loudness, mono compatibility, clipping/phase, compression, tonal profile, 30 genres); no audio files listed — [Zenodo 13683186](https://zenodo.org/records/13683186)
- 218,109 entries: 67,838 mixes, 150,217 masters (unpaired); 79% of masters louder than -14 LUFS; 31% of mixes / 57% of masters show clipping — [Moonlight review](https://www.themoonlight.io/review/exploring-trends-in-audio-mixes-and-masters-insights-from-a-dataset-analysis); [arXiv 2412.03373](https://arxiv.org/pdf/2412.03373)

### Inferences
- **Best direct fit:** SonicMaster's EQ/dynamics/amplitude/stereo-degradation rows map to the plugin's heads (inverse of the degradation = target correction): EQ → 3-band EQ, volume → input gain/trim, compression → glue (inverse direction is weaker: degradation adds/removes dynamics), mono-summing → width. Reverb and clipping rows should be dropped because the plugin chain cannot undo them. Whether numeric parameters are in `meta` is unverified (see Gaps); if not, fit the plugin chain to each (input, gt) pair or use feature deltas.
- Caveat on SonicMaster as "mastering" data: the targets are already-mastered Jamendo releases and the inputs are artificially degraded masters, not real pre-master mixes, so the input distribution differs from real unmastered mixes (e.g. loudness/crest).
- **Bus-Comp** gives real hardware-compressor (pre, post, params) triplets on real unmastered mixes — useful for the glue-comp head only.
- MUSDB18-HQ, MoisesDB, MedleyDB, Cambridge-MT are sources of *real unmastered-ish mixes*; pairs must be synthesized (random chain), as ITO-Master and Diff-MST do.
- RoEx CSV is useful only as priors on feature distributions of amateur mixes vs masters (e.g. realistic loudness/crest ranges for synthetic input sampling).

### Gaps
- Could not inspect a SonicMaster `meta` row (HF datasets-server returned HTTP 502), so it is unconfirmed whether `degradations_specifics` stores numeric EQ gains/freqs, compressor threshold/ratio, volume dB, or stereo amount. Paper only names "gain, absorption" explicitly.
- Cambridge-MT terms page returned HTTP 403; its license is known here only via the Diff-MST ethics statement and the Bus-Comp HF page.
- AI Mastering Detector (ISMIR 2025 LBD): 135 human-mastered vs Ozone-mastered pairs (553 min 20 s); no release, link or license found, and unmastered mixes not mentioned — [ISMIR 2025 LBD 465](https://ismir2025program.ismir.net/lbd_465.html)
- `hilarl/siren-master` model card claims training on a large raw/mastered pair dataset, but no dataset is linked — [HF siren-master](https://huggingface.co/hilarl/siren-master)
- StemFX (arXiv 2607.15634): pseudo-stems from ~105K songs + MultiAFx (85 effects); no dataset release stated — [arXiv 2607.15634](https://arxiv.org/abs/2607.15634)
- MixAssist/MixParams license and Mix Evaluation Dataset download/license not verified.
- Koo et al. "Music Mixing Style Transfer" (FxNorm, ICASSP 2023) and "End-to-end Music Remastering" (arXiv 2202.08520) not checked for data release; no evidence of a released paired dataset found. No "MasterNet", LANDR- or eMastered-derived public pair dataset found in searches.
- ITO-Master and Diff-MST repo licenses for reuse of their synthetic-chain code not checked (Diff-MST code is CC-BY-NC-SA per paper).

## Which datasets allow commercial use (license)?

### Takeaway
None of the real-audio sources found is cleanly usable commercially. SonicMaster carries a CC-BY-2.0 tag on HF, but its audio comes from Jamendo without a stated license filter, so commercial use is unverified. Everything else is explicitly non-commercial, except the RoEx CSV (CC BY 4.0), which has no audio.

### Cited Findings
- SonicMaster: HF license tag cc-by-2.0, no commercial-use statement — [HF dataset page](https://huggingface.co/datasets/amaai-lab/SonicMasterDataset); paper names no license filter on the ~580K Jamendo recordings — [arXiv 2508.03448](https://arxiv.org/html/2508.03448); GitHub states no dataset license — [GitHub](https://github.com/AMAAI-Lab/SonicMaster)
- MUSDB18-HQ: "Other (Non-Commercial)", educational purposes only — [Zenodo 3338373](https://zenodo.org/records/3338373)
- MoisesDB: non-commercial research only (CC BY-NC-SA 4.0 vs NC-RCL conflict) — [Music.ai](https://music.ai/blog/news/introducing-moisesdb-the-ultimate-multitrack-dataset-for-source-separation-beyond-4-stems); [GitHub](https://github.com/moises-ai/moises-db)
- MedleyDB: CC-BY-NC-SA; Cambridge.mt: educational and non-commercial research — [Diff-MST paper](https://arxiv.org/pdf/2407.08889)
- Solid State Bus-Comp: CC-BY-NC, gated, plus Cambridge-MT terms — [HF amphion/SolidStateBusComp](https://huggingface.co/datasets/amphion/SolidStateBusComp)
- RoEx MixCheck CSV: CC BY 4.0 (commercial OK), no audio — [Zenodo 13683186](https://zenodo.org/records/13683186)

### Inferences
- Jamendo tracks each carry their own Creative Commons license, many of them NC/ND; a dataset-level CC-BY tag likely does not override the per-track terms. Before commercial training on SonicMaster, filter by each `source_id`'s Jamendo license (CC-BY / CC-BY-SA / CC0 only). (Per-track Jamendo licensing is general knowledge, not verified in a source here.)
- Practical route for a commercial plugin: synthesize pairs by applying a random chain that **exactly mirrors the plugin's parameters** (gain, 3-band EQ, glue comp, width, trim — plus inverse/degradation sampling) to commercially licensed audio (CC-BY/CC0-filtered Jamendo or FMA tracks, or audio the user owns/licenses). This yields exact parameter labels, which none of the public datasets give for this specific chain. Use SonicMaster/MUSDB/MoisesDB only for non-commercial evaluation/research.
- Note that Diff-MST's "Apache 2.0" refers to MTG-Jamendo code/metadata, not the audio — do not read it as an audio license.

### Gaps
- Per-track license breakdown of SonicMaster's 25k Jamendo source clips unknown (would need the Jamendo API on `source_id`).
- No public statement found from AMAAI Lab on commercial use of the SonicMaster dataset.
