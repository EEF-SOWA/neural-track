# Datasets with audio-processing parameter labels for mixing/mastering

Target model: small MLP in a VST mastering plugin. Input = analyzer features of a mix. Output = input gain dB, 3-band EQ (low/mid/high dB), glue-compression amount, stereo width, output trim.

Commercial-use answers below are split into (a) annotation/label license and (b) underlying audio license, because several permissive tags sit on top of source audio with separate terms. "Unknown" means no primary source stated it.

## Which public datasets contain human-engineer (real) parameter choices?

### Takeaway
Real human parameter data exists but is small and mostly not master-bus: MixologyDB (114 per-track mixes, MIT tag), SocialFX/SocialEQ (text descriptor -> EQ/reverb/comp settings, ~9.5k rows, no input audio, license unstated), SAFE-DB (plugin settings + descriptors, ~4 MB, license unstated, host unreachable). None is a mastering recall-sheet dataset, and none maps directly to "mix features -> mastering correction".

### Cited Findings

**MixologyDB / The Mixology Dataset (Clemens, Univ. of Utah, 2023)**
- URL: https://huggingface.co/datasets/mclemcrew/MixologyDB ; paper (SDX Workshop 2023): https://sdx-workshop.github.io/papers/Clemens.pdf — [HF card](https://huggingface.co/datasets/mclemcrew/MixologyDB/blob/main/README.md)
- "Individual track and plugin settings for 114 mixes spanning 34 songs", including "gain, pan, equalization, compression, and reverb settings, along with the raw audio for each track", in JSON — [Clemens 2023 paper](https://sdx-workshop.github.io/papers/Clemens.pdf)
- Values were annotated manually from Logic Pro / Pro Tools / Reaper session files; a tool estimated values for plugin parameters obscured by manufacturers from the plugin's visual display; saturators and multiband compressors were omitted — [HF card](https://huggingface.co/datasets/mclemcrew/MixologyDB/blob/main/README.md)
- Audio from The Mixing Secrets, Weathervane, and The Open Multitrack Testbed; extends De Man et al.'s Mix Evaluation Dataset; size category <1K, JSON — [HF card](https://huggingface.co/datasets/mclemcrew/MixologyDB/blob/main/README.md)
- License: (a) HF card tag is MIT — [HF card](https://huggingface.co/datasets/mclemcrew/MixologyDB/blob/main/README.md). But the paper says "The licensing terms of each song are maintained" and recommends the AI2 ImpACT-LR license for all artifacts generated from it — [Clemens 2023](https://sdx-workshop.github.io/papers/Clemens.pdf). (b) Audio: per-song terms; not verified individually. Commercial use: labels likely yes (MIT), audio/derived artifacts unclear (ImpACT-LR recommendation is a request, conflicting with MIT tag).
- Download: Hugging Face `datasets` (JSON).

**SocialFX (incl. SocialEQ; Zheng, Seetharaman, Pardo) / HF re-release by Doh (LLM2Fx)**
- Crowdsourced folksonomy: 4297 words from 1233 unique users covering EQ, reverb, compression; authors say the data is public — [Zheng et al. ACM MM paper](https://pseeth.github.io/public/papers/zheng_seetharaman_pardo_acmmm.pdf) (via search summary)
- SocialEQ data "made available for download" — [ISMIR 2013 paper](https://archives.ismir.net/ismir2013/paper/000173.pdf) (via search summary)
- HF: https://huggingface.co/datasets/seungheondoh/socialfx-original — 9.51k rows: `eq` 1.6k, `reverb` 6.77k, `comp` 1.14k; Parquet; columns `id`, `text` (descriptor e.g. "warm", "tinny"), `param_values` (40 floats for EQ), `param_keys` (e.g. `RSC_20Hz_band`...), `extra` (lang, ratings_consistency); no license shown on card — [HF dataset page](https://huggingface.co/datasets/seungheondoh/socialfx-original)
- Companion eval sets `socialfx-gen-eval`, `socialfx-cls-eval` in the llm2fx collection — [HF collection](https://huggingface.co/collections/seungheondoh/llm2fx)
- Audealize provides single-word, human-validated EQ/reverb descriptors (used by Text2FX) — [Text2FX paper](https://arxiv.org/pdf/2409.18847)
- Commercial use: unknown (no license found on card or original pages).

**SAFE / SAFE-DB (Stables, De Man et al., 2014)**
- Crowdsourced semantic annotations of plugin settings (EQ, compressor, etc.) from engineers; paper reports 2,694 transforms, 454 with the compressor — [search summary of SAFE paper](https://qmro.qmul.ac.uk/xmlui/bitstream/handle/123456789/12589/De%20Man%20SAFE%20A%20SYSTEM%20FOR%202014%20Published.pdf?sequence=2)
- SAFE EQ = 5-band parametric (3 peaking + 2 shelving); flowEQ README says the EQ user-data file `SAFEEqualiserUserData.csv` (~4 MB) comes from `http://www.semanticaudio.co.uk/datasets/data/` and decodes to 13 EQ parameters; flowEQ code is BSD-3 but no dataset license stated — [flowEQ GitHub](https://github.com/csteinmetz1/flowEQ)
- The SAFE plugins themselves are GPL per a third-party listing — [Equipboard](https://equipboard.com/brands/safe-semantic-audio)
- The semanticaudio.co.uk host refused connection on 2026-11-11 (ECONNREFUSED) — availability unverified.
- Commercial use: unknown.

**Mix Evaluation Dataset (De Man & Reiss, DAFx-17) / Open Multitrack Testbed**
- Mixes gathered in a real-life setting plus perceptual evaluations — [DAFx archive](https://dafx.de/paper-archive/details/UnYR1t0GX1zguWmAtrpMFg)
- Open Multitrack Testbed contributions carry Creative Commons licenses — [AES 2014 paper](https://joshreiss.github.io/documents/2014/DeMan%20et%20al-%20The%20Open%20Multitrack%20Testbed-%20AES-%202014.pdf) (via search summary)
- Contains mixes/ratings, not structured parameter labels; MixologyDB is the parameter-annotated extension (above).

**MixAssist (Clemens et al., COLM 2025)**
- 431 audio-grounded dialogue turns from 7 live mixing sessions with 12 producers (expert-amateur advice), text not numeric parameters — [arXiv 2507.06329](https://arxiv.org/abs/2507.06329)
- License reported as CC BY 4.0 only by an aggregator — [fugumt](https://fugumt.com/fugumt/paper_check/2507.06329v1_enmode); unverified.

### Inferences
- MixologyDB is the only real engineer-parameter dataset found with an explicit permissive tag, but it is per-track mixing (not master bus), tiny (114 mixes), and plugin-heterogeneous; useful at most for priors/sanity checks, not for training the mastering MLP.
- SocialFX EQ is a 40-band graphic curve keyed to text descriptors with no input audio; it would need collapsing to 3 bands and cannot give "mix features -> setting" pairs.

### Gaps
- No public mastering-engineer recall-sheet dataset found; no iZotope Ozone Master Assistant study data or MixCheck Studio data found publicly.
- SAFE-DB license and whether it stores pre/post audio feature vectors next to parameters could not be verified (host down; PDF fetch failed).
- SocialFX original license not found.
- Mix Evaluation Dataset download URL/license not found.

## Which datasets/pipelines provide exact (synthetic) parameter labels, and do they match the target outputs?

### Takeaway
Synthetic-chain datasets give exact labels at scale. LP-Fx (LLM2Fx-Tools, Sony, ICLR 2026) has almost exactly the target module set (gain, 3-band EQ, compressor, limiter, stereo widener) but release/license is unconfirmed and its source audio is MedleyDB stems. musdb-XL-train (CC BY 4.0) gives exact limiter labels. SonicMaster (cc-by-2.0 tag, 506 GB) gives degradation type labels on full mixes but compression settings are extreme. The commercially cleanest path is generating your own labels with dasp-pytorch (Apache-2.0) on audio you own.

### Cited Findings

**LP-Fx dataset (LLM2Fx-Tools, Doh et al., Sony AI, arXiv 2512.01559, ICLR 2026)**
- 100,800 conversations; train 99,900 dialogues (11,100 per chain length 1-9) across 2,019 tracks; test 900 dialogues across 100 tracks — [arXiv HTML v2](https://arxiv.org/html/2512.01559v2)
- Source audio: MedleyDB raw tracks (2,119 files from 116 multitracks), made "pseudo-dry" via Fx-Removal and Fx-Normalization — [arXiv HTML v2](https://arxiv.org/html/2512.01559v2)
- 9 modules / 26 params: Pedalboard compressor, distortion, reverb, delay, limiter, gain + custom 3-band EQ, stereo widener (width), panner; chains randomly sampled within min-max ranges, quantized; Gemini models wrote instructions/CoT — [arXiv HTML v2](https://arxiv.org/html/2512.01559v2)
- Table 6 "fine" ranges: EQ gains ±6 dB (1 dB step), low freq 60-120 Hz, mid 250-1000 Hz, high 4-8 kHz; compressor threshold -20 to -10 dB, ratio 2-8, attack 1-30 ms, release 0-500 ms; stereo width 1.1-1.5; gain ±6 dB; limiter threshold -5 to -1 dB. Coarse: EQ/gain ±20 dB, width 0-1.5 — [arXiv HTML v2](https://arxiv.org/html/2512.01559v2)
- Release URL/license: not stated in paper; only a demo page https://seungheondoh.github.io/llm2fx-tools-demo/ ; arXiv paper license CC BY-NC-SA 4.0 (paper only) — [arXiv abs](https://arxiv.org/abs/2512.01559)
- Commercial use: unknown (labels unreleased/unlicensed; MedleyDB audio terms not verified here).

**musdb-XL-train (Jeon & Lee, De-limiter)**
- Zenodo: https://zenodo.org/records/8191153 — CC BY 4.0; single archive 24.8 GB (~200-210 GB unpacked); 300,000 four-second segments; ships sample-wise gain parameters (.npy) instead of audio, plus CSVs with random mix parameters (gain, channel swap); must be combined with MUSDB18-HQ via the De-limiter code — [Zenodo record](https://zenodo.org/records/8191153)
- Limiter = iZotope Ozone 9 Maximizer; threshold chosen to hit loudness ~ N(-8, 1) LUFS-type target; attack/release "character" ~ Gamma(2,1); v2 (2024-06-21) fixed phase shift in ~7% of segments — [Zenodo search summary](https://zenodo.org/records/8191153/latest)
- Code: https://github.com/jeonchangbin49/De-limiter — [GitHub](https://github.com/jeonchangbin49/De-limiter)
- Commercial use: (a) labels CC BY 4.0 = yes with attribution; (b) MUSDB18-HQ audio terms not verified here (needed to reconstruct audio).

**SonicMaster dataset (AMAAI-Lab, arXiv 2508.03448, ICML 2026)**
- HF: https://huggingface.co/datasets/amaai-lab/SonicMasterDataset — license tag cc-by-2.0; 506 GB; ~175k rows; metadata columns `degradations`, `degradations_specifics`, `degradation_tracking`; no gating notice — [HF card](https://huggingface.co/datasets/amaai-lab/SonicMasterDataset)
- 25k clean 30 s segments (208 h) from ~580k Jamendo tracks, 7 degraded versions each; 19 degradations: EQ (X-band 8-12 bands ±6 dB, shelves 6-20 dB, etc.), compression (attack 3-80 ms, release 80-250 ms, threshold -45 to -38 dB, ratio 6-45, make-up 16-25 dB), punch, reverb, clipping, volume, stereo (sum to mono); paper says every applied effect and its parameters are recorded — [arXiv HTML v3](https://arxiv.org/html/2508.03448v3); code Apache-2.0 — [GitHub](https://github.com/AMAAI-Lab/SonicMaster)
- Commercial use: (a) cc-by-2.0 tag suggests yes; (b) Jamendo audio is "under Creative Commons licence" without a named variant — [arXiv](https://arxiv.org/html/2508.03448v3); unknown per track. Conflict: dataset-level CC BY tag vs possibly NC per-track Jamendo terms.

**WildFX (Yang, Berg-Kirkpatrick, McAuley, Novack; arXiv 2507.10534, DAFx26)**
- Docker pipeline running REAPER on Linux to render multitrack datasets with effect-graph annotations (plugins, parameters, routing, gains, sidechains) using any VST/VST3/LV2/CLAP plugin — [arXiv](https://arxiv.org/html/2507.10534v2); [DAFx26 paper](https://www.dafx.de/paper-archive/2026/papers/DAFx26_paper_56.pdf)
- Repo https://github.com/IsaacYQH/WildFX is pipeline only: no released dataset, no license file seen; params normalized 0-1 in YAML/JSON — [GitHub](https://github.com/IsaacYQH/WildFX)
- Commercial use: unknown (no repo license).

**Blind Estimation of Audio Processing Graph (Lee, Park, Paik, Lee; arXiv 2303.08610)**
- Built its own synthetic graph-audio dataset (no public one existed); 3.63 s stereo 44.1 kHz references — [arXiv](https://www.arxiv.org/abs/2303.08610). Release status not checked.

**IDMT-SMT-Audio-Effects (Fraunhofer)**
- Single guitar/bass notes with labelled effect plugin + parameter settings (XML lists); 6.5 GB; CC BY-NC-ND 4.0 "for evaluation purpose" — [Fraunhofer](https://www.idmt.fraunhofer.de/en/publications/datasets/audio_effects.html); [Zenodo 7544032](https://zenodo.org/records/7544032)
- Commercial use: no. Fit: none (instrument notes, not mixes).

**Style-transfer works without released parameter datasets**
- Sony Music Mixing Style Transfer / FXencoder: trained self-supervised on MUSDB18 with FX normalization; code + weights released, no standalone parameter dataset — [arXiv 2211.02247](https://arxiv.org/abs/2211.02247); [GitHub](https://github.com/jhtonykoo/music_mixing_style_transfer)
- Diff-MST (ISMIR 2024): differentiable console + transformer controller predicting per-track parameter vectors; no parameter dataset found — [arXiv 2407.08889](https://arxiv.org/abs/2407.08889)
- ITO-Master (arXiv 2506.16889): mastering chain of six fixed-order modules with per-module application probability during training — [arXiv PDF](https://www.arxiv.org/pdf/2506.16889v2)
- Black-box differentiable mastering (2021): multiband comp + 32-band graphic EQ + limiter = 50 parameters — [arXiv 2105.04752](https://arxiv.org/pdf/2105.04752)
- InstructFX2FX (arXiv 2606.22005): uses SocialFX-derived descriptor pairs; no new dataset; code at https://instructfx2fx.vaclis.net/ — [arXiv](https://arxiv.org/abs/2606.22005)

**Tooling for self-generated exact labels**
- dasp-pytorch (Steinmetz): Apache-2.0, includes `parametric_eq()` and `compressor()` plus stereo processing — [GitHub](https://github.com/csteinmetz1/dasp-pytorch); [docs](https://csteinmetz1.github.io/dasp-pytorch)
- Spotify pedalboard: GPL-3.0 (JUCE/VST3 SDK under GPLv3) — [GitHub](https://github.com/spotify/pedalboard). Using it offline to generate data does not ship it, but linking it into the plugin would impose GPL.

### Inferences
- Label direction problem: synthetic chains record what was applied; the plugin needs the correction for a given input. The usable training pair is (features of the processed/degraded mix -> inverse of applied settings), e.g. apply random tilt EQ/width/gain to a reference-quality master, label = negated EQ dB, 1/width, -gain. Compression is not cleanly invertible; label "glue amount" as a target from loudness/crest analysis instead.
- LP-Fx fine ranges (EQ ±6 dB, width 1.1-1.5, gain ±6 dB, comp ratio 2-8) are a good sampling template for the target MLP even if the data is never released.
- SonicMaster's compression degradation (ratio 6-45, +16-25 dB make-up) is far beyond glue-level and only its EQ/stereo/volume degradations are near the target space; check whether `degradations_specifics` holds numeric values before relying on it.
- musdb-XL-train covers only the limiter/loudness stage (could inform output trim/input gain targets), not EQ/width.
- Commercially cleanest route: own or CC0/CC-BY masters + dasp-pytorch (Apache-2.0) chains matching the plugin's own DSP, so labels are exact in the plugin's parameter space.

### Gaps
- LP-Fx release location and license unconfirmed.
- SonicMaster: whether `degradations_specifics` stores numeric parameter values not confirmed.
- MUSDB18-HQ and MedleyDB audio license terms not verified in this pass.
- Not checked: RemFX, NablAFx, ST-ITO, DeepAFx / DeepAFx-ST, Text2FX dataset status, MEGAMI (arXiv 2511.08040), the 2026 compressor control-voltage dataset (arXiv 2606.18573), the "Beyond Dry References" paper (arXiv 2608.10573).
- WildFX: no repository license and no released data.
- No dataset named "MixParam" was found.
