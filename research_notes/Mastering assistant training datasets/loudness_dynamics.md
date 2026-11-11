# Loudness and dynamics statistics of commercial masters (targets for output trim, glue compression, limiter)

Research date: 2026-11-11. Scope: reference distributions of integrated LUFS, true peak, LRA, crest/PLR, short-term loudness, stereo width of released masters, plus streaming normalization targets. Read-only; nothing downloaded except one open-access PDF (Deruty & Pachet 2015, CC BY 4.0) for text extraction.

## Q1. Which academic studies give per-era / per-genre loudness and dynamics distributions of commercial masters?

### Takeaway
The best open, citable distribution is Deruty & Pachet (ISMIR 2015): 7,200 well-rated mainstream tracks 1967-2014 with EBU R128 integrated loudness, LRA, crest factor, PRRC and limiting estimates per year, under CC BY 4.0. Its key result for a plugin is that dynamics track release year more than genre, and that the loudness war cut micro-dynamics (crest) but not macro-dynamics (LRA). Per-track data is not published, so only the figures (percentile box plots) and summary tables can be reused.

### Cited Findings
- Deruty & Pachet, "The MIR perspective on the evolution of dynamics in mainstream music", ISMIR 2015: corpus of 7,200 tracks released 1967-2014, 150 tracks per year, chosen from the best-rated albums on Besteveralbums.com (popular, not random sampling) — [ISMIR archive PDF](https://archives.ismir.net/ismir2015/paper/000136.pdf)
- Paper license: "Creative Commons Attribution 4.0 International License (CC BY 4.0)", so figures/derived stats can be reused commercially with attribution — [ISMIR archive PDF](https://archives.ismir.net/ismir2015/paper/000136.pdf)
- Metrics: RMS power after normalization, EBU 3341 integrated loudness, a crest-factor variant (micro-dynamics), EBU 3342 Loudness Range (macro-dynamics), Peak-to-RMS Regression Coefficient (PRRC < 1 means compression, > 1 expansion), High Level Sample Density (HLSD, amount of limiting) — [ISMIR archive PDF](https://archives.ismir.net/ismir2015/paper/000136.pdf)
- Figure 1 plots per-year box plots (25/75th percentile boxes, 5/95th whiskers, medians); plot axis spans (not observed ranges) are integrated loudness -20 to -11 LU, crest factor 8 to 16 dB, RMS -25 to -10 dB. Exact per-year medians are only in the figure, not in text — [ISMIR archive PDF](https://archives.ismir.net/ismir2015/paper/000136.pdf)
- "A significant amount of limiting (> 3dB) seems to have been applied on 33% of all tracks from our corpus, and on 65% of tracks released after 1994" — [ISMIR archive PDF](https://archives.ismir.net/ismir2015/paper/000136.pdf)
- Loudness-war peak years by descriptor: RMS 2007, integrated loudness 2007, crest factor 2008, PRRC 2008, HLSD 2006; projected return to pre-loudness-war values 2017-2026 — [ISMIR archive PDF](https://archives.ismir.net/ismir2015/paper/000136.pdf)
- "Macrodynamics are not affected by the loudness war"; since 2006 LRA increased and was higher in 2014 than at any point in the corpus — [ISMIR archive PDF](https://archives.ismir.net/ismir2015/paper/000136.pdf)
- Year explains more variance than genre (272 AllMusic styles): weighted mean variance per year vs per genre is RMS 9.03 vs 14.2 dB, integrated loudness 4.57 vs 7.41 LU, crest 1.35 vs 2.25 dB, PRRC 0.04 vs 0.06; LRA is the exception: year and genre explain it about equally (14.5 vs 14.3 LU), so it does not follow the loudness-war trend — [ISMIR archive PDF](https://archives.ismir.net/ismir2015/paper/000136.pdf)
- Deruty & Tardieu, "About Dynamic Processing in Mainstream Music", JAES 62(1/2):42-55, Jan 2014 (AES e-lib id 17085, paywalled): loudness war made music louder with less salient transients, but "macrodynamics remain practically untouched" — [AES e-library](https://aes2.org/publications/elibrary-page/?id=17085)
- Hove, Vuust & Stupacher (2019), the title is actually "Increased levels of bass in popular music recordings 1955-2016 and their relation to loudness", JASA 145(4):2247-2253, DOI 10.1121/1.5097587; it analysed the top two songs per year from the Billboard Hot 100 year-end list and found rising low-frequency (<100 Hz) spectral flux — [Gerdes & Siedenburg 2023 citing it](https://www.geidai.ac.jp/~marui/course_enshu_2024/gerdes_siedenburg_202304.pdf)
- Kirchberger & Russo (2016), "Dynamic range across music genres and the perception of dynamic compression in hearing-impaired listeners", Trends in Hearing 20, DOI 10.1177/2331216516630549: rock/rap samples had smaller dynamic range than classical (opera, orchestra); speech had larger range than all genres — [ETH Research Collection](https://research-collection.ethz.ch/handle/20.500.11850/117818)
- Kirchberger's ETH dissertation extends this to 1,000 songs across ten genres — [ETH dissertation PDF](https://research-collection.ethz.ch/mapping/eserv/eth:48768/eth-48768-01.pdf)
- Serrà et al. (Scientific Reports 2012) reported growing loudness in Western popular music alongside pitch/timbre changes (data source not verified in this pass) — [doi.org/10.1038/srep00521](https://www.doi.org/10.1038/SREP00521)

### Inferences
- For glue-compression/limiter priors, condition on era (pre-1990 vs 1995-2010 "loudness war" vs streaming era) before genre; Deruty & Pachet show year is the stronger predictor for loudness and crest, while LRA should be treated as content-driven (arrangement), not a mastering target.
- Crest factor / PSR is the metric that maps to limiting amount; LRA should not be used to estimate how much glue compression was applied.
- Deruty & Pachet data stops at 2014, before Spotify's -14 LUFS normalization era; it cannot describe 2015-2026 masters.

### Gaps
- Per-year numeric medians from Deruty & Pachet exist only as figures; extracting them requires digitizing plots. No per-track data release was found.
- Could not access Deruty & Tardieu 2014 full text (paywall) or Hove 2019 full text (no numeric loudness values retrieved).
- Kirchberger & Russo per-genre numbers, metric definition and article license were not retrieved (PMC page blocked by a browser check). Trends in Hearing is open access but the exact CC variant was not verified.
- Vickers ("loudness war" papers), Ortner, and Pestana & Reiss (spectral/loudness of commercial recordings 1950-2010) were not verified in this pass; no URLs or numbers are claimed for them.

## Q2. Which public datasets carry loudness/dynamics fields, under what terms, and can derived statistics be used commercially?

### Takeaway
Only AcousticBrainz is clearly free for commercial use (CC0), but its loudness fields are Essentia descriptors (average_loudness 0-1, dynamic_complexity), not LUFS/true peak/LRA. The Dynamic Range Database is the largest master-dynamics catalog (about 195k albums, DR score by source format) but has no stated terms, no API/export, and user-submitted data. Spotify-derived loudness (and Kaggle copies) is legally unusable for model training under Spotify's developer policy, and the endpoint is closed to new apps.

### Cited Findings
- Dynamic Range Database (dr.loudness-war.info): "(195203 albums total)", fields Artist, Album, Year, DR, min DR, max DR, Codec (lossless/lossy), Source (CD, Vinyl, Download, Blu-ray); listing includes 2026 entries; footer "Copyright © 2022", no terms of use, no API, no export — [dr.loudness-war.info](https://dr.loudness-war.info/)
- DR DB measures with the TT DR Offline Meter (older algorithm) and recommends MAAT DROffline MkII; data is user-submitted — [dr.loudness-war.info](https://www.dr.loudness-war.info/)
- A forum thread claims the original site was taken down after attacks and replaced by a condensed version, with dyradb.com named as successor; this conflicts with the live listing of ~195k albums — [StereoNet forum](https://www.stereonet.com/forums/topic/628817-dynamic-range-data-base-site-was-taken-down-because-of-too-many-attacks/); contradicted by [dr.loudness-war.info](https://dr.loudness-war.info/)
- AcousticBrainz: "All of the data contained in AcousticBrainz is licensed under the CC0 license (public domain)" — [acousticbrainz.org](https://acousticbrainz.org/)
- AcousticBrainz is discontinued (no more submissions); final dumps dated 2022-06-23: full lowlevel JSON (30 zstd archives), highlevel JSON, a 100k sample, and lowlevel-features CSVs (lowlevel/rhythm/tonal) with 29,460,584 rows each; the lowlevel CSV includes average_loudness and dynamic_complexity — [AcousticBrainz download](https://acousticbrainz.org/download)
- average_loudness is a dynamic-range descriptor where 0 means large dynamic range and 1 means little; dynamic_complexity is computed on 2 s windows with 1 s overlap — [mirdata AcousticBrainz docs](https://mirdata.readthedocs.io/en/0.3.1/_modules/mirdata/datasets/acousticbrainz_genre.html)
- Million Song Dataset: derived features only, no audio; includes track loudness and per-segment loudness_max / loudness_start — [MSD paper, Bertin-Mahieux et al. 2011](https://www.ee.columbia.edu/~dpwe/pubs/BertEWL11-msd.pdf)
- MSD data licensing: a mirror says most data follows the Echo Nest API license (code is GPL); launch press described it as for non-commercial use — [MSongsDB GitHub mirror](https://github.com/kikohs/MSongsDB); [The Next Web 2011](https://thenextweb.com/news/massive-database-launched-to-help-build-the-next-generation-of-music-apps)
- Spotify deprecated "Audio Features" and "Audio Analysis" (among others) for new use cases on 2024-11-27; only apps with existing extended-mode access are unaffected — [Spotify for Developers blog](https://developer.spotify.com/blog/2024-11-27-changes-to-the-web-api)
- Spotify Developer Policy: "Do not use the Spotify Platform or any Spotify Content to train a machine learning or AI model or otherwise ingest Spotify Content into a machine learning or AI model" — [Spotify Developer Policy](https://developer.spotify.com/policy/)
- Kaggle/mirror Spotify feature sets (e.g. 114k-track, 125-genre set) are relabeled CC0 by uploaders; a Hugging Face copy instead carries "spotify-developer-terms" — [baselight mirror of Kaggle set](https://baselight.app/u/kaggle/dataset/thedevastator_spotify_tracks_genre_dataset); [Hugging Face Gomly/spotify_audio_features](https://huggingface.co/datasets/Gomly/spotify_audio_features/blob/main/README.md)

### Download methods (as observed)
- DR DB: HTML listing pages only (about 7,809 pages), no API or export; scraping is the only route and terms are unstated — [dr.loudness-war.info](https://dr.loudness-war.info/)
- AcousticBrainz: zstd-compressed JSON archives and CSVs linked from /download; sizes not stated; download not tested — [AcousticBrainz download](https://acousticbrainz.org/download)
- Spotify audio features: endpoint closed to new apps since 2024-11-27 — [Spotify for Developers blog](https://developer.spotify.com/blog/2024-11-27-changes-to-the-web-api)
- Kaggle mirrors: via Kaggle (requires login; not attempted).
- MSD: download route not verified in this pass.
- Deruty & Pachet, iZotope, MasteringTheMix: summary numbers and figures only, no data files.

### Inferences
- An uploader's CC0 label on Kaggle cannot override Spotify's terms; treat Spotify-loudness Kaggle sets as unusable for a commercial model, and in any case Spotify "loudness" is a whole-track average dB value, not LUFS/LRA.
- DR DB: facts (DR numbers) are probably not copyrightable, but no terms + a copyright notice + scraping a hobby site that reportedly suffered attacks is a legal/ethical grey zone; safer use is reading published aggregate trends, or asking the operator (dr@loudness-war.info) for permission. DR (TT meter) is a peak-to-RMS style measure (background knowledge: based on the loudest 20% of blocks; not verified in this pass), so it maps to crest/PSR, useful for limiter-amount priors by year and by source (CD vs vinyl vs download).
- AcousticBrainz is the only bulk, commercially safe source, but needs MusicBrainz joins for year/genre and only gives proxy dynamics; low fit for LUFS/true-peak targets, medium fit as a coarse "how compressed" prior.
- None of these datasets carries true peak, LRA in LU, short-term loudness, or stereo correlation. For those, measuring a licensed audio catalog yourself (pyloudnorm / libebur128) is the realistic path.

### Gaps
- The official MSD license text was not retrieved; commercial status of derived statistics remains unconfirmed.
- AcousticBrainz dump sizes were not stated on the download page; whether the files still download in Nov 2026 was not tested (no large downloads allowed).
- dyradb.com status and terms were not checked.

## Q3. What do recent (2020-2026) measurements of chart hits show for LUFS, true peak, LRA, short-term loudness and stereo width?

### Takeaway
Current chart masters sit around -8 to -8.5 LUFS integrated (SD about 1 LU), max short-term about -6 LUFS, LRA mostly 4-7 LU, and true peak usually at or above 0 dBTP, i.e. well above platform targets. Only vendor/practitioner analyses exist for this era (small samples, no raw data), and the only stereo-width statistic found is iZotope's mid/side level difference.

### Cited Findings
- iZotope "Mastering trends 2024": 54 songs from the Billboard Global 200 top 10 in H1 2024; integrated loudness average -8.3 LUFS, SD 1 LU, most between -9.3 and -7.3, range -11.1 to -6 LUFS — [iZotope](https://www.izotope.com/en/learn/mastering-trends)
- Same study: max short-term loudness average -6 LUFS (SD 1 LU), 2-4 LU above integrated; LRA interquartile 3.7-6.8 LU, weak correlation between LRA and integrated loudness — [iZotope](https://www.izotope.com/en/learn/mastering-trends)
- Same study: only 11 of 54 songs (20%) peaked below 0 dBTP; IQR 0.00 to +0.75 dBTP — [iZotope](https://www.izotope.com/en/learn/mastering-trends)
- Same study, stereo width as side-minus-mid integrated level: IQR -10.9 to -6 LU, mean -8.5 LU; pop widest, hip-hop/rap narrowest, country/alternative in between (no per-genre numbers in text); genre sample imbalance (21 pop vs 1 R&B) — [iZotope](https://www.izotope.com/en/learn/mastering-trends)
- iZotope publishes similar small-sample LUFS analyses (dance/electronic, emerging artists, holiday songs 2025), e.g. -9.3 LUFS integrated with 5.3 LU LRA for one country track — [iZotope emerging artists](https://www.izotope.com/community/blog/emerging-artists-analysis); [iZotope dance/electronic](https://www.izotope.com/en/learn/dance-electronic-analysis)
- MasteringTheMix: top 25 streamed tracks of 2022, average -8.4 LUFS integrated (loudest -5.8, quietest -13.8), average LRA 6.7 LU — [MasteringTheMix](https://www.masteringthemix.com/blogs/learn/mastering-trends-for-2023)
- Mourgela, Quinton, Bissas, Reiss, Ronan, "Exploring trends in audio mixes and masters" (AES 157th Convention 2024, arXiv 2412.03373): MixCheck platform data from mostly amateur users, 30 user genres; loudness/dynamics issues most common in masters; search snippet reports 218,109 entries (67,838 mixes, 150,217 masters) and 39.36% of masters leaning wide vs 16.45% narrow (numbers from snippet, not verified in full text) — [arXiv](https://arxiv.org/abs/2412.03373)
- DAFx25 paper notes genre and date cannot reliably proxy panning features — [DAFx25 paper 26](https://dafx25.dii.univpm.it/wp-content/uploads/2025/09/DAFx25_paper_26.pdf)

### Inferences
- Reasonable 2024 pop/hip-hop prior for "commercial loud" mode: integrated -8.3 +/- 1 LUFS, short-term max about integrated +2 to +4 LU, LRA 4-7 LU, side about 8.5 LU below mid. A "streaming-safe" mode should instead target -14 LUFS / -1 dBTP (Q4), accepting that real hits ignore it.
- True-peak overs on 80% of chart hits mean "match commercial references" and "platform-compliant" are different targets; the plugin should expose both.
- MixCheck is amateur material, useful as a "what inputs look like" distribution, not as a target distribution.

### Gaps
- No peer-reviewed, per-track, openly licensed LUFS/LRA/true-peak dataset of 2015-2026 commercial hits was found; all modern numbers are from vendors with small samples and no raw data (reuse of their summary numbers is citation of facts, not a dataset license).
- No dataset of inter-channel correlation or stereo width across decades was found.
- No PLR/PSR distributions found beyond what can be inferred (e.g. 2024: about +0.4 dBTP minus -8.3 LUFS gives PLR around 8-9 dB, inference only).

## Q4. What are the streaming platform normalization targets as of late 2026, and what does AES TD1008 recommend?

### Takeaway
Only Spotify publishes an official, detailed spec (-14 LUFS integrated per ITU-R BS.1770, with Loud -11 and Quiet -19, true peak below -1 dBTP or -2 dBTP if louder than -14). Apple Music (-16), YouTube (-14), Tidal (-14), Amazon (-14) and Deezer (-15) are widely repeated but not confirmed in current official docs. AES TD1008 (2021) recommends -16 LUFS distribution loudness for music.

### Cited Findings
- Spotify: tracks adjusted to -14 dB LUFS per ITU 1770, applied at playback (file not altered); Premium levels Loud -11, Normal -14, Quiet -19 LUFS; album normalization for full albums, track-level for shuffle/playlists — [Spotify for Artists](https://support.spotify.com/artists/article/loudness-normalization/)
- Spotify: keep master below -1 dBTP for lossy (Ogg/Vorbis, AAC); if louder than -14 LUFS keep true peak below -2 dB; Loud mode uses a limiter engaging at -1 dB (sample) with 5 ms attack, 100 ms decay; quiet tracks lifted only as far as true-peak headroom allows (example -20 LUFS with -5 dBTP lifted only to -16 LUFS) — [Spotify for Artists](https://support.spotify.com/artists/article/loudness-normalization/)
- Third-party guides give Apple Music -16, YouTube about -14, Tidal -14 (one says -14.5), Amazon about -14, Deezer -15; one 2026 review found Apple, YouTube, Amazon and Tidal official materials did not state a LUFS target, and flagged Deezer -15 as from a 2019 community report — [Fora Soft LUFS targets 2026](https://www.forasoft.com/learn/audio-for-video/articles-audio/lufs-targets-per-platform-2026)
- YouTube direction disputed: some guides say up and down, others say turn-down only — [Fora Soft](https://www.forasoft.com/learn/audio-for-video/articles-audio/lufs-targets-per-platform-2026)
- Tidal (2016-2017): -14 LUFS; Eelco Grimm recommended album normalization to the loudest song of each album, and Tidal applies album normalization even in playlists/shuffle; Apple SoundCheck about -16 LUFS at that time — [Meterplugs 2016](https://meterplugs.com/blog/2016/10/07/tidal-adds-loudness-normalization.html); [Grimm Audio](https://www.grimmaudio.com/?p=1995)
- Apple switched Sound Check to a LUFS-based measurement (2022) (per article title/URL only, page not read) — [Meterplugs 2022](https://www.meterplugs.com/blog/2022/03/23/apple-switch-to-lufs.html)
- AES TD1008.1.21-9 (supersedes TD1004), published 2021; music part largely based on Eelco Grimm's Tidal work; per Ian Shepherd, speech and music recommendations converge on a distribution loudness of -16 LUFS — [Production Advice](https://productionadvice.co.uk/td1008/); [Grimm Audio](https://www.grimmaudio.com/news/aes-td1008-ends-the-loudness-war/)
- Telos summarises TD1008 as suggesting -17 LUFS where speech and music are mixed in real-time streams; TD1008 is a recommendation, not a standard — [Telos Alliance](https://docs.telosalliance.com/docs/understanding-loudness-for-streaming-audio); [Radio World](https://www.radioworld.com/tech-and-gear/aes-session-explain-sloudness-recommendations)

### Inferences
- Hard-code only Spotify values as "official"; label others as "commonly reported" and make them user-editable.
- Because platforms normalize at playback and do not alter files, the plugin's output-trim target is a choice between "competitive loudness" (about -8 LUFS, Q3) and "normalization-optimal" (-14 / -16 LUFS with -1 dBTP), not a compliance requirement.

### Gaps
- The TD1008 PDF itself (aes.org) returned 403; its exact true-peak ceiling and album/track recommendations were not verified from the primary document.
- No current official LUFS statement found for Apple Music, YouTube, Amazon Music, Tidal or Deezer; Production Advice's platform list returned 401.
