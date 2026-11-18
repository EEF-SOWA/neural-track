//! Mix check: what the master bus measurements say should be fixed in the mix, not the master.
//!
//! Everything here reads values the engine already measures. [`MixStats`] averages them over the
//! current playback run, and [`diagnose`] turns the average into at most [`MAX_FINDINGS`] coded
//! findings; the editor builds the text. No allocation, safe on the audio thread.

use crate::{Features, ToneProfile, MAX_MATCH_DB, N_BANDS};
#[cfg(test)]
use crate::DEFAULT_TARGET_DB;

pub const MAX_FINDINGS: usize = 4;
/// The analyzer reports silence as its -40 dB floor.
const SILENCE_DB: f32 = -39.5;
/// Ten seconds of 200 ms intervals before anything is reported, so a fresh start is quiet.
pub const MIN_INTERVALS: u32 = 50;

/// Per band: how far real masters sit from [`DEFAULT_TARGET_DB`] (p5 below, p95 above), from
/// `neural-master-train diagnose-stats data/sonicmaster --max-seconds 45` (143 songs). A band is flagged only beyond both this
/// spread and what the tone stage can correct.
const BAND_P5_DB: [f32; N_BANDS] = [-8.2, -7.1, -3.8, -3.1, -5.1, -5.7, -7.1, -6.2, -7.4, -8.4];
const BAND_P95_DB: [f32; N_BANDS] = [6.3, 4.5, 2.0, 2.4, 3.5, 3.9, 4.1, 5.6, 5.2, 7.2];
/// p5 of master correlation: below this the mix is wider or more out of phase than masters get.
const CORRELATION_P5: f32 = 0.15;
/// p10 of master crest: a mix below this is already squashed before the limiter.
const CREST_P10_DB: f32 = 5.8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Code {
    /// `band` carries more energy than masters do.
    BandExcess = 1,
    /// `band` carries less energy than masters do.
    BandShort = 2,
    /// Low or negative stereo correlation: mono playback loses energy.
    PhaseRisk = 3,
    /// Target out of reach and the mix has little crest left: it is already compressed.
    Squashed = 4,
    /// Target out of reach with normal crest: the target is too hot for this mix.
    TargetTooHot = 5,
}

impl Code {
    pub fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            1 => Self::BandExcess,
            2 => Self::BandShort,
            3 => Self::PhaseRisk,
            4 => Self::Squashed,
            5 => Self::TargetTooHot,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Finding {
    pub code: Code,
    /// Band index for the band codes, 0 otherwise.
    pub band: u8,
    /// The measured value: band error in dB, correlation, or crest in dB.
    pub value: f32,
    /// Distance past the threshold, used to rank findings; larger is worse.
    pub severity: f32,
}

/// The averaged measurement a diagnosis reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MixSummary {
    pub tone: ToneProfile,
    /// The curve the tone stage is matching: the loaded reference or the built-in one.
    pub target: ToneProfile,
    /// Share of the intervals in which the loudness target was out of reach.
    pub unreachable: f32,
    pub correlation: f32,
    pub crest_db: f32,
}

/// Running mean of correlation and crest over non-silent analysis intervals. The tone shape comes
/// from [`crate::ToneMeter::integrated`], which is how [`DEFAULT_TARGET_DB`] was measured.
#[derive(Clone, Copy, Debug, Default)]
pub struct MixStats {
    corr_sum: f32,
    crest_sum: f32,
    count: u32,
    unreachable: u32,
}

impl MixStats {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// `unreachable` is the loudness loop's verdict for the same interval.
    pub fn push(&mut self, f: &Features, unreachable: bool) {
        if f.loudness_db <= SILENCE_DB {
            return;
        }
        self.corr_sum += f.correlation;
        self.crest_sum += f.crest_db;
        self.count = self.count.saturating_add(1);
        self.unreachable += unreachable as u32;
    }

    pub fn count(&self) -> u32 {
        self.count
    }

    /// `None` until [`MIN_INTERVALS`] non-silent intervals were seen.
    pub fn summary(&self, tone: ToneProfile, target: ToneProfile) -> Option<MixSummary> {
        (self.count >= MIN_INTERVALS && !tone.is_flat()).then(|| MixSummary {
            tone,
            target,
            unreachable: self.unreachable as f32 / self.count as f32,
            correlation: self.corr_sum / self.count as f32,
            crest_db: self.crest_sum / self.count as f32,
        })
    }
}

/// Up to [`MAX_FINDINGS`] findings, worst first.
pub fn diagnose(m: &MixSummary) -> [Option<Finding>; MAX_FINDINGS] {
    // shortcut: fixed 13-slot scratch (10 bands + 3 global rules), grow it with the rule count.
    let mut all: [Option<Finding>; N_BANDS + 3] = [None; N_BANDS + 3];
    for k in 0..N_BANDS {
        let err = m.tone.db[k] - m.target.db[k];
        let (code, limit, over) = if err > 0.0 {
            let limit = MAX_MATCH_DB.max(BAND_P95_DB[k]);
            (Code::BandExcess, limit, err - limit)
        } else {
            let limit = MAX_MATCH_DB.max(-BAND_P5_DB[k]);
            (Code::BandShort, limit, -err - limit)
        };
        if over > 0.0 {
            all[k] = Some(Finding { code, band: k as u8, value: err, severity: over / limit });
        }
    }
    if m.correlation < CORRELATION_P5 {
        all[N_BANDS] = Some(Finding {
            code: Code::PhaseRisk,
            band: 0,
            value: m.correlation,
            severity: (CORRELATION_P5 - m.correlation) * 4.0,
        });
    }
    // Most of the run, not one interval, so the finding does not flicker.
    if m.unreachable >= 0.5 {
        let squashed = m.crest_db < CREST_P10_DB;
        all[N_BANDS + 1] = Some(Finding {
            code: if squashed { Code::Squashed } else { Code::TargetTooHot },
            band: 0,
            value: m.crest_db,
            // Loudness is what the user asked for, so it outranks a tonal remark.
            severity: 10.0,
        });
    }

    let mut out = [None; MAX_FINDINGS];
    for slot in &mut out {
        let mut best: Option<usize> = None;
        for (i, f) in all.iter().enumerate() {
            if let Some(f) = f {
                if best.is_none_or(|b| all[b].is_some_and(|g| f.severity > g.severity)) {
                    best = Some(i);
                }
            }
        }
        let Some(b) = best else { break };
        *slot = all[b].take();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clean() -> MixSummary {
        MixSummary {
            tone: ToneProfile::from_db(DEFAULT_TARGET_DB),
            target: ToneProfile::from_db(DEFAULT_TARGET_DB),
            unreachable: 0.0,
            correlation: 0.8,
            crest_db: CREST_P10_DB + 4.0,
        }
    }

    fn codes(m: &MixSummary, unreachable: bool) -> Vec<(Code, u8)> {
        let m = MixSummary { unreachable: if unreachable { 0.6 } else { 0.4 }, ..*m };
        diagnose(&m).iter().flatten().map(|f| (f.code, f.band)).collect()
    }

    #[test]
    fn a_master_on_the_target_curve_has_no_findings() {
        assert!(codes(&clean(), false).is_empty());
    }

    #[test]
    fn a_band_beyond_the_tone_stage_and_the_master_spread_is_flagged() {
        let mut m = clean();
        let k = 3;
        // Just inside the limit: the tone stage or normal master variation covers it.
        let limit = MAX_MATCH_DB.max(BAND_P95_DB[k]);
        m.tone.db[k] += limit - 0.1;
        assert!(codes(&m, false).is_empty());
        m.tone.db[k] += 2.0;
        assert_eq!(codes(&m, false), vec![(Code::BandExcess, k as u8)]);

        let mut m = clean();
        m.tone.db[8] -= MAX_MATCH_DB.max(-BAND_P5_DB[8]) + 2.0;
        assert_eq!(codes(&m, false), vec![(Code::BandShort, 8)]);
    }

    #[test]
    fn bands_are_judged_against_the_loaded_reference() {
        let mut dark = clean();
        for k in 7..N_BANDS {
            dark.tone.db[k] -= 10.0;
        }
        assert!(!codes(&dark, false).is_empty(), "far from the built-in curve");
        dark.target = dark.tone;
        assert!(codes(&dark, false).is_empty(), "on the reference it is matching");
    }

    #[test]
    fn low_correlation_is_a_phase_risk() {
        let mut m = clean();
        m.correlation = CORRELATION_P5 + 0.05;
        assert!(codes(&m, false).is_empty());
        m.correlation = CORRELATION_P5 - 0.2;
        assert_eq!(codes(&m, false), vec![(Code::PhaseRisk, 0)]);
    }

    #[test]
    fn an_unreachable_target_is_split_by_crest() {
        let mut m = clean();
        assert!(codes(&m, false).is_empty(), "reachable: nothing to say");
        assert_eq!(codes(&m, true), vec![(Code::TargetTooHot, 0)]);
        m.crest_db = CREST_P10_DB - 1.0;
        assert_eq!(codes(&m, true), vec![(Code::Squashed, 0)]);
    }

    #[test]
    fn findings_are_ranked_worst_first_and_capped() {
        let mut m = clean();
        for k in 0..N_BANDS {
            m.tone.db[k] += if k % 2 == 0 { 12.0 } else { -12.0 } + k as f32 * 0.1;
        }
        m.unreachable = 1.0;
        let out = diagnose(&m);
        assert!(out.iter().all(Option::is_some));
        assert_eq!(out[0].unwrap().code, Code::TargetTooHot);
        let sev: Vec<f32> = out.iter().flatten().map(|f| f.severity).collect();
        assert!(sev.windows(2).all(|w| w[0] >= w[1]), "{sev:?}");
    }

    #[test]
    fn stats_wait_for_enough_music_and_skip_silence() {
        let mut s = MixStats::default();
        let tone = ToneProfile::from_db(DEFAULT_TARGET_DB);
        let loud = Features { loudness_db: -14.0, correlation: 0.5, crest_db: 10.0, ..Features::default() };
        let silent = Features { loudness_db: -40.0, correlation: -1.0, ..Features::default() };
        for i in 0..MIN_INTERVALS - 1 {
            s.push(&loud, i % 4 == 0);
            s.push(&silent, true);
        }
        assert!(s.summary(tone, tone).is_none());
        s.push(&loud, false);
        let m = s.summary(tone, tone).expect("enough intervals");
        assert!((m.correlation - 0.5).abs() < 1e-5 && (m.crest_db - 10.0).abs() < 1e-4, "{m:?}");
        assert!((m.unreachable - 13.0 / 50.0).abs() < 1e-5, "silence must not count: {m:?}");
        assert!(s.summary(ToneProfile::FLAT, tone).is_none(), "no tone yet");
    }
}
