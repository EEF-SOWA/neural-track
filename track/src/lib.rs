//! Neural Track Send: a pass-through plugin for individual tracks. It measures the track's
//! ten-band tone shape and short-term loudness and publishes them to the shared link table, where
//! Neural Track on the master bus can read every track at once. v1 measures and sends only; the
//! audio is never touched.

use neural_track_dsp::{analysis::LoudnessMeter, ToneMeter};
use neural_track_link::{now_ms, Link, DEFAULT_NAME, ROLES};
use nice_plug::prelude::*;
use std::sync::Arc;

const PUBLISH_MS: f32 = 200.0;

#[derive(Params)]
pub struct TrackParams {
    #[id = "role"]
    pub role: IntParam,
    #[id = "send"]
    pub send: BoolParam,
}

impl Default for TrackParams {
    fn default() -> Self {
        Self {
            role: IntParam::new("Role", 0, IntRange::Linear { min: 0, max: ROLES.len() as i32 - 1 })
                .with_value_to_string(Arc::new(|v| ROLES.get(v as usize).unwrap_or(&"?").to_string()))
                .with_string_to_value(Arc::new(|s| {
                    let trimmed = s.trim();
                    ROLES
                        .iter()
                        .position(|r| r.eq_ignore_ascii_case(trimmed))
                        .map(|i| i as i32)
                        .or_else(|| trimmed.parse::<i32>().ok())
                })),
            send: BoolParam::new("Send", true),
        }
    }
}

pub struct NeuralTrackSend {
    params: Arc<TrackParams>,
    tone: ToneMeter,
    loudness: LoudnessMeter,
    link: Option<Link>,
    /// Claimed slot and its token, or `None` when the table is full or unavailable.
    slot: Option<(usize, u32)>,
    interval: usize,
    countdown: usize,
}

impl Default for NeuralTrackSend {
    fn default() -> Self {
        Self {
            params: Arc::new(TrackParams::default()),
            tone: ToneMeter::new(48_000.0),
            loudness: LoudnessMeter::new(48_000.0),
            link: None,
            slot: None,
            interval: 9_600,
            countdown: 9_600,
        }
    }
}

impl NeuralTrackSend {
    fn release(&mut self) {
        if let (Some(link), Some((slot, token))) = (&self.link, self.slot.take()) {
            link.table().release(slot, token);
        }
    }

    /// Publish one measurement at `now` (audio-thread safe: atomic-only over the mapped table).
    /// Claims a slot on demand if none is held, or re-claims once if the slot was taken over.
    fn publish_now(&mut self, now: u64) {
        let Some(link) = self.link.as_ref() else {
            return;
        };
        let (slot, token) = match self.slot {
            Some(claimed) => claimed,
            None => match link.table().claim(now) {
                Some(claimed) => {
                    self.slot = Some(claimed);
                    claimed
                }
                None => return,
            },
        };
        let role = self.params.role.value() as u32;
        let lufs = self.loudness.loudness_db();
        let tone = self.tone.snapshot().db;
        if !link.table().publish(slot, token, now, role, lufs, &tone) {
            // Taken over while presumed dead; try re-claiming immediately.
            self.slot = link.table().claim(now);
            if let Some((slot, token)) = self.slot {
                if !link.table().publish(slot, token, now, role, lufs, &tone) {
                    self.slot = None;
                }
            }
        }
    }
}

impl Drop for NeuralTrackSend {
    fn drop(&mut self) {
        self.release();
    }
}

impl Plugin for NeuralTrackSend {
    const NAME: &'static str = "Neural Track Send";
    const VENDOR: &'static str = "EON Audio";
    const URL: &'static str = "https://github.com/eefsowa-source/neural-track";
    const EMAIL: &'static str = "hello@eon.audio";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[AudioIOLayout {
        main_input_channels: NonZeroU32::new(2),
        main_output_channels: NonZeroU32::new(2),
        ..AudioIOLayout::const_default()
    }];

    type Editor = ();
    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn activate(
        &mut self,
        _layout: &AudioIOLayout,
        buffer_config: &BufferConfig,
        _context: &mut impl ActivateContext<Self>,
    ) -> bool {
        let sr = buffer_config.sample_rate;
        self.tone.set_sample_rate(sr);
        self.loudness.prepare(sr);
        self.interval = ((sr * PUBLISH_MS / 1000.0) as usize).max(1);
        self.countdown = self.interval;
        // Mapping happens here, off the audio thread. Without a table the plugin still passes
        // audio; it just has nowhere to send.
        if self.link.is_none() {
            self.link = Link::open(DEFAULT_NAME).ok();
        }
        if self.params.send.value() {
            if self.slot.is_none() {
                self.slot = self.link.as_ref().and_then(|l| l.table().claim(now_ms()));
            }
        } else {
            self.release();
        }
        true
    }

    fn deactivate(&mut self) {
        self.release();
    }

    fn reset(&mut self) {
        self.tone.reset();
        self.loudness.reset();
        self.countdown = self.interval;
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        _context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let sending = self.params.send.value();
        if !sending {
            self.release();
        }
        let channels = buffer.as_slice();
        if channels.len() < 2 {
            return ProcessStatus::Normal;
        }
        let (left, right) = (&channels[0], &channels[1]);
        for (&l, &r) in left.iter().zip(right.iter()) {
            let (l, r) = (if l.is_finite() { l } else { 0.0 }, if r.is_finite() { r } else { 0.0 });
            self.tone.process(l, r);
            self.loudness.process_sample(l, r);
            self.countdown -= 1;
            if self.countdown == 0 {
                self.countdown = self.interval;
                if sending {
                    self.publish_now(now_ms());
                }
            }
        }
        ProcessStatus::Normal
    }
}

impl ClapPlugin for NeuralTrackSend {
    const CLAP_ID: &'static str = "com.eonaudio.neural-track-send";
    const CLAP_DESCRIPTION: Option<&'static str> =
        Some("Measures a track and sends it to Neural Track for mix balance checks");
    const CLAP_MANUAL_URL: Option<&'static str> = Some(Self::URL);
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] =
        &[ClapFeature::AudioEffect, ClapFeature::Analyzer, ClapFeature::Stereo];
}

impl Vst3Plugin for NeuralTrackSend {
    const VST3_CLASS_ID: [u8; 16] = *b"EonNeuralSend001";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] =
        &[Vst3SubCategory::Fx, Vst3SubCategory::Analyzer, Vst3SubCategory::Stereo];
}

nice_export_clap!(NeuralTrackSend);
nice_export_vst3!(NeuralTrackSend);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn role_round_trips_by_name_and_index() {
        let params = TrackParams::default();
        assert!(params.send.value());
        for (i, &name) in ROLES.iter().enumerate() {
            let norm = params.role.string_to_normalized_value(name).expect(name);
            assert_eq!(params.role.preview_plain(norm), i as i32);
            assert_eq!(params.role.normalized_value_to_string(norm, true), name);
        }
        let by_idx = params.role.string_to_normalized_value("2").expect("index");
        assert_eq!(params.role.preview_plain(by_idx), 2);
    }

    #[test]
    fn send_off_releases_immediately_and_reclaims_when_re_enabled() {
        let name = format!("/nts-{}-toggle", std::process::id() % 100_000);
        neural_track_link::unlink(&name);
        let reader = Link::open(&name).unwrap();
        let mut plugin = NeuralTrackSend::default();
        plugin.link = Some(Link::open(&name).unwrap());
        let now = 4_000_000;
        plugin.publish_now(now);
        assert!(plugin.slot.is_some());
        assert_eq!(reader.table().live(now).count(), 1);

        // Turning Send off releases the slot immediately instead of lingering for STALE_MS.
        plugin.release();
        assert!(plugin.slot.is_none());
        assert_eq!(reader.table().live(now).count(), 0);

        // Another instance claims the freed slot while Send is off and keeps it alive past STALE_MS.
        let later = now + neural_track_link::STALE_MS + 500;
        let (other_slot, other_tok) = reader.table().claim(later).unwrap();
        assert!(reader.table().publish(other_slot, other_tok, later, 1, -16.0, &[0.0; 10]));

        // Turning Send back on re-claims a free slot and publishes cleanly.
        plugin.publish_now(later);
        assert!(plugin.slot.is_some());
        assert_ne!(plugin.slot.unwrap().0, other_slot);
        assert_eq!(reader.table().live(later).count(), 2);

        neural_track_link::unlink(&name);
    }
}
