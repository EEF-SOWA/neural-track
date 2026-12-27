//! GUI-side vectorscope (goniometer) data: the newest post-chain stereo samples, an automatic
//! display gain and the output's phase correlation. Drawing lives in `editor.rs`.

use crate::spectrum::silent;
use crate::Telemetry;
use std::sync::atomic::Ordering;

/// Samples drawn per frame: about 43 ms at 48 kHz, so each sample stays for two or three 60 fps
/// frames and fades with age (the afterglow).
pub(crate) const N: usize = 2048;
/// The display gain never boosts quiet material by more than this (30 dB).
const MAX_GAIN: f32 = 31.6;
/// The display gain rises by at most 12 dB per second and drops with a 50 ms time constant.
const RISE_DOUBLINGS_PER_S: f32 = 2.0;
const DROP_TAU: f32 = 0.05;
/// Correlation smoothing time constant (s).
const CORR_TAU: f32 = 0.3;

/// Screen position of one stereo sample on a unit scope: mid (L = R) points up, side (L = -R)
/// sideways, L on the upper-left diagonal and R on the upper-right one. A full-scale mono sample
/// reaches the edge (y = 1).
pub(crate) fn point(l: f32, r: f32) -> (f32, f32) {
    (0.5 * (r - l), 0.5 * (l + r))
}

pub(crate) struct Vectorscope {
    pub(crate) l: Vec<f32>,
    pub(crate) r: Vec<f32>,
    /// Display gain applied to `point`, 1.0..=MAX_GAIN.
    pub(crate) gain: f32,
    /// Smoothed phase correlation of the output, -1..=1. Held through silence.
    pub(crate) correlation: f32,
    /// Ring position of the last update; unchanged means the audio thread stopped.
    last_pos: usize,
}

impl Vectorscope {
    pub(crate) fn new() -> Self {
        Self {
            l: vec![0.0; N],
            r: vec![0.0; N],
            gain: 1.0,
            correlation: 0.0,
            last_pos: 0,
        }
    }

    /// Returns whether the picture is still changing.
    pub(crate) fn update(&mut self, t: &Telemetry, dt: f32) -> bool {
        let pos = t.scope_pos.load(Ordering::Acquire);
        let fresh = std::mem::replace(&mut self.last_pos, pos) != pos;
        t.scope_read_stereo(&mut self.l, &mut self.r);
        let before = (self.gain, self.correlation);
        self.analyze(dt);
        fresh && !(silent(&self.l) && silent(&self.r))
            || (self.gain - before.0).abs() > 1e-3 * self.gain
            || (self.correlation - before.1).abs() > 1e-3
    }

    fn analyze(&mut self, dt: f32) {
        let (mut peak, mut lr, mut ll, mut rr) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for (&l, &r) in self.l.iter().zip(&self.r) {
            let (x, y) = point(l, r);
            peak = peak.max(x.hypot(y));
            (lr, ll, rr) = (lr + l * r, ll + l * l, rr + r * r);
        }
        let target = if peak > 1e-6 { (0.9 / peak).clamp(1.0, MAX_GAIN) } else { MAX_GAIN };
        self.gain = if target < self.gain {
            self.gain + (1.0 - (-dt / DROP_TAU).exp()) * (target - self.gain)
        } else {
            target.min(self.gain * 2f32.powf(RISE_DOUBLINGS_PER_S * dt))
        };

        // Silence (below about -100 dBFS RMS) keeps the last reading instead of jumping to 0.
        let energy = (ll * rr).sqrt();
        if energy > 1e-10 * N as f32 {
            let instant = (lr / energy).clamp(-1.0, 1.0);
            let a = 1.0 - (-dt / CORR_TAU).exp();
            self.correlation += a * (instant - self.correlation);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(scope: &mut Vectorscope, frames: usize, f: impl Fn(usize) -> (f32, f32)) {
        let t = Telemetry::default();
        for i in 0..N {
            let (l, r) = f(i);
            t.scope_push(l, r);
        }
        for _ in 0..frames {
            scope.update(&t, 0.1);
        }
    }

    fn sine(i: usize) -> f32 {
        (std::f32::consts::TAU * 440.0 * i as f32 / 48_000.0).sin()
    }

    #[test]
    fn mono_points_up_side_points_sideways() {
        assert_eq!(point(1.0, 1.0), (0.0, 1.0));
        assert_eq!(point(1.0, -1.0), (-1.0, 0.0));
        let (x, y) = point(1.0, 0.0); // L only: upper left
        assert!(x < 0.0 && (x + y).abs() < 1e-6);
        let (x, y) = point(0.0, 1.0); // R only: upper right
        assert!(x > 0.0 && (x - y).abs() < 1e-6);
    }

    #[test]
    fn correlation_reads_plus_one_for_mono_and_minus_one_for_inverted() {
        let mut s = Vectorscope::new();
        feed(&mut s, 40, |i| (0.5 * sine(i), 0.5 * sine(i)));
        assert!(s.correlation > 0.99, "{}", s.correlation);
        feed(&mut s, 40, |i| (0.5 * sine(i), -0.5 * sine(i)));
        assert!(s.correlation < -0.99, "{}", s.correlation);
        let held = s.correlation;
        feed(&mut s, 10, |_| (0.0, 0.0));
        assert_eq!(s.correlation, held, "silence holds the last reading");
    }

    #[test]
    fn gain_fills_the_scope_drops_fast_and_rises_slowly() {
        let mut s = Vectorscope::new();
        feed(&mut s, 40, |i| (0.1 * sine(i), 0.1 * sine(i)));
        assert!((s.gain - 9.0).abs() < 0.1, "quiet mono fills 90 %: {}", s.gain);
        feed(&mut s, 1, |i| (0.9 * sine(i), 0.9 * sine(i)));
        assert!(s.gain > 1.5 && s.gain < 3.0, "one 100 ms frame gets most of the way: {}", s.gain);
        feed(&mut s, 10, |i| (0.9 * sine(i), 0.9 * sine(i)));
        assert!((s.gain - 1.0).abs() < 0.01, "loud material settles at 1: {}", s.gain);
        feed(&mut s, 1, |i| (0.1 * sine(i), 0.1 * sine(i)));
        let rise = 2f32.powf(RISE_DOUBLINGS_PER_S * 0.1);
        assert!((s.gain - rise).abs() < 0.01, "then it rises 12 dB/s: {}", s.gain);
    }
}
