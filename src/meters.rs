//! GUI-side meter ballistics: the audio thread publishes block peaks, this smooths them per frame
//! so the bars glide instead of stepping, and keeps a peak-hold marker with the true peak.

/// Bars rise with this time constant (s) and fall at `FALL_DB_PER_S`.
const RISE_TAU: f32 = 0.03;
const FALL_DB_PER_S: f32 = 24.0;
/// The hold marker stays for this long, then falls.
const HOLD_S: f32 = 1.5;
const HOLD_FALL_DB_PER_S: f32 = 12.0;
/// Gain reduction recovers at this rate.
const GR_RELEASE_DB_PER_S: f32 = 12.0;
pub(crate) const FLOOR_DB: f32 = -60.0;

pub(crate) struct Meters {
    /// Displayed input and output levels (dBFS), smoothed.
    pub(crate) level: [f32; 2],
    /// Highest published peak, unsmoothed: the readout.
    pub(crate) hold: [f32; 2],
    age: [f32; 2],
    /// Displayed limiter gain reduction (dB, <= 0).
    pub(crate) gr: f32,
}

impl Meters {
    pub(crate) fn new() -> Self {
        Self { level: [FLOOR_DB; 2], hold: [FLOOR_DB; 2], age: [0.0; 2], gr: 0.0 }
    }

    /// Returns whether anything on screen is still moving.
    pub(crate) fn step(&mut self, in_db: f32, out_db: f32, gr_db: f32, dt: f32) -> bool {
        let before = [self.level[0], self.level[1], self.hold[0], self.hold[1], self.gr];
        let rise = 1.0 - (-dt / RISE_TAU).exp();
        for (i, target) in [in_db, out_db].into_iter().enumerate() {
            let target = target.max(FLOOR_DB);
            let cur = self.level[i];
            self.level[i] = if target > cur {
                cur + rise * (target - cur)
            } else {
                target.max(cur - FALL_DB_PER_S * dt)
            };
            if target >= self.hold[i] {
                (self.hold[i], self.age[i]) = (target, 0.0);
            } else {
                self.age[i] += dt;
                if self.age[i] > HOLD_S {
                    self.hold[i] = (self.hold[i] - HOLD_FALL_DB_PER_S * dt).max(self.level[i]);
                }
            }
        }
        self.gr = if gr_db < self.gr {
            self.gr + rise * (gr_db - self.gr)
        } else {
            gr_db.min(self.gr + GR_RELEASE_DB_PER_S * dt)
        }
        .min(0.0);
        let after = [self.level[0], self.level[1], self.hold[0], self.hold[1], self.gr];
        // A hold marker above its bar is waiting to fall, even while nothing moves.
        before.iter().zip(after).any(|(a, b)| (a - b).abs() > 1e-3)
            || (0..2).any(|i| self.hold[i] - self.level[i] > 0.01)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: [f32; 2], b: [f32; 2]) -> bool {
        (a[0] - b[0]).abs() < 0.01 && (a[1] - b[1]).abs() < 0.01
    }

    #[test]
    fn bars_glide_up_fall_evenly_and_the_hold_keeps_the_true_peak() {
        let mut m = Meters::new();
        m.step(-6.0, -3.0, -4.0, 0.016);
        assert!(m.level[0] > -45.0 && m.level[0] < -20.0, "one frame is part of the way: {:?}", m.level);
        assert_eq!(m.hold, [-6.0, -3.0], "the hold marker has the peak at once");
        for _ in 0..20 {
            m.step(-6.0, -3.0, -4.0, 0.016);
        }
        assert!(near(m.level, [-6.0, -3.0]) && (m.gr + 4.0).abs() < 0.01, "{:?} {}", m.level, m.gr);
        m.step(-140.0, -140.0, 0.0, 0.5);
        assert!(near(m.level, [-18.0, -15.0]), "{:?}", m.level);
        assert_eq!(m.hold, [-6.0, -3.0], "held for 1.5 s");
        assert_eq!(m.gr, 0.0, "recovers 12 dB/s, never above 0");
        m.step(-140.0, -140.0, 0.0, 1.5);
        assert!(near(m.level, [-54.0, -51.0]), "{:?}", m.level);
        assert_eq!(m.hold, [-24.0, -21.0], "then falls 12 dB/s");
        m.step(-140.0, -1.0, 0.0, 0.016);
        assert_eq!(m.hold[1], -1.0, "a new peak takes over");
    }
}
