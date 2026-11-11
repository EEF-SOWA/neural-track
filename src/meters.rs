//! GUI-side meter ballistics: the audio thread publishes block peaks, this smooths them per frame
//! so the bars fall evenly and keeps a peak-hold marker.

/// Bars rise at once and fall at this rate.
const FALL_DB_PER_S: f32 = 24.0;
/// The hold marker stays for this long, then falls.
const HOLD_S: f32 = 1.5;
const HOLD_FALL_DB_PER_S: f32 = 12.0;
/// Gain reduction shows at once and recovers at this rate.
const GR_RELEASE_DB_PER_S: f32 = 12.0;
pub(crate) const FLOOR_DB: f32 = -60.0;

pub(crate) struct Meters {
    /// Displayed input and output peak levels (dBFS).
    pub(crate) level: [f32; 2],
    pub(crate) hold: [f32; 2],
    age: [f32; 2],
    /// Displayed limiter gain reduction (dB, <= 0).
    pub(crate) gr: f32,
}

impl Meters {
    pub(crate) fn new() -> Self {
        Self { level: [FLOOR_DB; 2], hold: [FLOOR_DB; 2], age: [0.0; 2], gr: 0.0 }
    }

    pub(crate) fn step(&mut self, in_db: f32, out_db: f32, gr_db: f32, dt: f32) {
        for (i, target) in [in_db, out_db].into_iter().enumerate() {
            self.level[i] = target.max(self.level[i] - FALL_DB_PER_S * dt).max(FLOOR_DB);
            if self.level[i] >= self.hold[i] {
                (self.hold[i], self.age[i]) = (self.level[i], 0.0);
            } else {
                self.age[i] += dt;
                if self.age[i] > HOLD_S {
                    self.hold[i] = (self.hold[i] - HOLD_FALL_DB_PER_S * dt).max(self.level[i]);
                }
            }
        }
        self.gr = gr_db.min(self.gr + GR_RELEASE_DB_PER_S * dt).min(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bars_rise_at_once_fall_evenly_and_the_hold_waits() {
        let mut m = Meters::new();
        m.step(-6.0, -3.0, -4.0, 0.1);
        assert_eq!((m.level, m.hold, m.gr), ([-6.0, -3.0], [-6.0, -3.0], -4.0));
        m.step(-140.0, -140.0, 0.0, 0.5);
        assert_eq!(m.level, [-18.0, -15.0]);
        assert_eq!(m.hold, [-6.0, -3.0], "held for 1.5 s");
        assert_eq!(m.gr, 0.0, "recovers 12 dB/s, never above 0");
        m.step(-140.0, -140.0, 0.0, 1.5);
        assert_eq!(m.level, [-54.0, -51.0]);
        assert_eq!(m.hold, [-24.0, -21.0], "then falls 12 dB/s");
        m.step(-140.0, -1.0, 0.0, 0.1);
        assert_eq!((m.level[1], m.hold[1]), (-1.0, -1.0), "a new peak takes over");
    }
}
