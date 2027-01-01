//! Frames and seconds.
use serde::{Deserialize, Serialize};

/// Exact rational frame rate, serialized as `[numerator, denominator]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fps(pub u32, pub u32);

/// Maps host frames to shot seconds. Frame `start` is centered at zero.
#[derive(Clone, Copy, Debug)]
pub struct Clock {
    pub fps: Fps,
    pub start: i32,
}

impl Clock {
    /// The time of a frame; the first one is at 0.
    pub fn seconds(&self, frame: f64) -> f64 {
        (frame - self.start as f64) * self.fps.1 as f64 / self.fps.0 as f64
    }
    /// The frame at a time; the way back from `seconds`.
    pub fn frame(&self, seconds: f64) -> f64 {
        seconds * self.fps.0 as f64 / self.fps.1 as f64 + self.start as f64
    }
    /// How long one frame lasts.
    pub fn frame_seconds(&self) -> f64 {
        self.fps.1 as f64 / self.fps.0 as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ntsc_round_trip() {
        let c = Clock { fps: Fps(24000, 1001), start: 1001 };
        assert_eq!(c.seconds(1001.0), 0.0);
        assert!((c.seconds(1025.0) - 1.001).abs() < 1e-12);
        assert!((c.frame(c.seconds(1024.25)) - 1024.25).abs() < 1e-9);
    }
}
