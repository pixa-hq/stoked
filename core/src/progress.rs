//! Tells whoever waits, on stderr, which step is running and how far it is.
use std::time::Instant;

/// One step of the work. Says so when it begins, then now and then while it lasts, ever more rarely.
pub struct Progress {
    what: String,
    begun: Instant,
    told: f64,
    wait: f64,
    spoke: bool,
}

impl Progress {
    /// `what` names the step and what it does: "fall: pieces fall and collide".
    pub fn new(what: impl Into<String>) -> Self {
        let what = what.into();
        eprintln!("{what} ...");
        Self { what, begun: Instant::now(), told: 0.0, wait: 5.0, spoke: false }
    }
    /// `n` of `m` frames are done.
    pub fn at(&mut self, n: usize, m: usize) {
        let now = self.begun.elapsed().as_secs_f64();
        if let Some(line) = self.line(now, n, m) {
            eprintln!("{line}");
        }
    }
    fn line(&mut self, now: f64, n: usize, m: usize) -> Option<String> {
        if now - self.told < self.wait || n >= m {
            return None;
        }
        (self.told, self.wait, self.spoke) = (now, (self.wait * 1.5).min(30.0), true);
        let left = if n > 0 {
            format!(", {:.0} s so far, about {:.0} s to go", now, now / n as f64 * (m - n) as f64)
        } else {
            String::new()
        };
        Some(format!("{}: frame {n} of {m}{left}", self.what))
    }
}
impl Drop for Progress {
    fn drop(&mut self) {
        if self.spoke {
            eprintln!("{}: {:.0} s", self.what, self.begun.elapsed().as_secs_f64());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn speaks_rarely_and_says_how_long_it_will_take() {
        let mut p = Progress::new("fall");
        assert_eq!(p.line(4.0, 10, 100), None);
        assert_eq!(p.line(6.0, 20, 100).unwrap(), "fall: frame 20 of 100, 6 s so far, about 24 s to go");
        assert_eq!(p.line(11.0, 40, 100), None);
        assert!(p.line(14.0, 50, 100).is_some());
        assert_eq!(p.line(90.0, 100, 100), None);
    }
}
