//! Closed-form schedule of a D(K) object, written from the recipe and the timeline semantics
//! of the architecture, not from the script runtime.
//!
//! Object `i` loops: wait `w = (1 + i mod 13) / 120`, then in parallel tween `mult` from .75 to 1
//! over .25 and morph forward over 1, then morph back over 1, then `mult = .75`. The morph waits
//! for the target asset and transport; the suite delivers both before the first stepped second
//! (warm-up with `dt = 0`), so the first forward morph begins at local time `max(w, phase)`:
//! an object whose phase passes `w` during the spawn pre-advance finds the morph blocked and
//! starts it as soon as the host answers, at its spawn-time local clock. Later cycles start
//! exactly `w` after the previous cycle ended.

/// Timeline constants of one object.
#[derive(Clone, Copy, Debug)]
pub(super) struct Timeline {
    /// `(1 + i mod 13) / 120` local seconds.
    pub wait: f64,
    /// Local clock offset (`i / K`).
    pub phase: f64,
    /// Local clock speed (`1 + (i mod 7) / 8`).
    pub speed: f64,
}

impl Timeline {
    /// The recipe constants of object `i` of `k` (values rounded to f32 exactly as the scene
    /// file and the script literal carry them).
    pub fn of(i: u32, k: u32) -> Self {
        Self {
            wait: f64::from((1 + i % 13) as f32 / 120.0),
            phase: f64::from(i as f32 / k as f32),
            speed: f64::from(1.0 + (i % 7) as f32 / 8.0),
        }
    }

    /// Local time after `steps` steps of `dt` seconds, of which `paused` were paused.
    pub fn local_time(&self, steps: u64, paused: u64, dt: f64) -> f64 {
        self.phase + self.speed * dt * (steps - paused.min(steps)) as f64
    }
}

/// Where the object is in its loop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Stage {
    /// Showing the source, not morphing.
    Idle,
    /// Morphing source -> target at this `t`.
    Forward(f64),
    /// Morphing target -> source at this `t`.
    Back(f64),
}

/// The scheduled state at one local time.
#[derive(Clone, Copy, Debug)]
pub(super) struct Expected {
    /// Loop stage.
    pub stage: Stage,
    /// Colour multiplier `mult`.
    pub mult: f64,
    /// Distance in local seconds to the nearest stage boundary.
    pub margin: f64,
}

/// The scheduled state of an object at local time `tau`.
pub(super) fn expected(tl: &Timeline, tau: f64) -> Expected {
    let mut prev_end = f64::NEG_INFINITY;
    let (mut par_start, mut morph_start) = (tl.wait, tl.wait.max(tl.phase));
    loop {
        let end = morph_start + 2.0;
        let tween = |tau: f64| 0.75 + 0.25 * ((tau - par_start) / 0.25).clamp(0.0, 1.0);
        let margin = [prev_end, morph_start, morph_start + 1.0, end]
            .iter()
            .map(|b| (tau - b).abs())
            .fold(f64::INFINITY, f64::min);
        if tau < morph_start {
            let mult = if tau < par_start { 0.75 } else { tween(tau) };
            return Expected {
                stage: Stage::Idle,
                mult,
                margin,
            };
        }
        if tau < morph_start + 1.0 {
            return Expected {
                stage: Stage::Forward(tau - morph_start),
                mult: tween(tau),
                margin,
            };
        }
        if tau < end {
            return Expected {
                stage: Stage::Back(tau - morph_start - 1.0),
                mult: 1.0,
                margin,
            };
        }
        prev_end = end;
        par_start = end + tl.wait;
        morph_start = par_start;
    }
}
