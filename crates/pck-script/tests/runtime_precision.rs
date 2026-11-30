//! Time accounting is exact enough for long runs: the object clock follows its closed form, a
//! morph follows its analytic schedule over minutes, and exact multiples of the step complete on
//! the expected step in every cycle.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_script::compile;
use pck_script::runtime::{Event, Host, ObjectId, Runtime, SpawnOptions};

/// Host with everything ready.
struct Ready;

impl Host for Ready {
    fn asset_ready(&mut self, _object: ObjectId, _asset: &str) -> bool {
        true
    }
    fn transport_ready(&mut self, _object: ObjectId, _from: &str, _to: &str) -> bool {
        true
    }
}

const DT: f32 = 1.0 / 120.0;

#[test]
fn clock_and_morph_follow_their_closed_forms_over_twelve_thousand_steps() {
    let src = "param mult = 1.0; timeline { loop { wait 0.2; par { \
               { tween mult to 1.0 over 0.25 ease linear; } \
               { morph \"target\" over 1.0 ease linear; } } \
               morph \"source\" over 1.0 ease linear; set mult = 0.75; } }";
    let script = compile(src).unwrap();
    let (phase32, speed32) = (0.19f32, 1.625f32);
    let mut rt = Runtime::new();
    let opts = SpawnOptions {
        phase: phase32,
        speed: speed32,
        ..SpawnOptions::default()
    };
    let id = rt.spawn("o", "source", &script, opts);
    let (phase, speed, dt) = (f64::from(phase32), f64::from(speed32), f64::from(DT));
    // Schedule in object-local time: wait w, then the tween (0.25 s) and the morph to "target"
    // (1 s) in parallel, then the morph back (1 s), then `set mult = 0.75`; each statement
    // starts at the exact end of the previous one because leftover time is passed on.
    let w = f64::from(0.2f32);
    let period = w + 2.0;
    let mut host = Ready;
    let mut checked = 0;
    for n in 1..=12_000u32 {
        rt.step(DT, &mut host);
        let t = phase + f64::from(n) * dt * speed;
        if n % 1000 == 0 {
            let clock = rt.local_time(id).unwrap();
            assert!((clock - t).abs() < 1e-6, "step {n}: clock {clock} vs {t}");
            let shown = f64::from(rt.state(id).unwrap().time);
            assert!(
                (shown - t).abs() <= t * 1.2e-7,
                "step {n}: state.time {shown} vs {t}"
            );
        }
        if n % 60 != 7 {
            continue;
        }
        let cycle = (t / period).floor();
        let u = t - cycle * period;
        if [0.0, w, w + 1.0, period]
            .iter()
            .any(|b| (u - b).abs() < 1e-6)
        {
            continue;
        }
        let want = if u < w {
            0.0
        } else if u < w + 1.0 {
            u - w
        } else {
            u - w - 1.0
        };
        let s = rt.state(id).unwrap();
        let got = f64::from(s.morph_t);
        assert!(
            (got - want).abs() < 1e-7,
            "step {n}: morph_t {got} vs {want} (u = {u})"
        );
        assert_eq!(s.target.is_some(), u >= w, "step {n}: target at u = {u}");
        let want_mult = if cycle < 1.0 {
            1.0
        } else if u < w {
            0.75
        } else if u < w + 0.25 {
            0.75 + (u - w)
        } else {
            1.0
        };
        let mult = f64::from(s.params[0][0]);
        assert!(
            (mult - want_mult).abs() < 1e-6,
            "step {n}: mult {mult} vs {want_mult}"
        );
        checked += 1;
    }
    assert!(
        checked >= 150,
        "only {checked} samples were away from a boundary"
    );
}

#[test]
fn a_one_second_morph_completes_on_step_120_every_cycle() {
    let script =
        compile("timeline { loop { morph \"x\" over 1.0; morph \"y\" over 1.0; } }").unwrap();
    let mut rt = Runtime::new();
    rt.spawn("o", "y", &script, SpawnOptions::default());
    let mut host = Ready;
    let mut events = Vec::new();
    let mut completed = 0;
    for step in 1..=120_000u32 {
        rt.step(DT, &mut host);
        rt.drain_events_into(&mut events);
        let done = events
            .iter()
            .filter(|e| matches!(e, Event::MorphCompleted { .. }))
            .count();
        if done > 0 {
            assert_eq!(done, 1, "step {step}");
            assert_eq!(step % 120, 0, "a morph completed on step {step}");
            completed += 1;
        } else {
            assert_ne!(
                step % 120,
                0,
                "no morph completed on step {step} (completed so far: {completed})"
            );
        }
    }
    assert_eq!(completed, 1000);
}
