//! Regression tests for `#13` (edge-triggered `await`), `#14` (`Ease::Back` rebase and
//! control/task races), and `#15` (`Task::reset` clearing `answer` with 0 allocs, non-finite
//! runtime `wait`/`opts.phase`/`dt`).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_script::ir::{CompiledScript, Expr, Stmt, Target};
use pck_script::runtime::{Event, Host, ObjectId, Runtime, SpawnOptions};
use pck_script::{compile, Ease};

struct Ready(bool);

impl Host for Ready {
    fn asset_ready(&mut self, _object: ObjectId, _asset: &str) -> bool {
        self.0
    }
    fn transport_ready(&mut self, _object: ObjectId, _from: &str, _to: &str) -> bool {
        self.0
    }
}

fn count_signals(events: &[Event], want: &str) -> usize {
    events
        .iter()
        .filter(|e| matches!(e, Event::Signal { name, .. } if name.as_ref() == want))
        .count()
}

#[test]
fn await_in_loop_and_sequence_consumes_signal_once_per_step() {
    // loop { await "sig"; signal "out"; } triggers once per step with "sig".
    let s = compile("timeline { loop { await \"sig\"; signal \"out\"; } }").unwrap();
    let mut rt = Runtime::new();
    let mut host = Ready(true);
    rt.spawn("o", "a", &s, SpawnOptions::default());

    rt.raise_signal("sig");
    rt.step(0.016, &mut host);
    assert_eq!(count_signals(&rt.drain_events(), "out"), 1);

    // Next step without signal does not trigger.
    rt.step(0.016, &mut host);
    assert_eq!(count_signals(&rt.drain_events(), "out"), 0);

    // Subsequent step with "sig" triggers once more.
    rt.raise_signal("sig");
    rt.step(0.016, &mut host);
    assert_eq!(count_signals(&rt.drain_events(), "out"), 1);

    // Sequential await of the same signal requires two distinct signaled steps.
    let seq =
        compile("timeline { await \"sig\"; signal \"first\"; await \"sig\"; signal \"second\"; }")
            .unwrap();
    let mut rt2 = Runtime::new();
    rt2.spawn("o", "a", &seq, SpawnOptions::default());
    rt2.raise_signal("sig");
    rt2.step(0.016, &mut host);
    let ev1 = rt2.drain_events();
    assert_eq!(count_signals(&ev1, "first"), 1);
    assert_eq!(count_signals(&ev1, "second"), 0);

    rt2.raise_signal("sig");
    rt2.step(0.016, &mut host);
    let ev2 = rt2.drain_events();
    assert_eq!(count_signals(&ev2, "second"), 1);
}

#[test]
fn await_distinct_signals_and_distinct_tasks_in_same_step() {
    // Sequential await of two distinct signals both visible in one step wakes both.
    let ab = compile("timeline { await \"a\"; await \"b\"; signal \"both\"; }").unwrap();
    let mut rt = Runtime::new();
    let mut host = Ready(true);
    rt.spawn("o", "x", &ab, SpawnOptions::default());
    rt.raise_signal("a");
    rt.raise_signal("b");
    rt.step(0.016, &mut host);
    assert_eq!(count_signals(&rt.drain_events(), "both"), 1);

    // Two par tasks + spawned child task + parent task all awaiting "go" in step 1 wake once;
    // parent's second await "go" waits until step 2.
    let par_spawn = compile(
        "timeline {
            par {
                { await \"go\"; signal \"p1\"; }
                { await \"go\"; signal \"p2\"; }
            }
            spawn { await \"go\"; signal \"child\"; }
            await \"go\";
            signal \"parent1\";
            await \"go\";
            signal \"parent2\";
        }",
    )
    .unwrap();
    let mut rt2 = Runtime::new();
    rt2.spawn("o", "x", &par_spawn, SpawnOptions::default());
    rt2.raise_signal("go");
    rt2.step(0.016, &mut host);
    let ev = rt2.drain_events();
    assert_eq!(count_signals(&ev, "p1"), 1);
    assert_eq!(count_signals(&ev, "p2"), 1);
    assert_eq!(count_signals(&ev, "child"), 1);
    assert_eq!(count_signals(&ev, "parent1"), 1);
    assert_eq!(count_signals(&ev, "parent2"), 0);

    rt2.raise_signal("go");
    rt2.step(0.016, &mut host);
    let ev2 = rt2.drain_events();
    assert_eq!(count_signals(&ev2, "parent2"), 1);
}

#[test]
fn await_handles_more_than_64_simultaneous_signals_and_matches_parallel_snapshot() {
    let s = compile("timeline { loop { await \"s070\"; signal \"hit\"; } }").unwrap();
    let make = |thresh: usize| {
        let mut rt = Runtime::new();
        rt.set_parallel_threshold(thresh);
        for i in 0..8 {
            rt.spawn(&format!("o{i}"), "a", &s, SpawnOptions::default());
        }
        rt
    };
    let mut seq = make(usize::MAX);
    let mut par = make(1);
    let mut h1 = Ready(true);
    let mut h2 = Ready(true);
    for rt in [&mut seq, &mut par] {
        for k in 0..80 {
            rt.raise_signal(&format!("s{k:03}"));
        }
    }
    seq.step(0.016, &mut h1);
    par.step(0.016, &mut h2);
    assert_eq!(count_signals(&seq.drain_events(), "hit"), 8);
    assert_eq!(count_signals(&par.drain_events(), "hit"), 8);
    assert_eq!(seq.snapshot(), par.snapshot());
}

#[test]
fn ease_back_rebase_during_overshoot_never_teleports() {
    let s = compile("timeline { tween position to vec3(10, 0, 0) over 1.0 ease back; }").unwrap();
    let mut rt = Runtime::new();
    let mut host = Ready(true);
    let id = rt.spawn("o", "a", &s, SpawnOptions::default());
    // Step into the Ease::Back overshoot region (x in (0.3702, 1.0) where f > 1.0).
    for _ in 0..75 {
        rt.step(0.01, &mut host);
    }
    assert!(rt.state(id).unwrap().position[0] > 10.0);
    assert!(rt.set_position(id, [4.0, 2.0, -1.0]));
    rt.step(0.001, &mut host);
    let p = rt.state(id).unwrap().position;
    assert!((p[0] - 4.0).abs() < 0.25 && (p[1] - 2.0).abs() < 0.1 && (p[2] + 1.0).abs() < 0.1);
    for _ in 0..30 {
        rt.step(0.01, &mut host);
    }
    assert_eq!(rt.state(id).unwrap().position, [10.0, 0.0, 0.0]);
}

#[test]
fn ease_back_set_position_near_zero_crossing_and_overshoot_never_teleports() {
    let s = compile("timeline { tween position to vec3(10, 0, 0) over 1.0 ease back; }").unwrap();
    let mut times = vec![
        0.369,
        0.370,
        0.3701,
        0.37015,
        0.370_153_76,
        0.37016,
        0.3702,
        0.371,
        0.372,
    ];
    for k in 0..=9 {
        times.push(0.5 + 0.05 * k as f32);
    }
    let drag = [4.0f32, 2.0, -1.0];
    for t in times {
        let mut rt = Runtime::new();
        let mut host = Ready(true);
        let id = rt.spawn("o", "a", &s, SpawnOptions::default());
        rt.step(t, &mut host);
        assert!(rt.set_position(id, drag));
        rt.step(0.001, &mut host);
        let after = rt.state(id).unwrap().position;
        let dx = after[0] - drag[0];
        let dy = after[1] - drag[1];
        let dz = after[2] - drag[2];
        let jump = (dx * dx + dy * dy + dz * dz).sqrt();
        let max_jump = if t <= 0.5 { 0.1 } else { 1.0 };
        assert!(
            jump.is_finite() && jump < max_jump,
            "teleport at t={t}: jump={jump}, after={after:?}"
        );
        for _ in 0..70 {
            rt.step(0.01, &mut host);
        }
        assert_eq!(
            rt.state(id).unwrap().position,
            [10.0, 0.0, 0.0],
            "failed to converge at t={t}"
        );
    }
}

#[test]
fn set_morph_cancels_running_and_waiting_morph_frames_and_guards_nan() {
    let s = compile("timeline { morph \"b\" over 1.0; signal \"after\"; }").unwrap();
    let mut rt = Runtime::new();
    let mut host = Ready(true);
    let id = rt.spawn("o", "a", &s, SpawnOptions::default());
    rt.step(0.25, &mut host);
    assert!((rt.state(id).unwrap().morph_t - 0.25).abs() < 1e-5);

    // Pinning via set_morph cancels running morph without reverting on later steps.
    assert!(rt.set_morph(id, Some("b"), 0.4));
    for _ in 0..10 {
        rt.step(0.2, &mut host);
        let st = rt.state(id).unwrap();
        assert_eq!(st.source, "a");
        assert_eq!(st.target.as_deref(), Some("b"));
        assert!((st.morph_t - 0.4).abs() < 1e-6);
    }
    // Timeline advanced past the cancelled morph to emit "after".
    assert_eq!(count_signals(&rt.drain_events(), "after"), 1);

    // NaN t must not complete the morph.
    let id_nan = rt.spawn("o2", "a", &s, SpawnOptions::default());
    assert!(rt.set_morph(id_nan, Some("b"), f32::NAN));
    let st_nan = rt.state(id_nan).unwrap();
    assert_eq!(st_nan.source, "a");
    assert_eq!(st_nan.target.as_deref(), Some("b"));
    assert_eq!(st_nan.morph_t, 0.0);

    // Waiting morph frame (host not ready) is also cancelled by set_morph(None).
    let mut not_ready = Ready(false);
    let id_wait = rt.spawn("o3", "a", &s, SpawnOptions::default());
    rt.step(0.05, &mut not_ready);
    assert!(rt.set_morph(id_wait, None, 0.0));
    rt.step(0.05, &mut host);
    let st_w = rt.state(id_wait).unwrap();
    assert_eq!(st_w.target, None);
    assert_eq!(count_signals(&rt.drain_events(), "after"), 1);
}

#[test]
fn set_param_and_set_transform_cancel_only_matching_tweens() {
    let s = compile(
        "param p0 = 0; param p1 = 0;
         timeline {
             par {
                 { tween p0 to 10 over 1.0; }
                 { tween p1 to 20 over 1.0; }
                 { tween position to vec3(10, 0, 0) over 1.0; }
                 { tween rotation to vec3(0, 90, 0) over 1.0; }
                 { tween density to 5 over 1.0; }
             }
         }",
    )
    .unwrap();
    let mut rt = Runtime::new();
    let mut host = Ready(true);
    let id = rt.spawn("o", "a", &s, SpawnOptions::default());
    rt.step(0.25, &mut host);

    assert!(rt.set_param(id, 0, [42.0; 4]));
    rt.step(0.25, &mut host);
    let st = rt.state(id).unwrap();
    assert_eq!(st.params[0][0], 42.0, "p0 tween must stay cancelled");
    assert!(
        (st.params[1][0] - 10.0).abs() < 1e-4,
        "p1 tween must continue"
    );
    assert!((st.position[0] - 5.0).abs() < 1e-4);

    assert!(rt.set_transform(id, [1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]));
    rt.step(0.5, &mut host);
    let st = rt.state(id).unwrap();
    assert_eq!(st.position, [1.0, 2.0, 3.0]);
    assert_eq!(st.rotation, [4.0, 5.0, 6.0]);
    assert_eq!(st.scale, [7.0, 8.0, 9.0]);
    assert_eq!(st.params[1][0], 20.0);
    assert_eq!(st.density, 5.0);
}

#[test]
fn recycled_task_does_not_reuse_stale_host_answer() {
    // Branch finishes load "a" (ready=true, step=1), returns to pool; next iteration asks load "a"
    // on a host that is now NOT ready (generation bumped) and must wait rather than passing immediately.
    struct FlipHost {
        ready: bool,
        generation: u64,
    }
    impl Host for FlipHost {
        fn asset_ready(&mut self, _object: ObjectId, _asset: &str) -> bool {
            self.ready
        }
        fn transport_ready(&mut self, _object: ObjectId, _from: &str, _to: &str) -> bool {
            self.ready
        }
        fn generation(&self) -> u64 {
            self.generation
        }
    }

    let s = compile(
        "timeline {
            loop {
                par { { load \"x\"; signal \"loaded\"; } }
                wait 0.1;
            }
        }",
    )
    .unwrap();
    let mut rt = Runtime::new();
    let mut host = FlipHost {
        ready: true,
        generation: 1,
    };
    rt.spawn("o", "a", &s, SpawnOptions::default());
    rt.step(0.05, &mut host);
    assert_eq!(count_signals(&rt.drain_events(), "loaded"), 1);

    // Make host unready, advance past wait 0.1 -> recycled task enters load "x".
    host.ready = false;
    host.generation = 2;
    rt.step(0.1, &mut host);
    assert_eq!(count_signals(&rt.drain_events(), "loaded"), 0);
}

#[test]
fn runtime_guards_non_finite_wait_tween_morph_speed_repeat_and_spawn_opts() {
    // Dynamic param expression producing Infinity at runtime.
    let dyn_wait = compile("param p = 1e30; timeline { wait p * p; signal \"never\"; }").unwrap();
    let mut rt = Runtime::new();
    let mut host = Ready(true);
    let id = rt.spawn(
        "o",
        "a",
        &dyn_wait,
        SpawnOptions {
            phase: f32::INFINITY,
            speed: f32::NAN,
            ..SpawnOptions::default()
        },
    );
    assert!(rt.local_time(id).unwrap().is_finite());
    assert_eq!(rt.state(id).unwrap().speed, 0.0);
    rt.step(f32::INFINITY, &mut host);
    assert!(rt.local_time(id).unwrap().is_finite());
    assert_eq!(count_signals(&rt.drain_events(), "never"), 0);

    // Hand-built scripts with infinite / NaN constant expressions fail their task cleanly.
    for stmt in [
        Stmt::Wait(Expr::constant([f32::INFINITY; 4])),
        Stmt::Wait(Expr::constant([f32::NAN; 4])),
        Stmt::Tween {
            target: Target::Density,
            to: Expr::constant([2.0; 4]),
            duration: Expr::constant([f32::INFINITY; 4]),
            ease: Ease::Linear,
        },
        Stmt::Morph {
            target: "b".to_string(),
            duration: Expr::constant([f32::INFINITY; 4]),
            ease: Ease::Linear,
        },
        Stmt::Repeat {
            count: Expr::constant([f32::INFINITY; 4]),
            body: vec![Stmt::Signal("never".to_string())],
        },
        Stmt::Speed(Expr::constant([f32::INFINITY; 4])),
    ] {
        let empty_point = compile("").unwrap().point;
        let cs = CompiledScript {
            params: Vec::new(),
            timeline: vec![stmt, Stmt::Signal("never".to_string())],
            point: empty_point,
        };
        let mut r = Runtime::new();
        let oid = r.spawn("o", "a", &cs, SpawnOptions::default());
        r.step(0.016, &mut host);
        assert!(r.state(oid).unwrap().finished);
        assert!(r.state(oid).unwrap().speed.is_finite());
        assert_eq!(count_signals(&r.drain_events(), "never"), 0);
    }
}
