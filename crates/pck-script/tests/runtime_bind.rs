//! Runtime bindings: continuous `bind` targets, `bind morph`, `set_morph`/`set_param`/
//! `set_transform`, and bit-exact parallel versus sequential stepping with bindings installed.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_script::runtime::{Event, Host, ObjectId, Runtime, SpawnOptions};
use pck_script::{compile, CompiledScript};

/// Host whose answers are a switch.
struct Switch(bool);

impl Host for Switch {
    fn asset_ready(&mut self, _object: ObjectId, _asset: &str) -> bool {
        self.0
    }
    fn transport_ready(&mut self, _object: ObjectId, _from: &str, _to: &str) -> bool {
        self.0
    }
}

fn build(src: &str) -> CompiledScript {
    compile(src).unwrap_or_else(|e| panic!("compile failed: {e}\n{src}"))
}

fn spawn(rt: &mut Runtime, src: &str) -> ObjectId {
    rt.spawn("o", "a", &build(src), SpawnOptions::default())
}

fn count(events: &[Event], f: impl Fn(&Event) -> bool) -> usize {
    events.iter().filter(|e| f(e)).count()
}

#[test]
fn bind_rotation_follows_time_and_ignores_step_size() {
    let src = "timeline { bind rotation = vec3(0, 30 * time, 0); wait 100; }";
    let mut coarse = Runtime::new();
    let mut fine = Runtime::new();
    let a = spawn(&mut coarse, src);
    let b = spawn(&mut fine, src);
    let mut host = Switch(true);
    for k in 1..=3 {
        coarse.step(0.1, &mut host);
        for _ in 0..4 {
            fine.step(0.025, &mut host);
        }
        let t = 0.1 * k as f32;
        let (sa, sb) = (coarse.state(a).unwrap(), fine.state(b).unwrap());
        assert!(
            (sa.rotation[1] - 30.0 * sa.time).abs() < 1e-5,
            "{:?}",
            sa.rotation
        );
        assert!((sa.rotation[1] - 30.0 * t).abs() < 1e-4);
        assert!((sb.rotation[1] - sa.rotation[1]).abs() < 1e-4);
        assert_eq!(sa.rotation[0], 0.0);
        assert_eq!(sa.rotation[2], 0.0);
    }
}

#[test]
fn later_set_freezes_a_binding() {
    let src = "timeline { bind rotation = vec3(0, 30 * time, 0); wait 0.5; \
               set rotation = vec3(1, 2, 3); wait 100; }";
    let mut rt = Runtime::new();
    let id = spawn(&mut rt, src);
    let mut host = Switch(true);
    for _ in 0..4 {
        rt.step(0.1, &mut host);
    }
    assert!(rt.state(id).unwrap().rotation[1] > 10.0);
    for _ in 0..10 {
        rt.step(0.1, &mut host);
        assert_eq!(rt.state(id).unwrap().rotation, [1.0, 2.0, 3.0]);
    }
}

#[test]
fn bind_morph_waits_then_holds_the_expression() {
    let src = "timeline { bind morph \"b\" = 0.5 + 0.25 * sin(TAU * time / 2); wait 100; }";
    let dt = 1.0 / 120.0;
    let mut rt = Runtime::new();
    let id = spawn(&mut rt, src);
    let mut off = Switch(false);
    for _ in 0..5 {
        rt.step(dt, &mut off);
        let s = rt.state(id).unwrap();
        assert_eq!((s.target.as_deref(), s.morph_t), (None, 0.0));
    }
    let mut on = Switch(true);
    for _ in 0..40 {
        rt.step(dt, &mut on);
        let s = rt.state(id).unwrap();
        let want = 0.5 + 0.25 * (std::f32::consts::TAU * s.time / 2.0).sin();
        assert_eq!(s.target.as_deref(), Some("b"));
        assert!((s.morph_t - want).abs() < 1e-4, "{} vs {want}", s.morph_t);
        assert_eq!(s.source, "a");
    }
    let events = rt.drain_events();
    assert_eq!(
        count(&events, |e| matches!(e, Event::MorphCompleted { .. })),
        0
    );
    assert_eq!(
        count(
            &events,
            |e| matches!(e, Event::MorphStarted { to, .. } if &**to == "b")
        ),
        1
    );
    assert_eq!(
        count(&events, |e| matches!(e, Event::AssetRequested { .. })),
        1
    );
}

#[test]
fn bind_morph_expression_hits_known_values() {
    let src = "timeline { bind morph \"b\" = 0.5 + 0.25 * sin(TAU * time / 2); wait 100; }";
    let dt = 1.0 / 120.0;
    let mut rt = Runtime::new();
    let id = spawn(&mut rt, src);
    let mut host = Switch(true);
    for _ in 0..60 {
        rt.step(dt, &mut host);
    }
    assert!((rt.state(id).unwrap().morph_t - 0.75).abs() < 1e-5);
    for _ in 0..180 {
        rt.step(dt, &mut host);
    }
    assert!((rt.state(id).unwrap().morph_t - 0.5).abs() < 1e-4);
    assert!(rt.state(id).unwrap().morph_t < 1.0);
}

#[test]
fn a_morph_statement_replaces_the_morph_binding() {
    let src = "timeline { bind morph \"b\" = 0.5; wait 0.5; morph \"c\" over 1; }";
    let mut rt = Runtime::new();
    let id = spawn(&mut rt, src);
    let mut host = Switch(true);
    rt.step(0.25, &mut host);
    let s = rt.state(id).unwrap();
    assert_eq!((s.target.as_deref(), s.morph_t), (Some("b"), 0.5));
    rt.step(0.25, &mut host);
    let s = rt.state(id).unwrap();
    assert_eq!((s.target.as_deref(), s.morph_t), (Some("c"), 0.0));
    rt.step(0.5, &mut host);
    let s = rt.state(id).unwrap();
    assert_eq!((s.target.as_deref(), s.morph_t), (Some("c"), 0.5));
    rt.step(0.5, &mut host);
    let s = rt.state(id).unwrap();
    assert_eq!(
        (s.source.as_str(), s.target.as_deref(), s.morph_t),
        ("c", None, 0.0)
    );
    rt.step(0.5, &mut host);
    assert_eq!(rt.state(id).unwrap().target, None);
    let events = rt.drain_events();
    assert_eq!(
        count(
            &events,
            |e| matches!(e, Event::MorphCompleted { from, to, .. } if &**from == "a" && &**to == "c")
        ),
        1
    );
    assert_eq!(
        count(&events, |e| matches!(e, Event::MorphCompleted { .. })),
        1
    );
}

#[test]
fn set_morph_pins_completes_and_clears() {
    let mut rt = Runtime::new();
    let id = spawn(&mut rt, "");
    let mut host = Switch(false);
    assert!(rt.set_morph(id, Some("b"), 0.25));
    for _ in 0..3 {
        let s = rt.state(id).unwrap();
        assert_eq!((s.target.as_deref(), s.morph_t), (Some("b"), 0.25));
        rt.step(0.1, &mut host);
    }
    assert_eq!(rt.state(id).unwrap().morph_t, 0.25);
    assert!(rt.set_morph(id, Some("b"), 0.5));
    rt.step(0.1, &mut host);
    assert_eq!(rt.state(id).unwrap().morph_t, 0.5);
    let events = rt.drain_events();
    assert_eq!(
        count(&events, |e| matches!(e, Event::MorphStarted { .. })),
        1
    );

    assert!(rt.set_morph(id, Some("b"), 1.0));
    let s = rt.state(id).unwrap();
    assert_eq!(
        (s.source.as_str(), s.target.as_deref(), s.morph_t),
        ("b", None, 0.0)
    );
    rt.step(0.1, &mut host);
    assert_eq!(rt.state(id).unwrap().target, None);
    let events = rt.drain_events();
    assert_eq!(
        events,
        vec![Event::MorphCompleted {
            object: id,
            from: "a".into(),
            to: "b".into()
        }]
    );

    assert!(rt.set_morph(id, Some("c"), 0.75));
    assert_eq!(rt.state(id).unwrap().morph_t, 0.75);
    assert!(rt.set_morph(id, None, 0.0));
    rt.step(0.1, &mut host);
    let s = rt.state(id).unwrap();
    assert_eq!(
        (s.source.as_str(), s.target.as_deref(), s.morph_t),
        ("b", None, 0.0)
    );
    assert!(!rt.set_morph(ObjectId(99), None, 0.0));
}

#[test]
fn set_param_and_transform_drop_their_bindings() {
    let src =
        "param p = 0; timeline { bind p = time; bind position = vec3(time, 0, 0); wait 100; }";
    let mut rt = Runtime::new();
    let id = spawn(&mut rt, src);
    let mut host = Switch(true);
    rt.step(0.5, &mut host);
    assert!((rt.state(id).unwrap().params[0][0] - 0.5).abs() < 1e-6);
    assert!(rt.set_param(id, 0, [7.0, 0.0, 0.0, 0.0]));
    assert!(rt.set_transform(id, [1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [2.0; 3]));
    assert!(!rt.set_param(id, 8, [0.0; 4]));
    assert!(!rt.set_param(ObjectId(5), 0, [0.0; 4]));
    for _ in 0..3 {
        rt.step(0.5, &mut host);
    }
    let s = rt.state(id).unwrap();
    assert_eq!(s.params[0][0], 7.0);
    assert_eq!(
        (s.position, s.rotation, s.scale),
        ([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [2.0; 3])
    );
}

fn varied(i: usize) -> CompiledScript {
    build(&format!(
        "param p = 0; timeline {{ bind rotation = vec3(time * {a}, 0, p); \
         bind morph \"b\" = 0.5 + 0.4 * sin(time * {b}); wait {w}; set p = {i}; \
         wait 0.2; bind p = time * {a}; wait 0.3; bind morph \"c\" = 0.25; }}",
        a = 3 + i % 5,
        b = 1 + i % 4,
        w = 0.1 + 0.02 * (i % 7) as f32,
    ))
}

#[test]
fn bindings_are_byte_identical_across_parallel_and_sequential() {
    let make = |threshold: usize| {
        let mut rt = Runtime::new();
        rt.set_parallel_threshold(threshold);
        for i in 0..64 {
            rt.spawn("o", "a", &varied(i), SpawnOptions::default());
        }
        rt
    };
    let mut par = make(1);
    let mut seq = make(usize::MAX);
    let mut host = Switch(true);
    let mut host2 = Switch(true);
    let mut last = Vec::new();
    for k in 0..200 {
        let dt = 0.004 + 0.001 * (k % 5) as f32;
        par.step(dt, &mut host);
        seq.step(dt, &mut host2);
        let snap = par.snapshot();
        assert!(snap == seq.snapshot(), "diverged at step {k}");
        assert!(snap != last);
        last = snap;
    }
    let s = par.state(ObjectId(3)).unwrap();
    assert!(s.rotation[0] > 0.0 && s.target.is_some());
}

#[test]
fn set_position_rebases_a_position_tween_and_keeps_rotation_running() {
    let src = "timeline { par { { tween position to vec3(10, 0, 0) over 1.0 ease linear; } \
               { tween rotation to vec3(0, 90, 0) over 1.0 ease linear; } } }";
    let mut rt = Runtime::new();
    let id = spawn(&mut rt, src);
    let mut host = Switch(true);
    rt.step(0.25, &mut host);
    assert!((rt.state(id).unwrap().position[0] - 2.5).abs() < 1e-5);
    assert!(rt.set_position(id, [5.0, 1.0, 0.0]));
    assert_eq!(rt.state(id).unwrap().position, [5.0, 1.0, 0.0]);
    assert!((rt.state(id).unwrap().rotation[1] - 22.5).abs() < 1e-4);
    // No jump: a tiny step moves the position by a tiny amount only.
    rt.step(0.001, &mut host);
    let p = rt.state(id).unwrap().position;
    assert!(
        (p[0] - 5.0).abs() < 0.01 && (p[1] - 1.0).abs() < 0.01,
        "{p:?}"
    );
    rt.step(0.249, &mut host);
    let s = rt.state(id).unwrap();
    // Halfway through, the tween has covered a third of the way from (5, 1, 0) to (10, 0, 0)
    // in the time that was left (0.75 s) over 0.25 s.
    assert!(
        (s.position[0] - (5.0 + 5.0 / 3.0)).abs() < 1e-4,
        "{:?}",
        s.position
    );
    assert!((s.position[1] - (1.0 - 1.0 / 3.0)).abs() < 1e-4);
    assert!(
        (s.rotation[1] - 45.0).abs() < 1e-3,
        "rotation keeps running: {:?}",
        s.rotation
    );
    rt.step(0.5, &mut host);
    let s = rt.state(id).unwrap();
    assert_eq!(s.position, [10.0, 0.0, 0.0]);
    assert_eq!(s.rotation[1], 90.0);
}

#[test]
fn set_position_on_an_idle_object_sticks_and_later_tweens_start_from_it() {
    let mut rt = Runtime::new();
    let idle = spawn(&mut rt, "");
    let mut host = Switch(true);
    assert!(rt.set_position(idle, [1.0, 2.0, 3.0]));
    for _ in 0..5 {
        rt.step(0.1, &mut host);
        assert_eq!(rt.state(idle).unwrap().position, [1.0, 2.0, 3.0]);
    }
    assert!(!rt.set_position(ObjectId(77), [0.0; 3]));

    let later = spawn(
        &mut rt,
        "timeline { wait 0.5; tween position to vec3(1, 0, 0) over 1.0 ease linear; }",
    );
    rt.step(0.25, &mut host);
    assert!(rt.set_position(later, [3.0, 0.0, 0.0]));
    rt.step(0.25, &mut host);
    rt.step(0.5, &mut host);
    let x = rt.state(later).unwrap().position[0];
    assert!(
        (x - 2.0).abs() < 1e-5,
        "tween started from the dropped position: {x}"
    );
}
