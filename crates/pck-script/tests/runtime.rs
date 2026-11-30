//! Runtime behavior: time budgeting, tweens, morph gating, par/spawn, signals, independence,
//! speed/pause/phase and bit-exact determinism between parallel and sequential stepping.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_script::runtime::{Event, Host, ObjectId, ObjectState, Runtime, SpawnOptions};
use pck_script::{compile, CompiledScript, Ease, Expr, ParamDecl, PointProgram, Stmt, Target, Ty};

fn c(v: f32) -> Expr {
    Expr::constant([v; 4])
}

fn script(params: usize, timeline: Vec<Stmt>) -> CompiledScript {
    CompiledScript {
        params: (0..params)
            .map(|i| ParamDecl {
                name: format!("p{i}"),
                ty: Ty::Scalar,
                default: [0.0; 4],
            })
            .collect(),
        timeline,
        point: PointProgram {
            code: Vec::new(),
            pool: Vec::new(),
            shape_hash: 0,
            uses_b: false,
            reads_time: false,
            bound: 0.0,
        },
    }
}

fn set(i: u8, v: f32) -> Stmt {
    Stmt::Set {
        target: Target::Param(i),
        value: c(v),
    }
}

fn wait(s: f32) -> Stmt {
    Stmt::Wait(c(s))
}

fn tween(target: Target, to: [f32; 4], d: f32, ease: Ease) -> Stmt {
    Stmt::Tween {
        target,
        to: Expr::constant(to),
        duration: c(d),
        ease,
    }
}

/// Host whose answers are a switch.
struct Switch {
    ready: bool,
    asked: usize,
}

impl Host for Switch {
    fn asset_ready(&mut self, _object: ObjectId, _asset: &str) -> bool {
        self.asked += 1;
        self.ready
    }
    fn transport_ready(&mut self, _object: ObjectId, _from: &str, _to: &str) -> bool {
        self.ready
    }
}

fn ready() -> Switch {
    Switch {
        ready: true,
        asked: 0,
    }
}

fn p(rt: &Runtime, id: ObjectId, i: usize) -> f32 {
    rt.state(id).unwrap().params[i][0]
}

#[test]
fn wait_then_set_does_not_depend_on_step_size() {
    let s = script(1, vec![wait(0.5), set(0, 1.0)]);
    let mut host = ready();
    let mut a = Runtime::new();
    let ida = a.spawn("a", "x", &s, SpawnOptions::default());
    // Five steps of 0.1 s consume exactly the 0.5 s wait, so the set runs on step 5, not before.
    for k in 1..=6 {
        a.step(0.1, &mut host);
        let want = if k < 5 { 0.0 } else { 1.0 };
        assert_eq!(p(&a, ida, 0), want, "after step {k}");
    }
    let mut b = Runtime::new();
    let idb = b.spawn("a", "x", &s, SpawnOptions::default());
    for dt in [0.2, 0.1, 0.3] {
        b.step(dt, &mut host);
    }
    let mut sa = a.state(ida).unwrap().clone();
    let mut sb = b.state(idb).unwrap().clone();
    assert!((sa.time - sb.time).abs() < 1e-5);
    sa.time = 0.0;
    sb.time = 0.0;
    assert_eq!(sa, sb);
    assert!(sa.finished);
}

#[test]
fn linear_tween_hits_expected_values_and_ends_exactly() {
    let s = script(
        0,
        vec![tween(
            Target::Position,
            [1.0, 2.0, 3.0, 0.0],
            1.0,
            Ease::Linear,
        )],
    );
    let mut rt = Runtime::new();
    let id = rt.spawn("o", "x", &s, SpawnOptions::default());
    let mut host = ready();
    rt.step(0.25, &mut host);
    let pos = rt.state(id).unwrap().position;
    for (got, want) in pos.iter().zip([0.25, 0.5, 0.75]) {
        assert!((got - want).abs() < 1e-6, "{pos:?}");
    }
    for _ in 0..3 {
        rt.step(0.25, &mut host);
    }
    assert_eq!(rt.state(id).unwrap().position, [1.0, 2.0, 3.0]);
}

#[test]
fn quintic_tween_midpoint_factor_is_one_half() {
    let s = script(
        0,
        vec![tween(
            Target::Position,
            [2.0, 4.0, 6.0, 0.0],
            1.0,
            Ease::Quintic,
        )],
    );
    let mut rt = Runtime::new();
    let id = rt.spawn("o", "x", &s, SpawnOptions::default());
    rt.step(0.5, &mut ready());
    let pos = rt.state(id).unwrap().position;
    for (got, want) in pos.iter().zip([1.0, 2.0, 3.0]) {
        assert!((got - want).abs() < 1e-6, "{pos:?}");
    }
}

#[test]
fn leftover_time_flows_into_the_next_statement() {
    let s = script(
        0,
        vec![
            wait(0.25),
            tween(Target::Density, [2.0; 4], 0.5, Ease::Linear),
        ],
    );
    let mut rt = Runtime::new();
    let id = rt.spawn("o", "x", &s, SpawnOptions::default());
    rt.step(0.5, &mut ready());
    assert!((rt.state(id).unwrap().density - 1.5).abs() < 1e-6);
}

#[test]
fn morph_waits_for_host_then_runs_and_swaps_source() {
    let morph = Stmt::Morph {
        target: "b".into(),
        duration: c(1.0),
        ease: Ease::Linear,
    };
    let mut rt = Runtime::new();
    let m = rt.spawn("m", "a", &script(0, vec![morph]), SpawnOptions::default());
    let other = rt.spawn(
        "o",
        "x",
        &script(
            0,
            vec![tween(Target::Density, [11.0; 4], 10.0, Ease::Linear)],
        ),
        SpawnOptions::default(),
    );
    let mut host = Switch {
        ready: false,
        asked: 0,
    };
    for k in 1..=5 {
        rt.step(0.1, &mut host);
        let s = rt.state(m).unwrap();
        assert_eq!(s.morph_t, 0.0);
        assert!(s.target.is_none());
        assert_eq!(s.source, "a");
        assert!((s.time - 0.1 * k as f32).abs() < 1e-5);
        assert!((rt.state(other).unwrap().density - (1.0 + 0.1 * k as f32)).abs() < 1e-4);
    }
    assert!(host.asked >= 4, "host is asked every step while waiting");
    host.ready = true;
    let mut saw_running = false;
    for _ in 0..30 {
        rt.step(0.1, &mut host);
        let s = rt.state(m).unwrap();
        assert!((0.0..1.0).contains(&s.morph_t), "morph_t {}", s.morph_t);
        if s.target.is_some() {
            saw_running = true;
            assert_eq!(s.target.as_deref(), Some("b"));
        }
    }
    assert!(saw_running);
    let s = rt.state(m).unwrap();
    assert_eq!(s.source, "b");
    assert_eq!(s.target, None);
    assert_eq!(s.morph_t, 0.0);
    let events = rt.drain_events();
    let count = |f: &dyn Fn(&Event) -> bool| events.iter().filter(|e| f(e)).count();
    assert_eq!(
        count(
            &|e| matches!(e, Event::MorphStarted { object, from, to } if *object == m && &**from == "a" && &**to == "b")
        ),
        1
    );
    assert_eq!(
        count(
            &|e| matches!(e, Event::MorphCompleted { object, from, to } if *object == m && &**from == "a" && &**to == "b")
        ),
        1
    );
    assert_eq!(
        count(&|e| matches!(e, Event::AssetRequested { asset, .. } if &**asset == "b")),
        1
    );
}

#[test]
fn morph_progress_follows_the_ease_curve() {
    let morph = Stmt::Morph {
        target: "b".into(),
        duration: c(1.0),
        ease: Ease::In,
    };
    let mut rt = Runtime::new();
    let m = rt.spawn("m", "a", &script(0, vec![morph]), SpawnOptions::default());
    let mut host = ready();
    rt.step(0.5, &mut host);
    assert!((rt.state(m).unwrap().morph_t - 0.25).abs() < 1e-6);
    rt.step(0.5, &mut host);
    assert_eq!(rt.state(m).unwrap().source, "b");
}

#[test]
fn par_joins_on_the_slowest_branch_and_spawn_detaches() {
    let par = script(
        1,
        vec![
            Stmt::Par(vec![vec![wait(1.0)], vec![wait(2.0)]]),
            set(0, 1.0),
        ],
    );
    let mut rt = Runtime::new();
    let a = rt.spawn("par", "x", &par, SpawnOptions::default());
    let sp = script(
        2,
        vec![Stmt::Spawn(vec![wait(1.0), set(0, 1.0)]), set(1, 1.0)],
    );
    let b = rt.spawn("spawn", "x", &sp, SpawnOptions::default());
    let mut host = ready();
    for k in 1..=4 {
        rt.step(0.5, &mut host);
        assert_eq!(
            p(&rt, a, 0),
            if k < 4 { 0.0 } else { 1.0 },
            "par at step {k}"
        );
        assert_eq!(p(&rt, b, 1), 1.0, "spawn continues immediately");
        assert_eq!(
            p(&rt, b, 0),
            if k < 2 { 0.0 } else { 1.0 },
            "spawned task at step {k}"
        );
    }
}

#[test]
fn par_leftover_is_the_smallest_among_branches() {
    let s = script(
        0,
        vec![
            Stmt::Par(vec![vec![wait(0.1)], vec![wait(0.3)]]),
            tween(Target::Density, [2.0; 4], 1.0, Ease::Linear),
        ],
    );
    let mut rt = Runtime::new();
    let id = rt.spawn("o", "x", &s, SpawnOptions::default());
    rt.step(0.5, &mut ready());
    assert!((rt.state(id).unwrap().density - 1.2).abs() < 1e-5);
}

#[test]
fn repeat_tween_accumulates_and_empty_loop_does_not_hang() {
    let src = "param p = 0; timeline { repeat 3 { tween p to p + 1 over 0.1; } }";
    let compiled = compile(src).unwrap();
    let mut rt = Runtime::new();
    let id = rt.spawn("r", "x", &compiled, SpawnOptions::default());
    let mut host = ready();
    for _ in 0..10 {
        rt.step(0.05, &mut host);
    }
    assert!((p(&rt, id, 0) - 3.0).abs() < 1e-5);
    assert!(rt.state(id).unwrap().finished);

    let by_hand = script(
        1,
        vec![Stmt::Repeat {
            count: c(2.4),
            body: vec![
                Stmt::Set {
                    target: Target::Param(0),
                    value: c(5.0),
                },
                wait(0.1),
            ],
        }],
    );
    let hid = rt.spawn("h", "x", &by_hand, SpawnOptions::default());
    for _ in 0..10 {
        rt.step(0.05, &mut host);
    }
    assert!(rt.state(hid).unwrap().finished);

    let spin = script(1, vec![Stmt::Loop(Vec::new())]);
    let lid = rt.spawn("l", "x", &spin, SpawnOptions::default());
    rt.step(0.1, &mut host);
    rt.step(0.1, &mut host);
    let s = rt.state(lid).unwrap();
    assert!(!s.finished);
    assert!((s.time - 0.2).abs() < 1e-5);
}

#[test]
fn signal_is_visible_on_the_following_step_only() {
    let mut rt = Runtime::new();
    let waiter = rt.spawn(
        "w",
        "x",
        &script(1, vec![Stmt::Await("go".into()), set(0, 1.0)]),
        SpawnOptions::default(),
    );
    let sender = rt.spawn(
        "s",
        "x",
        &script(0, vec![wait(0.3), Stmt::Signal("go".into())]),
        SpawnOptions::default(),
    );
    let mut host = ready();
    for _ in 0..3 {
        rt.step(0.1, &mut host);
        assert_eq!(p(&rt, waiter, 0), 0.0);
    }
    let signals = rt
        .drain_events()
        .into_iter()
        .filter(
            |e| matches!(e, Event::Signal { object, name } if *object == sender && &**name == "go"),
        )
        .count();
    assert_eq!(signals, 1);
    rt.step(0.1, &mut host);
    assert_eq!(p(&rt, waiter, 0), 1.0);
}

#[test]
fn external_signal_works_and_paused_objects_miss_it() {
    let aw = script(1, vec![Stmt::Await("go".into()), set(0, 1.0)]);
    let mut rt = Runtime::new();
    let live = rt.spawn("live", "x", &aw, SpawnOptions::default());
    let paused = rt.spawn("paused", "x", &aw, SpawnOptions::default());
    let mut host = ready();
    rt.step(0.1, &mut host);
    assert!(rt.set_paused(paused, true));
    rt.raise_signal("go");
    rt.step(0.1, &mut host);
    assert_eq!(p(&rt, live, 0), 1.0);
    assert_eq!(p(&rt, paused, 0), 0.0);
    rt.set_paused(paused, false);
    for _ in 0..3 {
        rt.step(0.1, &mut host);
    }
    assert_eq!(
        p(&rt, paused, 0),
        0.0,
        "the signal was gone when it resumed"
    );
}

#[test]
fn speed_scales_time_and_pause_freezes_it() {
    let s = script(1, vec![wait(1.0), set(0, 1.0)]);
    let mut rt = Runtime::new();
    let fast = rt.spawn(
        "fast",
        "x",
        &s,
        SpawnOptions {
            phase: 0.0,
            speed: 2.0,
            ..SpawnOptions::default()
        },
    );
    let normal = rt.spawn("normal", "x", &s, SpawnOptions::default());
    let mut host = ready();
    rt.step(0.25, &mut host);
    assert_eq!(p(&rt, fast, 0), 0.0);
    rt.step(0.25, &mut host);
    assert_eq!(p(&rt, fast, 0), 1.0);
    assert_eq!(p(&rt, normal, 0), 0.0);

    let by_stmt = script(1, vec![Stmt::Speed(c(2.0)), wait(2.0), set(0, 1.0)]);
    let id = rt.spawn("stmt", "x", &by_stmt, SpawnOptions::default());
    rt.step(0.5, &mut host);
    rt.step(0.5, &mut host);
    assert_eq!(rt.state(id).unwrap().speed, 2.0);
    assert_eq!(p(&rt, id, 0), 0.0);
    rt.step(0.5, &mut host);
    assert_eq!(p(&rt, id, 0), 1.0);

    let before = rt.state(normal).unwrap().time;
    let index = rt.step_index();
    rt.set_paused(normal, true);
    for _ in 0..3 {
        rt.step(0.3, &mut host);
    }
    assert_eq!(rt.state(normal).unwrap().time, before);
    assert_eq!(rt.step_index(), index + 3);
    assert!(rt.state(normal).unwrap().paused);
}

fn close(a: &ObjectState, b: &ObjectState, tol: f32) {
    for (x, y) in a.params.iter().flatten().zip(b.params.iter().flatten()) {
        assert!((x - y).abs() < tol, "{a:?} vs {b:?}");
    }
    assert!((a.time - b.time).abs() < tol);
    assert!((a.density - b.density).abs() < tol);
}

#[test]
fn spawn_phase_equals_stepping() {
    let s = script(
        1,
        vec![
            wait(0.5),
            tween(Target::Param(0), [4.0; 4], 1.0, Ease::Linear),
        ],
    );
    let mut host = ready();
    // Phase 0.9 lands 0.4 s into the 1 s tween: 4 * 0.4 = 1.6.
    let mut rt = Runtime::new();
    let phased = rt.spawn(
        "a",
        "x",
        &s,
        SpawnOptions {
            phase: 0.9,
            speed: 2.0,
            ..SpawnOptions::default()
        },
    );
    let state = rt.state(phased).unwrap();
    assert!(
        (state.params[0][0] - 1.6).abs() < 1e-4,
        "{}",
        state.params[0][0]
    );
    assert!((state.time - 0.9).abs() < 1e-5);
    assert_eq!(state.speed, 2.0);
    let plain = rt.spawn("b", "x", &s, SpawnOptions::default());
    assert_eq!(p(&rt, plain, 0), 0.0);
    assert_eq!(rt.state(plain).unwrap().time, 0.0);
    // Same state as spawning at phase 0 and stepping the same time.
    let mut one = Runtime::new();
    let x = one.spawn(
        "x",
        "x",
        &s,
        SpawnOptions {
            phase: 0.3,
            speed: 1.0,
            ..SpawnOptions::default()
        },
    );
    let mut other = Runtime::new();
    let y = other.spawn("y", "x", &s, SpawnOptions::default());
    other.step(0.3, &mut host);
    close(one.state(x).unwrap(), other.state(y).unwrap(), 1e-5);
    one.step(0.6, &mut host);
    other.step(0.6, &mut host);
    close(one.state(x).unwrap(), other.state(y).unwrap(), 1e-5);
}

#[test]
fn load_requests_once_and_waits_for_the_host() {
    let s = script(1, vec![Stmt::Load("big".into()), set(0, 1.0)]);
    let mut rt = Runtime::new();
    let id = rt.spawn("o", "x", &s, SpawnOptions::default());
    let mut host = Switch {
        ready: false,
        asked: 0,
    };
    for _ in 0..4 {
        rt.step(0.1, &mut host);
        assert_eq!(p(&rt, id, 0), 0.0);
    }
    host.ready = true;
    rt.step(0.1, &mut host);
    assert_eq!(p(&rt, id, 0), 1.0);
    let requests = rt
        .drain_events()
        .into_iter()
        .filter(|e| matches!(e, Event::AssetRequested { asset, .. } if &**asset == "big"))
        .count();
    assert_eq!(requests, 1);
}

#[test]
fn ids_are_sequential_and_remove_works() {
    let s = script(0, Vec::new());
    let mut rt = Runtime::new();
    let a = rt.spawn("a", "x", &s, SpawnOptions::default());
    let b = rt.spawn("b", "x", &s, SpawnOptions::default());
    assert_eq!((a, b), (ObjectId(0), ObjectId(1)));
    assert!(rt.remove(a));
    assert!(!rt.remove(a));
    assert_eq!(rt.object_count(), 1);
    assert!(rt.state(a).is_none());
    let c3 = rt.spawn("c", "x", &s, SpawnOptions::default());
    assert_eq!(c3, ObjectId(2));
    let ids: Vec<_> = rt.states().map(|(i, _)| i).collect();
    assert_eq!(ids, vec![ObjectId(1), ObjectId(2)]);
}

/// Host that records every transport query.
struct Recorder {
    seen: Vec<(ObjectId, String, String)>,
}

impl Host for Recorder {
    fn asset_ready(&mut self, _object: ObjectId, _asset: &str) -> bool {
        true
    }
    fn transport_ready(&mut self, object: ObjectId, from: &str, to: &str) -> bool {
        self.seen.push((object, from.to_string(), to.to_string()));
        true
    }
}

#[test]
fn host_sees_the_asking_object_with_its_own_source() {
    let morph = |to: &str| {
        script(
            0,
            vec![Stmt::Morph {
                target: to.into(),
                duration: c(1.0),
                ease: Ease::Linear,
            }],
        )
    };
    let mut rt = Runtime::new();
    let a = rt.spawn("a", "src_a", &morph("dst_a"), SpawnOptions::default());
    let b = rt.spawn("b", "src_b", &morph("dst_b"), SpawnOptions::default());
    let mut host = Recorder { seen: Vec::new() };
    rt.step(0.1, &mut host);
    assert_eq!(
        host.seen,
        vec![
            (a, "src_a".to_string(), "dst_a".to_string()),
            (b, "src_b".to_string(), "dst_b".to_string()),
        ]
    );
}
