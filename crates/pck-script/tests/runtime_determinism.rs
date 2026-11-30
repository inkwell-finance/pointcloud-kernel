//! Runtime independence and determinism: per-object clocks match closed forms, a long wait never
//! delays another object, and parallel and sequential stepping give byte-identical snapshots.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_script::runtime::{Host, ObjectId, Runtime, SpawnOptions};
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

/// Host that has everything ready.
struct Ready;

impl Host for Ready {
    fn asset_ready(&mut self, _object: ObjectId, _asset: &str) -> bool {
        true
    }
    fn transport_ready(&mut self, _object: ObjectId, _from: &str, _to: &str) -> bool {
        true
    }
}

fn ready() -> Ready {
    Ready
}

fn p(rt: &Runtime, id: ObjectId, i: usize) -> f32 {
    rt.state(id).unwrap().params[i][0]
}

#[test]
fn objects_follow_closed_form_while_one_awaits_forever() {
    let mut rt = Runtime::new();
    let blocked = rt.spawn(
        "blocked",
        "x",
        &script(1, vec![Stmt::Await("never".into()), set(0, 1.0)]),
        SpawnOptions::default(),
    );
    let mut specs = Vec::new();
    for i in 1..64u32 {
        let w = 0.1 * (i % 7) as f32;
        let d = 0.5 + 0.05 * (i % 5) as f32;
        let speed = 0.5 + 0.25 * (i % 4) as f32;
        let to = 10.0 + i as f32;
        let s = script(
            1,
            vec![wait(w), tween(Target::Param(0), [to; 4], d, Ease::Linear)],
        );
        let id = rt.spawn(
            "o",
            "x",
            &s,
            SpawnOptions {
                phase: 0.0,
                speed,
                ..SpawnOptions::default()
            },
        );
        specs.push((id, w, d, speed, to));
    }
    let mut host = ready();
    for k in 1..=8 {
        rt.step(0.125, &mut host);
        let t = 0.125 * k as f32;
        for &(id, w, d, speed, to) in &specs {
            let lt = t * speed;
            let want = if lt <= w {
                0.0
            } else if lt >= w + d {
                to
            } else {
                to * (lt - w) / d
            };
            let got = p(&rt, id, 0);
            assert!(
                (got - want).abs() < 2e-3,
                "object {id:?} step {k}: {got} vs {want}"
            );
        }
        assert_eq!(p(&rt, blocked, 0), 0.0);
        assert!((rt.state(blocked).unwrap().time - t).abs() < 1e-4);
    }
}

#[test]
fn a_long_wait_on_one_object_never_delays_another() {
    let mut rt = Runtime::new();
    let slow = rt.spawn(
        "slow",
        "x",
        &script(2, vec![wait(10.0), set(1, 1.0)]),
        SpawnOptions::default(),
    );
    let _ = rt.spawn(
        "mid",
        "x",
        &script(1, vec![wait(10.0)]),
        SpawnOptions::default(),
    );
    let fast = rt.spawn(
        "fast",
        "x",
        &script(
            1,
            vec![tween(Target::Param(0), [1.0; 4], 0.1, Ease::Linear)],
        ),
        SpawnOptions::default(),
    );
    let mut host = ready();
    rt.step(0.05, &mut host);
    assert!((p(&rt, fast, 0) - 0.5).abs() < 1e-6);
    rt.step(0.05, &mut host);
    assert_eq!(p(&rt, fast, 0), 1.0);
    assert_eq!(p(&rt, slow, 1), 0.0);
    assert!((rt.state(slow).unwrap().time - 0.1).abs() < 1e-6);
}

/// Host whose answers depend only on the step number and the asset name.
struct Hashed {
    step: usize,
}

impl Hashed {
    fn answer(&self, asset: &str) -> bool {
        !(self.step / 5 + asset.bytes().map(usize::from).sum::<usize>()).is_multiple_of(3)
    }
}

impl Host for Hashed {
    fn asset_ready(&mut self, _object: ObjectId, asset: &str) -> bool {
        self.answer(asset)
    }
    fn transport_ready(&mut self, _object: ObjectId, from: &str, to: &str) -> bool {
        (self.answer(to) && self.answer(from)) || self.step.is_multiple_of(4)
    }
}

fn varied(i: usize) -> CompiledScript {
    let f = i as f32;
    let mut tl = vec![
        wait(0.05 + 0.03 * (i % 10) as f32),
        tween(
            Target::Param(0),
            [f; 4],
            0.3 + 0.1 * (i % 7) as f32,
            if i.is_multiple_of(2) {
                Ease::Smooth
            } else {
                Ease::Back
            },
        ),
        Stmt::Repeat {
            count: c(2.0 + (i % 3) as f32),
            body: vec![tween(Target::Position, [f, 1.0, -f, 0.0], 0.2, Ease::Out)],
        },
        Stmt::Morph {
            target: format!("m{}", i % 4),
            duration: c(0.4),
            ease: Ease::Quintic,
        },
        Stmt::Par(vec![
            vec![wait(0.1), set(1, f)],
            vec![Stmt::Signal(format!("s{}", i % 5)), wait(0.2)],
        ]),
    ];
    if i.is_multiple_of(3) {
        tl.push(Stmt::Await("s1".into()));
    }
    if i.is_multiple_of(5) {
        tl.push(Stmt::Speed(c(1.5)));
    }
    tl.push(Stmt::Loop(vec![
        Stmt::Morph {
            target: format!("m{}", (i + 1) % 4),
            duration: c(0.3),
            ease: Ease::Smooth,
        },
        wait(0.1),
    ]));
    script(2, tl)
}

#[test]
fn parallel_and_sequential_stepping_are_byte_identical() {
    let make = |threshold: Option<usize>| {
        let mut rt = Runtime::new();
        if let Some(t) = threshold {
            rt.set_parallel_threshold(t);
        }
        for i in 0..1000 {
            rt.spawn(
                &format!("o{i}"),
                "m0",
                &varied(i),
                SpawnOptions {
                    phase: 0.01 * (i % 4) as f32,
                    speed: 1.0,
                    ..SpawnOptions::default()
                },
            );
        }
        rt
    };
    let mut a = make(None);
    let mut b = make(Some(1));
    let mut seq = make(Some(usize::MAX));
    let (mut ha, mut hb, mut hs) = (Hashed { step: 0 }, Hashed { step: 0 }, Hashed { step: 0 });
    let mut snaps = Vec::new();
    let mut events = 0;
    for k in 0..500usize {
        let dt = 0.004 + ((k * 37) % 11) as f32 * 0.001;
        ha.step = k;
        hb.step = k;
        hs.step = k;
        a.step(dt, &mut ha);
        b.step(dt, &mut hb);
        seq.step(dt, &mut hs);
        if (k + 1) % 50 == 0 {
            let sa = a.snapshot();
            assert!(sa == b.snapshot(), "parallel runs diverged at step {k}");
            assert!(sa == seq.snapshot(), "sequential run diverged at step {k}");
            snaps.push(sa);
        }
        let ea = a.drain_events();
        events += ea.len();
        assert_eq!(ea, seq.drain_events());
        b.drain_events();
    }
    assert_eq!(a.step_index(), 500);
    assert!(events > 100, "scripts must actually do something: {events}");
    assert!(
        snaps.windows(2).all(|w| w[0] != w[1]),
        "state must evolve between snapshots"
    );
    let any_morphed = a.states().any(|(_, s)| s.source != "m0");
    assert!(any_morphed);
}

/// D-style objects (wait, par of a tween and a morph, morph back, set) mixed with a signaller
/// and an awaiter so that host rounds, events and signals are all exercised.
fn mixed_script(i: usize) -> CompiledScript {
    let src = match i % 3 {
        0 => format!(
            "param mult = 1.0; timeline {{ loop {{ wait {}; par {{ {{ tween mult to 1.0 over 0.25; }} \
             {{ morph \"target\" over 1.0; }} }} morph \"source\" over 1.0; set mult = 0.75; }} }}",
            (1 + i % 13) as f32 / 120.0
        ),
        1 => "param mult = 1.0; timeline { loop { wait 0.05; signal \"beat\"; } }".to_string(),
        _ => "param mult = 1.0; timeline { loop { await \"beat\"; tween mult to 2.0 over 0.1; \
              set mult = 1.0; } }"
            .to_string(),
    };
    compile(&src).unwrap_or_else(|e| panic!("compile failed: {e}\n{src}"))
}

#[test]
fn thread_count_and_threshold_do_not_change_any_step() {
    let pools: Vec<rayon::ThreadPool> = [1usize, 4, 0]
        .iter()
        .map(|n| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(*n)
                .build()
                .unwrap()
        })
        .collect();
    let build = |threshold: usize| {
        let mut rt = Runtime::new();
        rt.set_parallel_threshold(threshold);
        rt.set_parallel_chunk(8);
        for i in 0..300 {
            let opts = SpawnOptions {
                phase: (i % 17) as f32 * 0.037,
                speed: 0.5 + (i % 4) as f32 * 0.25,
                ..SpawnOptions::default()
            };
            rt.spawn(&format!("o{i}"), "source", &mixed_script(i), opts);
        }
        rt
    };
    // (pool, threshold): the first entry is the serial reference.
    let configs = [
        (2usize, usize::MAX),
        (0, 1),
        (1, 1),
        (2, 1),
        (0, usize::MAX),
        (1, usize::MAX),
    ];
    let mut runs: Vec<(usize, Runtime, Hashed)> = configs
        .iter()
        .map(|&(pool, threshold)| (pool, build(threshold), Hashed { step: 0 }))
        .collect();
    let mut total_events = 0;
    for k in 0..2000usize {
        let dt = 0.004 + ((k * 37) % 11) as f32 * 0.001;
        let mut reference: Option<(Vec<u8>, Vec<pck_script::runtime::Event>)> = None;
        for (pool, rt, host) in &mut runs {
            host.step = k;
            pools[*pool].install(|| rt.step(dt, host));
            let (snap, events) = (rt.snapshot(), rt.drain_events());
            match &reference {
                None => {
                    total_events += events.len();
                    reference = Some((snap, events));
                }
                Some((rsnap, revents)) => {
                    assert!(*rsnap == snap, "snapshot diverged at step {k}");
                    assert_eq!(*revents, events, "events diverged at step {k}");
                }
            }
        }
    }
    assert!(
        total_events > 500,
        "scripts must produce events: {total_events}"
    );
}

#[test]
fn bounded_pool_thread_counts_produce_identical_snapshots() {
    assert!(pck_core::bounded_pool_threads() >= 1);
    assert!(pck_core::bounded_pool_threads() <= pck_core::allowed_cpus());
    let build = |threads: usize| {
        let mut rt = Runtime::new();
        rt.set_parallel_threshold(1);
        rt.set_parallel_chunk(8);
        rt.set_parallel_threads(threads);
        for i in 0..64 {
            rt.spawn(
                &format!("o{i}"),
                "source",
                &mixed_script(i),
                SpawnOptions::default(),
            );
        }
        rt
    };
    let mut auto = build(0);
    let mut one = build(1);
    let mut four = build(4);
    assert_eq!(auto.parallel_threads(), pck_core::bounded_pool_threads());
    assert_eq!(one.parallel_threads(), 1);
    assert_eq!(four.parallel_threads(), 4);
    let mut h_a = Hashed { step: 0 };
    let mut h_1 = Hashed { step: 0 };
    let mut h_4 = Hashed { step: 0 };
    for k in 0..60usize {
        h_a.step = k;
        h_1.step = k;
        h_4.step = k;
        auto.step(0.016, &mut h_a);
        one.step(0.016, &mut h_1);
        four.step(0.016, &mut h_4);
    }
    assert_eq!(auto.snapshot(), one.snapshot());
    assert_eq!(auto.snapshot(), four.snapshot());
    let auto_events = auto.drain_events();
    assert_eq!(auto_events, one.drain_events());
    assert_eq!(auto_events, four.drain_events());
}
