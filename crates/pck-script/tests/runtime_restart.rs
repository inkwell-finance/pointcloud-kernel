//! Exact restart: `restart_all` makes later steps bit-identical to a fresh runtime's, and
//! `restart(id)` touches only that object.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_script::compile;
use pck_script::runtime::{Host, ObjectId, Runtime, SpawnOptions};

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

fn scene() -> Runtime {
    let srcs = [
        "param m = 1.0; timeline { loop { wait 0.1; par { { tween m to 2.0 over 0.25; } \
         { morph \"b\" over 0.5; } } morph \"a\" over 0.5; set m = 0.5; signal \"s\"; } }",
        "param m = 0.0; timeline { loop { await \"s\"; tween position to vec3(1, 2, 3) over 0.2; \
         set position = vec3(0, 0, 0); } }",
        "timeline { loop { tween rotation to vec3(0, 90, 0) over 2.0; set rotation = vec3(0, 0, 0); } }",
    ];
    let mut rt = Runtime::new();
    for (i, s) in srcs.iter().enumerate() {
        let opts = SpawnOptions {
            phase: 0.13 * i as f32,
            speed: 1.0 + 0.25 * i as f32,
            position: [i as f32, 0.0, 0.0],
            ..SpawnOptions::default()
        };
        rt.spawn(&format!("o{i}"), "a", &compile(s).unwrap(), opts);
    }
    rt
}

fn states(rt: &Runtime) -> Vec<(ObjectId, pck_script::runtime::ObjectState)> {
    rt.states().map(|(i, s)| (i, s.clone())).collect()
}

#[test]
fn restart_all_equals_a_fresh_runtime() {
    for (n, m) in [(1, 50), (37, 300), (240, 241), (1000, 500)] {
        let mut a = scene();
        let mut host = Ready;
        for _ in 0..n {
            a.step(DT, &mut host);
        }
        a.restart_all();
        let mut b = scene();
        assert_eq!(states(&a), states(&b), "after restart, N={n}");
        assert!(a.snapshot() == b.snapshot());
        assert_eq!(a.step_index(), 0);
        for k in 0..m {
            a.step(DT, &mut host);
            b.step(DT, &mut host);
            assert_eq!(states(&a), states(&b), "N={n} M={m} step {k}");
            assert_eq!(a.drain_events(), b.drain_events());
        }
        assert!(a.snapshot() == b.snapshot());
    }
}

#[test]
fn restart_one_object_leaves_the_others_untouched() {
    let mut a = scene();
    let mut host = Ready;
    for _ in 0..300 {
        a.step(DT, &mut host);
    }
    let before = states(&a);
    assert!(a.restart(ObjectId(1)));
    assert!(!a.restart(ObjectId(9)));
    let after = states(&a);
    assert_eq!(before[0], after[0]);
    assert_eq!(before[2], after[2]);
    let fresh = scene();
    assert_eq!(after[1].1, fresh.state(ObjectId(1)).unwrap().clone());
    assert_eq!(after[1].0, ObjectId(1));
}
