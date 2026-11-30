//! Parallel and asynchronous behaviour: independent object clocks, pausing, background bakes
//! overlapping rendered frames, replay of recorded deliveries, and the memory budget.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::time::Duration;

use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::events::{Delivery, EventLog, Schedule};
use pck_engine::scene::{AssetDesc, ModeDesc, ObjectDesc, RenderDesc, SceneDesc, TonemapDesc};
use pck_gpu::{ContextOptions, GpuContext};
use pck_script::runtime::Event;

const DT: f32 = 1.0 / 120.0;

fn new_ctx() -> GpuContext {
    GpuContext::new_blocking(&ContextOptions::default())
        .unwrap_or_else(|e| panic!("engine tests need a hardware GPU adapter: {e}"))
}

fn render_desc(size: u32, atoms_log2: u32) -> RenderDesc {
    RenderDesc {
        width: size,
        height: size,
        mode: ModeDesc::Hq,
        atoms_log2,
        tonemap: TonemapDesc::Identity,
        edl: false,
        sample_budget: Some(1 << 18),
        dt: DT,
        ..RenderDesc::default()
    }
}

fn assets(list: &[(&str, &str)]) -> std::collections::BTreeMap<String, AssetDesc> {
    list.iter()
        .map(|(id, spec)| {
            (
                (*id).to_string(),
                AssetDesc {
                    proc: Some((*spec).to_string()),
                    ..AssetDesc::default()
                },
            )
        })
        .collect()
}

fn object(name: &str, source: &str, script: &str) -> ObjectDesc {
    ObjectDesc {
        name: name.to_string(),
        source: source.to_string(),
        q: Some(2),
        fit: Some(1.0),
        script: Some(script.to_string()),
        ..ObjectDesc::default()
    }
}

/// Timeline of object `i`: wait, then tween the parameter linearly to a value.
struct Plan {
    wait: f32,
    value: f32,
    duration: f32,
    speed: f32,
    phase: f32,
}

fn plan(i: usize) -> Plan {
    Plan {
        wait: 0.2 + 0.05 * (i % 7) as f32,
        value: 1.0 + 0.5 * i as f32,
        duration: 0.5 + 0.1 * (i % 5) as f32,
        speed: 0.5 + 0.25 * (i % 4) as f32,
        phase: 0.1 * (i % 3) as f32,
    }
}

/// The parameter value after `tau` local seconds.
fn closed_form(p: &Plan, tau: f32) -> f32 {
    if tau <= p.wait {
        0.0
    } else if tau >= p.wait + p.duration {
        p.value
    } else {
        p.value * (tau - p.wait) / p.duration
    }
}

fn near(got: f32, want: f32) -> bool {
    (got - want).abs() <= 2e-3 * (1.0 + want.abs())
}

#[test]
fn sixty_four_objects_keep_their_own_schedules_and_pausing_one_does_not_disturb_others() {
    let objects: Vec<ObjectDesc> = (0..64)
        .map(|i| {
            let p = plan(i);
            let script = format!(
                "param s = 0; timeline {{ wait {}; tween s to {} over {}; }}",
                p.wait, p.value, p.duration
            );
            ObjectDesc {
                speed: p.speed,
                phase: p.phase,
                ..object(&format!("o{i}"), "s", &script)
            }
        })
        .collect();
    let scene = SceneDesc {
        assets: assets(&[("s", "sphere")]),
        objects,
        render: render_desc(64, 8),
        ..SceneDesc::default()
    };
    let mut engine = Engine::new(new_ctx(), scene, EngineOptions::default()).unwrap();
    let ids: Vec<_> = (0..64)
        .map(|i| engine.object_id(&format!("o{i}")).unwrap())
        .collect();
    let value = |engine: &Engine, i: usize| engine.runtime().state(ids[i]).unwrap().params[0][0];

    let (mut frozen_value, mut frozen_time) = (0.0f32, 0.0f32);
    for step in 1..=240u32 {
        engine.step(DT).unwrap();
        if step == 60 {
            frozen_value = value(&engine, 0);
            frozen_time = engine.runtime().state(ids[0]).unwrap().time;
            engine.set_paused("o0", true).unwrap();
        }
        if step == 160 {
            engine.set_paused("o0", false).unwrap();
        }
        if ![40, 100, 180, 240].contains(&step) {
            continue;
        }
        let elapsed = DT * step as f32;
        for i in 1..64 {
            let p = plan(i);
            let want = closed_form(&p, p.phase + p.speed * elapsed);
            assert!(
                near(value(&engine, i), want),
                "object {i} at step {step}: {} vs {want}",
                value(&engine, i)
            );
        }
        let p = plan(0);
        let state0 = engine.runtime().state(ids[0]).unwrap();
        match step {
            40 => assert!(near(
                value(&engine, 0),
                closed_form(&p, p.phase + p.speed * elapsed)
            )),
            100 => {
                assert!(state0.paused);
                assert_eq!(value(&engine, 0).to_bits(), frozen_value.to_bits());
                assert_eq!(state0.time.to_bits(), frozen_time.to_bits());
            }
            _ => {
                let local = DT * (step - 100) as f32;
                let want = closed_form(&p, p.phase + p.speed * local);
                assert!(
                    near(value(&engine, 0), want),
                    "object 0 after release at step {step}"
                );
            }
        }
    }
}

#[test]
fn frames_keep_flowing_while_a_large_asset_bakes() {
    let render = RenderDesc {
        upload_mib_per_frame: 0.5,
        ..render_desc(128, 12)
    };
    let scene = SceneDesc {
        assets: assets(&[("base", "sphere"), ("big", "sphere?segments=256&rings=128")]),
        objects: vec![object(
            "o0",
            "base",
            "timeline { load \"big\"; morph \"big\" over 0.5; }",
        )],
        render,
        ..SceneDesc::default()
    };
    let mut engine = Engine::new(new_ctx(), scene, EngineOptions::default()).unwrap();
    let (mut frames_before, mut delivered, mut completed) = (0u32, None, None);
    let (mut peak_pending, mut last_pending) = (0usize, usize::MAX);
    for _ in 0..20_000 {
        let report = engine.frame().unwrap();
        peak_pending = peak_pending.max(report.pending_jobs);
        last_pending = report.pending_jobs;
        if delivered.is_none() {
            if report
                .deliveries
                .contains(&Delivery::AssetReady("big".to_string()))
            {
                delivered = Some(report.step);
            } else {
                frames_before += 1;
            }
        }
        if report
            .events
            .iter()
            .any(|e| matches!(e, Event::MorphCompleted { .. }))
        {
            completed = Some(report.step);
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    let delivered = delivered.expect("the big asset was never delivered");
    let completed = completed.expect("the morph never completed");
    assert!(
        frames_before >= 3,
        "only {frames_before} frames rendered while baking"
    );
    assert!(peak_pending > 0, "no job was ever pending");
    assert_eq!(
        last_pending, 0,
        "jobs still pending after the morph completed"
    );
    assert!(
        completed > delivered,
        "morph completed at {completed}, asset delivered at {delivered}"
    );
    let id = engine.object_id("o0").unwrap();
    assert_eq!(engine.runtime().state(id).unwrap().source, "big");
}

const REPLAY_STEPS: u32 = 400;

/// Runs the two-object signal and morph scene; live runs sleep and raise one signal at step 10.
fn run(opts: EngineOptions, live: bool) -> (Vec<Vec<u8>>, EventLog, bool) {
    let scene = SceneDesc {
        assets: assets(&[("a", "sphere"), ("b", "torus")]),
        objects: vec![
            object(
                "waiter",
                "a",
                "param s = 0; timeline { wait 0.05; await \"go\"; tween s to 5 over 0.2; }",
            ),
            object("mover", "a", "timeline { wait 0.1; morph \"b\" over 0.2; }"),
        ],
        render: render_desc(64, 8),
        ..SceneDesc::default()
    };
    let mut engine = Engine::new(new_ctx(), scene, opts).unwrap();
    let mut snapshots = Vec::new();
    for step in 1..=REPLAY_STEPS {
        engine.step(DT).unwrap();
        snapshots.push(engine.snapshot());
        if live {
            if step == 10 {
                engine.raise_signal("go");
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    let mover = engine.object_id("mover").unwrap();
    let morphed = engine.runtime().state(mover).unwrap().source == "b";
    (snapshots, engine.event_log().clone(), morphed)
}

#[test]
fn replaying_the_event_log_reproduces_every_step_bit_for_bit() {
    let (live, log, morphed) = run(EngineOptions::default(), true);
    assert!(morphed, "the live run never finished its morph");
    assert!(log
        .entries
        .contains(&(11, Delivery::Signal("go".to_string()))));
    assert!(log
        .entries
        .iter()
        .any(|(_, d)| *d == Delivery::AssetReady("b".to_string())));
    assert!(log
        .entries
        .iter()
        .any(|(_, d)| matches!(d, Delivery::TransportReady(from, _) if from == "a")));

    let replay_opts = EngineOptions {
        schedule: Schedule::Replay(log.clone()),
        ..EngineOptions::default()
    };
    let (replayed, replay_log, replay_morphed) = run(replay_opts, false);
    assert!(replay_morphed);
    assert_eq!(replay_log, log);
    assert_eq!(live.len(), replayed.len());
    for (step, (a, b)) in live.iter().zip(&replayed).enumerate() {
        assert!(a == b, "snapshots differ at step {}", step + 1);
    }
}

#[test]
fn a_one_mebibyte_budget_fails_with_a_budget_error() {
    let scene = SceneDesc {
        assets: assets(&[("s", "sphere")]),
        objects: vec![object("o", "s", "")],
        render: RenderDesc {
            memory_budget_mib: Some(1),
            ..render_desc(256, 8)
        },
        ..SceneDesc::default()
    };
    let path = std::env::temp_dir().join("pck_engine_async_budget_scene.toml");
    std::fs::write(&path, scene.to_toml_string().unwrap()).unwrap();
    let outcome = Engine::from_file(&path, EngineOptions::default()).and_then(|mut engine| {
        engine.settle(2_000_000)?;
        engine.render()
    });
    std::fs::remove_file(&path).unwrap();
    let error = outcome.expect_err("a 1 MiB budget must not be enough");
    assert!(
        error.to_string().to_lowercase().contains("budget"),
        "unexpected error: {error}"
    );
}
