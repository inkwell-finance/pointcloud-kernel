//! Asset store, job pool and event log: lifecycle, upload budget, failures, transports, replay.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use pck_bake::{BakeOptions, TransportOptions};
use pck_core::traits::ImportOptions;
use pck_core::transport::Transport;
use pck_engine::assets::{AssetSource, AssetSpec, AssetStatus, AssetStore};
use pck_engine::events::{Delivery, EventLog, Schedule};
use pck_engine::jobs::JobPool;
use pck_engine::EngineError;
use pck_gpu::scene::{SceneBuffers, SceneCapacity};
use pck_gpu::{ContextOptions, GpuContext};
use pck_io::Registry;

static CTX: OnceLock<GpuContext> = OnceLock::new();

fn ctx() -> &'static GpuContext {
    CTX.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions::default())
            .unwrap_or_else(|e| panic!("asset tests need a hardware GPU adapter: {e}"))
    })
}

fn spec(uri: &str) -> AssetSpec {
    AssetSpec {
        source: AssetSource::Uri(uri.to_string()),
        import: ImportOptions::default(),
        bake: BakeOptions {
            atoms_log2: 6,
            ..BakeOptions::default()
        },
    }
}

fn store(pool: &Arc<JobPool>, schedule: Schedule) -> AssetStore {
    AssetStore::new(
        Arc::new(Registry::with_defaults()),
        Arc::clone(pool),
        schedule,
    )
}

fn sleep_ms() {
    std::thread::sleep(Duration::from_millis(1));
}

const MAX_ITERS: u64 = 20_000;

// ---------------------------------------------------------------- JobPool

#[test]
fn pool_returns_each_jobs_own_value() {
    let pool = JobPool::new(3);
    assert_eq!(pool.workers(), 3);
    let handles: Vec<_> = (0..100u64)
        .map(|i| pool.submit(move || i * i + 7))
        .collect();
    let ids: Vec<u64> = handles.iter().map(|h| h.id().0).collect();
    let mut sorted = ids.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), 100, "job ids must be unique");
    for (i, h) in handles.into_iter().enumerate() {
        assert_eq!(h.wait(), Some((i as u64) * (i as u64) + 7));
    }
    for _ in 0..MAX_ITERS {
        if pool.pending() == 0 {
            break;
        }
        sleep_ms();
    }
    assert_eq!(pool.pending(), 0);
}

#[test]
fn try_take_is_none_until_done_and_some_exactly_once() {
    let pool = JobPool::new(1);
    let (release_tx, release_rx) = crossbeam_channel::bounded::<()>(1);
    let mut h = pool.submit(move || {
        release_rx.recv().ok();
        42u32
    });
    assert!(h.try_take().is_none());
    assert!(!h.failed());
    release_tx.send(()).unwrap();
    let mut got = None;
    for _ in 0..MAX_ITERS {
        got = h.try_take();
        if got.is_some() {
            break;
        }
        sleep_ms();
    }
    assert_eq!(got, Some(42));
    assert_eq!(h.try_take(), None, "the result is delivered exactly once");
    assert!(!h.failed());
}

#[test]
fn panicking_job_fails_and_pool_survives() {
    let pool = JobPool::new(1);
    let mut bad = pool.submit(|| -> u32 { panic!("deliberate test panic") });
    for _ in 0..MAX_ITERS {
        if bad.failed() {
            break;
        }
        sleep_ms();
    }
    assert!(bad.failed());
    assert_eq!(bad.try_take(), None);
    assert_eq!(bad.wait(), None);
    let good = pool.submit(|| 5u32);
    assert_eq!(good.wait(), Some(5));
    for _ in 0..MAX_ITERS {
        if pool.pending() == 0 {
            break;
        }
        sleep_ms();
    }
    assert_eq!(pool.pending(), 0);
}

#[test]
fn dropping_the_pool_finishes_queued_jobs() {
    let pool = JobPool::new(1);
    let handles: Vec<_> = (0..20u32).map(|i| pool.submit(move || i + 1)).collect();
    drop(pool);
    for (i, h) in handles.into_iter().enumerate() {
        assert_eq!(h.wait(), Some(i as u32 + 1));
    }
}

// ---------------------------------------------------------------- EventLog

#[test]
fn event_log_due_order_and_json_round_trip() {
    let mut log = EventLog::default();
    assert_eq!(log.last_step(), 0);
    log.record(1, Delivery::AssetReady("b".into()));
    log.record(1, Delivery::Signal("go".into()));
    log.record(3, Delivery::TransportReady("a".into(), "b".into()));
    log.record(3, Delivery::AssetFailed("c".into(), "bad \"quote\"".into()));
    assert_eq!(
        log.due(1),
        vec![
            Delivery::AssetReady("b".into()),
            Delivery::Signal("go".into())
        ]
    );
    assert!(log.due(2).is_empty());
    assert_eq!(log.due(3).len(), 2);
    assert_eq!(
        log.due(3)[0],
        Delivery::TransportReady("a".into(), "b".into())
    );
    assert_eq!(log.last_step(), 3);
    let json = log.to_json().unwrap();
    let back = EventLog::from_json(&json).unwrap();
    assert_eq!(back, log);
    assert!(matches!(
        EventLog::from_json("not json"),
        Err(EngineError::Replay(_))
    ));
}

// ---------------------------------------------------------------- AssetStore

#[test]
fn asset_lifecycle_sphere() {
    let ctx = ctx();
    let pool = Arc::new(JobPool::new(2));
    let mut scene = SceneBuffers::new(ctx).unwrap();
    let mut s = store(&pool, Schedule::Live);
    s.define("sphere", spec("proc:sphere")).unwrap();
    assert_eq!(s.status("sphere"), Some(AssetStatus::Unrequested));
    assert!(s.atlas("sphere").is_none());
    s.request("sphere").unwrap();
    assert_eq!(s.status("sphere"), Some(AssetStatus::Working));
    let mut all = Vec::new();
    let mut ready_step = None;
    for step in 0..MAX_ITERS {
        let d = s.step(ctx, &mut scene, step, u64::MAX).unwrap();
        if !s.is_ready("sphere") {
            assert!(s.handle("sphere").is_none(), "no handle before Ready");
        }
        all.extend(d.clone());
        if s.is_ready("sphere") {
            assert_eq!(d, vec![Delivery::AssetReady("sphere".into())]);
            ready_step = Some(step);
            break;
        }
        sleep_ms();
    }
    let ready_step = ready_step.expect("sphere never became ready");
    assert_eq!(all, vec![Delivery::AssetReady("sphere".into())]);
    assert_eq!(s.status("sphere"), Some(AssetStatus::Ready));
    assert_eq!(
        s.log().entries,
        vec![(ready_step, Delivery::AssetReady("sphere".into()))]
    );
    let handle = s.handle("sphere").unwrap();
    assert_eq!(handle.atoms_log2, 6);
    assert_eq!(handle.atom_count, 127);
    let info = s.info("sphere").unwrap();
    assert!(info.bake_ms > 0.0 && info.prims > 0 && info.fragments > 0);
    assert_eq!(info.atoms, 127);
    assert!(info.gpu_bytes > 0 && info.total_area > 0.0);
    let expected = 1.0f32;
    assert!(
        (info.fit_radius - expected).abs() <= 0.01 * expected,
        "fit radius {} vs {expected}",
        info.fit_radius
    );
    let m = s.fit_matrix("sphere").unwrap();
    let c = info.fit_center;
    let mapped = m.transform_point3(glam::Vec3::from(c));
    assert!(mapped.length() < 1e-4, "centre must map to the origin");
    // A request after completion changes nothing and stepping delivers nothing more.
    s.request("sphere").unwrap();
    assert!(s
        .step(ctx, &mut scene, ready_step + 1, u64::MAX)
        .unwrap()
        .is_empty());
    assert_eq!(s.log().entries.len(), 1);
}

#[test]
fn upload_budget_spreads_over_several_steps() {
    let ctx = ctx();
    let pool = Arc::new(JobPool::new(2));
    let mut scene = SceneBuffers::new(ctx).unwrap();
    let mut s = store(&pool, Schedule::Live);
    s.define("sphere", spec("proc:sphere")).unwrap();
    s.request("sphere").unwrap();
    let mut remaining = Vec::new();
    let mut ready = false;
    for step in 0..MAX_ITERS {
        s.step(ctx, &mut scene, step, 4096).unwrap();
        match s.status("sphere").unwrap() {
            AssetStatus::Uploading { remaining_bytes } => {
                assert!(
                    remaining_bytes > 0,
                    "Uploading with nothing left must be delivered"
                );
                assert!(!s.is_ready("sphere"));
                remaining.push(remaining_bytes);
            }
            AssetStatus::Ready => {
                ready = true;
                break;
            }
            AssetStatus::Working => sleep_ms(),
            other => panic!("unexpected status {other:?}"),
        }
    }
    assert!(ready, "sphere never became ready");
    assert!(
        remaining.len() >= 3,
        "expected several upload steps: {remaining:?}"
    );
    assert!(
        remaining.windows(2).all(|w| w[1] < w[0]),
        "remaining bytes must strictly decrease: {remaining:?}"
    );
    assert!(s.handle("sphere").is_some());
}

#[test]
fn failures_are_typed_and_named() {
    let ctx = ctx();
    let pool = Arc::new(JobPool::new(1));
    let mut scene = SceneBuffers::new(ctx).unwrap();
    let mut s = store(&pool, Schedule::Live);
    let path = "H:/pck-does-not-exist/missing_model.obj";
    s.define("missing", spec(path)).unwrap();
    assert!(matches!(
        s.define("missing", spec("proc:sphere")),
        Err(EngineError::Config(_))
    ));
    assert!(matches!(s.request("nope"), Err(EngineError::UnknownAsset(id)) if id == "nope"));
    assert_eq!(s.status("nope"), None);
    s.request("missing").unwrap();
    let mut failed = None;
    for step in 0..MAX_ITERS {
        let d = s.step(ctx, &mut scene, step, u64::MAX).unwrap();
        if let Some(Delivery::AssetFailed(id, msg)) = d.first() {
            failed = Some((id.clone(), msg.clone()));
            break;
        }
        sleep_ms();
    }
    let (id, msg) = failed.expect("no failure delivered");
    assert_eq!(id, "missing");
    assert!(
        msg.contains("missing_model.obj"),
        "message must name the path: {msg}"
    );
    assert!(matches!(s.status("missing"), Some(AssetStatus::Failed(m)) if m == msg));
    assert!(!s.is_ready("missing") && s.handle("missing").is_none());
    assert!(s.atlas("missing").is_none());
}

#[test]
fn memory_budget_failure_is_typed_and_allocates_nothing() {
    let tiny = GpuContext::new_blocking(&ContextOptions {
        memory_budget_bytes: Some(16 * 1024),
        ..ContextOptions::default()
    })
    .unwrap_or_else(|e| panic!("asset tests need a hardware GPU adapter: {e}"));
    let mut scene = SceneBuffers::with_capacity(
        &tiny,
        SceneCapacity {
            prims: 16,
            fragments: 16,
            atoms: 16,
            words: 16,
            objects: 1,
        },
    )
    .unwrap();
    let live_before = tiny.ledger.live_bytes();
    let pool = Arc::new(JobPool::new(2));
    let mut s = store(&pool, Schedule::Live);
    s.define("sphere", spec("proc:sphere")).unwrap();
    s.request("sphere").unwrap();
    let mut msg = None;
    for step in 0..MAX_ITERS {
        let d = s.step(&tiny, &mut scene, step, u64::MAX).unwrap();
        if let Some(Delivery::AssetFailed(_, m)) = d.first() {
            msg = Some(m.clone());
            break;
        }
        assert!(d.is_empty(), "nothing else may be delivered: {d:?}");
        sleep_ms();
    }
    let msg = msg.expect("no budget failure delivered");
    assert!(
        msg.contains("budget"),
        "message must mention the budget: {msg}"
    );
    assert!(matches!(s.status("sphere"), Some(AssetStatus::Failed(_))));
    assert!(!s.is_ready("sphere") && s.handle("sphere").is_none());
    assert!(tiny.ledger.live_bytes() <= 16 * 1024);
    assert_eq!(
        tiny.ledger.live_bytes(),
        live_before,
        "a refused upload allocates nothing"
    );
}

fn ready_pair(pool: &Arc<JobPool>, schedule: Schedule) -> AssetStore {
    let mut s = store(pool, schedule);
    s.define("sphere", spec("proc:sphere")).unwrap();
    s.define("octa", spec("proc:octahedron")).unwrap();
    s
}

#[test]
fn transport_is_a_better_than_identity_permutation() {
    let ctx = ctx();
    let pool = Arc::new(JobPool::new(2));
    let mut scene = SceneBuffers::new(ctx).unwrap();
    let mut s = ready_pair(&pool, Schedule::Live);
    s.request("sphere").unwrap();
    s.request("octa").unwrap();
    let opts = TransportOptions::default();
    let mut all = Vec::new();
    let mut step = 0;
    while !(s.is_ready("sphere") && s.is_ready("octa")) {
        assert!(step < MAX_ITERS, "assets never became ready");
        all.extend(s.step(ctx, &mut scene, step, u64::MAX).unwrap());
        step += 1;
        sleep_ms();
    }
    s.request_transport("sphere", "octa", true, &opts).unwrap();
    s.request_transport("sphere", "octa", true, &opts).unwrap();
    assert!(pool.pending() <= 1, "identical requests share one job");
    assert!(!s.transport_ready("sphere", "octa", true));
    while !s.transport_ready("sphere", "octa", true) {
        assert!(step < MAX_ITERS, "transport never delivered");
        all.extend(s.step(ctx, &mut scene, step, u64::MAX).unwrap());
        step += 1;
        sleep_ms();
    }
    let ready_count = all
        .iter()
        .filter(|d| **d == Delivery::TransportReady("sphere".into(), "octa".into()))
        .count();
    assert_eq!(ready_count, 1);
    let t = Arc::clone(s.transport("sphere", "octa", true).unwrap());
    t.validate().unwrap();
    assert_eq!(t.perm.len(), 64);
    assert!(t.mean_sq_cost <= t.identity_mean_sq_cost);
    s.request_transport("sphere", "octa", true, &opts).unwrap();
    assert!(Arc::ptr_eq(
        &t,
        s.transport("sphere", "octa", true).unwrap()
    ));
    assert!(s.step(ctx, &mut scene, step, u64::MAX).unwrap().is_empty());
    // The unfitted pair is a different transport and is not ready.
    assert!(!s.transport_ready("sphere", "octa", false));
    // Same shape: identity, ready at once.
    s.request_transport("sphere", "sphere", true, &opts)
        .unwrap();
    assert!(s.transport_ready("sphere", "sphere", true));
    assert_eq!(
        s.transport("sphere", "sphere", true).unwrap().perm,
        (0..64).collect::<Vec<u32>>()
    );
    // Overrides are validated.
    let bad = Transport {
        perm: vec![0; 64],
        mean_sq_cost: 0.0,
        identity_mean_sq_cost: 0.0,
    };
    assert!(s.set_transport("sphere", "octa", false, bad).is_err());
    let odd = Transport {
        perm: vec![0, 1, 2],
        mean_sq_cost: 0.0,
        identity_mean_sq_cost: 0.0,
    };
    assert!(s.set_transport("sphere", "octa", false, odd).is_err());
    s.set_transport("sphere", "octa", false, Transport::identity(64))
        .unwrap();
    assert!(s.transport_ready("sphere", "octa", false));
    assert!(matches!(
        s.request_transport("sphere", "ghost", true, &opts),
        Err(EngineError::UnknownAsset(_))
    ));
}

type Answers = (bool, bool, bool);

fn answers(s: &AssetStore) -> Answers {
    (
        s.is_ready("sphere"),
        s.is_ready("octa"),
        s.transport_ready("sphere", "octa", true),
    )
}

#[test]
fn replay_reproduces_delivery_ticks() {
    let ctx = ctx();
    let opts = TransportOptions::default();
    // Run A: live.
    let pool_a = Arc::new(JobPool::new(2));
    let mut scene_a = SceneBuffers::new(ctx).unwrap();
    let mut a = ready_pair(&pool_a, Schedule::Live);
    a.request("sphere").unwrap();
    a.request("octa").unwrap();
    a.request_transport("sphere", "octa", true, &opts).unwrap();
    let mut trace_a: Vec<(Vec<Delivery>, Answers)> = Vec::new();
    for step in 0..MAX_ITERS {
        let d = a.step(ctx, &mut scene_a, step, 20_000).unwrap();
        let ans = answers(&a);
        trace_a.push((d, ans));
        if ans == (true, true, true) {
            break;
        }
        sleep_ms();
    }
    assert_eq!(answers(&a), (true, true, true), "run A never finished");
    let log = a.log().clone();
    assert_eq!(log.entries.len(), 3);
    assert_eq!(log.last_step() as usize + 1, trace_a.len());
    // Run B: replay on fresh state with a different pool size, no sleeping.
    let pool_b = Arc::new(JobPool::new(1));
    let mut scene_b = SceneBuffers::new(ctx).unwrap();
    let mut b = ready_pair(&pool_b, Schedule::Replay(log.clone()));
    b.request("sphere").unwrap();
    b.request("octa").unwrap();
    b.request_transport("sphere", "octa", true, &opts).unwrap();
    for (step, (deliveries, ans)) in trace_a.iter().enumerate() {
        let step = step as u64;
        let d = b.step(ctx, &mut scene_b, step, 20_000).unwrap();
        assert_eq!(&d, deliveries, "deliveries differ at step {step}");
        assert_eq!(
            &d,
            &log.due(step),
            "deliveries differ from the log at step {step}"
        );
        assert_eq!(
            &answers(&b),
            ans,
            "script-visible state differs at step {step}"
        );
    }
    assert_eq!(b.log(), &log);
    assert_eq!(
        a.transport("sphere", "octa", true).unwrap().perm,
        b.transport("sphere", "octa", true).unwrap().perm,
        "the transport itself is deterministic"
    );
}

#[path = "assets/derived.rs"]
mod derived;

#[test]
fn jobs_run_inside_the_engine_rayon_pool() {
    use rayon::prelude::*;
    for workers in [1usize, 3] {
        let pool = JobPool::new(workers);
        let size = pool.submit(rayon::current_num_threads).wait().unwrap();
        assert_eq!(
            size, workers,
            "job must see the engine pool, not the global one"
        );
        let names = pool
            .submit(|| {
                (0..256u32)
                    .into_par_iter()
                    .map(|_| std::thread::current().name().unwrap_or("").to_string())
                    .collect::<Vec<String>>()
            })
            .wait()
            .unwrap();
        assert!(
            names.iter().all(|n| n.starts_with("pck-rayon-")),
            "nested par_iter left the engine pool: {names:?}"
        );
        let job_thread = pool
            .submit(|| std::thread::current().name().unwrap_or("").to_string())
            .wait()
            .unwrap();
        assert!(
            job_thread.starts_with("pck-rayon-"),
            "body runs on the rayon pool: {job_thread}"
        );
    }
}

#[test]
fn bake_results_do_not_depend_on_pool_size() {
    let ctx = ctx();
    let mut hashes = Vec::new();
    for workers in [1usize, 3] {
        let pool = Arc::new(JobPool::new(workers));
        let mut scene = SceneBuffers::new(ctx).unwrap();
        let mut s = store(&pool, Schedule::Live);
        s.define("sphere", spec("proc:sphere")).unwrap();
        s.request("sphere").unwrap();
        for step in 0..MAX_ITERS {
            s.step(ctx, &mut scene, step, u64::MAX).unwrap();
            if s.is_ready("sphere") {
                break;
            }
            sleep_ms();
        }
        hashes.push(s.atlas("sphere").unwrap().content_hash);
    }
    assert_eq!(hashes[0], hashes[1]);
}
