//! Derived (inverted reverse) transports: sharing, delivery steps, overrides and replay.

use super::*;

fn step_until(
    s: &mut AssetStore,
    scene: &mut SceneBuffers,
    step: &mut u64,
    done: impl Fn(&AssetStore) -> bool,
) -> Vec<(u64, Delivery)> {
    let mut all = Vec::new();
    while !done(s) {
        assert!(*step < MAX_ITERS, "condition never reached");
        for d in s.step(ctx(), scene, *step, u64::MAX).unwrap() {
            all.push((*step, d));
        }
        *step += 1;
        sleep_ms();
    }
    all
}

fn assets_ready(s: &AssetStore) -> bool {
    s.is_ready("sphere") && s.is_ready("octa")
}

fn started_pair(pool: &Arc<JobPool>) -> (AssetStore, SceneBuffers, u64) {
    let mut scene = SceneBuffers::new(ctx()).unwrap();
    let mut s = ready_pair(pool, Schedule::Live);
    s.request("sphere").unwrap();
    s.request("octa").unwrap();
    let mut step = 0;
    step_until(&mut s, &mut scene, &mut step, assets_ready);
    (s, scene, step)
}

fn assert_inverse(fwd: &Transport, rev: &Transport) {
    assert_eq!(fwd.perm.len(), rev.perm.len());
    for (i, &p) in fwd.perm.iter().enumerate() {
        assert_eq!(rev.perm[p as usize], i as u32, "inv[perm[{i}]] != {i}");
        assert_eq!(fwd.perm[rev.perm[i] as usize], i as u32);
    }
    rev.validate().unwrap();
    assert_eq!(fwd.mean_sq_cost, rev.mean_sq_cost);
    assert_eq!(fwd.identity_mean_sq_cost, rev.identity_mean_sq_cost);
}

#[test]
fn reverse_of_a_finished_transport_is_derived_without_a_job() {
    let pool = Arc::new(JobPool::new(2));
    let (mut s, mut scene, mut step) = started_pair(&pool);
    let opts = TransportOptions::default();
    s.request_transport("sphere", "octa", true, &opts).unwrap();
    step_until(&mut s, &mut scene, &mut step, |s| {
        s.transport_ready("sphere", "octa", true)
    });
    assert_eq!(pool.pending(), 0);
    s.request_transport("octa", "sphere", true, &opts).unwrap();
    assert!(s.transport_ready("octa", "sphere", true), "ready at once");
    assert_eq!(pool.pending(), 0, "no job for the reverse");
    let fwd = Arc::clone(s.transport("sphere", "octa", true).unwrap());
    let rev = Arc::clone(s.transport("octa", "sphere", true).unwrap());
    assert_inverse(&fwd, &rev);
    // Composition of forward and derived reverse is the identity.
    let composed: Vec<u32> = fwd.perm.iter().map(|&p| rev.perm[p as usize]).collect();
    assert_eq!(composed, (0..64).collect::<Vec<u32>>());
    assert!(s
        .step(ctx(), &mut scene, step, u64::MAX)
        .unwrap()
        .is_empty());
    // A different options key is not derivable: it needs its own computation.
    let hilbert = TransportOptions {
        mode: pck_bake::types::TransportMode::Hilbert,
        ..TransportOptions::default()
    };
    s.request_transport("sphere", "octa", false, &hilbert)
        .unwrap();
    step_until(&mut s, &mut scene, &mut step, |s| {
        s.transport_ready("sphere", "octa", false)
    });
    s.request_transport("octa", "sphere", false, &opts).unwrap();
    assert!(
        !s.transport_ready("octa", "sphere", false),
        "options differ: not derived"
    );
}

#[test]
fn reverse_requested_while_working_shares_the_job_and_delivers_together() {
    let pool = Arc::new(JobPool::new(2));
    let (mut s, mut scene, mut step) = started_pair(&pool);
    let opts = TransportOptions::default();
    s.request_transport("sphere", "octa", true, &opts).unwrap();
    s.request_transport("octa", "sphere", true, &opts).unwrap();
    assert!(pool.pending() <= 1, "only one assignment job may exist");
    assert!(!s.transport_ready("octa", "sphere", true));
    let got = step_until(&mut s, &mut scene, &mut step, |s| {
        s.transport_ready("sphere", "octa", true) && s.transport_ready("octa", "sphere", true)
    });
    let fwd_step = got
        .iter()
        .find(|(_, d)| *d == Delivery::TransportReady("sphere".into(), "octa".into()))
        .unwrap()
        .0;
    let rev_step = got
        .iter()
        .find(|(_, d)| *d == Delivery::TransportReady("octa".into(), "sphere".into()))
        .unwrap()
        .0;
    assert_eq!(fwd_step, rev_step, "both become ready at the same step");
    assert_eq!(got.len(), 2);
    assert_inverse(
        s.transport("sphere", "octa", true).unwrap(),
        s.transport("octa", "sphere", true).unwrap(),
    );
}

#[test]
fn installed_transport_wins_over_derivation() {
    let pool = Arc::new(JobPool::new(2));
    let (mut s, mut scene, mut step) = started_pair(&pool);
    let opts = TransportOptions::default();
    // Installed first: the forward request is computed, not derived from the override.
    s.set_transport("octa", "sphere", true, Transport::identity(64))
        .unwrap();
    s.request_transport("sphere", "octa", true, &opts).unwrap();
    step_until(&mut s, &mut scene, &mut step, |s| {
        s.transport_ready("sphere", "octa", true)
    });
    let fwd = s.transport("sphere", "octa", true).unwrap();
    assert!(
        fwd.identity_mean_sq_cost > 0.0,
        "computed, not inverted from the override"
    );
    assert_eq!(
        s.transport("octa", "sphere", true).unwrap().perm,
        (0..64).collect::<Vec<u32>>()
    );
    // Installed while a derivation is waiting: the override replaces it and survives completion.
    let (mut s2, mut scene2, mut step2) = started_pair(&pool);
    s2.request_transport("sphere", "octa", true, &opts).unwrap();
    s2.request_transport("octa", "sphere", true, &opts).unwrap();
    s2.set_transport("octa", "sphere", true, Transport::identity(64))
        .unwrap();
    step_until(&mut s2, &mut scene2, &mut step2, |s| {
        s.transport_ready("sphere", "octa", true)
    });
    assert_eq!(
        s2.transport("octa", "sphere", true).unwrap().perm,
        (0..64).collect::<Vec<u32>>()
    );
    s2.request_transport("octa", "sphere", true, &opts).unwrap();
    assert_eq!(
        s2.transport("octa", "sphere", true).unwrap().mean_sq_cost,
        0.0
    );
}

#[test]
fn replay_reproduces_derived_delivery_steps() {
    let ctx = ctx();
    let opts = TransportOptions::default();
    let pair = |s: &AssetStore| {
        (
            s.transport_ready("sphere", "octa", true),
            s.transport_ready("octa", "sphere", true),
        )
    };
    let pool_a = Arc::new(JobPool::new(2));
    let mut scene_a = SceneBuffers::new(ctx).unwrap();
    let mut a = ready_pair(&pool_a, Schedule::Live);
    a.request("sphere").unwrap();
    a.request("octa").unwrap();
    let mut trace = Vec::new();
    let mut req_at = None;
    for step in 0..MAX_ITERS {
        let d = a.step(ctx, &mut scene_a, step, 20_000).unwrap();
        if req_at.is_none() && assets_ready(&a) {
            a.request_transport("sphere", "octa", true, &opts).unwrap();
            a.request_transport("octa", "sphere", true, &opts).unwrap();
            req_at = Some(step);
        }
        let ans = (assets_ready(&a), pair(&a));
        trace.push((d, ans));
        if req_at.is_some() && pair(&a) == (true, true) {
            break;
        }
        sleep_ms();
    }
    let req_at = req_at.expect("assets never ready");
    assert_eq!(pair(&a), (true, true));
    let log = a.log().clone();
    let steps: Vec<u64> = log
        .entries
        .iter()
        .filter(|(_, d)| matches!(d, Delivery::TransportReady(..)))
        .map(|(s, _)| *s)
        .collect();
    assert_eq!(steps.len(), 2);
    assert_eq!(
        steps[0], steps[1],
        "derived and forward delivered at one step"
    );
    let pool_b = Arc::new(JobPool::new(1));
    let mut scene_b = SceneBuffers::new(ctx).unwrap();
    let mut b = ready_pair(&pool_b, Schedule::Replay(log.clone()));
    b.request("sphere").unwrap();
    b.request("octa").unwrap();
    for (step, (deliveries, ans)) in trace.iter().enumerate() {
        let step = step as u64;
        let d = b.step(ctx, &mut scene_b, step, 20_000).unwrap();
        if step == req_at {
            b.request_transport("sphere", "octa", true, &opts).unwrap();
            b.request_transport("octa", "sphere", true, &opts).unwrap();
        }
        assert_eq!(&d, deliveries, "deliveries differ at step {step}");
        assert_eq!(
            &(assets_ready(&b), pair(&b)),
            ans,
            "state differs at step {step}"
        );
    }
    assert_eq!(b.log(), &log);
    assert_inverse(
        b.transport("sphere", "octa", true).unwrap(),
        b.transport("octa", "sphere", true).unwrap(),
    );
}
