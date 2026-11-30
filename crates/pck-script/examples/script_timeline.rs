//! Standalone pck-script example: compile timelines, run two objects, execute a point program.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::isa;
use pck_script::compile;
use pck_script::runtime::{Host, ObjectId, Runtime, SpawnOptions};

/// A host whose assets and transports are always ready.
struct AlwaysReady;

impl Host for AlwaysReady {
    fn asset_ready(&mut self, _object: ObjectId, _asset: &str) -> bool {
        true
    }

    fn transport_ready(&mut self, _object: ObjectId, _from: &str, _to: &str) -> bool {
        true
    }
}

/// Waits 0.5 s, then signals while tweening `swirl` from 1 to 3 over one second, in parallel.
const LEADER: &str = "
param swirl = 1.0;
timeline {
  wait 0.5;
  par {
    { signal \"beat\"; }
    { tween swirl to 3.0 over 1.0 ease linear; }
  }
}
point {
  let l = clamp(1.55 * t - 0.55 * seed.w, 0, 1);
  let e = l * l * l * (l * (6 * l - 15) + 10);
  pos = mix(a.pos, b.pos, e) + 0.1 * seed.xyz * sin(PI * e);
  color = mix(a.color, b.color, e);
}
";

/// Waits for the leader's signal, then tweens its own `swirl`.
const FOLLOWER: &str = "
param swirl = 1.0;
timeline {
  await \"beat\";
  tween swirl to 3.0 over 1.0 ease linear;
}
";

fn main() {
    let leader = compile(LEADER).expect("compile leader");
    let follower = compile(FOLLOWER).expect("compile follower");
    let mut runtime = Runtime::new();
    let a = runtime.spawn("leader", "cube", &leader, SpawnOptions::default());
    let b = runtime.spawn("follower", "cube", &follower, SpawnOptions::default());
    let mut host = AlwaysReady;

    let dt = 1.0f32 / 120.0;
    let swirl = |rt: &Runtime, id: ObjectId| rt.state(id).expect("object exists").params[0][0];
    // Closed form of the leader: 1 + 2 * clamp(t - 0.5, 0, 1) at local time t.
    let closed = |step: u32| {
        let t = f64::from(step) * f64::from(dt);
        1.0 + 2.0 * (t - 0.5).clamp(0.0, 1.0)
    };

    let (mut mid_err, mut mid_value) = (f64::NAN, 0.0f32);
    for step in 1..=240u32 {
        runtime.step(dt, &mut host);
        if step == 30 {
            // Before the signal the follower has not moved.
            assert_eq!(swirl(&runtime, b), 1.0, "follower moved before the signal");
        }
        if step == 90 {
            mid_value = swirl(&runtime, a);
            mid_err = (f64::from(mid_value) - closed(step)).abs();
        }
    }
    let end_value = swirl(&runtime, a);
    let end_err = (f64::from(end_value) - closed(240)).abs();
    println!(
        "leader swirl: step 90 = {mid_value} (closed form {}), step 240 = {end_value} (closed form {})",
        closed(90),
        closed(240)
    );
    println!("errors: mid {mid_err:e}, end {end_err:e}");
    assert!(mid_err <= 1e-5, "mid-run tween error {mid_err}");
    assert!(end_err <= 1e-5, "final tween error {end_err}");
    let follower_end = swirl(&runtime, b);
    println!("follower swirl after 240 steps = {follower_end}");
    assert!(
        (f64::from(follower_end) - 3.0).abs() <= 1e-5,
        "follower did not finish its tween: {follower_end}"
    );
    assert_eq!(runtime.object_count(), 2);

    // Workload R point program on the CPU VM at fixed inputs against the closed form.
    let (t, w) = (0.7f64, 0.25f64);
    let l = (1.55 * t - 0.55 * w).clamp(0.0, 1.0);
    let e = l * l * l * (l * (6.0 * l - 15.0) + 10.0);
    let (pa, pb, dir) = (
        [1.5f64, -2.25, 3.0],
        [-0.5f64, 1.0, 2.5],
        [0.3f64, -0.5, 0.8],
    );
    let mut regs = [[0.0f32; 4]; 32];
    regs[0] = [pa[0] as f32, pa[1] as f32, pa[2] as f32, 0.0];
    regs[3] = [pb[0] as f32, pb[1] as f32, pb[2] as f32, 0.0];
    regs[2] = [0.2, 0.4, 0.6, 1.0];
    regs[5] = [0.9, 0.1, 0.3, 1.0];
    regs[6] = [dir[0] as f32, dir[1] as f32, dir[2] as f32, w as f32];
    regs[7] = [t as f32, 0.0, 0.0, 0.0];
    isa::exec(&leader.point.code, &mut regs, &leader.point.pool).expect("point program runs");
    let bump = 0.1 * (std::f64::consts::PI * e).sin();
    let mut err = (f64::from(regs[2][0]) - (0.2 + (0.9 - 0.2) * e)).abs();
    for ((out, (a, b)), d) in regs[0].iter().zip(pa.iter().zip(&pb)).zip(&dir) {
        let want = a + (b - a) * e + bump * d;
        err = err.max((f64::from(*out) - want).abs());
    }
    println!(
        "R point program: e = {e:.6}, pos {:?}, max error {err:e}",
        &regs[0][..3]
    );
    assert!(err <= 1e-5, "R point program error {err}");

    println!("script_timeline: all checks passed");
}
