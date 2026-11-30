//! Cost of `Runtime::step`: a loose timing guard, allocation counts with a counting global
//! allocator, and the host-call discipline (no polling mid-tween, cached "not ready" answers).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::{Duration, Instant};

use pck_script::runtime::{Host, ObjectId, Runtime, SpawnOptions};
use pck_script::{compile, CompiledScript};

thread_local! {
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

fn bump(bytes: usize) {
    let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
    let _ = BYTES.try_with(|c| c.set(c.get() + bytes));
}

/// Counts allocations made by the thread that runs the test (serial stepping stays on it).
struct Counting;

// SAFETY: every method forwards to `System` with unchanged arguments; the counters are
// const-initialised thread locals without destructors, so counting never allocates.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        bump(layout.size());
        System.alloc(layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        bump(layout.size());
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        bump(new_size);
        System.realloc(ptr, layout, new_size)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn counts() -> (usize, usize) {
    (ALLOCS.with(Cell::get), BYTES.with(Cell::get))
}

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

/// The D workload script: wait, a tween in parallel with a morph, a morph back, a set.
fn d_script(i: usize) -> CompiledScript {
    let wait = (1 + i % 13) as f32 / 120.0;
    let src = format!(
        "param mult = 1.0; timeline {{ loop {{ wait {wait}; par {{ {{ tween mult to 1.0 over 0.25; }} \
         {{ morph \"target\" over 1.0; }} }} morph \"source\" over 1.0; set mult = 0.75; }} }}"
    );
    compile(&src).unwrap_or_else(|e| panic!("compile failed: {e}\n{src}"))
}

/// Tasks start and end (par, repeat, tween, wait, set) but no event is ever produced.
fn quiet_script(i: usize) -> CompiledScript {
    let wait = (1 + i % 5) as f32 / 100.0;
    let src = format!(
        "param a = 0.0; param b = 0.0; timeline {{ loop {{ wait {wait}; par {{ {{ tween a to 1.0 over 0.1; }} \
         {{ wait 0.05; set b = 1.0; }} }} set a = 0.0; repeat 2 {{ tween b to 0.0 over 0.03; }} }} }}"
    );
    compile(&src).unwrap_or_else(|e| panic!("compile failed: {e}\n{src}"))
}

fn spawn_all(rt: &mut Runtime, n: usize, script: fn(usize) -> CompiledScript) {
    for i in 0..n {
        let opts = SpawnOptions {
            phase: (i % 17) as f32 * 0.037,
            speed: 0.5 + (i % 4) as f32 * 0.25,
            ..SpawnOptions::default()
        };
        rt.spawn(&format!("o{i}"), "source", &script(i), opts);
    }
}

const DT: f32 = 1.0 / 120.0;

/// A host that answers like the engine: assets are loaded, a transport becomes ready
/// `delay` steps after it is first requested, and the generation advances once per delivery.
struct EngineHost {
    step: u64,
    delay: u64,
    generation: u64,
    /// Per object: `(from, to, step of request)`.
    requests: Vec<Vec<(String, String, u64)>>,
}

impl EngineHost {
    fn new(objects: usize, delay: u64) -> Self {
        Self {
            step: 0,
            delay,
            generation: 0,
            requests: vec![Vec::new(); objects],
        }
    }

    /// Called before each step: count the transports that are delivered on it.
    fn begin_step(&mut self, step: u64) {
        self.step = step;
        let (delay, now) = (self.delay, self.step);
        let delivered = self
            .requests
            .iter()
            .flatten()
            .filter(|r| r.2 + delay == now)
            .count();
        self.generation += u64::try_from(delivered).unwrap_or(0);
    }
}

impl Host for EngineHost {
    fn asset_ready(&mut self, _object: ObjectId, _asset: &str) -> bool {
        true
    }
    fn transport_ready(&mut self, object: ObjectId, from: &str, to: &str) -> bool {
        let slot = &mut self.requests[usize::try_from(object.0).unwrap_or(0)];
        if let Some(r) = slot.iter().find(|r| r.0 == from && r.1 == to) {
            return self.step >= r.2 + self.delay;
        }
        slot.push((from.to_string(), to.to_string(), self.step));
        self.delay == 0
    }
    fn generation(&self) -> u64 {
        self.generation
    }
}

/// One fresh run of `n` D objects stepped like the engine does (ready-after-delay host, events
/// consumed every step): the duration and the event count of every step.
fn run_once(n: usize, steps: u64, threshold: usize) -> (Vec<Duration>, Vec<usize>) {
    let mut rt = Runtime::new();
    rt.set_parallel_threshold(threshold);
    spawn_all(&mut rt, n, d_script);
    let mut host = EngineHost::new(n, 5);
    let mut events = Vec::new();
    let mut times = Vec::new();
    let mut counts = Vec::new();
    for k in 0..steps {
        host.begin_step(k);
        let t0 = Instant::now();
        rt.step(DT, &mut host);
        times.push(t0.elapsed());
        rt.drain_events_into(&mut events);
        counts.push(events.len());
    }
    (times, counts)
}

/// Summary of a deterministic workload: per step index, the minimum duration over `reps`
/// identical runs (which removes scheduling noise, not workload cost).
struct Profile {
    median: Duration,
    p99: Duration,
    max: Duration,
    /// Mean event count of the slowest 1% of steps and of the median step.
    slow_events: f64,
    median_events: usize,
}

fn profile(n: usize, steps: u64, threshold: usize, reps: usize) -> Profile {
    let (mut best, counts) = run_once(n, steps, threshold);
    for _ in 1..reps {
        let (times, _) = run_once(n, steps, threshold);
        for (b, t) in best.iter_mut().zip(times) {
            *b = (*b).min(t);
        }
    }
    let mut order: Vec<usize> = (0..best.len()).collect();
    order.sort_by_key(|&i| best[i]);
    let at = |q: usize| order[(order.len() * q / 100).min(order.len() - 1)];
    let slow = &order[order.len() - (order.len() / 100).max(1)..];
    let slow_events = slow.iter().map(|&i| counts[i]).sum::<usize>() as f64 / slow.len() as f64;
    Profile {
        median: best[at(50)],
        p99: best[at(99)],
        max: best[order[order.len() - 1]],
        slow_events,
        median_events: counts[at(50)],
    }
}

fn report(label: &str, p: &Profile) {
    println!(
        "{label}: median {:?}, p99 {:?}, max {:?}, p99/median {:.1}; events: slowest 1% {:.1} vs median step {}",
        p.median,
        p.p99,
        p.max,
        p.p99.as_secs_f64() / p.median.as_secs_f64().max(1e-9),
        p.slow_events,
        p.median_events
    );
}

#[test]
fn per_step_cost_and_tail_for_engine_like_workloads() {
    let p = profile(1000, 600, usize::MAX, 5);
    report("1000 D objects, serial (min of 5 runs)", &p);
    assert!(
        p.median < Duration::from_millis(1),
        "median step {:?}",
        p.median
    );
    assert!(
        p.p99 <= p.median * 8,
        "tail: p99 {:?} vs median {:?}",
        p.p99,
        p.median
    );

    let serial = profile(10_000, 300, usize::MAX, 3);
    report("10000 D objects, serial (min of 3 runs)", &serial);
    let parallel = profile(10_000, 300, 4096, 3);
    report("10000 D objects, parallel (min of 3 runs)", &parallel);
    assert!(
        serial.median < Duration::from_millis(10),
        "median step {:?}",
        serial.median
    );
}

#[test]
fn steady_state_steps_without_events_allocate_nothing() {
    let mut rt = Runtime::new();
    rt.set_parallel_threshold(usize::MAX);
    spawn_all(&mut rt, 200, quiet_script);
    let mut host = Ready;
    for _ in 0..600 {
        rt.step(DT, &mut host);
    }
    let probe = ObjectId(7);
    let mut moved = 0.0f32;
    let mut last = rt.state(probe).unwrap().params[0][0];
    let (a0, b0) = counts();
    for _ in 0..200 {
        rt.step(DT, &mut host);
        let now = rt.state(probe).unwrap().params[0][0];
        moved += (now - last).abs();
        last = now;
    }
    let (a1, b1) = counts();
    assert!(moved > 1.0, "tasks must keep starting and ending: {moved}");
    assert!(rt.drain_events().is_empty());
    assert_eq!((a1 - a0, b1 - b0), (0, 0), "allocations in 200 quiet steps");
}

#[test]
fn steady_state_steps_with_events_allocate_nothing() {
    let mut rt = Runtime::new();
    rt.set_parallel_threshold(usize::MAX);
    spawn_all(&mut rt, 1000, d_script);
    let mut host = Ready;
    let mut events = Vec::new();
    for _ in 0..2400 {
        rt.step(DT, &mut host);
        rt.drain_events_into(&mut events);
    }
    let (a0, b0) = counts();
    let mut produced = 0;
    for _ in 0..200 {
        rt.step(DT, &mut host);
        rt.drain_events_into(&mut events);
        produced += events.len();
    }
    let (a1, b1) = counts();
    println!(
        "200 D steps, 1000 objects: {produced} events, {} allocations, {} bytes",
        a1 - a0,
        b1 - b0
    );
    assert!(
        produced > 1000,
        "the window must contain morph events: {produced}"
    );
    assert_eq!(
        (a1 - a0, b1 - b0),
        (0, 0),
        "allocations in 200 event-producing steps"
    );
}

/// Host that counts its calls and exposes a delivery generation.
struct Counted {
    ready: bool,
    generation: u64,
    asset_calls: usize,
    transport_calls: usize,
}

impl Host for Counted {
    fn asset_ready(&mut self, _object: ObjectId, _asset: &str) -> bool {
        self.asset_calls += 1;
        self.ready
    }
    fn transport_ready(&mut self, _object: ObjectId, _from: &str, _to: &str) -> bool {
        self.transport_calls += 1;
        self.ready
    }
    fn generation(&self) -> u64 {
        self.generation
    }
}

fn counted() -> Counted {
    Counted {
        ready: false,
        generation: 0,
        asset_calls: 0,
        transport_calls: 0,
    }
}

#[test]
fn host_is_not_polled_mid_tween_or_for_unchanged_generations() {
    let mut rt = Runtime::new();
    let tweener = rt.spawn(
        "t",
        "a",
        &compile("param p = 0.0; timeline { tween p to 1.0 over 100.0; }").unwrap(),
        SpawnOptions::default(),
    );
    let morpher = rt.spawn(
        "m",
        "a",
        &compile("timeline { morph \"b\" over 1.0; }").unwrap(),
        SpawnOptions::default(),
    );
    let mut host = counted();
    for _ in 0..30 {
        rt.step(0.01, &mut host);
    }
    assert_eq!(rt.state(morpher).unwrap().target, None);
    assert_eq!(
        (host.asset_calls, host.transport_calls),
        (1, 1),
        "one request, then cached while the generation is unchanged"
    );
    host.ready = true;
    host.generation = 1;
    rt.step(0.01, &mut host);
    assert_eq!(rt.state(morpher).unwrap().target.as_deref(), Some("b"));
    assert_eq!((host.asset_calls, host.transport_calls), (2, 2));
    for _ in 0..50 {
        rt.step(0.01, &mut host);
    }
    assert_eq!(
        (host.asset_calls, host.transport_calls),
        (2, 2),
        "a running morph and a running tween never call the host"
    );
    assert!(rt.state(tweener).unwrap().params[0][0] > 0.0);
}

#[test]
fn hosts_without_generation_are_asked_every_step() {
    struct Plain(usize);
    impl Host for Plain {
        fn asset_ready(&mut self, _object: ObjectId, _asset: &str) -> bool {
            self.0 += 1;
            false
        }
        fn transport_ready(&mut self, _object: ObjectId, _from: &str, _to: &str) -> bool {
            false
        }
    }
    let mut rt = Runtime::new();
    rt.spawn(
        "m",
        "a",
        &compile("timeline { morph \"b\" over 1.0; }").unwrap(),
        SpawnOptions::default(),
    );
    let mut host = Plain(0);
    for _ in 0..10 {
        rt.step(0.01, &mut host);
    }
    assert_eq!(host.0, 10);
}
