//! Object-table caching: bytes equal a from-scratch build for every frame of a varied
//! sequence, and the CPU frame path does not allocate in the steady state.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
// The counting allocator below wraps the system allocator; it is test-binary code, not library
// code, and needs `unsafe` by the shape of `GlobalAlloc`.
#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use pck_bake::{BakeOptions, TransportOptions};
use pck_core::traits::ImportOptions;
use pck_core::transport::Transport;
use pck_engine::assets::{AssetSource, AssetSpec, AssetStore};
use pck_engine::camera::Camera;
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::events::Schedule;
use pck_engine::jobs::JobPool;
use pck_engine::objects::{FrameInputs, FrameObjects, ObjectTable};
use pck_engine::scene::{
    AssetDesc, BlendDesc, CameraDesc, ModeDesc, ObjectDesc, RenderDesc, SceneDesc,
};
use pck_gpu::scene::SceneBuffers;
use pck_gpu::{ContextOptions, GpuContext};
use pck_io::Registry;
use pck_script::runtime::{Event, Host, ObjectId, ObjectState};

/// Counts heap allocations made while the current thread has counting switched on.
struct Counting;

static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
}

fn note() {
    if COUNTING.try_with(Cell::get).unwrap_or(false) {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    }
}

// SAFETY: every method forwards unchanged to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note();
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note();
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note();
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Allocations made by `f` on this thread.
fn count_allocations(f: impl FnOnce()) -> u64 {
    let before = ALLOCATIONS.load(Ordering::Relaxed);
    COUNTING.with(|c| c.set(true));
    f();
    COUNTING.with(|c| c.set(false));
    ALLOCATIONS.load(Ordering::Relaxed) - before
}

static CTX: OnceLock<GpuContext> = OnceLock::new();

fn ctx() -> &'static GpuContext {
    CTX.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions::default())
            .unwrap_or_else(|e| panic!("object tests need a hardware GPU adapter: {e}"))
    })
}

fn state(source: &str, target: Option<&str>, t: f32, position: [f32; 3]) -> ObjectState {
    ObjectState {
        name: "o".into(),
        source: source.into(),
        target: target.map(str::to_string),
        morph_t: t,
        params: [[0.0; 4]; 8],
        position,
        rotation: [0.0; 3],
        scale: [1.0; 3],
        density: 1.0,
        energy: 1.0,
        time: 0.0,
        speed: 1.0,
        paused: false,
        finished: false,
    }
}

/// Assets and transports shared by both tables of a comparison.
struct World {
    assets: AssetStore,
    /// Owns the GPU buffers the uploaded atlases live in.
    _scene: SceneBuffers,
}

fn world() -> World {
    let mut assets = AssetStore::new(
        Arc::new(Registry::with_defaults()),
        Arc::new(JobPool::new(2)),
        Schedule::Live,
    );
    let mut scene = SceneBuffers::new(ctx()).unwrap();
    for (id, uri) in [
        ("torus", "proc:torus"),
        ("octa", "proc:octahedron"),
        ("sphere", "proc:sphere"),
    ] {
        let spec = AssetSpec {
            source: AssetSource::Uri(uri.to_string()),
            import: ImportOptions::default(),
            bake: BakeOptions {
                atoms_log2: 6,
                ..BakeOptions::default()
            },
        };
        assets.define(id, spec).unwrap();
        assets.request(id).unwrap();
    }
    let options = TransportOptions::default();
    for fitted in [false, true] {
        assets
            .request_transport("torus", "octa", fitted, &options)
            .unwrap();
        assets
            .request_transport("octa", "sphere", fitted, &options)
            .unwrap();
    }
    for step in 0..20_000u64 {
        assets.step(ctx(), &mut scene, step, u64::MAX).unwrap();
        if assets.transport_ready("octa", "sphere", true)
            && assets.transport_ready("torus", "octa", true)
            && assets.transport_ready("octa", "sphere", false)
            && assets.transport_ready("torus", "octa", false)
            && assets.is_ready("sphere")
        {
            return World {
                assets,
                _scene: scene,
            };
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("assets never became ready");
}

/// A table with three objects: plain, fitted, and a fixed-level additive one.
fn table() -> (ObjectTable, SceneBuffers) {
    let mut table = ObjectTable::new();
    let mut scene = SceneBuffers::new(ctx()).unwrap();
    let script = pck_script::compile("").unwrap();
    let descs = [
        ObjectDesc {
            name: "plain".into(),
            source: "torus".into(),
            q: Some(10),
            ..ObjectDesc::default()
        },
        ObjectDesc {
            name: "fitted".into(),
            source: "torus".into(),
            q: Some(10),
            fit: Some(1.0),
            two_sided: true,
            ..ObjectDesc::default()
        },
        ObjectDesc {
            name: "additive".into(),
            source: "torus".into(),
            q: Some(8),
            level: Some(1),
            blend: BlendDesc::Additive,
            energy: 2.0,
            ..ObjectDesc::default()
        },
    ];
    for (i, desc) in descs.iter().enumerate() {
        table
            .add(ctx(), &mut scene, desc, &script, ObjectId(i as u32), 6)
            .unwrap();
    }
    (table, scene)
}

fn same(a: &FrameObjects, b: &FrameObjects, label: &str) {
    assert!(
        bytemuck::cast_slice::<_, u8>(&a.objects) == bytemuck::cast_slice::<_, u8>(&b.objects),
        "{label}: object bytes differ"
    );
    assert_eq!(a.groups, b.groups, "{label}: groups");
    assert_eq!(a.instance_count, b.instance_count, "{label}: instances");
    assert_eq!(
        a.logical_points, b.logical_points,
        "{label}: logical points"
    );
    assert_eq!(
        a.resident_prims, b.resident_prims,
        "{label}: resident prims"
    );
    assert_eq!(
        a.visible_objects, b.visible_objects,
        "{label}: visible objects"
    );
}

/// One frame of the scripted sequence.
struct Frame {
    states: Vec<ObjectState>,
    events: Vec<Event>,
    camera: usize,
    /// Replace the octa -> sphere transport by a reversed permutation before this frame.
    replace_transport: bool,
}

fn started(i: u32, from: &str, to: &str) -> Event {
    Event::MorphStarted {
        object: ObjectId(i),
        from: from.into(),
        to: to.into(),
    }
}

fn completed(i: u32, from: &str, to: &str) -> Event {
    Event::MorphCompleted {
        object: ObjectId(i),
        from: from.into(),
        to: to.into(),
    }
}

fn sequence() -> Vec<Frame> {
    let rest =
        |a: ObjectState, b: ObjectState| vec![a, b, state("torus", None, 0.0, [0.0, 0.5, 0.0])];
    let origin = [0.0; 3];
    let mut moved = state("torus", None, 0.0, [1.0, 0.0, 0.0]);
    moved.rotation = [10.0, 20.0, 30.0];
    let mut scaled = state("torus", None, 0.0, origin);
    scaled.scale = [2.0, 1.0, 0.5];
    scaled.density = 0.5;
    let f = |states, events, camera, replace_transport| Frame {
        states,
        events,
        camera,
        replace_transport,
    };
    vec![
        f(
            rest(
                state("torus", None, 0.0, origin),
                state("torus", None, 0.0, origin),
            ),
            vec![],
            0,
            false,
        ),
        f(rest(moved.clone(), scaled.clone()), vec![], 0, false),
        f(
            rest(
                state("torus", Some("octa"), 0.4, [1.0, 0.0, 0.0]),
                state("torus", Some("octa"), 0.7, origin),
            ),
            vec![started(0, "torus", "octa"), started(1, "torus", "octa")],
            0,
            false,
        ),
        f(
            rest(
                state("torus", Some("octa"), 0.8, [1.0, 0.0, 0.0]),
                state("torus", Some("octa"), 0.9, origin),
            ),
            vec![],
            0,
            false,
        ),
        f(
            rest(
                state("octa", None, 0.0, [1.0, 0.0, 0.0]),
                state("torus", Some("octa"), 0.95, origin),
            ),
            vec![completed(0, "torus", "octa")],
            0,
            false,
        ),
        f(
            rest(
                state("octa", Some("sphere"), 0.2, [1.0, 0.0, 0.0]),
                state("torus", Some("octa"), 0.99, origin),
            ),
            vec![started(0, "octa", "sphere")],
            0,
            false,
        ),
        f(
            rest(
                state("octa", Some("sphere"), 0.5, [1.0, 0.0, 0.0]),
                moved.clone(),
            ),
            vec![started(0, "octa", "sphere")],
            0,
            true,
        ),
        f(
            rest(
                state("octa", Some("sphere"), 0.6, [1.0, 0.0, 0.0]),
                state("octa", None, 0.0, origin),
            ),
            vec![completed(1, "torus", "octa")],
            1,
            false,
        ),
        f(
            rest(
                state("sphere", None, 0.0, [1.0, 0.0, 0.0]),
                state("octa", Some("sphere"), 0.0, origin),
            ),
            vec![completed(0, "octa", "sphere"), started(1, "octa", "sphere")],
            1,
            false,
        ),
        f(
            rest(
                state("sphere", None, 0.0, [-1.0, 0.0, 0.0]),
                state("octa", Some("sphere"), 0.3, origin),
            ),
            vec![],
            0,
            false,
        ),
    ]
}

fn run(canonical: bool) {
    let mut world = world();
    let (mut cached, mut cached_scene) = table();
    let (mut fresh, mut fresh_scene) = table();
    let cameras = [
        Camera::from_desc(&CameraDesc::default()),
        Camera::from_desc(&CameraDesc {
            eye: [2.0, 1.0, 4.0],
            ..CameraDesc::default()
        }),
    ];
    let render = RenderDesc::default();
    let mut epoch = 0u64;
    for (n, frame) in sequence().into_iter().enumerate() {
        if frame.replace_transport {
            let perm: Vec<u32> = (0..64u32).rev().collect();
            let t = Transport {
                perm,
                mean_sq_cost: 0.0,
                identity_mean_sq_cost: 0.0,
            };
            world
                .assets
                .set_transport("octa", "sphere", false, t)
                .unwrap();
            epoch += 1;
        }
        for e in &frame.events {
            cached
                .on_event(ctx(), &mut cached_scene, &world.assets, e, &render)
                .unwrap();
            fresh
                .on_event(ctx(), &mut fresh_scene, &world.assets, e, &render)
                .unwrap();
        }
        let camera = &cameras[frame.camera];
        let inputs = FrameInputs {
            assets: &world.assets,
            camera,
            render: &render,
            jit_ready: &|_, _| false,
            asset_epoch: epoch,
            canonical,
        };
        let got = cached
            .update(frame.states.iter().map(Some), &inputs)
            .clone();
        let tagged: Vec<(ObjectId, ObjectState)> = frame
            .states
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let mut s = s.clone();
                if canonical && s.morph_t <= 0.0 {
                    s.target = None;
                    s.morph_t = 0.0;
                }
                (ObjectId(i as u32), s)
            })
            .collect();
        let want = fresh.build(&tagged, &world.assets, camera, &render, &|_| false);
        same(&got, &want, &format!("frame {n}"));
        // A second update with nothing changed is served from the cache and stays identical.
        let again = cached
            .update(frame.states.iter().map(Some), &inputs)
            .clone();
        same(&again, &want, &format!("frame {n} repeated"));
    }
}

#[test]
fn cached_records_equal_a_from_scratch_build() {
    run(false);
}

#[test]
fn cached_records_equal_a_from_scratch_build_with_canonical_morphs() {
    run(true);
}

/// A host that never has anything ready, to measure the script runtime's own allocations.
struct Idle;

impl Host for Idle {
    fn asset_ready(&mut self, _object: ObjectId, _asset: &str) -> bool {
        false
    }
    fn transport_ready(&mut self, _object: ObjectId, _from: &str, _to: &str) -> bool {
        false
    }
}

#[test]
fn the_steady_state_frame_path_does_not_allocate() {
    let objects: Vec<ObjectDesc> = (0..256u32)
        .map(|i| ObjectDesc {
            name: format!("o{i}"),
            source: "s".into(),
            q: Some(4),
            position: [
                (i % 16) as f32 * 0.2 - 1.5,
                (i / 16) as f32 * 0.2 - 1.5,
                0.0,
            ],
            scale: [0.08; 3],
            ..ObjectDesc::default()
        })
        .collect();
    let scene = SceneDesc {
        assets: [(
            "s".to_string(),
            AssetDesc {
                proc: Some("sphere".into()),
                ..AssetDesc::default()
            },
        )]
        .into_iter()
        .collect(),
        objects,
        render: RenderDesc {
            width: 128,
            height: 128,
            mode: ModeDesc::Fast,
            atoms_log2: 6,
            ..RenderDesc::default()
        },
        ..SceneDesc::default()
    };
    let ctx = GpuContext::new_blocking(&ContextOptions::default()).unwrap();
    let mut engine = Engine::new(ctx, scene, EngineOptions::default()).unwrap();
    // Serial runtime stepping, so rayon's job injection is not part of the measurement.
    engine.runtime_mut().set_parallel_threshold(usize::MAX);
    assert!(engine.settle(2_000_000).unwrap());
    for _ in 0..30 {
        engine.frame().unwrap();
    }
    let dt = 1.0 / 120.0;
    let mut step_allocations = 0;
    let mut build_allocations = 0;
    for _ in 0..100 {
        step_allocations += count_allocations(|| {
            engine.step(dt).unwrap();
        });
        build_allocations += count_allocations(|| engine.build_records_only());
    }
    let mut runtime_allocations = 0;
    for _ in 0..100 {
        runtime_allocations += count_allocations(|| engine.runtime_mut().step(dt, &mut Idle));
    }
    let render_allocations = count_allocations(|| engine.render().unwrap());
    println!(
        "allocations over 100 steady frames at K = 256: Engine::step {step_allocations} \
         (Runtime::step alone {runtime_allocations}), object build {build_allocations}; one \
         Engine::render {render_allocations} (includes wgpu staging and encoding)"
    );
    assert_eq!(
        build_allocations, 0,
        "object build allocates in the steady state"
    );
    assert!(
        step_allocations <= runtime_allocations,
        "Engine::step allocates {step_allocations} times beyond Runtime::step ({runtime_allocations})"
    );
}

#[test]
fn the_word_heap_does_not_grow_with_morph_cycles() {
    const OBJECTS: u32 = 64;
    const CYCLES: usize = 10_000;
    for exact in [true, false] {
        let mut world = world();
        let fwd = world
            .assets
            .transport("torus", "octa", false)
            .unwrap()
            .perm
            .clone();
        let back: Vec<u32> = if exact {
            let mut inverse = vec![0u32; fwd.len()];
            for (a, &b) in fwd.iter().enumerate() {
                inverse[b as usize] = a as u32;
            }
            inverse
        } else {
            (0..fwd.len() as u32).rev().collect()
        };
        let reverse = Transport {
            perm: back,
            mean_sq_cost: 0.0,
            identity_mean_sq_cost: 0.0,
        };
        world
            .assets
            .set_transport("octa", "torus", false, reverse)
            .unwrap();
        let mut table = ObjectTable::new();
        let mut scene = SceneBuffers::new(ctx()).unwrap();
        let script = pck_script::compile("").unwrap();
        for i in 0..OBJECTS {
            let desc = ObjectDesc {
                name: format!("o{i}"),
                source: "torus".into(),
                q: Some(4),
                ..ObjectDesc::default()
            };
            table
                .add(ctx(), &mut scene, &desc, &script, ObjectId(i), 6)
                .unwrap();
        }
        let render = RenderDesc::default();
        let mut after_warmup = 0;
        for cycle in 0..CYCLES {
            for (from, to) in [("torus", "octa"), ("octa", "torus")] {
                for i in 0..OBJECTS {
                    let e = started(i, from, to);
                    table
                        .on_event(ctx(), &mut scene, &world.assets, &e, &render)
                        .unwrap();
                }
                for i in 0..OBJECTS {
                    let e = completed(i, from, to);
                    table
                        .on_event(ctx(), &mut scene, &world.assets, &e, &render)
                        .unwrap();
                }
            }
            if cycle == 3 {
                after_warmup = scene.used().words;
            }
        }
        assert_eq!(
            scene.used().words,
            after_warmup,
            "heap grew (exact inverse: {exact})"
        );
        if exact {
            for i in 0..OBJECTS {
                assert!(
                    table.ident(ObjectId(i)).is_none(),
                    "object {i} should be back at the identity"
                );
            }
        }
    }
}
