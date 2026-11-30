//! Object table morph bookkeeping: permutations, identity continuity, transport overrides, camera.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use glam::{Vec3, Vec4};
use pck_bake::BakeOptions;
use pck_core::abi::{NONE, OBJ_MORPHING};
use pck_core::traits::ImportOptions;
use pck_core::transport::Transport;
use pck_engine::assets::{AssetSource, AssetSpec, AssetStore};
use pck_engine::camera::Camera;
use pck_engine::events::Schedule;
use pck_engine::jobs::JobPool;
use pck_engine::objects::{FrameObjects, ObjectTable};
use pck_engine::scene::{CameraDesc, ObjectDesc, RenderDesc};
use pck_engine::EngineError;
use pck_gpu::scene::SceneBuffers;
use pck_gpu::{ContextOptions, GpuContext};
use pck_io::Registry;
use pck_script::runtime::{Event, ObjectId, ObjectState};

static CTX: OnceLock<GpuContext> = OnceLock::new();

fn ctx() -> &'static GpuContext {
    CTX.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions::default())
            .unwrap_or_else(|e| panic!("object tests need a hardware GPU adapter: {e}"))
    })
}

struct Rig {
    assets: AssetStore,
    scene: SceneBuffers,
    table: ObjectTable,
    render: RenderDesc,
    camera: Camera,
}

fn rig() -> Rig {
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
    for step in 0..20_000u64 {
        assets.step(ctx(), &mut scene, step, u64::MAX).unwrap();
        if ["torus", "octa", "sphere"]
            .iter()
            .all(|a| assets.is_ready(a))
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(assets.is_ready("sphere"), "assets never became ready");
    Rig {
        assets,
        scene,
        table: ObjectTable::new(),
        render: RenderDesc::default(),
        camera: Camera::from_desc(&CameraDesc::default()),
    }
}

impl Rig {
    fn add(&mut self, desc: &ObjectDesc, script: &str, id: u32) {
        let compiled = pck_script::compile(script).unwrap();
        self.table
            .add(ctx(), &mut self.scene, desc, &compiled, ObjectId(id), 6)
            .unwrap();
    }

    fn build(
        &mut self,
        states: &[(ObjectId, ObjectState)],
        jit: &dyn Fn(u64) -> bool,
    ) -> FrameObjects {
        self.table
            .build(states, &self.assets, &self.camera, &self.render, jit)
    }

    fn event(&mut self, e: &Event) -> Result<(), EngineError> {
        self.table
            .on_event(ctx(), &mut self.scene, &self.assets, e, &self.render)
    }

    fn words(&self, base: u32, n: usize) -> Vec<u32> {
        let bytes = ctx()
            .read_buffer(
                self.scene.buffers().words,
                u64::from(base) * 4,
                n as u64 * 4,
            )
            .unwrap();
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn set_perm(&mut self, from: &str, to: &str, fitted: bool, perm: Vec<u32>) {
        let t = Transport {
            perm,
            mean_sq_cost: 0.0,
            identity_mean_sq_cost: 0.0,
        };
        self.assets.set_transport(from, to, fitted, t).unwrap();
    }
}

fn state(source: &str) -> ObjectState {
    ObjectState {
        name: "o".into(),
        source: source.into(),
        target: None,
        morph_t: 0.0,
        params: [[0.0; 4]; 8],
        position: [0.0; 3],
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

fn desc(source: &str) -> ObjectDesc {
    ObjectDesc {
        source: source.into(),
        q: Some(20),
        ..ObjectDesc::default()
    }
}

fn started(object: u32, from: &str, to: &str) -> Event {
    Event::MorphStarted {
        object: ObjectId(object),
        from: from.into(),
        to: to.into(),
    }
}

fn completed(object: u32, from: &str, to: &str) -> Event {
    Event::MorphCompleted {
        object: ObjectId(object),
        from: from.into(),
        to: to.into(),
    }
}

fn no_jit(_: u64) -> bool {
    false
}

#[test]
fn replaced_transport_uploads_a_fresh_permutation() {
    let mut rig = rig();
    let p1: Vec<u32> = (0..64).map(|i| (5 * i + 3) % 64).collect();
    let p2: Vec<u32> = (0..64).map(|i| (7 * i + 1) % 64).collect();
    rig.set_perm("torus", "octa", false, p1.clone());
    rig.add(&desc("torus"), "", 0);
    rig.add(&desc("torus"), "", 1);
    rig.event(&started(0, "torus", "octa")).unwrap();
    rig.event(&completed(0, "torus", "octa")).unwrap();
    rig.set_perm("torus", "octa", false, p2.clone());
    rig.event(&started(1, "torus", "octa")).unwrap();
    let mut st = state("torus");
    st.target = Some("octa".into());
    let o = rig.build(&[(ObjectId(1), st)], &no_jit).objects[1];
    assert_ne!(o.ids[0], NONE, "object 1 must be morphing");
    assert_eq!(o.mode[2] & OBJ_MORPHING, OBJ_MORPHING);
    assert_eq!(rig.words(o.ids[0], 64), p2);
}

#[test]
fn morph_installs_permutation_and_shares_it() {
    let mut rig = rig();
    let perm: Vec<u32> = (0..64).map(|i| (5 * i + 3) % 64).collect();
    rig.set_perm("torus", "octa", false, perm.clone());
    for i in 0..3 {
        rig.add(&desc("torus"), "", i);
    }
    rig.event(&started(0, "torus", "octa")).unwrap();
    rig.event(&started(1, "torus", "octa")).unwrap();
    assert_eq!(rig.table.perm(ObjectId(0)).unwrap(), perm.as_slice());
    assert!(rig.table.perm(ObjectId(2)).is_none());
    let mut st = state("torus");
    st.target = Some("octa".into());
    st.morph_t = 0.25;
    let states = vec![
        (ObjectId(0), st.clone()),
        (ObjectId(1), st.clone()),
        (ObjectId(2), st),
    ];
    let f = rig.build(&states, &no_jit);
    let o = f.objects[0];
    assert_eq!(o.mode[2] & OBJ_MORPHING, OBJ_MORPHING);
    assert_eq!(o.atlas_b, rig.assets.handle("octa").unwrap().as_abi());
    assert_eq!(o.atlas_a, rig.assets.handle("torus").unwrap().as_abi());
    assert_ne!(o.ids[0], NONE);
    assert_eq!(o.anim[0], 0.25);
    assert_eq!(rig.words(o.ids[0], 64), perm);
    assert_eq!(f.objects[1].ids[0], o.ids[0], "same pair shares one base");
    // Never started: the target has no permutation, so the object renders the source alone.
    let idle = f.objects[2];
    assert_eq!(idle.mode[2] & OBJ_MORPHING, 0);
    assert_eq!(idle.ids[0], NONE);
    assert_eq!(idle.anim[0], 0.0);
    assert_eq!(idle.atlas_a, idle.atlas_b);
}

#[test]
fn missing_transport_names_both_assets() {
    let mut rig = rig();
    rig.add(&desc("torus"), "", 0);
    let err = rig.event(&started(0, "torus", "sphere")).unwrap_err();
    assert!(matches!(err, EngineError::Config(_)), "{err:?}");
    let text = err.to_string();
    assert!(text.contains("torus") && text.contains("sphere"), "{text}");
}

#[test]
fn identity_continuity_across_chained_morphs() {
    let mut rig = rig();
    let p1: Vec<u32> = (0..64).map(|i| (5 * i + 3) % 64).collect();
    let p2: Vec<u32> = (0..64).map(|i| 63 - i).collect();
    rig.set_perm("torus", "octa", false, p1.clone());
    rig.set_perm("octa", "sphere", false, p2.clone());
    rig.add(&desc("torus"), "", 0);
    rig.add(&desc("torus"), "", 1);
    let id = ObjectId(0);
    assert!(rig.table.ident(id).is_none());

    rig.event(&started(0, "torus", "octa")).unwrap();
    rig.event(&completed(0, "torus", "octa")).unwrap();
    rig.event(&started(1, "torus", "octa")).unwrap();
    rig.event(&completed(1, "torus", "octa")).unwrap();
    let mut want1 = vec![0u32; 64];
    for (a, &t) in p1.iter().enumerate() {
        want1[t as usize] = a as u32;
    }
    assert_eq!(rig.table.ident(id).unwrap(), want1.as_slice());
    assert_eq!((want1[3], want1[8]), (0, 1));
    assert!(
        rig.table.perm(id).is_none(),
        "permutation cleared on completion"
    );
    let o = rig.build(&[(id, state("octa"))], &no_jit).objects[0];
    assert_ne!(o.mode[3], NONE);
    assert_eq!(rig.words(o.mode[3], 64), want1);
    assert_eq!(o.ids[0], NONE);
    let base = o.mode[3];

    rig.event(&started(0, "octa", "sphere")).unwrap();
    rig.event(&completed(0, "octa", "sphere")).unwrap();
    rig.event(&started(1, "octa", "sphere")).unwrap();
    rig.event(&completed(1, "octa", "sphere")).unwrap();
    let mut want2 = vec![0u32; 64];
    for (a, &t) in p2.iter().enumerate() {
        want2[t as usize] = want1[a];
    }
    assert_eq!(rig.table.ident(id).unwrap(), want2.as_slice());
    let both = [(id, state("sphere")), (ObjectId(1), state("sphere"))];
    let f = rig.build(&both, &no_jit);
    let (a, b) = (f.objects[0], f.objects[1]);
    // Maps are shared and reference counted: the offset may move, the contract is the content.
    assert_ne!(a.mode[3], NONE);
    assert_eq!(rig.words(a.mode[3], 64), want2);
    assert_eq!(a.mode[3], b.mode[3], "equal histories share one map");
    // The first map's range was released once both objects left it; that the heap stays
    // bounded over repeated cycles is checked by `the_word_heap_does_not_grow_with_morph_cycles`.
    let _ = base;
}

#[test]
fn identity_maps_off_keeps_none() {
    let mut rig = rig();
    rig.render.identity_maps = false;
    rig.set_perm("torus", "octa", false, (0..64).map(|i| 63 - i).collect());
    rig.add(&desc("torus"), "", 0);
    rig.event(&started(0, "torus", "octa")).unwrap();
    rig.event(&completed(0, "torus", "octa")).unwrap();
    assert!(rig.table.ident(ObjectId(0)).is_none());
    let o = rig.build(&[(ObjectId(0), state("octa"))], &no_jit).objects[0];
    assert_eq!(o.mode[3], NONE);
}

#[test]
fn camera_projection_and_visibility() {
    let cam = Camera::from_desc(&CameraDesc::default());
    let clip = cam.view_proj(1.5) * Vec4::new(0.0, 0.0, 0.0, 1.0);
    assert!((clip.x / clip.w).abs() < 1e-6 && (clip.y / clip.w).abs() < 1e-6);
    let up = cam.view_proj(1.5) * Vec4::new(0.0, 1.0, 0.0, 1.0);
    assert!(
        up.y / up.w > 0.0,
        "a point above the target is above the centre"
    );
    let f = cam.focal_px(1080);
    let want = 540.0 / 22.5f32.to_radians().tan();
    assert!(f > 0.0 && (f - want).abs() < 1e-3, "{f} vs {want}");
    assert!((cam.view_depth(Vec3::ZERO) - 3.0).abs() < 1e-6);
    assert!((cam.view_depth(Vec3::new(0.0, 0.0, 10.0)) + 7.0).abs() < 1e-6);
    assert!(cam.sphere_visible(Vec3::ZERO, 1.0, 1.5));
    assert!(!cam.sphere_visible(Vec3::new(0.0, 0.0, 10.0), 1.0, 1.5));
    assert!(!cam.sphere_visible(Vec3::new(100.0, 0.0, 0.0), 1.0, 1.5));
    assert!(cam.sphere_visible(Vec3::new(100.0, 0.0, 0.0), 120.0, 1.5));
    let mut g = pck_core::abi::GpuGlobals::default();
    cam.fill_globals(&mut g, 640, 480);
    assert_eq!(g.cam_pos[..3], [0.0, 0.0, 3.0]);
    assert_eq!(g.viewport[..2], [640.0, 480.0]);
    assert_eq!(g.viewport[3], 0.1);
    assert!((g.viewport[2] - cam.focal_px(480)).abs() < 1e-3);
}
