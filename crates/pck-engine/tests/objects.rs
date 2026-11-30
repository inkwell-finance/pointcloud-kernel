//! Object table: placement, q and logical points, LOD, culling, shared programs and pools, groups.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use glam::{EulerRot, Mat4, Quat, Vec3};
use pck_bake::BakeOptions;
use pck_core::abi::{GpuObject, MAX_GROUPS, NONE, OBJ_MORPHING};
use pck_core::traits::ImportOptions;
use pck_engine::assets::{AssetSource, AssetSpec, AssetStore};
use pck_engine::camera::Camera;
use pck_engine::events::Schedule;
use pck_engine::jobs::JobPool;
use pck_engine::objects::{FrameObjects, GroupKey, ObjectTable};
use pck_engine::scene::{BlendDesc, CameraDesc, ExecDesc, ObjectDesc, RenderDesc};
use pck_gpu::passes::raster::Program;
use pck_gpu::scene::SceneBuffers;
use pck_gpu::{ContextOptions, GpuContext};
use pck_io::Registry;
use pck_script::runtime::{ObjectId, ObjectState};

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

fn mat(o: &GpuObject) -> Mat4 {
    Mat4::from_cols_array_2d(&o.model_a)
}

fn max_col(m: &Mat4) -> f32 {
    [m.x_axis, m.y_axis, m.z_axis]
        .iter()
        .map(|c| c.truncate().length())
        .fold(0.0, f32::max)
}

fn literal_script(lit: &str) -> String {
    format!("point {{ let k = {lit}; pos = a.pos + seed.xyz * k * sin(t); }}")
}

fn no_jit(_: u64) -> bool {
    false
}

fn one(rig: &mut Rig, d: &ObjectDesc, s: &ObjectState) -> GpuObject {
    rig.add(d, "", 0);
    rig.build(&[(ObjectId(0), s.clone())], &no_jit).objects[0]
}

#[test]
fn static_object_matches_hand_computed_placement() {
    let mut rig = rig();
    rig.camera.eye = Vec3::new(0.0, 0.0, 20.0);
    let d = ObjectDesc {
        fit: Some(1.0),
        ..desc("torus")
    };
    let mut st = state("torus");
    st.position = [1.0, 2.0, 3.0];
    st.rotation = [0.0, 90.0, 0.0];
    st.scale = [2.0; 3];
    let o = one(&mut rig, &d, &st);
    let rot = Quat::from_euler(EulerRot::ZYX, 0.0, 90f32.to_radians(), 0.0);
    let expected = Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0))
        * Mat4::from_quat(rot)
        * Mat4::from_scale(Vec3::splat(2.0))
        * Mat4::from_scale(Vec3::splat(1.0))
        * rig.assets.fit_matrix("torus").unwrap();
    let got = mat(&o).to_cols_array();
    for (g, e) in got.iter().zip(expected.to_cols_array()) {
        assert!(
            (g - e).abs() < 1e-5,
            "model_a {got:?} vs {:?}",
            expected.to_cols_array()
        );
    }
    assert_eq!(o.model_a, o.model_b);
    assert_eq!(o.atlas_a, o.atlas_b);
    assert_eq!(o.atlas_a, rig.assets.handle("torus").unwrap().as_abi());
    assert_eq!(o.mode[2] & OBJ_MORPHING, 0);
    assert_eq!(o.lod[0], 0);
    assert!(o.lod[1] <= 6);
    assert_eq!(o.lod[2], 64 >> o.lod[1]);
    assert_eq!(o.lod[3], 20);
    let info = rig.assets.info("torus").unwrap();
    let s = max_col(&mat(&o));
    assert!(
        (info.fit_radius * s - 2.0).abs() < 1e-4,
        "fit 1 and scale 2 give world radius 2, got {}",
        info.fit_radius * s
    );
    let want = (info.total_area * f64::from(s) * f64::from(s) / 64.0) as f32;
    assert!(
        (o.shade[0] - want).abs() <= 1e-5 * want,
        "{} vs {want}",
        o.shade[0]
    );
    assert_eq!(o.shade[1], o.shade[0]);
    let c = mat(&o).transform_point3(Vec3::from(info.fit_center));
    assert!((c - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-4);
    let bc = Vec3::new(o.bound[0], o.bound[1], o.bound[2]);
    let r = info.fit_radius * s;
    assert!((bc - c).length() + r <= o.bound[3] + 1e-4);
    assert!(
        o.bound[3] >= 2.0 - 1e-4 && o.bound[3] <= 2.0 * 1.05,
        "bound radius {}",
        o.bound[3]
    );
    assert_eq!(o.ids, [NONE, 17, 0, 0]);
    assert_eq!(o.ext[0], NONE);
    assert_eq!(o.mode[3], NONE);
}

#[test]
fn q_and_logical_points() {
    let mut rig = rig();
    let big = ObjectDesc {
        points: Some(1e12),
        q: None,
        ..desc("torus")
    };
    rig.add(&big, "", 0);
    rig.add(&desc("torus"), "", 1);
    let mut far = state("torus");
    far.position = [0.5, 0.0, 0.0];
    let f = rig.build(
        &[(ObjectId(0), state("torus")), (ObjectId(1), far)],
        &no_jit,
    );
    // 1e12 needs q = 34 at P = 6: capped at the maximum 31.
    assert_eq!(f.objects[0].lod[3], 31);
    assert_eq!(f.objects[1].lod[3], 20);
    assert_eq!(f.logical_points, (1u128 << 37) + (1u128 << 26));
    assert_eq!(f.visible_objects, 2);
    assert_eq!(f.resident_prims, rig.assets.info("torus").unwrap().prims);
}

#[test]
fn explicit_q_is_used_as_is() {
    let mut rig = rig();
    let d = ObjectDesc {
        q: Some(22),
        ..desc("torus")
    };
    let o = one(&mut rig, &d, &state("torus"));
    assert_eq!(o.lod[3], 22);
}

#[test]
fn fixed_level_and_automatic_level() {
    let mut rig = rig();
    let fixed = ObjectDesc {
        level: Some(3),
        ..desc("torus")
    };
    let o = one(&mut rig, &fixed, &state("torus"));
    assert_eq!((o.lod[1], o.lod[2]), (3, 8));

    let mut levels = Vec::new();
    for z in [3.0f32, 200.0, 5000.0] {
        let mut rig = rig_with_camera(z);
        let o = one(&mut rig, &desc("torus"), &state("torus"));
        assert_eq!(o.lod[2], 64 >> o.lod[1]);
        levels.push(o.lod[1]);
    }
    assert_eq!(levels[0], 0, "very close: every leaf is a node: {levels:?}");
    assert_eq!(levels[2], 6, "very far: a single node: {levels:?}");
    assert!(levels.windows(2).all(|w| w[0] <= w[1]), "{levels:?}");
}

fn rig_with_camera(z: f32) -> Rig {
    let mut r = rig();
    r.camera.eye = Vec3::new(0.0, 0.0, z);
    r
}

#[test]
fn first_instance_culling_and_unready_sources() {
    let mut rig = rig();
    let d = ObjectDesc {
        level: Some(3),
        ..desc("torus")
    };
    for i in 0..5 {
        rig.add(&d, "", i);
    }
    let mut behind = state("torus");
    behind.position = [0.0, 0.0, 10.0];
    let states = vec![
        (ObjectId(0), state("torus")),
        (ObjectId(1), behind),
        (ObjectId(2), state("ghost")),
        (ObjectId(3), state("octa")),
        (ObjectId(4), state("torus")),
    ];
    let f = rig.build(&states, &no_jit);
    let instances: Vec<u32> = f.objects.iter().map(|o| o.lod[2]).collect();
    let firsts: Vec<u32> = f.objects.iter().map(|o| o.lod[0]).collect();
    assert_eq!(instances, vec![8, 0, 0, 8, 8]);
    assert_eq!(firsts, vec![0, 8, 8, 8, 16]);
    assert_eq!(f.instance_count, 24);
    assert_eq!(f.visible_objects, 3);
    let prims = rig.assets.info("torus").unwrap().prims + rig.assets.info("octa").unwrap().prims;
    assert_eq!(f.resident_prims, prims);
}

#[test]
fn invisible_desc_is_skipped() {
    let mut rig = rig();
    let d = ObjectDesc {
        visible: false,
        ..desc("torus")
    };
    let o = one(&mut rig, &d, &state("torus"));
    assert_eq!(o.lod[2], 0);
}

#[test]
fn programs_and_pools_are_shared_by_content() {
    let mut rig = rig();
    let a = literal_script("0.04");
    let b = literal_script("0.06");
    rig.add(&desc("torus"), &a, 0);
    rig.add(&desc("torus"), &b, 1);
    rig.add(&desc("torus"), &a, 2);
    rig.add(&desc("torus"), "", 3);
    let states: Vec<_> = (0..4).map(|i| (ObjectId(i), state("torus"))).collect();
    let f = rig.build(&states, &no_jit);
    let o = &f.objects;
    assert_eq!(o[0].ids[2], o[1].ids[2], "same shape shares the code base");
    assert_ne!(o[0].ext[0], o[1].ext[0]);
    assert_ne!(o[0].ext[0], NONE);
    assert_eq!((o[0].ids[2], o[0].ext[0]), (o[2].ids[2], o[2].ext[0]));
    assert!(o[0].ids[3] > 0);
    assert_eq!(o[3].ids[3], 0);
    assert_eq!(o[3].ext[0], NONE);
    let programs = rig.table.programs();
    assert_eq!(programs.len(), 1);
    assert_eq!(programs[0].code.len() as u32, o[0].ids[3]);
    assert_eq!(
        rig.words(o[0].ids[2], programs[0].code.len()),
        programs[0].code
    );
    let pool = pck_script::compile(&b).unwrap().point.pool;
    assert_eq!(rig.words(o[1].ext[0], pool.len()), pool);
}

fn group_rig() -> (Rig, u64) {
    let mut rig = rig();
    let a = literal_script("0.04");
    let additive = ObjectDesc {
        blend: BlendDesc::Additive,
        ..desc("torus")
    };
    rig.add(&desc("torus"), &a, 0);
    rig.add(&additive, &a, 1);
    rig.add(&desc("torus"), "", 2);
    let hash = pck_script::compile(&a).unwrap().point.shape_hash;
    (rig, hash)
}

fn three_states() -> Vec<(ObjectId, ObjectState)> {
    (0..3).map(|i| (ObjectId(i), state("torus"))).collect()
}

#[test]
fn groups_follow_jit_readiness_and_exec_mode() {
    let (mut rig, hash) = group_rig();
    let vm = |additive| GroupKey {
        additive,
        program: Program::Vm,
    };
    let unscripted = |additive| GroupKey {
        additive,
        program: Program::Unscripted,
    };
    let f = rig.build(&three_states(), &no_jit);
    assert_eq!(f.groups, vec![vm(false), vm(true), unscripted(false)]);
    let idx: Vec<u32> = f.objects.iter().map(|o| o.mode[0]).collect();
    assert_eq!(idx, vec![0, 1, 2]);
    assert_eq!(f.objects[1].mode[1], 1);

    let f = rig.build(&three_states(), &|h| h == hash);
    let jit = |additive| GroupKey {
        additive,
        program: Program::Jit(hash),
    };
    assert_eq!(f.groups, vec![jit(false), jit(true), unscripted(false)]);
    let idx: Vec<u32> = f.objects.iter().map(|o| o.mode[0]).collect();
    assert_eq!(
        idx,
        vec![0, 1, 2],
        "an object without code uses the unscripted pipeline"
    );

    rig.render.exec = ExecDesc::Vm;
    let f = rig.build(&three_states(), &|_| true);
    assert_eq!(f.groups, vec![vm(false), vm(true)]);
}

#[test]
fn overflowing_shapes_fall_back_to_the_vm_group() {
    let mut rig = rig();
    let n = 70u32;
    for i in 0..n {
        let body = "pos += seed.xyz * 0.01;".repeat(i as usize + 1);
        let script = format!("point {{ pos = a.pos; {body} }}");
        let d = ObjectDesc {
            level: Some(6),
            ..desc("torus")
        };
        rig.add(&d, &script, i);
    }
    assert_eq!(rig.table.programs().len(), n as usize);
    let states: Vec<_> = (0..n).map(|i| (ObjectId(i), state("torus"))).collect();
    let f = rig.build(&states, &|_| true);
    assert_eq!(f.groups.len(), MAX_GROUPS as usize);
    let last = f.groups[MAX_GROUPS as usize - 1];
    assert_eq!(
        last,
        GroupKey {
            additive: false,
            program: Program::Vm,
        }
    );
    for (i, o) in f.objects.iter().enumerate() {
        assert_eq!(o.mode[0], (i as u32).min(MAX_GROUPS - 1), "object {i}");
    }
}
