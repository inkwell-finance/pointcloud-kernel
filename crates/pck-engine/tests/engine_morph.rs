//! Morph correctness through the engine: endpoints, intermediate points against the CPU
//! reference, identity chains, supplied transports, and mesh / whole-scene assets.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use glam::{Mat4, Vec3};
use pck_bake::BakeOptions;
use pck_core::abi::NONE;
use pck_core::asset::{Geometry, MeshData, Node, PointData, SceneAsset};
use pck_core::atlas::Atlas;
use pck_core::reference::{eval_address, RefObject};
use pck_core::traits::ImportOptions;
use pck_core::transport::Transport;
use pck_engine::assets::{AssetSource, AssetSpec};
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::scene::{AssetDesc, ModeDesc, ObjectDesc, RenderDesc, SceneDesc, TonemapDesc};
use pck_gpu::records::{GpuPointEval, GpuProbeQuery};
use pck_gpu::{ContextOptions, GpuContext};

const R_PROGRAM: &str = "point {
  let l = clamp(1.55*t - 0.55*seed.w, 0, 1);
  let e = l*l*l*(l*(6*l-15)+10);
  pos = mix(a.pos, b.pos, e) + 0.1*seed.xyz*sin(PI*e);
  color = mix(a.color, b.color, e);
  normal = normalize(mix(a.normal, b.normal, e));
}";

const ASSETS: [(&str, &str); 3] = [("a", "sphere"), ("b", "torus"), ("c", "octahedron")];

fn new_ctx() -> GpuContext {
    GpuContext::new_blocking(&ContextOptions::default())
        .unwrap_or_else(|e| panic!("engine tests need a hardware GPU adapter: {e}"))
}

fn render_desc() -> RenderDesc {
    RenderDesc {
        width: 256,
        height: 256,
        mode: ModeDesc::Hq,
        atoms_log2: 8,
        tonemap: TonemapDesc::Identity,
        edl: false,
        sample_budget: Some(1 << 20),
        ..RenderDesc::default()
    }
}

fn scripted(name: &str, source: &str, q: u32) -> ObjectDesc {
    ObjectDesc {
        name: name.to_string(),
        source: source.to_string(),
        q: Some(q),
        fit: Some(1.0),
        script: Some(R_PROGRAM.to_string()),
        ..ObjectDesc::default()
    }
}

fn scene(render: RenderDesc, source: &str, q: u32) -> SceneDesc {
    SceneDesc {
        assets: ASSETS
            .iter()
            .map(|(id, spec)| {
                (
                    (*id).to_string(),
                    AssetDesc {
                        proc: Some((*spec).to_string()),
                        ..AssetDesc::default()
                    },
                )
            })
            .collect(),
        objects: vec![scripted("o", source, q)],
        render,
        ..SceneDesc::default()
    }
}

fn ready(scene: SceneDesc) -> Engine {
    let mut engine = Engine::new(new_ctx(), scene, EngineOptions::default()).unwrap();
    assert!(engine.settle(2_000_000).unwrap(), "assets never settled");
    engine
}

/// Resolved colour, resolved depth and final pixels of a fresh render.
type Images = (Vec<[f32; 4]>, Vec<f32>, Vec<u8>);

fn images(engine: &mut Engine) -> Images {
    engine.render().unwrap();
    (
        engine.read_resolved_color().unwrap(),
        engine.read_resolved_depth().unwrap(),
        engine.read_pixels().unwrap(),
    )
}

fn same_bits(a: &Images, b: &Images) -> bool {
    bytemuck::cast_slice::<[f32; 4], u8>(&a.0) == bytemuck::cast_slice::<[f32; 4], u8>(&b.0)
        && bytemuck::cast_slice::<f32, u8>(&a.1) == bytemuck::cast_slice::<f32, u8>(&b.1)
        && a.2 == b.2
}

fn covered(depth: &[f32]) -> Vec<bool> {
    depth.iter().map(|d| *d > 0.0).collect()
}

fn probe_leaves(engine: &mut Engine, leaves: &[(u32, u32)]) -> Vec<GpuPointEval> {
    let queries: Vec<GpuProbeQuery> = leaves
        .iter()
        .map(|&(leaf, j)| GpuProbeQuery {
            object: 0,
            a: leaf,
            b: j,
            flags: 0,
        })
        .collect();
    engine.probe(&queries).unwrap()
}

#[test]
fn endpoints_equal_the_pure_source_and_target_fields() {
    let mut s0 = ready(scene(render_desc(), "a", 12));
    let mut s1 = ready(scene(render_desc(), "a", 12));
    s1.set_morph("o", Some("b"), 0.0).unwrap();
    assert!(s1.settle(2_000_000).unwrap());
    let pure = images(&mut s0);
    assert!(pure.1.iter().any(|d| *d > 0.0), "the source field is empty");
    let at_zero = images(&mut s1);
    let leaves: Vec<(u32, u32)> = (0..64).map(|leaf| (leaf * 4, leaf % 8)).collect();
    for (p, z) in probe_leaves(&mut s0, &leaves)
        .iter()
        .zip(probe_leaves(&mut s1, &leaves))
    {
        assert_eq!((z.valid, z.leaf, z.j), (p.valid, p.leaf, p.j));
        assert_eq!(z.ident_leaf, p.ident_leaf);
        assert_eq!(z.pos.map(f32::to_bits), p.pos.map(f32::to_bits));
        assert_eq!(z.normal.map(f32::to_bits), p.normal.map(f32::to_bits));
        assert_eq!(z.color.map(f32::to_bits), p.color.map(f32::to_bits));
        assert_eq!(z.size.to_bits(), p.size.to_bits());
    }
    let (ours0, theirs0) = (covered(&at_zero.1), covered(&pure.1));
    let xor0 = ours0.iter().zip(&theirs0).filter(|(x, y)| x != y).count();
    let union0 = ours0
        .iter()
        .zip(&theirs0)
        .filter(|(x, y)| **x || **y)
        .count();
    assert!(
        xor0 as f64 <= 0.005 * union0 as f64,
        "t = 0 morph and pure source differ in {xor0} of {union0} pixels"
    );

    // A canonical (!uses_b) morph at t = 0 is bit-identical to the unbound source.
    let mut c_scene = scene(render_desc(), "a", 12);
    c_scene.objects[0].script = None;
    let mut c0 = ready(c_scene.clone());
    let mut c1 = ready(c_scene);
    c1.set_morph("o", Some("b"), 0.0).unwrap();
    assert!(c1.settle(2_000_000).unwrap());
    assert!(
        same_bits(&images(&mut c0), &images(&mut c1)),
        "canonical t = 0 differs from the pure source field"
    );

    s1.set_morph("o", Some("b"), 1.0).unwrap();
    let id = s1.object_id("o").unwrap();
    let state = s1.runtime().state(id).unwrap();
    assert_eq!(state.source, "b");
    assert_eq!(state.target, None);
    let completed = images(&mut s1);
    assert!(
        completed.1.iter().any(|d| *d > 0.0),
        "the completed morph is empty"
    );
    s1.step(0.0).unwrap();
    let settled = images(&mut s1);
    assert!(
        same_bits(&completed, &settled),
        "t = 1 differs from the settled frame"
    );

    let mut direct = ready(scene(render_desc(), "b", 12));
    direct.set_morph("o", Some("b"), 1.0).unwrap();
    let reference = images(&mut direct);
    let (ours, theirs) = (covered(&completed.1), covered(&reference.1));
    let xor = ours.iter().zip(&theirs).filter(|(x, y)| x != y).count();
    let union = ours.iter().zip(&theirs).filter(|(x, y)| **x || **y).count();
    assert!(
        xor as f64 <= 0.005 * union as f64,
        "completed morph and the target object differ in {xor} of {union} pixels"
    );
}

fn place(words: &mut Vec<u32>, base: u32, data: &[u32]) {
    if base == NONE {
        return;
    }
    let (start, end) = (base as usize, base as usize + data.len());
    if words.len() < end {
        words.resize(end, 0);
    }
    words[start..end].copy_from_slice(data);
}

fn close(got: &[f32], want: &[f32]) -> bool {
    got.iter()
        .zip(want)
        .all(|(g, w)| (g - w).abs() <= 1e-5 * w.abs().max(1.0))
}

#[test]
fn intermediate_points_match_the_cpu_reference() {
    let mut engine = ready(scene(render_desc(), "a", 6));
    engine.set_morph("o", Some("b"), 0.5).unwrap();
    assert!(engine.settle(2_000_000).unwrap());
    engine.render().unwrap();
    let id = engine.object_id("o").unwrap();
    let script = pck_script::compile(R_PROGRAM).unwrap();
    let object = engine.gpu_objects()[0];
    let perm = engine.objects().perm(id).unwrap().to_vec();
    let mut words = Vec::new();
    place(&mut words, object.ids[2], &script.point.code);
    place(&mut words, object.ext[0], &script.point.pool);
    place(&mut words, object.ids[0], &perm);
    if let Some(ident) = engine.objects().ident(id) {
        place(&mut words, object.mode[3], ident);
    }
    let mut state = 17u64;
    let addresses: Vec<(u32, u32)> = (0..512)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((state >> 33) as u32) % 256, ((state >> 8) as u32) % 64)
        })
        .collect();
    let got = probe_leaves(&mut engine, &addresses);
    let atlas_a: &Atlas = engine.assets().atlas("a").unwrap();
    let atlas_b: &Atlas = engine.assets().atlas("b").unwrap();
    let reference = RefObject {
        object: &object,
        atlas_a,
        atlas_b,
        words: &words,
    };
    for (g, &(leaf, j)) in got.iter().zip(&addresses) {
        let want = eval_address(&reference, leaf, j, None).unwrap();
        assert_eq!((g.valid, g.leaf, g.j), (1, leaf, j));
        assert_eq!(g.leaf_b, perm[leaf as usize], "leaf_b of leaf {leaf}");
        assert_eq!(g.leaf_b, want.leaf_b);
        assert_eq!(g.ident_leaf, want.ident_leaf);
        assert!(
            close(&g.pos, &want.pos),
            "pos of ({leaf}, {j}): {:?} vs {:?}",
            g.pos,
            want.pos
        );
        assert!(close(&g.normal, &want.normal), "normal of ({leaf}, {j})");
        assert!(close(&g.color, &want.color), "colour of ({leaf}, {j})");
    }
}

#[test]
fn identity_maps_follow_chained_morphs() {
    let mut engine = ready(scene(render_desc(), "a", 4));
    engine.set_morph("o", Some("b"), 1.0).unwrap();
    engine.set_morph("o", Some("c"), 1.0).unwrap();
    let id = engine.object_id("o").unwrap();
    let ab = engine
        .assets()
        .transport("a", "b", true)
        .unwrap()
        .perm
        .clone();
    let bc = engine
        .assets()
        .transport("b", "c", true)
        .unwrap()
        .perm
        .clone();
    let identity: Vec<u32> = (0..256).collect();
    let want = Transport::compose_ident(&Transport::compose_ident(&identity, &ab), &bc);
    assert_eq!(engine.objects().ident(id).unwrap(), &want[..]);
    assert_eq!(engine.runtime().state(id).unwrap().source, "c");

    let leaves: Vec<(u32, u32)> = (0..256).map(|leaf| (leaf, 0)).collect();
    for e in probe_leaves(&mut engine, &leaves) {
        assert_eq!(
            e.ident_leaf, want[e.leaf as usize],
            "ident_leaf of leaf {}",
            e.leaf
        );
    }
}

#[test]
fn identity_maps_can_be_switched_off() {
    let render = RenderDesc {
        identity_maps: false,
        ..render_desc()
    };
    let mut engine = ready(scene(render, "a", 4));
    engine.set_morph("o", Some("b"), 1.0).unwrap();
    engine.set_morph("o", Some("c"), 1.0).unwrap();
    let id = engine.object_id("o").unwrap();
    assert!(engine.objects().ident(id).is_none());
    let leaves: Vec<(u32, u32)> = (0..256).map(|leaf| (leaf, 1)).collect();
    for e in probe_leaves(&mut engine, &leaves) {
        assert_eq!(e.ident_leaf, e.leaf);
    }
}

#[test]
fn a_supplied_transport_is_honoured() {
    let mut engine = ready(scene(render_desc(), "a", 4));
    let perm: Vec<u32> = (0..256u32).map(|i| (i * 37 + 11) % 256).collect();
    let transport = Transport {
        perm: perm.clone(),
        mean_sq_cost: 0.0,
        identity_mean_sq_cost: 0.0,
    };
    engine.set_transport("a", "b", true, transport).unwrap();
    engine.set_morph("o", Some("b"), 0.5).unwrap();
    let id = engine.object_id("o").unwrap();
    assert_eq!(engine.objects().perm(id).unwrap(), &perm[..]);
    let leaves: Vec<(u32, u32)> = (0..256).map(|leaf| (leaf, 3)).collect();
    for e in probe_leaves(&mut engine, &leaves) {
        assert_eq!(e.leaf_b, perm[e.leaf as usize], "leaf_b of leaf {}", e.leaf);
    }
}

/// Two instanced tetrahedra under a rotated parent plus a point set.
fn hierarchical_asset() -> SceneAsset {
    let tetra = MeshData {
        name: "tetra".to_string(),
        positions: vec![
            [0.5, 0.5, 0.5],
            [0.5, -0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
        ],
        indices: vec![0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2],
        ..MeshData::default()
    };
    let n = 96usize;
    let ring: Vec<[f32; 3]> = (0..n)
        .map(|i| {
            let a = std::f32::consts::TAU * i as f32 / n as f32;
            [0.6 * a.cos(), 0.6 * a.sin(), 0.0]
        })
        .collect();
    let points = PointData {
        name: "ring".to_string(),
        normals: Some(vec![[0.0, 0.0, 1.0]; n]),
        colors: Some(vec![[255, 160, 64, 255]; n]),
        positions: ring,
        ..PointData::default()
    };
    let node = |name: &str, parent: Option<usize>, local: Mat4, geometry: Vec<Geometry>| Node {
        name: name.to_string(),
        parent,
        local,
        geometry,
    };
    SceneAsset {
        meshes: vec![tetra],
        points: vec![points],
        nodes: vec![
            node(
                "parent",
                None,
                Mat4::from_rotation_y(20f32.to_radians()),
                vec![],
            ),
            node(
                "left",
                Some(0),
                Mat4::from_translation(Vec3::new(-1.5, 0.0, 0.0)),
                vec![Geometry::Mesh(0)],
            ),
            node(
                "right",
                Some(0),
                Mat4::from_translation(Vec3::new(1.5, 0.0, 0.0)),
                vec![Geometry::Mesh(0)],
            ),
            node("cloud", None, Mat4::IDENTITY, vec![Geometry::Points(0)]),
        ],
        ..SceneAsset::default()
    }
}

#[test]
fn whole_scenes_morph_to_and_from_procedural_shapes() {
    let empty = SceneDesc {
        objects: Vec::new(),
        ..scene(render_desc(), "a", 12)
    };
    let mut engine = ready(empty);
    let spec = AssetSpec {
        source: AssetSource::Memory(Arc::new(hierarchical_asset())),
        import: ImportOptions::default(),
        bake: BakeOptions {
            atoms_log2: 8,
            ..BakeOptions::default()
        },
    };
    engine.add_asset("mix", spec).unwrap();
    let desc = ObjectDesc {
        name: "m".to_string(),
        source: "mix".to_string(),
        q: Some(12),
        fit: Some(1.0),
        script: Some(R_PROGRAM.to_string()),
        ..ObjectDesc::default()
    };
    engine.add_object(desc).unwrap();
    assert!(engine.settle(2_000_000).unwrap());
    let non_empty = |engine: &mut Engine, label: &str| {
        engine.render().unwrap();
        let depth = engine.read_resolved_depth().unwrap();
        assert!(depth.iter().any(|d| *d > 0.0), "empty frame {label}");
    };
    for t in [0.0, 0.5, 1.0] {
        engine.set_morph("m", Some("a"), t).unwrap();
        non_empty(&mut engine, &format!("morph to the sphere at t = {t}"));
    }
    for t in [0.0, 0.5, 1.0] {
        engine.set_morph("m", Some("mix"), t).unwrap();
        non_empty(&mut engine, &format!("morph back to mix at t = {t}"));
    }
    let id = engine.object_id("m").unwrap();
    assert_eq!(engine.runtime().state(id).unwrap().source, "mix");
}

#[test]
fn identity_maps_are_shared_and_a_cycle_returns_to_the_identity() {
    let mut engine = ready(scene(render_desc(), "a", 4));
    for name in ["p", "q"] {
        engine.add_object(scripted(name, "a", 4)).unwrap();
    }
    assert!(engine.settle(2_000_000).unwrap());
    // `o` and `p` take the same path (a -> b); `q` takes another (a -> c).
    engine.set_morph("o", Some("b"), 1.0).unwrap();
    engine.set_morph("p", Some("b"), 1.0).unwrap();
    engine.set_morph("q", Some("c"), 1.0).unwrap();
    engine.render().unwrap();
    let index = |engine: &Engine, name: &str| engine.object_index(name).unwrap() as usize;
    let word = |engine: &Engine, name: &str| engine.gpu_objects()[index(engine, name)].mode[3];
    assert_ne!(word(&engine, "o"), NONE);
    assert_eq!(
        word(&engine, "o"),
        word(&engine, "p"),
        "the same composition shares one map"
    );
    assert_ne!(
        word(&engine, "q"),
        word(&engine, "o"),
        "another composition gets its own map"
    );
    let (o, p, q) = (
        engine.object_id("o").unwrap(),
        engine.object_id("p").unwrap(),
        engine.object_id("q").unwrap(),
    );
    assert_eq!(engine.objects().ident(o), engine.objects().ident(p));
    assert_ne!(engine.objects().ident(o), engine.objects().ident(q));

    // Seeds follow the shared map: every leaf of `p` reports the composed identity.
    let ab = engine
        .assets()
        .transport("a", "b", true)
        .unwrap()
        .perm
        .clone();
    let identity: Vec<u32> = (0..256).collect();
    let want = Transport::compose_ident(&identity, &ab);
    let queries: Vec<GpuProbeQuery> = (0..256)
        .map(|leaf| GpuProbeQuery {
            object: index(&engine, "p") as u32,
            a: leaf,
            b: 0,
            flags: 0,
        })
        .collect();
    for e in engine.probe(&queries).unwrap() {
        assert_eq!(
            e.ident_leaf, want[e.leaf as usize],
            "ident_leaf of leaf {}",
            e.leaf
        );
    }

    // Back along the exact inverse: the map disappears (`NONE`, no per-point lookup).
    let mut inverse = vec![0u32; ab.len()];
    for (a, &b) in ab.iter().enumerate() {
        inverse[b as usize] = a as u32;
    }
    let reverse = Transport {
        perm: inverse,
        mean_sq_cost: 0.0,
        identity_mean_sq_cost: 0.0,
    };
    engine.set_transport("b", "a", true, reverse).unwrap();
    engine.set_morph("o", Some("a"), 1.0).unwrap();
    engine.render().unwrap();
    assert_eq!(word(&engine, "o"), NONE);
    assert!(engine.objects().ident(o).is_none());
    assert_ne!(
        word(&engine, "p"),
        NONE,
        "the shared map stays for its other user"
    );
    let queries: Vec<GpuProbeQuery> = (0..256)
        .map(|leaf| GpuProbeQuery {
            object: index(&engine, "o") as u32,
            a: leaf,
            b: 0,
            flags: 0,
        })
        .collect();
    for e in engine.probe(&queries).unwrap() {
        assert_eq!(e.ident_leaf, e.leaf);
    }
}
