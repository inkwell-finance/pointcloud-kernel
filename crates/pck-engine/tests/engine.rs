//! Engine facade on a real GPU: rendering, statistics, probing, render toggles, errors, exec tiers.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_engine::engine::{Engine, EngineOptions, EngineStats};
use pck_engine::scene::{
    AssetDesc, ExecDesc, ModeDesc, ObjectDesc, PostPassDesc, RenderDesc, SceneDesc, TonemapDesc,
};
use pck_engine::EngineError;
use pck_gpu::records::GpuProbeQuery;
use pck_gpu::{ContextOptions, GpuContext, GpuError};

const R_PROGRAM: &str = "point {
  let l = clamp(1.55*t - 0.55*seed.w, 0, 1);
  let e = l*l*l*(l*(6*l-15)+10);
  pos = mix(a.pos, b.pos, e) + 0.1*seed.xyz*sin(PI*e);
  color = mix(a.color, b.color, e);
  normal = normalize(mix(a.normal, b.normal, e));
}";

fn new_ctx() -> GpuContext {
    GpuContext::new_blocking(&ContextOptions::default())
        .unwrap_or_else(|e| panic!("engine tests need a hardware GPU adapter: {e}"))
}

fn render_desc(mode: ModeDesc) -> RenderDesc {
    RenderDesc {
        width: 256,
        height: 256,
        mode,
        atoms_log2: 8,
        tonemap: TonemapDesc::Identity,
        edl: false,
        sample_budget: Some(1 << 20),
        ..RenderDesc::default()
    }
}

fn object(name: &str, source: &str, q: u32) -> ObjectDesc {
    ObjectDesc {
        name: name.to_string(),
        source: source.to_string(),
        q: Some(q),
        fit: Some(1.0),
        ..ObjectDesc::default()
    }
}

fn scene(render: RenderDesc, assets: &[(&str, &str)], objects: Vec<ObjectDesc>) -> SceneDesc {
    SceneDesc {
        assets: assets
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
        objects,
        render,
        ..SceneDesc::default()
    }
}

fn ready_engine(scene: SceneDesc) -> Engine {
    let mut engine = Engine::new(new_ctx(), scene, EngineOptions::default()).unwrap();
    assert!(engine.settle(2_000_000).unwrap(), "assets never settled");
    engine
}

fn shoot(engine: &mut Engine) {
    engine.frame().unwrap();
    engine.frame().unwrap();
}

fn mask(depth: &[f32]) -> Vec<bool> {
    depth.iter().map(|d| *d > 0.0).collect()
}

/// Fraction of pixels in the union of two masks that only one of them covers.
fn mismatch(a: &[bool], b: &[bool]) -> f64 {
    assert_eq!(a.len(), b.len());
    let xor = a.iter().zip(b).filter(|(x, y)| x != y).count();
    let union = a.iter().zip(b).filter(|(x, y)| **x || **y).count();
    xor as f64 / union.max(1) as f64
}

#[test]
fn hq_scene_renders_and_fast_covers_the_same_pixels() {
    let make = |mode| {
        scene(
            render_desc(mode),
            &[("s", "sphere")],
            vec![object("o", "s", 12)],
        )
    };
    let mut hq = ready_engine(make(ModeDesc::Hq));
    shoot(&mut hq);
    let depth = hq.read_depth().unwrap();
    assert_eq!(depth.len(), 256 * 256);
    assert!(depth[128 * 256 + 128] > 0.0, "centre pixel has no depth");
    let covered = depth.iter().filter(|d| **d > 0.0).count();
    assert!(
        covered * 100 >= depth.len() * 15,
        "only {covered} of {} pixels have depth",
        depth.len()
    );
    let mut fast = ready_engine(make(ModeDesc::Fast));
    shoot(&mut fast);
    let m = mismatch(&mask(&depth), &mask(&fast.read_depth().unwrap()));
    assert!(m <= 0.01, "FAST and HQ masks differ by {m}");
}

fn stats_for(q: u32) -> (EngineStats, u64) {
    let render = render_desc(ModeDesc::Hq);
    let budget = render.resolved_sample_budget();
    let mut engine = ready_engine(scene(render, &[("s", "sphere")], vec![object("o", "s", q)]));
    shoot(&mut engine);
    (engine.stats().unwrap(), budget)
}

#[test]
fn stats_report_three_separate_numbers() {
    // At q = 14 the object has 2^22 logical points, four times the sample budget, so the
    // budget (not the number of points that exist) limits both runs.
    let (low, budget) = stats_for(14);
    let (high, _) = stats_for(30);
    for (q, s) in [(14u32, &low), (30, &high)] {
        assert_eq!(
            s.logical_points,
            1u128 << (8 + q),
            "logical points at q = {q}"
        );
        assert!(s.resident_prims > 0, "no resident prims at q = {q}");
        assert!(s.samples_issued > 0, "no samples at q = {q}");
        assert!(
            u64::from(s.samples_issued) <= budget,
            "samples exceed the budget at q = {q}"
        );
        assert_eq!((s.objects, s.visible_objects, s.jit_groups), (1, 1, 0));
    }
    assert_eq!(high.logical_points / low.logical_points, 1 << 16);
    assert_eq!(low.resident_prims, high.resident_prims);
    let (a, b) = (
        f64::from(low.samples_issued),
        f64::from(high.samples_issued),
    );
    assert!(
        (a - b).abs() <= 0.01 * a,
        "issued samples {a} vs {b} differ by more than 1%"
    );
}

/// Deterministic `(leaf, j)` addresses including the extreme local index `2^q - 1`.
fn addresses(leaves: u32, q: u32) -> Vec<(u32, u32)> {
    let top = ((1u64 << q) - 1) as u32;
    let mut state = 17u64;
    let mut out: Vec<(u32, u32)> = (0..254)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((state >> 33) as u32) % leaves, ((state >> 8) as u32) & top)
        })
        .collect();
    out.push((0, top));
    out.push((leaves - 1, top));
    out
}

#[test]
fn probe_returns_the_requested_addresses_in_any_order() {
    for q in [12u32, 30] {
        let mut engine = ready_engine(scene(
            render_desc(ModeDesc::Hq),
            &[("s", "sphere")],
            vec![object("o", "s", q)],
        ));
        shoot(&mut engine);
        let addrs = addresses(256, q);
        let query = |&(leaf, j): &(u32, u32)| GpuProbeQuery {
            object: 0,
            a: leaf,
            b: j,
            flags: 0,
        };
        let forward: Vec<GpuProbeQuery> = addrs.iter().map(query).collect();
        let first = engine.probe(&forward).unwrap();
        assert_eq!(first.len(), addrs.len());
        for (e, (leaf, j)) in first.iter().zip(&addrs) {
            assert_eq!(e.valid, 1, "invalid point at q = {q}, leaf {leaf}, j {j}");
            assert_eq!((e.leaf, e.j), (*leaf, *j));
        }
        let reversed: Vec<GpuProbeQuery> = addrs.iter().rev().map(query).collect();
        let second = engine.probe(&reversed).unwrap();
        for (a, b) in first.iter().zip(second.iter().rev()) {
            assert_eq!(a, b, "probe is not a function of the address at q = {q}");
        }
    }
}

#[test]
fn render_toggles_apply_and_restore_exactly() {
    let front = ObjectDesc {
        position: [-0.6, 0.0, 0.8],
        fit: Some(0.5),
        ..object("front", "s", 12)
    };
    let back = ObjectDesc {
        position: [0.3, 0.0, -0.5],
        ..object("back", "s", 12)
    };
    let mut engine = ready_engine(scene(
        render_desc(ModeDesc::Hq),
        &[("s", "sphere")],
        vec![front, back],
    ));
    shoot(&mut engine);
    let original = engine.scene().render.clone();
    let plain = engine.read_pixels().unwrap();
    assert_eq!(plain.len(), 256 * 256 * 4);

    let mut with_edl = original.clone();
    with_edl.edl = true;
    with_edl.edl_strength = 4.0;
    engine.set_render(with_edl).unwrap();
    engine.render().unwrap();
    let dome = engine.read_pixels().unwrap();
    let changed = plain.iter().zip(&dome).filter(|(a, b)| a != b).count();
    assert!(changed > 0, "EDL changed no pixel");

    engine.set_render(original.clone()).unwrap();
    engine.render().unwrap();
    assert!(
        engine.read_pixels().unwrap() == plain,
        "restoring EDL did not restore the bytes"
    );

    let small = RenderDesc {
        width: 128,
        height: 64,
        ..original
    };
    engine.set_render(small).unwrap();
    engine.render().unwrap();
    assert_eq!(engine.read_pixels().unwrap().len(), 128 * 64 * 4);
}

#[test]
fn unknown_names_and_versions_are_typed_errors() {
    let mut engine = ready_engine(scene(
        render_desc(ModeDesc::Hq),
        &[("s", "sphere")],
        vec![object("o", "s", 4)],
    ));
    assert!(matches!(
        engine.set_morph("nope", None, 0.0),
        Err(EngineError::UnknownObject(n)) if n == "nope"
    ));
    assert!(matches!(
        engine.set_paused("nope", true),
        Err(EngineError::UnknownObject(n)) if n == "nope"
    ));
    assert!(matches!(
        engine.set_morph("o", Some("ghost"), 0.5),
        Err(EngineError::UnknownAsset(n)) if n == "ghost"
    ));
    assert_eq!(engine.object_index("o"), Some(0));
    assert_eq!(engine.object_index("nope"), None);

    let mut future = scene(
        render_desc(ModeDesc::Hq),
        &[("s", "sphere")],
        vec![object("o", "s", 4)],
    );
    future.version = 2;
    let err = Engine::new(new_ctx(), future, EngineOptions::default())
        .err()
        .expect("version 2 must not construct");
    assert!(matches!(
        err,
        EngineError::UnsupportedVersion {
            found: 2,
            supported: 1
        }
    ));
}

fn scripted_frame(exec: ExecDesc) -> (Vec<u8>, u32, Vec<pck_gpu::passes::raster::CaptureRecord>) {
    let render = RenderDesc {
        exec,
        ..render_desc(ModeDesc::Hq)
    };
    let o = ObjectDesc {
        script: Some(R_PROGRAM.to_string()),
        ..object("o", "a", 12)
    };
    let mut engine = ready_engine(scene(render, &[("a", "sphere"), ("b", "torus")], vec![o]));
    engine.set_morph("o", Some("b"), 0.5).unwrap();
    assert!(engine.settle(2_000_000).unwrap());
    engine.render().unwrap();
    let px = engine.read_pixels().unwrap();
    let jg = engine.stats().unwrap().jit_groups;
    (px, jg, engine.capture_at(0).unwrap())
}

#[test]
fn vm_and_jit_render_identical_images() {
    let (vm, vm_groups, vm_cap) = scripted_frame(ExecDesc::Vm);
    let (jit, jit_groups, jit_cap) = scripted_frame(ExecDesc::Jit);
    assert_eq!((vm_groups, jit_groups), (0, 1));
    assert!(vm.iter().any(|b| *b != 0), "the scripted frame is empty");
    // Straight-line staged JIT may contract multiply-add chains into FMA where the VM switch loop
    // cannot, allowing rare (<= 1e-5) 1-ULP pixel-boundary flips (C4 oracle) and >= 60 dB PSNR.
    assert_eq!(vm_cap.len(), jit_cap.len());
    let key = |r: &pck_gpu::passes::raster::CaptureRecord| (r.object, r.leaf, r.j);
    let vm_map: std::collections::HashMap<_, _> = vm_cap
        .iter()
        .map(|r| (key(r), (r.pix, r.depth_bits)))
        .collect();
    let mut moved = 0usize;
    for r in &jit_cap {
        let &(vpix, vdb) = vm_map.get(&key(r)).expect("sample in VM");
        let vd = f64::from(f32::from_bits(vdb));
        let jd = f64::from(f32::from_bits(r.depth_bits));
        assert!((jd - vd).abs() <= 1e-5 * vd.max(1e-12));
        moved += usize::from(r.pix != vpix);
    }
    assert!(moved as f64 / jit_cap.len().max(1) as f64 <= 1e-5);
    let (mut diff_px, mut sq_err) = (0usize, 0.0f64);
    for (a, b) in vm.chunks_exact(4).zip(jit.chunks_exact(4)) {
        diff_px += usize::from(a != b);
        for c in 0..3 {
            sq_err += (f64::from(a[c]) - f64::from(b[c])).powi(2);
        }
    }
    let mse = sq_err / (vm.len() / 4 * 3) as f64;
    assert!(diff_px <= 16 && (mse == 0.0 || 10.0 * (255.0 * 255.0 / mse).log10() >= 60.0));
}

/// Bounding box `(x0, y0, x1, y1)` and centroid x of the covered pixels in columns `cols`.
fn blob(depth: &[f32], cols: std::ops::Range<usize>) -> (usize, usize, usize, usize, f64) {
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
    let (mut sum, mut n) = (0.0f64, 0u64);
    for (i, d) in depth.iter().enumerate() {
        let (x, y) = (i % 256, i / 256);
        if *d > 0.0 && cols.contains(&x) {
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
            sum += x as f64;
            n += 1;
        }
    }
    (x0, y0, x1, y1, sum / n.max(1) as f64)
}

fn placed(name: &str, position: [f32; 3], scale: [f32; 3], rotation: [f32; 3]) -> ObjectDesc {
    ObjectDesc {
        position,
        scale,
        rotation,
        fit: None,
        ..object(name, "s", 12)
    }
}

fn resolved_mask_depth(objects: Vec<ObjectDesc>) -> Vec<f32> {
    let mut engine = ready_engine(scene(
        render_desc(ModeDesc::Hq),
        &[("s", "sphere")],
        objects,
    ));
    engine.render().unwrap();
    engine.read_resolved_depth().unwrap()
}

#[test]
fn object_position_and_scale_are_applied() {
    let depth = resolved_mask_depth(vec![
        placed("l", [-1.0, 0.0, 0.0], [0.25; 3], [0.0; 3]),
        placed("r", [1.0, 0.0, 0.0], [0.25; 3], [0.0; 3]),
    ]);
    let left = blob(&depth, 0..128);
    let right = blob(&depth, 128..256);
    assert!(
        left.4 < 128.0 && right.4 > 128.0,
        "centroids {} {}",
        left.4,
        right.4
    );
    assert!(left.2 < right.0, "bounding boxes overlap");
    // Diameter 0.5 world units; one unit spans 256 / (2 * 3 * tan(22.5 deg)) pixels at z = 0.
    let expected = 0.5 * 256.0 / (2.0 * 3.0 * 22.5f64.to_radians().tan());
    for b in [left, right] {
        let width = (b.2 - b.0 + 1) as f64;
        assert!(
            (width - expected).abs() <= 0.2 * expected,
            "width {width} vs {expected}"
        );
    }
}

#[test]
fn object_rotation_swaps_the_aspect() {
    let flat = resolved_mask_depth(vec![placed("o", [0.0; 3], [1.0, 0.25, 1.0], [0.0; 3])]);
    let turned = resolved_mask_depth(vec![placed(
        "o",
        [0.0; 3],
        [1.0, 0.25, 1.0],
        [0.0, 0.0, 90.0],
    )]);
    let (a, b) = (blob(&flat, 0..256), blob(&turned, 0..256));
    assert!(a.2 - a.0 > 2 * (a.3 - a.1), "unrotated is not wide: {a:?}");
    assert!(b.3 - b.1 > 2 * (b.2 - b.0), "rotated is not tall: {b:?}");
}

#[test]
fn scripts_still_move_an_object_placed_initially() {
    let o = ObjectDesc {
        script: Some("timeline { bind position = vec3(time, 0, 0); wait 100; }".to_string()),
        ..placed("o", [-0.5, 0.0, 0.0], [0.25; 3], [0.0; 3])
    };
    let mut engine = ready_engine(scene(
        render_desc(ModeDesc::Hq),
        &[("s", "sphere")],
        vec![o],
    ));
    engine.render().unwrap();
    let before = blob(&engine.read_resolved_depth().unwrap(), 0..256).4;
    engine.step(0.5).unwrap();
    let id = engine.object_id("o").unwrap();
    let x = engine.runtime().state(id).unwrap().position[0];
    assert!(
        x > 0.0,
        "script position {x} did not replace the initial -0.5"
    );
    engine.render().unwrap();
    let after = blob(&engine.read_resolved_depth().unwrap(), 0..256).4;
    assert!(
        after > before + 5.0,
        "object did not move right: {before} -> {after}"
    );
}

type Addresses = Vec<(u32, u32, u32, u32)>;

fn address_set(records: &[pck_gpu::passes::raster::CaptureRecord]) -> Addresses {
    let mut v: Addresses = records
        .iter()
        .map(|r| (r.object, r.leaf, r.j, r.pix))
        .collect();
    v.sort_unstable();
    v
}

#[test]
fn capture_follows_the_frame_counter() {
    let progressive = RenderDesc {
        progressive: true,
        ..render_desc(ModeDesc::Hq)
    };
    let mut engine = ready_engine(scene(
        progressive,
        &[("s", "sphere")],
        vec![object("o", "s", 12)],
    ));
    engine.render().unwrap();
    let sets: Vec<Addresses> = (0..3)
        .map(|n| address_set(&engine.capture_at(n).unwrap()))
        .collect();
    for (a, b) in [(0, 1), (1, 2), (0, 2)] {
        assert!(
            sets[a] != sets[b],
            "counters {a} and {b} gave the same addresses"
        );
        let (x, y) = (sets[a].len() as f64, sets[b].len() as f64);
        assert!((x - y).abs() <= 0.01 * x, "sizes {x} vs {y}");
    }
    // One render has been submitted, so the next render would use counter 1.
    assert!(address_set(&engine.capture().unwrap()) == sets[1]);

    let fixed = scene(
        render_desc(ModeDesc::Hq),
        &[("s", "sphere")],
        vec![object("o", "s", 12)],
    );
    let mut still = ready_engine(fixed);
    still.render().unwrap();
    let a = address_set(&still.capture_at(0).unwrap());
    let b = address_set(&still.capture_at(2).unwrap());
    assert!(
        !a.is_empty() && a == b,
        "non-progressive captures differ across counters"
    );
}

const INVERT_WGSL: &str = "fn post_pixel(color: vec4<f32>, depth: f32, coord: vec2<i32>) -> vec4<f32> {\n    return vec4<f32>(vec3<f32>(1.0) - color.rgb, 1.0);\n}";

fn with_pass(name: &str, wgsl: &str) -> SceneDesc {
    let mut s = scene(
        render_desc(ModeDesc::Hq),
        &[("s", "sphere")],
        vec![object("o", "s", 12)],
    );
    s.render.post_passes = vec![PostPassDesc {
        name: name.to_string(),
        after: "tonemap".to_string(),
        wgsl: Some(wgsl.to_string()),
        ..PostPassDesc::default()
    }];
    s
}

fn plain_pixels() -> Vec<u8> {
    let mut e = ready_engine(scene(
        render_desc(ModeDesc::Hq),
        &[("s", "sphere")],
        vec![object("o", "s", 12)],
    ));
    e.render().unwrap();
    e.read_pixels().unwrap()
}

fn srgb_encode(l: f32) -> f32 {
    let l = l.clamp(0.0, 1.0);
    let v = if l <= 0.0031308 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    v * 255.0
}

#[test]
fn a_scene_post_pass_inverts_the_linear_image() {
    let mut plain = ready_engine(scene(
        render_desc(ModeDesc::Hq),
        &[("s", "sphere")],
        vec![object("o", "s", 12)],
    ));
    plain.render().unwrap();
    let linear = plain.read_linear().unwrap();
    let mut e = ready_engine(with_pass("invert", INVERT_WGSL));
    e.render().unwrap();
    let got = e.read_pixels().unwrap();
    assert_eq!(got.len(), linear.len() * 4);
    for (i, lin) in linear.iter().enumerate() {
        for k in 0..3 {
            let want = srgb_encode(1.0 - lin[k]).round();
            let g = f32::from(got[i * 4 + k]);
            assert!(
                (g - want).abs() <= 1.0,
                "pixel {i} channel {k}: {g} vs {want}"
            );
        }
    }
}

#[test]
fn a_post_pass_with_a_wgsl_error_fails_creation_naming_the_pass() {
    let err = Engine::new(
        new_ctx(),
        with_pass("broken_look", "fn post_pixel(c: vec4<f32>) { nonsense }"),
        EngineOptions::default(),
    )
    .err()
    .expect("a broken pass must not construct");
    assert!(
        matches!(err, EngineError::Gpu(GpuError::Shader { .. })),
        "{err:?}"
    );
    assert!(err.to_string().contains("broken_look"), "{err}");
}

#[test]
fn emptying_the_pass_list_restores_the_original_image() {
    let base = plain_pixels();
    let mut e = ready_engine(with_pass("invert", INVERT_WGSL));
    e.render().unwrap();
    assert!(e.read_pixels().unwrap() != base, "the pass changed nothing");
    let mut render = e.scene().render.clone();
    render.post_passes.clear();
    e.set_render(render).unwrap();
    e.render().unwrap();
    assert!(
        e.read_pixels().unwrap() == base,
        "emptying the list did not restore the image"
    );
}
