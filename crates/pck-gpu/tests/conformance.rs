//! GPU conformance: the WGSL point evaluation, VM and JIT against the CPU reference.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use glam::{Mat4, Vec3};
use pck_core::abi::{
    GpuGlobals, GpuObject, GLOBAL_HASHED_SAMPLER, GLOBAL_PROGRESSIVE, NONE, OBJ_MORPHING,
};
use pck_core::atlas::Atlas;
use pck_core::hash::pcg3d;
use pck_core::isa::{self, OpInfo};
use pck_core::reference::{eval_address, eval_ordinal_with, PointEval, RefObject};
use pck_core::testing::{grid_atlas, square_atlas, triangle_atlas};
use pck_gpu::probe::Probe;
use pck_gpu::records::{record_structs, GpuPointEval, GpuProbeQuery, PROBE_ORDINAL, PROBE_PROXY};
use pck_gpu::{AtlasHandle, ContextOptions, GpuContext, GpuError, SceneBuffers, ShaderComposer};

static CTX: std::sync::OnceLock<GpuContext> = std::sync::OnceLock::new();

fn ctx() -> &'static GpuContext {
    CTX.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions::default())
            .unwrap_or_else(|e| panic!("conformance tests need a hardware GPU adapter: {e}"))
    })
}

fn h(a: u32, b: u32, c: u32) -> u32 {
    pcg3d([a, b, c])[0]
}

fn shuffled(n: u32, seed: u32) -> Vec<u32> {
    let mut v: Vec<u32> = (0..n).collect();
    for i in (1..v.len()).rev() {
        v.swap(i, h(i as u32, seed, 5) as usize % (i + 1));
    }
    v
}

fn addr(object: u32, a: u32, b: u32, flags: u32) -> GpuProbeQuery {
    GpuProbeQuery {
        object,
        a,
        b,
        flags,
    }
}

fn ord(object: u32, node: u32, k: u32, flags: u32) -> GpuProbeQuery {
    addr(object, node, k, flags | PROBE_ORDINAL)
}

fn near(a: f32, b: f32, tol: f32, slack: f32) -> bool {
    (a - b).abs() <= tol * b.abs().max(1.0) + slack
}

fn bit_eq(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a == 0.0 && b == 0.0)
}

fn op(name: &str) -> &'static OpInfo {
    isa::op_by_name(name).unwrap_or_else(|| panic!("op {name} missing"))
}

fn object(hd: &AtlasHandle, q: u32, level: u32, seed: u32) -> GpuObject {
    GpuObject {
        atlas_a: hd.as_abi(),
        atlas_b: hd.as_abi(),
        lod: [0, level, 1, q],
        ids: [NONE, seed, 0, 0],
        ..GpuObject::default()
    }
}

fn assert_point(g: &GpuPointEval, c: &PointEval, what: &str) {
    assert_eq!(g.leaf, c.leaf, "{what}: leaf");
    assert_eq!(g.j, c.j, "{what}: j");
    assert_eq!(g.ident_leaf, c.ident_leaf, "{what}: ident_leaf");
    assert_eq!(g.leaf_b, c.leaf_b, "{what}: leaf_b");
    assert_eq!(g.valid, 1, "{what}: valid");
    let mut pairs: Vec<(&str, f32, f32)> = Vec::new();
    pairs.extend(g.pos.iter().zip(c.pos).map(|(a, b)| ("pos", *a, b)));
    pairs.push(("size", g.size, c.size));
    pairs.extend(
        g.normal
            .iter()
            .zip(c.normal)
            .map(|(a, b)| ("normal", *a, b)),
    );
    pairs.extend(g.color.iter().zip(c.color).map(|(a, b)| ("color", *a, b)));
    let seed = [c.seed.dir[0], c.seed.dir[1], c.seed.dir[2], c.seed.w];
    pairs.extend(g.seed.iter().zip(seed).map(|(a, b)| ("seed", *a, b)));
    for (name, a, b) in pairs {
        assert!(near(a, b, 1e-5, 0.0), "{what}: {name} gpu {a} cpu {b}");
    }
}

/// Scene buffers, the CPU view of the same word heap and the CPU description of the objects.
struct Rig<'a> {
    ctx: &'a GpuContext,
    scene: SceneBuffers,
    atlases: Vec<&'a Atlas>,
    handles: Vec<AtlasHandle>,
    base: u32,
    words: Vec<u32>,
    objs: Vec<GpuObject>,
    pairs: Vec<(usize, usize)>,
    progressive: Option<(u32, u32)>,
    hashed: bool,
}

impl<'a> Rig<'a> {
    fn new(ctx: &'a GpuContext, atlases: &[&'a Atlas], words: &[u32]) -> Self {
        let mut scene = SceneBuffers::new(ctx).expect("scene buffers");
        let handles = atlases
            .iter()
            .map(|a| scene.add_atlas(ctx, a).expect("atlas"))
            .collect();
        let base = scene.add_words(ctx, words).expect("add words");
        let mut heap = vec![0u32; base as usize];
        heap.extend_from_slice(words);
        Self {
            ctx,
            scene,
            atlases: atlases.to_vec(),
            handles,
            base,
            words: heap,
            objs: Vec::new(),
            pairs: Vec::new(),
            progressive: None,
            hashed: false,
        }
    }

    /// Uploads objects and globals; `pairs[i]` are the atlas indices (A, B) of object `i`.
    fn set(&mut self, objs: &[GpuObject], pairs: &[(usize, usize)], g: &GpuGlobals) {
        self.scene.set_objects(self.ctx, objs).expect("objects");
        self.scene.set_globals(self.ctx, g);
        self.objs = objs.to_vec();
        self.pairs = pairs.to_vec();
        let on = g.counts[3] & GLOBAL_PROGRESSIVE != 0;
        self.hashed = g.counts[3] & GLOBAL_HASHED_SAMPLER != 0;
        self.progressive = on.then_some((g.counts[2], g.caps[3]));
    }

    fn probe(&self) -> Probe {
        Probe::new(self.ctx, &self.scene, &ShaderComposer::new()).expect("probe")
    }

    fn run(&self, probe: &Probe, qs: &[GpuProbeQuery]) -> Vec<GpuPointEval> {
        probe.run(self.ctx, &self.scene, qs).expect("probe run")
    }

    fn cpu(&self, q: &GpuProbeQuery) -> PointEval {
        let i = q.object as usize;
        let (a, b) = self.pairs.get(i).copied().unwrap_or((0, 0));
        let ro = RefObject {
            object: &self.objs[i],
            atlas_a: self.atlases[a],
            atlas_b: self.atlases[b],
            words: &self.words,
        };
        let proxy = q.flags & PROBE_PROXY != 0;
        if q.flags & PROBE_ORDINAL != 0 {
            let scramble = self.progressive.map_or(0, |(frame, seed)| {
                pcg3d([frame, q.a ^ q.object.wrapping_mul(0x9E37_79B9), seed])[0]
            });
            eval_ordinal_with(&ro, q.a, q.b, scramble, proxy, self.hashed).expect("cpu ordinal")
        } else {
            let level = self.objs[i].lod[1];
            eval_address(&ro, q.a, q.b, proxy.then_some(q.a >> level)).expect("cpu address")
        }
    }

    /// Runs `qs` and asserts every record against the CPU reference.
    fn verify(&self, probe: &Probe, qs: &[GpuProbeQuery], what: &str) -> Vec<GpuPointEval> {
        let gpu = self.run(probe, qs);
        assert_eq!(gpu.len(), qs.len(), "{what}: result count");
        for (g, q) in gpu.iter().zip(qs) {
            assert_point(g, &self.cpu(q), &format!("{what} {q:?}"));
        }
        gpu
    }
}

fn shader_error(r: Result<String, GpuError>) -> (String, String) {
    match r {
        Err(GpuError::Shader { name, message }) => (name, message),
        other => panic!("expected a shader error, got {other:?}"),
    }
}

#[test]
fn composer_includes_once_nests_and_reports_unknown_modules() {
    let mut c = ShaderComposer::new();
    c.add_module("t_b", "B");
    c.add_module("t_a", "A1\n//#include \"t_b\"\nA2");
    c.add_module("t_root", "//#include \"t_a\"\n  //#include \"t_b\"  \nR");
    assert_eq!(c.compose("t_root").unwrap(), "A1\nB\nA2\nR\n");
    c.add_module("t_bad", "x\n//#include \"t_missing\"\n");
    let (name, message) = shader_error(c.compose("t_bad"));
    assert_eq!(name, "t_bad");
    assert!(
        message.contains("line 2") && message.contains("t_missing"),
        "{message}"
    );
    assert_eq!(
        shader_error(c.compose("t_no_such_root")).0,
        "t_no_such_root"
    );
}

#[test]
fn composer_conditionals_and_slots() {
    let mut c = ShaderComposer::new();
    c.add_module("t_cond", "a\n//#if FLAG\nyes\n//#else\nno\n//#endif\nb");
    assert_eq!(c.compose("t_cond").unwrap(), "a\nno\nb\n");
    c.define("FLAG");
    assert_eq!(c.compose("t_cond").unwrap(), "a\nyes\nb\n");
    c.undefine("FLAG");
    assert_eq!(c.compose("t_cond").unwrap(), "a\nno\nb\n");
    c.add_module("t_nested", "//#if A\n//#if B\nx\n//#endif\n//#endif");
    let (_, m) = shader_error(c.compose("t_nested"));
    assert!(m.contains("line 2") && m.contains("nested"), "{m}");
    c.add_module("t_endif", "x\n//#endif");
    assert!(shader_error(c.compose("t_endif")).1.contains("line 2"));
    c.add_module("t_open", "//#if A\nx");
    shader_error(c.compose("t_open"));
    c.add_module("t_slot", "let v = {{T_SLOT}};\nlet w = {{T_SLOT}} + 1;");
    let (name, m) = shader_error(c.compose("t_slot"));
    assert_eq!(name, "t_slot");
    assert!(m.contains("line 1") && m.contains("T_SLOT"), "{m}");
    c.set_slot("T_SLOT", "42");
    assert_eq!(
        c.compose("t_slot").unwrap(),
        "let v = 42;\nlet w = 42 + 1;\n"
    );
}

#[test]
fn record_layouts_are_exact_and_the_probe_shader_compiles() {
    assert_eq!(std::mem::size_of::<GpuPointEval>(), 80);
    assert_eq!(std::mem::size_of::<GpuProbeQuery>(), 16);
    let recs = record_structs();
    assert_eq!((recs[0].0, recs[0].1), ("PointEval", 80));
    assert_eq!(recs[0].2[3], ("valid", 28, 4));
    assert_eq!(recs[0].2[9], ("seed", 64, 16));
    assert_eq!((recs[1].0, recs[1].1), ("ProbeQuery", 16));
    assert_eq!(
        recs[1].2,
        [("object", 0, 4), ("a", 4, 4), ("b", 8, 4), ("flags", 12, 4)]
    );
    assert_eq!((recs[2].0, recs[2].1), ("CaptureRecord", 20));
    assert_eq!(
        recs[2].2,
        [
            ("object", 0, 4),
            ("leaf", 4, 4),
            ("j", 8, 4),
            ("pix", 12, 4),
            ("depth_bits", 16, 4)
        ]
    );
    // A record/stride mismatch fails shader validation; an empty batch returns empty.
    let ctx = ctx();
    let atlas = triangle_atlas();
    let rig = Rig::new(ctx, &[&atlas], &[0]);
    assert!(rig.run(&rig.probe(), &[]).is_empty());
}

#[test]
fn static_addresses_match_cpu_in_shuffled_and_reversed_order() {
    let ctx = ctx();
    let atlas = grid_atlas(6, 2);
    let mut rig = Rig::new(ctx, &[&atlas], &[0]);
    rig.set(
        &[object(&rig.handles[0], 12, 0, 0xC0FFEE)],
        &[],
        &GpuGlobals::default(),
    );
    let mut qs: Vec<GpuProbeQuery> = (0..4096u32)
        .map(|i| addr(0, h(i, 1, 2) % 64, h(i, 3, 4) % 4096, 0))
        .collect();
    qs.extend([(0, 0), (63, 4095), (0, 4095), (63, 0)].map(|(l, j)| addr(0, l, j, 0)));
    let qs: Vec<GpuProbeQuery> = shuffled(qs.len() as u32, 7)
        .iter()
        .map(|&i| qs[i as usize])
        .collect();
    let probe = rig.probe();
    let gpu = rig.verify(&probe, &qs, "static");
    let rev: Vec<GpuProbeQuery> = qs.iter().rev().copied().collect();
    let mut back = rig.run(&probe, &rev);
    back.reverse();
    assert_eq!(back, gpu, "results depend on query order");
}

#[test]
fn small_atlases_match_cpu_exhaustively() {
    let ctx = ctx();
    let (tri, sq) = (triangle_atlas(), square_atlas());
    let mut rig = Rig::new(ctx, &[&tri, &sq], &[0]);
    let objs = [
        object(&rig.handles[0], 3, 0, 5),
        object(&rig.handles[1], 3, 0, 6),
    ];
    rig.set(&objs, &[(0, 0), (1, 1)], &GpuGlobals::default());
    let mut qs = Vec::new();
    for j in 0..8 {
        qs.extend((0..2).map(|l| addr(0, l, j, 0)));
        qs.extend((0..4).map(|l| addr(1, l, j, 0)));
    }
    rig.verify(&rig.probe(), &qs, "small");
}

#[test]
fn large_n_matches_cpu_near_the_top_of_the_index_range() {
    let ctx = ctx();
    let atlas = grid_atlas(6, 2);
    let mut rig = Rig::new(ctx, &[&atlas], &[0]);
    let objs = [
        object(&rig.handles[0], 28, 0, 17),
        object(&rig.handles[0], 31, 0, 18),
    ];
    rig.set(&objs, &[], &GpuGlobals::default());
    let mut qs = Vec::new();
    for (o, q) in [(0u32, 28u32), (1, 31)] {
        let top = (1u32 << q) - 1;
        let half = 1u32 << (q - 1);
        let fixed = [0, 1, top, top - 1, top - 2, half, half - 1, half + 1];
        qs.extend(fixed.map(|j| addr(o, 63, j, 0)));
        qs.extend(fixed.map(|j| addr(o, 0, j, 0)));
        qs.extend((0..400u32).map(|i| addr(o, h(i, o, 1) % 64, h(i, o, 2) % (top + 1), 0)));
        qs.extend((0..64u32).map(|i| addr(o, h(i, o, 3) % 64, top - h(i, o, 4) % 4096, 0)));
    }
    rig.verify(&rig.probe(), &qs, "large n");
}

const LEVEL_SPECS: [(u32, u32); 6] = [(0, 12), (2, 12), (4, 12), (4, 31), (6, 31), (0, 31)];

fn ordinal_queries(specs: &[(u32, u32)], flags: u32) -> Vec<GpuProbeQuery> {
    let mut qs = Vec::new();
    for (o, &(level, _)) in (0u32..).zip(specs) {
        let count = 64u32 >> level;
        for t in 0..48u32 {
            let node = match t {
                0 => 0,
                1 => count - 1,
                _ => h(t, o, 1) % count,
            };
            let k = match t % 6 {
                0 => t,
                1 => 100 + t,
                2 => (1 << 20) - 1 - t,
                _ => h(t, o, 2),
            };
            qs.push(ord(o, node, k, flags));
        }
    }
    qs
}

fn level_objects(hd: &AtlasHandle, specs: &[(u32, u32)]) -> Vec<GpuObject> {
    (100u32..)
        .zip(specs)
        .map(|(seed, &(level, q))| object(hd, q, level, seed))
        .collect()
}

fn ordinal_case(progressive: bool) {
    let ctx = ctx();
    let atlas = grid_atlas(6, 2);
    let mut rig = Rig::new(ctx, &[&atlas], &[0]);
    let objs = level_objects(&rig.handles[0], &LEVEL_SPECS);
    let mut globals = GpuGlobals::default();
    if progressive {
        globals.counts = [0, 0, 7, GLOBAL_PROGRESSIVE];
        globals.caps = [0, 0, 0, 99];
    }
    rig.set(&objs, &[], &globals);
    let qs = ordinal_queries(&LEVEL_SPECS, 0);
    rig.verify(&rig.probe(), &qs, "ordinal");
}

#[test]
fn ordinals_match_cpu_with_stable_and_progressive_scramble() {
    ordinal_case(false);
    ordinal_case(true);
}

#[test]
fn hashed_sampler_flag_selects_the_baseline_order() {
    let ctx = ctx();
    let atlas = grid_atlas(6, 2);
    let mut rig = Rig::new(ctx, &[&atlas], &[0]);
    let objs = level_objects(&rig.handles[0], &LEVEL_SPECS);
    let qs = ordinal_queries(&LEVEL_SPECS, 0);
    let probe = rig.probe();
    let plain = GpuGlobals::default();
    rig.set(&objs, &[], &plain);
    let owen = rig.verify(&probe, &qs, "flag clear");
    for hashed_globals in [
        GpuGlobals {
            counts: [0, 0, 0, GLOBAL_HASHED_SAMPLER],
            ..GpuGlobals::default()
        },
        GpuGlobals {
            counts: [0, 0, 7, GLOBAL_HASHED_SAMPLER | GLOBAL_PROGRESSIVE],
            caps: [0, 0, 0, 99],
            ..GpuGlobals::default()
        },
    ] {
        rig.set(&objs, &[], &hashed_globals);
        let hashed = rig.verify(&probe, &qs, "flag set");
        let differing = hashed
            .iter()
            .zip(&owen)
            .filter(|(a, b)| (a.leaf, a.j) != (b.leaf, b.j))
            .count();
        assert!(differing > qs.len() / 2, "only {differing} ordinals differ");
    }
}

#[test]
fn proxy_flag_matches_cpu_proxy_path() {
    let ctx = ctx();
    let atlas = grid_atlas(6, 2);
    let mut rig = Rig::new(ctx, &[&atlas], &[0]);
    let specs = [(0, 12), (2, 12), (4, 12)];
    rig.set(
        &level_objects(&rig.handles[0], &specs),
        &[],
        &GpuGlobals::default(),
    );
    let mut qs = ordinal_queries(&specs, PROBE_PROXY);
    for o in 0..3u32 {
        qs.extend((0..40u32).map(|i| addr(o, h(i, 9, o) % 64, h(i, 8, 7) % 4096, PROBE_PROXY)));
    }
    let probe = rig.probe();
    rig.verify(&probe, &qs, "proxy");
    let exact = rig.run(&probe, &[addr(0, 5, 100, 0)]);
    let proxy = rig.run(&probe, &[addr(0, 5, 100, PROBE_PROXY)]);
    assert_ne!(
        exact[0].pos, proxy[0].pos,
        "proxy must differ from the exact sample"
    );
}

#[test]
fn model_matrix_translation_rotation_scale_matches_cpu() {
    let ctx = ctx();
    let atlas = grid_atlas(6, 2);
    let mut rig = Rig::new(ctx, &[&atlas], &[0]);
    let m = Mat4::from_translation(Vec3::new(0.3, -1.2, 2.5))
        * Mat4::from_axis_angle(Vec3::new(1.0, 2.0, 3.0).normalize(), 0.7)
        * Mat4::from_scale(Vec3::splat(1.7));
    let o = GpuObject {
        model_a: m.to_cols_array_2d(),
        norm_a: pck_core::math::normal_matrix_3x4(&m),
        ..object(&rig.handles[0], 12, 2, 31)
    };
    rig.set(&[o], &[], &GpuGlobals::default());
    let mut qs: Vec<GpuProbeQuery> = (0..256u32)
        .map(|i| addr(0, h(i, 1, 1) % 64, h(i, 2, 2) % 4096, 0))
        .collect();
    qs.extend((0..64u32).map(|i| addr(0, h(i, 3, 3) % 64, h(i, 4, 4) % 4096, PROBE_PROXY)));
    qs.extend((0..64u32).map(|i| ord(0, h(i, 5, 5) % 16, h(i, 6, 6), 0)));
    let gpu = rig.verify(&rig.probe(), &qs, "model");
    // The transform really was applied: the unit grid at z = 0 is moved off the plane.
    assert!(gpu.iter().take(256).any(|p| p.pos[2].abs() > 0.5));
}

#[test]
fn morph_matches_cpu_and_endpoints_are_bitwise() {
    let ctx = ctx();
    let (a, b) = (grid_atlas(6, 2), grid_atlas(6, 1));
    let perm: Vec<u32> = (0..64u32).rev().collect();
    let ident = shuffled(64, 3);
    let mut ident_b = vec![0u32; 64];
    for (l, &p) in perm.iter().enumerate() {
        ident_b[p as usize] = ident[l];
    }
    let mut prog = Vec::new();
    isa::encode(op("swizzle"), 16, &[7], &[0], &mut prog);
    isa::encode(op("mix"), 0, &[0, 3, 16], &[], &mut prog);
    isa::encode(op("mix"), 2, &[2, 5, 16], &[], &mut prog);
    let words: Vec<u32> = [&perm, &ident, &ident_b, &prog]
        .into_iter()
        .flatten()
        .copied()
        .collect();
    let mut rig = Rig::new(ctx, &[&a, &b], &words);
    let (base, ha, hb) = (rig.base, rig.handles[0], rig.handles[1]);
    let ma = Mat4::from_translation(Vec3::new(0.5, -0.25, 0.75)) * Mat4::from_rotation_z(0.4);
    let mb = Mat4::from_translation(Vec3::new(-1.0, 2.0, 0.3))
        * Mat4::from_scale(Vec3::splat(0.6))
        * Mat4::from_rotation_y(-0.9);
    let (pc, len) = (base + 192, prog.len() as u32);
    let mk = |t: f32| {
        [
            GpuObject {
                atlas_b: hb.as_abi(),
                model_a: ma.to_cols_array_2d(),
                model_b: mb.to_cols_array_2d(),
                norm_a: pck_core::math::normal_matrix_3x4(&ma),
                norm_b: pck_core::math::normal_matrix_3x4(&mb),
                ids: [base, 77, pc, len],
                mode: [0, 0, OBJ_MORPHING, base + 64],
                anim: [t, 0.0, 1.0, 0.0],
                ..object(&ha, 10, 0, 77)
            },
            GpuObject {
                model_a: ma.to_cols_array_2d(),
                norm_a: pck_core::math::normal_matrix_3x4(&ma),
                ids: [NONE, 77, pc, 0],
                mode: [0, 0, 0, base + 64],
                ..object(&ha, 10, 0, 77)
            },
            GpuObject {
                model_a: mb.to_cols_array_2d(),
                norm_a: pck_core::math::normal_matrix_3x4(&mb),
                ids: [NONE, 77, pc, 0],
                mode: [0, 0, 0, base + 128],
                ..object(&hb, 10, 0, 77)
            },
        ]
    };
    let lj: Vec<(u32, u32)> = (0..300u32)
        .map(|i| (h(i, 1, 2) % 64, h(i, 3, 4) % 1024))
        .collect();
    let morph_q: Vec<_> = lj.iter().map(|&(l, j)| addr(0, l, j, 0)).collect();
    let a_q: Vec<_> = lj.iter().map(|&(l, j)| addr(1, l, j, 0)).collect();
    let b_q: Vec<_> = lj
        .iter()
        .map(|&(l, j)| addr(2, perm[l as usize], j, 0))
        .collect();
    let proxy_q: Vec<_> = lj
        .iter()
        .take(64)
        .map(|&(l, j)| addr(0, l, j, PROBE_PROXY))
        .collect();
    let probe = rig.probe();
    for t in [0.0f32, 0.25, 0.5, 0.75, 1.0] {
        rig.set(&mk(t), &[(0, 1), (0, 0), (1, 1)], &GpuGlobals::default());
        let gpu = rig.verify(&probe, &morph_q, &format!("morph t={t}"));
        for (g, &(l, _)) in gpu.iter().zip(&lj) {
            assert_eq!(g.leaf_b, perm[l as usize], "transport permutation");
            assert_eq!(g.ident_leaf, ident[l as usize], "identity map");
        }
        if t == 0.5 {
            rig.verify(&probe, &proxy_q, "morph proxy");
        }
        let endpoint = if t == 0.0 {
            rig.run(&probe, &a_q)
        } else if t == 1.0 {
            rig.run(&probe, &b_q)
        } else {
            continue;
        };
        for (m, e) in gpu.iter().zip(&endpoint) {
            let same = m.pos.iter().zip(e.pos).all(|(x, y)| bit_eq(*x, y));
            assert!(same, "t={t}: morph {:?} vs endpoint {:?}", m.pos, e.pos);
        }
    }
}
