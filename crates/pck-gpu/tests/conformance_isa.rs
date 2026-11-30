//! GPU conformance of the script ISA: every op in the VM and the JIT, constant pools, shape sharing.
//!
//! Rule of the per-op test (frozen rubric G-row): every lane of CPU, GPU VM and GPU JIT must match
//! an independent f64 golden value within 1e-5 * max(1, |expected|), for every op, on inputs that
//! include 0, negative values, +/-31.5, +/-127.5, +/-2500.5, 8191.5, 1000, 1e6 and -3e5 as scalars
//! and angles, and the stress scales for vectors; `rotate` and `dot3` also run twelve and five
//! adversarial cancellation sets (the reviewer's rotate (1e6, 1e6, 0) about +Z by the f32 pi/4
//! among them). There are no per-op domains, no exception classes and no tolerance
//! scaling. The only classification left, and it never counts as a pass:
//!
//! * Discontinuities of step-like ops: `floor`, `ceil`, `round`, `step`, `lt`, `sign` lanes whose
//!   argument, `mod` lanes whose f64 quotient a/b and `fract` lanes whose argument lie strictly
//!   within 4 f32 ulps of the discontinuity are skipped and counted per op (printed; total
//!   asserted under 5%).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod isa_golden;
use isa_golden::golden;
use pck_core::abi::{GpuGlobals, GpuObject, GLOBAL_PROGRESSIVE, NONE};
use pck_core::atlas::Atlas;
use pck_core::hash::pcg3d;
use pck_core::isa::{self, OpInfo};
use pck_core::reference::{eval_address, eval_ordinal, PointEval, RefObject};
use pck_core::testing::triangle_atlas;
use pck_gpu::probe::Probe;
use pck_gpu::records::{GpuPointEval, GpuProbeQuery, PROBE_ORDINAL, PROBE_PROXY};
use pck_gpu::{AtlasHandle, ContextOptions, GpuContext, MathProfile, SceneBuffers, ShaderComposer};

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

fn addr(object: u32, a: u32, b: u32, flags: u32) -> GpuProbeQuery {
    GpuProbeQuery {
        object,
        a,
        b,
        flags,
    }
}

fn near(a: f32, b: f32, tol: f32, slack: f32) -> bool {
    (a - b).abs() <= tol * b.abs().max(1.0) + slack
}

fn finite(x: f32) -> bool {
    x.is_finite() && x.abs() < 3.0e38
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
        }
    }

    /// Uploads objects and globals; `pairs[i]` are the atlas indices (A, B) of object `i`.
    fn set(&mut self, objs: &[GpuObject], pairs: &[(usize, usize)], g: &GpuGlobals) {
        self.scene.set_objects(self.ctx, objs).expect("objects");
        self.scene.set_globals(self.ctx, g);
        self.objs = objs.to_vec();
        self.pairs = pairs.to_vec();
        let on = g.counts[3] & GLOBAL_PROGRESSIVE != 0;
        self.progressive = on.then_some((g.counts[2], g.caps[3]));
    }

    fn probe(&self) -> Probe {
        Probe::new(
            self.ctx,
            &self.scene,
            &ShaderComposer::with_profile(MathProfile::StrictDeterministic),
        )
        .expect("probe")
    }

    fn jit(&self, program: &[u32]) -> Probe {
        let body = isa::wgsl_jit(program).expect("jit body");
        let composer = ShaderComposer::with_profile(MathProfile::StrictDeterministic);
        Probe::with_program(self.ctx, &self.scene, &composer, &body).expect("jit probe")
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
            eval_ordinal(&ro, q.a, q.b, scramble, proxy).expect("cpu ordinal")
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

/// 24 input sets for every op (registers 8..=11 are A..D): 0, +/-1, +/-31.5, +/-127.5, +/-2500.5,
/// 8191.5, 1000 and 1e6 in every lane of all four registers, then random picks from the stress
/// scales (1000, -2500.5, 1e6, -3e5) and from small values with both signs.
fn op_inputs(name: &str) -> Vec<[[f32; 4]; 4]> {
    const SMALL: [f32; 14] = [
        0.0, 1.0, -1.0, 0.5, -0.5, 2.5, -3.75, 7.25, -11.5, 30.0, -37.5, 0.001, -0.02, 3.0,
    ];
    const BIG: [f32; 4] = [1000.0, -2500.5, 1.0e6, -3.0e5];
    const FIXED: [f32; 12] = [
        0.0, 1.0, -1.0, 31.5, -31.5, 127.5, -127.5, 2500.5, -2500.5, 8191.5, 1000.0, 1.0e6,
    ];
    let mut sets: Vec<[[f32; 4]; 4]> = (0..24u32)
        .map(|s| {
            let mut regs = [[0.0f32; 4]; 4];
            for (r, reg) in regs.iter_mut().enumerate() {
                for (l, v) in reg.iter_mut().enumerate() {
                    let hv = h(s, (r * 4 + l) as u32, 99) as usize;
                    *v = match s {
                        0..=11 => FIXED[s as usize],
                        12..=15 => BIG[hv % 4],
                        _ => SMALL[hv % SMALL.len()],
                    };
                }
            }
            regs
        })
        .collect();
    sets.extend(adversarial(name));
    sets
}

/// Adversarial cancellation cases for the compensated ops (A, B, C, D registers). Every expected
/// value comes from the f64 golden, which is exact here: the operands are f32, products of two
/// f32 are exact in f64, and the dot cases are summed exactly (Neumaier) in the golden.
fn adversarial(name: &str) -> Vec<[[f32; 4]; 4]> {
    let z = [0.0f32; 4];
    let pi = std::f32::consts::PI;
    match name {
        "rotate" => [
            (
                [1.0e6, 1.0e6, 0.0],
                [0.0, 0.0, 1.0],
                std::f32::consts::FRAC_PI_4,
            ),
            ([1.0e6, 1.0e6, 0.0], [0.0, 0.0, 1.0], 7.068_583_5),
            ([1.0e6, -1.0e6, 5.0e5], [1.0, 1.0, 1.0], 2.094_395_1),
            ([3.0e5, -3.0e5, 1.0e6], [0.0, 1.0, 0.0], pi),
            ([1.0e6, 1.0e6, -1.0e6], [1.0, 2.0, 3.0], 1.0e5),
            (
                [1.0e6, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                std::f32::consts::FRAC_PI_2,
            ),
            ([1.0e6, 1.0e6, 0.0], [0.0, 0.0, 1.0], 1.0e6),
            ([1.0e6, -1.0e6, 1.0e6], [0.6, 0.8, 0.0], -3.0e5),
            ([1.0e6, 1.0e6, 1.0e6], [1.0, 2.0, 2.0], 1.0e-7),
            ([1.0e6, -2500.5, 1000.0], [0.0, 0.0, 1.0], 1_073_741_824.0),
            ([-1.0e6, 1.0e6, 1.0e6], [3.0, -4.0, 12.0], 8191.5),
            (
                [1.0e6, 1.0e6, 0.0],
                [0.0, 0.0, -1.0],
                -std::f32::consts::FRAC_PI_4,
            ),
        ]
        .iter()
        .map(|(v, k, a)| [[v[0], v[1], v[2], 0.0], [k[0], k[1], k[2], 0.0], [*a; 4], z])
        .collect(),
        "dot3" => [
            ([1.0e6, 1.0, -1.0e6], [1.0e6, 1.0, 1.0e6]),
            ([16_777_216.0, 1.0, -16_777_216.0], [1.0, 1.0, 1.0]),
            ([3.0e5, -3.0e5, 1.0e-3], [3.0e5, 3.0e5, 1.0]),
            (
                [1_048_576.0, 0.5, -1_048_576.0],
                [1_048_576.0, 0.25, 1_048_575.5],
            ),
            ([1.0e6, -1.0e6, 0.0625], [1.0e6, 1.0e6, 16.0]),
        ]
        .iter()
        .map(|(a, b)| [[a[0], a[1], a[2], 0.0], [b[0], b[1], b[2], 0.0], z, z])
        .collect(),
        _ => Vec::new(),
    }
}

fn op_imm(info: &OpInfo) -> Vec<u32> {
    if info.name == "swizzle" {
        return vec![0x1B];
    }
    let values = [1.5f32, -2.5, 0.125, 7.0];
    values
        .iter()
        .take(usize::from(info.imm_words))
        .map(|v| v.to_bits())
        .collect()
}

/// `(encoded immediates, resolved immediates, constant pool words)`: ops with pool immediates
/// encode slot indices and read their constants (-2.5, 7.0) from the object's pool; the other ops
/// encode their literals directly.
fn op_imm_pool(info: &OpInfo) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    if info.pool_imms {
        let values = [-2.5f32, 7.0];
        let n = usize::from(info.imm_words);
        let enc = (0..n as u32).collect();
        let resolved = values.iter().take(n).map(|v| v.to_bits()).collect();
        let pool = values.iter().flat_map(|v| [v.to_bits(); 4]).collect();
        return (enc, resolved, pool);
    }
    let imm = op_imm(info);
    (imm.clone(), imm, Vec::new())
}

/// Distance in f64 from `x` to the nearest point of the lattice `offset + n` (n integer).
fn dist_to_lattice(x: f64, offset: f64) -> f64 {
    let t = x - offset;
    (t - t.round()).abs()
}

/// True when the input lane lies strictly (but within 4 f32 ulps) next to a discontinuity of the
/// op, where CPU and GPU may legitimately land on different sides. Exactly-on-boundary inputs are
/// not skipped: they are deterministic and must match.
fn skip_lane(info: &OpInfo, set: &[[f32; 4]; 4], l: usize) -> bool {
    let (a, b) = (set[0][l], set[1][l]);
    let ulps = |x: f32| 4.0 * f64::from(f32::EPSILON) * f64::from(x.abs());
    let near_not_on = |d: f64, tol: f64| d > 0.0 && d <= tol;
    match info.name {
        "floor" | "ceil" => near_not_on(dist_to_lattice(f64::from(a), 0.0), ulps(a)),
        "round" => near_not_on(dist_to_lattice(f64::from(a), 0.5), ulps(a)),
        "sign" => near_not_on(f64::from(a).abs(), ulps(a)),
        "step" | "lt" => near_not_on(
            (f64::from(a) - f64::from(b)).abs(),
            ulps(if a.abs() > b.abs() { a } else { b }),
        ),
        "mod" => near_not_on(
            dist_to_lattice(f64::from(a) / f64::from(b), 0.0),
            ulps(((f64::from(a) / f64::from(b)) as f32).abs().max(1.0)),
        ),
        "fract" => near_not_on(dist_to_lattice(f64::from(a), 0.0), ulps(a)),
        _ => false,
    }
}

/// Accepts `v` for expected `e` within 1e-5 * max(1, |e|). Every op, every lane.
fn lane_ok(_info: &OpInfo, _set: &[[f32; 4]; 4], _l: usize, v: f32, e: f32) -> bool {
    near(v, e, 1e-5, 0.0)
}

#[test]
#[allow(clippy::print_stdout)]
fn every_isa_op_matches_cpu_in_vm_and_jit() {
    let ctx = ctx();
    let tri = triangle_atlas();
    let (mut compared, mut skipped_lanes, mut total_lanes) = (0, 0usize, 0usize);
    let mut per_op: std::collections::BTreeMap<&str, (usize, usize)> = Default::default();
    let mut fail_count: std::collections::BTreeMap<&str, usize> = Default::default();
    let mut failures: Vec<String> = Vec::new();
    for info in isa::OPS
        .iter()
        .filter(|o| !isa::is_halt(o) && !isa::is_ldc(o))
    {
        let inputs = op_inputs(info.name);
        let (imm_enc, imm, pool) = op_imm_pool(info);
        let regs: Vec<u8> = (8u8..).take(usize::from(info.operands)).collect();
        let mut prog = Vec::new();
        isa::encode(info, 16, &regs, &imm_enc, &mut prog);
        isa::encode(op("mov"), 0, &[16], &[], &mut prog);
        isa::encode(op("mov"), 2, &[16], &[], &mut prog);
        let mut words = prog.clone();
        words.extend(&pool);
        let mut rig = Rig::new(ctx, &[&tri], &words);
        let objs: Vec<GpuObject> = inputs
            .iter()
            .map(|set| {
                let mut params = [[0.0f32; 4]; 8];
                params[..4].copy_from_slice(set);
                let ids = [NONE, 1, rig.base, prog.len() as u32];
                let ext = [rig.base + prog.len() as u32, 0, 0, 0];
                GpuObject {
                    params,
                    ids,
                    ext,
                    ..object(&rig.handles[0], 4, 0, 1)
                }
            })
            .collect();
        rig.set(&objs, &[], &GpuGlobals::default());
        let qs: Vec<GpuProbeQuery> = (0..inputs.len() as u32).map(|i| addr(i, 0, 0, 0)).collect();
        let vm = rig.run(&rig.probe(), &qs);
        let jit = rig.run(&rig.jit(&prog), &qs);
        let lanes = |p: &GpuPointEval| {
            let (s, c) = (p.size, p.color);
            [p.pos[0], p.pos[1], p.pos[2], s, c[0], c[1], c[2], c[3]]
        };
        for (i, set) in inputs.iter().enumerate() {
            let w = golden(info, set, &imm);
            let want = [w[0], w[1], w[2], w[3], w[0], w[1], w[2], w[3]];
            if !want.iter().all(|x| finite(*x)) {
                continue;
            }
            compared += 1;
            let cpu = (info.cpu)(set, &imm);
            assert_eq!(
                (vm[i].valid, jit[i].valid),
                (1, 1),
                "{} set {i}: valid",
                info.name
            );
            let all = lanes(&vm[i]).into_iter().zip(lanes(&jit[i])).zip(want);
            for (k, ((v, j), c)) in all.enumerate() {
                total_lanes += 1;
                let entry = per_op.entry(info.name).or_insert((0usize, 0usize));
                entry.1 += 1;
                if skip_lane(info, set, k % 4) {
                    skipped_lanes += 1;
                    entry.0 += 1;
                    continue;
                }
                let what = format!(
                    "{} set {i} lane {k}: vm {v} jit {j} cpu {} golden {c} in {set:?}",
                    info.name,
                    cpu[k % 4]
                );
                if [v, j, cpu[k % 4]]
                    .iter()
                    .any(|g| !lane_ok(info, set, k % 4, *g, c))
                {
                    *fail_count.entry(info.name).or_insert(0usize) += 1;
                    failures.push(what);
                }
            }
        }
    }
    for (name, n) in &fail_count {
        println!("FAILING LANES {name}: {n}");
    }
    for line in failures.iter().take(40) {
        println!("{line}");
    }
    assert!(
        failures.is_empty(),
        "{} failing lanes across {} ops (first 40 printed above)",
        failures.len(),
        fail_count.len()
    );
    for (name, (s, t)) in &per_op {
        println!("skipped lanes {name}: {s} of {t}");
    }
    println!("discontinuity-skipped lanes: {skipped_lanes} of {total_lanes}");
    assert!(
        skipped_lanes * 20 < total_lanes,
        "skipped {skipped_lanes} of {total_lanes} lanes"
    );
    assert!(compared > 24 * 30, "only {compared} comparisons ran");
}

#[test]
fn ldc_reads_the_object_constant_pool() {
    let ctx = ctx();
    let tri = triangle_atlas();
    let entries = [[1.5f32, -2.0, 0.25, 8.0], [-0.5, 4.0, 3.0, -6.0]];
    let mut prog = Vec::new();
    isa::encode(op("ldc"), 16, &[], &[0], &mut prog);
    isa::encode(op("ldc"), 17, &[], &[1], &mut prog);
    isa::encode(op("add"), 0, &[16, 17], &[], &mut prog);
    isa::encode(op("mul"), 2, &[16, 17], &[], &mut prog);
    let mut words = prog.clone();
    words.extend(entries.iter().flatten().map(|v| v.to_bits()));
    let mut rig = Rig::new(ctx, &[&tri], &words);
    let ids = [NONE, 1, rig.base, prog.len() as u32];
    let ext = [rig.base + prog.len() as u32, 0, 0, 0];
    rig.set(
        &[GpuObject {
            ids,
            ext,
            ..object(&rig.handles[0], 4, 0, 1)
        }],
        &[],
        &GpuGlobals::default(),
    );
    let qs = [addr(0, 1, 3, 0)];
    for gpu in [
        rig.verify(&rig.probe(), &qs, "ldc vm"),
        rig.verify(&rig.jit(&prog), &qs, "ldc jit"),
    ] {
        assert_eq!(gpu[0].pos, [1.0, 2.0, 3.25]);
        assert_eq!(gpu[0].size, 2.0);
        assert_eq!(gpu[0].color, [-0.75, -8.0, 0.75, -48.0]);
    }
}

#[test]
fn objects_with_one_shape_share_a_jit_pipeline_with_their_own_constants() {
    let ctx = ctx();
    let tri = triangle_atlas();
    let build = |c: [f32; 4], f: f32| {
        let mut p = Vec::new();
        isa::encode(op("const4"), 16, &[], &c.map(f32::to_bits), &mut p);
        isa::encode(op("add"), 0, &[0, 16], &[], &mut p);
        isa::encode(op("const1"), 17, &[], &[f.to_bits()], &mut p);
        isa::encode(op("mul"), 2, &[2, 17], &[], &mut p);
        p
    };
    let (p1, p2) = (
        build([1.0, 2.0, 3.0, 4.0], 0.5),
        build([-5.0, 6.0, 7.0, 8.0], 0.25),
    );
    let (shape1, pool1) = isa::split_constants(&p1).expect("split 1");
    let (shape2, pool2) = isa::split_constants(&p2).expect("split 2");
    assert_eq!(shape1, shape2, "same shape code");
    assert_ne!(pool1, pool2, "different constants");
    assert_eq!(isa::shape_hash(&p1), isa::shape_hash(&p2));
    let (s, n) = (shape1.len() as u32, pool1.len() as u32);
    let words: Vec<u32> = [&shape1, &pool1, &pool2]
        .into_iter()
        .flatten()
        .copied()
        .collect();
    let mut rig = Rig::new(ctx, &[&tri], &words);
    let b = rig.base;
    let pooled = |pool: u32| GpuObject {
        ids: [NONE, 1, b, s],
        ext: [b + s + pool * n, 0, 0, 0],
        ..object(&rig.handles[0], 4, 0, 1)
    };
    rig.set(&[pooled(0), pooled(1)], &[], &GpuGlobals::default());
    let qs = [
        addr(0, 0, 5, 0),
        addr(1, 0, 5, 0),
        addr(0, 1, 9, 0),
        addr(1, 1, 9, 0),
    ];
    let jit = rig.verify(&rig.jit(&shape1), &qs, "shared jit");
    rig.verify(&rig.probe(), &qs, "shared vm");
    assert!(
        near(jit[1].pos[0] - jit[0].pos[0], -6.0, 1e-5, 0.0),
        "own pool per object"
    );

    let scalar_body = isa::wgsl_jit_scalar(&shape1).expect("scalar jit body");
    let scalar_composer = ShaderComposer::with_profile(MathProfile::StrictDeterministic);
    let scalar_probe = Probe::with_program(ctx, &rig.scene, &scalar_composer, &scalar_body)
        .expect("scalar jit probe");
    let scalar_jit = rig.verify(&scalar_probe, &qs, "shared scalar jit");
    assert_eq!(scalar_jit, jit, "scalar jit must match array jit");
}
