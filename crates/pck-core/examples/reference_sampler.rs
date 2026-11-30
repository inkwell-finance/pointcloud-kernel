//! Standalone pck-core example: the CPU reference sampler on a hand-built unit-triangle atlas.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashSet;

use pck_core::abi::{GpuAtom, GpuFragment, GpuPrim, NONE};
use pck_core::atlas::Atlas;
use pck_core::hash::point_seed;
use pck_core::isa;
use pck_core::math::{oct_encode, pack_rgba8, Aabb};
use pck_core::sample::{logical_point, sample_prim, select_logical};

/// Right triangle (0,0,0), (1,0,0), (0,1,0) split into two leaves at `s = 0.5`, plus a root and
/// one proxy surfel per node: the `2*M - 1 = 3` atoms of `M = 2`.
fn hand_atlas() -> Atlas {
    let n = oct_encode([0.0, 0.0, 1.0]);
    let col = [
        pack_rgba8([255, 0, 0, 255]),
        pack_rgba8([0, 255, 0, 255]),
        pack_rgba8([0, 0, 255, 255]),
    ];
    let tri = GpuPrim {
        p0: [0.0; 3],
        c0: col[0],
        e1: [1.0, 0.0, 0.0],
        c1: col[1],
        e2: [0.0, 1.0, 0.0],
        c2: col[2],
        n0: n,
        n1: n,
        n2: n,
        flags: 0,
    };
    // One sphere bounds the whole triangle; every node uses it, so containment is exact.
    let (center, radius) = ([0.5f32, 0.5, 0.0], 0.75f32);
    let mut prims = vec![tri];
    let mut atoms = Vec::new();
    for (i, (frag_start, frag_count)) in [(0u32, 1u32), (1, 1), (0, 2)].into_iter().enumerate() {
        atoms.push(GpuAtom {
            center,
            radius,
            frag_start,
            frag_count,
            proxy_prim: 1 + i as u32,
            cone: NONE,
        });
        prims.push(GpuPrim {
            p0: center,
            c0: pack_rgba8([128, 128, 128, 255]),
            e1: [radius, 0.0, 0.0],
            c1: 0,
            e2: [0.0, radius, 0.0],
            c2: 0,
            n0: n,
            n1: 0,
            n2: 0,
            flags: 0,
        });
    }
    let fragment = |s0, s1| GpuFragment {
        prim: 0,
        s0,
        s1,
        cdf_end: 1.0,
    };
    let bounds = Aabb::from_points([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    Atlas {
        prims,
        fragments: vec![fragment(0.0, 0.5), fragment(0.5, 1.0)],
        atoms,
        atoms_log2: 1,
        bounds,
        total_area: 0.5,
        content_hash: 0,
    }
}

fn main() {
    let atlas = hand_atlas();
    atlas.validate().expect("hand-built atlas must validate");
    let centroid = [1.0f32 / 3.0, 1.0 / 3.0, 0.0];

    // (1) One prim sample at the barycentric centroid: s = 4/9 gives sqrt(s) = 2/3, r2 = 1/2.
    let p = sample_prim(&atlas.prims[0], false, 4.0 / 9.0, 0.5);
    let err = (0..3)
        .map(|k| (p.pos[k] - centroid[k]).abs())
        .fold(0.0f32, f32::max);
    println!("centroid sample {:?}, max component error {err:e}", p.pos);
    assert!(err <= 1e-5, "centroid error {err}");

    // (2) 4096 logical points over both leaves: the mean converges to the centroid.
    let q = 11u32;
    let mut sum = [0.0f64; 3];
    for i in 0..4096u32 {
        let (leaf, j) = (i % 2, i / 2);
        let seed = point_seed(leaf, j, 0);
        let pt = logical_point(&atlas, leaf, j, q, &seed).expect("leaf in range");
        for (s, v) in sum.iter_mut().zip(pt.pos) {
            *s += f64::from(v);
        }
    }
    let mean = sum.map(|s| s / 4096.0);
    let mean_err = (0..3)
        .map(|k| (mean[k] - f64::from(centroid[k])).abs())
        .fold(0.0f64, f64::max);
    println!("mean of 4096 logical points {mean:?}, max error {mean_err:.5}");
    assert!(mean_err < 0.01, "mean error {mean_err}");

    // (3) Ordinals 0..256 at (level 0, q = 8) enumerate every local index exactly once.
    let js: HashSet<u32> = (0..256u32)
        .map(|k| {
            let (leaf_rel, j) = select_logical(k, 0, 8, 0x1234_5678);
            assert_eq!(leaf_rel, 0);
            j
        })
        .collect();
    println!(
        "select_logical(level 0, q 8): {} distinct j of 256",
        js.len()
    );
    assert_eq!(js.len(), 256);

    // (4) Workload R point program in the ISA: l = clamp(1.55 t - .55 w, 0, 1),
    // e = l^3 (l (6 l - 15) + 10), pos = mix(a.pos, b.pos, e); closed form in f64.
    let op = |name: &str| isa::op_by_name(name).expect("op exists in the ISA");
    let mut w = Vec::new();
    let c1 = |v: f32| [v.to_bits()];
    isa::encode(op("const1"), 20, &[], &c1(1.55), &mut w);
    isa::encode(op("mul"), 20, &[20, 12], &[], &mut w);
    isa::encode(op("const1"), 21, &[], &c1(0.55), &mut w);
    isa::encode(op("mul"), 21, &[21, 13], &[], &mut w);
    isa::encode(op("sub"), 20, &[20, 21], &[], &mut w);
    isa::encode(op("const1"), 21, &[], &c1(0.0), &mut w);
    isa::encode(op("const1"), 22, &[], &c1(1.0), &mut w);
    isa::encode(op("clamp"), 20, &[20, 21, 22], &[], &mut w);
    isa::encode(op("const1"), 23, &[], &c1(6.0), &mut w);
    isa::encode(op("mul"), 23, &[23, 20], &[], &mut w);
    isa::encode(op("const1"), 24, &[], &c1(15.0), &mut w);
    isa::encode(op("sub"), 23, &[23, 24], &[], &mut w);
    isa::encode(op("mul"), 23, &[23, 20], &[], &mut w);
    isa::encode(op("const1"), 24, &[], &c1(10.0), &mut w);
    isa::encode(op("add"), 23, &[23, 24], &[], &mut w);
    isa::encode(op("mul"), 24, &[20, 20], &[], &mut w);
    isa::encode(op("mul"), 24, &[24, 20], &[], &mut w);
    isa::encode(op("mul"), 23, &[24, 23], &[], &mut w);
    isa::encode(op("mix"), 0, &[0, 3, 23], &[], &mut w);
    isa::validate_program(&w).expect("program is valid");
    let (t, sw) = (0.5f64, 0.4f64);
    let l = (1.55 * t - 0.55 * sw).clamp(0.0, 1.0);
    let e = l * l * l * (l * (6.0 * l - 15.0) + 10.0);
    let (pa, pb) = ([1.5f32, -2.0, 0.25], [-0.5f32, 4.0, 3.0]);
    let mut regs = [[0.0f32; 4]; 32];
    regs[0] = [pa[0], pa[1], pa[2], 1.0];
    regs[3] = [pb[0], pb[1], pb[2], 1.0];
    regs[12] = [t as f32; 4];
    regs[13] = [sw as f32; 4];
    isa::exec(&w, &mut regs, &[]).expect("program runs");
    let r_err = (0..3)
        .map(|k| {
            let want = f64::from(pa[k]) + (f64::from(pb[k]) - f64::from(pa[k])) * e;
            (f64::from(regs[0][k]) - want).abs()
        })
        .fold(0.0f64, f64::max);
    println!(
        "R program: e = {e:.6}, pos {:?}, max error {r_err:e}",
        &regs[0][..3]
    );
    assert!(r_err <= 1e-5, "R program error {r_err}");

    // E2 vector: 2A + 1 on [-2, -.5, 0, 3] = [-3, 0, 1, 7].
    let mut v = Vec::new();
    isa::encode(op("const1"), 25, &[], &c1(2.0), &mut v);
    isa::encode(op("mul"), 26, &[27, 25], &[], &mut v);
    isa::encode(op("const1"), 25, &[], &c1(1.0), &mut v);
    isa::encode(op("add"), 26, &[26, 25], &[], &mut v);
    let mut regs = [[0.0f32; 4]; 32];
    regs[27] = [-2.0, -0.5, 0.0, 3.0];
    isa::exec(&v, &mut regs, &[]).expect("vector program runs");
    println!("E2 vector 2A+1 = {:?}", regs[26]);
    assert_eq!(regs[26], [-3.0, 0.0, 1.0, 7.0]);
    println!("reference_sampler: all checks passed");
}
