//! The op table: one row per op defines CPU semantics, the WGSL expression and the script-level
//! result type.

use super::{ds, noise, trig};
use super::{OpInfo, ResultKind};

const RB: ResultKind = ResultKind::Broadcast;
const RS: ResultKind = ResultKind::Scalar;
const R3: ResultKind = ResultKind::Vec3;
const R4: ResultKind = ResultKind::Vec4;
const RN: ResultKind = ResultKind::None;

use super::opfn::{atan2_safe, dot3, flag, imm_u, kf, m1, m2, m3, safe, tanh_clamped, xyz, Regs};

const fn row(
    name: &'static str,
    code: u8,
    operands: u8,
    imm_words: u8,
    cpu: fn(&Regs, &[u32]) -> [f32; 4],
    wgsl: &'static str,
    result: ResultKind,
) -> OpInfo {
    OpInfo {
        name,
        code,
        operands,
        imm_words,
        cpu,
        wgsl,
        result,
        pool_imms: false,
    }
}

/// A row whose `imm_words` immediates are constant-pool slot indices (one register operand).
const fn row_k(
    name: &'static str,
    code: u8,
    imm_words: u8,
    cpu: fn(&Regs, &[u32]) -> [f32; 4],
    wgsl: &'static str,
) -> OpInfo {
    OpInfo {
        name,
        code,
        operands: 1,
        imm_words,
        cpu,
        wgsl,
        result: RN,
        pool_imms: true,
    }
}

/// Every op of the ISA, indexed by opcode.
pub static OPS: &[OpInfo] = &[
    row("halt", 0, 0, 0, |_, _| [0.0; 4], "vec4<f32>(0.0)", RN),
    row(
        "const4",
        1,
        0,
        4,
        |_, i| [0, 1, 2, 3].map(|k| f32::from_bits(imm_u(i, k))),
        "vec4<f32>(I0, I1, I2, I3)",
        RN,
    ),
    row("const1", 2, 0, 1, |_, i| [f32::from_bits(imm_u(i, 0)); 4], "vec4<f32>(I0)", RN),
    row("mov", 3, 1, 0, |a, _| a[0], "A", RN),
    row("add", 4, 2, 0, |a, _| m2(&a[0], &a[1], |x, y| x + y), "A + B", RB),
    row("sub", 5, 2, 0, |a, _| m2(&a[0], &a[1], |x, y| x - y), "A - B", RB),
    row("mul", 6, 2, 0, |a, _| m2(&a[0], &a[1], |x, y| x * y), "A * B", RB),
    row("div", 7, 2, 0, |a, _| m2(&a[0], &a[1], |x, y| x / safe(y)), "A / pck_safe(B)", RB),
    row("min", 8, 2, 0, |a, _| m2(&a[0], &a[1], f32::min), "min(A, B)", RB),
    row("max", 9, 2, 0, |a, _| m2(&a[0], &a[1], f32::max), "max(A, B)", RB),
    row("neg", 10, 1, 0, |a, _| m1(&a[0], |x| -x), "-A", RB),
    row("abs", 11, 1, 0, |a, _| m1(&a[0], f32::abs), "abs(A)", RB),
    row("floor", 12, 1, 0, |a, _| m1(&a[0], f32::floor), "floor(A)", RB),
    row("fract", 13, 1, 0, |a, _| m1(&a[0], |x| x - x.floor()), "A - floor(A)", RB),
    row(
        "sqrt",
        14,
        1,
        0,
        |a, _| m1(&a[0], |x| x.max(0.0).sqrt()),
        "sqrt(max(A, vec4<f32>(0.0)))",
        RB,
    ),
    row("sin", 15, 1, 0, |a, _| m1(&a[0], |x| trig::sincos(x).0), "pck_sin4(A)", RB),
    row("cos", 16, 1, 0, |a, _| m1(&a[0], |x| trig::sincos(x).1), "pck_cos4(A)", RB),
    row(
        "exp",
        17,
        1,
        0,
        |a, _| m1(&a[0], |x| x.min(80.0).exp()),
        "exp(min(A, vec4<f32>(80.0)))",
        RB,
    ),
    row(
        "log",
        18,
        1,
        0,
        |a, _| m1(&a[0], |x| x.max(1e-30).ln()),
        "log(max(A, vec4<f32>(1e-30)))",
        RB,
    ),
    row(
        "pow",
        19,
        2,
        0,
        |a, _| m2(&a[0], &a[1], |x, y| x.abs().max(1e-30).powf(y)),
        "pow(max(abs(A), vec4<f32>(1e-30)), B)",
        RB,
    ),
    row(
        "mix",
        20,
        3,
        0,
        |a, _| {
            m3(&a[0], &a[1], &a[2], |x, y, z| {
                if z == 1.0 {
                    y
                } else {
                    x + (y - x) * z
                }
            })
        },
        "select(A + (B - A) * C, B, C == vec4<f32>(1.0))",
        RB,
    ),
    row(
        "clamp",
        21,
        3,
        0,
        |a, _| m3(&a[0], &a[1], &a[2], |x, y, z| x.max(y).min(z)),
        "min(max(A, B), C)",
        RB,
    ),
    row(
        "smoothstep",
        22,
        3,
        0,
        |a, _| {
            m3(&a[0], &a[1], &a[2], |e0, e1, x| {
                let t = ((x - e0) / safe(e1 - e0)).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            })
        },
        "min(max((C - A) / pck_safe(B - A), vec4<f32>(0.0)), vec4<f32>(1.0)) \
         * min(max((C - A) / pck_safe(B - A), vec4<f32>(0.0)), vec4<f32>(1.0)) \
         * (vec4<f32>(3.0) - 2.0 * min(max((C - A) / pck_safe(B - A), vec4<f32>(0.0)), vec4<f32>(1.0)))",
        RB,
    ),
    row(
        "step",
        23,
        2,
        0,
        |a, _| m2(&a[0], &a[1], |x, y| flag(y >= x)),
        "select(vec4<f32>(0.0), vec4<f32>(1.0), B >= A)",
        RB,
    ),
    row(
        "select",
        24,
        3,
        0,
        |a, _| m3(&a[0], &a[1], &a[2], |x, y, z| if z > 0.5 { x } else { y }),
        "select(B, A, C > vec4<f32>(0.5))",
        RB,
    ),
    row(
        "dot3",
        25,
        2,
        0,
        |a, _| [ds::dot3_c(xyz(&a[0]), xyz(&a[1])); 4],
        "vec4<f32>(pck_dot2(A.xyz, B.xyz))",
        RS,
    ),
    row(
        "cross3",
        26,
        2,
        0,
        |a, _| {
            let c = trig::cross(xyz(&a[0]), xyz(&a[1]));
            [c[0], c[1], c[2], 0.0]
        },
        "vec4<f32>(pck_cross(A.xyz, B.xyz), 0.0)",
        R3,
    ),
    row(
        "length3",
        27,
        1,
        0,
        |a, _| [dot3(&a[0], &a[0]).sqrt(); 4],
        "vec4<f32>(length(A.xyz))",
        RS,
    ),
    row(
        "normalize3",
        28,
        1,
        0,
        |a, _| {
            let l = dot3(&a[0], &a[0]).sqrt().max(1e-20);
            [a[0][0] / l, a[0][1] / l, a[0][2] / l, 0.0]
        },
        "vec4<f32>(A.xyz / max(length(A.xyz), 1e-20), 0.0)",
        R3,
    ),
    row(
        "swizzle",
        29,
        1,
        1,
        |a, i| {
            let u = imm_u(i, 0);
            let pick = |k: u32| a[0][((u >> (2 * k)) & 3) as usize];
            [pick(0), pick(1), pick(2), pick(3)]
        },
        "vec4<f32>(A[(U0 >> 0u) & 3u], A[(U0 >> 2u) & 3u], A[(U0 >> 4u) & 3u], A[(U0 >> 6u) & 3u])",
        RN,
    ),
    row(
        "combine",
        30,
        4,
        0,
        |a, _| [a[0][0], a[1][0], a[2][0], a[3][0]],
        "vec4<f32>(A.x, B.x, C.x, D.x)",
        RN,
    ),
    row(
        "lt",
        31,
        2,
        0,
        |a, _| m2(&a[0], &a[1], |x, y| flag(x < y)),
        "select(vec4<f32>(0.0), vec4<f32>(1.0), A < B)",
        RB,
    ),
    row(
        "mod",
        32,
        2,
        0,
        |a, _| m2(&a[0], &a[1], trig::fmod),
        "pck_mod(A, B)",
        RB,
    ),
    row(
        "atan2",
        33,
        2,
        0,
        |a, _| m2(&a[0], &a[1], atan2_safe),
        "pck_atan2(A, B)",
        RB,
    ),
    row(
        "sign",
        34,
        1,
        0,
        |a, _| {
            m1(&a[0], |x| {
                if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            })
        },
        "sign(A)",
        RB,
    ),
    row(
        "noise3",
        35,
        1,
        0,
        |a, _| [noise::value_noise(xyz(&a[0])); 4],
        "vec4<f32>(pck_value_noise(A.xyz))",
        RS,
    ),
    row(
        "curl3",
        36,
        1,
        0,
        |a, _| {
            let c = noise::curl(xyz(&a[0]));
            [c[0], c[1], c[2], 0.0]
        },
        "vec4<f32>(pck_curl(A.xyz), 0.0)",
        R3,
    ),
    row(
        "rotate",
        37,
        3,
        0,
        |a, _| {
            let r = noise::rotate(xyz(&a[0]), xyz(&a[1]), a[2][0]);
            [r[0], r[1], r[2], a[0][3]]
        },
        "vec4<f32>(pck_rotate(A.xyz, B.xyz, C.x), A.w)",
        R3,
    ),
    row("hash4", 38, 1, 0, |a, _| noise::hash4(xyz(&a[0])), "pck_hash4(A.xyz)", R4),
    row("ceil", 39, 1, 0, |a, _| m1(&a[0], f32::ceil), "ceil(A)", RB),
    row("round", 40, 1, 0, |a, _| m1(&a[0], f32::round_ties_even), "round(A)", RB),
    row(
        "tanh",
        41,
        1,
        0,
        |a, _| m1(&a[0], tanh_clamped),
        "tanh(clamp(A, vec4<f32>(-20.0), vec4<f32>(20.0)))",
        RB,
    ),
    // Built-in like halt: the interpreters read the executing object's constant pool; `cpu` and
    // `wgsl` are unused.
    row("ldc", 42, 0, 1, |_, _| [0.0; 4], "vec4<f32>(0.0)", RN),
    row("xyz_w", 43, 2, 0, |a, _| [a[0][0], a[0][1], a[0][2], a[1][3]], "vec4<f32>(A.xyz, B.w)", RN),
    // Scalar-constant forms: the immediate is a constant-pool slot of the executing object and the
    // slot's x word is used as a splat, so each equals `ldc` of that slot followed by the plain op.
    row_k("mulk", 44, 1, |a, i| a[0].map(|x| x * kf(i, 0)), "A * vec4<f32>(I0)"),
    row_k("addk", 45, 1, |a, i| a[0].map(|x| x + kf(i, 0)), "A + vec4<f32>(I0)"),
    row_k("subk", 46, 1, |a, i| a[0].map(|x| x - kf(i, 0)), "A - vec4<f32>(I0)"),
    row_k("rsubk", 47, 1, |a, i| a[0].map(|x| kf(i, 0) - x), "vec4<f32>(I0) - A"),
    row_k(
        "clampk",
        48,
        2,
        |a, i| a[0].map(|x| x.max(kf(i, 0)).min(kf(i, 1))),
        "min(max(A, vec4<f32>(I0)), vec4<f32>(I1))",
    ),
];

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    fn run(name: &str, args: [[f32; 4]; 4], imm: &[u32]) -> [f32; 4] {
        let op = OPS.iter().find(|o| o.name == name).unwrap();
        (op.cpu)(&args, imm)
    }

    fn s(x: f32) -> [f32; 4] {
        [x; 4]
    }

    const Z: [f32; 4] = [0.0; 4];

    fn close(a: [f32; 4], b: [f32; 4], tol: f32) {
        for k in 0..4 {
            assert!((a[k] - b[k]).abs() <= tol, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn arithmetic() {
        let a = [1.0, 2.0, 3.0, 4.0];
        let b = [10.0, 20.0, 30.0, 40.0];
        assert_eq!(run("add", [a, b, Z, Z], &[]), [11.0, 22.0, 33.0, 44.0]);
        assert_eq!(run("sub", [a, b, Z, Z], &[]), [-9.0, -18.0, -27.0, -36.0]);
        assert_eq!(run("mul", [a, b, Z, Z], &[]), [10.0, 40.0, 90.0, 160.0]);
        assert_eq!(run("div", [b, a, Z, Z], &[]), [10.0; 4]);
    }

    #[test]
    fn div_by_zero_is_finite() {
        let r = run("div", [s(1.0), Z, Z, Z], &[]);
        assert!(r.iter().all(|x| x.is_finite() && *x > 1e19));
    }

    #[test]
    fn guarded_math() {
        assert_eq!(run("sqrt", [s(-1.0), Z, Z, Z], &[]), Z);
        assert_eq!(run("sqrt", [s(9.0), Z, Z, Z], &[]), s(3.0));
        assert!(run("exp", [s(1000.0), Z, Z, Z], &[])
            .iter()
            .all(|x| x.is_finite()));
        assert!(run("log", [Z, Z, Z, Z], &[]).iter().all(|x| x.is_finite()));
        assert_eq!(run("pow", [s(-2.0), s(3.0), Z, Z], &[]), s(8.0));
    }

    #[test]
    fn mix_clamp_smoothstep_step_select() {
        assert_eq!(run("mix", [s(1.0), s(3.0), s(0.25), Z], &[]), s(1.5));
        let a = [0.1, -3.7, 1e7, 1e-7];
        let b = [1e7, 0.3, -0.1, 5.0];
        let bits = |v: [f32; 4]| v.map(f32::to_bits);
        assert_eq!(bits(run("mix", [a, b, Z, Z], &[])), bits(a));
        assert_eq!(bits(run("mix", [a, b, s(1.0), Z], &[])), bits(b));
        let c = run("clamp", [[-1.0, 0.5, 2.0, 1.0], s(0.0), s(1.0), Z], &[]);
        assert_eq!(c, [0.0, 0.5, 1.0, 1.0]);
        assert_eq!(run("smoothstep", [s(0.0), s(1.0), s(0.5), Z], &[]), s(0.5));
        assert_eq!(
            run(
                "smoothstep",
                [s(0.0), s(1.0), [-1.0, 0.0, 1.0, 2.0], Z],
                &[]
            ),
            [0.0, 0.0, 1.0, 1.0]
        );
        let st = run("step", [s(1.0), [0.5, 1.0, 1.5, 2.0], Z, Z], &[]);
        assert_eq!(st, [0.0, 1.0, 1.0, 1.0]);
        let sel = run("select", [s(7.0), s(9.0), [1.0, 0.0, 0.5, 0.6], Z], &[]);
        assert_eq!(sel, [7.0, 9.0, 9.0, 7.0]);
    }

    #[test]
    fn vector_ops() {
        let d = run(
            "dot3",
            [[1.0, 2.0, 3.0, 9.0], [4.0, 5.0, 6.0, 9.0], Z, Z],
            &[],
        );
        assert_eq!(d, s(32.0));
        let x = [1.0, 0.0, 0.0, 0.0];
        let y = [0.0, 1.0, 0.0, 0.0];
        assert_eq!(run("cross3", [x, y, Z, Z], &[]), [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(run("length3", [[3.0, 4.0, 0.0, 7.0], Z, Z, Z], &[]), s(5.0));
        let n = run("normalize3", [Z, Z, Z, Z], &[]);
        assert!(n.iter().all(|v| v.is_finite()));
        assert_eq!(
            run("normalize3", [[0.0, 3.0, 4.0, 1.0], Z, Z, Z], &[]),
            [0.0, 0.6, 0.8, 0.0]
        );
    }

    #[test]
    fn swizzle_combine_lt_mod_atan2() {
        let a = [1.0, 2.0, 3.0, 4.0];
        // .zyxw: lanes 2,1,0,3 -> mask 2 | 1<<2 | 0<<4 | 3<<6 = 0b11_00_01_10
        assert_eq!(
            run("swizzle", [a, Z, Z, Z], &[0b1100_0110]),
            [3.0, 2.0, 1.0, 4.0]
        );
        let c = run("combine", [s(1.0), s(2.0), s(3.0), s(4.0)], &[]);
        assert_eq!(c, [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(
            run("lt", [[1.0, 2.0, 3.0, 4.0], s(2.5), Z, Z], &[]),
            [1.0, 1.0, 0.0, 0.0]
        );
        assert_eq!(run("mod", [s(5.5), s(2.0), Z, Z], &[]), s(1.5));
        assert_eq!(run("mod", [s(-1.0), s(3.0), Z, Z], &[]), s(2.0));
        close(
            run("atan2", [s(1.0), s(1.0), Z, Z], &[]),
            s(std::f32::consts::FRAC_PI_4),
            1e-7,
        );
    }

    #[test]
    fn rounding_and_sign() {
        let r = run("round", [[2.5, 3.5, -2.5, 2.4], Z, Z, Z], &[]);
        assert_eq!(r, [2.0, 4.0, -2.0, 2.0]);
        assert_eq!(
            run("ceil", [[0.1, -0.1, 2.0, 3.5], Z, Z, Z], &[]),
            [1.0, 0.0, 2.0, 4.0]
        );
        assert_eq!(
            run("floor", [[0.9, -0.1, 2.0, 3.5], Z, Z, Z], &[]),
            [0.0, -1.0, 2.0, 3.0]
        );
        assert_eq!(
            run("sign", [[-3.0, 0.0, 2.0, -0.5], Z, Z, Z], &[]),
            [-1.0, 0.0, 1.0, -1.0]
        );
        assert_eq!(
            run("fract", [[1.25, -0.25, 3.0, 0.5], Z, Z, Z], &[]),
            [0.25, 0.75, 0.0, 0.5]
        );
    }

    #[test]
    fn rotate_quarter_turn() {
        let r = run(
            "rotate",
            [
                [1.0, 0.0, 0.0, 5.0],
                [0.0, 2.0, 0.0, 0.0],
                s(std::f32::consts::FRAC_PI_2),
                Z,
            ],
            &[],
        );
        close(r, [0.0, 0.0, -1.0, 5.0], 1e-6);
    }

    #[test]
    fn hash4_in_unit_interval() {
        for k in 0..200 {
            let v = k as f32 * 0.37 - 20.0;
            let h = run("hash4", [[v, v * 2.0, -v, 0.0], Z, Z, Z], &[]);
            assert!(h.iter().all(|x| (0.0..1.0).contains(x)), "{h:?}");
        }
        let a = run("hash4", [[1.0, 2.0, 3.0, 0.0], Z, Z, Z], &[]);
        let b = run("hash4", [[1.0, 2.0, 4.0, 0.0], Z, Z, Z], &[]);
        assert_ne!(a, b);
    }

    fn pt(k: u32) -> [f32; 3] {
        let h = crate::hash::pcg3d([k, 7, 99]);
        h.map(|x| crate::hash::unit_f32(x) * 20.0 - 10.0)
    }

    #[test]
    fn noise3_range_and_lattice() {
        for k in 0..500 {
            let n = run(
                "noise3",
                [[pt(k)[0], pt(k)[1], pt(k)[2], 0.0], Z, Z, Z],
                &[],
            );
            assert!(n[0] >= -1.0 && n[0] <= 1.0 && n[0] == n[3]);
        }
        for c in [[0i32, 0, 0], [-3, 2, 5], [7, -9, -1]] {
            let p = [c[0] as f32, c[1] as f32, c[2] as f32, 0.0];
            let want = noise::lattice([c[0] as u32, c[1] as u32, c[2] as u32]);
            assert_eq!(run("noise3", [p, Z, Z, Z], &[])[0], want);
        }
    }

    #[test]
    fn curl3_is_divergence_free() {
        let h = 0.01;
        for k in 0..50 {
            let p = pt(k);
            let mut div = 0.0;
            for axis in 0..3 {
                let (mut hi, mut lo) = (p, p);
                hi[axis] += h;
                lo[axis] -= h;
                div += (noise::curl(hi)[axis] - noise::curl(lo)[axis]) / (2.0 * h);
            }
            assert!(div.abs() < 0.05, "divergence {div} at {p:?}");
        }
        let c = run("curl3", [[1.3, 2.7, -0.4, 0.0], Z, Z, Z], &[]);
        assert_eq!(c[3], 0.0);
        assert!(c.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn noise_grad_matches_finite_difference_of_noise() {
        // Independent check of the analytic gradient: central difference of the value noise in f32
        // with a coarse step; agreement to 0.05 (finite-difference truncation and rounding).
        let h = 0.05f32;
        for k in 0..100 {
            let p = pt(k);
            let g = noise::noise_grad(p);
            for axis in 0..3 {
                let (mut hi, mut lo) = (p, p);
                hi[axis] += h;
                lo[axis] -= h;
                let fd = (noise::value_noise(hi) - noise::value_noise(lo)) / (2.0 * h);
                assert!(
                    (g[axis] - fd).abs() < 0.05,
                    "axis {axis} at {p:?}: {} vs {fd}",
                    g[axis]
                );
            }
        }
    }

    #[test]
    fn constants() {
        let imm = [
            1.0f32.to_bits(),
            2.0f32.to_bits(),
            3.0f32.to_bits(),
            4.0f32.to_bits(),
        ];
        assert_eq!(run("const4", [Z; 4], &imm), [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(run("const1", [Z; 4], &imm), s(1.0));
        assert_eq!(run("tanh", [s(0.0), Z, Z, Z], &[]), Z);
        assert_eq!(
            run("neg", [[1.0, -2.0, 0.0, 3.0], Z, Z, Z], &[]),
            [-1.0, 2.0, -0.0, -3.0]
        );
    }
}
