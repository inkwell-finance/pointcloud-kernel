//! Point-program compiler tests: the rubric R program, outputs, shape sharing, table-driven
//! builtins, swizzles and constructors, comparisons, params and the prelude.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f32::consts::PI;

use pck_core::isa::{self, ResultKind, OPS};
use pck_script::{compile, CompiledScript, Ty};

type Regs = [[f32; 4]; 32];

/// Entry registers following the point I/O contract, with distinctive values everywhere.
fn entry() -> Regs {
    let mut r = [[0.0f32; 4]; 32];
    r[0] = [1.5, -2.25, 3.0, 7.0];
    r[1] = [0.0, 0.0, 1.0, 5.0];
    r[2] = [0.2, 0.4, 0.6, 0.9];
    r[3] = [-4.0, 1.0, 2.5, 0.0];
    r[4] = [1.0, 0.0, 0.0, 0.0];
    r[5] = [0.9, 0.1, 0.3, 0.45];
    r[6] = [0.3, -0.5, 0.8, 0.25];
    r[7] = [0.5, 1.5, 0.3, 0.7];
    r
}

fn run_with(src: &str, mut regs: Regs) -> (CompiledScript, Regs) {
    let c = compile(src).unwrap_or_else(|e| panic!("compile failed: {e}\n{src}"));
    isa::exec(&c.point.code, &mut regs, &c.point.pool).unwrap();
    (c, regs)
}

fn run(src: &str) -> Regs {
    run_with(src, entry()).1
}

/// Entry registers where shape B equals shape A, so the built-in morph is the identity.
fn entry_same() -> Regs {
    let mut r = entry();
    r[3] = r[0];
    r[4] = r[1];
    r[5] = r[2];
    r
}

fn run_same(src: &str) -> Regs {
    run_with(src, entry_same()).1
}

fn close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= tol, "{a:?} vs {b:?}");
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

const R_PROGRAM: &str = "point {
  let l = clamp(1.55*t - 0.55*seed.w, 0, 1);
  let e = l*l*l*(l*(6*l-15)+10);
  pos = mix(a.pos, b.pos, e) + 0.1*seed.xyz*sin(PI*e);
  color = mix(a.color, b.color, e);
  normal = normalize(mix(a.normal, b.normal, e));
}";

/// The R program evaluated with plain f32 arithmetic in the same order.
fn r_reference(regs: &Regs) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let (t, sw) = (regs[7][0], regs[6][3]);
    let l = (1.55f32 * t - 0.55f32 * sw).clamp(0.0, 1.0);
    let e = l * l * l * (l * (6.0 * l - 15.0) + 10.0);
    let mix = |a: f32, b: f32| a * (1.0 - e) + b * e;
    let pos =
        std::array::from_fn(|k| mix(regs[0][k], regs[3][k]) + 0.1f32 * regs[6][k] * (PI * e).sin());
    let color = std::array::from_fn(|k| mix(regs[2][k], regs[5][k]));
    let m: [f32; 3] = std::array::from_fn(|k| mix(regs[1][k], regs[4][k]));
    let len = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt().max(1e-20);
    (pos, color, m.map(|x| x / len))
}

#[test]
fn r_program_endpoint_t0_is_bitwise_shape_a() {
    let mut regs = entry();
    regs[7][0] = 0.0;
    let (c, out) = run_with(R_PROGRAM, regs);
    assert!(c.point.uses_b);
    assert_eq!(bits(&out[0][..3]), bits(&regs[0][..3]));
    assert_eq!(bits(&out[2][..3]), bits(&regs[2][..3]));
    assert_eq!(out[0][3], 7.0);
    assert_eq!(out[2][3], 0.9);
}

#[test]
fn r_program_midpoint_matches_plain_arithmetic() {
    let regs = entry();
    let (c, out) = run_with(R_PROGRAM, regs);
    assert!(c.point.uses_b);
    let (pos, color, normal) = r_reference(&regs);
    close(&out[0][..3], &pos, 1e-6);
    close(&out[2][..3], &color, 1e-6);
    close(&out[1][..3], &normal, 1e-6);
    // Size keeps its entry value; unassigned alpha morphs toward b.alpha.
    assert_eq!(out[0][3], regs[0][3]);
    let want_alpha = regs[2][3] + (regs[5][3] - regs[2][3]) * regs[7][0];
    close(&out[2][3..], &[want_alpha], 1e-6);
    // Entry registers other than the outputs are never written.
    assert_eq!(out[3..16], regs[3..16]);
    // The point program is not the identity at this time.
    assert!(pos.iter().zip(&regs[0]).any(|(p, a)| (p - a).abs() > 1e-3));
}

#[test]
fn r_program_endpoint_t1_reaches_shape_b() {
    let mut regs = entry();
    regs[7][0] = 1.0;
    regs[6][3] = 0.0;
    let out = run_with(R_PROGRAM, regs).1;
    close(&out[0][..3], &regs[3][..3], 1e-6);
    close(&out[2][..3], &regs[5][..3], 1e-6);
}

#[test]
fn no_point_block_means_empty_program() {
    let c = compile("param x = 1; timeline { wait 1; }").unwrap();
    assert!(c.point.code.is_empty());
    assert!(c.point.pool.is_empty());
    assert!(!c.point.uses_b);
    assert_eq!(c.point.bound, 0.0);
    assert!(compile("").unwrap().timeline.is_empty());
}

#[test]
fn identity_assignment_leaves_entry_registers() {
    assert_eq!(run_same("point { pos = a.pos; }")[..16], entry_same()[..16]);
    let out = run_same(
        "point { pos = a.pos; normal = a.normal; color = a.color; alpha = a.alpha; size = size; }",
    );
    assert_eq!(out[..16], entry_same()[..16]);
}

#[test]
fn unassigned_outputs_keep_entry_values() {
    let regs = entry_same();
    let out = run_same("point { size = size * 2; }");
    assert_eq!(out[0][..3], regs[0][..3]);
    assert_eq!(out[0][3], 14.0);
    assert_eq!(out[1][..3], regs[1][..3]);
    assert_eq!(out[2], regs[2]);
    let out = run_same("point { alpha = 0.25; }");
    assert_eq!(out[2][..3], regs[2][..3]);
    assert_eq!(out[2][3], 0.25);
    assert_eq!(out[0], regs[0]);
}

#[test]
fn outputs_are_read_before_any_write() {
    let regs = entry();
    let out =
        run("point { pos = a.normal; normal = a.pos; color = vec3(a.alpha, b.alpha, size); }");
    assert_eq!(out[0][..3], regs[1][..3]);
    assert_eq!(out[0][3], regs[0][3]);
    assert_eq!(out[1][..3], regs[0][..3]);
    assert_eq!(out[2][..3], [0.9, 0.45, 7.0]);
    let want_alpha = regs[2][3] + (regs[5][3] - regs[2][3]) * regs[7][0];
    close(&out[2][3..], &[want_alpha], 1e-6);
}

#[test]
fn compound_assignment_reads_current_value() {
    let regs = entry();
    let out = run_same("point { pos *= 2; alpha += 0.1; size -= 1; }");
    close(&out[0][..3], &[3.0, -4.5, 6.0], 0.0);
    assert_eq!(out[0][3], 6.0);
    assert_eq!(out[2][3], 0.9f32 + 0.1f32);
    let out = run("point { pos = a.pos + 1; pos *= 2; pos += vec3(1, 1, 1); }");
    close(&out[0][..3], &[6.0, -1.5, 9.0], 0.0);
    assert_eq!(out[0][3], regs[0][3]);
}

#[test]
fn bound_and_uses_b() {
    let c = compile("point { pos = a.pos * 2; }").unwrap();
    assert!(
        c.point.uses_b,
        "the built-in morph of unset outputs reads b"
    );
    assert_eq!(c.point.bound, 0.5);
    let c = compile("point(bound = 0.25) { pos = a.pos * 2; }").unwrap();
    assert_eq!(c.point.bound, 0.25);
    let c = compile("point { alpha = 0.5; }").unwrap();
    assert_eq!(c.point.bound, 0.0);
    let c = compile("point { color = b.color; }").unwrap();
    assert!(c.point.uses_b);
}

fn literal_script(lit: &str, op: &str) -> String {
    format!("point {{ let k = {lit}; pos = a.pos {op} seed.xyz * k * sin(t); }}")
}

#[test]
fn literals_change_only_the_pool() {
    let a = compile(&literal_script("0.04", "+")).unwrap().point;
    let b = compile(&literal_script("0.06", "+")).unwrap().point;
    assert_eq!(a.code, b.code);
    assert_eq!(a.shape_hash, b.shape_hash);
    assert_ne!(a.pool, b.pool);
    assert!(a.pool.contains(&0.04f32.to_bits()));
    assert!(b.pool.contains(&0.06f32.to_bits()));
    let c = compile(&literal_script("0.04", "-")).unwrap().point;
    assert_ne!(a.shape_hash, c.shape_hash);
    assert_ne!(a.code, c.code);
}

/// Argument expressions of four vec4 operands, built from entry registers.
const ARGS: [&str; 4] = [
    "vec4(a.pos, a.alpha)",
    "vec4(b.pos, b.alpha)",
    "seed",
    "vec4(a.normal, b.alpha)",
];

#[test]
fn every_callable_op_matches_its_cpu_semantics() {
    let regs = entry();
    let cpu_args: [[f32; 4]; 4] = [
        [regs[0][0], regs[0][1], regs[0][2], regs[2][3]],
        [regs[3][0], regs[3][1], regs[3][2], regs[5][3]],
        regs[6],
        [regs[1][0], regs[1][1], regs[1][2], regs[5][3]],
    ];
    let mut checked = 0;
    for op in OPS.iter().filter(|o| o.result != ResultKind::None) {
        let n = usize::from(op.operands);
        assert!(n >= 1, "{} has no operands", op.name);
        let mut op_args = ARGS;
        let mut op_cpu_args = cpu_args;
        if op.name == "rotate" {
            op_args[2] = "a.alpha";
            op_cpu_args[2] = [regs[2][3]; 4];
        }
        let call = format!("{}({})", op.name, op_args[..n].join(", "));
        let (src, lanes) = match op.result {
            ResultKind::Broadcast | ResultKind::Vec4 => (
                format!("point {{ let r = {call}; pos = r.xyz; alpha = r.w; }}"),
                4,
            ),
            ResultKind::Vec3 => (format!("point {{ pos = {call}; }}"), 3),
            ResultKind::Scalar => (format!("point {{ alpha = {call}; }}"), 1),
            ResultKind::None => continue,
        };
        let (c, out) = run_with(&src, regs);
        isa::validate_program(&c.point.code).unwrap();
        let want = (op.cpu)(&op_cpu_args, &[]);
        let got = match lanes {
            4 => [out[0][0], out[0][1], out[0][2], out[2][3]],
            3 => [out[0][0], out[0][1], out[0][2], 0.0],
            _ => [out[2][3], 0.0, 0.0, 0.0],
        };
        assert_eq!(
            bits(&got[..lanes]),
            bits(&want[..lanes]),
            "{} {got:?} {want:?}",
            op.name
        );
        checked += 1;
    }
    assert!(checked >= 20, "only {checked} ops were callable");
}

#[test]
fn long_expressions_reuse_registers() {
    let terms: Vec<String> = (1..=60).map(|i| format!("{i}.5")).collect();
    let src = format!("point {{ alpha = t + {}; }}", terms.join(" + "));
    let out = run(&src);
    let want = (1..=60).fold(0.5f32, |acc, i| acc + (i as f32 + 0.5));
    assert!((out[2][3] - want).abs() < 1e-2);
}

#[test]
fn swizzles_and_constructors() {
    let regs = entry();
    let out = run("point { pos = vec3(a.pos.zy, 1).zyx; }");
    assert_eq!(out[0][..3], [1.0, regs[0][1], regs[0][2]]);
    assert_eq!(out[0][3], regs[0][3]);
    let out = run("point { normal = a.pos.y; }");
    assert_eq!(out[1], [regs[0][1]; 4]);
    let out = run("point { normal = vec3(2); color = a.color.bgr; }");
    assert_eq!(out[1][..3], [2.0; 3]);
    assert_eq!(out[2][..3], [0.6, 0.4, 0.2]);
    let out = run("point { pos = vec4(a.pos, 5).xyz + vec2(1, 2).xyx.zzz; }");
    close(&out[0][..3], &[2.5, -1.25, 4.0], 0.0);
    let out = run("point { alpha = vec4(vec2(1, 2), vec2(3, 4)).w + a.pos.rg.y + t.x; }");
    close(&out[2][3..], &[4.0 - 2.25 + 0.5], 0.0);
    let out = run("point { size = seed.xyzw.wzyx.x; }");
    assert_eq!(out[0][3], regs[6][3]);
}

#[test]
fn vec2_never_exposes_undefined_lanes() {
    let regs = entry();
    let out = run("point { alpha = dot(a.pos.xy, b.pos.xy); }");
    assert_eq!(out[2][3], regs[0][0] * regs[3][0] + regs[0][1] * regs[3][1]);
    let out = run("point { alpha = length(a.pos.xy); }");
    close(
        &out[2][3..],
        &[(regs[0][0].powi(2) + regs[0][1].powi(2)).sqrt()],
        1e-6,
    );
}

#[test]
fn comparisons_compile_to_the_isa() {
    let cases = [
        ("t < 0.7", 1.0),
        ("t < 0.5", 0.0),
        ("t > 0.7", 0.0),
        ("t > 0.2", 1.0),
        ("t >= 0.5", 1.0),
        ("t >= 0.6", 0.0),
        ("t <= 0.5", 1.0),
        ("t <= 0.4", 0.0),
        ("1 + 1 < 3", 1.0),
    ];
    for (expr, want) in cases {
        let out = run(&format!("point {{ alpha = {expr}; }}"));
        assert_eq!(out[2][3], want, "{expr}");
    }
    let out = run("point { pos = a.pos < b.pos; }");
    assert_eq!(out[0][..3], [0.0, 1.0, 0.0]);
    let out = run("point { pos = select(vec3(1), vec3(2), a.pos > 2); }");
    assert_eq!(out[0][..3], [2.0, 2.0, 1.0]);
}

#[test]
fn params_are_registers_by_declaration_order() {
    let mut regs = entry();
    regs[8] = [3.0; 4];
    regs[9] = [10.0, 20.0, 30.0, 0.0];
    let src = "param gain = 3; param off = vec3(1, 2, 3); point { pos = a.pos * gain + off; }";
    let (c, out) = run_with(src, regs);
    assert_eq!(c.params[0].ty, Ty::Scalar);
    assert_eq!(c.params[1].ty, Ty::Vec3);
    close(&out[0][..3], &[14.5, 13.25, 39.0], 0.0);
}

#[test]
fn prelude_functions() {
    let one = |expr: &str| run(&format!("point {{ alpha = {expr}; }}"))[2][3];
    assert_eq!(one("quintic(0.5)"), 0.5);
    assert_eq!(one("saturate(2)"), 1.0);
    assert_eq!(one("saturate(-3)"), 0.0);
    assert_eq!(one("smooth(0.5)"), 0.5);
    assert_eq!(one("remap(5, 0, 10, 100, 200)"), 150.0);
    assert!((one("pulse(0.5)") - 1.0).abs() < 1e-6);
    assert!((one("luma(vec3(1, 1, 1))") - 1.0).abs() < 1e-6);
    assert_eq!(one("length(vec3(3, 4, 0))"), 5.0);
    assert_eq!(one("dot(vec3(1, 2, 3), vec3(4, 5, 6))"), 32.0);
    assert_eq!(one("cross(vec3(1, 0, 0), vec3(0, 1, 0)).z"), 1.0);
    assert_eq!(one("normalize(vec3(0, 3, 4)).z"), 0.8);
    assert!(one("noise(a.pos)").abs() <= 1.0);
    let out = run("point { pos = rotate_y(vec3(1, 0, 0), PI / 2); }");
    close(&out[0][..3], &[0.0, 0.0, -1.0], 1e-6);
    let out = run("point { pos = rotate_z(vec3(1, 0, 0), PI / 2); }");
    close(&out[0][..3], &[0.0, 1.0, 0.0], 1e-6);
    let out = run("point { pos = rotate_x(vec3(0, 1, 0), PI / 2); }");
    close(&out[0][..3], &[0.0, 0.0, 1.0], 1e-6);
}

#[test]
fn user_functions_shadow_the_prelude_and_bind_arguments_once() {
    let out = run("fn quintic(x) = x;\npoint { alpha = quintic(0.25); }");
    assert_eq!(out[2][3], 0.25);
    let src = "fn twice(x) = x + x;\npoint { alpha = twice(noise(a.pos)); }";
    let (c, out) = run_with(src, entry());
    let noise = isa::op_by_name("noise3").unwrap();
    let mut count = 0;
    let mut pc = 0;
    while pc < c.point.code.len() {
        let (ins, next) = isa::decode(&c.point.code, pc).unwrap();
        count += usize::from(ins.op.code == noise.code);
        pc = next;
    }
    assert_eq!(count, 1, "argument evaluated more than once");
    let args = [entry()[0], [0.0; 4], [0.0; 4], [0.0; 4]];
    let n = (noise.cpu)(&args, &[])[0];
    assert_eq!(out[2][3], n + n);
    let out = run("fn mid(a, b) = (a + b) * 0.5;\npoint { pos = mid(a.pos, b.pos); }");
    close(&out[0][..3], &[-1.25, -0.625, 2.75], 0.0);
}

#[test]
fn unassigned_outputs_follow_the_builtin_morph() {
    let only_pos = "point { pos = a.pos + seed.xyz * 0.25; }";
    let full =
        "point { pos = a.pos + seed.xyz * 0.25; normal = normalize(mix(a.normal, b.normal, t)); \
                color = mix(a.color, b.color, t); alpha = mix(a.alpha, b.alpha, t); }";
    for t in [0.0f32, 0.5, 1.0] {
        let mut regs = entry();
        regs[7][0] = t;
        let got = run_with(only_pos, regs).1;
        let want = run_with(full, regs).1;
        close(&got[0], &want[0], 1e-6);
        close(&got[1][..3], &want[1][..3], 1e-6);
        close(&got[2], &want[2], 1e-6);
        // Independent check of the blend itself.
        let mix = |a: f32, b: f32| a + (b - a) * t;
        close(
            &got[2][..3],
            &[mix(0.2, 0.9), mix(0.4, 0.1), mix(0.6, 0.3)],
            1e-6,
        );
        assert!((got[2][3] - mix(0.9, 0.45)).abs() < 1e-6);
        let m = [mix(0.0, 1.0), 0.0, mix(1.0, 0.0)];
        let len = (m[0] * m[0] + m[2] * m[2]).sqrt();
        if len > 0.5 {
            close(&got[1][..3], &[m[0] / len, 0.0, m[2] / len], 1e-6);
        }
    }
    // An explicit normal is unaffected by the default.
    let mut regs = entry();
    regs[7][0] = 0.5;
    let out = run_with("point { normal = a.normal * 2; }", regs).1;
    assert_eq!(out[1][..3], [0.0, 0.0, 2.0]);
}

#[test]
fn assigning_color_morphs_unassigned_alpha() {
    let regs = entry();
    let out = run_with("point { pos = a.pos; color = b.color; }", regs).1;
    let mix = |a: f32, b: f32| a + (b - a) * 0.5;
    close(&out[2][3..], &[mix(regs[2][3], regs[5][3])], 1e-6);
    let out = run_with("point { pos = a.pos; alpha = 0.3; }", regs).1;
    close(
        &out[2][..3],
        &[mix(0.2, 0.9), mix(0.4, 0.1), mix(0.6, 0.3)],
        1e-6,
    );
    assert_eq!(out[2][3], 0.3);
}

#[test]
fn defaults_need_no_scratch_beyond_user_code() {
    let mut src = String::from("point {\n");
    for i in 0..16 {
        src.push_str(&format!("  let v{i} = seed * {i}.5;\n"));
    }
    src.push_str("  pos = a.pos;\n}");
    let regs = entry();
    let out = run_with(&src, regs).1;
    let h = std::f32::consts::FRAC_1_SQRT_2;
    close(&out[1][..3], &[h, 0.0, h], 1e-6);
    assert_eq!(out[1][3], regs[1][3]);
    assert_eq!(out[0], regs[0]);
}

#[test]
fn defaults_ignore_user_functions_and_params_of_the_same_names() {
    let plain = run_with("point { pos = a.pos; }", entry()).1;
    let shadow = "fn mix(a, b, c) = a * 0;\nfn normalize(v) = v * 9;\n\
                  fn select(a, b, c) = b * 7;\nfn vec4(a, b, c, d) = 1;\n\
                  param t = 3;\npoint { pos = a.pos; }";
    let (c, out) = run_with(shadow, entry());
    assert!(c.point.uses_b);
    assert_eq!(out[..16], plain[..16]);
}

/// The R block of the engine's workloads, with displacement 0.1 and no colour scale.
const WORKLOAD_R: &str = "point {\n  let l = clamp(1.55 * t - 0.55 * seed.w, 0, 1);\n  \
     let e = l * l * l * (l * (6 * l - 15) + 10);\n  \
     pos = mix(a.pos, b.pos, e) + 0.1 * seed.xyz * sin(PI * e);\n  \
     color = mix(a.color, b.color, e);\n  \
     normal = normalize(mix(a.normal, b.normal, e));\n}\n";

/// Private copy of the old epilogue lowering: each `xyz_w d, [a, b]` becomes three lane splats
/// and a `combine` (scratch registers: three the program never touches). Returns the program and its instruction count.
fn old_lowering(code: &[u32]) -> (Vec<u32>, usize) {
    let (swizzle, combine) = (
        isa::op_by_name("swizzle").unwrap(),
        isa::op_by_name("combine").unwrap(),
    );
    let mut used = [false; 32];
    let mut pc = 0;
    while pc < code.len() {
        let (ins, next) = isa::decode(code, pc).unwrap();
        used[usize::from(ins.dst)] = true;
        for r in ins.regs.iter().take(usize::from(ins.op.operands)) {
            used[usize::from(*r)] = true;
        }
        pc = next;
    }
    let free: Vec<u8> = (16u8..32).filter(|r| !used[usize::from(*r)]).collect();
    assert!(free.len() >= 3, "no free scratch registers: {free:?}");
    let s = [free[0], free[1], free[2]];
    let (mut out, mut count, mut pc) = (Vec::new(), 0, 0);
    while pc < code.len() {
        let (ins, next) = isa::decode(code, pc).unwrap();
        if ins.op.name == "xyz_w" {
            let (a, b) = (ins.regs[0], ins.regs[1]);
            isa::encode(swizzle, s[0], &[a], &[0b01_01_01_01], &mut out);
            isa::encode(swizzle, s[1], &[a], &[0b10_10_10_10], &mut out);
            isa::encode(swizzle, s[2], &[b], &[0b11_11_11_11], &mut out);
            isa::encode(combine, ins.dst, &[a, s[0], s[1], s[2]], &[], &mut out);
            count += 4;
        } else {
            out.extend_from_slice(&code[pc..next]);
            count += 1;
        }
        pc = next;
    }
    (out, count)
}

fn count_instructions(code: &[u32]) -> usize {
    let (mut n, mut pc) = (0, 0);
    while pc < code.len() {
        pc = isa::decode(code, pc).unwrap().1;
        n += 1;
    }
    n
}

#[test]
fn r_program_uses_xyz_w_and_matches_the_old_lowering_bitwise() {
    let c = compile(WORKLOAD_R).unwrap();
    let (old, old_count) = old_lowering(&c.point.code);
    let new_count = count_instructions(&c.point.code);
    assert!(
        new_count < old_count,
        "xyz_w lowering {new_count} instructions vs old splat+combine {old_count}"
    );
    let mut state = 0x9e37_79b9u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 8) as f32 / (1u32 << 24) as f32 * 4.0 - 2.0
    };
    for _ in 0..64 {
        let mut regs = [[0.0f32; 4]; 32];
        for r in regs.iter_mut().take(8) {
            *r = [next(), next(), next(), next()];
        }
        regs[7][0] = next().abs() / 2.0;
        regs[6][3] = next().abs() / 2.0;
        let (mut a, mut b) = (regs, regs);
        isa::exec(&c.point.code, &mut a, &c.point.pool).unwrap();
        isa::exec(&old, &mut b, &c.point.pool).unwrap();
        for (k, (x, y)) in a.iter().zip(&b).take(3).enumerate() {
            assert_eq!(bits(x), bits(y), "r{k}");
        }
    }
}
