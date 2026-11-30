//! Tests for the typed SSA optimizer, liveness register allocator, frequency ordering,
//! bit-exact algebraic/strength reductions, and `Runtime::timeline_params_eq`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::isa::{self, Instr};
use pck_script::runtime::{ObjectId, Runtime, SpawnOptions};
use pck_script::{compile, CompiledScript};

type Regs = [[f32; 4]; 32];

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

fn decode_all(code: &[u32]) -> Vec<Instr> {
    let mut out = Vec::new();
    let mut pc = 0;
    while pc < code.len() {
        let (ins, next) = isa::decode(code, pc).unwrap();
        out.push(ins);
        pc = next;
    }
    out
}

fn run(src: &str, mut regs: Regs) -> (CompiledScript, Regs) {
    let c = compile(src).unwrap_or_else(|e| panic!("compile failed: {e}\n{src}"));
    isa::validate_program(&c.point.code).unwrap();
    isa::exec(&c.point.code, &mut regs, &c.point.pool).unwrap();
    (c, regs)
}

#[test]
fn constant_folding_collapses_vec3_to_single_ldc_and_folds_arithmetic() {
    let src = "point {
        pos = a.pos;
        normal = a.normal;
        color = vec3(0.2, 0.4, 0.6);
        alpha = (2.0 + 3.0 * 4.0) * 0.5 - 1.0;
    }";
    let (c, out) = run(src, entry());
    let instrs = decode_all(&c.point.code);
    let op_names: Vec<&str> = instrs.iter().map(|i| i.op.name).collect();
    assert!(
        !op_names.contains(&"combine"),
        "vec3 const not folded: {op_names:?}"
    );
    assert!(
        !op_names.contains(&"add"),
        "const add not folded: {op_names:?}"
    );
    assert!(
        !op_names.contains(&"mul"),
        "const mul not folded: {op_names:?}"
    );
    assert!(
        !op_names.contains(&"sub"),
        "const sub not folded: {op_names:?}"
    );
    assert_eq!(
        op_names.iter().filter(|&&n| n == "ldc").count(),
        2,
        "expected one ldc for vec3 color and one for scalar alpha: {op_names:?}"
    );
    assert_eq!(out[2][..3], [0.2, 0.4, 0.6]);
    assert_eq!(out[2][3], 6.0);
}

#[test]
fn gvn_cse_deduplicates_shared_expressions_and_default_morph_t() {
    let dup = "point {
        let a1 = sin(time) + mod(time, 8.0);
        let a2 = mod(time, 8.0) + sin(time);
        pos = a.pos + vec3(a1, a2, t);
    }";
    let single = "point {
        let a1 = sin(time) + mod(time, 8.0);
        pos = a.pos + vec3(a1, a1, t);
    }";
    let (cd, out_d) = run(dup, entry());
    let (cs, out_s) = run(single, entry());
    let id = decode_all(&cd.point.code);
    let is = decode_all(&cs.point.code);
    assert_eq!(
        id.len(),
        is.len(),
        "GVN must match single-eval instruction count"
    );
    assert_eq!(id.iter().filter(|i| i.op.name == "sin").count(), 1);
    assert_eq!(id.iter().filter(|i| i.op.name == "mod").count(), 1);
    // `t` (`swizzle r7, 0`) is shared between user `pos` and built-in default morphs.
    let t_splats = id
        .iter()
        .filter(|i| i.op.name == "swizzle" && i.regs[0] == 7 && i.imm[0] == 0)
        .count();
    assert_eq!(
        t_splats, 1,
        "t should be splatted once across user + defaults"
    );
    for k in 0..3 {
        assert_eq!(out_d[k].map(f32::to_bits), out_s[k].map(f32::to_bits));
    }
}

#[test]
fn dce_removes_unused_lets_while_preserving_reads_time() {
    let base = "point { pos = a.pos; normal = a.normal; color = a.color; alpha = a.alpha; }";
    let with_dead = "point {
        let unused_t = sin(time) * cos(time);
        let unused_n = noise(a.pos * 3.0) + length(b.pos);
        pos = a.pos;
        normal = a.normal;
        color = a.color;
        alpha = a.alpha;
    }";
    let cb = compile(base).unwrap().point;
    let cd = compile(with_dead).unwrap().point;
    assert_eq!(
        cb.code, cd.code,
        "dead lets must emit zero extra instructions"
    );
    assert!(!cb.reads_time);
    assert!(
        cd.reads_time,
        "reads_time must still be true when time was read in a dead let"
    );
    assert!(
        cd.uses_b,
        "uses_b must still be true when b.* was read in a dead let"
    );
}

#[test]
fn strength_reduction_and_algebraic_rewrites_are_bit_exact() {
    let src = "point {
        pos = a.pos / 8.0;
        normal = -(-a.normal);
        color = vec3(abs(-a.color.x), abs(abs(a.color.y)), mix(a.color.z, b.color.z, 1.0));
        alpha = select(a.alpha, b.alpha, 1.0) + select(a.alpha, b.alpha, 0.0) - b.alpha;
    }";
    let (c, out) = run(src, entry());
    let instrs = decode_all(&c.point.code);
    let names: Vec<&str> = instrs.iter().map(|i| i.op.name).collect();
    assert!(
        !names.contains(&"div"),
        "x / 8.0 must strength-reduce away div: {names:?}"
    );
    assert!(
        names.contains(&"mulk"),
        "x / 8.0 must fold to mulk: {names:?}"
    );
    assert!(c.point.pool.contains(&0.125f32.to_bits()));
    assert!(
        !names.contains(&"neg"),
        "neg(neg) and abs(neg) must eliminate neg: {names:?}"
    );
    assert!(
        !names.contains(&"mix"),
        "mix(..., 1.0) must fold to b: {names:?}"
    );
    assert!(
        !names.contains(&"select"),
        "const select must fold: {names:?}"
    );

    let e = entry();
    assert_eq!(
        [out[0][0], out[0][1], out[0][2]].map(f32::to_bits),
        [e[0][0] / 8.0, e[0][1] / 8.0, e[0][2] / 8.0].map(f32::to_bits)
    );
    assert_eq!(out[1].map(f32::to_bits), e[1].map(f32::to_bits));
    assert_eq!(out[2][0].to_bits(), e[2][0].abs().to_bits());
    assert_eq!(out[2][1].to_bits(), e[2][1].abs().to_bits());
    assert_eq!(out[2][2].to_bits(), e[5][2].to_bits());
    assert_eq!(out[2][3].to_bits(), (e[2][3] + e[5][3] - e[5][3]).to_bits());

    // `pow(x, 2.0)` avoids `pow` op and matches `x.abs().max(1e-30).powf(2.0)` bit-for-bit.
    let pow_c = compile(
        "point { alpha = pow(a.pos.x, 2.0); pos = a.pos; normal = a.normal; color = a.color; }",
    )
    .unwrap();
    let pow_ops: Vec<&str> = decode_all(&pow_c.point.code)
        .iter()
        .map(|i| i.op.name)
        .collect();
    assert!(
        !pow_ops.contains(&"pow"),
        "pow(x, 2.0) should strength-reduce: {pow_ops:?}"
    );
    for x in [-3.75f32, -1e-20, -0.0, 0.0, 1e-35, 0.5, 1.3, 42.25, 1e20] {
        let mut r = entry();
        r[0][0] = x;
        isa::exec(&pow_c.point.code, &mut r, &pow_c.point.pool).unwrap();
        let want = x.abs().max(1e-30).powf(2.0);
        assert_eq!(
            r[2][3].to_bits(),
            want.to_bits(),
            "pow(x, 2) mismatch for x={x}"
        );
    }
}

#[test]
fn liveness_regalloc_handles_40_sequential_lets_shadowing_and_remat() {
    // 40 sequential lets with <= 2 live at once.
    let mut seq = String::from("point {\n  let v0 = a.pos.x + 1.0;\n");
    for i in 1..40 {
        seq.push_str(&format!("  let v{i} = v{} + {i}.25;\n", i - 1));
    }
    seq.push_str("  alpha = v39;\n  pos = a.pos;\n  normal = a.normal;\n  color = a.color;\n}");
    let (_, out) = run(&seq, entry());
    let mut want = entry()[0][0] + 1.0;
    for i in 1..40 {
        want += i as f32 + 0.25;
    }
    assert_eq!(out[2][3].to_bits(), want.to_bits());

    // Shadowed `let x = ...;` repeated 50 times costs zero leaked registers.
    let mut shad = String::from("point {\n  let x = a.pos.x;\n");
    for i in 1..=50 {
        shad.push_str(&format!("  let x = x * 1.01 + {i}.0;\n"));
    }
    shad.push_str("  alpha = x;\n  pos = a.pos;\n  normal = a.normal;\n  color = a.color;\n}");
    let (_, out_s) = run(&shad, entry());
    let mut want_s = entry()[0][0];
    for i in 1..=50 {
        want_s = want_s * 1.01 + i as f32;
    }
    assert_eq!(out_s[2][3].to_bits(), want_s.to_bits());

    // Rematerialization: 14 non-remat live values + 4 entry swizzles/vec4 constants live across.
    let mut remat = String::from(
        "point {\n  let c0 = vec3(0.1, 0.2, 0.3);\n  let c1 = vec3(0.4, 0.5, 0.6);\n  \
         let sw0 = seed.zyx;\n  let sw1 = seed.yxz;\n",
    );
    for i in 0..14 {
        remat.push_str(&format!("  let n{i} = noise(a.pos + {i}.5);\n"));
    }
    let sum = (0..14)
        .map(|i| format!("n{i}"))
        .collect::<Vec<_>>()
        .join(" + ");
    remat.push_str(&format!(
        "  let s = sin({sum});\n  pos = a.pos + c0 + c1 + sw0 + sw1 + s;\n  \
         normal = a.normal;\n  color = a.color;\n  alpha = a.alpha;\n}}"
    ));
    let (_, out_r) = run(&remat, entry());
    assert!(out_r[0].iter().all(|v| v.is_finite()));
}

#[test]
fn frequency_ordering_schedules_object_frame_before_leaf_before_sample() {
    // Deliberately write Sample before Leaf before ObjectFrame in source order.
    let src = "param gain = 2.0;
    point {
        let s_op = noise(a.pos);
        let l_op = cos(u_atom);
        let o_op = sin(time * gain);
        pos = a.pos + vec3(s_op, l_op, o_op);
        normal = a.normal;
        color = a.color;
        alpha = a.alpha;
    }";
    let (c, out) = run(src, entry());
    let instrs = decode_all(&c.point.code);
    let pos_sin = instrs.iter().position(|i| i.op.name == "sin").unwrap();
    let pos_cos = instrs.iter().position(|i| i.op.name == "cos").unwrap();
    let pos_noise = instrs.iter().position(|i| i.op.name == "noise3").unwrap();
    assert!(
        pos_sin < pos_cos && pos_cos < pos_noise,
        "expected ObjectFrame sin ({pos_sin}) < Leaf cos ({pos_cos}) < Sample noise3 ({pos_noise})"
    );
    let mut regs = entry();
    regs[8] = [2.0; 4];
    let (_, out_p) = run(src, regs);
    let want_y = regs[0][1] + regs[7][2].cos();
    let want_z = regs[0][2] + (regs[7][1] * 2.0).sin();
    assert!((out_p[0][1] - want_y).abs() < 1e-6);
    assert!((out_p[0][2] - want_z).abs() < 1e-6);
    assert!(out[0][0].is_finite());
}

#[test]
fn workload_r_instruction_budget_and_size_read_after_write() {
    let r_src = "point {
        let l = clamp(1.55 * t - 0.55 * seed.w, 0, 1);
        let e = l * l * l * (l * (6 * l - 15) + 10);
        pos = mix(a.pos, b.pos, e) + 0.1 * seed.xyz * sin(PI * e);
        color = mix(a.color, b.color, e);
        normal = normalize(mix(a.normal, b.normal, e));
    }";
    let c = compile(r_src).unwrap();
    let count = decode_all(&c.point.code).len();
    assert!(
        count <= 26,
        "workload R should be <= 26 instructions, got {count}"
    );
    assert_eq!(c.point.shape_hash, isa::shape_hash(&c.point.code));

    // Reading `size` after assigning `size = 5.0;` reads the updated SSA value.
    let (_, out) = run(
        "point { size = 5.0; color = vec3(size); pos = a.pos; normal = a.normal; alpha = a.alpha; }",
        entry(),
    );
    assert_eq!(out[0][3], 5.0);
    assert_eq!(out[2][..3], [5.0, 5.0, 5.0]);
}

#[test]
fn runtime_timeline_params_eq_detects_point_only_edits() {
    let base = compile(
        "param gain = 1.5;
         timeline { wait 0.5; tween gain to 3.0 over 1.0; }
         point { pos = a.pos * gain; }",
    )
    .unwrap();
    let point_only = compile(
        "param gain = 1.5;
         timeline { wait 0.5; tween gain to 3.0 over 1.0; }
         point { pos = a.pos * gain + vec3(0.0, sin(time), 0.0); }",
    )
    .unwrap();
    let param_changed = compile(
        "param gain = 2.0;
         timeline { wait 0.5; tween gain to 3.0 over 1.0; }
         point { pos = a.pos * gain; }",
    )
    .unwrap();
    let timeline_changed = compile(
        "param gain = 1.5;
         timeline { wait 0.25; tween gain to 3.0 over 1.0; }
         point { pos = a.pos * gain; }",
    )
    .unwrap();

    let mut rt = Runtime::new();
    let id = rt.spawn("obj", "mesh_a", &base, SpawnOptions::default());
    assert!(rt.timeline_params_eq(id, &base));
    assert!(rt.timeline_params_eq(id, &point_only));
    assert!(!rt.timeline_params_eq(id, &param_changed));
    assert!(!rt.timeline_params_eq(id, &timeline_changed));
    assert!(!rt.timeline_params_eq(ObjectId(999), &base));
}

#[test]
fn fp_edge_cases_and_bare_param_host_expr_preserve_semantics() {
    // Do NOT fold `x + 0.0`, `x * 0.0`, or `mix(a, b, 0.0)` because of -0.0 and Inf parity.
    let add0 = compile(
        "point { alpha = a.alpha + 0.0; pos = a.pos; normal = a.normal; color = a.color; }",
    )
    .unwrap();
    let mut r = entry();
    r[2][3] = -0.0;
    isa::exec(&add0.point.code, &mut r, &add0.point.pool).unwrap();
    assert_eq!(
        r[2][3].to_bits(),
        0.0f32.to_bits(),
        "-0.0 + 0.0 must yield +0.0"
    );

    let mul0 = compile(
        "point { alpha = a.alpha * 0.0; pos = a.pos; normal = a.normal; color = a.color; }",
    )
    .unwrap();
    let mut r = entry();
    r[2][3] = -1.0;
    isa::exec(&mul0.point.code, &mut r, &mul0.point.pool).unwrap();
    assert_eq!(
        r[2][3].to_bits(),
        (-0.0f32).to_bits(),
        "-1.0 * 0.0 must yield -0.0"
    );

    let mix0 = compile("point { alpha = mix(a.alpha, b.alpha, 0.0); pos = a.pos; normal = a.normal; color = a.color; }").unwrap();
    let mut r = entry();
    r[2][3] = 1.0;
    r[5][3] = f32::INFINITY;
    isa::exec(&mix0.point.code, &mut r, &mix0.point.pool).unwrap();
    assert!(r[2][3].is_nan(), "mix(1.0, Inf, 0.0) must preserve NaN");

    // Bare param in timeline expression must read live param value (not fold as constant).
    struct Ready;
    impl pck_script::runtime::Host for Ready {
        fn asset_ready(&mut self, _: ObjectId, _: &str) -> bool {
            true
        }
        fn transport_ready(&mut self, _: ObjectId, _: &str, _: &str) -> bool {
            true
        }
    }
    let s = compile("param p = 2.0; timeline { set p = 5.0; set density = p; }").unwrap();
    let mut rt = Runtime::new();
    let id = rt.spawn("o", "a", &s, SpawnOptions::default());
    rt.step(0.016, &mut Ready);
    assert_eq!(rt.state(id).unwrap().density, 5.0);
}
