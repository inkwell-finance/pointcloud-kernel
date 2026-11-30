//! Integration tests for lane-narrowed SSA WGSL lifting and 3-stage hoisted codegen.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::abi::{self, VM_MAX_STEPS};
use pck_core::hash;
use pck_core::isa::{self, MathProfile, OpInfo, StagedWgsl, OPS};

fn op(name: &str) -> &'static OpInfo {
    isa::op_by_name(name).unwrap()
}

fn assemble(items: &[(&str, u8, &[u8], &[u32])]) -> Vec<u32> {
    let mut out = Vec::new();
    for (name, dst, regs, imm) in items {
        isa::encode(op(name), *dst, regs, imm, &mut out);
    }
    out
}

fn k(v: f32) -> [u32; 1] {
    [v.to_bits()]
}

fn module_prefix(profile: MathProfile) -> String {
    format!(
        "{}\n{}\n{}\n{}\n\
         struct SurfacePoint {{ pos: vec3<f32>, normal: vec3<f32>, color: vec4<f32> }}\n\
         struct JitOut {{ r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32> }}\n",
        abi::wgsl_prelude(),
        abi::WGSL_SCENE_BINDINGS,
        hash::WGSL,
        isa::wgsl_helpers(profile),
    )
}

fn naga_validate(src: &str) {
    let module = naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("WGSL parse error: {}\n{src}", e.emit_to_string(src)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("WGSL validation error: {e:?}\n{src}"));
}

fn validate_scalar(words: &[u32]) -> String {
    let body = isa::wgsl_jit_scalar(words).unwrap();
    assert!(body.starts_with(isa::WGSL_JIT_SCALAR_MARKER));
    assert!(!body.contains("array<vec4<f32>, 32>"));
    assert!(!body.contains("var r"));
    for profile in [MathProfile::FastGpu, MathProfile::StrictDeterministic] {
        let src = format!(
            "{}fn point_program_eval(a: SurfacePoint, b: SurfacePoint, point_size: f32, \
             seed: vec4<f32>, anim_xy: vec2<f32>, ident_u: f32, u: f32, \
             object_index: u32, pool_base: u32) -> JitOut {{\n{body}}}\n",
            module_prefix(profile)
        );
        naga_validate(&src);
    }
    body
}

fn validate_staged(words: &[u32]) -> StagedWgsl {
    let raw = isa::wgsl_jit_staged(words).unwrap();
    assert!(raw.starts_with(isa::WGSL_JIT_STAGED_MARKER));
    let parsed = isa::parse_wgsl_staged(&raw).expect("staged header parses");
    for profile in [MathProfile::FastGpu, MathProfile::StrictDeterministic] {
        let obj_hook = if parsed.has_obj {
            "fn pck_get_obj_hoist(object_index: u32, pool_base: u32) -> ObjHoist {\n\
             \x20   return point_program_obj(object_index, pool_base);\n\
             }\n"
        } else {
            ""
        };
        let driver = if parsed.has_leaf {
            "fn test_driver(a: SurfacePoint, b: SurfacePoint, ps: f32, seed: vec4<f32>, \
             anim: vec2<f32>, iu: f32, u: f32, oi: u32, pb: u32) -> JitOut {\n\
             \x20   let lh = point_program_leaf(iu, oi, pb);\n\
             \x20   return point_program_eval_staged(a, b, ps, seed, anim, iu, u, oi, pb, lh);\n\
             }\n"
        } else {
            "fn test_driver(a: SurfacePoint, b: SurfacePoint, ps: f32, seed: vec4<f32>, \
             anim: vec2<f32>, iu: f32, u: f32, oi: u32, pb: u32) -> JitOut {\n\
             \x20   return point_program_eval_staged(a, b, ps, seed, anim, iu, u, oi, pb);\n\
             }\n"
        };
        let src = format!(
            "{}{obj_hook}\n{}\n{driver}",
            module_prefix(profile),
            parsed.decls
        );
        naga_validate(&src);
    }
    parsed
}

/// Hand-assembled `WORKLOAD_R` morph program split into shape + pool:
/// `l = clamp(1.55 * t - 0.55 * seed.w, 0, 1);`
/// `e = l * l * l * (l * (6 * l - 15) + 10);`
/// `pos = mix(a.pos, b.pos, e) + 0.1 * seed.xyz * sin(PI * e);`
/// `color = mix(a.color, b.color, e); normal = normalize(mix(a.normal, b.normal, e));`
fn workload_r_shape() -> Vec<u32> {
    let raw = assemble(&[
        ("swizzle", 16, &[7], &[0x00]),
        ("const1", 17, &[], &k(1.55)),
        ("mul", 18, &[16, 17], &[]),
        ("swizzle", 19, &[6], &[0xFF]),
        ("const1", 20, &[], &k(0.55)),
        ("mul", 21, &[19, 20], &[]),
        ("sub", 22, &[18, 21], &[]),
        ("const1", 23, &[], &k(0.0)),
        ("const1", 24, &[], &k(1.0)),
        ("clamp", 25, &[22, 23, 24], &[]),
        ("const1", 26, &[], &k(6.0)),
        ("mul", 27, &[25, 26], &[]),
        ("const1", 28, &[], &k(15.0)),
        ("sub", 29, &[27, 28], &[]),
        ("mul", 30, &[25, 29], &[]),
        ("const1", 31, &[], &k(10.0)),
        ("add", 30, &[30, 31], &[]),
        ("mul", 27, &[25, 25], &[]),
        ("mul", 27, &[27, 25], &[]),
        ("mul", 25, &[27, 30], &[]),
        ("const1", 26, &[], &k(std::f32::consts::PI)),
        ("mul", 27, &[26, 25], &[]),
        ("sin", 28, &[27], &[]),
        ("const1", 29, &[], &k(0.1)),
        ("mul", 28, &[28, 29], &[]),
        ("mul", 29, &[6, 28], &[]),
        ("mix", 30, &[0, 3, 25], &[]),
        ("add", 30, &[30, 29], &[]),
        ("xyz_w", 0, &[30, 0], &[]),
        ("mix", 2, &[2, 5, 25], &[]),
        ("mix", 31, &[1, 4, 25], &[]),
        ("normalize3", 1, &[31], &[]),
    ]);
    isa::split_constants(&raw).unwrap().0
}

#[test]
fn workload_r_narrows_to_scalar_sin_and_hoists_obj() {
    let shape = workload_r_shape();
    let scalar = validate_scalar(&shape);
    assert!(scalar.contains("pck_sin("), "{scalar}");
    assert!(!scalar.contains("pck_sin4("), "{scalar}");

    let staged = validate_staged(&shape);
    assert!(staged.has_obj, "1.55 * t should hoist into ObjHoist");
    assert!(!staged.has_leaf, "no ident_u usage");
    assert!(!staged.skip_b, "morph reads b.pos/b.normal/b.color");
    assert!(staged.decls.contains("struct ObjHoist"));
    assert!(staged.decls.contains("fn point_program_obj"));
    assert!(staged.decls.contains("pck_get_obj_hoist"));
    assert!(staged.decls.contains("pck_sin("));
    assert!(!staged.decls.contains("pck_sin4("));
    assert!(!staged.decls.contains("LeafHoist"));
}

#[test]
fn three_stage_obj_leaf_sample_and_skip_b() {
    let prog = assemble(&[
        // ObjectFrame: sin(params[0].x + anim_xy.y)
        ("swizzle", 16, &[8], &[0x00]),
        ("swizzle", 17, &[7], &[0x55]),
        ("add", 18, &[16, 17], &[]),
        ("sin", 19, &[18], &[]),
        // Leaf: cos(ident_u + obj)
        ("swizzle", 20, &[7], &[0xAA]),
        ("add", 21, &[20, 19], &[]),
        ("cos", 22, &[21], &[]),
        // Sample: a.pos * leaf + obj, no reads of r3..r5
        ("mul", 23, &[0, 22], &[]),
        ("add", 24, &[23, 19], &[]),
        ("xyz_w", 0, &[24, 0], &[]),
    ]);
    let _ = validate_scalar(&prog);
    let staged = validate_staged(&prog);
    assert!(staged.has_obj);
    assert!(staged.has_leaf);
    assert!(staged.skip_b);
    assert!(staged.decls.contains("struct ObjHoist"));
    assert!(staged.decls.contains("struct LeafHoist"));
    assert!(staged.decls.contains("fn point_program_obj"));
    assert!(staged.decls.contains("fn point_program_leaf"));
    assert!(staged.decls.contains("leaf_hoist: LeafHoist"));
    assert!(staged.decls.contains("pck_sin("));
    assert!(staged.decls.contains("pck_cos("));
    assert!(!staged.decls.contains("pck_sin4("));
}

#[test]
fn leaf_only_without_obj_and_empty_programs() {
    let leaf_only = assemble(&[
        ("swizzle", 16, &[7], &[0xAA]),
        ("sin", 17, &[16], &[]),
        ("mul", 18, &[0, 17], &[]),
        ("xyz_w", 0, &[18, 0], &[]),
    ]);
    let staged = validate_staged(&leaf_only);
    assert!(!staged.has_obj);
    assert!(staged.has_leaf);
    assert!(staged.skip_b);
    assert!(!staged.decls.contains("ObjHoist"));
    assert!(!staged.decls.contains("pck_get_obj_hoist"));

    for empty in [Vec::new(), assemble(&[("halt", 0, &[], &[])])] {
        let _ = validate_scalar(&empty);
        let st = validate_staged(&empty);
        assert!(!st.has_obj);
        assert!(!st.has_leaf);
        assert!(st.skip_b);
    }
}

/// Builds a program exercising every non-halt op in `OPS` with live accumulation into `r0..r2`.
/// `input_reg` controls whether operands start as splat `f32` or non-splat `vec4`, and
/// `final_swiz` selects which lanes survive backward demand (`1`, `2`, `3`, or `4` lanes).
fn every_op_live_program(splat_inputs: bool, out_lanes: usize) -> Vec<u32> {
    let mut words = Vec::new();
    if splat_inputs {
        // Splat inputs in r16..r19 derived from sample/leaf/obj so ops stay narrowed to `f32`.
        isa::encode(op("swizzle"), 16, &[6], &[0x00], &mut words);
        isa::encode(op("swizzle"), 17, &[7], &[0xFF], &mut words);
        isa::encode(op("swizzle"), 18, &[8], &[0x00], &mut words);
        isa::encode(op("swizzle"), 19, &[7], &[0xAA], &mut words);
    } else {
        isa::encode(op("mov"), 16, &[0], &[], &mut words);
        isa::encode(op("mov"), 17, &[3], &[], &mut words);
        isa::encode(op("mov"), 18, &[6], &[], &mut words);
        isa::encode(op("mov"), 19, &[8], &[], &mut words);
    }
    isa::encode(op("mov"), 20, &[16], &[], &mut words);
    for (idx, o) in OPS.iter().enumerate() {
        if isa::is_halt(o) {
            continue;
        }
        let imm: Vec<u32> = if isa::is_ldc(o) || o.pool_imms {
            vec![0, 1]
        } else if o.name == "swizzle" {
            vec![0b01_10_00_11]
        } else {
            (0..4)
                .map(|j| (0.25 * (j + idx) as f32).to_bits())
                .collect()
        };
        isa::encode(o, 21, &[16, 17, 18, 19], &imm, &mut words);
        isa::encode(op("add"), 20, &[20, 21], &[], &mut words);
    }
    match out_lanes {
        1 => {
            isa::encode(op("swizzle"), 22, &[20], &[0x00], &mut words);
            isa::encode(op("mov"), 0, &[22], &[], &mut words);
        }
        2 => {
            // Demand non-contiguous lanes 0 and 2 (0b0101 -> vec2<f32>) via swizzle into r1.xyz.
            isa::encode(op("swizzle"), 1, &[20], &[0b00_10_00_10], &mut words);
        }
        3 => {
            isa::encode(op("mov"), 1, &[20], &[], &mut words);
        }
        _ => {
            isa::encode(op("mov"), 2, &[20], &[], &mut words);
        }
    }
    isa::encode(op("halt"), 0, &[], &[], &mut words);
    words
}

#[test]
fn all_49_opcodes_narrowed_and_wide_validate() {
    assert_eq!(OPS.len(), 49);
    for (splat, lanes, expected_sin) in [
        (true, 1, "pck_sin("),
        (false, 2, "pck_sin2("),
        (false, 3, "pck_sin3("),
        (false, 4, "pck_sin4("),
    ] {
        let prog = every_op_live_program(splat, lanes);
        let scalar = validate_scalar(&prog);
        assert!(scalar.contains(expected_sin), "lanes={lanes}:\n{scalar}");
        assert!(scalar.contains("pck_smoothstep"), "lanes={lanes}");
        assert!(scalar.contains("pck_tanh"), "lanes={lanes}");
        assert!(scalar.contains("pck_atan2"), "lanes={lanes}");
        assert!(scalar.contains("pck_mod"), "lanes={lanes}");
        let _ = validate_staged(&prog);
    }
}

#[test]
fn partial_vector_masks_and_r1_w_discard() {
    let prog = assemble(&[
        // Only lane 3 (.w) of cross3/normalize3/curl3/rotate demanded via swizzle 0xFF.
        ("cross3", 16, &[0, 3], &[]),
        ("normalize3", 17, &[1], &[]),
        ("curl3", 18, &[6], &[]),
        ("rotate", 19, &[0, 1, 6], &[]),
        ("swizzle", 20, &[16], &[0xFF]),
        ("swizzle", 21, &[17], &[0xFF]),
        ("swizzle", 22, &[18], &[0xFF]),
        ("swizzle", 23, &[19], &[0xFF]),
        // Duplicate-lane swizzle [0, 0, 1, 2] demanded only on lanes 0..2 -> single lane of src!
        ("swizzle", 24, &[2], &[0b10_01_00_00]),
        // combine splat (all four operands identical) + mixed combine
        ("combine", 25, &[6, 6, 6, 6], &[]),
        ("combine", 26, &[20, 21, 22, 23], &[]),
        // Non-contiguous lanes (0b1010) through hash4, ldc, const4, xyz_w
        ("hash4", 27, &[0], &[]),
        ("ldc", 28, &[], &[0]),
        ("const4", 29, &[], &[1u32, 2, 3, 4]),
        ("add", 30, &[27, 28], &[]),
        ("add", 30, &[30, 29], &[]),
        ("xyz_w", 30, &[30, 26], &[]),
        ("swizzle", 30, &[30], &[0b11_01_11_01]),
        ("add", 0, &[30, 25], &[]),
        ("xyz_w", 1, &[24, 6], &[]),
        // r1.w comes from r6.w, which must be discarded because output root r1 has mask 0b0111.
        ("add", 2, &[2, 26], &[]),
    ]);
    let scalar = validate_scalar(&prog);
    // cross3/normalize3/curl3 had only .w demanded, so none of their xyz helpers should emit!
    assert!(!scalar.contains("pck_cross("), "{scalar}");
    assert!(!scalar.contains("pck_curl("), "{scalar}");
    assert!(!scalar.contains("pck_rotate("), "{scalar}");
    let _ = validate_staged(&prog);
}

#[test]
fn obj_and_leaf_export_caps_fall_back_inline() {
    // 70 distinct live ObjectFrame vec4 values (280 scalars > 256 cap) consumed by Sample add.
    let mut obj_over = Vec::new();
    for i in 0u32..70 {
        isa::encode(op("ldc"), 16, &[], &[i], &mut obj_over);
        isa::encode(op("add"), 0, &[0, 16], &[], &mut obj_over);
    }
    let staged_obj = validate_staged(&obj_over);
    assert!(staged_obj.has_obj);
    assert!(staged_obj.decls.contains("v63: vec4<f32>"));
    assert!(!staged_obj.decls.contains("v64:"));

    // 18 distinct live Leaf vec4 values (72 scalars > 64 cap) consumed by Sample add.
    let mut leaf_over = Vec::new();
    isa::encode(op("swizzle"), 17, &[7], &[0xAA], &mut leaf_over);
    for i in 0u32..18 {
        isa::encode(op("addk"), 18, &[17], &[i], &mut leaf_over);
        isa::encode(op("hash4"), 16, &[18], &[], &mut leaf_over);
        isa::encode(op("add"), 0, &[0, 16], &[], &mut leaf_over);
    }
    let staged_leaf = validate_staged(&leaf_over);
    assert!(staged_leaf.has_leaf);
    assert!(staged_leaf.decls.contains("v15: vec4<f32>"));
    assert!(!staged_leaf.decls.contains("v16:"));
}

#[test]
fn pure_const_literals_not_hoisted_but_ldc_and_const_ops_are() {
    let const_only = assemble(&[
        ("const1", 16, &[], &k(2.0)),
        (
            "const4",
            17,
            &[],
            &[
                1.0f32.to_bits(),
                2.0f32.to_bits(),
                3.0f32.to_bits(),
                4.0f32.to_bits(),
            ],
        ),
        ("mul", 0, &[0, 16], &[]),
        ("add", 2, &[2, 17], &[]),
    ]);
    let st = validate_staged(&const_only);
    assert!(!st.has_obj, "pure const literals should stay inline");

    let ldc_only = assemble(&[("ldc", 16, &[], &[0]), ("add", 0, &[0, 16], &[])]);
    assert!(validate_staged(&ldc_only).has_obj);

    let const_sin = assemble(&[
        ("const1", 16, &[], &k(1.0)),
        ("sin", 17, &[16], &[]),
        ("add", 0, &[0, 17], &[]),
    ]);
    assert!(validate_staged(&const_sin).has_obj);
}

#[test]
fn invalid_bytecode_and_staged_header_parsing() {
    let mut trunc = assemble(&[("const4", 0, &[], &[1, 2, 3, 4])]);
    trunc.pop();
    let one = assemble(&[("mov", 0, &[1], &[])]);
    let over: Vec<u32> = one
        .iter()
        .copied()
        .cycle()
        .take(VM_MAX_STEPS as usize + 1)
        .collect();
    for bad in [
        vec![0xFF],
        assemble(&[("mov", 32, &[0], &[])]),
        assemble(&[("mov", 0, &[32], &[])]),
        trunc,
        over,
    ] {
        assert!(isa::wgsl_jit_scalar(&bad).is_err());
        assert!(isa::wgsl_jit_staged(&bad).is_err());
    }

    let ok = isa::parse_wgsl_staged("// staged-jit obj=1 leaf=0 skip_b=1\r\nfn x() {}\n").unwrap();
    assert_eq!(
        ok,
        StagedWgsl {
            has_obj: true,
            has_leaf: false,
            skip_b: true,
            decls: "fn x() {}\n".to_owned(),
        }
    );
    for bad in [
        "",
        isa::WGSL_JIT_SCALAR_MARKER,
        "// staged-jit obj=1 leaf=0\n",
        "// staged-jit obj=2 leaf=0 skip_b=1\n",
        "// staged-jit obj=1 obj=0 leaf=0 skip_b=1\n",
        "// staged-jit obj=1 leaf=0 skip_b=1 extra=1\n",
        "// staged-jit obj=1 leaf=0 skip_b=1",
    ] {
        assert!(isa::parse_wgsl_staged(bad).is_none(), "{bad:?}");
    }
}
