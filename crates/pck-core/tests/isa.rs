//! Integration tests for the script ISA: table integrity, encoding, CPU VM and WGSL validity.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::abi::{self, VM_MAX_STEPS};
use pck_core::hash;
use pck_core::isa::{self, MathProfile, OpInfo, OPS};
use std::collections::HashSet;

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

#[test]
fn op_table_is_dense_and_unique() {
    assert!(!OPS.is_empty());
    for (i, o) in OPS.iter().enumerate() {
        assert_eq!(usize::from(o.code), i, "{}", o.name);
        assert!(o.operands <= 4 && o.imm_words <= 4, "{}", o.name);
        assert!(!o.wgsl.is_empty());
    }
    let names: HashSet<_> = OPS.iter().map(|o| o.name).collect();
    assert_eq!(names.len(), OPS.len());
    for o in OPS {
        assert_eq!(isa::op_by_code(o.code).unwrap().name, o.name);
        assert_eq!(isa::op_by_name(o.name).unwrap().code, o.code);
    }
    let past_end = u8::try_from(OPS.len()).unwrap();
    assert!(isa::op_by_code(past_end).is_none());
    assert!(isa::op_by_name("no_such_op").is_none());
    for code in 0u8..=255 {
        assert_eq!(
            isa::op_by_code(code).map(|o| o.name),
            OPS.iter().find(|o| o.code == code).map(|o| o.name),
            "op_by_code mismatch at {code}"
        );
    }
}

#[test]
fn encode_decode_round_trips_every_op() {
    for o in OPS {
        let imm = [0xA000_0001, 0xB000_0002, 0xC000_0003, 0xD000_0004];
        let mut words = Vec::new();
        isa::encode(o, 5, &[10, 11, 12, 13], &imm, &mut words);
        let expect_len = 1 + usize::from(o.operands >= 3) + usize::from(o.imm_words);
        assert_eq!(words.len(), expect_len, "{}", o.name);
        let (ins, next) = isa::decode(&words, 0).unwrap();
        assert_eq!(next, words.len());
        assert_eq!(ins.op.code, o.code);
        assert_eq!(ins.dst, 5);
        for (k, (&reg, &word)) in ins.regs.iter().zip(&ins.imm).enumerate() {
            let want = if k < usize::from(o.operands) {
                10 + k as u8
            } else {
                0
            };
            assert_eq!(reg, want, "{} reg {k}", o.name);
            let want_imm = if k < usize::from(o.imm_words) {
                imm[k]
            } else {
                0
            };
            assert_eq!(word, want_imm, "{} imm {k}", o.name);
        }
        isa::validate_program(&words).unwrap();
    }
}

#[test]
fn validate_rejects_bad_programs() {
    // Unknown opcode.
    assert!(isa::validate_program(&[0xFF]).is_err());
    // Register 32 as destination and as operand.
    assert!(isa::validate_program(&assemble(&[("mov", 32, &[0], &[])])).is_err());
    assert!(isa::validate_program(&assemble(&[("mov", 0, &[32], &[])])).is_err());
    // Truncated const4.
    let mut w = assemble(&[("const4", 0, &[], &[1, 2, 3, 4])]);
    w.pop();
    let e = isa::validate_program(&w).unwrap_err();
    let msg = format!("{e:?}");
    assert!(msg.contains("pc 0"), "{msg}");
    // Truncated second register word.
    let mut w = assemble(&[("mix", 0, &[1, 2, 3], &[])]);
    w.pop();
    assert!(isa::validate_program(&w).is_err());
    // Instruction-count limit.
    let one = assemble(&[("mov", 0, &[1], &[])]);
    let at_limit: Vec<u32> = one
        .iter()
        .copied()
        .cycle()
        .take(VM_MAX_STEPS as usize)
        .collect();
    isa::validate_program(&at_limit).unwrap();
    let over: Vec<u32> = one
        .iter()
        .copied()
        .cycle()
        .take(VM_MAX_STEPS as usize + 1)
        .collect();
    assert_eq!(over.len(), 513);
    assert!(isa::validate_program(&over).is_err());
    let mut regs = [[0.0f32; 4]; 32];
    assert!(isa::exec(&over, &mut regs, &[]).is_err());
}

#[test]
fn exec_mix_matches_hand_computation() {
    let mut regs = [[0.0f32; 4]; 32];
    regs[0] = [1.0, 2.0, 3.0, 4.0];
    regs[3] = [3.0, 6.0, 9.0, 12.0];
    let prog = assemble(&[
        ("const1", 16, &[], &[0.25f32.to_bits()]),
        ("mix", 0, &[0, 3, 16], &[]),
    ]);
    isa::exec(&prog, &mut regs, &[]).unwrap();
    assert_eq!(regs[0], [1.5, 3.0, 4.5, 6.0]);
    assert_eq!(regs[3], [3.0, 6.0, 9.0, 12.0]);
    assert_eq!(regs[16], [0.25; 4]);
}

#[test]
fn empty_program_is_identity() {
    let mut regs = [[0.0f32; 4]; 32];
    for (i, r) in regs.iter_mut().enumerate() {
        *r = [i as f32, 1.0, 2.0, 3.0];
    }
    let before = regs;
    isa::exec(&[], &mut regs, &[]).unwrap();
    assert_eq!(regs, before);
}

#[test]
fn dst_may_alias_operands() {
    let mut regs = [[0.0f32; 4]; 32];
    regs[0] = [1.0, 2.0, 3.0, 4.0];
    isa::exec(&assemble(&[("add", 0, &[0, 0], &[])]), &mut regs, &[]).unwrap();
    assert_eq!(regs[0], [2.0, 4.0, 6.0, 8.0]);
    regs[1] = [1.0, 2.0, 3.0, 4.0];
    regs[2] = [10.0; 4];
    // dst aliases the second operand.
    isa::exec(&assemble(&[("sub", 1, &[2, 1], &[])]), &mut regs, &[]).unwrap();
    assert_eq!(regs[1], [9.0, 8.0, 7.0, 6.0]);
}

#[test]
fn halt_stops_execution() {
    let mut regs = [[0.0f32; 4]; 32];
    let prog = assemble(&[
        ("const1", 0, &[], &[1.0f32.to_bits()]),
        ("halt", 0, &[], &[]),
        ("const1", 0, &[], &[2.0f32.to_bits()]),
    ]);
    isa::exec(&prog, &mut regs, &[]).unwrap();
    assert_eq!(regs[0], [1.0; 4]);
}

fn module_prefix(profile: MathProfile) -> String {
    format!(
        "{}\n{}\n{}\n{}\n",
        abi::wgsl_prelude(),
        abi::WGSL_SCENE_BINDINGS,
        hash::WGSL,
        isa::wgsl_helpers(profile)
    )
}

fn validate(src: &str) {
    let module = naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("parse error: {}\n{src}", e.emit_to_string(src)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("validation error: {e:?}"));
}

#[test]
fn generated_interpreter_validates() {
    for profile in [MathProfile::FastGpu, MathProfile::StrictDeterministic] {
        let src = format!("{}{}", module_prefix(profile), isa::wgsl_vm());
        for o in OPS {
            assert!(src.contains(&format!("case {}u:", o.code)), "{}", o.name);
        }
        validate(&src);
    }
}

/// A program using every op exactly once (halt last), with distinct registers and immediates.
fn all_ops_program() -> Vec<u32> {
    let mut words = Vec::new();
    let mut halt = None;
    for (k, o) in OPS.iter().enumerate() {
        if isa::is_halt(o) {
            halt = Some(o);
            continue;
        }
        let imm: Vec<u32> = if isa::is_ldc(o) || o.pool_imms {
            vec![0, 0]
        } else {
            (0..4).map(|j| (0.25 * (j + k) as f32).to_bits()).collect()
        };
        let regs = [6, 7, 8, 9];
        isa::encode(o, 16 + (k % 16) as u8, &regs, &imm, &mut words);
    }
    isa::encode(halt.unwrap(), 0, &[], &[], &mut words);
    words
}

#[test]
fn jit_of_every_op_validates() {
    let words = all_ops_program();
    isa::validate_program(&words).unwrap();
    let mut regs = [[0.5f32; 4]; 32];
    isa::exec(&words, &mut regs, &[1.0f32.to_bits(); 4]).unwrap();
    let body = isa::wgsl_jit(&words).unwrap();
    for profile in [MathProfile::FastGpu, MathProfile::StrictDeterministic] {
        let src = format!(
            "{}fn point_program(r: ptr<function, array<vec4<f32>, 32>>, object_index: u32) {{\nlet pool_base = 0u;\n{body}}}\n",
            module_prefix(profile)
        );
        validate(&format!("{src}{}", isa::wgsl_vm()));
    }
    let scalar_body = isa::wgsl_jit_scalar(&words).unwrap();
    assert!(scalar_body.starts_with(isa::WGSL_JIT_SCALAR_MARKER));
    assert!(!scalar_body.contains("array<vec4<f32>, 32>"));
    for profile in [MathProfile::FastGpu, MathProfile::StrictDeterministic] {
        let src = format!(
            "{}struct SurfacePoint {{ pos: vec3<f32>, normal: vec3<f32>, color: vec4<f32> }}\n\
             struct JitOut {{ r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32> }}\n\
             fn point_program_jit(a: SurfacePoint, b: SurfacePoint, point_size: f32, seed: vec4<f32>, anim_xy: vec2<f32>, ident_u: f32, u: f32, object_index: u32, pool_base: u32) -> JitOut {{\n{scalar_body}}}\n",
            module_prefix(profile)
        );
        validate(&src);
    }
    let no_params = assemble(&[("add", 0, &[0, 6], &[])]);
    let no_params_body = isa::wgsl_jit_scalar(&no_params).unwrap();
    assert!(!no_params_body.contains("params"));
    assert!(!no_params_body.contains("var r8"));
    let one_param = assemble(&[("add", 0, &[0, 10], &[])]);
    let one_param_body = isa::wgsl_jit_scalar(&one_param).unwrap();
    assert!(one_param_body.contains(".params[2u]"));
    assert!(!one_param_body.contains(".params[0u]"));
    // Also verify standalone WGSL_HELPERS constant parses cleanly without preprocessing.
    let raw_src = format!(
        "{}\n{}\n{}\n{}\n{}",
        abi::wgsl_prelude(),
        abi::WGSL_SCENE_BINDINGS,
        hash::WGSL,
        isa::WGSL_HELPERS,
        isa::wgsl_vm()
    );
    validate(&raw_src);
}

#[test]
fn jit_rejects_invalid_program() {
    assert!(isa::wgsl_jit(&[0xFF]).is_err());
}

#[test]
fn jit_inlines_immediates_as_bit_patterns() {
    let words = assemble(&[("const1", 4, &[], &[0x3f80_0000])]);
    let body = isa::wgsl_jit(&words).unwrap();
    assert!(body.contains("0x3f800000u"), "{body}");
    assert!(body.contains("bitcast<f32>(U0)"), "{body}");
    assert!(body.contains("(*r)[4u]"), "{body}");
}

fn const_program(c1: f32, c4: [f32; 4], with_op: &str) -> Vec<u32> {
    assemble(&[
        ("const1", 16, &[], &[c1.to_bits()]),
        ("const4", 17, &[], &c4.map(f32::to_bits)),
        ("const1", 18, &[], &[2.0f32.to_bits()]),
        (with_op, 0, &[0, 16], &[]),
        ("mul", 1, &[1, 17], &[]),
        ("sub", 2, &[2, 18], &[]),
        ("const1", 19, &[], &[c1.to_bits()]),
        ("add", 2, &[2, 19], &[]),
    ])
}

#[test]
fn split_constants_preserves_semantics() {
    let original = const_program(0.5, [1.0, 2.0, 3.0, 4.0], "add");
    let (shape, pool) = isa::split_constants(&original).unwrap();
    // Distinct entries: splat(0.5) (shared by two const1), the const4, splat(2.0).
    assert_eq!(pool.len(), 12);
    let mut pc = 0;
    let mut written = Vec::new();
    while pc < shape.len() {
        let (ins, next) = isa::decode(&shape, pc).unwrap();
        assert!(ins.op.name != "const1" && ins.op.name != "const4");
        written.push(usize::from(ins.dst));
        pc = next;
    }
    for seed in 0..32u32 {
        let mut a = [[0.0f32; 4]; 32];
        for (i, r) in a.iter_mut().enumerate() {
            let h = hash::pcg3d([seed, i as u32, 17]);
            *r = [
                hash::unit_f32(h[0]) * 8.0 - 4.0,
                hash::unit_f32(h[1]) * 8.0 - 4.0,
                hash::unit_f32(h[2]) * 8.0 - 4.0,
                hash::unit_f32(h[0] ^ h[1]),
            ];
        }
        let mut b = a;
        isa::exec(&original, &mut a, &[]).unwrap();
        isa::exec(&shape, &mut b, &pool).unwrap();
        // Only the live outputs (r0..r2) and the registers the folded program still writes must
        // match: folded single-use temporaries are not materialised (the shader epilogue reads
        // r0..r2 only).
        for i in (0..32).filter(|i| *i < 3 || written.contains(i)) {
            assert_eq!(
                a[i].map(f32::to_bits),
                b[i].map(f32::to_bits),
                "seed {seed} reg {i}"
            );
        }
    }
}

#[test]
fn shape_hash_ignores_constants_but_not_ops() {
    let p1 = const_program(0.5, [1.0, 2.0, 3.0, 4.0], "add");
    let p2 = const_program(7.0, [9.0, 8.0, 7.0, 6.0], "add");
    let p3 = const_program(0.5, [1.0, 2.0, 3.0, 4.0], "sub");
    assert_eq!(isa::shape_hash(&p1), isa::shape_hash(&p2));
    assert_ne!(isa::shape_hash(&p1), 0);
    assert_ne!(isa::shape_hash(&p1), isa::shape_hash(&p3));
    assert_ne!(
        isa::split_constants(&p1).unwrap().1,
        isa::split_constants(&p2).unwrap().1
    );
    assert_eq!(isa::shape_hash(&[0xFF]), 0);
}

#[test]
fn ldc_reads_pool_and_rejects_bad_index() {
    let pool: Vec<u32> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        .map(f32::to_bits)
        .to_vec();
    let mut regs = [[0.0f32; 4]; 32];
    isa::exec(&assemble(&[("ldc", 3, &[], &[1])]), &mut regs, &pool).unwrap();
    assert_eq!(regs[3], [5.0, 6.0, 7.0, 8.0]);
    let bad = assemble(&[("ldc", 3, &[], &[2])]);
    assert!(isa::exec(&bad, &mut regs, &pool).is_err());
    assert!(isa::exec(&bad, &mut regs, &[]).is_err());
    let huge = assemble(&[("ldc", 3, &[], &[u32::MAX])]);
    assert!(isa::exec(&huge, &mut regs, &pool).is_err());
}
