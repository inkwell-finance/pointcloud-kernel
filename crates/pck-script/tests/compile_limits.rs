//! Regression tests for `#12` (DAG bombs, recursion/nesting depth caps, incremental VM step
//! limits) and `#15` (strict vector op types, independent default morphs, non-finite constants).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::time::Instant;

use pck_core::isa;
use pck_script::{compile, CompiledScript, ScriptError};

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

fn run_with(src: &str, mut regs: Regs) -> (CompiledScript, Regs) {
    let c = compile(src).unwrap_or_else(|e| panic!("compile failed: {e}\n{src}"));
    isa::exec(&c.point.code, &mut regs, &c.point.pool).unwrap();
    (c, regs)
}

#[test]
fn exponential_dag_bombs_are_rejected_fast() {
    // 32-level doubling DAG (under MAX_INLINE_DEPTH = 32, but 2^31+ nodes).
    let mut called = String::from("fn f0(x) = x + 1;\n");
    for i in 1..=31 {
        called.push_str(&format!("fn f{i}(x) = f{}(f{}(x));\n", i - 1, i - 1));
    }
    called.push_str("point { alpha = f31(t); }\n");
    let t0 = Instant::now();
    assert!(matches!(compile(&called), Err(ScriptError::Limit(_))));
    assert!(t0.elapsed().as_millis() < 100);

    // Zero-op identity DAG (would emit 0 instructions per call).
    let mut zero_op = String::from("fn g0(x) = x;\n");
    for i in 1..=31 {
        zero_op.push_str(&format!("fn g{i}(x) = g{}(g{}(x));\n", i - 1, i - 1));
    }
    let uncalled = zero_op.clone();
    assert!(matches!(compile(&uncalled), Err(ScriptError::Limit(_))));
    zero_op.push_str("point { alpha = g31(t); }\n");
    assert!(matches!(compile(&zero_op), Err(ScriptError::Limit(_))));
}

#[test]
fn parser_and_timeline_nesting_depth_caps_prevent_stack_overflow() {
    // Deep parentheses in point, param (host_expr), and timeline.
    let parens = format!(
        "point {{ alpha = {}1{}; }}",
        "(".repeat(256),
        ")".repeat(256)
    );
    assert!(matches!(compile(&parens), Err(ScriptError::Limit(_))));

    let host_parens = format!("param p = {}1{};", "(".repeat(256), ")".repeat(256));
    assert!(matches!(compile(&host_parens), Err(ScriptError::Limit(_))));

    // Deep unary minus chain.
    let negs = format!("point {{ alpha = {}1; }}", "-".repeat(256));
    assert!(matches!(compile(&negs), Err(ScriptError::Limit(_))));

    // Deep timeline blocks (loop / repeat / spawn / par).
    let loops = format!(
        "timeline {{ {}wait 1;{} }}",
        "loop { ".repeat(200),
        " }".repeat(200)
    );
    assert!(matches!(compile(&loops), Err(ScriptError::Limit(_))));
}

fn run_on_1mb_stack<F: FnOnce() + Send + 'static>(f: F) {
    std::thread::Builder::new()
        .stack_size(1024 * 1024)
        .spawn(f)
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn massive_operator_and_member_chains_reject_without_stack_overflow_on_1mb_stack() {
    run_on_1mb_stack(|| {
        let add_terms = vec!["1"; 10_000].join(" + ");
        let mul_terms = vec!["1"; 10_000].join(" * ");
        let members = ".x".repeat(10_000);

        for src in [
            format!("point {{ alpha = {add_terms}; }}"),
            format!("point {{ alpha = {mul_terms}; }}"),
            format!("point {{ alpha = a.pos{members}; }}"),
            format!("timeline {{ wait {add_terms}; }}"),
            format!("timeline {{ wait {mul_terms}; }}"),
            format!("timeline {{ wait p{members}; }}"),
            format!("param p = {add_terms};"),
            format!("param p = {mul_terms};"),
            format!("param p = a{members};"),
        ] {
            let res = compile(&src);
            assert!(
                matches!(res, Err(ScriptError::Limit(_))),
                "expected ScriptError::Limit, got {res:?}"
            );
        }
    });
}

#[test]
fn deep_valid_and_oversized_nested_blocks_and_exprs_do_not_overflow_1mb_stack() {
    run_on_1mb_stack(|| {
        // 100-level valid nested loop / par / spawn / repeat blocks compile Ok and spawn cleanly.
        let valid_loops = format!(
            "timeline {{ {}wait 1;{} }}",
            "loop { ".repeat(100),
            " }".repeat(100)
        );
        let compiled_loops = compile(&valid_loops).unwrap();
        let mut rt = pck_script::runtime::Runtime::new();
        rt.spawn(
            "deep",
            "a",
            &compiled_loops,
            pck_script::runtime::SpawnOptions::default(),
        );

        let valid_par = format!(
            "timeline {{ {}wait 1;{} }}",
            "par { { ".repeat(100),
            " } }".repeat(100)
        );
        assert!(compile(&valid_par).is_ok());

        let valid_spawn = format!(
            "timeline {{ {}wait 1;{} }}",
            "spawn { ".repeat(100),
            " }".repeat(100)
        );
        assert!(compile(&valid_spawn).is_ok());

        let valid_repeat = format!(
            "timeline {{ {}wait 1;{} }}",
            "repeat 2 { ".repeat(100),
            " }".repeat(100)
        );
        assert!(compile(&valid_repeat).is_ok());

        // 100-level valid nested parens and unary minus compile Ok.
        let valid_parens = format!(
            "point {{ alpha = {}1.0{}; }}",
            "(".repeat(100),
            ")".repeat(100)
        );
        assert!(compile(&valid_parens).is_ok());
        let valid_negs = format!("point {{ alpha = {}1.0; }}", "-".repeat(100));
        assert!(compile(&valid_negs).is_ok());

        // 200-level and 10,000-level nested blocks fail cleanly with ScriptError::Limit.
        for depth in [200usize, 10_000usize] {
            for (open, close) in [("loop { ", " }"), ("par { { ", " } }"), ("spawn { ", " }")] {
                let src = format!(
                    "timeline {{ {}wait 1;{} }}",
                    open.repeat(depth),
                    close.repeat(depth)
                );
                let res = compile(&src);
                assert!(
                    matches!(res, Err(ScriptError::Limit(_))),
                    "expected Limit for depth {depth} `{open}`, got {res:?}"
                );
            }
        }
    });
}

#[test]
fn max_depth_boundary_parens_and_calls_do_not_overflow_1mb_stack() {
    run_on_1mb_stack(|| {
        // Exact boundary for point parens, param parens, and sin(...) calls:
        // d = 125..=127 succeed (parse & compile), d = 128..=130 reject with Limit.
        for d in [125usize, 127usize] {
            let point_parens =
                format!("point {{ alpha = {}1.0{}; }}", "(".repeat(d), ")".repeat(d));
            assert!(
                pck_script::parser::parse(&point_parens).is_ok(),
                "parse failed for point parens d={d}"
            );
            assert!(
                compile(&point_parens).is_ok(),
                "compile failed for point parens d={d}"
            );

            let param_parens = format!("param p = {}1.0{};", "(".repeat(d), ")".repeat(d));
            assert!(
                compile(&param_parens).is_ok(),
                "compile failed for param parens d={d}"
            );

            let sin_calls = format!(
                "point {{ alpha = {}1.0{}; }}",
                "sin(".repeat(d),
                ")".repeat(d)
            );
            assert!(
                pck_script::parser::parse(&sin_calls).is_ok(),
                "parse failed for sin calls d={d}"
            );
            assert!(
                compile(&sin_calls).is_ok(),
                "compile failed for sin calls d={d}"
            );
        }

        // Timeline block itself consumes 1 depth, so d = 126 succeeds and d = 127..=130 reject.
        let tl_ok = format!(
            "timeline {{ wait {}1.0{}; }}",
            "(".repeat(126),
            ")".repeat(126)
        );
        assert!(
            compile(&tl_ok).is_ok(),
            "compile failed for tl_parens d=126"
        );
        let tl_sin_ok = format!(
            "timeline {{ wait {}1.0{}; }}",
            "sin(".repeat(126),
            ")".repeat(126)
        );
        assert!(
            compile(&tl_sin_ok).is_ok(),
            "compile failed for tl_sin d=126"
        );

        for d in 128..=130 {
            for src in [
                format!("point {{ alpha = {}1.0{}; }}", "(".repeat(d), ")".repeat(d)),
                format!("param p = {}1.0{};", "(".repeat(d), ")".repeat(d)),
                format!(
                    "point {{ alpha = {}1.0{}; }}",
                    "sin(".repeat(d),
                    ")".repeat(d)
                ),
                format!("timeline {{ wait {}1.0{}; }}", "(".repeat(d), ")".repeat(d)),
            ] {
                assert!(
                    matches!(pck_script::parser::parse(&src), Err(ScriptError::Limit(_))),
                    "expected Limit from parse for d={d}"
                );
                assert!(
                    matches!(compile(&src), Err(ScriptError::Limit(_))),
                    "expected Limit from compile for d={d}"
                );
            }
        }
        let tl_127 = format!(
            "timeline {{ wait {}1.0{}; }}",
            "(".repeat(127),
            ")".repeat(127)
        );
        assert!(matches!(compile(&tl_127), Err(ScriptError::Limit(_))));

        // Massive 200-deep and 10,000-deep parens and sin(...) calls reject cleanly without stack overflow.
        for d in [200usize, 10_000usize] {
            let big_parens = format!("point {{ alpha = {}1.0{}; }}", "(".repeat(d), ")".repeat(d));
            assert!(matches!(
                pck_script::parser::parse(&big_parens),
                Err(ScriptError::Limit(_))
            ));
            let big_calls = format!(
                "point {{ alpha = {}1.0{}; }}",
                "sin(".repeat(d),
                ")".repeat(d)
            );
            assert!(matches!(compile(&big_calls), Err(ScriptError::Limit(_))));
        }

        // 32-level inline fn chain inside 95 nested sin(...) calls reaches Cg::gen depth 128 (Ok),
        // and 96 nested sin(...) calls hits MAX_DEPTH (Err(Limit)) without overflowing 1 MB stack.
        let mut fn_chain = String::new();
        for i in 1..32 {
            fn_chain.push_str(&format!("fn f{i}(x) = f{}(x);\n", i + 1));
        }
        fn_chain.push_str("fn f32(x) = x;\n");
        let ok_95 = format!(
            "{fn_chain}point {{ alpha = {}f1(1.0){}; }}",
            "sin(".repeat(95),
            ")".repeat(95)
        );
        assert!(compile(&ok_95).is_ok(), "32-inline + 95-sin should compile");
        let err_96 = format!(
            "{fn_chain}point {{ alpha = {}f1(1.0){}; }}",
            "sin(".repeat(96),
            ")".repeat(96)
        );
        assert!(matches!(compile(&err_96), Err(ScriptError::Limit(_))));
    });
}

#[test]
fn incremental_vm_step_cap_rejects_oversized_expressions() {
    let long_expr = format!(
        "point {{ alpha = {}; }}",
        (0..600)
            .map(|i| format!("{i}.0"))
            .collect::<Vec<_>>()
            .join(" + ")
    );
    assert!(matches!(compile(&long_expr), Err(ScriptError::Limit(_))));

    let long_host = format!(
        "timeline {{ wait {}; }}",
        (0..600)
            .map(|i| format!("{i}.0"))
            .collect::<Vec<_>>()
            .join(" + ")
    );
    assert!(matches!(compile(&long_host), Err(ScriptError::Limit(_))));
}

#[test]
fn vector_ops_enforce_vector_and_angle_types() {
    for bad in [
        "point { alpha = dot(1.0, 2.0); }",
        "point { alpha = dot(a.pos, 1.0); }",
        "point { alpha = dot(1.0, a.pos); }",
        "point { alpha = dot(a.pos.xy, a.pos); }",
        "point { pos = cross(1.0, 2.0); }",
        "point { pos = cross(a.pos.xy, b.pos); }",
        "point { alpha = length(5.0); }",
        "point { pos = normalize(2.0); }",
        "point { alpha = noise(1.0); }",
        "point { pos = curl(1.0); }",
        "point { pos = hash(1.0).xyz; }",
        "point { pos = rotate(1.0, a.normal, t); }",
        "point { pos = rotate(a.pos, 1.0, t); }",
        "point { pos = rotate(a.pos, a.normal, vec3(1, 2, 3)); }",
        "point { pos = rotate_y(1.0, t); }",
        "point { pos = rotate_y(a.pos, vec2(1, 2)); }",
        "point { alpha = luma(1.0); }",
        "point { alpha = luma(a.pos.xy); }",
    ] {
        assert!(
            matches!(compile(bad), Err(ScriptError::Type { .. })),
            "expected Type error for `{bad}`, got {:?}",
            compile(bad)
        );
    }

    for good in [
        "point { alpha = dot(a.pos.xy, b.pos.xy); }",
        "point { alpha = dot(a.pos, b.pos); }",
        "point { alpha = dot(vec4(a.pos, 1), vec4(b.pos, 1)); }",
        "point { pos = cross(a.pos.xy, b.pos.xy); }",
        "point { alpha = length(a.pos.xy); }",
        "point { pos = normalize(a.pos.xy); }",
        "point { alpha = noise(a.pos.xy); }",
        "point { pos = curl(a.pos.xy); }",
        "point { pos = hash(a.pos.xy).xyz; }",
        "point { pos = rotate(a.pos.xy, b.pos.xy, t); }",
        "point { alpha = luma(a.color); }",
    ] {
        compile(good).unwrap_or_else(|e| panic!("expected Ok for `{good}`, got {e}"));
    }
}

#[test]
fn point_block_defaults_morph_unassigned_outputs_independently() {
    let regs = entry();
    let mix = |a: f32, b: f32| a + (b - a) * 0.5;
    let exp_pos = [
        mix(regs[0][0], regs[3][0]),
        mix(regs[0][1], regs[3][1]),
        mix(regs[0][2], regs[3][2]),
    ];
    let exp_col = [
        mix(regs[2][0], regs[5][0]),
        mix(regs[2][1], regs[5][1]),
        mix(regs[2][2], regs[5][2]),
    ];
    let exp_alpha = mix(regs[2][3], regs[5][3]);
    let exp_n = std::f32::consts::FRAC_1_SQRT_2;

    // Empty point {} morphs all four outputs and preserves size.
    let (c, out) = run_with("point {}", regs);
    assert!(c.point.uses_b);
    assert_eq!(out[0][3], regs[0][3]);
    for k in 0..3 {
        assert!((out[0][k] - exp_pos[k]).abs() < 1e-6);
        assert!((out[2][k] - exp_col[k]).abs() < 1e-6);
    }
    assert!((out[1][0] - exp_n).abs() < 1e-6 && (out[1][2] - exp_n).abs() < 1e-6);
    assert!((out[2][3] - exp_alpha).abs() < 1e-6);

    // Size-only point block still morphs pos, normal, color, alpha.
    let (c, out) = run_with("point { size = 2.0; }", regs);
    assert!(c.point.uses_b);
    assert_eq!(out[0][3], 2.0);
    for k in 0..3 {
        assert!((out[0][k] - exp_pos[k]).abs() < 1e-6);
        assert!((out[2][k] - exp_col[k]).abs() < 1e-6);
    }
    assert!((out[2][3] - exp_alpha).abs() < 1e-6);

    // Color-only point block preserves assigned color while morphing pos, normal, alpha.
    let (c, out) = run_with("point { color = vec3(0.1, 0.2, 0.3); }", regs);
    assert!(c.point.uses_b);
    assert_eq!(out[2][..3], [0.1, 0.2, 0.3]);
    assert!((out[2][3] - exp_alpha).abs() < 1e-6);
    for k in 0..3 {
        assert!((out[0][k] - exp_pos[k]).abs() < 1e-6);
    }

    // Assigning all four outputs leaves uses_b false if none read b.*.
    let (c, _) = run_with(
        "point { pos = a.pos; normal = a.normal; color = a.color; alpha = a.alpha; }",
        regs,
    );
    assert!(!c.point.uses_b);
}

#[test]
fn non_finite_constant_timeline_scalars_are_rejected_at_compile_time() {
    for bad in [
        "timeline { wait 1e30 * 1e30; }",
        "timeline { morph \"b\" over (1e30 * 1e30) - (1e30 * 1e30); }",
        "timeline { tween position to vec3(1) over 1e30 * 1e30; }",
        "timeline { repeat 1e30 * 1e30 { wait 1; } }",
        "timeline { speed 1e30 * 1e30; }",
    ] {
        assert!(
            matches!(compile(bad), Err(ScriptError::Type { .. })),
            "expected Type error for `{bad}`, got {:?}",
            compile(bad)
        );
    }
}

#[test]
fn long_fn_chains_and_cycles_do_not_overflow_1mb_stack() {
    run_on_1mb_stack(|| {
        let linear_chain = |n: usize| -> String {
            let mut s = String::new();
            for i in 1..n {
                s.push_str(&format!("fn f{i}(x) = f{}(x);\n", i + 1));
            }
            s.push_str(&format!("fn f{n}(x) = x;\npoint {{ alpha = f1(1.0); }}\n"));
            s
        };

        // Exact inline depth boundary: 32 succeeds, 33 rejects with ScriptError::Limit.
        let c32 = compile(&linear_chain(32)).unwrap();
        let mut regs = entry();
        isa::exec(&c32.point.code, &mut regs, &c32.point.pool).unwrap();
        assert_eq!(regs[2][3], 1.0);
        assert!(matches!(
            compile(&linear_chain(33)),
            Err(ScriptError::Limit(_))
        ));

        // Reverse-lexicographical visit order (memo hits from leaf up): 32 Ok, 33 Limit.
        let reverse_chain = |n: usize| -> String {
            let mut s = String::from("fn g00001(x) = x;\n");
            for i in 2..=n {
                s.push_str(&format!("fn g{i:05}(x) = g{:05}(x);\n", i - 1));
            }
            s.push_str(&format!("point {{ alpha = g{n:05}(1.0); }}\n"));
            s
        };
        assert!(compile(&reverse_chain(32)).is_ok());
        assert!(matches!(
            compile(&reverse_chain(33)),
            Err(ScriptError::Limit(_))
        ));

        // 10,000-function linear chain rejects cleanly without overflowing a 1 MB stack.
        assert!(matches!(
            compile(&linear_chain(10_000)),
            Err(ScriptError::Limit(_))
        ));

        // 10,000-function cyclic chain rejects cleanly without overflowing a 1 MB stack.
        let mut cyclic_10k = String::new();
        for i in 1..10_000 {
            cyclic_10k.push_str(&format!("fn f{i}(x) = f{}(x);\n", i + 1));
        }
        cyclic_10k.push_str("fn f10000(x) = f1(x);\npoint { alpha = f1(1.0); }\n");
        assert!(matches!(compile(&cyclic_10k), Err(ScriptError::Limit(_))));

        // Cycles of length <= 32 preserve the recursive-function Limit error.
        let mut cycle_32 = String::new();
        for i in 1..32 {
            cycle_32.push_str(&format!("fn c{i}(x) = c{}(x);\n", i + 1));
        }
        cycle_32.push_str("fn c32(x) = c1(x);\npoint { alpha = c1(1.0); }\n");
        match compile(&cycle_32) {
            Err(ScriptError::Limit(msg)) => assert!(msg.contains("recursive"), "{msg}"),
            other => panic!("expected recursive Limit error, got {other:?}"),
        }
    });
}
