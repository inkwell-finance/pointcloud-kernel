//! Compiler tests for errors and limits, the timeline statement tree, param defaults, the lexer
//! and WGSL validity of every compiled program.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f32::consts::TAU;

use pck_core::isa;
use pck_core::{abi, hash};
use pck_script::lexer::{lex, TokenKind};
use pck_script::{compile, CompiledScript, Ease, Expr, ScriptError, Stmt, Target, Ty};

type Regs = [[f32; 4]; 32];

/// Entry registers following the point I/O contract, with distinctive values everywhere.
fn entry() -> Regs {
    let mut r = [[0.0f32; 4]; 32];
    r[0] = [1.5, -2.25, 3.0, 7.0];
    r[1] = [0.0, 0.6, 0.8, 5.0];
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

fn type_error(src: &str) -> (u32, u32, String) {
    match compile(src) {
        Err(ScriptError::Type { line, col, message }) => (line, col, message),
        other => panic!("expected a type error for {src:?}, got {other:?}"),
    }
}

fn parse_error(src: &str) -> (u32, u32) {
    match compile(src) {
        Err(ScriptError::Parse { line, col, .. }) => (line, col),
        other => panic!("expected a parse error for {src:?}, got {other:?}"),
    }
}

fn is_limit(src: &str) -> bool {
    matches!(compile(src), Err(ScriptError::Limit(_)))
}

fn assert_wgsl_valid(code: &[u32]) {
    let body = isa::wgsl_jit(code).unwrap();
    let src = format!(
        "{}\n{}\n{}\n{}\nfn point_program(r: ptr<function, array<vec4<f32>, 32>>, object_index: u32, pool_base: u32) {{\n{body}}}\n",
        abi::wgsl_prelude(),
        abi::WGSL_SCENE_BINDINGS,
        hash::WGSL,
        isa::WGSL_HELPERS
    );
    let module = naga::front::wgsl::parse_str(&src)
        .unwrap_or_else(|e| panic!("wgsl parse error: {}", e.emit_to_string(&src)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("wgsl validation error: {e:?}"));
}

/// Compiles, then checks the ISA and WGSL validity every compiled program must have.
fn compile_valid(src: &str) -> CompiledScript {
    let c = compile(src).unwrap();
    isa::validate_program(&c.point.code).unwrap();
    assert_wgsl_valid(&c.point.code);
    c
}

const R_PROGRAM: &str = "point {
  let l = clamp(1.55*t - 0.55*seed.w, 0, 1);
  let e = l*l*l*(l*(6*l-15)+10);
  pos = mix(a.pos, b.pos, e) + 0.1*seed.xyz*sin(PI*e);
  color = mix(a.color, b.color, e);
  normal = normalize(mix(a.normal, b.normal, e));
}";

#[test]
fn r_program_is_valid_isa_and_wgsl() {
    let c = compile_valid(R_PROGRAM);
    assert!(!c.point.code.is_empty());
    assert_eq!(c.point.bound, 0.5);
    assert_eq!(c.point.shape_hash, isa::shape_hash(&c.point.code));
}

#[test]
fn type_errors_carry_positions() {
    let (line, col, _) = type_error("point {\n  pos = a.pos + seed.xy;\n}");
    assert_eq!((line, col), (2, 15));
    let (line, col, msg) = type_error("point {\n  alpha = frobnicate;\n}");
    assert_eq!((line, col), (2, 11));
    assert!(msg.contains("frobnicate"));
    let (line, col, _) = type_error("point {\n  pos = mix(a.pos, b.pos);\n}");
    assert_eq!((line, col), (2, 9));
    let (line, col, _) = type_error("point {\n  pos = seed.xy;\n}");
    assert_eq!((line, col), (2, 3));
    let (line, col, _) = type_error("timeline {\n  wait seed.x;\n}");
    assert_eq!((line, col), (2, 8));
    let (line, _, _) = type_error("timeline {\n  wait a.pos.x;\n}");
    assert_eq!(line, 2);
    let (line, _, _) = type_error("point {\n\n  alpha = nosuch(1);\n}");
    assert_eq!(line, 3);
    let (line, _, _) = type_error("point {\n  pos = vec3(1, 2);\n}");
    assert_eq!(line, 2);
    let (line, _, _) = type_error("point {\n  alpha = a.pos.w;\n}");
    assert_eq!(line, 2);
    let (line, _, _) = type_error("fn f(x) = x;\nfn f(y) = y;");
    assert_eq!(line, 2);
    type_error("point { alpha = vec2(1, 2) + vec3(1, 2, 3); }");
    type_error("point { alpha = a.pos; }");
    type_error("point { pos = a.pos; alpha = f(1); }");
    type_error("param swirl = 1; timeline { set swirl = vec3(1, 2, 3); }");
    type_error("timeline { set density = vec3(1, 2, 3); }");
    type_error("timeline { set nothing = 1; }");
    type_error("timeline { wait vec2(1, 2); }");
    type_error("param position = 1;");
    type_error("param x = 1; param x = 2;");
}

#[test]
fn parse_errors_carry_positions() {
    assert_eq!(parse_error("point {\n  pos = ;\n}"), (2, 9));
    assert_eq!(parse_error("point { pos = 1 }"), (1, 17));
    assert_eq!(
        parse_error("timeline { morph \"x\" over 1 ease bogus; }"),
        (1, 34)
    );
    assert_eq!(parse_error("point { alpha = \"oops; }"), (1, 17));
    assert_eq!(parse_error("point { alpha = 1 $ 2; }"), (1, 19));
    assert_eq!(parse_error("/* never closed"), (1, 1));
    assert_eq!(parse_error("point { } point { }"), (1, 11));
    assert_eq!(parse_error("param = 1;"), (1, 7));
    assert_eq!(parse_error("point { velocity = 1; }"), (1, 9));
}

#[test]
fn limits() {
    let params = |n: usize| -> String { (0..n).map(|i| format!("param p{i} = {i};\n")).collect() };
    let ok = compile(&params(8)).unwrap();
    assert_eq!(ok.params.len(), 8);
    assert!(is_limit(&params(9)));
    assert!(is_limit("fn f(x) = f(x);\npoint { alpha = f(1); }"));
    assert!(is_limit("fn f(x) = f(x);"));
    assert!(is_limit("fn f(x) = g(x); fn g(x) = h(x); fn h(x) = f(x);"));
    assert!(is_limit("fn quintic(x) = quintic(x) + 1;"));
    let chain = |n: usize| -> String {
        let mut s = String::new();
        for i in 1..n {
            s.push_str(&format!("fn f{i}(x) = f{}(x) + 1;\n", i + 1));
        }
        s.push_str(&format!("fn f{n}(x) = x;\npoint {{ alpha = f1(0); }}"));
        s
    };
    let c = compile(&chain(30)).unwrap();
    let out = run_with(&chain(30), entry()).1;
    assert!(!c.point.code.is_empty());
    assert_eq!(out[2][3], 29.0);
    assert!(is_limit(&chain(40)));
    let live_lets = |n: usize| -> String {
        let mut s = String::from("point {\n");
        for i in 0..n {
            s.push_str(&format!("  let v{i} = noise(a.pos + {i}.5);\n"));
        }
        let sum = (0..n)
            .map(|i| format!("v{i}"))
            .collect::<Vec<_>>()
            .join(" + ");
        let prod = (0..n)
            .map(|i| format!("v{i} * s"))
            .collect::<Vec<_>>()
            .join(" + ");
        s.push_str(&format!("  let s = sin({sum});\n  alpha = {prod};\n}}"));
        s
    };
    compile(&live_lets(8)).unwrap();
    assert!(is_limit(&live_lets(20)));
}

#[test]
fn timeline_statement_tree() {
    let src = r#"
        param swirl = 1.6;
        param k = 2 * PI;
        param offs = vec3(1, 2, 3);
        param twice = swirl * 2;
        timeline {
          load "ring";
          wait 0.5;
          set swirl = 2;
          set position = vec3(1, 2, 3);
          set scale = 2;
          set density = swirl * 3;
          tween swirl to swirl * 2 over 1 ease quintic;
          tween offs to vec3(0, 0, 1) over 2;
          morph "diamond" over 3.2 ease smooth;
          morph "plain" over 1;
          par { { wait 1; } { signal "beat"; } }
          spawn { await "beat"; }
          repeat 3 { speed 0.5; }
          bind rotation = vec3(0, 30 * time, 0);
          bind morph "b" = 0.5 + 0.25 * sin(TAU * time / 2);
          loop { wait time + 1; }
        }
    "#;
    let c = compile(src).unwrap();
    assert_eq!(c.params.len(), 4);
    assert_eq!(c.params[0].default, [1.6; 4]);
    assert_eq!(c.params[1].default, [TAU; 4]);
    assert_eq!(c.params[2].ty, Ty::Vec3);
    assert_eq!(c.params[2].default, [1.0, 2.0, 3.0, 0.0]);
    assert_eq!(c.params[3].default, [1.6f32 * 2.0; 4]);
    let mut p = [[0.0f32; 4]; 8];
    for (slot, d) in p.iter_mut().zip(&c.params) {
        *slot = d.default;
    }
    let ev = |e: &Expr| e.eval(&p, 0.0).unwrap();
    let [load, wait, set_a, set_pos, set_scale, set_density, tween_a, tween_b, morph_a, morph_b, par, spawn, repeat, bind_rot, bind_morph, lp] =
        c.timeline.as_slice()
    else {
        panic!("expected 16 statements, got {}", c.timeline.len());
    };
    assert_eq!(*load, Stmt::Load("ring".into()));
    let Stmt::Wait(w) = wait else {
        panic!("{wait:?}")
    };
    assert_eq!(ev(w), [0.5; 4]);
    let Stmt::Set { target, value } = set_a else {
        panic!("{set_a:?}")
    };
    assert_eq!(*target, Target::Param(0));
    assert_eq!(ev(value), [2.0; 4]);
    let Stmt::Set { target, value } = set_pos else {
        panic!("{set_pos:?}")
    };
    assert_eq!(*target, Target::Position);
    assert_eq!(ev(value)[..3], [1.0, 2.0, 3.0]);
    let Stmt::Set { target, value } = set_scale else {
        panic!("{set_scale:?}")
    };
    assert_eq!(*target, Target::Scale);
    assert_eq!(ev(value)[0], 2.0);
    let Stmt::Set { target, value } = set_density else {
        panic!("{set_density:?}")
    };
    assert_eq!(*target, Target::Density);
    assert_eq!(ev(value)[0], 1.6f32 * 3.0);
    let Stmt::Tween {
        target,
        to,
        duration,
        ease,
    } = tween_a
    else {
        panic!("{tween_a:?}")
    };
    assert_eq!(*target, Target::Param(0));
    assert_eq!(ev(to)[0], 3.2);
    assert_eq!(ev(duration)[0], 1.0);
    assert_eq!(*ease, Ease::Quintic);
    // The end value reads the parameter, so it follows the parameter's current value.
    let mut q = p;
    q[0] = [5.0; 4];
    assert_eq!(to.eval(&q, 0.0).unwrap()[0], 10.0);
    let Stmt::Tween {
        target,
        to,
        duration,
        ease,
    } = tween_b
    else {
        panic!("{tween_b:?}")
    };
    assert_eq!(*target, Target::Param(2));
    assert_eq!(ev(to)[..3], [0.0, 0.0, 1.0]);
    assert_eq!(ev(duration)[0], 2.0);
    assert_eq!(*ease, Ease::Linear);
    let Stmt::Morph {
        target,
        duration,
        ease,
    } = morph_a
    else {
        panic!("{morph_a:?}")
    };
    assert_eq!(target, "diamond");
    assert_eq!(ev(duration)[0], 3.2);
    assert_eq!(*ease, Ease::Smooth);
    let Stmt::Morph {
        target,
        duration,
        ease,
    } = morph_b
    else {
        panic!("{morph_b:?}")
    };
    assert_eq!(target, "plain");
    assert_eq!(ev(duration)[0], 1.0);
    assert_eq!(*ease, Ease::Linear);
    let Stmt::Par(branches) = par else {
        panic!("{par:?}")
    };
    assert_eq!(branches.len(), 2);
    let [Stmt::Wait(one)] = branches[0].as_slice() else {
        panic!("{:?}", branches[0])
    };
    assert_eq!(ev(one)[0], 1.0);
    assert_eq!(branches[1], vec![Stmt::Signal("beat".into())]);
    assert_eq!(*spawn, Stmt::Spawn(vec![Stmt::Await("beat".into())]));
    let Stmt::Repeat { count, body } = repeat else {
        panic!("{repeat:?}")
    };
    assert_eq!(ev(count)[0], 3.0);
    let [Stmt::Speed(s)] = body.as_slice() else {
        panic!("{body:?}")
    };
    assert_eq!(ev(s)[0], 0.5);
    let Stmt::Bind { target, value } = bind_rot else {
        panic!("{bind_rot:?}")
    };
    assert_eq!(*target, Target::Rotation);
    assert_eq!(value.eval(&p, 2.0).unwrap()[..3], [0.0, 60.0, 0.0]);
    let Stmt::BindMorph { target, t } = bind_morph else {
        panic!("{bind_morph:?}")
    };
    assert_eq!(target, "b");
    assert!((t.eval(&p, 0.5).unwrap()[0] - (0.5 + 0.25 * (TAU * 0.25).sin())).abs() < 1e-6);
    let Stmt::Loop(body) = lp else {
        panic!("{lp:?}")
    };
    let [Stmt::Wait(e)] = body.as_slice() else {
        panic!("{body:?}")
    };
    assert_eq!(e.eval(&p, 2.5).unwrap()[0], 3.5);
    // Timeline expressions use plain constants: no pool, no `ldc`.
    for expr in [w, one, e] {
        isa::validate_program(&expr.code).unwrap();
        assert!(isa::split_constants(&expr.code).unwrap().1.len() >= 4);
    }
}

#[test]
fn param_defaults_evaluate_at_compile_time() {
    let c = compile("param k = 2 * PI; param m = k + 1; param v = vec2(m, 2) * 2;").unwrap();
    assert_eq!(c.params[0].default, [TAU; 4]);
    assert_eq!(c.params[1].default, [TAU + 1.0; 4]);
    assert_eq!(c.params[2].ty, Ty::Vec2);
    assert_eq!(c.params[2].default, [(TAU + 1.0) * 2.0, 4.0, 0.0, 0.0]);
    type_error("param a = b; param b = 1;");
    type_error("param a = t;");
    type_error("param a = a.pos;");
}

#[test]
fn unknown_ease_is_a_parse_error() {
    assert_eq!(
        parse_error("param s = 1; timeline { tween s to 2 over 1 ease wobble; }"),
        (1, 50)
    );
    let c = compile("param s = 1; timeline { tween s to 2 over 1 ease back; }").unwrap();
    assert!(matches!(
        &c.timeline[0],
        Stmt::Tween {
            ease: Ease::Back,
            ..
        }
    ));
}

#[test]
fn lexer_positions_numbers_and_comments() {
    let toks = lex("a\n  /* x\n y */ b // tail\n.5 1e-3 2.5e+2 1.").unwrap();
    let pos: Vec<(u32, u32)> = toks.iter().map(|t| (t.line, t.col)).collect();
    assert_eq!(pos[0], (1, 1));
    assert_eq!(pos[1], (3, 7));
    assert_eq!(toks[2].kind, TokenKind::Number(0.5));
    assert_eq!(toks[3].kind, TokenKind::Number(1e-3));
    assert_eq!(toks[4].kind, TokenKind::Number(250.0));
    assert_eq!(toks[5].kind, TokenKind::Number(1.0));
    assert_eq!(toks[6].kind, TokenKind::Sym("."));
    assert_eq!(toks[7].kind, TokenKind::Eof);
    let out = run("point { alpha = .5 + 1e-3 * 2; /* c */ } // end");
    assert_eq!(out[2][3], 0.5f32 + 1e-3f32 * 2.0);
}

#[test]
fn every_compiled_program_is_valid_isa_and_wgsl() {
    for src in [
        "point { pos = a.pos; normal = b.normal; color = vec3(1, 0, 0); alpha = t; size = 3; }",
        "point { size *= 0.5; pos += seed.xyz * 0.1; }",
        "param s = 2; point { let q = noise(a.pos * s + time); pos = a.pos + normalize(curl(a.pos)) * q; }",
        "point { color = hash(a.pos).xyz; alpha = hash(b.pos).w; }",
        "point { pos = rotate_y(a.pos, t * TAU) + rotate(b.pos, vec3(0, 0, 1), u_atom + u_point); }",
        "point { alpha = select(1, 0, a.pos.x > 0) * (a.pos.y <= 1); }",
    ] {
        let c = compile_valid(src);
        assert!(!c.point.code.is_empty(), "{src}");
        assert_eq!(c.point.shape_hash, isa::shape_hash(&c.point.code));
        let (shape, pool) = isa::split_constants(&c.point.code).unwrap();
        assert_eq!(shape, c.point.code, "code is already the shape program");
        assert!(pool.is_empty(), "no literal may remain in code");
    }
    compile_valid(R_PROGRAM);
}

#[test]
fn bind_statements() {
    let c = compile(
        "timeline { bind rotation = vec3(0, 30 * time, 0); bind morph \"b\" = 0.5 + 0.25 * sin(TAU * time / 2); }",
    )
    .unwrap();
    let params = [[0.0f32; 4]; 8];
    let [Stmt::Bind { target, value }, Stmt::BindMorph { target: id, t }] = c.timeline.as_slice()
    else {
        panic!("{:?}", c.timeline)
    };
    assert_eq!(*target, Target::Rotation);
    assert_eq!(value.eval(&params, 0.5).unwrap()[..3], [0.0, 15.0, 0.0]);
    assert_eq!(id, "b");
    let want = 0.5f32 + 0.25 * (TAU * 0.25).sin();
    assert!((t.eval(&params, 0.5).unwrap()[0] - want).abs() < 1e-6);
    let (line, _, _) = type_error("timeline {\n  bind morph \"b\" = vec3(1);\n}");
    assert_eq!(line, 2);
    let (_, _, msg) = type_error("timeline { bind nope = 1; }");
    assert!(msg.contains("nope"), "{msg}");
    type_error("param morph = 1;");
    type_error("param s = 1; timeline { bind s = vec3(1, 2, 3); }");
}
