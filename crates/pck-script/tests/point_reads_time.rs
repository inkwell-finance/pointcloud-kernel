//! Point-program `reads_time` detection: distinguishes genuine `r7.y` (`time`) reads from
//! timeline-only `time`, other `r7` lanes (`t`, `u_atom`, `u_point`), and shadowed identifiers.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_script::compile;

#[test]
fn point_reads_time_is_false_when_time_is_absent_or_shadowed() {
    let cases = [
        ("empty", ""),
        (
            "timeline_only_time",
            "timeline { bind position = vec3(time, 0, 0); }",
        ),
        (
            "other_r7_lanes_and_inputs",
            "point { pos = a.pos + seed.xyz * t + vec3(u_atom, u_point, 0.0); }",
        ),
        (
            "shadowed_param_time",
            "param time = 1.0; point { color = vec3(time); }",
        ),
        (
            "shadowed_let_time",
            "point { let time = 0.5; color = vec3(time); }",
        ),
        (
            "shadowed_fn_param_time",
            "fn f(time) = time; point { color = vec3(f(0.5)); }",
        ),
    ];

    for (name, src) in cases {
        let compiled = compile(src).unwrap();
        assert!(
            !compiled.point.reads_time,
            "case `{name}` unexpectedly marked reads_time = true"
        );
    }
}

#[test]
fn point_reads_time_is_true_for_direct_let_helper_and_arg_uses() {
    let cases = [
        (
            "direct_time",
            "point { pos = a.pos + vec3(0.0, sin(time) * 0.1, 0.0); }",
        ),
        (
            "let_binding_reads_time",
            "point { let x = time; pos = a.pos + vec3(x, 0.0, 0.0); }",
        ),
        (
            "helper_fn_reads_time",
            "fn f() = sin(time); point { pos = a.pos + vec3(0.0, f(), 0.0); }",
        ),
        (
            "fn_arg_passes_time",
            "fn g(x) = x * 2.0; point { pos = a.pos + vec3(g(time), 0.0, 0.0); }",
        ),
        (
            "unused_let_still_reads_time",
            "point { let unused = time; pos = a.pos; }",
        ),
    ];

    for (name, src) in cases {
        let compiled = compile(src).unwrap();
        assert!(
            compiled.point.reads_time,
            "case `{name}` unexpectedly marked reads_time = false"
        );
    }
}
