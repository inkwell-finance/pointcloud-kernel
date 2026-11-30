//! WGSL generation from the op table: helper library, interpreter and JIT body.

use super::wgsl_strict::WGSL_STRICT;
use super::{decode, is_halt, is_ldc, reg_words, validate_program, MathProfile, OpInfo, OPS};
use crate::abi::{VM_MAX_STEPS, VM_REGS};
use crate::error::CoreError;

const FAST_SPLIT_MARKER: &str = "// --- PCK_FAST_HELPERS ---";

/// Marker prefix emitted by [`wgsl_jit_scalar`] so shader builders select scalarized locals.
pub const WGSL_JIT_SCALAR_MARKER: &str = "// scalar-jit\n";

/// Standalone `FastGpu` WGSL helpers used by the op expressions (and direct `naga` tests).
/// Must be concatenated after `hash::WGSL` (calls `pcg3d` and `unit_f32`).
pub const WGSL_HELPERS: &str = r#"
fn pck_safe(v: vec4<f32>) -> vec4<f32> {
    return select(v, vec4<f32>(1e-20), abs(v) < vec4<f32>(1e-20));
}

fn pck_lerp(a: f32, b: f32, t: f32) -> f32 {
    return a + (b - a) * t;
}

fn pck_lattice(c: vec3<u32>) -> f32 {
    return unit_f32(pcg3d(c).x) * 2.0 - 1.0;
}

fn pck_lattice_coord(fl: f32) -> u32 {
    let bits = bitcast<u32>(fl);
    let exp = (bits >> 23u) & 0xffu;
    if (exp >= 182u) {
        return 0u;
    }
    if (exp < 158u) {
        return bitcast<u32>(i32(fl));
    }
    let m = (bits & 0x007fffffu) | 0x00800000u;
    let u = m << (exp - 150u);
    return select(u, 0u - u, (bits >> 31u) != 0u);
}

fn pck_lattice_vec(fl: vec3<f32>) -> vec3<u32> {
    return vec3<u32>(
        pck_lattice_coord(fl.x),
        pck_lattice_coord(fl.y),
        pck_lattice_coord(fl.z));
}

fn pck_value_noise(p: vec3<f32>) -> f32 {
    let fl = floor(p);
    let f = p - fl;
    let i = pck_lattice_vec(fl);
    let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let x00 = pck_lerp(pck_lattice(i + vec3<u32>(0u, 0u, 0u)), pck_lattice(i + vec3<u32>(1u, 0u, 0u)), w.x);
    let x10 = pck_lerp(pck_lattice(i + vec3<u32>(0u, 1u, 0u)), pck_lattice(i + vec3<u32>(1u, 1u, 0u)), w.x);
    let x01 = pck_lerp(pck_lattice(i + vec3<u32>(0u, 0u, 1u)), pck_lattice(i + vec3<u32>(1u, 0u, 1u)), w.x);
    let x11 = pck_lerp(pck_lattice(i + vec3<u32>(0u, 1u, 1u)), pck_lattice(i + vec3<u32>(1u, 1u, 1u)), w.x);
    let y0 = pck_lerp(x00, x10, w.y);
    let y1 = pck_lerp(x01, x11, w.y);
    return pck_lerp(y0, y1, w.z);
}

fn pck_noise_grad(p: vec3<f32>) -> vec3<f32> {
    let fl = floor(p);
    let f = p - fl;
    let i = pck_lattice_vec(fl);
    let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let q = f * (f - 1.0);
    let dw = 30.0 * q * q;
    let c000 = pck_lattice(i + vec3<u32>(0u, 0u, 0u));
    let c100 = pck_lattice(i + vec3<u32>(1u, 0u, 0u));
    let c010 = pck_lattice(i + vec3<u32>(0u, 1u, 0u));
    let c110 = pck_lattice(i + vec3<u32>(1u, 1u, 0u));
    let c001 = pck_lattice(i + vec3<u32>(0u, 0u, 1u));
    let c101 = pck_lattice(i + vec3<u32>(1u, 0u, 1u));
    let c011 = pck_lattice(i + vec3<u32>(0u, 1u, 1u));
    let c111 = pck_lattice(i + vec3<u32>(1u, 1u, 1u));
    let ax0 = pck_lerp(c100 - c000, c110 - c010, w.y);
    let ax1 = pck_lerp(c101 - c001, c111 - c011, w.y);
    let bx0 = pck_lerp(c010 - c000, c110 - c100, w.x);
    let bx1 = pck_lerp(c011 - c001, c111 - c101, w.x);
    let cz0 = pck_lerp(c001 - c000, c101 - c100, w.x);
    let cz1 = pck_lerp(c011 - c010, c111 - c110, w.x);
    return vec3<f32>(
        dw.x * pck_lerp(ax0, ax1, w.z),
        dw.y * pck_lerp(bx0, bx1, w.z),
        dw.z * pck_lerp(cz0, cz1, w.y));
}

fn pck_mod1(a: f32, b: f32) -> f32 {
    let ab = bitcast<u32>(a);
    let bb = bitcast<u32>(b);
    let ax = ab & 0x7fffffffu;
    let bx = bb & 0x7fffffffu;
    if (ax >= 0x7f800000u || bx >= 0x7f800000u) {
        return bitcast<f32>(0x7fc00000u);
    }
    let fb = select(1e-20, -1e-20, b < 0.0);
    let d = select(b, fb, abs(b) < 1e-20);
    let ad = bitcast<u32>(d) & 0x7fffffffu;
    var r = 0.0;
    if (ax < ad) {
        if (ax != 0u) {
            r = a;
        }
    } else {
        let ex = i32(ax >> 23u);
        let ed = i32(ad >> 23u);
        var mx = (ax & 0x007fffffu) | 0x00800000u;
        let md = (ad & 0x007fffffu) | 0x00800000u;
        let steps = ex - ed;
        for (var k = 0; k < steps; k = k + 1) {
            if (mx >= md) {
                mx = mx - md;
            }
            mx = mx << 1u;
        }
        if (mx >= md) {
            mx = mx - md;
        }
        if (mx != 0u) {
            let mag = f32(mx) * bitcast<f32>(u32(ed - 23) << 23u);
            r = select(mag, -mag, (ab >> 31u) != 0u);
        }
    }
    if (r != 0.0 && ((r < 0.0) != (d < 0.0))) {
        r = r + d;
    }
    if (abs(r) >= abs(d)) {
        r = r - d;
    }
    if (r == 0.0) {
        return 0.0;
    }
    return r;
}

fn pck_mod(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(pck_mod1(a.x, b.x), pck_mod1(a.y, b.y), pck_mod1(a.z, b.z), pck_mod1(a.w, b.w));
}

fn pck_atan2(y: vec4<f32>, x: vec4<f32>) -> vec4<f32> {
    let z = vec4<f32>(0.0);
    let safe_x = select(x, vec4<f32>(1.0), (y == z) & (x == z));
    return atan2(y, safe_x);
}

fn pck_hash4(v: vec3<f32>) -> vec4<f32> {
    let h = pcg3d(bitcast<vec3<u32>>(v));
    let g = pcg3d(h);
    return vec4<f32>(unit_f32(h.x), unit_f32(h.y), unit_f32(h.z), unit_f32(g.x));
}
// --- PCK_FAST_HELPERS ---
fn pck_sin4(v: vec4<f32>) -> vec4<f32> {
    return sin(v);
}

fn pck_cos4(v: vec4<f32>) -> vec4<f32> {
    return cos(v);
}

fn pck_dot2(a: vec3<f32>, b: vec3<f32>) -> f32 {
    return dot(a, b);
}

fn pck_cross(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    return cross(a, b);
}

fn pck_fast_unit_axis(axis: vec3<f32>) -> vec3<f32> {
    let bx = bitcast<u32>(axis.x) & 0x7fffffffu;
    let by = bitcast<u32>(axis.y) & 0x7fffffffu;
    let bz = bitcast<u32>(axis.z) & 0x7fffffffu;
    if (bx >= 0x7f800000u || by >= 0x7f800000u || bz >= 0x7f800000u) {
        let n = bitcast<f32>(0x7fc00000u);
        return vec3<f32>(n, n, n);
    }
    let m = max(abs(axis.x), max(abs(axis.y), abs(axis.z)));
    let em = bitcast<u32>(m) >> 23u;
    if (em == 0u) {
        return axis / 1e-20;
    }
    let exp = clamp(254u - em, 1u, 253u);
    let scale = bitcast<f32>(exp << 23u);
    let inv_scale = bitcast<f32>((254u - exp) << 23u);
    let s = axis * scale;
    let l = length(s);
    if (l * inv_scale < 1e-20) {
        return axis / 1e-20;
    }
    return s / l;
}

fn pck_rotate(v: vec3<f32>, axis: vec3<f32>, angle: f32) -> vec3<f32> {
    let k = pck_fast_unit_axis(axis);
    let s = sin(angle);
    let c = cos(angle);
    return v * c + cross(k, v) * s + k * (dot(k, v) * (1.0 - c));
}

fn pck_lattice3(c: vec3<u32>) -> vec3<f32> {
    let h = pcg3d(c);
    return vec3<f32>(unit_f32(h.x), unit_f32(h.y), unit_f32(h.z)) * 2.0 - vec3<f32>(1.0);
}

fn pck_curl(p: vec3<f32>) -> vec3<f32> {
    let fl = floor(p);
    let f = p - fl;
    let i = pck_lattice_vec(fl);
    let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let q = f * (f - 1.0);
    let dw = 30.0 * q * q;
    let c000 = pck_lattice3(i + vec3<u32>(0u, 0u, 0u));
    let c100 = pck_lattice3(i + vec3<u32>(1u, 0u, 0u));
    let c010 = pck_lattice3(i + vec3<u32>(0u, 1u, 0u));
    let c110 = pck_lattice3(i + vec3<u32>(1u, 1u, 0u));
    let c001 = pck_lattice3(i + vec3<u32>(0u, 0u, 1u));
    let c101 = pck_lattice3(i + vec3<u32>(1u, 0u, 1u));
    let c011 = pck_lattice3(i + vec3<u32>(0u, 1u, 1u));
    let c111 = pck_lattice3(i + vec3<u32>(1u, 1u, 1u));
    let ax0 = mix(c100 - c000, c110 - c010, w.y);
    let ax1 = mix(c101 - c001, c111 - c011, w.y);
    let g_x = dw.x * mix(ax0, ax1, w.z);
    let bx0 = mix(c010 - c000, c110 - c100, w.x);
    let bx1 = mix(c011 - c001, c111 - c101, w.x);
    let g_y = dw.y * mix(bx0, bx1, w.z);
    let cz0 = mix(c001 - c000, c101 - c100, w.x);
    let cz1 = mix(c011 - c010, c111 - c110, w.x);
    let g_z = dw.z * mix(cz0, cz1, w.y);
    return vec3<f32>(g_y.z - g_z.y, g_z.x - g_x.z, g_x.y - g_y.x);
}
"#;

/// Returns the WGSL helper library for the given [`MathProfile`].
/// Must be concatenated after `hash::WGSL`.
pub fn wgsl_helpers(profile: MathProfile) -> String {
    match profile {
        MathProfile::FastGpu => WGSL_HELPERS.to_owned(),
        MathProfile::StrictDeterministic => {
            let common = WGSL_HELPERS
                .split_once(FAST_SPLIT_MARKER)
                .map_or(WGSL_HELPERS, |(c, _)| c);
            format!("{common}{WGSL_STRICT}")
        }
    }
}

/// One instruction block. `regs` are WGSL index or scalar-var expressions for A..D, `u` the
/// WGSL `u32` expressions of the immediates; `dst` is the destination index or var expression.
fn block(
    op: &OpInfo,
    dst: &str,
    regs: [&str; 4],
    u: &[String],
    indent: &str,
    array_access: bool,
) -> String {
    let reg_expr = |r: &str| {
        if array_access {
            format!("(*r)[{r}]")
        } else {
            r.to_owned()
        }
    };
    let mut s = String::new();
    let names = ["A", "B", "C", "D"];
    for (name, idx) in names.iter().zip(regs).take(usize::from(op.operands)) {
        s.push_str(&format!("{indent}let {name} = {};\n", reg_expr(idx)));
    }
    for (k, expr) in u.iter().enumerate().take(usize::from(op.imm_words)) {
        if op.pool_imms {
            // The immediate is a constant-pool slot: bind the slot's x word, like `ldc` lane 0.
            s.push_str(&format!(
                "{indent}let U{k}: u32 = words[pool_base + 4u * ({expr})];\n"
            ));
        } else {
            s.push_str(&format!("{indent}let U{k}: u32 = {expr};\n"));
        }
        s.push_str(&format!("{indent}let I{k}: f32 = bitcast<f32>(U{k});\n"));
    }
    let dst_expr = reg_expr(dst);
    if is_ldc(op) {
        let lane = |k: u32| format!("bitcast<f32>(words[pool_base + 4u * U0 + {k}u])");
        s.push_str(&format!(
            "{indent}{dst_expr} = vec4<f32>({}, {}, {}, {});\n",
            lane(0),
            lane(1),
            lane(2),
            lane(3)
        ));
    } else {
        s.push_str(&format!("{indent}{dst_expr} = {};\n", op.wgsl));
    }
    s
}

/// Generates `fn pck_vm(pc, len, r)`: a bounded interpreter with one `case` per [`OPS`] row.
pub fn wgsl_vm() -> String {
    let mask = VM_REGS - 1;
    let mut s = format!(
        "fn pck_vm(pc: u32, len: u32, pool_base: u32, r: ptr<function, array<vec4<f32>, {VM_REGS}>>) {{\n\
         \x20   var i = pc;\n\
         \x20   let end = pc + len;\n\
         \x20   for (var iter = 0u; iter < {VM_MAX_STEPS}u; iter = iter + 1u) {{\n\
         \x20       if (i >= end) {{ return; }}\n\
         \x20       let w0 = words[i];\n\
         \x20       let dst = (w0 >> 8u) & {mask}u;\n\
         \x20       let ia = (w0 >> 16u) & {mask}u;\n\
         \x20       let ib = (w0 >> 24u) & {mask}u;\n\
         \x20       switch (w0 & 255u) {{\n"
    );
    for op in OPS {
        if is_halt(op) {
            s.push_str(&format!("            case {}u: {{ return; }}\n", op.code));
            continue;
        }
        let rw = reg_words(op);
        let ic = format!("w1 & {mask}u");
        let id = format!("(w1 >> 8u) & {mask}u");
        let u: Vec<String> = (0..usize::from(op.imm_words))
            .map(|k| format!("words[i + {}u]", rw + k))
            .collect();
        s.push_str(&format!("            case {}u: {{\n", op.code));
        if op.operands >= 3 {
            s.push_str("                let w1 = words[i + 1u];\n");
        }
        s.push_str(&block(
            op,
            "dst",
            ["ia", "ib", &ic, &id],
            &u,
            "                ",
            true,
        ));
        s.push_str(&format!(
            "                i = i + {}u;\n            }}\n",
            rw + usize::from(op.imm_words)
        ));
    }
    s.push_str("            default: { return; }\n        }\n    }\n}\n");
    s
}

/// Generates the straight-line body for `words`, to be pasted into
/// `fn point_program(r: ptr<function, array<vec4<f32>, 32>>, object_index: u32) { ... }`.
/// The body needs `r` and a `pool_base: u32` (word offset of the object's constant pool in
/// `words`) in scope.
pub fn wgsl_jit(words: &[u32]) -> Result<String, CoreError> {
    validate_program(words)?;
    let mut s = String::new();
    let mut pc = 0;
    while pc < words.len() {
        let (ins, next) = decode(words, pc)?;
        pc = next;
        if is_halt(ins.op) {
            break;
        }
        let reg = |k: usize| format!("{}u", ins.regs[k]);
        let u: Vec<String> = ins.imm.iter().map(|w| format!("0x{w:08x}u")).collect();
        s.push_str("    {\n");
        s.push_str(&block(
            ins.op,
            &format!("{}u", ins.dst),
            [&reg(0), &reg(1), &reg(2), &reg(3)],
            &u,
            "        ",
            true,
        ));
        s.push_str("    }\n");
    }
    Ok(s)
}

/// Generates a scalarized straight-line body for `words` with zero `array<vec4<f32>, 32>`
/// register-file spill and selective `params` loads, for `point_program_eval(...) -> JitOut`.
pub fn wgsl_jit_scalar(words: &[u32]) -> Result<String, CoreError> {
    validate_program(words)?;
    let mut instrs = Vec::new();
    let mut pc = 0;
    while pc < words.len() {
        let (ins, next) = decode(words, pc)?;
        pc = next;
        if is_halt(ins.op) {
            break;
        }
        instrs.push(ins);
    }
    let mut referenced = [false; 32];
    let mut read_before_write = [false; 32];
    let mut written = [false; 32];
    for ins in &instrs {
        for &r in ins.regs.iter().take(usize::from(ins.op.operands)) {
            let idx = usize::from(r);
            referenced[idx] = true;
            if !written[idx] {
                read_before_write[idx] = true;
            }
        }
        let dst = usize::from(ins.dst);
        referenced[dst] = true;
        written[dst] = true;
    }

    let mut s = String::from(WGSL_JIT_SCALAR_MARKER);
    s.push_str("    var r0 = vec4<f32>(a.pos, point_size);\n");
    s.push_str("    var r1 = vec4<f32>(a.normal, 0.0);\n");
    s.push_str("    var r2 = a.color;\n");
    for k in 3..32 {
        if !referenced[k] {
            continue;
        }
        if read_before_write[k] {
            match k {
                3 => s.push_str("    var r3 = vec4<f32>(b.pos, 1.0);\n"),
                4 => s.push_str("    var r4 = vec4<f32>(b.normal, 0.0);\n"),
                5 => s.push_str("    var r5 = b.color;\n"),
                6 => s.push_str("    var r6 = seed;\n"),
                7 => s.push_str("    var r7 = vec4<f32>(anim_xy, ident_u, u);\n"),
                8..=15 => s.push_str(&format!(
                    "    var r{k} = objects[object_index].params[{}u];\n",
                    k - 8
                )),
                _ => s.push_str(&format!("    var r{k} = vec4<f32>(0.0);\n")),
            }
        } else {
            s.push_str(&format!("    var r{k}: vec4<f32>;\n"));
        }
    }
    for ins in &instrs {
        let reg = |k: usize| format!("r{}", ins.regs[k]);
        let u: Vec<String> = ins.imm.iter().map(|w| format!("0x{w:08x}u")).collect();
        s.push_str("    {\n");
        s.push_str(&block(
            ins.op,
            &format!("r{}", ins.dst),
            [&reg(0), &reg(1), &reg(2), &reg(3)],
            &u,
            "        ",
            false,
        ));
        s.push_str("    }\n");
    }
    s.push_str("    return JitOut(r0, r1, r2);\n");
    Ok(s)
}
