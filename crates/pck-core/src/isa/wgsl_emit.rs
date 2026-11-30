//! Lane-narrowed SSA WGSL emitter: scalarized body and 3-stage hoisted declarations.

use super::wgsl_ssa::{SsaNode, SsaProgram, ValId};
use crate::error::CoreError;
use std::fmt::Write as _;

/// Marker prefix emitted by [`wgsl_jit_scalar`] so shader builders select scalarized locals.
pub const WGSL_JIT_SCALAR_MARKER: &str = "// scalar-jit\n";

/// Marker prefix emitted by [`wgsl_jit_staged`] so shader builders select 3-stage hoisted WGSL.
pub const WGSL_JIT_STAGED_MARKER: &str = "// staged-jit ";

/// Parsed header and top-level WGSL declarations produced by [`wgsl_jit_staged`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagedWgsl {
    /// True when `struct ObjHoist` and `fn point_program_obj` are emitted.
    pub has_obj: bool,
    /// True when `struct LeafHoist` and `fn point_program_leaf` are emitted.
    pub has_leaf: bool,
    /// True when no live lane reads surface `b` (`r3.xyz`, `r4.xyz`, `r5`), so `b` sampling can be
    /// skipped.
    pub skip_b: bool,
    /// Complete top-level WGSL struct and function declarations following the marker header line.
    pub decls: String,
}

/// Parses a [`wgsl_jit_staged`] output string back into its flags and WGSL declarations.
pub fn parse_wgsl_staged(body: &str) -> Option<StagedWgsl> {
    let rest = body.strip_prefix(WGSL_JIT_STAGED_MARKER)?;
    let (header, decls) = rest.split_once('\n')?;
    let header = header.strip_suffix('\r').unwrap_or(header);
    let (mut has_obj, mut has_leaf, mut skip_b) = (None, None, None);
    for token in header.split_ascii_whitespace() {
        let (k, v) = token.split_once('=')?;
        let flag = match v {
            "0" => false,
            "1" => true,
            _ => return None,
        };
        match k {
            "obj" if has_obj.is_none() => has_obj = Some(flag),
            "leaf" if has_leaf.is_none() => has_leaf = Some(flag),
            "skip_b" if skip_b.is_none() => skip_b = Some(flag),
            _ => return None,
        }
    }
    Some(StagedWgsl {
        has_obj: has_obj?,
        has_leaf: has_leaf?,
        skip_b: skip_b?,
        decls: decls.to_owned(),
    })
}

/// Generates a lane-narrowed SSA function body for `words`, assuming the `point_program_eval`
/// parameter list `(a: SurfacePoint, b: SurfacePoint, point_size: f32, seed: vec4<f32>,
/// anim_xy: vec2<f32>, ident_u: f32, u: f32, object_index: u32, pool_base: u32) -> JitOut`.
pub fn wgsl_jit_scalar(words: &[u32]) -> Result<String, CoreError> {
    let prog = SsaProgram::lift(words)?;
    let mut out = String::from(WGSL_JIT_SCALAR_MARKER);
    for (id, node) in prog.nodes.iter().enumerate() {
        if node.mask != 0 {
            emit_node(&prog, id, EmitTarget::Scalar, &mut out);
        }
    }
    emit_jit_return(&prog, EmitTarget::Scalar, &mut out);
    Ok(out)
}

/// Generates 3-stage hoisted top-level WGSL declarations for `words`, prefixed by a
/// [`WGSL_JIT_STAGED_MARKER`] header line parsed by [`parse_wgsl_staged`].
pub fn wgsl_jit_staged(words: &[u32]) -> Result<String, CoreError> {
    let prog = SsaProgram::lift(words)?;
    let plan = prog.stage_plan();
    let has_obj = !prog.obj_exports.is_empty();
    let has_leaf = !prog.leaf_exports.is_empty();
    let skip_b = !prog.reads_b;

    let mut out = String::new();
    let _ = writeln!(
        out,
        "{WGSL_JIT_STAGED_MARKER}obj={} leaf={} skip_b={}",
        u8::from(has_obj),
        u8::from(has_leaf),
        u8::from(skip_b),
    );

    if has_obj {
        emit_hoist_struct("ObjHoist", &prog, &prog.obj_exports, &mut out);
        out.push_str("fn point_program_obj(object_index: u32, pool_base: u32) -> ObjHoist {\n");
        for &id in &plan.obj_nodes {
            emit_node(&prog, id, EmitTarget::Obj, &mut out);
        }
        emit_hoist_return("ObjHoist", &prog.obj_exports, &mut out);
        out.push_str("}\n\n");
    }

    if has_leaf {
        emit_hoist_struct("LeafHoist", &prog, &prog.leaf_exports, &mut out);
        out.push_str(
            "fn point_program_leaf(ident_u: f32, object_index: u32, pool_base: u32) -> LeafHoist {\n",
        );
        if plan.leaf_uses_obj {
            out.push_str("    let obj_hoist = pck_get_obj_hoist(object_index, pool_base);\n");
        }
        for &id in &plan.leaf_nodes {
            emit_node(&prog, id, EmitTarget::Leaf, &mut out);
        }
        emit_hoist_return("LeafHoist", &prog.leaf_exports, &mut out);
        out.push_str("}\n\n");
    }

    out.push_str(
        "fn point_program_eval_staged(\n\
         \x20   a: SurfacePoint,\n\
         \x20   b: SurfacePoint,\n\
         \x20   point_size: f32,\n\
         \x20   seed: vec4<f32>,\n\
         \x20   anim_xy: vec2<f32>,\n\
         \x20   ident_u: f32,\n\
         \x20   u: f32,\n\
         \x20   object_index: u32,\n\
         \x20   pool_base: u32,\n",
    );
    if has_leaf {
        out.push_str("    leaf_hoist: LeafHoist,\n");
    }
    out.push_str(") -> JitOut {\n");
    if plan.sample_uses_obj {
        out.push_str("    let obj_hoist = pck_get_obj_hoist(object_index, pool_base);\n");
    }
    for &id in &plan.sample_nodes {
        emit_node(&prog, id, EmitTarget::Sample, &mut out);
    }
    emit_jit_return(&prog, EmitTarget::Sample, &mut out);
    out.push_str("}\n");
    Ok(out)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EmitTarget {
    Scalar,
    Obj,
    Leaf,
    Sample,
}

const COMP: [char; 4] = ['x', 'y', 'z', 'w'];

fn wgsl_ty(width: usize) -> &'static str {
    ["f32", "f32", "vec2<f32>", "vec3<f32>", "vec4<f32>"][width.min(4)]
}

fn splat_lit(width: usize, lit: &str) -> String {
    if width == 1 {
        lit.to_owned()
    } else {
        format!("vec{width}<f32>({lit})")
    }
}

fn bit_f32(bits: u32) -> String {
    format!("bitcast<f32>(0x{bits:08x}u)")
}

fn pool_f32(slot: u32, lane: u32) -> String {
    if lane == 0 {
        format!("bitcast<f32>(words[pool_base + 4u * 0x{slot:08x}u])")
    } else {
        format!("bitcast<f32>(words[pool_base + 4u * 0x{slot:08x}u + {lane}u])")
    }
}

fn packed_pos(mask: u8, lane: u8) -> usize {
    usize::try_from((mask & ((1u8 << lane) - 1)).count_ones()).unwrap_or(0)
}

fn mask_swizzle(mask: u8) -> String {
    (0..4u8)
        .filter(|&l| (mask & (1u8 << l)) != 0)
        .map(|l| COMP[usize::from(l)])
        .collect()
}

fn pack_lanes(mask: u8, mut lane_fn: impl FnMut(u8) -> String) -> String {
    let parts: Vec<String> = (0..4u8)
        .filter(|&l| (mask & (1u8 << l)) != 0)
        .map(&mut lane_fn)
        .collect();
    if parts.len() == 1 {
        parts.into_iter().next().unwrap_or_else(|| "0.0".to_owned())
    } else {
        format!("vec{}<f32>({})", parts.len(), parts.join(", "))
    }
}

fn emit_hoist_struct(name: &str, prog: &SsaProgram, exports: &[usize], out: &mut String) {
    let _ = writeln!(out, "struct {name} {{");
    for (idx, &id) in exports.iter().enumerate() {
        let _ = writeln!(out, "    v{idx}: {},", wgsl_ty(prog.nodes[id].wgsl_width()));
    }
    out.push_str("}\n\n");
}

fn emit_hoist_return(name: &str, exports: &[usize], out: &mut String) {
    let fields: Vec<String> = exports.iter().map(|id| format!("s{id}")).collect();
    let _ = writeln!(out, "    return {name}({});", fields.join(", "));
}

fn emit_jit_return(prog: &SsaProgram, target: EmitTarget, out: &mut String) {
    let r0 = project_val(prog, prog.roots[0], 0b1111, false, target);
    let r1 = project_val(prog, prog.roots[1], 0b0111, false, target);
    let r2 = project_val(prog, prog.roots[2], 0b1111, false, target);
    let _ = writeln!(out, "    return JitOut({r0}, vec4<f32>({r1}, 0.0), {r2});");
}

fn node_ref(prog: &SsaProgram, id: usize, target: EmitTarget) -> String {
    if target == EmitTarget::Sample {
        if let Some(slot) = prog.leaf_export_slot[id] {
            return format!("leaf_hoist.v{slot}");
        }
    }
    if matches!(target, EmitTarget::Leaf | EmitTarget::Sample) {
        if let Some(slot) = prog.obj_export_slot[id] {
            return format!("obj_hoist.v{slot}");
        }
    }
    format!("s{id}")
}

fn entry_lane(reg: u8, lane: u8, target: EmitTarget) -> String {
    let c = COMP[usize::from(lane & 3)];
    let obj = matches!(target, EmitTarget::Obj | EmitTarget::Leaf);
    match (reg, lane) {
        (0, 0..=2) => format!("a.pos.{c}"),
        (0, 3) => if obj {
            "objects[object_index].shade.z"
        } else {
            "point_size"
        }
        .to_owned(),
        (1, 0..=2) => format!("a.normal.{c}"),
        (1, 3) | (4, 3) => "0.0".to_owned(),
        (2, _) => format!("a.color.{c}"),
        (3, 0..=2) => format!("b.pos.{c}"),
        (3, 3) => "1.0".to_owned(),
        (4, 0..=2) => format!("b.normal.{c}"),
        (5, _) => format!("b.color.{c}"),
        (6, _) => format!("seed.{c}"),
        (7, 0) => if obj {
            "objects[object_index].anim.x"
        } else {
            "anim_xy.x"
        }
        .to_owned(),
        (7, 1) => if obj {
            "objects[object_index].anim.y"
        } else {
            "anim_xy.y"
        }
        .to_owned(),
        (7, 2) => "ident_u".to_owned(),
        (7, 3) => "u".to_owned(),
        (8..=15, _) => format!("objects[object_index].params[{}u].{c}", reg - 8),
        _ => "0.0".to_owned(),
    }
}

fn entry_vec(reg: u8, mask: u8, target: EmitTarget) -> String {
    let obj = matches!(target, EmitTarget::Obj | EmitTarget::Leaf);
    match (reg, mask) {
        (0, 0b0111) => "a.pos".to_owned(),
        (0, 0b1111) if !obj => "vec4<f32>(a.pos, point_size)".to_owned(),
        (1, 0b0111) => "a.normal".to_owned(),
        (1, 0b1111) => "vec4<f32>(a.normal, 0.0)".to_owned(),
        (2, 0b1111) => "a.color".to_owned(),
        (2, _) => format!("a.color.{}", mask_swizzle(mask)),
        (3, 0b0111) => "b.pos".to_owned(),
        (3, 0b1111) => "vec4<f32>(b.pos, 1.0)".to_owned(),
        (4, 0b0111) => "b.normal".to_owned(),
        (4, 0b1111) => "vec4<f32>(b.normal, 0.0)".to_owned(),
        (5, 0b1111) => "b.color".to_owned(),
        (5, _) => format!("b.color.{}", mask_swizzle(mask)),
        (6, 0b1111) => "seed".to_owned(),
        (6, _) => format!("seed.{}", mask_swizzle(mask)),
        (7, 0b0011) => if obj {
            "objects[object_index].anim.xy"
        } else {
            "anim_xy"
        }
        .to_owned(),
        (7, 0b1111) if !obj => "vec4<f32>(anim_xy, ident_u, u)".to_owned(),
        (8..=15, 0b1111) => format!("objects[object_index].params[{}u]", reg - 8),
        (8..=15, _) => format!(
            "objects[object_index].params[{}u].{}",
            reg - 8,
            mask_swizzle(mask)
        ),
        (16..=31, _) => format!("vec{}<f32>(0.0)", mask.count_ones()),
        _ => pack_lanes(mask, |l| entry_lane(reg, l, target)),
    }
}

fn project_lane(prog: &SsaProgram, val: ValId, lane: u8, target: EmitTarget) -> String {
    project_val(prog, val, 1u8 << lane, false, target)
}

fn project_val(
    prog: &SsaProgram,
    val: ValId,
    dst_mask: u8,
    dst_splat: bool,
    target: EmitTarget,
) -> String {
    let dst_w = if dst_splat {
        1
    } else {
        usize::try_from(dst_mask.count_ones()).unwrap_or(4)
    };
    match val {
        ValId::Entry(reg) if dst_w == 1 => entry_lane(
            reg,
            u8::try_from(dst_mask.trailing_zeros()).unwrap_or(0),
            target,
        ),
        ValId::Entry(reg) => entry_vec(reg, dst_mask, target),
        ValId::Node(id) => {
            let node = &prog.nodes[id];
            let base = node_ref(prog, id, target);
            if dst_w == 1 {
                if node.is_splat || node.mask.count_ones() == 1 {
                    base
                } else {
                    let lane = u8::try_from(dst_mask.trailing_zeros()).unwrap_or(0);
                    format!("{base}.{}", COMP[packed_pos(node.mask, lane)])
                }
            } else if node.is_splat {
                format!("vec{dst_w}<f32>({base})")
            } else if node.mask == dst_mask {
                base
            } else {
                let swiz: String = (0..4u8)
                    .filter(|&l| (dst_mask & (1u8 << l)) != 0)
                    .map(|l| COMP[packed_pos(node.mask, l)])
                    .collect();
                format!("{base}.{swiz}")
            }
        }
    }
}

fn emit_vec3_plus_w(
    mask: u8,
    make_xyz: impl FnOnce() -> String,
    make_w: impl FnOnce() -> String,
) -> String {
    let lo = mask & 0b0111;
    let hi = (mask & 0b1000) != 0;
    if lo == 0 {
        return make_w();
    }
    let expr3 = make_xyz();
    let xyz = if lo == 0b0111 {
        expr3
    } else {
        format!("({expr3}).{}", mask_swizzle(lo))
    };
    if !hi {
        xyz
    } else {
        format!("vec{}<f32>({xyz}, {})", mask.count_ones(), make_w())
    }
}

fn emit_swizzle(prog: &SsaProgram, node: &SsaNode, target: EmitTarget) -> String {
    let picks = [0u32, 1, 2, 3].map(|l| ((node.imm[0] >> (2 * l)) & 3) as u8);
    let a = node.operands[0];
    if node.is_splat {
        if let ValId::Node(src) = a {
            if prog.nodes[src].is_splat {
                return node_ref(prog, src, target);
            }
        }
        return project_lane(prog, a, picks[0], target);
    }
    let w = node.mask.count_ones();
    if w == 1 {
        let out_lane = usize::try_from(node.mask.trailing_zeros()).unwrap_or(0);
        return project_lane(prog, a, picks[out_lane], target);
    }
    if let ValId::Node(src) = a {
        let snode = &prog.nodes[src];
        let base = node_ref(prog, src, target);
        if snode.is_splat || snode.mask.count_ones() == 1 {
            return format!("vec{w}<f32>({base})");
        }
        let swiz: String = (0..4usize)
            .filter(|&l| (node.mask & (1u8 << l)) != 0)
            .map(|l| COMP[packed_pos(snode.mask, picks[l])])
            .collect();
        return format!("{base}.{swiz}");
    }
    pack_lanes(node.mask, |l| {
        project_lane(prog, a, picks[usize::from(l)], target)
    })
}

fn emit_node(prog: &SsaProgram, id: usize, target: EmitTarget, out: &mut String) {
    let node = &prog.nodes[id];
    let ty = wgsl_ty(node.wgsl_width());
    let expr = node_expr(prog, node, target);
    let _ = writeln!(out, "    let s{id}: {ty} = {expr};");
}

fn wfn(names: [&'static str; 4], w: usize) -> &'static str {
    names[w.saturating_sub(1).min(3)]
}

fn node_expr(prog: &SsaProgram, node: &SsaNode, target: EmitTarget) -> String {
    let (m, sp, w) = (node.mask, node.is_splat, node.wgsl_width());
    let arg = |k: usize| project_val(prog, node.operands[k], m, sp, target);
    let xyz = |k: usize| project_val(prog, node.operands[k], 0b0111, false, target);
    let pool = |k: usize| splat_lit(w, &pool_f32(node.imm[k], 0));
    let lit = |s: &str| splat_lit(w, s);
    match node.op.name {
        "const1" => bit_f32(node.imm[0]),
        "const4" if sp => bit_f32(node.imm[0]),
        "const4" => pack_lanes(m, |l| bit_f32(node.imm[usize::from(l)])),
        "ldc" => pack_lanes(m, |l| pool_f32(node.imm[0], u32::from(l))),
        "add" => format!("{} + {}", arg(0), arg(1)),
        "sub" => format!("{} - {}", arg(0), arg(1)),
        "mul" => format!("{} * {}", arg(0), arg(1)),
        "div" => {
            let safe = wfn(["pck_safe1", "pck_safe2", "pck_safe3", "pck_safe"], w);
            format!("{} / {safe}({})", arg(0), arg(1))
        }
        "min" | "max" => format!("{}({}, {})", node.op.name, arg(0), arg(1)),
        "neg" => format!("-{}", arg(0)),
        "abs" | "floor" | "sign" | "ceil" | "round" => format!("{}({})", node.op.name, arg(0)),
        "fract" => {
            let a = arg(0);
            format!("{a} - floor({a})")
        }
        "sqrt" => format!("sqrt(max({}, {}))", arg(0), lit("0.0")),
        "sin" => format!(
            "{}({})",
            wfn(["pck_sin", "pck_sin2", "pck_sin3", "pck_sin4"], w),
            arg(0)
        ),
        "cos" => format!(
            "{}({})",
            wfn(["pck_cos", "pck_cos2", "pck_cos3", "pck_cos4"], w),
            arg(0)
        ),
        "tanh" => format!(
            "{}({})",
            wfn(["pck_tanh1", "pck_tanh2", "pck_tanh3", "pck_tanh4"], w),
            arg(0)
        ),
        "exp" => format!("exp(min({}, {}))", arg(0), lit("80.0")),
        "log" => format!("log(max({}, {}))", arg(0), lit("1e-30")),
        "pow" => format!("pow(max(abs({}), {}), {})", arg(0), lit("1e-30"), arg(1)),
        "mix" => {
            let (a, b, c) = (arg(0), arg(1), arg(2));
            format!(
                "select({a} + ({b} - {a}) * {c}, {b}, {c} == {})",
                lit("1.0")
            )
        }
        "clamp" => format!("min(max({}, {}), {})", arg(0), arg(1), arg(2)),
        "smoothstep" => {
            let f = wfn(
                [
                    "pck_smoothstep1",
                    "pck_smoothstep2",
                    "pck_smoothstep3",
                    "pck_smoothstep4",
                ],
                w,
            );
            format!("{f}({}, {}, {})", arg(0), arg(1), arg(2))
        }
        "step" => format!(
            "select({}, {}, {} >= {})",
            lit("0.0"),
            lit("1.0"),
            arg(1),
            arg(0)
        ),
        "select" => format!(
            "select({}, {}, {} > {})",
            arg(1),
            arg(0),
            arg(2),
            lit("0.5")
        ),
        "lt" => format!(
            "select({}, {}, {} < {})",
            lit("0.0"),
            lit("1.0"),
            arg(0),
            arg(1)
        ),
        "mod" => {
            let f = wfn(["pck_mod1", "pck_mod2", "pck_mod3", "pck_mod"], w);
            format!("{f}({}, {})", arg(0), arg(1))
        }
        "atan2" => {
            let f = wfn(
                ["pck_atan2_1", "pck_atan2_2", "pck_atan2_3", "pck_atan2"],
                w,
            );
            format!("{f}({}, {})", arg(0), arg(1))
        }
        "dot3" => format!("pck_dot2({}, {})", xyz(0), xyz(1)),
        "length3" => format!("length({})", xyz(0)),
        "noise3" => format!("pck_value_noise({})", xyz(0)),
        "cross3" => emit_vec3_plus_w(
            m,
            || format!("pck_cross({}, {})", xyz(0), xyz(1)),
            || "0.0".to_owned(),
        ),
        "normalize3" => emit_vec3_plus_w(
            m,
            || {
                let a = xyz(0);
                format!("{a} / max(length({a}), 1e-20)")
            },
            || "0.0".to_owned(),
        ),
        "curl3" => emit_vec3_plus_w(m, || format!("pck_curl({})", xyz(0)), || "0.0".to_owned()),
        "rotate" => emit_vec3_plus_w(
            m,
            || {
                let c0 = project_lane(prog, node.operands[2], 0, target);
                format!("pck_rotate({}, {}, {c0})", xyz(0), xyz(1))
            },
            || project_lane(prog, node.operands[0], 3, target),
        ),
        "hash4" => {
            let h = format!("pck_hash4({})", xyz(0));
            if m == 0b1111 {
                h
            } else {
                format!("({h}).{}", mask_swizzle(m))
            }
        }
        "swizzle" => emit_swizzle(prog, node, target),
        "combine" if sp => project_lane(prog, node.operands[0], 0, target),
        "combine" => pack_lanes(m, |l| {
            project_lane(prog, node.operands[usize::from(l)], 0, target)
        }),
        "xyz_w" => {
            let (lo, hi) = (m & 0b0111, (m & 0b1000) != 0);
            if !hi {
                project_val(prog, node.operands[0], lo, false, target)
            } else if lo == 0 {
                project_lane(prog, node.operands[1], 3, target)
            } else {
                format!(
                    "vec{w}<f32>({}, {})",
                    project_val(prog, node.operands[0], lo, false, target),
                    project_lane(prog, node.operands[1], 3, target)
                )
            }
        }
        "mulk" => format!("{} * {}", arg(0), pool(0)),
        "addk" => format!("{} + {}", arg(0), pool(0)),
        "subk" => format!("{} - {}", arg(0), pool(0)),
        "rsubk" => format!("{} - {}", pool(0), arg(0)),
        "clampk" => format!("min(max({}, {}), {})", arg(0), pool(0), pool(1)),
        _ => splat_lit(w, "0.0"),
    }
}
