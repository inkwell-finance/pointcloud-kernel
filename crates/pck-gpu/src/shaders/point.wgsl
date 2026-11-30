//#include "abi"
//#include "bindings"
//#include "hash"
//#include "sample"
//#include "isa_helpers"
//#if NO_VM
//#else
//#include "vm"
//#endif
//#include "records"

struct JitOut {
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
}

//#if JIT_STAGED
{{POINT_STAGED_DECLS}}
//#endif

//#if RASTER_WG_HOIST
var<workgroup> wg_obj_hoist: ObjHoist;

fn pck_get_obj_hoist(object_index: u32, pool_base: u32) -> ObjHoist {
    return wg_obj_hoist;
}
//#endif

//#if PROBE_OBJ_HOIST
fn pck_get_obj_hoist(object_index: u32, pool_base: u32) -> ObjHoist {
    return point_program_obj(object_index, pool_base);
}
//#endif

//#if JIT_SCALAR
fn point_program_eval(
    a: SurfacePoint,
    b: SurfacePoint,
    point_size: f32,
    seed: vec4<f32>,
    anim_xy: vec2<f32>,
    ident_u: f32,
    u: f32,
    object_index: u32,
    pool_base: u32,
) -> JitOut {
{{POINT_PROGRAM}}
}
//#endif

//#if NO_ARRAY_PROG
//#else
fn point_program(r: ptr<function, array<vec4<f32>, 32>>, object_index: u32, pool_base: u32) { {{POINT_PROGRAM}} }

fn point_program_eval(
    a: SurfacePoint,
    b: SurfacePoint,
    point_size: f32,
    seed: vec4<f32>,
    anim_xy: vec2<f32>,
    ident_u: f32,
    u: f32,
    object_index: u32,
    pool_base: u32,
) -> JitOut {
    let o = &objects[object_index];
    var r: array<vec4<f32>, 32>;
    r[0] = vec4<f32>(a.pos, point_size);
    r[1] = vec4<f32>(a.normal, 0.0);
    r[2] = a.color;
    r[3] = vec4<f32>(b.pos, 1.0);
    r[4] = vec4<f32>(b.normal, 0.0);
    r[5] = b.color;
    r[6] = seed;
    r[7] = vec4<f32>(anim_xy, ident_u, u);
    for (var k = 0u; k < 8u; k = k + 1u) {
        r[8u + k] = (*o).params[k];
    }
    point_program(&r, object_index, pool_base);
    return JitOut(r[0], r[1], r[2]);
}
//#endif

// Index of the first node of hierarchy `level` inside an atlas's atoms: 2M - (2M >> level).
fn level_offset(atoms_log2: u32, level: u32) -> u32 {
    let p = min(atoms_log2, 31u);
    let lv = min(level, p);
    if (lv == 0u) {
        return 0u;
    }
    let m = 1u << p;
    return (m - (m >> lv)) << 1u;
}

fn point_normalize_or(n: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = n.x * n.x + n.y * n.y + n.z * n.z;
    if (l2 > 1e-12) {
//#if STRICT_MATH
        return n / sqrt(l2);
//#else
        return n * inverseSqrt(l2);
//#endif
    }
    return fallback;
}

fn point_to_world(m: mat4x4<f32>, nm: mat3x4<f32>, sp: SurfacePoint) -> SurfacePoint {
    var out: SurfacePoint;
    out.pos = (m * vec4<f32>(sp.pos, 1.0)).xyz;
    out.normal = point_normalize_or((nm * sp.normal).xyz, sp.normal);
    out.color = sp.color;
    return out;
}

fn point_finite4(v: vec4<f32>) -> bool {
    return all(v == v) && all(abs(v) < vec4<f32>(3.0e38));
}

fn point_finite3(v: vec3<f32>) -> bool {
    return all(v == v) && all(abs(v) < vec3<f32>(3.0e38));
}

// Everything a sample needs that depends only on its leaf (and the object): fetched once per
// leaf visit by `leaf_begin`, reused for every sample of the leaf by `eval_in_leaf`.
struct LeafCtx {
    object_index: u32,
    proxy: bool,
    morphing: bool,
    empty: bool,
    leaf: u32,
    ident: u32,
    leaf_b: u32,
    q: u32,
    obj_seed: u32,
    program_len: u32,
    ident_u: f32,
    u_scale: f32,
    point_size: f32,
    model_a: mat4x4<f32>,
    norm_a: mat3x4<f32>,
    // Atlas A: absolute prim base, first fragment, fragment count (or the proxy prim index).
    a_prim: u32,
    a_frag: u32,
    a_count: u32,
    // Atlas B likewise.
    b_prim: u32,
    b_frag: u32,
    b_count: u32,
//#if JIT_LEAF_HOIST
    hoist: LeafHoist,
//#endif
}

//#if JIT_SKIP_B
fn eval_scripted_b(c: LeafCtx, a: SurfacePoint, luv: vec2<f32>, r2: f32, r3: f32) -> SurfacePoint {
    return a;
}
//#else
fn eval_scripted_b(c: LeafCtx, a: SurfacePoint, luv: vec2<f32>, r2: f32, r3: f32) -> SurfacePoint {
    var b = a;
    if (c.morphing) {
        let o = &objects[c.object_index];
        if (c.proxy) {
            b = sample_prim(c.b_prim, true, r3, r2);
        } else {
            b = sample_leaf_frags(c.b_prim, c.b_frag, c.b_count, luv.x, luv.y);
        }
        b = point_to_world((*o).model_b, (*o).norm_b, b);
    }
    return b;
}
//#endif

//#if JIT_STAGED_LEAF
fn point_program_eval_leaf(
    c: LeafCtx,
    a: SurfacePoint,
    b: SurfacePoint,
    seed: vec4<f32>,
    anim_xy: vec2<f32>,
    u: f32,
    pool_base: u32,
) -> JitOut {
    return point_program_eval_staged(
        a, b, c.point_size, seed, anim_xy, c.ident_u, u, c.object_index, pool_base, c.hoist,
    );
}
//#endif
//#if JIT_STAGED_NOLEAF
fn point_program_eval_leaf(
    c: LeafCtx,
    a: SurfacePoint,
    b: SurfacePoint,
    seed: vec4<f32>,
    anim_xy: vec2<f32>,
    u: f32,
    pool_base: u32,
) -> JitOut {
    return point_program_eval_staged(
        a, b, c.point_size, seed, anim_xy, c.ident_u, u, c.object_index, pool_base,
    );
}
//#endif
//#if JIT_STAGED
//#else
fn point_program_eval_leaf(
    c: LeafCtx,
    a: SurfacePoint,
    b: SurfacePoint,
    seed: vec4<f32>,
    anim_xy: vec2<f32>,
    u: f32,
    pool_base: u32,
) -> JitOut {
    return point_program_eval(
        a, b, c.point_size, seed, anim_xy, c.ident_u, u, c.object_index, pool_base,
    );
}
//#endif

// proxy_node == NONE: exact sampling of the leaf surface.
fn leaf_begin(object_index: u32, leaf: u32, proxy_node: u32) -> LeafCtx {
    let o = &objects[object_index];
    let p = min((*o).atlas_a.w, 31u);
    let level = min((*o).lod.y, p);
    var c: LeafCtx;
    c.object_index = object_index;
    c.proxy = proxy_node != NONE;
    c.morphing = ((*o).mode.z & OBJ_MORPHING) != 0u;
    c.leaf = leaf;
    c.ident = leaf;
    if ((*o).mode.w != NONE) {
        c.ident = words[(*o).mode.w + leaf];
    }
    c.q = (*o).lod.w;
    c.obj_seed = (*o).ids.y;
    c.program_len = (*o).ids.w;
    c.ident_u = (f32(c.ident) + 0.5) / f32(1u << p);
    c.u_scale = bitcast<f32>((127u - min(c.q, 126u)) << 23u);
    c.point_size = (*o).shade.z;
    c.model_a = (*o).model_a;
    c.norm_a = (*o).norm_a;
    c.leaf_b = leaf;
    if (c.morphing && (*o).ids.x != NONE) {
        c.leaf_b = words[(*o).ids.x + leaf];
    }
    if (c.proxy) {
        let atom = &atoms[(*o).atlas_a.z + level_offset(p, level) + proxy_node];
        c.a_prim = (*o).atlas_a.x + (*atom).proxy_prim;
        c.a_frag = 0u;
        c.a_count = 0u;
    } else {
        let atom = &atoms[(*o).atlas_a.z + leaf];
        c.a_prim = (*o).atlas_a.x;
        c.a_frag = (*o).atlas_a.y + (*atom).frag_start;
        c.a_count = (*atom).frag_count;
    }
    c.b_prim = 0u;
    c.b_frag = 0u;
    c.b_count = 0u;
    if (c.morphing) {
        let atom_b = &atoms[(*o).atlas_b.z + c.leaf_b];
        if (c.proxy) {
            c.b_prim = (*o).atlas_b.x + (*atom_b).proxy_prim;
        } else {
            c.b_prim = (*o).atlas_b.x;
            c.b_frag = (*o).atlas_b.y + (*atom_b).frag_start;
            c.b_count = (*atom_b).frag_count;
        }
    }
    c.empty = !c.proxy && (c.a_count == 0u || (c.morphing && c.b_count == 0u));
//#if JIT_LEAF_HOIST
    if (!c.empty && c.program_len != 0u) {
        var pb = 0u;
        if ((*o).ext.x != NONE) {
            pb = (*o).ext.x;
        }
        c.hoist = point_program_leaf(c.ident_u, object_index, pb);
    }
//#endif
    return c;
}

// Point `j` of the leaf described by `c`. Mirrors pck_core::reference::eval_address.
fn eval_in_leaf(c: LeafCtx, j: u32) -> PointEval {
    let seed = point_seed(c.ident, j, c.obj_seed);
    if (c.empty) {
        var out: PointEval;
        out.valid = 0u;
        out.leaf = c.leaf;
        out.j = j;
        out.ident_leaf = c.ident;
        out.leaf_b = c.leaf_b;
        out.seed = vec4<f32>(seed.dir, seed.w);
        return out;
    }
    let luv = leaf_uv(j, c.q, seed.r2, seed.r3);

    var a: SurfacePoint;
    if (c.proxy) {
        a = sample_prim(c.a_prim, true, seed.r3, seed.r2);
    } else {
        a = sample_leaf_frags(c.a_prim, c.a_frag, c.a_count, luv.x, luv.y);
    }
    a = point_to_world(c.model_a, c.norm_a, a);

//#if UNSCRIPTED
    var out: PointEval;
    if (c.morphing) {
        let o = &objects[c.object_index];
        let mt = (*o).anim.x;
        var b: SurfacePoint;
        if (c.proxy) {
            b = sample_prim(c.b_prim, true, seed.r3, seed.r2);
        } else {
            b = sample_leaf_frags(c.b_prim, c.b_frag, c.b_count, luv.x, luv.y);
        }
        b = point_to_world((*o).model_b, (*o).norm_b, b);
        out.pos = select(a.pos + (b.pos - a.pos) * mt, b.pos, mt == 1.0);
        out.normal = point_normalize_or(select(a.normal + (b.normal - a.normal) * mt, b.normal, mt == 1.0), a.normal);
        out.color = select(a.color + (b.color - a.color) * mt, b.color, mt == 1.0);
    } else {
        out.pos = a.pos;
        out.normal = a.normal;
        out.color = a.color;
    }
    out.size = c.point_size;
    var valid = 0u;
    if (point_finite3(out.pos) && point_finite3(out.normal) && point_finite4(out.color)
        && out.size == out.size && abs(out.size) < 3.0e38) {
        valid = 1u;
    }
    out.valid = valid;
    out.leaf = c.leaf;
    out.j = j;
    out.ident_leaf = c.ident;
    out.leaf_b = c.leaf_b;
    out.seed = vec4<f32>(seed.dir, seed.w);
    return out;
//#else
    if (c.program_len == 0u) {
        var out: PointEval;
        if (c.morphing) {
            let o = &objects[c.object_index];
            let mt = (*o).anim.x;
            var b: SurfacePoint;
            if (c.proxy) {
                b = sample_prim(c.b_prim, true, seed.r3, seed.r2);
            } else {
                b = sample_leaf_frags(c.b_prim, c.b_frag, c.b_count, luv.x, luv.y);
            }
            b = point_to_world((*o).model_b, (*o).norm_b, b);
            out.pos = select(a.pos + (b.pos - a.pos) * mt, b.pos, mt == 1.0);
            out.normal = point_normalize_or(select(a.normal + (b.normal - a.normal) * mt, b.normal, mt == 1.0), a.normal);
            out.color = select(a.color + (b.color - a.color) * mt, b.color, mt == 1.0);
        } else {
            out.pos = a.pos;
            out.normal = a.normal;
            out.color = a.color;
        }
        out.size = c.point_size;
        var valid = 0u;
        if (point_finite3(out.pos) && point_finite3(out.normal) && point_finite4(out.color)
            && out.size == out.size && abs(out.size) < 3.0e38) {
            valid = 1u;
        }
        out.valid = valid;
        out.leaf = c.leaf;
        out.j = j;
        out.ident_leaf = c.ident;
        out.leaf_b = c.leaf_b;
        out.seed = vec4<f32>(seed.dir, seed.w);
        return out;
    }

    let o = &objects[c.object_index];
    let u = min((f32(j) + 0.5) * c.u_scale, 0.99999994);
    let b = eval_scripted_b(c, a, luv, seed.r2, seed.r3);

    var pool_base = 0u;
    if ((*o).ext.x != NONE) {
        pool_base = (*o).ext.x;
    }
    let res = point_program_eval_leaf(
        c,
        a,
        b,
        vec4<f32>(seed.dir, seed.w),
        vec2<f32>((*o).anim.x, (*o).anim.y),
        u,
        pool_base,
    );

    var out: PointEval;
    out.pos = res.r0.xyz;
    out.size = res.r0.w;
    out.normal = point_normalize_or(res.r1.xyz, a.normal);
    out.color = res.r2;
    var valid = 0u;
    if (point_finite3(out.pos) && point_finite3(out.normal) && point_finite4(out.color)
        && out.size == out.size && abs(out.size) < 3.0e38) {
        valid = 1u;
    }
    out.valid = valid;
    out.leaf = c.leaf;
    out.j = j;
    out.ident_leaf = c.ident;
    out.leaf_b = c.leaf_b;
    out.seed = vec4<f32>(seed.dir, seed.w);
    return out;
//#endif
}

// proxy_node == NONE: exact sampling of the leaf surface. Mirrors pck_core::reference::eval_address.
fn eval_address(object_index: u32, leaf: u32, j: u32, proxy_node: u32) -> PointEval {
    return eval_in_leaf(leaf_begin(object_index, leaf, proxy_node), j);
}

// Mirrors pck_core::reference::eval_ordinal.
fn eval_ordinal(object_index: u32, node: u32, k: u32, proxy: bool) -> PointEval {
    let o = &objects[object_index];
    let p = min((*o).atlas_a.w, 31u);
    let level = min((*o).lod.y, p);
    let q = (*o).lod.w;
    var scramble = 0u;
    if ((globals.counts.w & GLOBAL_PROGRESSIVE) != 0u) {
        scramble = pcg3d(vec3<u32>(globals.counts.z, node ^ (object_index * 0x9E3779B9u), globals.caps.w)).x;
    }
    var sel = select_logical(k, level, q, scramble);
    if ((globals.counts.w & GLOBAL_HASHED_SAMPLER) != 0u) {
        sel = select_hashed(k, level, q, scramble);
    }
    var base = 0u;
    if (level < 32u) {
        base = node << level;
    }
    var proxy_node = NONE;
    if (proxy) {
        proxy_node = node;
    }
    return eval_address(object_index, base + sel.x, sel.y, proxy_node);
}
