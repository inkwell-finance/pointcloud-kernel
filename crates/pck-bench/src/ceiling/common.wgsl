// Hand-written straight-line evaluation of the samples of workload R (no interpreter).
// Preceded textually by: the ABI prelude, the scene bindings (group 0), the hash library, the
// sampling library and the constants CEIL_WG / CEIL_LANES.
//
// Structure (the product's tile enumeration, ARCHITECTURE 7.5): an invocation owns one lane of a
// work item's tile, fetches everything that depends only on its leaf once (`ceil_leaf`), then
// loops its steps over `ceil_sample`, which only does per-sample work.

struct Shaded {
    ok: bool,
    pix: u32,
    inv: u32,
    col: u32,
}

// The leaf-dependent fetches of one lane: correspondence, identity, both atoms' fragment ranges.
struct CeilLeaf {
    object: u32,
    q: u32,
    obj_seed: u32,
    ident: u32,
    ident_u: f32,
    t155: f32,
    a_prim: u32,
    a_frag: u32,
    a_count: u32,
    b_prim: u32,
    b_frag: u32,
    b_count: u32,
}

// A lane of a tile: its residue `c`, first iteration and iteration count.
struct CeilLane {
    ok: bool,
    c: u32,
    i_first: u32,
    iters: u32,
    cols: u32,
}

fn ceil_norm_or(n: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = n.x * n.x + n.y * n.y + n.z * n.z;
    if (l2 > 1e-12) {
        return n / sqrt(l2);
    }
    return fallback;
}

fn ceil_finite3(v: vec3<f32>) -> bool {
    return all(v == v) && all(abs(v) < vec3<f32>(3.0e38));
}

fn ceil_finite4(v: vec4<f32>) -> bool {
    return all(v == v) && all(abs(v) < vec4<f32>(3.0e38));
}

fn ceil_to_world(m: mat4x4<f32>, nm: mat3x4<f32>, sp: SurfacePoint) -> SurfacePoint {
    var out: SurfacePoint;
    out.pos = (m * vec4<f32>(sp.pos, 1.0)).xyz;
    out.normal = ceil_norm_or((nm * sp.normal).xyz, sp.normal);
    out.color = sp.color;
    return out;
}

// mix as the ISA defines it: exactly `b` at e == 1.
fn ceil_mix(a: vec3<f32>, b: vec3<f32>, e: f32) -> vec3<f32> {
    return select(a + (b - a) * e, b, e == 1.0);
}

// Transcendental-free, division-free, NaN-safe IEEE/Khronos RGB9E5 linear HDR packer.
// Matches `pack_rgb9e5` in `pck-gpu/src/shaders/raster.wgsl` bit-for-bit.
fn ceil_pack_rgb9e5(c: vec3<f32>) -> u32 {
    let rgb = select(vec3<f32>(0.0), min(c, vec3<f32>(65408.0)), c > vec3<f32>(0.0));
    let max_c = max(max(rgb.x, rgb.y), rgb.z);
    if (!(max_c > 0.0)) {
        return 0u;
    }
    let be = bitcast<u32>(max_c) >> 23u;
    var exp = min(select(0u, be - 111u, be > 111u), 31u);
    var inv_scale = bitcast<f32>((151u - exp) << 23u);
    if (max_c * inv_scale >= 511.5 && exp < 31u) {
        exp = exp + 1u;
        inv_scale = bitcast<f32>((151u - exp) << 23u);
    }
    let scaled = rgb * inv_scale;
    let fl = floor(scaled);
    let q = min(
        vec3<u32>(fl) + select(vec3<u32>(0u), vec3<u32>(1u), (scaled - fl) >= vec3<f32>(0.5)),
        vec3<u32>(511u),
    );
    return q.x | (q.y << 9u) | (q.z << 18u) | (exp << 27u);
}

// Decodes lane `lane` (0..WORKGROUP_SIZE) of the tile `item.tile` of its node.
fn ceil_lane(item: WorkItem, lane: u32) -> CeilLane {
    var out: CeilLane;
    out.ok = false;
    out.c = 0u;
    out.i_first = 0u;
    out.iters = 1u;
    out.cols = 1u;
    let object = item.object & 0x7FFFFFFFu;
    let level = objects[object].lod.y;
    let m = item.m;
    if (m == 0u || level >= 32u) {
        return out;
    }
    let rl = min(level, 7u);
    let cols = WORKGROUP_SIZE >> rl;
    let leaves = 1u << level;
    let rb = (min(m, leaves) + (1u << rl) - 1u) >> rl;
    let iters = ((m - 1u) >> level) + 1u;
    let c = (item.tile % rb) * (1u << rl) + (lane & ((1u << rl) - 1u));
    let i_first = (item.tile / rb) * SAMPLES_PER_THREAD * cols + (lane >> rl);
    if (c >= leaves || i_first >= iters || c + (i_first << level) >= m) {
        return out;
    }
    out.ok = true;
    out.c = c;
    out.i_first = i_first;
    out.iters = iters;
    out.cols = cols;
    return out;
}

// Ordinal of step `s` of the lane, or NONE past the lane's last sample.
fn ceil_k(l: CeilLane, level: u32, m: u32, s: u32) -> u32 {
    let i = l.i_first + s * l.cols;
    if (i >= l.iters) {
        return NONE;
    }
    let k = l.c + (i << level);
    if (k >= m) {
        return NONE;
    }
    return k;
}

// Leaf-only work of a lane: the leaf of residue `c` (the same for all its ordinals), the
// correspondence and identity lookups and both atoms' fragment ranges.
fn ceil_leaf(item: WorkItem, c: u32) -> CeilLeaf {
    let object = item.object & 0x7FFFFFFFu;
    let o = &objects[object];
    let level = (*o).lod.y;
    let q = (*o).lod.w;
    let leaf = (item.node << level) + select_logical(c, level, q, 0u).x;
    var out: CeilLeaf;
    out.object = object;
    out.q = q;
    out.obj_seed = (*o).ids.y;
    out.ident = leaf;
    if ((*o).mode.w != NONE) {
        out.ident = words[(*o).mode.w + leaf];
    }
    out.ident_u = (f32(out.ident) + 0.5) / f32(1u << (*o).atlas_a.w);
    out.t155 = 1.55 * (*o).anim.x;
    var leaf_b = leaf;
    if ((*o).ids.x != NONE) {
        leaf_b = words[(*o).ids.x + leaf];
    }
    let atom_a = &atoms[(*o).atlas_a.z + leaf];
    out.a_prim = (*o).atlas_a.x;
    out.a_frag = (*o).atlas_a.y + (*atom_a).frag_start;
    out.a_count = (*atom_a).frag_count;
    let atom_b = &atoms[(*o).atlas_b.z + leaf_b];
    out.b_prim = (*o).atlas_b.x;
    out.b_frag = (*o).atlas_b.y + (*atom_b).frag_start;
    out.b_count = (*atom_b).frag_count;
    return out;
}

// Point `j` of the lane's leaf: seed, barycentric samples of A and B, the morph algebra of R,
// shade and projection.
fn ceil_sample(lf: CeilLeaf, j: u32) -> Shaded {
    var out: Shaded;
    out.ok = false;
    out.pix = 0u;
    out.inv = 0u;
    out.col = 0u;

    let o = &objects[lf.object];
    let seed = point_seed(lf.ident, j, lf.obj_seed);
    let luv = leaf_uv(j, lf.q, seed.r2, seed.r3);
    let a = ceil_to_world((*o).model_a, (*o).norm_a, sample_leaf_frags(lf.a_prim, lf.a_frag, lf.a_count, luv.x, luv.y));
    let b = ceil_to_world((*o).model_b, (*o).norm_b, sample_leaf_frags(lf.b_prim, lf.b_frag, lf.b_count, luv.x, luv.y));

    // The morph of R: l, e, position, colour, normal.
    // `lf.t155` is hoisted per lane (matching staged JIT's ObjectFrame hoist of `1.55 * t`),
    // and `fma(-0.55, seed.w, lf.t155)` preserves the same single-FMA contraction order.
    let l = min(max(fma(-0.55, seed.w, lf.t155), 0.0), 1.0);
    let e = l * l * l * (l * (6.0 * l - 15.0) + 10.0);
    let pos = ceil_mix(a.pos, b.pos, e) + 0.1 * seed.dir * sin(3.1415927410125732 * e);
    let color = ceil_mix(a.color.xyz, b.color.xyz, e);
    let nm = ceil_mix(a.normal, b.normal, e);
    let np = nm / max(length(nm), 1e-20);
    let normal = ceil_norm_or(np, a.normal);

    let size = (*o).shade.z;
    if (!(ceil_finite3(pos) && ceil_finite3(normal) && ceil_finite4(vec4<f32>(color, a.color.w))
        && size == size && abs(size) < 3.0e38)) {
        return out;
    }

    let clip = globals.view_proj * vec4<f32>(pos, 1.0);
    let d = clip.w;
    if (!(d > globals.viewport.w)) {
        return out;
    }
    let ndc = clip.xy / clip.w;
    if (!(abs(ndc.x) <= 1.0 && abs(ndc.y) <= 1.0)) {
        return out;
    }
    let width = u32(globals.viewport.x);
    let height = u32(globals.viewport.y);
    let fx = (ndc.x * 0.5 + 0.5) * f32(width);
    let fy = (0.5 - ndc.y * 0.5) * f32(height);
    let px = min(u32(fx), width - 1u);
    let py = min(u32(fy), height - 1u);

    let flags = (*o).mode.z;
    var lit = color;
    if ((flags & OBJ_UNLIT) == 0u) {
        var ndl = dot(normal, globals.light.xyz);
        if ((flags & OBJ_TWO_SIDED) != 0u) {
            ndl = abs(ndl);
        } else {
            ndl = max(ndl, 0.0);
        }
        let ambient = globals.light.w;
        lit = color * (ambient + (1.0 - ambient) * ndl);
    }
    out.ok = true;
    out.pix = py * width + px;
    out.inv = ~bitcast<u32>(d);
    out.col = ceil_pack_rgb9e5(lit);
    return out;
}
