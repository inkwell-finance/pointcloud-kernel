//#include "abi"
//#include "bindings"
//#include "hash"
//#include "work_budget"

// Exact sample budget (ARCHITECTURE section 7.5): measure, blocksum, scan, count, layout, emit.
// Budget regions with T = globals.budget.x, Bk = globals.budget.y:
//   req [0, T) | m [T, 2T) (bit 31 = proxy) | block_sum [2T, 2T+Bk) | base_int | base_frac.

const PROXY_BIT: u32 = 0x80000000u;
const COUNT_MASK: u32 = 0x7FFFFFFFu;
const BUDGET_MARGIN: f32 = 0.999755859375; // 1 - 2^-12, exact in f32

fn instance_total() -> u32 {
    return min(globals.counts.y, globals.budget.x);
}

fn block_total() -> u32 {
    return (instance_total() + BUDGET_BLOCK - 1u) / BUDGET_BLOCK;
}

// Linear thread index of a (possibly 2D) dispatch of 64-wide workgroups.
fn thread_index(gid: vec3<u32>, nwg: vec3<u32>) -> u32 {
    return gid.y * (nwg.x * 64u) + gid.x;
}

fn pow2(e: u32) -> f32 {
    return bitcast<f32>((127u + e) << 23u);
}

// Index of the last object whose first instance is at or before `i`; NONE when there is none.
fn find_object(i: u32) -> u32 {
    var lo = 0u;
    var hi = globals.counts.x;
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        if (objects[mid].lod.x <= i) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo == 0u) {
        return NONE;
    }
    return lo - 1u;
}

fn max_scale(m: mat4x4<f32>) -> f32 {
    return max(length(m[0].xyz), max(length(m[1].xyz), length(m[2].xyz)));
}

fn outside_plane(p: vec4<f32>, c: vec3<f32>, r: f32) -> bool {
    let len = max(length(p.xyz), 1e-20);
    return (dot(p.xyz, c) + p.w) / len < -r;
}

fn outside_frustum(c: vec3<f32>, r: f32) -> bool {
    let vp = globals.view_proj;
    let r0 = vec4<f32>(vp[0][0], vp[1][0], vp[2][0], vp[3][0]);
    let r1 = vec4<f32>(vp[0][1], vp[1][1], vp[2][1], vp[3][1]);
    let r2 = vec4<f32>(vp[0][2], vp[1][2], vp[2][2], vp[3][2]);
    let r3 = vec4<f32>(vp[0][3], vp[1][3], vp[2][3], vp[3][3]);
    return outside_plane(r3 + r0, c, r) || outside_plane(r3 - r0, c, r)
        || outside_plane(r3 + r1, c, r) || outside_plane(r3 - r1, c, r)
        || outside_plane(r2, c, r) || outside_plane(r3 - r2, c, r);
}

fn outside_cone(
    cone: u32,
    nm: mat3x4<f32>,
    local_radius: f32,
    world_center: vec3<f32>,
) -> bool {
    if (cone == NONE) {
        return false;
    }
    let cos8 = cone >> 24u;
    if (cos8 == 0u) {
        return false;
    }
    let cos_lo = max((f32(cos8) - 0.5) / 255.0, 0.0);
    let sin_half = sqrt(max(1.0 - cos_lo * cos_lo, 0.0));
    let ox = f32(cone & 0xFFFu) * (2.0 / 4095.0) - 1.0;
    let oy = f32((cone >> 12u) & 0xFFFu) * (2.0 / 4095.0) - 1.0;
    var axis = vec3<f32>(ox, oy, 1.0 - abs(ox) - abs(oy));
    if (axis.z < 0.0) {
        let sx = select(1.0, -1.0, ox < 0.0);
        let sy = select(1.0, -1.0, oy < 0.0);
        axis = vec3<f32>((1.0 - abs(oy)) * sx, (1.0 - abs(ox)) * sy, axis.z);
    }
    axis = normalize(axis);

    var to_cam_w: vec3<f32>;
    var r_term = 0.0;
    let ortho = globals.proj[3][3] != 0.0;
    if (ortho) {
        to_cam_w = vec3<f32>(globals.view[0][2], globals.view[1][2], globals.view[2][2]);
    } else {
        to_cam_w = globals.cam_pos.xyz - world_center;
    }
    let d_l = vec3<f32>(
        dot(nm[0].xyz, to_cam_w),
        dot(nm[1].xyz, to_cam_w),
        dot(nm[2].xyz, to_cam_w),
    );
    let dl = length(d_l);
    if (dl <= 1e-20 || (!ortho && dl <= local_radius)) {
        return false;
    }
    if (!ortho) {
        r_term = local_radius / dl;
    }
    return dot(axis, d_l / dl) < -(sin_half + r_term + 0.005);
}

var<workgroup> wg_f: array<f32, 256>;
var<workgroup> wg_a: array<f32, 64>;
var<workgroup> wg_b: array<f32, 64>;
var<workgroup> wg_i_a: array<u32, 256>;
var<workgroup> wg_i_b: array<u32, 256>;
var<workgroup> wg_q_a: array<u32, 256>;
var<workgroup> wg_q_b: array<u32, 256>;
var<workgroup> wg_u: array<u32, 256>;

@compute @workgroup_size(64)
fn measure(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = thread_index(gid, nwg);
    if (i >= instance_total()) {
        return;
    }
    let t = globals.budget.x;
    var req = 0.0;
    var proxy = false;
    let k = find_object(i);
    if (k != NONE) {
        let o = &objects[k];
        let lod = (*o).lod;
        let g = i - lod.x;
        if (g < lod.z) {
            let p = min((*o).atlas_a.w, 31u);
            let level = min(lod.y, p);
            let m = 1u << p;
            var lvl_off = 0u;
            if (level > 0u) {
                lvl_off = (m - (m >> level)) << 1u;
            }
            let node = &atoms[(*o).atlas_a.z + lvl_off + g];
            let morphing = ((*o).mode.z & OBJ_MORPHING) != 0u;
            var center = (*o).bound.xyz;
            var radius = (*o).bound.w;
            if (!morphing) {
                center = ((*o).model_a * vec4<f32>((*node).center, 1.0)).xyz;
                radius = (*node).radius * max_scale((*o).model_a) + (*o).anim.w;
            }
            let cone_eligible = !morphing
                && ((*o).mode.z & OBJ_TWO_SIDED) == 0u
                && (*o).mode.y == BLEND_OPAQUE
                && (*o).ids.w == 0u
                && (*o).anim.w == 0.0;
            if (!outside_frustum(center, radius)
                && !(cone_eligible && outside_cone((*node).cone, (*o).norm_a, (*node).radius, center))) {
                let d = max(-(globals.view * vec4<f32>(center, 1.0)).z, globals.viewport.w);
                let focal = globals.viewport.z;
                var leaf_area = (*o).shade.x;
                if (morphing) {
                    // The larger endpoint, not a mix by the morph phase: a request that follows
                    // the phase would change the shared budget scale, and with it the sample
                    // sets of every other object, whenever one object's morph advances.
                    leaf_area = max((*o).shade.x, (*o).shade.y);
                }
                let ratio = focal / d;
                let want = globals.density.x * leaf_area * pow2(level) * ratio * ratio * (*o).anim.z;
                req = min(want, pow2(min(level + min(lod.w, 31u), 24u)));
                if (!(req > 0.0)) {
                    req = 0.0;
                }
                proxy = !morphing && globals.density.y > 0.0 && radius * focal / d < globals.density.y;
            }
        }
    }
    budget[i] = bitcast<u32>(req);
    let k_cache = select(k, COUNT_MASK, k == NONE || k >= COUNT_MASK);
    budget[t + i] = select(0u, PROXY_BIT, proxy) | k_cache;
}

@compute @workgroup_size(64)
fn blocksum(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let b = wid.y * nwg.x + wid.x;
    if (b >= block_total()) {
        return;
    }
    let idx = b * BUDGET_BLOCK + lid;
    var v = 0.0;
    if (idx < instance_total()) {
        v = bitcast<f32>(budget[idx]);
    }
    wg_a[lid] = v;
    workgroupBarrier();
    for (var off = 1u; off < 64u; off = off << 1u) {
        if ((lid & ((off << 1u) - 1u)) == 0u) {
            wg_a[lid] = wg_a[lid] + wg_a[lid + off];
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        budget[2u * globals.budget.x + b] = bitcast<u32>(wg_a[0]);
    }
}

@compute @workgroup_size(256)
fn scan(@builtin(local_invocation_index) lid: u32) {
    let t = globals.budget.x;
    let bk = globals.budget.y;
    let nb = block_total();

    var local_total = 0.0;
    for (var b = lid; b < nb; b += 256u) {
        local_total += bitcast<f32>(budget[2u * t + b]);
    }
    wg_f[lid] = local_total;
    workgroupBarrier();
    for (var off = 128u; off > 0u; off = off >> 1u) {
        if (lid < off) {
            wg_f[lid] = wg_f[lid] + wg_f[lid + off];
        }
        workgroupBarrier();
    }
    let total = wg_f[0];

    var scale = 1.0;
    let sample_budget = globals.caps.y;
    if (sample_budget != 0u && total > 0.0) {
        scale = min(1.0, f32(sample_budget) * BUDGET_MARGIN / total);
    }
    if (lid == 0u) {
        atomicStore(&counters[STAT_REQUESTED], bitcast<u32>(total));
        atomicStore(&counters[STAT_SCALE_BITS], bitcast<u32>(scale));
    }

    var carry_i = 0u;
    var carry_q = 0u;
    var issued_local = 0u;
    for (var tile = 0u; tile < nb; tile += 256u) {
        let b = tile + lid;
        var s = 0.0;
        if (b < nb) {
            s = bitcast<f32>(budget[2u * t + b]) * scale;
        }
        let fl = floor(s);
        let fi = u32(fl);
        let rem = max(s - fl, 0.0);
        let fq = u32(min(rem * 4294967296.0, 4294967040.0));
        wg_i_a[lid] = fi;
        wg_q_a[lid] = fq;
        workgroupBarrier();
        for (var step = 0u; step < 8u; step++) {
            let off = 1u << step;
            if ((step & 1u) == 0u) {
                var ci = wg_i_a[lid];
                var cq = wg_q_a[lid];
                if (lid >= off) {
                    let pi = wg_i_a[lid - off];
                    let pq = wg_q_a[lid - off];
                    let qs = pq + cq;
                    cq = qs;
                    ci = pi + ci + select(0u, 1u, qs < pq);
                }
                wg_i_b[lid] = ci;
                wg_q_b[lid] = cq;
            } else {
                var ci = wg_i_b[lid];
                var cq = wg_q_b[lid];
                if (lid >= off) {
                    let pi = wg_i_b[lid - off];
                    let pq = wg_q_b[lid - off];
                    let qs = pq + cq;
                    cq = qs;
                    ci = pi + ci + select(0u, 1u, qs < pq);
                }
                wg_i_a[lid] = ci;
                wg_q_a[lid] = cq;
            }
            workgroupBarrier();
        }
        var ex_i = 0u;
        var ex_q = 0u;
        if (lid > 0u) {
            ex_i = wg_i_a[lid - 1u];
            ex_q = wg_q_a[lid - 1u];
        }
        let bq = carry_q + ex_q;
        let bi = carry_i + ex_i + select(0u, 1u, bq < carry_q);
        let bfrac = min(f32(bq) * 2.3283064365386963e-10, 0.99999994);
        if (b < nb) {
            budget[2u * t + bk + b] = bi;
            budget[2u * t + 2u * bk + b] = bitcast<u32>(bfrac);
            issued_local += diffuse(bfrac, s);
        }
        let tile_i = wg_i_a[255u];
        let tile_q = wg_q_a[255u];
        let next_q = carry_q + tile_q;
        carry_i = carry_i + tile_i + select(0u, 1u, next_q < carry_q);
        carry_q = next_q;
        workgroupBarrier();
    }

    wg_u[lid] = issued_local;
    workgroupBarrier();
    for (var off = 128u; off > 0u; off = off >> 1u) {
        if (lid < off) {
            wg_u[lid] = wg_u[lid] + wg_u[lid + off];
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        var issued = wg_u[0];
        if ((globals.counts.w & GLOBAL_ROUNDED_BUDGET) != 0u) {
            // Baseline mode: `count` accumulates the real issued total.
            issued = 0u;
        }
        atomicStore(&counters[STAT_ISSUED], issued);
    }
}

// floor(base_frac + x) as floor(x) + floor(base_frac + fract(x)): the same split `scan` uses,
// so the per-instance counts telescope exactly to the per-block totals.
fn diffuse(base_frac: f32, x: f32) -> u32 {
    let fl = floor(x);
    return u32(fl) + u32(floor(base_frac + (x - fl)));
}

// Tile grid of a node with `m` samples at hierarchy `level` (ARCHITECTURE 7.5): a work item is a
// tile of the (residue, iteration) grid of the ordinals k = c + (i << level). `R = 2^min(level, 7)`
// residues per item, `128 / R` iteration columns per lane step, SAMPLES_PER_THREAD steps.
// Returns (residue blocks RB, iteration blocks IB); (0, 0) when m == 0. raster.wgsl mirrors it.
fn tile_grid(m: u32, level: u32) -> vec2<u32> {
    if (m == 0u) {
        return vec2<u32>(0u, 0u);
    }
    let rl = min(level, 7u);
    let cols = WORKGROUP_SIZE >> rl;
    var residues = m;
    var iters = 1u;
    if (level < 32u) {
        let leaves = 1u << level;
        residues = min(m, leaves);
        iters = (m - 1u) / leaves + 1u;
    }
    let rb = (residues + (1u << rl) - 1u) >> rl;
    let stride = SAMPLES_PER_THREAD * cols;
    return vec2<u32>(rb, (iters + stride - 1u) / stride);
}

fn item_count(m: u32, level: u32) -> u32 {
    if ((globals.counts.w & GLOBAL_ORDINAL_ITEMS) != 0u) {
        // Ablation baseline: items of ITEM_SAMPLES_ORDINAL consecutive ordinals.
        return (m + ITEM_SAMPLES_ORDINAL - 1u) / ITEM_SAMPLES_ORDINAL;
    }
    let g = tile_grid(m, level);
    return g.x * g.y;
}

fn clamp_add(a: u32, b: u32, cap: u32) -> u32 {
    return a + min(b, cap - a);
}

@compute @workgroup_size(64)
fn count(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let block = wid.y * nwg.x + wid.x;
    let i = block * BUDGET_BLOCK + lid;
    let n = instance_total();
    var my_req = 0.0;
    if (i < n) {
        my_req = bitcast<f32>(budget[i]);
    }
    wg_a[lid] = my_req;
    workgroupBarrier();
    for (var step = 0u; step < 6u; step++) {
        let off = 1u << step;
        if ((step & 1u) == 0u) {
            var acc = wg_a[lid];
            if (lid >= off) {
                acc = wg_a[lid - off] + acc;
            }
            wg_b[lid] = acc;
        } else {
            var acc = wg_b[lid];
            if (lid >= off) {
                acc = wg_b[lid - off] + acc;
            }
            wg_a[lid] = acc;
        }
        workgroupBarrier();
    }
    // Enforce non-decreasing prefix sums despite f32 addition non-associativity while keeping
    // wg_a[63] bit-exact with block_sum[b].
    for (var step = 0u; step < 6u; step++) {
        let off = 1u << step;
        if ((step & 1u) == 0u) {
            var acc = wg_a[lid];
            if (lid + off < 64u) {
                acc = min(acc, wg_a[lid + off]);
            }
            wg_b[lid] = acc;
        } else {
            var acc = wg_b[lid];
            if (lid + off < 64u) {
                acc = min(acc, wg_b[lid + off]);
            }
            wg_a[lid] = acc;
        }
        workgroupBarrier();
    }
    let t = globals.budget.x;
    let bk = globals.budget.y;
    let scale = bitcast<f32>(atomicLoad(&counters[STAT_SCALE_BITS]));
    var base_frac = 0.0;
    if (block < block_total()) {
        base_frac = bitcast<f32>(budget[2u * t + 2u * bk + block]);
    }
    let d_inc = diffuse(base_frac, wg_a[lid] * scale);
    let d_end = diffuse(base_frac, wg_a[63u] * scale);
    wg_i_a[lid] = select(0u, lid + 1u, my_req > 0.0);
    workgroupBarrier();
    for (var off = 32u; off > 0u; off = off >> 1u) {
        if (lid < off) {
            wg_i_a[lid] = max(wg_i_a[lid], wg_i_a[lid + off]);
        }
        workgroupBarrier();
    }
    let last_act_p1 = wg_i_a[0];
    workgroupBarrier();
    var d_val = 0u;
    if (my_req > 0.0) {
        d_val = select(d_inc, d_end, lid + 1u == last_act_p1);
    }
    wg_i_a[lid] = d_val;
    workgroupBarrier();
    for (var step = 0u; step < 6u; step++) {
        let off = 1u << step;
        if ((step & 1u) == 0u) {
            var acc = wg_i_a[lid];
            if (lid >= off) {
                acc = max(wg_i_a[lid - off], acc);
            }
            wg_i_b[lid] = acc;
        } else {
            var acc = wg_i_b[lid];
            if (lid >= off) {
                acc = max(wg_i_b[lid - off], acc);
            }
            wg_i_a[lid] = acc;
        }
        workgroupBarrier();
    }
    if (i >= n) {
        return;
    }
    var d_prev = 0u;
    if (lid > 0u) {
        d_prev = wg_i_a[lid - 1u];
    }
    var m = wg_i_a[lid] - d_prev;
    if ((globals.counts.w & GLOBAL_ROUNDED_BUDGET) != 0u) {
        m = min(u32(round(my_req * scale)), COUNT_MASK);
        atomicAdd(&counters[STAT_ISSUED], m);
    }
    let obj_word = budget[t + i];
    let proxy_bit = obj_word & PROXY_BIT;
    budget[t + i] = m | proxy_bit;
    if (m > 0u) {
        var k = obj_word & COUNT_MASK;
        if (k == COUNT_MASK && globals.counts.x > COUNT_MASK) {
            k = find_object(i);
        }
        if (k < globals.counts.x) {
            let level = min(objects[k].lod.y, min(objects[k].atlas_a.w, 31u));
            let items = item_count(m, level);
            let grp = min(objects[k].mode.x, MAX_GROUPS - 1u);
            atomicAdd(&counters[COUNTER_GROUP_COUNT + grp], items);
            if (proxy_bit != 0u) {
                atomicAdd(&counters[STAT_PROXY], m);
            }
        }
    }
}

@compute @workgroup_size(64)
fn layout_groups(@builtin(local_invocation_index) g: u32) {
    let capacity = min(globals.caps.x, arrayLength(&work_items));
    var raw = 0u;
    if (g < globals.caps.z) {
        raw = min(atomicLoad(&counters[COUNTER_GROUP_COUNT + g]), capacity);
    }
    wg_i_a[g] = raw;
    workgroupBarrier();
    for (var step = 0u; step < 6u; step++) {
        let off = 1u << step;
        if ((step & 1u) == 0u) {
            var acc = wg_i_a[g];
            if (g >= off) {
                acc = clamp_add(wg_i_a[g - off], acc, capacity);
            }
            wg_i_b[g] = acc;
        } else {
            var acc = wg_i_b[g];
            if (g >= off) {
                acc = clamp_add(wg_i_b[g - off], acc, capacity);
            }
            wg_i_a[g] = acc;
        }
        workgroupBarrier();
    }
    let total = wg_i_a[g];
    var base = 0u;
    if (g > 0u) {
        base = wg_i_a[g - 1u];
    }
    let c = total - base;
    atomicStore(&counters[COUNTER_GROUP_COUNT + g], c);
    atomicStore(&counters[COUNTER_GROUP_BASE + g], base);
    atomicStore(&counters[COUNTER_GROUP_CURSOR + g], 0u);
    if (c == 0u) {
        indirect[3u * g] = 0u;
        indirect[3u * g + 1u] = 0u;
        indirect[3u * g + 2u] = 0u;
    } else {
        indirect[3u * g] = min(c, GROUP_ROW);
        indirect[3u * g + 1u] = (c + GROUP_ROW - 1u) / GROUP_ROW;
        indirect[3u * g + 2u] = 1u;
    }
    if (g == 63u) {
        atomicStore(&counters[STAT_ITEMS], total);
    }
}

@compute @workgroup_size(64)
fn emit(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = thread_index(gid, nwg);
    if (i >= instance_total()) {
        return;
    }
    let word = budget[globals.budget.x + i];
    let m = word & COUNT_MASK;
    if (m == 0u) {
        return;
    }
    let k = find_object(i);
    if (k == NONE) {
        return;
    }
    let level = min(objects[k].lod.y, min(objects[k].atlas_a.w, 31u));
    let items = item_count(m, level);
    let grp = min(objects[k].mode.x, MAX_GROUPS - 1u);
    let node = i - objects[k].lod.x;
    let object_word = k | select(0u, ITEM_PROXY, (word & PROXY_BIT) != 0u);
    let limit = atomicLoad(&counters[COUNTER_GROUP_COUNT + grp]);
    let base = atomicLoad(&counters[COUNTER_GROUP_BASE + grp]);
    if (atomicLoad(&counters[COUNTER_GROUP_CURSOR + grp]) >= limit) {
        atomicAdd(&counters[STAT_OVERFLOW], items);
        return;
    }
    let start = atomicAdd(&counters[COUNTER_GROUP_CURSOR + grp], items);
    if (start >= limit) {
        atomicAdd(&counters[STAT_OVERFLOW], items);
    } else {
        let fit = min(items, limit - start);
        if (fit < items) {
            atomicAdd(&counters[STAT_OVERFLOW], items - fit);
        }
        for (var n = 0u; n < fit; n++) {
            work_items[base + start + n] = WorkItem(object_word, node, n, m);
        }
    }
}
