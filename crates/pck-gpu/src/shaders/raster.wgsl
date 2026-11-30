// Compute rasterizer: one workgroup = one work item (ARCHITECTURE 7.5 / 7.6).
// Exactly one of FAST_U64, FAST_U64_SG, FAST_DEPTH, FAST_COLOR (no int64), FAST_COLOR_64, FAST_COLOR_64_SG, HQ_DEPTH, HQ_COLOR, ADDITIVE, CAPTURE is defined.
//#include "point"
//#include "work_raster"
//#include "group"
//#if CAPTURE
@group(2) @binding(0) var<storage, read_write> capture: array<CaptureRecord>;
//#else
//#include "targets"
//#endif

// 1 when the shading normal faces the eye (`cam_pos.xyz` of the globals), else 0.
fn facing_bit(pos: vec3<f32>, normal: vec3<f32>) -> u32 {
    return select(0u, 1u, dot(normal, globals.cam_pos.xyz - pos) >= 0.0);
}

fn srgb_encode(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.0031308) {
        return 12.92 * x;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn pack_srgb8(c: vec3<f32>) -> u32 {
    let r = u32(round(srgb_encode(c.x) * 255.0));
    let g = u32(round(srgb_encode(c.y) * 255.0));
    let b = u32(round(srgb_encode(c.z) * 255.0));
    return r | (g << 8u) | (b << 16u) | (255u << 24u);
}

fn shade_lit(color: vec3<f32>, normal: vec3<f32>, flags: u32) -> vec3<f32> {
    if ((flags & OBJ_UNLIT) != 0u) {
        return color;
    }
    var ndl = dot(normal, globals.light.xyz);
    if ((flags & OBJ_TWO_SIDED) != 0u) {
        ndl = abs(ndl);
    } else {
        ndl = max(ndl, 0.0);
    }
    let ambient = globals.light.w;
    return color * (ambient + (1.0 - ambient) * ndl);
}

//#if ADDITIVE
// Adds one covered pixel's energy unless an opaque surface in `vis` is nearer than the sample.
fn energy_add(q: u32, inv: u32, rgb: vec3<f32>, wa: f32) {
    let a = max(wa, 0.0);
    if (!(a > 0.0)) {
        return;
    }
    let occ = vis_load_inv(q);
    if (occ != 0u && inv < occ) {
        return;
    }
    let e = clamp(rgb * a * ENERGY_SCALE, vec3<f32>(0.0), vec3<f32>(4294967040.0));
    let ea = min(a * a * ENERGY_SCALE, 4294967040.0);
    atomicAdd(&energy[4u * q + 0u], u32(round(e.x)));
    atomicAdd(&energy[4u * q + 1u], u32(round(e.y)));
    atomicAdd(&energy[4u * q + 2u], u32(round(e.z)));
    atomicAdd(&energy[4u * q + 3u], u32(round(ea)));
}
//#endif

// Tile grid of a node with `m` samples at `level`: (residue blocks RB, iteration blocks IB).
// Identical to `tile_grid` of budget.wgsl: a work item is tile `n = rb + RB * ib` of the grid over
// the ordinals k = c + (i << level); lane `lid` takes residue `c0 + (lid & (R - 1))` and
// iterations `i0 + (lid >> Rl) + s * cols`, so a lane keeps one leaf for all its steps.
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

@compute @workgroup_size(128)
//#if SUBGROUPS
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32, @builtin(subgroup_invocation_id) sg_id: u32) {
//#else
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let sg_id = 0u;
//#endif
//#if STRICT_MATH
    pck_fp_zero = globals.counts.w & GLOBAL_FP_OPAQUE_ZERO;
//#endif
    let group = group_params.group;
    let count = atomicLoad(&counters[COUNTER_GROUP_COUNT + group]);
    let idx = wid.y * GROUP_ROW + wid.x;
    if (idx >= count) {
        return;
    }
    let item = work_items[atomicLoad(&counters[COUNTER_GROUP_BASE + group]) + idx];
    let object = item.object & 0x7FFFFFFFu;
    let proxy = (item.object >> 31u) == 1u;
    let flags = objects[object].mode.z;
    let width = u32(globals.viewport.x);
    let height = u32(globals.viewport.y);
    let p = min(objects[object].atlas_a.w, 31u);
    let level = min(objects[object].lod.y, p);
    let q = objects[object].lod.w;
    let m = item.m;
    if (m == 0u) {
        return;
    }

    var scramble = 0u;
    if ((globals.counts.w & GLOBAL_PROGRESSIVE) != 0u) {
        scramble = pcg3d(vec3<u32>(globals.counts.z, item.node ^ (object * 0x9E3779B9u), globals.caps.w)).x;
    }
    let hashed = (globals.counts.w & GLOBAL_HASHED_SAMPLER) != 0u;

    // Ablation baseline (GLOBAL_ORDINAL_ITEMS): an item covers consecutive ordinals and every
    // sample fetches its leaf context; the default decodes a tile of the residue grid.
    let ordinal = (globals.counts.w & GLOBAL_ORDINAL_ITEMS) != 0u;
    var steps = SAMPLES_PER_THREAD_ORDINAL;
    var c = 0u;
    var i_first = 0u;
    var iters = 1u;
    var cols = 1u;
    if (!ordinal) {
        steps = SAMPLES_PER_THREAD;
        let grid = tile_grid(m, level);
        let rl = min(level, 7u);
        cols = WORKGROUP_SIZE >> rl;
        c = (item.tile % grid.x) * (1u << rl) + (lid & ((1u << rl) - 1u));
        i_first = (item.tile / grid.x) * SAMPLES_PER_THREAD * cols + (lid >> rl);
        if (level < 32u) {
            if (c >= (1u << level)) {
                return;
            }
            iters = ((m - 1u) >> level) + 1u;
        }
        if (i_first >= iters) {
            return;
        }
        var k_first = c;
        if (level < 32u) {
            k_first = c + (i_first << level);
        }
        if (k_first >= m) {
            return;
        }
    }

    // Everything that depends only on the leaf, once per lane: the leaf of residue `c` is the
    // same for every ordinal of the residue (select_logical's leaf_rel reads only the low
    // `level` bits of k). The hashed sampler and the ordinal baseline have no such structure
    // and fetch per sample.
    var base = 0u;
    if (level < 32u) {
        base = item.node << level;
    }
    var proxy_node = NONE;
    if (proxy) {
        proxy_node = item.node;
    }
    var leaf_ctx: LeafCtx;
    if (!hashed && !ordinal) {
        leaf_ctx = leaf_begin(object, base + select_logical(c, level, q, scramble).x, proxy_node);
        if (leaf_ctx.empty) {
            return;
        }
    }

    let is_ortho = globals.proj[3][3] != 0.0;
    let near = globals.viewport.w;
    let plain = (globals.counts.w & GLOBAL_PLAIN_TOLERANCE) != 0u;
    let tol = globals.density.z;
    let obj_energy = objects[object].shade.w;

    for (var s = 0u; s < steps; s = s + 1u) {
        var k = 0u;
        if (ordinal) {
            k = item.tile * ITEM_SAMPLES_ORDINAL + s * WORKGROUP_SIZE + lid;
            if (k >= m) {
                break;
            }
        } else {
            let i = i_first + s * cols;
            if (i >= iters) {
                break;
            }
            k = c;
            if (level < 32u) {
                k = c + (i << level);
            }
            if (k >= m) {
                break;
            }
        }
        var p: PointEval;
        if (hashed) {
            let sel = select_hashed(k, level, q, scramble);
            p = eval_address(object, base + sel.x, sel.y, proxy_node);
        } else if (ordinal) {
            let sel = select_logical(k, level, q, scramble);
            p = eval_address(object, base + sel.x, sel.y, proxy_node);
        } else {
            p = eval_in_leaf(leaf_ctx, select_logical(k, level, q, scramble).y);
        }
        if (p.valid == 0u) {
            continue;
        }
        let clip = globals.view_proj * vec4<f32>(p.pos, 1.0);
        var d = clip.w;
        if (is_ortho) {
            d = -(globals.view * vec4<f32>(p.pos, 1.0)).z;
        }
        if (!(clip.w > 0.0 && d > near && d > 0.0)) {
            continue;
        }
        if (!(clip.z >= 0.0 && clip.z <= clip.w)) {
            continue;
        }
        let ndc = clip.xy / clip.w;
        if (!(abs(ndc.x) <= 1.0 && abs(ndc.y) <= 1.0)) {
            continue;
        }
        let fx = (ndc.x * 0.5 + 0.5) * f32(width);
        let fy = (0.5 - ndc.y * 0.5) * f32(height);
        let px = min(u32(fx), width - 1u);
        let py = min(u32(fy), height - 1u);
        let pix = py * width + px;
        let inv = ~bitcast<u32>(d);

//#if FAST_U64
        if (inv < vis_load_inv(pix)) {
            continue;
        }
        let lit = shade_lit(p.color.rgb, p.normal, flags);
        atomicMax(&vis[pix], (u64(inv) << 32u) | u64(pack_srgb8(lit)));
//#endif
//#if FAST_U64_SG
        if (inv < vis_load_inv(pix)) {
            continue;
        }
        var pending = true;
        var mask = subgroupBallot(true);
        for (var iter = 0u; iter < 8u; iter = iter + 1u) {
            if ((mask.x | mask.y | mask.z | mask.w) == 0u) {
                break;
            }
            let first = first_ballot_lane(mask);
            let dst_pix = subgroupShuffle(pix, first);
            let mine = pending && (pix == dst_pix);
            let best_inv = subgroupMax(select(0u, inv, mine));
            let win_inv = mine && (inv == best_inv);
            var col = 0u;
            if (win_inv) {
                col = pack_srgb8(shade_lit(p.color.rgb, p.normal, flags));
            }
            let best_col = subgroupMax(col);
            let wfirst = first_ballot_lane(subgroupBallot(win_inv && (col == best_col)));
            if (sg_id == wfirst) {
                atomicMax(&vis[dst_pix], (u64(best_inv) << 32u) | u64(best_col));
            }
            if (mine) {
                pending = false;
            }
            if (iter + 1u < 8u) {
                mask = subgroupBallot(pending);
            }
        }
        if (pending) {
            let lit = shade_lit(p.color.rgb, p.normal, flags);
            atomicMax(&vis[pix], (u64(inv) << 32u) | u64(pack_srgb8(lit)));
        }
//#endif
//#if FAST_DEPTH
        if (inv <= vis_load_inv(pix)) {
            continue;
        }
        vis_depth_coalesce(pix, inv, sg_id);
//#endif
//#if FAST_COLOR
        if (inv != vis_load_inv(pix)) {
            continue;
        }
        let lit = shade_lit(p.color.rgb, p.normal, flags);
        acc_color_coalesce(pix, pack_srgb8(lit), sg_id);
//#endif
//#if FAST_COLOR_64
        if (inv != vis_load_inv(pix)) {
            continue;
        }
        let lit = shade_lit(p.color.rgb, p.normal, flags);
        atomicMax(&vis[pix], (u64(inv) << 32u) | u64(pack_srgb8(lit)));
//#endif
//#if FAST_COLOR_64_SG
        if (inv != vis_load_inv(pix)) {
            continue;
        }
        let lit = shade_lit(p.color.rgb, p.normal, flags);
        let col = pack_srgb8(lit);
        var pending = true;
        var mask = subgroupBallot(true);
        for (var iter = 0u; iter < 8u; iter = iter + 1u) {
            if ((mask.x | mask.y | mask.z | mask.w) == 0u) {
                break;
            }
            let first = first_ballot_lane(mask);
            let dst_pix = subgroupShuffle(pix, first);
            let mine = pending && (pix == dst_pix);
            let best = subgroupMax(select(0u, col, mine));
            let wfirst = first_ballot_lane(subgroupBallot(mine && (col == best)));
            if (sg_id == wfirst) {
                atomicMax(&vis[dst_pix], (u64(inv) << 32u) | u64(best));
            }
            if (mine) {
                pending = false;
            }
            if (iter + 1u < 8u) {
                mask = subgroupBallot(pending);
            }
        }
        if (pending) {
            atomicMax(&vis[pix], (u64(inv) << 32u) | u64(col));
        }
//#endif
//#if HQ_DEPTH
        let cur_inv = vis_load_inv(pix);
        if ((inv | 1u) <= cur_inv) {
            continue;
        }
        // Key = 31 bits of inverted depth, then the facing bit; the nearest sample's facing wins
        // (an equal 31-bit depth resolves to front because 1 > 0).
        let hq_key = (inv & 0xFFFFFFFEu) | facing_bit(p.pos, p.normal);
        if (hq_key <= cur_inv) {
            continue;
        }
        vis_depth_coalesce(pix, hq_key, sg_id);
//#endif
//#if HQ_COLOR
        let key = vis_load_inv(pix);
        let dmin = bitcast<f32>(~(key & 0xFFFFFFFEu));
        // GLOBAL_PLAIN_TOLERANCE (ablation baseline): accumulate regardless of facing.
        if (d <= dmin * (1.0 + tol) && (plain || facing_bit(p.pos, p.normal) == (key & 1u))) {
            if (atomicLoad(&acc[5u * pix + 3u]) < 65535u) {
                let prev = atomicAdd(&acc[5u * pix + 3u], 1u);
                if (prev < 65535u) {
                    let lit = clamp(shade_lit(p.color.rgb, p.normal, flags), vec3<f32>(0.0), vec3<f32>(1.0));
                    let c = vec3<u32>(round(lit * ACC_SCALE));
                    atomicAdd(&acc[5u * pix + 0u], c.x);
                    atomicAdd(&acc[5u * pix + 1u], c.y);
                    atomicAdd(&acc[5u * pix + 2u], c.z);
                    var d_enc = 0u;
                    if (tol > 0.0) {
                        let rel = max(d / dmin - 1.0, 0.0);
                        let frac = select(min(rel / tol, 1.0), 1.0, rel >= tol);
                        d_enc = min(u32(round(frac * ACC_SCALE)), 65535u);
                    }
                    atomicAdd(&acc[5u * pix + 4u], d_enc);
                } else {
                    atomicSub(&acc[5u * pix + 3u], 1u);
                }
            }
        }
//#endif
//#if ADDITIVE
        let alpha = p.color.a * obj_energy;
        if (alpha > 0.0) {
            if (p.size <= 1.0) {
                energy_add(pix, inv, p.color.rgb, alpha);
            } else {
                let radius = min(p.size, 32.0) * 0.5;
                let x0 = max(i32(floor(fx - radius)), 0);
                let x1 = min(i32(ceil(fx + radius)), i32(width) - 1);
                let y0 = max(i32(floor(fy - radius)), 0);
                let y1 = min(i32(ceil(fy + radius)), i32(height) - 1);
                for (var y = y0; y <= y1; y = y + 1) {
                    for (var x = x0; x <= x1; x = x + 1) {
                        let dx = f32(x) + 0.5 - fx;
                        let dy = f32(y) + 0.5 - fy;
                        let dist = sqrt(dx * dx + dy * dy);
                        if (dist > radius) {
                            continue;
                        }
                        let w = 1.0 - smoothstep(0.0, 1.0, dist / radius);
                        energy_add(u32(y) * width + u32(x), inv, p.color.rgb, alpha * w);
                    }
                }
            }
        }
//#endif
//#if CAPTURE
        let slot = atomicAdd(&counters[STAT_VALID], 1u);
        if (slot < globals.budget.z) {
            capture[slot] = CaptureRecord(object, p.leaf, p.j, pix, bitcast<u32>(d));
        }
//#endif
    }
}
