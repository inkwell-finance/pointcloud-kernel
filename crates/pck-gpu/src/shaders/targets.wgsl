//#include "abi"
// Raster-side render targets (group 2). Include "abi" first.
//#if INT64
@group(2) @binding(0) var<storage, read_write> vis: array<atomic<u64>>;
//#else
@group(2) @binding(0) var<storage, read_write> vis: array<atomic<u32>>;
//#endif
@group(2) @binding(1) var<storage, read_write> acc: array<atomic<u32>>;
@group(2) @binding(2) var<storage, read_write> energy: array<atomic<u32>>;

//#if INT64
fn vis_depth_max(pix: u32, inv: u32) {
    atomicMax(&vis[pix], u64(inv) << 32u);
}
fn vis_depth_obj_max(pix: u32, key: u32, obj_key: u32) {
    atomicMax(&vis[pix], (u64(key) << 32u) | u64(obj_key));
}
fn vis_hq_can_beat(pix: u32, key: u32, obj_key: u32) -> bool {
    return ((u64(key) << 32u) | u64(obj_key)) > atomicLoad(&vis[pix]);
}
fn vis_load_inv(pix: u32) -> u32 {
    return u32(atomicLoad(&vis[pix]) >> 32u);
}
//#else
fn vis_depth_max(pix: u32, inv: u32) {
    atomicMax(&vis[pix], inv);
}
fn vis_depth_obj_max(pix: u32, key: u32, obj_key: u32) {
    atomicMax(&vis[pix], key);
}
fn vis_hq_can_beat(pix: u32, key: u32, obj_key: u32) -> bool {
    return key > atomicLoad(&vis[pix]);
}
fn vis_load_inv(pix: u32) -> u32 {
    return atomicLoad(&vis[pix]);
}
//#endif

//#if SUBGROUPS
fn first_ballot_lane(m: vec4<u32>) -> u32 {
    if (m.x != 0u) {
        return firstTrailingBit(m.x);
    }
    if (m.y != 0u) {
        return 32u + firstTrailingBit(m.y);
    }
    if (m.z != 0u) {
        return 64u + firstTrailingBit(m.z);
    }
    return 96u + firstTrailingBit(m.w);
}

fn vis_depth_coalesce(pix: u32, key: u32, sg_id: u32) {
    var pending = true;
    var mask = subgroupBallot(true);
    for (var iter = 0u; iter < 8u; iter = iter + 1u) {
        if ((mask.x | mask.y | mask.z | mask.w) == 0u) {
            break;
        }
        let first = first_ballot_lane(mask);
        let dst_pix = subgroupShuffle(pix, first);
        let mine = pending && (pix == dst_pix);
        let best = subgroupMax(select(0u, key, mine));
        let wfirst = first_ballot_lane(subgroupBallot(mine && (key == best)));
        if (sg_id == wfirst) {
            vis_depth_max(dst_pix, best);
        }
        if (mine) {
            pending = false;
        }
        if (iter + 1u < 8u) {
            mask = subgroupBallot(pending);
        }
    }
    if (pending) {
        vis_depth_max(pix, key);
    }
}

fn vis_depth_obj_coalesce(pix: u32, key: u32, obj_key: u32, sg_id: u32) {
    var pending = true;
    var mask = subgroupBallot(true);
    for (var iter = 0u; iter < 8u; iter = iter + 1u) {
        if ((mask.x | mask.y | mask.z | mask.w) == 0u) {
            break;
        }
        let first = first_ballot_lane(mask);
        let dst_pix = subgroupShuffle(pix, first);
        let mine = pending && (pix == dst_pix);
        let best = subgroupMax(select(0u, key, mine));
        let wfirst = first_ballot_lane(subgroupBallot(mine && (key == best)));
        if (sg_id == wfirst) {
            vis_depth_obj_max(dst_pix, best, obj_key);
        }
        if (mine) {
            pending = false;
        }
        if (iter + 1u < 8u) {
            mask = subgroupBallot(pending);
        }
    }
    if (pending) {
        vis_depth_obj_max(pix, key, obj_key);
    }
}

fn acc_color_coalesce(pix: u32, col: u32, obj_key: u32, sg_id: u32) {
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
            atomicMax(&acc[5u * dst_pix], best);
            atomicMax(&acc[5u * dst_pix + 1u], obj_key);
        }
        if (mine) {
            pending = false;
        }
        if (iter + 1u < 8u) {
            mask = subgroupBallot(pending);
        }
    }
    if (pending) {
        atomicMax(&acc[5u * pix], col);
        atomicMax(&acc[5u * pix + 1u], obj_key);
    }
}
//#else
fn vis_depth_coalesce(pix: u32, key: u32, sg_id: u32) {
    vis_depth_max(pix, key);
}

fn vis_depth_obj_coalesce(pix: u32, key: u32, obj_key: u32, sg_id: u32) {
    vis_depth_obj_max(pix, key, obj_key);
}

fn acc_color_coalesce(pix: u32, col: u32, obj_key: u32, sg_id: u32) {
    atomicMax(&acc[5u * pix], col);
    atomicMax(&acc[5u * pix + 1u], obj_key);
}
//#endif
