// Direct kernel C: consumes the product's work items (tiles) and writes the depth/colour atomic.
// The product's tiling is kept: an invocation owns one lane (all SAMPLES_PER_THREAD steps) of
// one work item, so a leaf is fetched once per lane; only the workgroup size is swept
// (CEIL_WG invocations cover CEIL_WG / WORKGROUP_SIZE items or part of one).

@group(1) @binding(0) var<storage, read> items: array<WorkItem>;
@group(1) @binding(1) var<storage, read_write> dest: array<atomic<u64>>;

@compute @workgroup_size(CEIL_WG)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let g = (wid.y * nwg.x + wid.x) * CEIL_WG + lid;
    // CEIL_LANES consecutive steps of one product lane per invocation.
    let parts = SAMPLES_PER_THREAD / CEIL_LANES;
    let unit = g / parts;
    let s0 = (g % parts) * CEIL_LANES;
    if (unit >= arrayLength(&items) * WORKGROUP_SIZE) {
        return;
    }
    let item = items[unit / WORKGROUP_SIZE];
    let lane = ceil_lane(item, unit % WORKGROUP_SIZE);
    if (!lane.ok) {
        return;
    }
    let level = objects[item.object & 0x7FFFFFFFu].lod.y;
    let q = objects[item.object & 0x7FFFFFFFu].lod.w;
    if (ceil_k(lane, level, item.m, s0) == NONE) {
        return;
    }
    let leaf = ceil_leaf(item, lane.c);
    for (var s = s0; s < s0 + CEIL_LANES; s = s + 1u) {
        let k = ceil_k(lane, level, item.m, s);
        if (k == NONE) {
            break;
        }
        let r = ceil_sample(leaf, select_logical(k, level, q, 0u).y);
        if (r.ok) {
            atomicMax(&dest[r.pix], (u64(r.inv) << 32u) | u64(r.col));
        }
    }
}
