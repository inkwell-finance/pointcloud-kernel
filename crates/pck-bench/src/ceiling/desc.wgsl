// Untimed prepass: the same lane evaluation as the direct kernel, but the destination
// distribution is written as descriptors (pixel, depth key, packed colour) per slot
// `(item * WORKGROUP_SIZE + lane) * SAMPLES_PER_THREAD + step`. Invalid slots carry pixel
// 0xFFFFFFFF.

@group(1) @binding(0) var<storage, read> items: array<WorkItem>;
@group(1) @binding(1) var<storage, read_write> dpix: array<u32>;
@group(1) @binding(2) var<storage, read_write> dinv: array<u32>;
@group(1) @binding(3) var<storage, read_write> dcol: array<u32>;

@compute @workgroup_size(CEIL_WG)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let g = (wid.y * nwg.x + wid.x) * CEIL_WG + lid;
    if (g >= arrayLength(&items) * WORKGROUP_SIZE) {
        return;
    }
    let slot0 = g * SAMPLES_PER_THREAD;
    for (var s = 0u; s < SAMPLES_PER_THREAD; s = s + 1u) {
        dpix[slot0 + s] = 0xFFFFFFFFu;
        dinv[slot0 + s] = 0u;
        dcol[slot0 + s] = 0u;
    }
    let item = items[g / WORKGROUP_SIZE];
    let lane = ceil_lane(item, g % WORKGROUP_SIZE);
    if (!lane.ok) {
        return;
    }
    let level = objects[item.object & 0x7FFFFFFFu].lod.y;
    let q = objects[item.object & 0x7FFFFFFFu].lod.w;
    let leaf = ceil_leaf(item, lane.c);
    for (var s = 0u; s < SAMPLES_PER_THREAD; s = s + 1u) {
        let k = ceil_k(lane, level, item.m, s);
        if (k == NONE) {
            break;
        }
        let r = ceil_sample(leaf, select_logical(k, level, q, 0u).y);
        if (r.ok) {
            dpix[slot0 + s] = r.pix;
            dinv[slot0 + s] = r.inv;
            dcol[slot0 + s] = r.col;
        }
    }
}
