// Raw atomicMax on the destination distribution of a real frame: precomputed descriptors
// (pixel, depth key, packed colour) in three coalesced arrays, nothing else.

@group(0) @binding(0) var<storage, read_write> dest: array<atomic<u64>>;
@group(0) @binding(1) var<storage, read> dpix: array<u32>;
@group(0) @binding(2) var<storage, read> dinv: array<u32>;
@group(0) @binding(3) var<storage, read> dcol: array<u32>;

const CEIL_CHUNK: u32 = CEIL_WG * CEIL_LANES;

@compute @workgroup_size(CEIL_WG)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let wg = wid.y * nwg.x + wid.x;
    let n = arrayLength(&dpix);
    for (var s = 0u; s < CEIL_LANES; s = s + 1u) {
        let v = wg * CEIL_CHUNK + s * CEIL_WG + lid;
        if (v >= n) {
            break;
        }
        atomicMax(&dest[dpix[v]], (u64(dinv[v]) << 32u) | u64(dcol[v]));
    }
}
