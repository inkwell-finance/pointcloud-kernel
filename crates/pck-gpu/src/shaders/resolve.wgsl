//#include "abi"
// Resolve passes: raw targets to linear colour and view depth. Include "abi" first.
// Declared with u32 views so no atomics are needed. Under INT64 `vis` has two words per pixel:
// word 0 payload, word 1 depth key.
@group(0) @binding(0) var<storage, read> vis: array<u32>;
@group(0) @binding(1) var<storage, read_write> acc: array<u32>;
@group(0) @binding(2) var<storage, read_write> ref_depth: array<u32>;
@group(0) @binding(3) var<uniform> globals: Globals;
@group(0) @binding(4) var color: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var depth: texture_storage_2d<r32float, write>;

fn target_size() -> vec2<u32> {
    return textureDimensions(color);
}

fn depth_key(pix: u32) -> u32 {
//#if INT64
    return vis[2u * pix + 1u];
//#else
    return vis[pix];
//#endif
}

fn fast_payload(pix: u32) -> u32 {
//#if INT64
    return vis[2u * pix];
//#else
    return acc[5u * pix];
//#endif
}

fn srgb_decode(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn store_pixel(p: vec2<u32>, rgb: vec3<f32>, a: f32, d: f32) {
    textureStore(color, vec2<i32>(p), vec4<f32>(rgb, a));
    textureStore(depth, vec2<i32>(p), vec4<f32>(d, 0.0, 0.0, 0.0));
}

fn resolve_fast_pixel(p: vec2<u32>, size: vec2<u32>) -> u32 {
    let pix = p.y * size.x + p.x;
    let inv = depth_key(pix);
    if (inv == 0u) {
        store_pixel(p, vec3<f32>(0.0), 0.0, 0.0);
        return 0u;
    }
    let packed = fast_payload(pix);
    let r = f32(packed & 255u) / 255.0;
    let g = f32((packed >> 8u) & 255u) / 255.0;
    let b = f32((packed >> 16u) & 255u) / 255.0;
    let rgb = vec3<f32>(srgb_decode(r), srgb_decode(g), srgb_decode(b));
    let d = bitcast<f32>(~inv);
    store_pixel(p, rgb, 1.0, d);
    return select(0u, 1u, d > 0.0);
}

fn resolve_hq_pixel(p: vec2<u32>, size: vec2<u32>) -> u32 {
    let pix = p.y * size.x + p.x;
    let count = acc[5u * pix + 3u];
    let inv = depth_key(pix);
    if (count == 0u || inv == 0u) {
        store_pixel(p, vec3<f32>(0.0), 0.0, 0.0);
        return 0u;
    }
    let n = f32(count);
    let rgb = vec3<f32>(
        f32(acc[5u * pix]),
        f32(acc[5u * pix + 1u]),
        f32(acc[5u * pix + 2u]),
    ) / (n * ACC_SCALE);
    // The HQ key carries the facing bit in its least significant bit; mask it before decoding.
    let dmin = bitcast<f32>(~(inv & 0xFFFFFFFEu));
    let dsum = f32(acc[5u * pix + 4u]);
    let tol = max(globals.density.z, 0.0);
    let d = dmin * (1.0 + (dsum / (n * ACC_SCALE)) * tol);
    store_pixel(p, rgb, 1.0, d);
    return select(0u, 1u, d > 0.0);
}

@compute @workgroup_size(8, 8)
fn resolve_fast(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = target_size();
    if (gid.x >= size.x || gid.y >= size.y) {
        return;
    }
    let _vis = resolve_fast_pixel(gid.xy, size);
}

@compute @workgroup_size(8, 8)
fn resolve_hq(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = target_size();
    if (gid.x >= size.x || gid.y >= size.y) {
        return;
    }
    let _vis = resolve_hq_pixel(gid.xy, size);
}

@compute @workgroup_size(8, 8)
fn reconcile(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = target_size();
    if (gid.x >= size.x || gid.y >= size.y) {
        return;
    }
    let pix = gid.y * size.x + gid.x;
    let cur = depth_key(pix) & 0xFFFFFFFEu; // drop the HQ facing bit
    if (cur == 0u) {
        return;
    }
    let prev = ref_depth[pix];
    var reset = prev == 0u;
    if (!reset) {
        let d_cur = bitcast<f32>(~cur);
        let d_ref = bitcast<f32>(~prev);
        reset = d_cur < d_ref * (1.0 - globals.density.z);
    }
    if (reset) {
        for (var k = 0u; k < 5u; k = k + 1u) {
            acc[5u * pix + k] = 0u;
        }
        ref_depth[pix] = cur;
    }
}

// Work counters (binding 0) and optional standalone depth input (binding 1).
@group(1) @binding(0) var<storage, read_write> counters: array<atomic<u32>>;
@group(1) @binding(1) var depth_in: texture_2d<f32>;

var<workgroup> wg_vis: array<u32, 64>;

fn reduce_visible(lid: u32, vis_bit: u32) {
    wg_vis[lid] = vis_bit;
    workgroupBarrier();
    for (var off = 32u; off > 0u; off = off >> 1u) {
        if (lid < off) {
            wg_vis[lid] = wg_vis[lid] + wg_vis[lid + off];
        }
        workgroupBarrier();
    }
    if (lid == 0u && wg_vis[0] > 0u) {
        atomicAdd(&counters[STAT_VISIBLE], wg_vis[0]);
    }
}

@compute @workgroup_size(8, 8)
fn resolve_fast_counted(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let size = target_size();
    var vis_bit = 0u;
    if (gid.x < size.x && gid.y < size.y) {
        vis_bit = resolve_fast_pixel(gid.xy, size);
    }
    reduce_visible(lid, vis_bit);
}

@compute @workgroup_size(8, 8)
fn resolve_hq_counted(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let size = target_size();
    var vis_bit = 0u;
    if (gid.x < size.x && gid.y < size.y) {
        vis_bit = resolve_hq_pixel(gid.xy, size);
    }
    reduce_visible(lid, vis_bit);
}

@compute @workgroup_size(8, 8)
fn visible_count(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let size = textureDimensions(depth_in);
    var vis_bit = 0u;
    if (gid.x < size.x && gid.y < size.y) {
        if (textureLoad(depth_in, vec2<i32>(gid.xy), 0).x > 0.0) {
            vis_bit = 1u;
        }
    }
    reduce_visible(lid, vis_bit);
}
