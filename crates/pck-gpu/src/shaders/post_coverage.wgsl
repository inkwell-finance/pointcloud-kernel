//#include "abi"
//#include "post_io"

// Coverage resolve: blends silhouette and depth-edge pixels by the sample-count estimate of
// their coverage. Group 1: linear background colour and the per-pixel raw sample counts
// (5 words per pixel, the count at word 3; a buffer too short for the pixel means no count).
@group(1) @binding(0) var<uniform> background: vec4<f32>;
@group(1) @binding(1) var<storage, read> counts: array<u32>;

fn in_bounds(q: vec2<i32>) -> bool {
    let dims = vec2<i32>(textureDimensions(src_depth));
    return q.x >= 0 && q.y >= 0 && q.x < dims.x && q.y < dims.y;
}

fn load_depth(q: vec2<i32>) -> f32 {
    return textureLoad(src_depth, q, 0).x;
}

fn raw_count(q: vec2<i32>) -> u32 {
    let width = textureDimensions(src_depth).x;
    let idx = (u32(q.y) * width + u32(q.x)) * 5u + 3u;
    if (idx >= arrayLength(&counts)) {
        return 0u;
    }
    return counts[idx];
}

// True when a neighbour of `q` (depth `d`) is empty or farther than `d * (1 + 2 tol)`.
fn is_edge(q: vec2<i32>, d: f32, tol: f32) -> bool {
    let thr = d * (1.0 + 2.0 * tol);
    for (var i = 0; i < 9; i++) {
        if (i == 4) {
            continue;
        }
        let r = q + vec2<i32>(i % 3 - 1, i / 3 - 1);
        if (!in_bounds(r)) {
            continue;
        }
        let dn = load_depth(r);
        if (dn <= 0.0 || dn > thr) {
            return true;
        }
    }
    return false;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(src_depth);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let c = textureLoad(src_color, p, 0);
    let d = load_depth(p);
    let n = raw_count(p);
    textureStore(dst_color, p, c);
    if (d <= 0.0 || n == 0u) {
        return;
    }
    let tol = globals.density.z;
    let thr = d * (1.0 + 2.0 * tol);

    // Colour behind the edge: the farther neighbours, or the background where empty.
    var behind = vec3<f32>(0.0);
    var nb = 0u;
    for (var i = 0; i < 9; i++) {
        if (i == 4) {
            continue;
        }
        let r = p + vec2<i32>(i % 3 - 1, i / 3 - 1);
        if (!in_bounds(r)) {
            continue;
        }
        let dn = load_depth(r);
        if (dn <= 0.0) {
            behind += background.rgb;
            nb += 1u;
        } else if (dn > thr) {
            behind += textureLoad(src_color, r, 0).rgb;
            nb += 1u;
        }
    }
    if (nb == 0u) {
        return;
    }

    // Reference count: mean raw count of the interior pixels of the same surface in 5x5.
    var sum = 0.0;
    var k = 0u;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            let q = p + vec2<i32>(dx, dy);
            if (!in_bounds(q)) {
                continue;
            }
            let dq = load_depth(q);
            let cq = raw_count(q);
            if (dq <= 0.0 || cq == 0u || abs(dq - d) > 2.0 * tol * d) {
                continue;
            }
            if (is_edge(q, dq, tol)) {
                continue;
            }
            sum += f32(cq);
            k += 1u;
        }
    }
    if (k < 3u) {
        return;
    }
    let alpha = clamp(f32(n) / (sum / f32(k)), 0.0, 1.0);
    let rgb = alpha * c.rgb + (1.0 - alpha) * (behind / f32(nb));
    textureStore(dst_color, p, vec4<f32>(rgb, c.a));
}
