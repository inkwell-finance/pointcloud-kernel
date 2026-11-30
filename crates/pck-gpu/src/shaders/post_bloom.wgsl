//#include "abi"
//#include "post_io"
//#include "bloom_params"

@group(1) @binding(0) var<uniform> params: BloomParams;
@group(2) @binding(0) var blurred: texture_2d<f32>;

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Bright pass: max(rgb - threshold, 0), weighted by coverage.
@compute @workgroup_size(8, 8)
fn bright(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(src_color);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let c = textureLoad(src_color, p, 0);
    let b = max(c.rgb - vec3<f32>(params.values.x), vec3<f32>(0.0)) * c.a;
    textureStore(dst_color, p, vec4<f32>(b, 0.0));
}

fn blur(gid: vec3<u32>, axis: vec2<i32>) {
    let dims = textureDimensions(src_color);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let idims = vec2<i32>(dims);
    let r = i32(params.counts.x);
    let sigma = max(f32(r) * 0.5, 0.5);
    var sum = vec3<f32>(0.0);
    var wsum = 0.0;
    for (var i = -r; i <= r; i++) {
        let q = p + axis * i;
        if (q.x < 0 || q.y < 0 || q.x >= idims.x || q.y >= idims.y) {
            continue;
        }
        let w = exp(-f32(i * i) / (2.0 * sigma * sigma));
        wsum += w;
        sum += w * textureLoad(src_color, q, 0).rgb;
    }
    textureStore(dst_color, p, vec4<f32>(sum / wsum, 0.0));
}

@compute @workgroup_size(8, 8)
fn blur_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    blur(gid, vec2<i32>(1, 0));
}

@compute @workgroup_size(8, 8)
fn blur_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    blur(gid, vec2<i32>(0, 1));
}

// Composite: rgb += strength * blurred; alpha covers the added light.
@compute @workgroup_size(8, 8)
fn composite(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(src_color);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let c = textureLoad(src_color, p, 0);
    let add = params.values.y * textureLoad(blurred, p, 0).rgb;
    textureStore(dst_color, p, vec4<f32>(c.rgb + add, max(c.a, min(1.0, luminance(add)))));
}
