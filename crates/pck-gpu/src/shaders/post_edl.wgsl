//#include "abi"
//#include "post_io"
//#include "edl_params"

@group(1) @binding(0) var<uniform> params: EdlParams;

fn depth_or_zero(q: vec2<i32>, idims: vec2<i32>) -> f32 {
    if (q.x < 0 || q.y < 0 || q.x >= idims.x || q.y >= idims.y) {
        return 0.0;
    }
    return textureLoad(src_depth, q, 0).x;
}

// Eye-dome lighting: darken a pixel that sits behind its axis neighbours.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(src_depth);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let idims = vec2<i32>(dims);
    let c = textureLoad(src_color, p, 0);
    let d = textureLoad(src_depth, p, 0).x;
    if (d <= 0.0) {
        textureStore(dst_color, p, c);
        return;
    }
    let r = i32(params.counts.x);
    let ld = log2(d);
    var sum = 0.0;
    for (var i = 0; i < 4; i++) {
        var off = vec2<i32>(r, 0);
        if (i == 1) {
            off = vec2<i32>(-r, 0);
        } else if (i == 2) {
            off = vec2<i32>(0, r);
        } else if (i == 3) {
            off = vec2<i32>(0, -r);
        }
        let dn = depth_or_zero(p + off, idims);
        if (dn > 0.0) {
            sum += max(0.0, ld - log2(dn));
        }
    }
    let response = sum * 0.25;
    let shade = exp(-response * 300.0 * globals.density.w);
    textureStore(dst_color, p, vec4<f32>(c.rgb * shade, c.a));
}
