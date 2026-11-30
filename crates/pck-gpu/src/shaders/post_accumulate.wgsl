//#include "abi"
//#include "post_io"
//#include "accumulate_params"

@group(1) @binding(0) var<uniform> params: AccumulateParams;
@group(1) @binding(1) var hist_in: texture_2d<f32>;
@group(1) @binding(2) var hist_out: texture_storage_2d<rgba32float, write>;

// Running mean: history holds (sum of rgb * alpha, sum of alpha).
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(src_color);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let c = textureLoad(src_color, p, 0);
    var h = vec4<f32>(0.0);
    if (params.counts.x == 0u) {
        h = textureLoad(hist_in, p, 0);
    }
    h += vec4<f32>(c.rgb * c.a, c.a);
    textureStore(hist_out, p, h);
    let w = max(h.w, 1.0);
    textureStore(dst_color, p, vec4<f32>(h.rgb / w, min(h.w, 1.0)));
}
