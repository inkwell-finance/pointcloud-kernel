// Tonemap pass: identity, ACES filmic fit, or exponential exposure.
//#include "abi"
//#include "post_io"
//#include "tonemap_params"

@group(1) @binding(0) var<uniform> params: TonemapParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(src_color);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let c = textureLoad(src_color, p, 0);
    var rgb = c.rgb;
    if (params.mode == 1u) {
        let x = rgb * params.exposure;
        rgb = clamp((x * (2.51 * x + vec3<f32>(0.03))) / (x * (2.43 * x + vec3<f32>(0.59)) + vec3<f32>(0.14)), vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (params.mode == 2u) {
        rgb = vec3<f32>(1.0) - exp(-params.exposure * rgb);
    }
    textureStore(dst_color, p, vec4<f32>(rgb, c.a));
}
