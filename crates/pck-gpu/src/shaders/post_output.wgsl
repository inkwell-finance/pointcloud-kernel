// Output encode: background composite, clamp, exact sRGB encode. Also stores the linear colour
// and the depth that reached the encode so tests and tools can read them back.
@group(0) @binding(0) var in_color: texture_2d<f32>;
@group(0) @binding(1) var in_depth: texture_2d<f32>;
@group(0) @binding(2) var<uniform> background: vec4<f32>;
@group(0) @binding(3) var out_srgb: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(4) var out_linear: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var out_depth: texture_storage_2d<r32float, write>;

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return select(1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055), 12.92 * c, c <= vec3<f32>(0.0031308));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(in_color);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let c = textureLoad(in_color, p, 0);
    let d = textureLoad(in_depth, p, 0).r;
    let rgb = clamp(c.rgb + background.rgb * (1.0 - c.a), vec3<f32>(0.0), vec3<f32>(1.0));
    let flags = u32(background.w);
    textureStore(out_srgb, p, vec4<f32>(linear_to_srgb(rgb), 1.0));
    if ((flags & 1u) != 0u) {
        textureStore(out_linear, p, c);
    }
    if ((flags & 2u) != 0u) {
        textureStore(out_depth, p, vec4<f32>(d, 0.0, 0.0, 0.0));
    }
}
