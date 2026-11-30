// Energy pass: adds the additive-splat energy accumulation to the colour.
//#include "abi"
//#include "post_io"
//#include "energy_params"

@group(1) @binding(0) var<storage, read> energy_words: array<u32>;
@group(1) @binding(1) var<uniform> params: EnergyParams;

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(src_color);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let c = textureLoad(src_color, p, 0);
    let base = (gid.y * dims.x + gid.x) * 4u;
    if (base + 3u >= arrayLength(&energy_words)) {
        textureStore(dst_color, p, c);
        return;
    }
    let w = vec4<u32>(energy_words[base], energy_words[base + 1u], energy_words[base + 2u], energy_words[base + 3u]);
    if (all(w == vec4<u32>(0u))) {
        textureStore(dst_color, p, c);
        return;
    }
    let e = vec4<f32>(w) / ENERGY_SCALE;
    var out = c;
    if (params.mode == 0u) {
        out = vec4<f32>(c.rgb + e.rgb, max(c.a, min(1.0, max(e.r, max(e.g, e.b)))));
    } else {
        let a = clamp(e.a, 0.0, 1.0);
        let disp = clamp(e.rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * a;
        out = vec4<f32>(srgb_to_linear(disp) + c.rgb * (1.0 - a), max(c.a, a));
    }
    textureStore(dst_color, p, out);
}
