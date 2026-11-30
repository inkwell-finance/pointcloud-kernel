//#include "abi"
//#include "post_io"
//#include "hole_fill_params"

@group(1) @binding(0) var<uniform> params: HoleFillParams;

// One depth-aware fill iteration. The decision uses depth only, never colour.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(src_depth);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let idims = vec2<i32>(dims);
    let d = textureLoad(src_depth, p, 0).x;
    let leak_ratio = params.values.x;
    let min_n = params.counts.x;

    var near = 3.0e38;
    var has_nb = false;
    var nb_d = array<f32, 9>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (var i = 0; i < 9; i++) {
        if (i == 4) {
            continue;
        }
        let q = p + vec2<i32>(i % 3 - 1, i / 3 - 1);
        if (q.x < 0 || q.y < 0 || q.x >= idims.x || q.y >= idims.y) {
            continue;
        }
        let dn = textureLoad(src_depth, q, 0).x;
        nb_d[i] = dn;
        if (dn > 0.0) {
            near = min(near, dn);
            has_nb = true;
        }
    }

    let empty = d <= 0.0;
    let leak = d > near * leak_ratio;
    if (!has_nb || (!empty && !leak)) {
        textureStore(dst_color, p, textureLoad(src_color, p, 0));
        textureStore(dst_depth, p, vec4<f32>(d, 0.0, 0.0, 0.0));
        return;
    }

    var count = 0u;
    var sum_c = vec3<f32>(0.0);
    var sum_d = 0.0;
    for (var i = 0; i < 9; i++) {
        let dn = nb_d[i];
        if (dn > 0.0 && dn <= near * leak_ratio) {
            let q = p + vec2<i32>(i % 3 - 1, i / 3 - 1);
            count += 1u;
            sum_c += textureLoad(src_color, q, 0).rgb;
            sum_d += dn;
        }
    }

    if (count >= min_n && count > 0u) {
        let inv = 1.0 / f32(count);
        textureStore(dst_color, p, vec4<f32>(sum_c * inv, 1.0));
        textureStore(dst_depth, p, vec4<f32>(sum_d * inv, 0.0, 0.0, 0.0));
    } else {
        textureStore(dst_color, p, textureLoad(src_color, p, 0));
        textureStore(dst_depth, p, vec4<f32>(d, 0.0, 0.0, 0.0));
    }
}
