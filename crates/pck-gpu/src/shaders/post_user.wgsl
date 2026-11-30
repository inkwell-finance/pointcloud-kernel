// Template of a user post pass: the body defines `post_pixel`.
//#include "abi"
//#include "post_io"

{{POST_BODY}}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(src_color);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let c = textureLoad(src_color, p, 0);
    let d = textureLoad(src_depth, p, 0).r;
    textureStore(dst_color, p, post_pixel(c, d, p));
}
