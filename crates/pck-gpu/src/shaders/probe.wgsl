//#include "point"

@group(1) @binding(0) var<storage, read> queries: array<ProbeQuery>;
@group(1) @binding(1) var<storage, read_write> results: array<PointEval>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
//#if STRICT_MATH
    pck_fp_zero = globals.counts.w & GLOBAL_FP_OPAQUE_ZERO;
//#endif
    let i = gid.x;
    if (i >= min(arrayLength(&queries), arrayLength(&results))) {
        return;
    }
    let qy = &queries[i];
    let proxy = ((*qy).flags & PROBE_PROXY) != 0u;
    if (((*qy).flags & PROBE_ORDINAL) != 0u) {
        results[i] = eval_ordinal((*qy).object, (*qy).a, (*qy).b, proxy);
        return;
    }
    // Address query: the proxy node is the level-L ancestor of the leaf.
    var proxy_node = NONE;
    if (proxy) {
        let p = min(objects[(*qy).object].atlas_a.w, 31u);
        let level = min(objects[(*qy).object].lod.y, p);
        proxy_node = 0u;
        if (level < 32u) {
            proxy_node = (*qy).a >> level;
        }
    }
    results[i] = eval_address((*qy).object, (*qy).a, (*qy).b, proxy_node);
}
