// Depth pyramid (HZB) + linear depth mip downsampler (compute).
// HZB level 0 holds the farthest depth of each 2x2 pixel block (every MSAA sample): each sample is read once.
// Mips follow WebGPU's floor halving; the last texel of an odd row/column folds in the third source texel, so
// texel floor(b / 2^m) of mip m always covers base texel b (moonshot_cull.wgsl hzb_visible clamps to the edge).

@group(0) @binding(0) var hzb_src_depth: texture_depth_2d;   // multisampled in the MSAA mode (moonshot.py)
override HZB_SAMPLES: i32 = 1;                                // the farthest sample of each pixel
@group(0) @binding(1) var hzb_dst0: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_hzb_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = textureDimensions(hzb_dst0);
    if (gid.x >= dst_dims.x || gid.y >= dst_dims.y) { return; }
    let src_max = vec2<i32>(textureDimensions(hzb_src_depth)) - 1;
    let q00 = vec2<i32>(gid.xy) * 2;
    let q11 = min(q00 + 1, src_max);
    let q10 = vec2<i32>(q11.x, q00.y);
    let q01 = vec2<i32>(q00.x, q11.y);
    var dmax = 0.0;
    for (var s = 0; s < HZB_SAMPLES; s++) {
        dmax = max(dmax, max(max(textureLoad(hzb_src_depth, q00, s), textureLoad(hzb_src_depth, q10, s)),
                             max(textureLoad(hzb_src_depth, q01, s), textureLoad(hzb_src_depth, q11, s))));
    }
    textureStore(hzb_dst0, vec2<i32>(gid.xy), vec4<f32>(dmax, 0.0, 0.0, 0.0));
}

@group(0) @binding(2) var hzb_src_f: texture_2d<f32>;
@group(0) @binding(3) var hzb_dst_f: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_hzb_mip(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = vec2<i32>(textureDimensions(hzb_dst_f));
    let p = vec2<i32>(gid.xy);
    if (p.x >= dst_dims.x || p.y >= dst_dims.y) { return; }
    let src_dims = vec2<i32>(textureDimensions(hzb_src_f));
    let b = p * 2;
    let fold = (p == dst_dims - 1) & ((src_dims & vec2<i32>(1)) == vec2<i32>(1));
    let e = min(b + 1 + select(vec2<i32>(0), vec2<i32>(1), fold), src_dims - 1);
    var d = 0.0;
    for (var y = b.y; y <= e.y; y++) {
        for (var x = b.x; x <= e.x; x++) {
            d = max(d, textureLoad(hzb_src_f, vec2<i32>(x, y), 0).x);
        }
    }
    textureStore(hzb_dst_f, p, vec4<f32>(d, 0.0, 0.0, 0.0));
}

// Parity-selected linear depth mip (same pattern as post_dmip.wgsl: avoids averaging across silhouettes).
@compute @workgroup_size(8, 8, 1)
fn cs_dmip(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = textureDimensions(hzb_dst_f);
    if (gid.x >= dst_dims.x || gid.y >= dst_dims.y) { return; }
    let src_max = vec2<i32>(textureDimensions(hzb_src_f)) - 1;
    let p = vec2<i32>(gid.xy);
    let q = min(p * 2 + vec2<i32>(p.y & 1, p.x & 1), src_max);
    let d = textureLoad(hzb_src_f, q, 0).x;
    textureStore(hzb_dst_f, p, vec4<f32>(d, 0.0, 0.0, 0.0));
}
