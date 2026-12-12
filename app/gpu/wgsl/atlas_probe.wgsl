// Structure id + 1 and depth of the last atlas frame at a list of pixels (top-left rows), in one dispatch:
// picking, world points and the label probes of app/viewport.py (WgpuAtlasRenderer._probe).
// Outside the frame: id 0 and a NaN depth.

@group(0) @binding(0) var p_id: texture_2d<u32>;
@group(0) @binding(1) var p_depth: texture_depth_2d;
@group(0) @binding(2) var<storage, read> p_pts: array<vec2<i32>>;
@group(0) @binding(3) var<storage, read_write> p_out: array<vec2<u32>>;

@compute @workgroup_size(64)
fn cs_probe(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&p_pts)) {
        return;
    }
    let p = p_pts[i];
    let dims = vec2<i32>(textureDimensions(p_id));
    if (any(p < vec2<i32>(0)) || any(p >= dims)) {
        p_out[i] = vec2<u32>(0u, 0x7fc00000u);
        return;
    }
    p_out[i] = vec2<u32>(textureLoad(p_id, p, 0).r, bitcast<u32>(textureLoad(p_depth, p, 0)));
}
