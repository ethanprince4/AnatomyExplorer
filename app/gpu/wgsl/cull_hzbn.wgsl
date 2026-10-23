// Preserve cull_test.wgsl's dyadic pixel-coordinate contract.
// Mips are floor-sized. The final output texel owns the entire remaining tail.
// Every interior output still reads 2x2; odd edges read <=3x2 / 2x3 / 3x3.
// Do not combine this partition with normalized-UV query coordinates.
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn hzbn(@builtin(global_invocation_id) gid: vec3<u32>) {
    let o = textureDimensions(dst);
    if (gid.x >= o.x || gid.y >= o.y) {
        return;
    }
    let sd = vec2<i32>(textureDimensions(src));
    let begin = vec2<i32>(gid.xy) * 2;
    // Exclusive bounds. Both axes expand, so the odd/odd corner is included.
    let end = select(min(begin + vec2<i32>(2), sd), sd, gid.xy == o - vec2<u32>(1));
    var m = 0.0;
    for (var y = begin.y; y < end.y; y = y + 1) {
        for (var x = begin.x; x < end.x; x = x + 1) {
            m = max(m, textureLoad(src, vec2<i32>(x, y), 0).r);
        }
    }
    textureStore(dst, gid.xy, vec4<f32>(m, 0.0, 0.0, 0.0));
}
