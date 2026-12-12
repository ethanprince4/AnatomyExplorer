// UPSAMPLE. Joint-bilateral 2x upsample of a half-res SSAO/GI texture to full resolution.
// Bindings: 0 uniform, 1 nd (full-res, unfilterable), 2 lo (half-res rgba16float), 3 hi (full-res r16float),
// 4 lo_nd (half-res rgba32float), 5 lo_nd_p (half-res packed rg32uint normal+depth for fs_upsample_fast).
struct U {
    mode: i32,
    _p0: i32,
    _p1: i32,
    _p2: i32,
};
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var t_nd: texture_2d<f32>;
@group(0) @binding(2) var t_lo: texture_2d<f32>;
@group(0) @binding(3) var t_hi: texture_2d<f32>;
@group(0) @binding(4) var t_lo_nd: texture_2d<f32>;
@group(0) @binding(5) var t_lo_nd_p: texture_2d<u32>;

@fragment
fn fs_upsample(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let q = vec2<i32>(frag.xy);
    let c = textureLoad(t_nd, q, 0);
    if (c.w <= 0.0) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    let lo_max = vec2<i32>(textureDimensions(t_lo)) - 1;
    let i0 = ((q + 1) >> vec2<u32>(1u)) - 1;
    let f = vec2<f32>(0.75 - 0.5 * f32(q.x & 1), 0.75 - 0.5 * f32(q.y & 1));
    let neg_inv_dz = -1.44269504 / (0.02 * c.w + 1e-4);
    var sum = vec4<f32>(0.0);
    var wsum = 0.0;
    for (var k: i32 = 0; k < 4; k++) {
        let dx = k & 1;
        let dy = k >> 1;
        let bil = select(1.0 - f.x, f.x, dx == 1) * select(1.0 - f.y, f.y, dy == 1);
        let ij = clamp(i0 + vec2<i32>(dx, dy), vec2<i32>(0), lo_max);
        let s = textureLoad(t_lo_nd, ij, 0);
        var w = 0.0;
        if (s.w > 0.0) {
            let nd = max(dot(s.xyz, c.xyz), 0.0);
            let nd2 = nd * nd;
            let nd4 = nd2 * nd2;
            w = exp2(abs(s.w - c.w) * neg_inv_dz) * (nd4 * nd4);
        }
        w = bil * (w + 1e-12);
        sum += textureLoad(t_lo, ij, 0) * w;
        wsum += w;
    }
    var o = sum / wsum;
    if (u.mode == 1) { o.a = textureLoad(t_hi, q, 0).r; }
    return o;
}

fn oct_decode_up(p: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, n.x >= 0.0);
        let sy = select(-1.0, 1.0, n.y >= 0.0);
        let q = (vec2<f32>(1.0) - abs(n.yx)) * vec2<f32>(sx, sy);
        n.x = q.x;
        n.y = q.y;
    }
    return n * inverseSqrt(max(dot(n, n), 1e-12));
}

// Fast joint-bilateral 2x upsample from packed half-res normal/depth (rg32uint) + pre-blurred half-res AO/GI.
// Unrolled 4-tap kernel eliminates dynamic array indexing and skips normal decode on strongly depth-rejected taps.
fn up_tap(ij: vec2<i32>, bw: f32, c: vec4<f32>, inv_dz: f32, sum: ptr<function, vec4<f32>>, wsum: ptr<function, f32>) {
    let pk = textureLoad(t_lo_nd_p, ij, 0).xy;
    var w = 0.0;
    if (pk.y != 0u) {
        let sd = bitcast<f32>(pk.y & 0xfffffffcu);
        let t = abs(sd - c.w) * inv_dz;
        if (t < 8.0) {
            let sn = oct_decode_up(unpack2x16snorm(pk.x));
            let nd = max(dot(sn, c.xyz), 0.0);
            let nd2 = nd * nd;
            let nd4 = nd2 * nd2;
            w = (1.0 / (1.0 + t * (1.0 + 0.5 * t))) * (nd4 * nd4);
        }
    }
    let ww = bw * (w + 1e-12);
    *sum += textureLoad(t_lo, ij, 0) * ww;
    *wsum += ww;
}

@fragment
fn fs_upsample_fast(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let q = vec2<i32>(frag.xy);
    let c = textureLoad(t_nd, q, 0);
    if (c.w <= 0.0) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    let lo_max = vec2<i32>(textureDimensions(t_lo)) - 1;
    let i0 = ((q + 1) >> vec2<u32>(1u)) - 1;
    let i1 = min(i0 + vec2<i32>(1, 1), lo_max);
    let i0c = max(i0, vec2<i32>(0));
    let fx = 0.75 - 0.5 * f32(q.x & 1);
    let fy = 0.75 - 0.5 * f32(q.y & 1);
    let ox = 1.0 - fx;
    let oy = 1.0 - fy;
    let inv_dz = 1.0 / (0.02 * c.w + 1e-4);
    var sum = vec4<f32>(0.0);
    var wsum = 0.0;
    up_tap(vec2<i32>(i0c.x, i0c.y), ox * oy, c, inv_dz, &sum, &wsum);
    up_tap(vec2<i32>(i1.x,  i0c.y), fx * oy, c, inv_dz, &sum, &wsum);
    up_tap(vec2<i32>(i0c.x, i1.y),  ox * fy, c, inv_dz, &sum, &wsum);
    up_tap(vec2<i32>(i1.x,  i1.y),  fx * fy, c, inv_dz, &sum, &wsum);
    return sum / wsum;
}
