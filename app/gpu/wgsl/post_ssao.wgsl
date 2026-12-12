// SSAO_FS (fs_ssao), its half-resolution twin (fs_ssao_half), and the combined fast half-res pass (fs_ssao_fast).
// Bindings: 0 uniform, 1 nd (unfilterable rgba32float), 2 prev (filterable rgba16float), 3 linear, 4 nearest,
// 5 depth (unfilterable r32float, exact copy of nd.w), 6 lo_nd, 7 lo_off, 8 lo_nd_p (packed rg32uint normal+depth+off).
struct U {
    tan_: vec2<f32>,
    ortho: i32,
    samples: i32,
    radius: f32,
    bias: f32,
    power: f32,
    large: f32,
    large_mix: f32,
    gi_on: f32,
    _p0: i32,
    mode: i32,       // 0 AO + GI, 1 AO only (GI off), 2 GI only: the full-res AO / half-res GI split of PostPasses
};
// Pipeline constant: AO samples per scale (post.py run_ssao passes the same value it packs into u.samples).
override SAMPLES: i32 = 16;
override ORTHO: i32 = -1;
override MODE: i32 = -1;
override MIP_MAX: i32 = 0;
override MIP_OFF: f32 = 3.0;
// Fast half-resolution combined AO+GI tuning constants
override AO_SAMPLES: i32 = 8;
override GI_DIRS: i32 = 5;
override GI_STEPS: i32 = 4;
override GI_ENABLE: i32 = -1;
override FAST_MIP_OFF: i32 = 2;

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var t_nd: texture_2d<f32>;
@group(0) @binding(2) var t_prev: texture_2d<f32>;
@group(0) @binding(3) var s_lin: sampler;
@group(0) @binding(4) var s_near: sampler;
@group(0) @binding(5) var t_depth: texture_2d<f32>;   // r32float copy of nd.w (post_pack.wgsl): the taps read only depth
@group(0) @binding(6) var t_lo_nd: texture_2d<f32>;    // fs_ssao_half only: nd of the representative pixel of each 2x2 block
@group(0) @binding(7) var t_lo_off: texture_2d<u32>;   // its offset inside the block, dx + 2 * dy (post_down.wgsl)
@group(0) @binding(8) var t_lo_nd_p: texture_2d<u32>;  // fs_ssao_fast only: packed rg32uint (oct normal, depth|off)

fn orthographic() -> bool {
    return select(u.ortho, ORTHO, ORTHO >= 0) == 1;
}
fn view_pos(uv: vec2<f32>, d: f32) -> vec3<f32> {
    let ndc = uv * 2.0 - 1.0;
    if (orthographic()) { return vec3<f32>(ndc * u.tan_, -d); }
    return vec3<f32>(ndc * u.tan_ * d, -d);
}
var<private> itan: vec2<f32>;
var<private> half_itan: vec2<f32>;
fn project(p: vec3<f32>) -> vec2<f32> {
    var ndc: vec2<f32>;
    if (orthographic()) { ndc = p.xy * itan; } else { ndc = p.xy * itan * (1.0 / (-p.z)); }
    return ndc * 0.5 + 0.5;
}
fn project_fast(p: vec3<f32>) -> vec2<f32> {
    if (orthographic()) { return p.xy * half_itan + 0.5; }
    return p.xy * (half_itan / (-p.z)) + 0.5;
}
var<private> c_px: vec2<f32>;      // the shaded pixel, in pixels of depth level 0
var<private> d_size: vec2<f32>;    // size of depth level 0
// Level of the depth chain for a tap at uv: 0 within 2^(MIP_OFF + 1) pixels of the shaded pixel, then one level per
// doubling of the distance. Always a whole number, so the nearest-mip sampler reads exactly that level.
fn tap_lod(uv: vec2<f32>) -> f32 {
    if (MIP_MAX == 0) { return 0.0; }
    let d = uv * d_size - c_px;
    return clamp(floor(0.5 * log2(max(dot(d, d), 1.0))) - MIP_OFF, 0.0, f32(MIP_MAX));
}

fn outside(uv: vec2<f32>) -> bool {
    return any(vec4<bool>((uv < vec2<f32>(0.0)), (uv > vec2<f32>(1.0))));
}

fn ao_tap(P: vec3<f32>, S: vec3<f32>, rad: f32, bias_s: f32) -> f32 {
    let uv = project(S);
    if (outside(uv)) { return 0.0; }
    let sd = textureSampleLevel(t_depth, s_near, uv, tap_lod(uv)).x;
    let sceneZ = -sd;
    if (all(vec2<bool>(!(sd <= 0.0), sceneZ >= S.z + bias_s))) {
        return smoothstep(0.0, 1.0, rad / max(abs(P.z - sceneZ), 1e-4));
    }
    return 0.0;
}

fn tap_lod_fast(uv: vec2<f32>) -> f32 {
    if (MIP_MAX == 0) { return 0.0; }
    let d = uv * d_size - c_px;
    let d2 = max(dot(d, d), 1.0);
    // Exact floor(0.5 * log2(d2)) from the IEEE-754 float32 exponent bits (zero log2/floor SFU calls).
    let exp2_d2 = i32((bitcast<u32>(d2) >> 23u) & 0xffu) - 127;
    return f32(clamp((exp2_d2 >> 1) - FAST_MIP_OFF, 0, MIP_MAX));
}

fn ao_tap_fast(P: vec3<f32>, S: vec3<f32>, rad: f32, bias_s: f32) -> f32 {
    if (!orthographic() && S.z >= -1e-5) { return 0.0; }
    let uv = project_fast(S);
    if (outside(uv)) { return 0.0; }
    let sd = textureSampleLevel(t_depth, s_near, uv, tap_lod_fast(uv)).x;
    let sceneZ = -sd;
    if (sd > 0.0 && sceneZ >= S.z + bias_s) {
        return smoothstep(0.0, 1.0, rad / max(abs(P.z - sceneZ), 1e-4));
    }
    return 0.0;
}

fn oct_decode_ssao(p: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, n.x >= 0.0);
        let sy = select(-1.0, 1.0, n.y >= 0.0);
        let q = (vec2<f32>(1.0) - abs(n.yx)) * vec2<f32>(sx, sy);
        n.x = q.x;
        n.y = q.y;
    }
    return normalize(n);
}

// pix: fragment centre of the (full-res) pixel evaluated, uvc its texture coordinate, nd its normal and depth.
fn ssao_eval(pix: vec2<f32>, uvc: vec2<f32>, nd: vec4<f32>) -> vec4<f32> {
    if (nd.w <= 0.0) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    itan = 1.0 / u.tan_;
    d_size = vec2<f32>(textureDimensions(t_depth));
    c_px = uvc * d_size;
    let P = view_pos(uvc, nd.w);
    let N = normalize(nd.xyz);
    let a0 = ign(pix) * 6.2831853;
    let r0 = ign(pix.yx + 17.0);
    let mode = select(u.mode & 3, MODE, MODE >= 0);
    let ao_on = mode != 2;
    let gi_run = mode != 1 && u.gi_on > 0.5;
    var Tv: vec3<f32>;
    if (abs(N.z) < 0.9) { Tv = cross(N, vec3<f32>(0.0, 0.0, 1.0)); } else { Tv = cross(N, vec3<f32>(1.0, 0.0, 0.0)); }
    let T = normalize(Tv);
    let B = cross(N, T);
    var ao = 1.0;
    var gi = vec3<f32>(0.0);
    if (ao_on) {
        let rad0 = u.radius;
        let rad1 = u.radius * u.large;
        let bias0 = u.bias;
        let bias1 = u.bias * 4.0;
        let inv_n = 1.0 / f32(SAMPLES);
        var occ0 = 0.0;
        var occ1 = 0.0;
        for (var i: i32 = 0; i < SAMPLES; i++) {
            let fi_ = f32(i);
            let fr = (fi_ + r0) * inv_n;
            let ct = sqrt(1.0 - fr);
            let st = sqrt(fr);
            let sc = mix(0.15, 1.0, fract(fi_ * 0.618034 + r0));
            let ss = sc * sc;
            let phi0 = a0 + fi_ * 2.39996323;
            let phi1 = phi0 + 1.3;
            let v0 = T * (cos(phi0) * st) + B * (sin(phi0) * st) + N * ct;
            let v1 = T * (cos(phi1) * st) + B * (sin(phi1) * st) + N * ct;
            occ0 += ao_tap(P, P + v0 * (rad0 * ss), rad0, bias0);
            occ1 += ao_tap(P, P + v1 * (rad1 * ss), rad1, bias1);
        }
        let wn = max(f32(SAMPLES), 1.0);
        ao *= 1.0 - occ0 / wn;
        ao *= mix(1.0, 1.0 - occ1 / wn, u.large_mix);
    }
    if (gi_run) {
        let grad = u.radius * u.large;
        const DIRS: i32 = 12;
        const STEPS: i32 = 8;
        for (var i: i32 = 0; i < DIRS; i++) {
            let fi = (f32(i) + r0) / f32(DIRS);
            let phi = a0 * 1.7 + f32(i) * 2.39996323;
            let ct = sqrt(1.0 - fi);
            let st = sqrt(fi);
            let dir = T * (cos(phi) * st) + B * (sin(phi) * st) + N * ct;
            var hit = false;
            var hit_uv = vec2<f32>(0.0);
            for (var k: i32 = 1; k <= STEPS; k++) {
                let f = (f32(k) - 0.5 + 0.5 * r0) / f32(STEPS);
                let S = P + dir * grad * f * f + N * u.bias;
                let uv = project(S);
                if (outside(uv)) { break; }
                let sd = textureSampleLevel(t_depth, s_near, uv, tap_lod(uv)).x;
                let dz = -sd - S.z;
                if (all(vec3<bool>(!(sd <= 0.0), dz > u.bias, dz < grad * 0.6))) {
                    hit_uv = uv;
                    hit = true;
                    break;
                }
            }
            if (hit) {
                let Ns = textureSampleLevel(t_nd, s_near, hit_uv, 0.0).xyz;
                let facing = clamp(dot(Ns, -dir) * 1.5 + 0.25, 0.0, 1.0);
                gi += min(textureSampleLevel(t_prev, s_lin, hit_uv, 0.0).rgb, vec3<f32>(4.0)) * facing;
            }
        }
        gi /= f32(DIRS);
    }
    return vec4<f32>(gi, pow(clamp(ao, 0.0, 1.0), u.power));
}

@fragment
fn fs_ssao(@builtin(position) frag: vec4<f32>, @location(0) v_uv: vec2<f32>) -> @location(0) vec4<f32> {
    return ssao_eval(frag.xy, v_uv, textureSampleLevel(t_nd, s_near, v_uv, 0.0));
}

@fragment
fn fs_ssao_alpha(@builtin(position) frag: vec4<f32>, @location(0) v_uv: vec2<f32>) -> @location(0) f32 {
    return ssao_eval(frag.xy, v_uv, textureSampleLevel(t_nd, s_near, v_uv, 0.0)).a;
}

@fragment
fn fs_ssao_half(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let b = vec2<i32>(frag.xy);
    let o = textureLoad(t_lo_off, b, 0).x;
    let dims = textureDimensions(t_nd);
    let rep = min(b * 2 + vec2<i32>(i32(o & 1u), i32(o >> 1u)), vec2<i32>(dims) - 1);
    let pix = vec2<f32>(rep) + 0.5;
    return ssao_eval(pix, pix / vec2<f32>(dims), textureLoad(t_lo_nd, b, 0));
}

@fragment
fn fs_ssao_ao_lo(@builtin(position) frag: vec4<f32>) -> @location(0) f32 {
    let b = vec2<i32>(frag.xy);
    let pk = textureLoad(t_lo_nd_p, b, 0).xy;
    if (pk.y == 0u) { return 1.0; }
    let off = pk.y & 3u;
    let depth_c = bitcast<f32>(pk.y & 0xfffffffcu);
    let d_dims = textureDimensions(t_depth);
    let rep = min(b * 2 + vec2<i32>(i32(off & 1u), i32(off >> 1u)), vec2<i32>(d_dims) - 1);
    let pix = vec2<f32>(rep) + 0.5;
    d_size = vec2<f32>(d_dims);
    let uvc = pix / d_size;
    c_px = pix;
    half_itan = 0.5 / u.tan_;
    let P = view_pos(uvc, depth_c);
    let N = oct_decode_ssao(unpack2x16snorm(pk.x));
    let a0 = ign(pix) * 6.2831853;
    let r0 = ign(pix.yx + 17.0);
    var Tv: vec3<f32>;
    if (abs(N.z) < 0.9) { Tv = cross(N, vec3<f32>(0.0, 0.0, 1.0)); } else { Tv = cross(N, vec3<f32>(1.0, 0.0, 0.0)); }
    let T = normalize(Tv);
    let B = cross(N, T);

    const CG: f32 = -0.73736888;
    const SG: f32 =  0.67549029;
    const C13: f32 = 0.26749883;
    const S13: f32 = 0.96355819;

    let rad0 = u.radius;
    let rad1 = u.radius * u.large;
    let bias0 = u.bias;
    let bias1 = u.bias * 4.0;
    let inv_n = 1.0 / f32(AO_SAMPLES);
    var occ0 = 0.0;
    var occ1 = 0.0;
    var c0 = cos(a0);
    var s0 = sin(a0);
    var sc_f = r0;
    for (var i: i32 = 0; i < AO_SAMPLES; i++) {
        let fr = (f32(i) + r0) * inv_n;
        let ct = sqrt(1.0 - fr);
        let st = sqrt(fr);
        let sc = mix(0.15, 1.0, sc_f);
        let ss = sc * sc;
        let v0 = T * (c0 * st) + B * (s0 * st) + N * ct;
        let c1 = c0 * C13 - s0 * S13;
        let s1 = s0 * C13 + c0 * S13;
        let v1 = T * (c1 * st) + B * (s1 * st) + N * ct;
        occ0 += ao_tap_fast(P, P + v0 * (rad0 * ss), rad0, bias0);
        occ1 += ao_tap_fast(P, P + v1 * (rad1 * ss), rad1, bias1);
        let nc = c0 * CG - s0 * SG;
        s0 = s0 * CG + c0 * SG;
        c0 = nc;
        sc_f = fract(sc_f + 0.618034);
    }
    let wn = max(f32(AO_SAMPLES), 1.0);
    let ao = (1.0 - occ0 / wn) * mix(1.0, 1.0 - occ1 / wn, u.large_mix);
    return pow(clamp(ao, 0.0, 1.0), u.power);
}

// Quarter-resolution one-bounce GI pass (4x fewer GI pixels, zero SIMD divergence, premultiplied alpha valid mask).
@fragment
fn fs_ssao_gi_qtr(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let q = vec2<i32>(frag.xy);
    let lo_dims = textureDimensions(t_lo_nd_p);
    let lo_max = vec2<i32>(lo_dims) - 1;
    let b0 = q * 2;
    // Pick the first surface texel in the 2x2 half-res block so thin silhouettes still receive bounce GI.
    var b = min(b0, lo_max);
    var pk = textureLoad(t_lo_nd_p, b, 0).xy;
    if (pk.y == 0u) {
        let b1 = min(b0 + vec2<i32>(1, 0), lo_max);
        let pk1 = textureLoad(t_lo_nd_p, b1, 0).xy;
        if (pk1.y != 0u) { b = b1; pk = pk1; }
    }
    if (pk.y == 0u) {
        let b2 = min(b0 + vec2<i32>(0, 1), lo_max);
        let pk2 = textureLoad(t_lo_nd_p, b2, 0).xy;
        if (pk2.y != 0u) { b = b2; pk = pk2; }
    }
    if (pk.y == 0u) {
        let b3 = min(b0 + vec2<i32>(1, 1), lo_max);
        let pk3 = textureLoad(t_lo_nd_p, b3, 0).xy;
        if (pk3.y != 0u) { b = b3; pk = pk3; }
    }
    if (pk.y == 0u) { return vec4<f32>(0.0, 0.0, 0.0, 0.0); }
    let off = pk.y & 3u;
    let depth_c = bitcast<f32>(pk.y & 0xfffffffcu);
    let d_dims = textureDimensions(t_depth);
    let rep = min(b * 2 + vec2<i32>(i32(off & 1u), i32(off >> 1u)), vec2<i32>(d_dims) - 1);
    let pix = vec2<f32>(rep) + 0.5;
    d_size = vec2<f32>(d_dims);
    let uvc = pix / d_size;
    c_px = pix;
    half_itan = 0.5 / u.tan_;
    let P = view_pos(uvc, depth_c);
    let N = oct_decode_ssao(unpack2x16snorm(pk.x));
    let a0 = ign(vec2<f32>(q) + 0.5) * 6.2831853;
    let r0 = ign(vec2<f32>(q.yx) + 17.5);
    var Tv: vec3<f32>;
    if (abs(N.z) < 0.9) { Tv = cross(N, vec3<f32>(0.0, 0.0, 1.0)); } else { Tv = cross(N, vec3<f32>(1.0, 0.0, 0.0)); }
    let T = normalize(Tv);
    let B = cross(N, T);

    const CG: f32 = -0.73736888;
    const SG: f32 =  0.67549029;
    let grad = u.radius * u.large;
    let max_dz = grad * 0.6;
    let lo_size = vec2<f32>(lo_dims);
    let inv_dirs = 1.0 / f32(GI_DIRS);
    let inv_steps = 1.0 / f32(GI_STEPS);
    let P_bias = P + N * u.bias;
    var gi = vec3<f32>(0.0);
    var cg = cos(a0 * 1.7);
    var sg = sin(a0 * 1.7);
    for (var i: i32 = 0; i < GI_DIRS; i++) {
        let fi = (f32(i) + r0) * inv_dirs;
        let ct = sqrt(1.0 - fi);
        let st = sqrt(fi);
        let dir = T * (cg * st) + B * (sg * st) + N * ct;
        var hit = false;
        var hit_uv = vec2<f32>(0.0);
        for (var k: i32 = 1; k <= GI_STEPS; k++) {
            let f = (f32(k) - 0.5 + 0.5 * r0) * inv_steps;
            let S = P_bias + dir * (grad * f * f);
            if (!orthographic() && S.z >= -1e-5) { break; }
            let uv = project_fast(S);
            if (outside(uv)) { break; }
            let sd = textureSampleLevel(t_depth, s_near, uv, tap_lod_fast(uv)).x;
            let dz = -sd - S.z;
            if (sd > 0.0 && dz > u.bias && dz < max_dz) {
                hit_uv = uv;
                hit = true;
                break;
            }
        }
        if (hit) {
            let h_px = clamp(vec2<i32>(hit_uv * lo_size), vec2<i32>(0), lo_max);
            let h_pk = textureLoad(t_lo_nd_p, h_px, 0).xy;
            let Ns = oct_decode_ssao(unpack2x16snorm(h_pk.x));
            let facing = clamp(dot(Ns, -dir) * 1.5 + 0.25, 0.0, 1.0);
            gi += min(textureSampleLevel(t_prev, s_lin, hit_uv, 0.0).rgb, vec3<f32>(4.0)) * facing;
        }
        let ncg = cg * CG - sg * SG;
        sg = sg * CG + cg * SG;
        cg = ncg;
    }
    gi *= inv_dirs;
    return vec4<f32>(gi, 1.0);
}

// Combined half-resolution AO + GI pass. Evaluates both AO scales and one-bounce GI in a single pass
// using packed half-res normals/depth (t_lo_nd_p), half-res previous radiance (t_prev), and the depth mip chain.
// Incremental golden-angle trig recurrence reduces ~44 sin/cos calls per pixel down to 2.
@fragment
fn fs_ssao_fast(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let b = vec2<i32>(frag.xy);
    let pk = textureLoad(t_lo_nd_p, b, 0).xy;
    if (pk.y == 0u) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    let off = pk.y & 3u;
    let depth_c = bitcast<f32>(pk.y & 0xfffffffcu);
    let d_dims = textureDimensions(t_depth);
    let rep = min(b * 2 + vec2<i32>(i32(off & 1u), i32(off >> 1u)), vec2<i32>(d_dims) - 1);
    let pix = vec2<f32>(rep) + 0.5;
    d_size = vec2<f32>(d_dims);
    let uvc = pix / d_size;
    c_px = pix;
    half_itan = 0.5 / u.tan_;
    let P = view_pos(uvc, depth_c);
    let N = oct_decode_ssao(unpack2x16snorm(pk.x));
    let a0 = ign(pix) * 6.2831853;
    let r0 = ign(pix.yx + 17.0);
    var Tv: vec3<f32>;
    if (abs(N.z) < 0.9) { Tv = cross(N, vec3<f32>(0.0, 0.0, 1.0)); } else { Tv = cross(N, vec3<f32>(1.0, 0.0, 0.0)); }
    let T = normalize(Tv);
    let B = cross(N, T);

    // Golden angle (~2.39996323 rad) and secondary scale phase shift (1.3 rad)
    const CG: f32 = -0.73736888;
    const SG: f32 =  0.67549029;
    const C13: f32 = 0.26749883;
    const S13: f32 = 0.96355819;

    // Two-scale hemisphere AO
    let rad0 = u.radius;
    let rad1 = u.radius * u.large;
    let bias0 = u.bias;
    let bias1 = u.bias * 4.0;
    let inv_n = 1.0 / f32(AO_SAMPLES);
    var occ0 = 0.0;
    var occ1 = 0.0;
    var c0 = cos(a0);
    var s0 = sin(a0);
    var sc_f = r0;
    for (var i: i32 = 0; i < AO_SAMPLES; i++) {
        let fr = (f32(i) + r0) * inv_n;
        let ct = sqrt(1.0 - fr);
        let st = sqrt(fr);
        let sc = mix(0.15, 1.0, sc_f);
        let ss = sc * sc;
        let v0 = T * (c0 * st) + B * (s0 * st) + N * ct;
        let c1 = c0 * C13 - s0 * S13;
        let s1 = s0 * C13 + c0 * S13;
        let v1 = T * (c1 * st) + B * (s1 * st) + N * ct;
        occ0 += ao_tap_fast(P, P + v0 * (rad0 * ss), rad0, bias0);
        occ1 += ao_tap_fast(P, P + v1 * (rad1 * ss), rad1, bias1);
        let nc = c0 * CG - s0 * SG;
        s0 = s0 * CG + c0 * SG;
        c0 = nc;
        sc_f = fract(sc_f + 0.618034);
    }
    let wn = max(f32(AO_SAMPLES), 1.0);
    var ao = (1.0 - occ0 / wn) * mix(1.0, 1.0 - occ1 / wn, u.large_mix);

    // One-bounce screen-space GI
    var gi = vec3<f32>(0.0);
    let gi_run = select(u.gi_on > 0.5, GI_ENABLE == 1, GI_ENABLE >= 0);
    if (gi_run) {
        let grad = rad1;
        let max_dz = grad * 0.6;
        let lo_dims = textureDimensions(t_lo_nd_p);
        let lo_size = vec2<f32>(lo_dims);
        let lo_max = vec2<i32>(lo_dims) - 1;
        let inv_dirs = 1.0 / f32(GI_DIRS);
        let inv_steps = 1.0 / f32(GI_STEPS);
        let P_bias = P + N * u.bias;
        var cg = cos(a0 * 1.7);
        var sg = sin(a0 * 1.7);
        for (var i: i32 = 0; i < GI_DIRS; i++) {
            let fi = (f32(i) + r0) * inv_dirs;
            let ct = sqrt(1.0 - fi);
            let st = sqrt(fi);
            let dir = T * (cg * st) + B * (sg * st) + N * ct;
            var hit = false;
            var hit_uv = vec2<f32>(0.0);
            for (var k: i32 = 1; k <= GI_STEPS; k++) {
                let f = (f32(k) - 0.5 + 0.5 * r0) * inv_steps;
                let S = P_bias + dir * (grad * f * f);
                if (!orthographic() && S.z >= -1e-5) { break; }
                let uv = project_fast(S);
                if (outside(uv)) { break; }
                let sd = textureSampleLevel(t_depth, s_near, uv, tap_lod_fast(uv)).x;
                let dz = -sd - S.z;
                if (sd > 0.0 && dz > u.bias && dz < max_dz) {
                    hit_uv = uv;
                    hit = true;
                    break;
                }
            }
            if (hit) {
                let h_px = clamp(vec2<i32>(hit_uv * lo_size), vec2<i32>(0), lo_max);
                let h_pk = textureLoad(t_lo_nd_p, h_px, 0).xy;
                let Ns = oct_decode_ssao(unpack2x16snorm(h_pk.x));
                let facing = clamp(dot(Ns, -dir) * 1.5 + 0.25, 0.0, 1.0);
                gi += textureSampleLevel(t_prev, s_lin, hit_uv, 0.0).rgb * facing;
            }
            let ncg = cg * CG - sg * SG;
            sg = sg * CG + cg * SG;
            cg = ncg;
        }
        gi *= inv_dirs;
    }
    return vec4<f32>(gi, pow(clamp(ao, 0.0, 1.0), u.power));
}
