// SSAO_FS (fs_ssao) and its half-resolution twin (fs_ssao_half). Bindings: 0 uniform, 1 nd (unfilterable rgba32float), 2 prev (filterable rgba16float), 3 linear, 4 nearest,
// 5 depth (unfilterable r32float, exact copy of nd.w). The centre pixel and the GI hit normal still read nd (same texel).
// abs() uses ported literally: abs(N.z) < 0.9 (tangent choice), abs(P.z - sceneZ) (range check). u_ortho is an
// i32, u_gi_on stays an f32 compared with > 0.5, exactly as in GLSL.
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
// PostPasses specializes only MODE. The defaults retain the packed
// uniform semantics for callers that build a pipeline without overrides.
override ORTHO: i32 = -1;
override MODE: i32 = -1;
// Pipeline constants of the depth chain (post_dmip.wgsl, PostPasses.far_mips). The sample radius is a length in the
// model, so close to a surface it spans hundreds to thousands of pixels and every tap of a pixel lands on a different
// cache line of the full-size depth texture: the pass then costs memory traffic, not arithmetic, and grows with zoom.
// A tap further than 2^(MIP_OFF + k) pixels from the pixel it shades reads level k (at most MIP_MAX), whose texel is
// one real depth within 2^k pixels of the tap: under 1/2^MIP_OFF of the tap's own distance, inside the per-pixel
// jitter of the tap pattern. MIP_MAX = 0 is the old path: every tap reads level 0 and the picture is bit-identical.
override MIP_MAX: i32 = 0;
override MIP_OFF: f32 = 3.0;
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var t_nd: texture_2d<f32>;
@group(0) @binding(2) var t_prev: texture_2d<f32>;
@group(0) @binding(3) var s_lin: sampler;
@group(0) @binding(4) var s_near: sampler;
@group(0) @binding(5) var t_depth: texture_2d<f32>;   // r32float copy of nd.w (post_pack.wgsl): the taps read only depth
@group(0) @binding(6) var t_lo_nd: texture_2d<f32>;    // fs_ssao_half only: nd of the representative pixel of each 2x2 block
@group(0) @binding(7) var t_lo_off: texture_2d<u32>;   // its offset inside the block, dx + 2 * dy (post_down.wgsl)

fn orthographic() -> bool {
    return select(u.ortho, ORTHO, ORTHO >= 0) == 1;
}
fn view_pos(uv: vec2<f32>, d: f32) -> vec3<f32> {
    let ndc = uv * 2.0 - 1.0;
    if (orthographic()) { return vec3<f32>(ndc * u.tan_, -d); }
    return vec3<f32>(ndc * u.tan_ * d, -d);
}
var<private> itan: vec2<f32>;
fn project(p: vec3<f32>) -> vec2<f32> {
    var ndc: vec2<f32>;
    if (orthographic()) { ndc = p.xy * itan; } else { ndc = p.xy * itan * (1.0 / (-p.z)); }
    return ndc * 0.5 + 0.5;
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

// No short-circuit control flow between these independent comparisons. Keep
// endpoints inclusive and use the same predicates for AO and for the ray march.
fn outside(uv: vec2<f32>) -> bool {
    return any(vec4<bool>((uv < vec2<f32>(0.0)), (uv > vec2<f32>(1.0))));
}

// One AO tap at view-space point S (sample of the hemisphere around P): range-weighted occlusion, 0 when the tap
// is off screen, sees background or is not behind the surface (hit = 0 adds hit * range = 0 exactly).
fn ao_tap(P: vec3<f32>, S: vec3<f32>, rad: f32, bias_s: f32) -> f32 {
    let uv = project(S);
    // At high zoom many projected points leave the viewport. Their contribution
    // is zero regardless of depth, so skip both the LOD calculation and the fetch.
    if (outside(uv)) { return 0.0; }
    let sd = textureSampleLevel(t_depth, s_near, uv, tap_lod(uv)).x;
    let sceneZ = -sd;
    if (all(vec2<bool>(!(sd <= 0.0), sceneZ >= S.z + bias_s))) {
        return smoothstep(0.0, 1.0, rad / max(abs(P.z - sceneZ), 1e-4));
    }
    return 0.0;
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
        // Both scales share the per-sample terms (loop interchange: i outside, scale inside). Each scale still adds its
        // taps in the same order, so occ0 / occ1 are the sums of the original per-scale loops.
        let rad0 = u.radius;
        let rad1 = u.radius * u.large;
        let bias0 = u.bias;                    // u.bias * (1.0 + 3.0 * f32(scale))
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
        let wn = max(f32(SAMPLES), 1.0);     // wsum: one per sample, taps skipped by `continue` included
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
            // Neighbouring lanes find the first hit on different steps. Reconverge
            // before fetching its normal and radiance, once per direction.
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

// Split path: only alpha survives upsampling. Keep the same f16 conversion
// in a single-channel attachment, without storing or reading three zeros.
@fragment
fn fs_ssao_alpha(@builtin(position) frag: vec4<f32>, @location(0) v_uv: vec2<f32>) -> @location(0) f32 {
    return ssao_eval(frag.xy, v_uv, textureSampleLevel(t_nd, s_near, v_uv, 0.0)).a;
}

// Half-resolution target: texel b stands for the representative pixel of the 2x2 block b (post_down.wgsl). The result
// there is what fs_ssao computes at that pixel (same dither value, same taps), up to the ulp noise of the uv.
@fragment
fn fs_ssao_half(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let b = vec2<i32>(frag.xy);
    let o = textureLoad(t_lo_off, b, 0).x;
    let dims = textureDimensions(t_nd);
    let rep = min(b * 2 + vec2<i32>(i32(o & 1u), i32(o >> 1u)), vec2<i32>(dims) - 1);
    let pix = vec2<f32>(rep) + 0.5;
    return ssao_eval(pix, pix / vec2<f32>(dims), textureLoad(t_lo_nd, b, 0));
}
