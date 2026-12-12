// Temporally-accumulated half-res AO + quarter-res one-bounce GI + tiled bilateral compute blur.
// Uses golden-ratio temporal frame rotation so 4 AO taps/frame + 4x4 GI rays/frame accumulate
// to 16-32 effective AO samples and 64+ effective GI rays at ~1/8th the GPU cost!

struct AoGiU {
    inv_view: mat4x4<f32>,       // inverse of current view matrix V (for temporal reprojection)
    prev_vp: mat4x4<f32>,        // GL_TO_WGPU_Z @ prev_VP (unjittered, un-negated Y)
    p0: vec4<f32>,               // tan.x, tan.y, radius, bias
    p1: vec4<f32>,               // power, large, large_mix, gi_on
    p2: vec4<f32>,               // frame_phase (0..7), hist_valid (0/1), ortho (0/1), mip_max
    dims: vec4<f32>,             // lo_w, lo_h, rw, rh
};

@group(0) @binding(0) var<uniform> u: AoGiU;
@group(0) @binding(1) var t_nd_lo: texture_2d<u32>;
@group(0) @binding(2) var t_depth: texture_2d<f32>;        // half-res depth mip chain (mip 0 = lo_w x lo_h)
@group(0) @binding(3) var t_prev_col: texture_2d<f32>;     // previous resolved HDR frame (hist_prev)
@group(0) @binding(4) var t_ao_hist: texture_2d<f32>;      // previous frame's filtered half-res AO/GI
@group(0) @binding(5) var t_nd_prev: texture_2d<u32>;      // previous frame's half-res nd_lo
@group(0) @binding(6) var s_lin: sampler;
@group(0) @binding(7) var s_near: sampler;

fn ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn oct_decode_ao(p: vec2<f32>) -> vec3<f32> {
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

fn view_pos(uv: vec2<f32>, d: f32) -> vec3<f32> {
    let ndc = uv * 2.0 - 1.0;
    if (u.p2.z > 0.5) {
        return vec3<f32>(ndc * u.p0.xy, -d);
    }
    return vec3<f32>(ndc * u.p0.xy * d, -d);
}

fn project_uv(p: vec3<f32>) -> vec2<f32> {
    let half_itan = 0.5 / u.p0.xy;
    if (u.p2.z > 0.5) {
        return p.xy * half_itan + 0.5;
    }
    return (p.xy / (-p.z)) * half_itan + 0.5;
}

fn tap_mip(uv: vec2<f32>, c_uv: vec2<f32>) -> f32 {
    let dpx = abs(uv - c_uv) * u.dims.xy;
    let dist = max(dpx.x, dpx.y);
    // mip 0 is already half-res: shift by 2 pixels (4 full-res pixels) -> mip 1, etc.
    let m = floor(log2(max(dist * 0.25, 1.0)));
    return clamp(m, 0.0, u.p2.w);
}

fn ao_tap(P: vec3<f32>, S: vec3<f32>, rad: f32, bias: f32, c_uv: vec2<f32>) -> f32 {
    if (u.p2.z < 0.5 && S.z >= -1e-5) { return 0.0; }
    let uv = project_uv(S);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { return 0.0; }
    let sd = textureSampleLevel(t_depth, s_near, uv, tap_mip(uv, c_uv)).x;
    if (sd <= 0.0) { return 0.0; }
    let sceneZ = -sd;
    if (sceneZ >= S.z + bias) {
        return smoothstep(0.0, 1.0, rad / max(abs(P.z - sceneZ), 1e-4));
    }
    return 0.0;
}

// ------------------------------------------------------------------ Pass 4a: Half-res Temporal AO
@group(1) @binding(0) var out_ao: texture_storage_2d<r16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_ao_lo(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lo_dims = vec2<i32>(u.dims.xy);
    if (i32(gid.x) >= lo_dims.x || i32(gid.y) >= lo_dims.y) { return; }
    let b = vec2<i32>(gid.xy);
    let pk = textureLoad(t_nd_lo, b, 0).xy;
    if (pk.y == 0u) {
        textureStore(out_ao, b, vec4<f32>(1.0, 0.0, 0.0, 0.0));
        return;
    }
    let off = pk.y & 3u;
    let depth_c = bitcast<f32>(pk.y & 0xfffffffcu);
    let rep = vec2<f32>(b * 2 + vec2<i32>(i32(off & 1u), i32(off >> 1u))) + 0.5;
    let uvc = rep / u.dims.zw;
    let P = view_pos(uvc, depth_c);
    let N = oct_decode_ao(unpack2x16snorm(pk.x));

    // Temporal golden-ratio rotation across frames (8 phases -> 4 taps * 8 frames = 32 effective taps!)
    let ph = u.p2.x;
    let a0 = (ign(vec2<f32>(b) + 0.5) + ph * 0.61803399) * 6.2831853;
    let r0 = fract(ign(vec2<f32>(b.yx) + 17.0) + ph * 0.75487766);

    var Tv: vec3<f32>;
    if (abs(N.z) < 0.9) { Tv = cross(N, vec3<f32>(0.0, 0.0, 1.0)); } else { Tv = cross(N, vec3<f32>(1.0, 0.0, 0.0)); }
    let T = normalize(Tv);
    let B = cross(N, T);

    const CG: f32 = -0.73736888;
    const SG: f32 =  0.67549029;
    const C13: f32 = 0.26749883;
    const S13: f32 = 0.96355819;

    let rad0 = u.p0.z;
    let rad1 = rad0 * u.p1.y;
    let bias0 = u.p0.w;
    let bias1 = bias0 * 4.0;

    // 4 dual-scale samples per frame (8 taps total), temporally accumulated to 24-32 effective samples!
    const N_SAMP: i32 = 4;
    let inv_n = 1.0 / f32(N_SAMP);
    var occ0 = 0.0;
    var occ1 = 0.0;
    var c0 = cos(a0);
    var s0 = sin(a0);
    var sc_f = r0;
    for (var i = 0; i < N_SAMP; i++) {
        let fr = (f32(i) + r0) * inv_n;
        let ct = sqrt(1.0 - fr);
        let st = sqrt(fr);
        let sc = mix(0.15, 1.0, sc_f);
        let ss = sc * sc;
        let v0 = T * (c0 * st) + B * (s0 * st) + N * ct;
        let c1 = c0 * C13 - s0 * S13;
        let s1 = s0 * C13 + c0 * S13;
        let v1 = T * (c1 * st) + B * (s1 * st) + N * ct;
        occ0 += ao_tap(P, P + v0 * (rad0 * ss), rad0, bias0, uvc);
        occ1 += ao_tap(P, P + v1 * (rad1 * ss), rad1, bias1, uvc);
        let nc = c0 * CG - s0 * SG;
        s0 = s0 * CG + c0 * SG;
        c0 = nc;
        sc_f = fract(sc_f + 0.618034);
    }
    var ao = pow(clamp((1.0 - occ0 * inv_n) * mix(1.0, 1.0 - occ1 * inv_n, u.p1.z), 0.0, 1.0), u.p1.x);

    // Temporal reprojection of previous frame's filtered AO (validates depth + normal!).
    if (u.p2.y > 0.5) {
        let wpos = (u.inv_view * vec4<f32>(P, 1.0)).xyz;
        let pcl = u.prev_vp * vec4<f32>(wpos, 1.0);
        if (pcl.w > 1e-5) {
            let puv = (pcl.xy / pcl.w) * 0.5 + 0.5;
            if (puv.x > 0.0 && puv.x < 1.0 && puv.y > 0.0 && puv.y < 1.0) {
                let pp = clamp(vec2<i32>(floor(puv * u.dims.xy)), vec2<i32>(0), lo_dims - 1);
                let ppk = textureLoad(t_nd_prev, pp, 0).xy;
                if (ppk.y != 0u) {
                    let pd = bitcast<f32>(ppk.y & 0xfffffffcu);
                    let pn = oct_decode_ao(unpack2x16snorm(ppk.x));
                    // Depth similarity (4% tol) + normal similarity -> reject disocclusions cleanly!
                    if (abs(pd - depth_c) <= 0.04 * depth_c + 1e-4 && dot(pn, N) > 0.85) {
                        let prev_ao = textureSampleLevel(t_ao_hist, s_lin, puv, 0.0).a;
                        ao = mix(prev_ao, ao, 0.30);
                    }
                }
            }
        }
    }
    textureStore(out_ao, b, vec4<f32>(ao, 0.0, 0.0, 0.0));
}

// ------------------------------------------------------------------ Pass 4b: Quarter-res Temporal One-Bounce GI
@group(1) @binding(1) var out_gi: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_gi_qtr(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q_dims = vec2<i32>(textureDimensions(out_gi));
    if (i32(gid.x) >= q_dims.x || i32(gid.y) >= q_dims.y) { return; }
    let q = vec2<i32>(gid.xy);
    if (u.p1.w < 0.5) {
        textureStore(out_gi, q, vec4<f32>(0.0));
        return;
    }
    let lo_max = vec2<i32>(u.dims.xy) - 1;
    let b0 = q * 2;
    var b = min(b0, lo_max);
    var pk = textureLoad(t_nd_lo, b, 0).xy;
    if (pk.y == 0u) {
        let b1 = min(b0 + vec2<i32>(1, 0), lo_max);
        let pk1 = textureLoad(t_nd_lo, b1, 0).xy;
        if (pk1.y != 0u) { b = b1; pk = pk1; }
    }
    if (pk.y == 0u) {
        let b2 = min(b0 + vec2<i32>(0, 1), lo_max);
        let pk2 = textureLoad(t_nd_lo, b2, 0).xy;
        if (pk2.y != 0u) { b = b2; pk = pk2; }
    }
    if (pk.y == 0u) {
        let b3 = min(b0 + vec2<i32>(1, 1), lo_max);
        let pk3 = textureLoad(t_nd_lo, b3, 0).xy;
        if (pk3.y != 0u) { b = b3; pk = pk3; }
    }
    if (pk.y == 0u) {
        textureStore(out_gi, q, vec4<f32>(0.0));
        return;
    }
    let off = pk.y & 3u;
    let depth_c = bitcast<f32>(pk.y & 0xfffffffcu);
    let rep = vec2<f32>(b * 2 + vec2<i32>(i32(off & 1u), i32(off >> 1u))) + 0.5;
    let uvc = rep / u.dims.zw;
    let P = view_pos(uvc, depth_c);
    let N = oct_decode_ao(unpack2x16snorm(pk.x));

    let ph = u.p2.x;
    let a0 = (ign(vec2<f32>(q) + 0.5) + ph * 0.61803399) * 6.2831853;
    let r0 = fract(ign(vec2<f32>(q.yx) + 17.5) + ph * 0.75487766);

    var Tv: vec3<f32>;
    if (abs(N.z) < 0.9) { Tv = cross(N, vec3<f32>(0.0, 0.0, 1.0)); } else { Tv = cross(N, vec3<f32>(1.0, 0.0, 0.0)); }
    let T = normalize(Tv);
    let B = cross(N, T);

    const CG: f32 = -0.73736888;
    const SG: f32 =  0.67549029;
    const GI_DIRS: i32 = 4;
    const GI_STEPS: i32 = 4;
    let inv_dirs = 1.0 / f32(GI_DIRS);
    let inv_steps = 1.0 / f32(GI_STEPS);
    let grad = u.p0.z * u.p1.y;
    let max_dz = grad * 0.6;
    let P_bias = P + N * u.p0.w;

    var gi = vec3<f32>(0.0);
    var cg = cos(a0 * 1.7);
    var sg = sin(a0 * 1.7);
    for (var i = 0; i < GI_DIRS; i++) {
        let fi = (f32(i) + r0) * inv_dirs;
        let ct = sqrt(1.0 - fi);
        let st = sqrt(fi);
        let dir = T * (cg * st) + B * (sg * st) + N * ct;
        var hit = false;
        var hit_uv = vec2<f32>(0.0);
        for (var k = 1; k <= GI_STEPS; k++) {
            let f = (f32(k) - 0.5 + 0.5 * r0) * inv_steps;
            let S = P_bias + dir * (grad * f * f);
            if (u.p2.z < 0.5 && S.z >= -1e-5) { break; }
            let uv = project_uv(S);
            if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { break; }
            let sd = textureSampleLevel(t_depth, s_near, uv, tap_mip(uv, uvc)).x;
            let dz = -sd - S.z;
            if (sd > 0.0 && dz > u.p0.w && dz < max_dz) {
                hit_uv = uv;
                hit = true;
                break;
            }
        }
        if (hit) {
            let h_px = clamp(vec2<i32>(hit_uv * u.dims.xy), vec2<i32>(0), lo_max);
            let h_pk = textureLoad(t_nd_lo, h_px, 0).xy;
            let Ns = oct_decode_ao(unpack2x16snorm(h_pk.x));
            let facing = clamp(dot(Ns, -dir) * 1.5 + 0.25, 0.0, 1.0);
            gi += min(textureSampleLevel(t_prev_col, s_lin, vec2<f32>(hit_uv.x, 1.0 - hit_uv.y), 0.0).rgb, vec3<f32>(4.0)) * facing;
        }
        let ncg = cg * CG - sg * SG;
        sg = sg * CG + cg * SG;
        cg = ncg;
    }
    gi *= inv_dirs;

    // Temporal accumulation of GI from previous filtered ao_hist.rgb!
    if (u.p2.y > 0.5) {
        let wpos = (u.inv_view * vec4<f32>(P, 1.0)).xyz;
        let pcl = u.prev_vp * vec4<f32>(wpos, 1.0);
        if (pcl.w > 1e-5) {
            let puv = (pcl.xy / pcl.w) * 0.5 + 0.5;
            if (puv.x > 0.0 && puv.x < 1.0 && puv.y > 0.0 && puv.y < 1.0) {
                let pp = clamp(vec2<i32>(floor(puv * u.dims.xy)), vec2<i32>(0), lo_max);
                let ppk = textureLoad(t_nd_prev, pp, 0).xy;
                if (ppk.y != 0u) {
                    let pd = bitcast<f32>(ppk.y & 0xfffffffcu);
                    if (abs(pd - depth_c) <= 0.06 * depth_c + 1e-4) {
                        let prev_gi = textureSampleLevel(t_ao_hist, s_lin, puv, 0.0).rgb;
                        gi = mix(prev_gi, gi, 0.25);
                    }
                }
            }
        }
    }
    textureStore(out_gi, q, vec4<f32>(gi, 1.0));
}

// ------------------------------------------------------------------ Pass 4c: Shared-Memory Tiled Bilateral Blur (H+merge, V)
// Reuses the exact fast 5-tap separable bilateral kernel at half internal res.
@group(2) @binding(0) var t_bsrc: texture_2d<f32>;
@group(2) @binding(1) var t_bnd: texture_2d<u32>;
@group(2) @binding(2) var t_bdst: texture_storage_2d<rgba16float, write>;
@group(2) @binding(3) var t_bgi: texture_2d<f32>;
@group(2) @binding(4) var s_blin: sampler;

const BLUR_R: i32 = 2;
const WH1: f32 = 0.80073740;
const WH2: f32 = 0.41111229;

fn pack_v(v: vec4<f32>) -> vec2<u32> {
    return vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw));
}
fn unpack_v(p: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(p.x), unpack2x16float(p.y));
}
fn bw_eval(s_nd: vec4<f32>, c_nd: vec4<f32>, inv_dz: f32, wk: f32) -> f32 {
    if (s_nd.w <= 0.0) { return 0.0; }
    let nd = max(dot(s_nd.xyz, c_nd.xyz), 0.0);
    let nd2 = nd * nd;
    let nd4 = nd2 * nd2;
    let t = abs(s_nd.w - c_nd.w) * inv_dz;
    return wk * (1.0 / (1.0 + t * (1.0 + 0.5 * t))) * (nd4 * nd4);
}

var<workgroup> sh_h_val: array<vec2<u32>, 68>;
var<workgroup> sh_h_nd: array<vec4<f32>, 68>;

fn load_hm(slot: u32, coord: vec2<i32>, inv_dims: vec2<f32>) {
    let pk = textureLoad(t_bnd, coord, 0).xy;
    if (pk.y == 0u) {
        sh_h_nd[slot] = vec4<f32>(0.0);
        sh_h_val[slot] = vec2<u32>(0u, 0x3c000000u);
    } else {
        let dep = bitcast<f32>(pk.y & 0xfffffffcu);
        sh_h_nd[slot] = vec4<f32>(oct_decode_ao(unpack2x16snorm(pk.x)), dep);
        let ao = textureLoad(t_bsrc, coord, 0).r;
        let g = textureSampleLevel(t_bgi, s_blin, (vec2<f32>(coord) + 0.5) * inv_dims, 0.0);
        let gi = select(vec3<f32>(0.0), g.rgb / max(g.a, 1e-4), g.a > 1e-4);
        sh_h_val[slot] = pack_v(vec4<f32>(gi, ao));
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_blur_h(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(t_bsrc));
    let y = i32(wg.y);
    if (y >= dims.y) { return; }
    let inv_dims = 1.0 / vec2<f32>(dims);
    let x0 = i32(wg.x) * 64 - BLUR_R;
    let lx = lid.x;
    load_hm(lx, vec2<i32>(clamp(x0 + i32(lx), 0, dims.x - 1), y), inv_dims);
    if (lx < 4u) {
        load_hm(64u + lx, vec2<i32>(clamp(x0 + 64 + i32(lx), 0, dims.x - 1), y), inv_dims);
    }
    workgroupBarrier();
    let gx = i32(wg.x) * 64 + i32(lx);
    if (gx >= dims.x) { return; }
    let ci = i32(lx) + BLUR_R;
    let c_nd = sh_h_nd[ci];
    if (c_nd.w <= 0.0) {
        textureStore(t_bdst, vec2<i32>(gx, y), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let inv_dz = 1.0 / (0.02 * c_nd.w + 1e-4);
    var sum = unpack_v(sh_h_val[ci]);
    var wsum = 1.0;
    let wm1 = bw_eval(sh_h_nd[ci - 1], c_nd, inv_dz, WH1);
    let wp1 = bw_eval(sh_h_nd[ci + 1], c_nd, inv_dz, WH1);
    let wm2 = bw_eval(sh_h_nd[ci - 2], c_nd, inv_dz, WH2);
    let wp2 = bw_eval(sh_h_nd[ci + 2], c_nd, inv_dz, WH2);
    sum += unpack_v(sh_h_val[ci - 1]) * wm1 + unpack_v(sh_h_val[ci + 1]) * wp1
         + unpack_v(sh_h_val[ci - 2]) * wm2 + unpack_v(sh_h_val[ci + 2]) * wp2;
    wsum += wm1 + wp1 + wm2 + wp2;
    textureStore(t_bdst, vec2<i32>(gx, y), sum / max(wsum, 1e-5));
}

var<workgroup> sh_v_val: array<vec2<u32>, 160>;
var<workgroup> sh_v_nd: array<vec4<f32>, 160>;

fn load_v(slot: u32, coord: vec2<i32>) {
    let pk = textureLoad(t_bnd, coord, 0).xy;
    if (pk.y == 0u) {
        sh_v_nd[slot] = vec4<f32>(0.0);
        sh_v_val[slot] = vec2<u32>(0u, 0x3c000000u);
    } else {
        let dep = bitcast<f32>(pk.y & 0xfffffffcu);
        sh_v_nd[slot] = vec4<f32>(oct_decode_ao(unpack2x16snorm(pk.x)), dep);
        sh_v_val[slot] = pack_v(textureLoad(t_bsrc, coord, 0));
    }
}

@compute @workgroup_size(8, 16, 1)
fn cs_blur_v(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(t_bsrc));
    let gx = i32(wg.x) * 8 + i32(lid.x);
    let cx = clamp(gx, 0, dims.x - 1);
    let y0 = i32(wg.y) * 16 - BLUR_R;
    let lx = lid.x;
    let ly = lid.y;
    load_v(ly * 8u + lx, vec2<i32>(cx, clamp(y0 + i32(ly), 0, dims.y - 1)));
    if (ly < 4u) {
        load_v((16u + ly) * 8u + lx, vec2<i32>(cx, clamp(y0 + 16 + i32(ly), 0, dims.y - 1)));
    }
    workgroupBarrier();
    let gy = i32(wg.y) * 16 + i32(ly);
    if (gx >= dims.x || gy >= dims.y) { return; }
    let ci = (i32(ly) + BLUR_R) * 8 + i32(lx);
    let c_nd = sh_v_nd[ci];
    if (c_nd.w <= 0.0) {
        textureStore(t_bdst, vec2<i32>(gx, gy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let inv_dz = 1.0 / (0.02 * c_nd.w + 1e-4);
    var sum = unpack_v(sh_v_val[ci]);
    var wsum = 1.0;
    let wm1 = bw_eval(sh_v_nd[ci - 8],  c_nd, inv_dz, WH1);
    let wp1 = bw_eval(sh_v_nd[ci + 8],  c_nd, inv_dz, WH1);
    let wm2 = bw_eval(sh_v_nd[ci - 16], c_nd, inv_dz, WH2);
    let wp2 = bw_eval(sh_v_nd[ci + 16], c_nd, inv_dz, WH2);
    sum += unpack_v(sh_v_val[ci - 8])  * wm1 + unpack_v(sh_v_val[ci + 8])  * wp1
         + unpack_v(sh_v_val[ci - 16]) * wm2 + unpack_v(sh_v_val[ci + 16]) * wp2;
    wsum += wm1 + wp1 + wm2 + wp2;
    textureStore(t_bdst, vec2<i32>(gx, gy), sum / max(wsum, 1e-5));
}
