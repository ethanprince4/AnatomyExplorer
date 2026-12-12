// BLUR_FS + workgroup shared-memory tiled half-res bilateral compute blur (cs_blur_h_lo, cs_blur_v_lo).
// Fragment bindings: 0 uniform, 1 src (filterable float, rgba16float), 2 nd (unfilterable), 3 linear, 4 nearest.
// Compute bindings: 5 csrc (rgba16float), 6 cnd (rg32uint packed oct-normal + depth), 7 cdst (write-only rgba16float).
struct U {
    dir: vec2<f32>,
    _p0: vec2<f32>,
};
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var t_src: texture_2d<f32>;
@group(0) @binding(2) var t_nd: texture_2d<f32>;
@group(0) @binding(3) var s_lin: sampler;
@group(0) @binding(4) var s_near: sampler;

@fragment
fn fs_blur(@location(0) v_uv: vec2<f32>) -> @location(0) vec4<f32> {
    let c = textureSampleLevel(t_nd, s_near, v_uv, 0.0);
    if (c.w <= 0.0) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    let neg_inv_dz = -1.44269504 / (0.02 * c.w + 1e-4);
    var sum = textureSampleLevel(t_src, s_lin, v_uv, 0.0);
    var wsum = 1.0;
    const W13: array<f32, 6> = array<f32, 6>(
        0.94595947, 0.80073740, 0.60653066, 0.41111229, 0.24935221, 0.13533528
    );
    for (var k: i32 = 1; k <= 6; k++) {
        let off = u.dir * f32(k);
        let wk = W13[k - 1];
        for (var sgn: i32 = -1; sgn <= 1; sgn += 2) {
            let uv = v_uv + off * f32(sgn);
            let s = textureSampleLevel(t_nd, s_near, uv, 0.0);
            if (s.w > 0.0) {
                let nd = max(dot(s.xyz, c.xyz), 0.0);
                let nd2 = nd * nd;
                let nd4 = nd2 * nd2;
                let w = wk * exp2(abs(s.w - c.w) * neg_inv_dz) * (nd4 * nd4);
                sum += textureSampleLevel(t_src, s_lin, uv, 0.0) * w;
                wsum += w;
            }
        }
    }
    return sum / max(wsum, 1e-5);
}

// ------------------------------------------------------------------ tiled shared-memory half-res compute blur
// Half-res step = 2 full-res pixels. Radius R = 2 (5 taps: -2..+2 -> +-4 full-res px, plus the 2x2 bilateral
// upsample -> +-5 px effective footprint) uses compact packed shared memory (24 B/slot: vec2<u32> f16x4 value +
// vec4<f32> normal/depth) and a zero-SFU rational depth falloff 1/(1 + t + 0.5*t^2) closely matching exp(-t).
@group(0) @binding(5) var t_csrc: texture_2d<f32>;
@group(0) @binding(6) var t_cnd: texture_2d<u32>;
@group(0) @binding(7) var t_cdst: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var t_cgi: texture_2d<f32>;
@group(0) @binding(9) var s_clin: sampler;
override MERGE_GI: bool = false;

const BLUR_R: i32 = 2;
const WH1: f32 = 0.80073740;   // exp(-4 / 18)
const WH2: f32 = 0.41111229;   // exp(-16 / 18)

fn oct_decode_blur(p: vec2<f32>) -> vec3<f32> {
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

fn pack_val(v: vec4<f32>) -> vec2<u32> {
    return vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw));
}

fn unpack_val(p: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(p.x), unpack2x16float(p.y));
}

fn bilateral_w(s_nd: vec4<f32>, c_nd: vec4<f32>, inv_dz: f32, wk: f32) -> f32 {
    if (s_nd.w <= 0.0) { return 0.0; }
    let nd = max(dot(s_nd.xyz, c_nd.xyz), 0.0);
    let nd2 = nd * nd;
    let nd4 = nd2 * nd2;
    let t = abs(s_nd.w - c_nd.w) * inv_dz;
    let wd = 1.0 / (1.0 + t * (1.0 + 0.5 * t));
    return wk * wd * (nd4 * nd4);
}

// Horizontal pass: 64 pixels + 4 halo = 68 slots x 24 B = 1.63 KB shared memory (high occupancy on iGPU)
var<workgroup> sh_h_val: array<vec2<u32>, 68>;
var<workgroup> sh_h_nd: array<vec4<f32>, 68>;

fn load_h(slot: u32, coord: vec2<i32>) {
    let pk = textureLoad(t_cnd, coord, 0).xy;
    if (pk.y == 0u) {
        sh_h_nd[slot] = vec4<f32>(0.0);
        sh_h_val[slot] = vec2<u32>(0u, 0x3c000000u);
    } else {
        let dep = bitcast<f32>(pk.y & 0xfffffffcu);
        sh_h_nd[slot] = vec4<f32>(oct_decode_blur(unpack2x16snorm(pk.x)), dep);
        sh_h_val[slot] = pack_val(textureLoad(t_csrc, coord, 0));
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_blur_h_lo(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(t_csrc));
    let y = i32(wg.y);
    if (y >= dims.y) { return; }
    let x0 = i32(wg.x) * 64 - BLUR_R;
    let lx = lid.x;
    load_h(lx, vec2<i32>(clamp(x0 + i32(lx), 0, dims.x - 1), y));
    if (lx < 4u) {
        load_h(64u + lx, vec2<i32>(clamp(x0 + 64 + i32(lx), 0, dims.x - 1), y));
    }
    workgroupBarrier();
    let gx = i32(wg.x) * 64 + i32(lx);
    if (gx >= dims.x) { return; }
    let ci = i32(lx) + BLUR_R;
    let c_nd = sh_h_nd[ci];
    if (c_nd.w <= 0.0) {
        textureStore(t_cdst, vec2<i32>(gx, y), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let inv_dz = 1.0 / (0.02 * c_nd.w + 1e-4);
    var sum = unpack_val(sh_h_val[ci]);
    var wsum = 1.0;

    let wm1 = bilateral_w(sh_h_nd[ci - 1], c_nd, inv_dz, WH1);
    let wp1 = bilateral_w(sh_h_nd[ci + 1], c_nd, inv_dz, WH1);
    let wm2 = bilateral_w(sh_h_nd[ci - 2], c_nd, inv_dz, WH2);
    let wp2 = bilateral_w(sh_h_nd[ci + 2], c_nd, inv_dz, WH2);

    sum += unpack_val(sh_h_val[ci - 1]) * wm1 + unpack_val(sh_h_val[ci + 1]) * wp1
         + unpack_val(sh_h_val[ci - 2]) * wm2 + unpack_val(sh_h_val[ci + 2]) * wp2;
    wsum += wm1 + wp1 + wm2 + wp2;

    textureStore(t_cdst, vec2<i32>(gx, y), sum / max(wsum, 1e-5));
}

fn load_h_merge(slot: u32, coord: vec2<i32>, inv_dims: vec2<f32>) {
    let pk = textureLoad(t_cnd, coord, 0).xy;
    if (pk.y == 0u) {
        sh_h_nd[slot] = vec4<f32>(0.0);
        sh_h_val[slot] = vec2<u32>(0u, 0x3c000000u);
    } else {
        let dep = bitcast<f32>(pk.y & 0xfffffffcu);
        sh_h_nd[slot] = vec4<f32>(oct_decode_blur(unpack2x16snorm(pk.x)), dep);
        let ao = textureLoad(t_csrc, coord, 0).r;
        var gi = vec3<f32>(0.0);
        if (MERGE_GI) {
            let g = textureSampleLevel(t_cgi, s_clin, (vec2<f32>(coord) + 0.5) * inv_dims, 0.0);
            if (g.a > 1e-4) { gi = g.rgb / g.a; }
        }
        sh_h_val[slot] = pack_val(vec4<f32>(gi, ao));
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_blur_h_merge(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(t_csrc));
    let y = i32(wg.y);
    if (y >= dims.y) { return; }
    let inv_dims = 1.0 / vec2<f32>(dims);
    let x0 = i32(wg.x) * 64 - BLUR_R;
    let lx = lid.x;
    load_h_merge(lx, vec2<i32>(clamp(x0 + i32(lx), 0, dims.x - 1), y), inv_dims);
    if (lx < 4u) {
        load_h_merge(64u + lx, vec2<i32>(clamp(x0 + 64 + i32(lx), 0, dims.x - 1), y), inv_dims);
    }
    workgroupBarrier();
    let gx = i32(wg.x) * 64 + i32(lx);
    if (gx >= dims.x) { return; }
    let ci = i32(lx) + BLUR_R;
    let c_nd = sh_h_nd[ci];
    if (c_nd.w <= 0.0) {
        textureStore(t_cdst, vec2<i32>(gx, y), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let inv_dz = 1.0 / (0.02 * c_nd.w + 1e-4);
    var sum = unpack_val(sh_h_val[ci]);
    var wsum = 1.0;

    let wm1 = bilateral_w(sh_h_nd[ci - 1], c_nd, inv_dz, WH1);
    let wp1 = bilateral_w(sh_h_nd[ci + 1], c_nd, inv_dz, WH1);
    let wm2 = bilateral_w(sh_h_nd[ci - 2], c_nd, inv_dz, WH2);
    let wp2 = bilateral_w(sh_h_nd[ci + 2], c_nd, inv_dz, WH2);

    sum += unpack_val(sh_h_val[ci - 1]) * wm1 + unpack_val(sh_h_val[ci + 1]) * wp1
         + unpack_val(sh_h_val[ci - 2]) * wm2 + unpack_val(sh_h_val[ci + 2]) * wp2;
    wsum += wm1 + wp1 + wm2 + wp2;

    textureStore(t_cdst, vec2<i32>(gx, y), sum / max(wsum, 1e-5));
}

// Vertical pass: 8x16 tile + 4 halo rows = 8x20 = 160 slots x 24 B = 3.84 KB shared memory
var<workgroup> sh_v_val: array<vec2<u32>, 160>;
var<workgroup> sh_v_nd: array<vec4<f32>, 160>;

fn load_v(slot: u32, coord: vec2<i32>) {
    let pk = textureLoad(t_cnd, coord, 0).xy;
    if (pk.y == 0u) {
        sh_v_nd[slot] = vec4<f32>(0.0);
        sh_v_val[slot] = vec2<u32>(0u, 0x3c000000u);
    } else {
        let dep = bitcast<f32>(pk.y & 0xfffffffcu);
        sh_v_nd[slot] = vec4<f32>(oct_decode_blur(unpack2x16snorm(pk.x)), dep);
        sh_v_val[slot] = pack_val(textureLoad(t_csrc, coord, 0));
    }
}

@compute @workgroup_size(8, 16, 1)
fn cs_blur_v_lo(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(t_csrc));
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
        textureStore(t_cdst, vec2<i32>(gx, gy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let inv_dz = 1.0 / (0.02 * c_nd.w + 1e-4);
    var sum = unpack_val(sh_v_val[ci]);
    var wsum = 1.0;

    let wm1 = bilateral_w(sh_v_nd[ci - 8],  c_nd, inv_dz, WH1);
    let wp1 = bilateral_w(sh_v_nd[ci + 8],  c_nd, inv_dz, WH1);
    let wm2 = bilateral_w(sh_v_nd[ci - 16], c_nd, inv_dz, WH2);
    let wp2 = bilateral_w(sh_v_nd[ci + 16], c_nd, inv_dz, WH2);

    sum += unpack_val(sh_v_val[ci - 8])  * wm1 + unpack_val(sh_v_val[ci + 8])  * wp1
         + unpack_val(sh_v_val[ci - 16]) * wm2 + unpack_val(sh_v_val[ci + 16]) * wp2;
    wsum += wm1 + wp1 + wm2 + wp2;

    textureStore(t_cdst, vec2<i32>(gx, gy), sum / max(wsum, 1e-5));
}
