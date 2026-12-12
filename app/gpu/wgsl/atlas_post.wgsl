// Full-screen post passes for the wgpu whole-body atlas.
// Each section uses @group(0) = AtlasFrame and @group(1) = pass-specific bindings.

struct FsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> FsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: FsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

@group(0) @binding(0) var<uniform> frame: AtlasFrame;

// --- SECTION: SSAO_BASE ---
struct SsaoKernel {
    k: array<vec4<f32>, 16>,
};

@group(1) @binding(0) var<uniform> kernel: SsaoKernel;
@group(1) @binding(1) var depth_tex: texture_depth_2d;
@group(1) @binding(2) var normal_tex: texture_2d<f32>;
@group(1) @binding(3) var noise_tex: texture_2d<f32>;

fn view_pos_at(px: vec2<i32>, dims: vec2<i32>) -> vec3<f32> {
    let c = clamp(px, vec2<i32>(0), dims - vec2<i32>(1));
    let d = textureLoad(depth_tex, c, 0);
    let uv = (vec2<f32>(c) + 0.5) / vec2<f32>(dims);
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let p = frame.inv_proj * ndc;
    return p.xyz / p.w;
}

@fragment
fn fs_ssao_base(in: FsOut) -> @location(0) f32 {
    let dims = vec2<i32>(textureDimensions(depth_tex));
    let px = vec2<i32>(in.pos.xy);
    let d = textureLoad(depth_tex, px, 0);
    let nrm4 = textureLoad(normal_tex, px, 0);
    if (d >= 1.0 || nrm4.a < 0.5) {
        return 1.0;
    }
    let P = view_pos_at(px, dims);
    let N = normalize(nrm4.xyz * 2.0 - 1.0);
    let ny = (dims.y - 1 - px.y) & 3;
    let rnd = normalize(textureLoad(noise_tex, vec2<i32>(px.x & 3, ny), 0).xyz * 2.0 - 1.0);
    let T = normalize(rnd - N * dot(rnd, N));
    let B = cross(N, T);
    let TBN = mat3x3<f32>(T, B, N);
    let radius = frame.hover_lin_rad.w;
    var occ = 0.0;
    for (var i = 0; i < 16; i++) {
        let S = P + (TBN * kernel.k[i].xyz) * radius;
        let off = frame.proj * vec4<f32>(S, 1.0);
        let ndc = off.xy / off.w;
        let suv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (suv.x < 0.0 || suv.y < 0.0 || suv.x > 1.0 || suv.y > 1.0) {
            continue;
        }
        let spx = vec2<i32>(suv * vec2<f32>(dims));
        let sd = view_pos_at(spx, dims).z;
        let rng = smoothstep(0.0, 1.0, radius / max(abs(P.z - sd), 1e-6));
        occ += select(0.0, 1.0, sd >= S.z + 0.025 * radius) * rng;
    }
    return 1.0 - occ / 16.0;
}

// --- SECTION: BLUR_BASE ---
@group(1) @binding(0) var ao_src: texture_2d<f32>;
@group(1) @binding(1) var samp_lin: sampler;

@fragment
fn fs_blur_base(in: FsOut) -> @location(0) f32 {
    let texel = frame.screen.zw;
    var sum = 0.0;
    for (var x = -2; x < 2; x++) {
        for (var y = -2; y < 2; y++) {
            sum += textureSampleLevel(ao_src, samp_lin, in.uv + (vec2<f32>(f32(x), f32(y)) + 0.5) * texel, 0.0).r;
        }
    }
    return sum / 16.0;
}

// --- SECTION: COMPOSITE ---
@group(1) @binding(0) var g_color: texture_2d<f32>;
@group(1) @binding(1) var g_ao: texture_2d<f32>;
@group(1) @binding(2) var g_depth: texture_depth_2d;
@group(1) @binding(3) var samp_ao: sampler;

@fragment
fn fs_composite(in: FsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.pos.xy);
    let d = textureLoad(g_depth, px, 0);
    if (d >= 1.0) {
        let uv_gl = vec2<f32>(in.uv.x, 1.0 - in.uv.y);
        return vec4<f32>(background_color(uv_gl, frame), 1.0);
    }
    var col = decode_hdr10(textureLoad(g_color, px, 0).rgb);
    if (frame.bg_bot_ao.w > 0.5) {
        let ao = textureSampleLevel(g_ao, samp_ao, in.uv, 0.0).r;
        col *= mix(1.0, ao, frame.sel_lin_ao.w);
    }
    return vec4<f32>(to_display(col), 1.0);
}

// --- SECTION: FINAL ---
@group(1) @binding(0) var f_hdr: texture_2d<f32>;
@group(1) @binding(1) var f_mask: texture_2d<f32>;
@group(1) @binding(2) var f_mask_depth: texture_depth_2d;
@group(1) @binding(3) var f_depth: texture_depth_2d;
@group(1) @binding(4) var f_id: texture_2d<u32>;

@fragment
fn fs_final(in: FsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(f_hdr));
    let px = vec2<i32>(in.pos.xy);
    var col = textureLoad(f_hdr, px, 0).rgb;

    if (frame.hover_disp_hsel.w > 0.5) {
        let m = textureLoad(f_mask, px, 0).r;
        let sd = textureLoad(f_depth, px, 0);
        let md = textureLoad(f_mask_depth, px, 0);
        if (m > 0.5 && md > sd + 1e-6) {
            let py_gl = f32(dims.y - 1 - px.y);
            let hatch = step(0.5, fract((f32(px.x) + py_gl) / 9.0));
            col = mix(col, frame.sel_disp_hid.xyz, 0.28 + 0.10 * hatch);
        }
        var edge = 0.0;
        var occluded = 0.0;
        if (m < 0.5) {
            for (var i = 0; i < 12; i++) {
                let ang = f32(i) * 0.5235988;
                let o = vec2<i32>(round(vec2<f32>(cos(ang), -sin(ang)) * 2.5));
                let q = clamp(px + o, vec2<i32>(0), dims - vec2<i32>(1));
                let mm = textureLoad(f_mask, q, 0).r;
                if (mm > 0.5) {
                    edge = 1.0;
                    let nd = textureLoad(f_mask_depth, q, 0);
                    let ssd = textureLoad(f_depth, q, 0);
                    if (nd > ssd + 1e-6) { occluded += 1.0; }
                }
            }
        }
        if (edge > 0.5) {
            let vis = select(1.0, 0.55, occluded > 0.0);
            col = mix(col, frame.sel_disp_hid.xyz * 1.1, vis);
        }
    }

    let hid = u32(max(frame.sel_disp_hid.w + 0.5, 0.0));
    if (hid > 0u) {
        let id = textureLoad(f_id, px, 0).r;
        if (id != hid) {
            var e = 0.0;
            let x0 = max(px.x - 1, 0);
            let x1 = min(px.x + 1, dims.x - 1);
            let y0 = max(px.y - 1, 0);
            let y1 = min(px.y + 1, dims.y - 1);
            e += select(0.0, 1.0, textureLoad(f_id, vec2<i32>(x1, px.y), 0).r == hid);
            e += select(0.0, 1.0, textureLoad(f_id, vec2<i32>(x0, px.y), 0).r == hid);
            e += select(0.0, 1.0, textureLoad(f_id, vec2<i32>(px.x, y1), 0).r == hid);
            e += select(0.0, 1.0, textureLoad(f_id, vec2<i32>(px.x, y0), 0).r == hid);
            if (e > 0.0) {
                col = mix(col, frame.hover_disp_hsel.xyz, 0.85);
            }
        }
    }

    let luma = dot(col, vec3<f32>(0.299, 0.587, 0.114));
    return vec4<f32>(col, luma);
}

// --- SECTION: FXAA ---
@group(1) @binding(0) var fx_src: texture_2d<f32>;
@group(1) @binding(1) var fx_samp: sampler;

@fragment
fn fs_fxaa(in: FsOut) -> @location(0) vec4<f32> {
    let c = textureSampleLevel(fx_src, fx_samp, in.uv, 0.0);
    if (frame.bg_spot_fxaa.w < 0.5) {
        return vec4<f32>(c.rgb, 1.0);
    }
    let texel = frame.screen.zw;
    let lM = c.a;
    let lNW = textureSampleLevel(fx_src, fx_samp, in.uv + vec2<f32>(-1.0, -1.0) * texel, 0.0).a;
    let lNE = textureSampleLevel(fx_src, fx_samp, in.uv + vec2<f32>( 1.0, -1.0) * texel, 0.0).a;
    let lSW = textureSampleLevel(fx_src, fx_samp, in.uv + vec2<f32>(-1.0,  1.0) * texel, 0.0).a;
    let lSE = textureSampleLevel(fx_src, fx_samp, in.uv + vec2<f32>( 1.0,  1.0) * texel, 0.0).a;
    let lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
    let lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));
    if (lMax - lMin < max(0.0312, lMax * 0.125)) {
        return vec4<f32>(c.rgb, 1.0);
    }
    var dir = vec2<f32>(-((lNW + lNE) - (lSW + lSE)), ((lNW + lSW) - (lNE + lSE)));
    let reduce = max((lNW + lNE + lSW + lSE) * 0.03125, 1.0 / 128.0);
    let rmin = 1.0 / (min(abs(dir.x), abs(dir.y)) + reduce);
    dir = clamp(dir * rmin, vec2<f32>(-8.0), vec2<f32>(8.0)) * texel;
    let a = 0.5 * (
        textureSampleLevel(fx_src, fx_samp, in.uv + dir * (1.0 / 3.0 - 0.5), 0.0).rgb +
        textureSampleLevel(fx_src, fx_samp, in.uv + dir * (2.0 / 3.0 - 0.5), 0.0).rgb
    );
    let b = a * 0.5 + 0.25 * (
        textureSampleLevel(fx_src, fx_samp, in.uv + dir * -0.5, 0.0).rgb +
        textureSampleLevel(fx_src, fx_samp, in.uv + dir * 0.5, 0.0).rgb
    );
    let lB = dot(b, vec3<f32>(0.299, 0.587, 0.114));
    let out_rgb = select(b, a, lB < lMin || lB > lMax);
    return vec4<f32>(out_rgb, 1.0);
}

// --- SECTION: SSAO_HALF ---
struct SsaoKernelH {
    k: array<vec4<f32>, 16>,
};

@group(1) @binding(0) var<uniform> kernel_h: SsaoKernelH;
@group(1) @binding(1) var depth_tex_h: texture_depth_2d;
@group(1) @binding(2) var normal_tex_h: texture_2d<f32>;
@group(1) @binding(3) var noise_tex_h: texture_2d<f32>;

fn view_pos_at_h(px: vec2<i32>, dims: vec2<i32>) -> vec3<f32> {
    let c = clamp(px, vec2<i32>(0), dims - vec2<i32>(1));
    let d = textureLoad(depth_tex_h, c, 0);
    let uv = (vec2<f32>(c) + 0.5) / vec2<f32>(dims);
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let p = frame.inv_proj * ndc;
    return p.xyz / p.w;
}

@fragment
fn fs_ssao_half(in: FsOut) -> @location(0) f32 {
    let dims = vec2<i32>(textureDimensions(depth_tex_h));
    let hpx = vec2<i32>(in.pos.xy);
    let b = hpx * 2;
    // Pick nearest non-background pixel in 2x2 block so silhouettes stay crisp
    var px = clamp(b, vec2<i32>(0), dims - vec2<i32>(1));
    var d = textureLoad(depth_tex_h, px, 0);
    for (var dy = 0; dy < 2; dy++) {
        for (var dx = 0; dx < 2; dx++) {
            if (dx == 0 && dy == 0) { continue; }
            let q = clamp(b + vec2<i32>(dx, dy), vec2<i32>(0), dims - vec2<i32>(1));
            let dq = textureLoad(depth_tex_h, q, 0);
            if (dq < d) {
                d = dq;
                px = q;
            }
        }
    }
    let nrm4 = textureLoad(normal_tex_h, px, 0);
    if (d >= 1.0 || nrm4.a < 0.5) {
        return 1.0;
    }
    let P = view_pos_at_h(px, dims);
    let N = normalize(nrm4.xyz * 2.0 - 1.0);
    let ny = (dims.y - 1 - px.y) & 3;
    let rnd = normalize(textureLoad(noise_tex_h, vec2<i32>(px.x & 3, ny), 0).xyz * 2.0 - 1.0);
    let T = normalize(rnd - N * dot(rnd, N));
    let B = cross(N, T);
    let TBN = mat3x3<f32>(T, B, N);
    let radius = frame.hover_lin_rad.w;
    var occ = 0.0;
    for (var i = 0; i < 16; i++) {
        let S = P + (TBN * kernel_h.k[i].xyz) * radius;
        let off = frame.proj * vec4<f32>(S, 1.0);
        let ndc = off.xy / off.w;
        let suv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (suv.x < 0.0 || suv.y < 0.0 || suv.x > 1.0 || suv.y > 1.0) {
            continue;
        }
        let spx = vec2<i32>(suv * vec2<f32>(dims));
        let sd = view_pos_at_h(spx, dims).z;
        let rng = smoothstep(0.0, 1.0, radius / max(abs(P.z - sd), 1e-6));
        occ += select(0.0, 1.0, sd >= S.z + 0.025 * radius) * rng;
    }
    return 1.0 - occ / 16.0;
}

// --- SECTION: BLUR_HALF ---
@group(1) @binding(0) var ao_h_src: texture_2d<f32>;
@group(1) @binding(1) var samp_h_lin: sampler;

@fragment
fn fs_blur_half(in: FsOut) -> @location(0) f32 {
    // 4 bilinear taps at half-res cover the exact 4x4 full-res box footprint in 1/16th the work!
    let hdims = vec2<f32>(textureDimensions(ao_h_src));
    let ht = 0.5 / hdims;
    let s0 = textureSampleLevel(ao_h_src, samp_h_lin, in.uv + vec2<f32>(-ht.x, -ht.y), 0.0).r;
    let s1 = textureSampleLevel(ao_h_src, samp_h_lin, in.uv + vec2<f32>( ht.x, -ht.y), 0.0).r;
    let s2 = textureSampleLevel(ao_h_src, samp_h_lin, in.uv + vec2<f32>(-ht.x,  ht.y), 0.0).r;
    let s3 = textureSampleLevel(ao_h_src, samp_h_lin, in.uv + vec2<f32>( ht.x,  ht.y), 0.0).r;
    return 0.25 * (s0 + s1 + s2 + s3);
}

// --- SECTION: FXAA_FUSED ---
@group(1) @binding(0) var fx_f_src: texture_2d<f32>;
@group(1) @binding(1) var fx_f_samp: sampler;

fn luma_rgb(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

@fragment
fn fs_fxaa_fused(in: FsOut) -> @location(0) vec4<f32> {
    let px = in.uv * vec2<f32>(textureDimensions(fx_f_src));   // render pixels: the target can differ (render_scale)
    if (px.x < frame.body_rect.x || px.x >= frame.body_rect.z ||
        px.y < frame.body_rect.y || px.y >= frame.body_rect.w) {
        let uv_gl = vec2<f32>(in.uv.x, 1.0 - in.uv.y);
        return vec4<f32>(background_color(uv_gl, frame), 1.0);
    }
    let c = textureSampleLevel(fx_f_src, fx_f_samp, in.uv, 0.0).rgb;
    if (frame.bg_spot_fxaa.w < 0.5) {
        return vec4<f32>(c, 1.0);
    }
    let texel = frame.screen.zw;
    let lM = luma_rgb(c);
    let lNW = luma_rgb(textureSampleLevel(fx_f_src, fx_f_samp, in.uv + vec2<f32>(-1.0, -1.0) * texel, 0.0).rgb);
    let lNE = luma_rgb(textureSampleLevel(fx_f_src, fx_f_samp, in.uv + vec2<f32>( 1.0, -1.0) * texel, 0.0).rgb);
    let lSW = luma_rgb(textureSampleLevel(fx_f_src, fx_f_samp, in.uv + vec2<f32>(-1.0,  1.0) * texel, 0.0).rgb);
    let lSE = luma_rgb(textureSampleLevel(fx_f_src, fx_f_samp, in.uv + vec2<f32>( 1.0,  1.0) * texel, 0.0).rgb);
    let lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
    let lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));
    if (lMax - lMin < max(0.0312, lMax * 0.125)) {
        return vec4<f32>(c, 1.0);
    }
    var dir = vec2<f32>(-((lNW + lNE) - (lSW + lSE)), ((lNW + lSW) - (lNE + lSE)));
    let reduce = max((lNW + lNE + lSW + lSE) * 0.03125, 1.0 / 128.0);
    let rmin = 1.0 / (min(abs(dir.x), abs(dir.y)) + reduce);
    dir = clamp(dir * rmin, vec2<f32>(-8.0), vec2<f32>(8.0)) * texel;
    let a = 0.5 * (
        textureSampleLevel(fx_f_src, fx_f_samp, in.uv + dir * (1.0 / 3.0 - 0.5), 0.0).rgb +
        textureSampleLevel(fx_f_src, fx_f_samp, in.uv + dir * (2.0 / 3.0 - 0.5), 0.0).rgb
    );
    let b = a * 0.5 + 0.25 * (
        textureSampleLevel(fx_f_src, fx_f_samp, in.uv + dir * -0.5, 0.0).rgb +
        textureSampleLevel(fx_f_src, fx_f_samp, in.uv + dir * 0.5, 0.0).rgb
    );
    let lB = luma_rgb(b);
    let out_rgb = select(b, a, lB < lMin || lB > lMax);
    return vec4<f32>(out_rgb, 1.0);
}

// --- SECTION: CAP_DEPTH ---
// Radiology slice-only view (CAPMIX_FS): the winning cut face's depth on the plane (atlas_slice.wgsl fs_cap) becomes the
// scene depth; pixels with no cut face keep the cleared 1.0.
@group(1) @binding(0) var cap_zp: texture_2d<f32>;

@fragment
fn fs_cap_depth(in: FsOut) -> @builtin(frag_depth) f32 {
    let zp = textureLoad(cap_zp, vec2<i32>(in.pos.xy), 0).r;
    if (zp <= 0.0) {
        discard;
    }
    return zp;
}
