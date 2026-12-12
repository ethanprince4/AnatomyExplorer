// Fused TAA/TAAU + OIT Composite + PBR-Neutral Tonemap + sRGB + Selection/Hover Outlines + Y-Flip -> target!
// Runs at full native output size (ow, oh) and writes BOTH:
//   @location(0) target (rgba8unorm, top-row-first -> eliminates separate `final` pass!)
//   @location(1) hist_next (rgba16float, GL bottom-up -> next frame TAAU history & GI bounce!)
//   @location(2) meta_next (r32uint, GL bottom-up -> packed item_id for next frame disocclusion check!)
//
// NOTE on row order:
//   `target` is top-row-first (row 0 = top of screen).
//   All internal textures (hdr_cur, vis_depth, item_id, hist_prev, oit) are GL bottom-up (row 0 = bottom).
//   In this pass, `@builtin(position).xy` is top-down screen pixel `(ox + 0.5, oy + 0.5)` ->
//   Wait: MRT attachments share the SAME fragment coordinate `(ox, oy)`!
//   So `hist_next` and `meta_next` are ALSO stored TOP-DOWN (same `(ox, oy)` as `target`!),
//   and we simply flip `v` when sampling internal GL-ordered textures (`hdr_cur`, `vis_depth`, `item_id`, `oit`)
//   and when GI samples `hist_prev` (`1.0 - uv.y`)!
//   That way ONE single MRT render pass writes BOTH `target` AND `hist_next` with ZERO extra flip pass!!

struct ResolveU {
    inv_vp_jit: mat4x4<f32>,     // inv(GL_TO_WGPU_Z @ VP_jittered) (un-negated Y)
    vp_unjit: mat4x4<f32>,       // GL_TO_WGPU_Z @ VP_cur_unjittered (un-negated Y)
    vp_prev: mat4x4<f32>,        // GL_TO_WGPU_Z @ VP_prev_unjittered (un-negated Y)
    dims: vec4<f32>,             // rw, rh, ow, oh
    jitter: vec4<f32>,           // jx, jy (in internal px), still_count (0 on move, 1..16 on static; -1 = MSAA mode), hist_valid (0/1)
    outline: vec4<f32>,          // rgb = outline, w = hover_id
    hover_col: vec4<f32>,        // rgb = hover_outline, w = exposure
    flags: vec4<f32>,            // x = outline_px, y = oit_on, z = has_sel, w = tonemap
};

@group(0) @binding(0) var<uniform> u: ResolveU;
@group(0) @binding(1) var t_hdr: texture_2d<f32>;          // internal (rw, rh) GL bottom-up
@group(0) @binding(2) var t_depth: texture_depth_2d;       // internal (rw, rh) GL bottom-up
@group(0) @binding(3) var t_item: texture_2d<u32>;         // internal (rw, rh) GL bottom-up
@group(0) @binding(4) var t_hist: texture_2d<f32>;         // output (ow, oh) TOP-DOWN
@group(0) @binding(5) var t_meta_prev: texture_2d<u32>;    // output (ow, oh) TOP-DOWN
@group(0) @binding(6) var t_accum: texture_2d<f32>;        // OIT accum (GL bottom-up)
@group(0) @binding(7) var t_weight: texture_2d<f32>;       // OIT weight (GL bottom-up)
@group(0) @binding(8) var s_lin: sampler;

@vertex
fn vs_fsq(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

fn ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// Perceptual tone-weight (Karis) for stable HDR filtering & variance clipping without ringing.
fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}
fn hdr_in(c: vec3<f32>) -> vec3<f32> {
    let m = max(max(c.r, max(c.g, c.b)), 0.0);
    return c / (1.0 + m);
}
fn hdr_out(c: vec3<f32>) -> vec3<f32> {
    let m = min(max(c.r, max(c.g, c.b)), 0.99);
    return c / (1.0 - m);
}

fn rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
        0.5 * c.r - 0.5 * c.b,
       -0.25 * c.r + 0.5 * c.g - 0.25 * c.b
    );
}
fn ycocg_to_rgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        c.x + c.y - c.z,
        c.x + c.z,
        c.x - c.y - c.z
    );
}

// 5-tap Catmull-Rom bicubic history fetch (sharp, zero bilinear blur!).
fn sample_hist_catmull(uv: vec2<f32>) -> vec3<f32> {
    let dims = u.dims.zw;
    let inv_dims = 1.0 / dims;
    let pos = uv * dims;
    let center = floor(pos - 0.5) + 0.5;
    let f = pos - center;
    let f2 = f * f;
    let f3 = f2 * f;

    let w0 = f2 - 0.5 * (f3 + f);
    let w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    let w3 = 0.5 * (f3 - f2);
    let w2 = 1.0 - w0 - w1 - w3;

    let w12 = w1 + w2;
    let tc0 = clamp((center - 1.0) * inv_dims, vec2<f32>(0.5) * inv_dims, vec2<f32>(1.0) - vec2<f32>(0.5) * inv_dims);
    let tc12 = clamp((center + w2 / max(w12, vec2<f32>(1e-5))) * inv_dims, vec2<f32>(0.5) * inv_dims, vec2<f32>(1.0) - vec2<f32>(0.5) * inv_dims);
    let tc3 = clamp((center + 2.0) * inv_dims, vec2<f32>(0.5) * inv_dims, vec2<f32>(1.0) - vec2<f32>(0.5) * inv_dims);

    var acc = vec3<f32>(0.0);
    var wsum = 0.0;
    let s1 = w12.x * w0.y;  acc += textureSampleLevel(t_hist, s_lin, vec2<f32>(tc12.x, tc0.y), 0.0).rgb * s1;  wsum += s1;
    let s2 = w0.x * w12.y;  acc += textureSampleLevel(t_hist, s_lin, vec2<f32>(tc0.x, tc12.y), 0.0).rgb * s2;  wsum += s2;
    let s3 = w12.x * w12.y; acc += textureSampleLevel(t_hist, s_lin, vec2<f32>(tc12.x, tc12.y), 0.0).rgb * s3; wsum += s3;
    let s4 = w3.x * w12.y;  acc += textureSampleLevel(t_hist, s_lin, vec2<f32>(tc3.x, tc12.y), 0.0).rgb * s4;  wsum += s4;
    let s5 = w12.x * w3.y;  acc += textureSampleLevel(t_hist, s_lin, vec2<f32>(tc12.x, tc3.y), 0.0).rgb * s5;  wsum += s5;
    return max(acc / max(wsum, 1e-5), vec3<f32>(0.0));
}

fn pbr_neutral(color_in: vec3<f32>) -> vec3<f32> {
    var color = color_in;
    const startCompression: f32 = 0.76;
    const desaturation: f32 = 0.15;
    let x = min(color.r, min(color.g, color.b));
    var offset = 0.04;
    if (x < 0.08) { offset = x - 6.25 * x * x; }
    color -= offset;
    let peak = max(color.r, max(color.g, color.b));
    if (peak < startCompression) { return color; }
    const d: f32 = 0.24;
    let newPeak = 1.0 - d * d / (peak + d - startCompression);
    color *= newPeak / peak;
    let g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    return mix(color, newPeak * vec3<f32>(1.0), g);
}

fn srgb(c_in: vec3<f32>) -> vec3<f32> {
    let c = clamp(c_in, vec3<f32>(0.0), vec3<f32>(1.0));
    return mix(c * 12.92, 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055, step(vec3<f32>(0.0031308), c));
}

fn item_at_gl(uv_gl: vec2<f32>) -> u32 {
    let max_i = vec2<i32>(u.dims.xy) - 1;
    let ip = clamp(vec2<i32>(floor(uv_gl * u.dims.xy)), vec2<i32>(0), max_i);
    return textureLoad(t_item, ip, 0).x;
}

struct ResolveOut {
    @location(0) out_col: vec4<f32>,
    @location(1) hist_next: vec4<f32>,
    @location(2) meta_next: u32,
};

@fragment
fn fs_resolve(@builtin(position) frag: vec4<f32>) -> ResolveOut {
    // Top-down output pixel coordinates: uv_top.y = 0 at top, 1 at bottom.
    let opx = vec2<i32>(frag.xy);
    let uv_top = frag.xy / u.dims.zw;
    // GL bottom-up UV for reading internal textures (hdr, vis_depth, item, oit).
    let uv_gl = vec2<f32>(uv_top.x, 1.0 - uv_top.y);

    let rdims = u.dims.xy;
    let rmax = vec2<i32>(rdims) - 1;
    // Internal pixel (ix, iy) sampled unjittered UV ((ix + 0.5 - jx)/rw, (iy + 0.5 - jy)/rh),
    // so `uv_gl` maps to internal pixel coordinate `ic = uv_gl * rdims + jitter - 0.5`.
    let ic = uv_gl * rdims + u.jitter.xy - 0.5;
    let base_i = clamp(vec2<i32>(round(ic)), vec2<i32>(0), rmax);
    let cur_item_c = textureLoad(t_item, base_i, 0).x;

    let is_static = u.jitter.z > 0.5;
    var resolved: vec3<f32>;

    if (u.jitter.z < -0.5) {
        // MSAA mode: the shaded pixels as they are, no history (bilinear only when the output is scaled).
        let f0 = clamp(vec2<i32>(floor(ic)), vec2<i32>(0), rmax);
        let f1 = min(f0 + vec2<i32>(1, 1), rmax);
        let fr = clamp(ic - vec2<f32>(f0), vec2<f32>(0.0), vec2<f32>(1.0));
        let c0 = mix(textureLoad(t_hdr, f0, 0).rgb, textureLoad(t_hdr, vec2<i32>(f1.x, f0.y), 0).rgb, fr.x);
        let c1 = mix(textureLoad(t_hdr, vec2<i32>(f0.x, f1.y), 0).rgb, textureLoad(t_hdr, f1, 0).rgb, fr.x);
        resolved = mix(c0, c1, fr.y);
    } else if (is_static && u.jitter.w > 0.5) {
        // Ultra-fast static progressive supersampling path (4-tap 2x2 HDR + 1-tap history, ZERO depth reads!).
        let f0 = clamp(vec2<i32>(floor(ic)), vec2<i32>(0), rmax);
        let f1 = min(f0 + vec2<i32>(1, 1), rmax);
        let p00 = f0;
        let p10 = vec2<i32>(f1.x, f0.y);
        let p01 = vec2<i32>(f0.x, f1.y);
        let p11 = f1;
        let c00 = textureLoad(t_hdr, p00, 0).rgb;
        let c10 = textureLoad(t_hdr, p10, 0).rgb;
        let c01 = textureLoad(t_hdr, p01, 0).rgb;
        let c11 = textureLoad(t_hdr, p11, 0).rgb;
        let d00 = vec2<f32>(p00) - ic; let w00 = exp2(-3.5 * dot(d00, d00)) / (1.0 + luma(c00));
        let d10 = vec2<f32>(p10) - ic; let w10 = exp2(-3.5 * dot(d10, d10)) / (1.0 + luma(c10));
        let d01 = vec2<f32>(p01) - ic; let w01 = exp2(-3.5 * dot(d01, d01)) / (1.0 + luma(c01));
        let d11 = vec2<f32>(p11) - ic; let w11 = exp2(-3.5 * dot(d11, d11)) / (1.0 + luma(c11));
        let cur_rgb = (c00 * w00 + c10 * w10 + c01 * w01 + c11 * w11) / max(w00 + w10 + w01 + w11, 1e-5);
        let hist = textureLoad(t_hist, opx, 0).rgb;
        let alpha = 1.0 / (u.jitter.z + 1.0);
        resolved = mix(hist, cur_rgb, alpha);
    } else {
        // Moving / first-frame path: 5-tap cross + nearest diagonal corner (6 HDR taps instead of 9, 5 depth/item taps!).
        let p_c = base_i;
        let p_l = clamp(base_i + vec2<i32>(-1, 0), vec2<i32>(0), rmax);
        let p_r = clamp(base_i + vec2<i32>( 1, 0), vec2<i32>(0), rmax);
        let p_d = clamp(base_i + vec2<i32>( 0,-1), vec2<i32>(0), rmax);
        let p_u = clamp(base_i + vec2<i32>( 0, 1), vec2<i32>(0), rmax);
        let sgn = vec2<i32>(select(-1, 1, ic.x >= f32(base_i.x)), select(-1, 1, ic.y >= f32(base_i.y)));
        let p_q = clamp(base_i + sgn, vec2<i32>(0), rmax);

        var min_z = textureLoad(t_depth, p_c, 0);
        var best_p = p_c;
        let zl = textureLoad(t_depth, p_l, 0); if (zl < min_z) { min_z = zl; best_p = p_l; }
        let zr = textureLoad(t_depth, p_r, 0); if (zr < min_z) { min_z = zr; best_p = p_r; }
        let zd = textureLoad(t_depth, p_d, 0); if (zd < min_z) { min_z = zd; best_p = p_d; }
        let zu = textureLoad(t_depth, p_u, 0); if (zu < min_z) { min_z = zu; best_p = p_u; }

        let c_c = textureLoad(t_hdr, p_c, 0).rgb;
        let c_l = textureLoad(t_hdr, p_l, 0).rgb;
        let c_r = textureLoad(t_hdr, p_r, 0).rgb;
        let c_d = textureLoad(t_hdr, p_d, 0).rgb;
        let c_u = textureLoad(t_hdr, p_u, 0).rgb;
        let c_q = textureLoad(t_hdr, p_q, 0).rgb;

        let dc = vec2<f32>(p_c) - ic; let wc = exp2(-3.2 * dot(dc, dc)) / (1.0 + luma(c_c));
        let dl = vec2<f32>(p_l) - ic; let wl = exp2(-3.2 * dot(dl, dl)) / (1.0 + luma(c_l));
        let dr = vec2<f32>(p_r) - ic; let wr = exp2(-3.2 * dot(dr, dr)) / (1.0 + luma(c_r));
        let dd = vec2<f32>(p_d) - ic; let wd = exp2(-3.2 * dot(dd, dd)) / (1.0 + luma(c_d));
        let du = vec2<f32>(p_u) - ic; let wu = exp2(-3.2 * dot(du, du)) / (1.0 + luma(c_u));
        let dq = vec2<f32>(p_q) - ic; let wq = exp2(-3.2 * dot(dq, dq)) / (1.0 + luma(c_q));
        let cur_rgb = (c_c * wc + c_l * wl + c_r * wr + c_d * wd + c_u * wu + c_q * wq)
                    / max(wc + wl + wr + wd + wu + wq, 1e-5);

        resolved = cur_rgb;
        // Skip motion vectors + 5-tap Catmull-Rom on pure background pixels (huge win on orbit frames!).
        if (u.jitter.w > 0.5 && min_z < 0.99999) {
            let best_ndc_j = (vec2<f32>(best_p) + 0.5) / rdims * 2.0 - 1.0;
            let hw = u.inv_vp_jit * vec4<f32>(best_ndc_j, min_z, 1.0);
            let wpos = hw.xyz / hw.w;
            let c_cur = u.vp_unjit * vec4<f32>(wpos, 1.0);
            let c_prv = u.vp_prev * vec4<f32>(wpos, 1.0);
            var vel_top = vec2<f32>(0.0);
            if (c_cur.w > 1e-5 && c_prv.w > 1e-5) {
                let d_gl = (c_cur.xy / c_cur.w - c_prv.xy / c_prv.w) * 0.5;
                vel_top = vec2<f32>(d_gl.x, -d_gl.y);
            }
            let prev_uv_top = uv_top - vel_top;
            if (prev_uv_top.x > 0.0 && prev_uv_top.x < 1.0 && prev_uv_top.y > 0.0 && prev_uv_top.y < 1.0) {
                let yc_c = rgb_to_ycocg(hdr_in(c_c));
                let yc_l = rgb_to_ycocg(hdr_in(c_l));
                let yc_r = rgb_to_ycocg(hdr_in(c_r));
                let yc_d = rgb_to_ycocg(hdr_in(c_d));
                let yc_u = rgb_to_ycocg(hdr_in(c_u));
                let yc_q = rgb_to_ycocg(hdr_in(c_q));
                let mu = (yc_c + yc_l + yc_r + yc_d + yc_u + yc_q) * (1.0 / 6.0);
                let m2 = (yc_c * yc_c + yc_l * yc_l + yc_r * yc_r + yc_d * yc_d + yc_u * yc_u + yc_q * yc_q) * (1.0 / 6.0);
                let sigma = sqrt(max(m2 - mu * mu, vec3<f32>(0.0)));

                let edge_item = (textureLoad(t_item, p_l, 0).x != cur_item_c)
                             || (textureLoad(t_item, p_r, 0).x != cur_item_c)
                             || (textureLoad(t_item, p_d, 0).x != cur_item_c)
                             || (textureLoad(t_item, p_u, 0).x != cur_item_c);
                let prev_px = clamp(vec2<i32>(floor(prev_uv_top * u.dims.zw)), vec2<i32>(0), vec2<i32>(u.dims.zw) - 1);
                let prev_item = textureLoad(t_meta_prev, prev_px, 0).x;

                var hist = sample_hist_catmull(prev_uv_top);
                let speed_px = length(vel_top * u.dims.zw);
                var gamma = select(1.25, 0.85, prev_item != cur_item_c || edge_item);
                let h_yc = clamp(rgb_to_ycocg(hdr_in(hist)), mu - gamma * sigma, mu + gamma * sigma);
                hist = hdr_out(max(ycocg_to_rgb(h_yc), vec3<f32>(0.0)));

                let d_near = length(vec2<f32>(base_i) - ic);
                let proximity = clamp(1.0 - d_near * 1.1, 0.25, 1.0);
                let base_a = select(0.14, 0.35, prev_item != cur_item_c);
                let alpha = clamp(mix(base_a, 0.30, clamp(speed_px * 0.08, 0.0, 1.0)) * proximity, 0.08, 0.65);
                resolved = mix(hist, cur_rgb, alpha);
            }
        }
    }

    // Store linear HDR history BEFORE OIT / tonemap / outlines (matches `opaque` for next frame's GI bounce too!).
    let hist_out = vec4<f32>(max(resolved, vec3<f32>(0.0)), 1.0);

    // 4. OIT composite (translucent / ghost parts)
    var col = resolved;
    if (u.flags.y > 0.5) {
        let acc = textureSampleLevel(t_accum, s_lin, uv_gl, 0.0);
        let wsum = textureSampleLevel(t_weight, s_lin, uv_gl, 0.0).r;
        let reveal = clamp(acc.a, 0.0, 1.0);
        if (wsum > 1e-6) {
            col = (acc.rgb / wsum) * (1.0 - reveal) + col * reveal;
        }
    }

    // 5. Exposure + PBR-Neutral tonemap + sRGB
    col *= exp2(u.hover_col.w);
    if (u.flags.w > 0.5) { col = pbr_neutral(col); }
    col = srgb(col);

    // 6. Selection & hover outlines (only runs when selected or hovered -> 0 cost during normal orbit!)
    let has_sel = u.flags.z > 0.5;
    let hover_id = u32(max(u.outline.w + 0.5, 0.0));
    if (has_sel || hover_id > 0u) {
        let texel = 1.0 / u.dims.zw;
        let c_pk = item_at_gl(uv_gl);
        let cs = select(0.0, 1.0, (c_pk & (1u << 15u)) != 0u);
        let ch = select(0.0, 1.0, hover_id > 0u && (c_pk & 0x7fffu) == hover_id);
        var es = 0.0;
        var eh = 0.0;
        for (var i = 0; i < 12; i++) {
            let a = f32(i) * 0.5235988;
            let o = vec2<f32>(cos(a), sin(a)) * u.flags.x * texel;
            let t_pk = item_at_gl(uv_gl + o);
            if (has_sel) {
                let ts = select(0.0, 1.0, (t_pk & (1u << 15u)) != 0u);
                es += abs(ts - cs);
            }
            if (hover_id > 0u) {
                let th = select(0.0, 1.0, (t_pk & 0x7fffu) == hover_id);
                eh += abs(th - ch);
            }
        }
        if (hover_id > 0u) {
            let kh = select(1.0, 0.6, ch > 0.5);
            col = mix(col, u.hover_col.rgb, clamp(eh * 0.25, 0.0, 1.0) * kh * 0.55);
        }
        if (has_sel) {
            let ks = select(1.0, 0.6, cs > 0.5);
            col = mix(col, u.outline.rgb, clamp(es * 0.25, 0.0, 1.0) * ks);
        }
    }

    // 7. IGN 8-bit dither (matches post_composite.wgsl)
    col += (ign(frag.xy) - 0.5) / 255.0;
    return ResolveOut(vec4<f32>(col, 1.0), hist_out, cur_item_c);
}
