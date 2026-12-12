// Shared structs, octahedral normal decode, clipping, and shading for the wgpu whole-body atlas.
// Matches app/shaders.py equations 1:1.

struct AtlasFrame {
    viewproj: mat4x4<f32>,
    inv_viewproj: mat4x4<f32>,
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    view3_r0: vec4<f32>,          // rows of view[:3, :3]
    view3_r1: vec4<f32>,
    view3_r2: vec4<f32>,
    eye_ghost: vec4<f32>,         // xyz = eye, w = ghost_alpha
    light_key_crow: vec4<f32>,    // xyz = light_key, w = color_row (0 or 1)
    light_fill_pass: vec4<f32>,   // xyz = light_fill, w = pass (0 opaque, 1 trans, 2 mask, 3 slice)
    sel_lin_ao: vec4<f32>,        // xyz = sel_color (linear), w = ao_strength
    hover_lin_rad: vec4<f32>,     // xyz = hover_color (linear), w = ao_radius
    clip0: vec4<f32>,
    clip1: vec4<f32>,
    clip2: vec4<f32>,
    clip_info: vec4<i32>,         // xyz = clip_on, w = clip_mode
    bg_top_spot: vec4<f32>,       // xyz = bg_top, w = bg_spot_strength
    bg_bot_ao: vec4<f32>,         // xyz = bg_bottom, w = ao_on (0/1)
    bg_spot_fxaa: vec4<f32>,      // xyz = bg_spot, w = fxaa_on (0/1)
    sel_disp_hid: vec4<f32>,      // xyz = sel_color (srgb), w = hover_id_plus_one
    hover_disp_hsel: vec4<f32>,   // xyz = hover_color (srgb), w = has_selection (0/1)
    screen: vec4<f32>,            // x = w, y = h, z = 1/w, w = 1/h
    body_rect: vec4<f32>,         // x0, y0, x1, y1 in top-left pixel coords
    cap_info: vec4<i32>,          // x = cap_owner+1, y = cap_mat+1, z = slice_only, w = flags
    slice_ndc_plane: vec4<f32>,
};

struct StructState {
    st0: vec4<f32>,               // rgb = override color (linear), a = flags
    st1: vec4<f32>,               // r = opacity
};

struct MatRec {
    color_alpha: vec4<f32>,       // linear rgb, alpha (color_mode 0)
    distinct_alpha: vec4<f32>,    // linear rgb, alpha (color_mode 1)
    surface: vec4<f32>,           // spec, gloss, rim, 0
};

fn decode_oct_nrm(packed: u32) -> vec3<f32> {
    let e = unpack2x16snorm(packed);
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        let sx = select(-1.0, 1.0, v.x >= 0.0);
        let sy = select(-1.0, 1.0, v.y >= 0.0);
        v = vec3<f32>((1.0 - abs(e.y)) * sx, (1.0 - abs(e.x)) * sy, v.z);
    }
    return normalize(v);
}

fn to_display(x_in: vec3<f32>) -> vec3<f32> {
    var x = x_in * 1.15;
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    x = clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
    return pow(x, vec3<f32>(1.0 / 2.2));
}

fn encode_hdr10(c: vec3<f32>) -> vec3<f32> {
    let x = max(c, vec3<f32>(0.0));
    return sqrt(x / (vec3<f32>(1.0) + x));
}

fn decode_hdr10(e: vec3<f32>) -> vec3<f32> {
    let u = e * e;
    return u / max(vec3<f32>(1.0) - u, vec3<f32>(1e-4));
}

fn is_clipped(p: vec3<f32>, f: AtlasFrame) -> bool {
    let p4 = vec4<f32>(p, 1.0);
    let a = f.clip_info.x == 1 && dot(p4, f.clip0) < 0.0;
    let b = f.clip_info.y == 1 && dot(p4, f.clip1) < 0.0;
    let c = f.clip_info.z == 1 && dot(p4, f.clip2) < 0.0;
    if (f.clip_info.w == 1) {
        let n = f.clip_info.x + f.clip_info.y + f.clip_info.z;
        if (n == 0) { return false; }
        return (f.clip_info.x == 0 || a) && (f.clip_info.y == 0 || b) && (f.clip_info.z == 0 || c);
    }
    return a || b || c;
}

fn cap_normal(V: vec3<f32>, f: AtlasFrame) -> vec3<f32> {
    var n = vec3<f32>(0.0);
    if (f.clip_info.x == 1) { n += f.clip0.xyz; }
    if (f.clip_info.y == 1) { n += f.clip1.xyz; }
    if (f.clip_info.z == 1) { n += f.clip2.xyz; }
    n = -normalize(n);
    return select(n, -n, dot(n, V) < 0.0);
}

fn shade_atlas(base: vec3<f32>, N: vec3<f32>, V: vec3<f32>, surf: vec3<f32>, f: AtlasFrame) -> vec3<f32> {
    let wrap = 0.30;
    let lkey = f.light_key_crow.xyz;
    let lfill = f.light_fill_pass.xyz;
    let d1 = max((dot(N, lkey) + wrap) / (1.0 + wrap), 0.0);
    let d2 = max((dot(N, lfill) + wrap) / (1.0 + wrap), 0.0);
    let hemi = N.y * 0.5 + 0.5;
    let ambient = mix(vec3<f32>(0.10, 0.095, 0.09), vec3<f32>(0.24, 0.25, 0.27), hemi);
    let diffuse = base * (ambient + d1 * vec3<f32>(1.00, 0.97, 0.93) * 0.95 + d2 * vec3<f32>(0.60, 0.68, 0.80) * 0.30);
    let H = normalize(lkey + V);
    let gloss = max(surf.y, 1.0);
    let spec = pow(max(dot(N, H), 0.0), gloss) * surf.x * (gloss + 8.0) / 60.0;
    let ndv = max(dot(N, V), 0.0);
    let rim = pow(1.0 - ndv, 3.0) * surf.z;
    return diffuse + vec3<f32>(spec) * 0.9 + rim * vec3<f32>(0.55, 0.60, 0.70);
}

fn decorate_atlas(lit_in: vec3<f32>, flags: i32, N: vec3<f32>, V: vec3<f32>, f: AtlasFrame) -> vec3<f32> {
    var lit = lit_in;
    let ndv = max(dot(N, V), 0.0);
    if ((flags & 4) != 0) {
        let fres = pow(1.0 - ndv, 3.0);
        let sc = f.sel_lin_ao.xyz;
        lit = mix(lit, lit * 0.85 + sc * 0.12, 0.45) + sc * fres * 0.18;
    }
    if ((flags & 8) != 0) {
        lit = lit * 1.18 + f.hover_lin_rad.xyz * 0.05;
    }
    return lit;
}

fn world_to_view_nrm(N: vec3<f32>, f: AtlasFrame) -> vec3<f32> {
    return normalize(vec3<f32>(
        dot(f.view3_r0.xyz, N),
        dot(f.view3_r1.xyz, N),
        dot(f.view3_r2.xyz, N)
    ));
}

fn background_color(uv_gl: vec2<f32>, f: AtlasFrame) -> vec3<f32> {
    let bg = mix(f.bg_bot_ao.xyz, f.bg_top_spot.xyz, uv_gl.y);
    let pool = (uv_gl - vec2<f32>(0.52, 0.50)) / vec2<f32>(0.24, 0.49);
    let light = max(0.0, 1.0 - length(pool)) * f.bg_top_spot.w;
    return mix(bg, f.bg_spot_fxaa.xyz, clamp(light, 0.0, 1.0));
}
