// Single-sample direct visibility-buffer shading + inline backdrop + inline 4-tap bilateral AO/GI.
// Eliminates: 4x MSAA, shade_edges (cs_cover4/cs_x_shade), separate upsample_fast pass, and backdrop texture read!
// Storage buffers: 6 (compact_idx, verts, block_part, parts, looks, vcol) <= Apple7 limit of 8.

const PI: f32 = 3.14159265;
const NO_VCOL: u32 = 0xffffffffu;

struct ShadeGlobal {
    vp_jit: mat4x4<f32>,         // GL_TO_WGPU_Z @ VP_jittered (un-negated Y)
    view: mat4x4<f32>,           // view matrix V
    campos_ao: vec4<f32>,        // xyz = u_campos, w = u_ao_on
    viewdir_od: vec4<f32>,       // xyz = u_viewdir, w = u_ao_direct
    env_p: vec4<f32>,            // x = u_env_diffuse, y = u_env_spec, z = u_bounce, w = u_spec_layers
    dims: vec4<f32>,             // rw, rh, ortho (0/1), detail_any (0/1)
    ldir0: vec4<f32>,            // xyz = dir, w = size
    ldir1: vec4<f32>,
    ldir2: vec4<f32>,
    lrad0: vec4<f32>,            // xyz = rad
    lrad1: vec4<f32>,
    lrad2: vec4<f32>,
    sh: array<vec4<f32>, 9>,     // SH9 irradiance coefficients
    bg_bottom: vec4<f32>,        // xyz = bottom linear * 2^-exp
    bg_top: vec4<f32>,           // xyz = top linear * 2^-exp
    bg_spot: vec4<f32>,          // xyz = spot linear * 2^-exp, w = spot_strength
    nf: vec4<f32>,               // x = near, y = far (fs_shade_ms depth merge)
};

struct PartState {
    model: mat4x4<f32>,
    nmat0: vec4<f32>,            // xyz = nmat col 0, w = scale
    nmat1: vec4<f32>,            // xyz = nmat col 1, w = bitcast(vcol_base)
    nmat2: vec4<f32>,            // xyz = nmat col 2, w = bitcast(part_vbase)
    mdata: vec4<u32>,             // x = item_idx, y = look_idx, z = flags (1=vis, 2=mirrored, 4=selected, 8=noclip)
};

// Compact 80-byte per-look record (5 x vec4 instead of 25+ scattered scalar reads from 624B ShadeU).
struct FastLook {
    base_rough: vec4<f32>,       // xyz = u_base (or u_stripe_a when stripe==2), w = clamp(u_rough, 0.04, 1.0)
    emis_metal: vec4<f32>,       // xyz = u_emis, w = u_metal
    params: vec4<f32>,           // x = u_f0, y = u_wrap, z = u_highlight, w = bitcast(flags)
                                 // flags: bit0=batched, bit1=use_vcol, bit2=detail_on, bit3=flip
    detail: vec4<f32>,           // mottle, scale, density, fiber
    hcol: vec4<f32>,             // xyz = u_highlight_col
};

@group(0) @binding(0) var<uniform> sg: ShadeGlobal;
@group(0) @binding(1) var<storage, read> compact_idx: array<u32>;
@group(0) @binding(2) var<storage, read> verts: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> block_part: array<u32>;
@group(0) @binding(4) var<storage, read> parts: array<PartState>;
@group(0) @binding(5) var<storage, read> looks: array<FastLook>;
@group(0) @binding(6) var<storage, read> vcol: array<u32>;

@group(1) @binding(0) var vis_id: texture_2d<u32>;
@group(1) @binding(1) var t_items: texture_2d<f32>;
@group(1) @binding(2) var t_ao_lo: texture_2d<f32>;
@group(1) @binding(3) var t_nd_lo: texture_2d<u32>;
@group(1) @binding(4) var t_spec: texture_2d_array<f32>;
@group(1) @binding(5) var samp_env: sampler;
@group(1) @binding(6) var vis_depth: texture_depth_2d;   // fs_shade_ms only (multisampled in the MSAA mode)

@vertex
fn vs_fsq(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

fn part_of_vertex(v: u32) -> u32 {
    let b = v >> 6u;
    let w = block_part[b >> 1u];
    return (w >> ((b & 1u) << 4u)) & 0xffffu;
}

fn sign_nz(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(select(-1.0, 1.0, v.x >= 0.0), select(-1.0, 1.0, v.y >= 0.0));
}

fn oct_decode(p: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) {
        let q = (vec2<f32>(1.0) - abs(vec2<f32>(n.y, n.x))) * sign_nz(n.xy);
        n.x = q.x;
        n.y = q.y;
    }
    return n * inverseSqrt(max(dot(n, n), 1e-30));
}

fn backdrop_at(uv: vec2<f32>) -> vec3<f32> {
    let wall = mix(sg.bg_bottom.xyz, sg.bg_top.xyz, clamp(uv.y, 0.0, 1.0));
    if (sg.bg_spot.w <= 0.0) { return wall; }
    let pool = (uv - vec2<f32>(0.5)) / vec2<f32>(0.49);
    let light = clamp((1.0 - length(pool)) * sg.bg_spot.w, 0.0, 1.0);
    return mix(wall, sg.bg_spot.xyz, light);
}

// Exact tissue_color value noise (matches shading.wgsl).
fn hash13_quad(ix: vec4<f32>, iy: vec4<f32>, iz: f32) -> vec4<f32> {
    var px = fract(ix * 0.1031);
    var py = fract(iy * 0.1031);
    var pz = vec4<f32>(fract(iz * 0.1031));
    let d = px * (pz + 31.32) + py * (py + 31.32) + pz * (px + 31.32);
    px += d;
    py += d;
    pz += d;
    return fract((px + py) * pz);
}

fn vnoise(p: vec3<f32>) -> f32 {
    let i = floor(p);
    var f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    let ix = vec4<f32>(i.x, i.x + 1.0, i.x, i.x + 1.0);
    let iy = vec4<f32>(i.y, i.y, i.y + 1.0, i.y + 1.0);
    let q = mix(hash13_quad(ix, iy, i.z), hash13_quad(ix, iy, i.z + 1.0), f.z);
    return mix(mix(q.x, q.y, f.x), mix(q.z, q.w, f.x), f.y);
}

fn fbm3_2(p_in: vec3<f32>) -> f32 {
    let s = 0.5 * vnoise(p_in) + 0.25 * vnoise(p_in * 2.03 + vec3<f32>(11.7, 3.1, 7.9));
    return s * (1.0 / 0.75);
}

fn tissue_color(base: vec3<f32>, p: vec3<f32>, det: vec4<f32>) -> vec3<f32> {
    let mottle = det.x;
    let scale = det.y;
    let fiber = i32(det.w + 0.5);
    if (mottle == 0.0 && fiber <= 0) { return base; }
    var c = base;
    let n = fbm3_2(p * max(scale * 0.22, 3.0));
    if (mottle != 0.0) {
        let broad = vnoise(p * 7.0 + 3.1);
        c = base * (1.0 + mottle * ((n - 0.5) * 1.9 + (broad - 0.5) * 1.5));
    }
    if (fiber > 0) {
        var along: f32;
        if (fiber == 1) { along = p.x; }
        else if (fiber == 2) { along = p.y; }
        else if (fiber == 3) { along = p.z; }
        else { along = atan2(p.z, p.y) * length(p.yz); }
        let stripes = sin(along * scale * 5.0 + n * 4.0);
        c *= 1.0 - 0.07 * smoothstep(0.2, 1.0, stripes);
    }
    return max(c, vec3<f32>(0.0));
}

// Inline 4-tap joint-bilateral upsample of half-res AO/GI (replaces full-res upsample_fast pass!).
fn up_tap(ij: vec2<i32>, bw: f32, nv: vec3<f32>, d: f32, inv_dz: f32,
          sum: ptr<function, vec4<f32>>, wsum: ptr<function, f32>) {
    let pk = textureLoad(t_nd_lo, ij, 0).xy;
    var w = 0.0;
    if (pk.y != 0u) {
        let sd = bitcast<f32>(pk.y & 0xfffffffcu);
        let t = abs(sd - d) * inv_dz;
        if (t < 8.0) {
            let sn = oct_decode(unpack2x16snorm(pk.x));
            let nd = max(dot(sn, nv), 0.0);
            let nd2 = nd * nd;
            let nd4 = nd2 * nd2;
            w = (1.0 / (1.0 + t * (1.0 + 0.5 * t))) * (nd4 * nd4);
        }
    }
    let ww = bw * (w + 1e-12);
    *sum += textureLoad(t_ao_lo, ij, 0) * ww;
    *wsum += ww;
}

fn sample_ao_gi(px: vec2<i32>, nv: vec3<f32>, d: f32) -> vec4<f32> {
    let lo_max = vec2<i32>(textureDimensions(t_ao_lo)) - 1;
    let i0 = ((px + 1) >> vec2<u32>(1u)) - 1;
    let i1 = min(i0 + vec2<i32>(1, 1), lo_max);
    let i0c = max(i0, vec2<i32>(0));
    let fx = 0.75 - 0.5 * f32(px.x & 1);
    let fy = 0.75 - 0.5 * f32(px.y & 1);
    let ox = 1.0 - fx;
    let oy = 1.0 - fy;
    let inv_dz = 1.0 / (0.02 * d + 1e-4);
    var sum = vec4<f32>(0.0);
    var wsum = 0.0;
    up_tap(vec2<i32>(i0c.x, i0c.y), ox * oy, nv, d, inv_dz, &sum, &wsum);
    up_tap(vec2<i32>(i1.x,  i0c.y), fx * oy, nv, d, inv_dz, &sum, &wsum);
    up_tap(vec2<i32>(i0c.x, i1.y),  ox * fy, nv, d, inv_dz, &sum, &wsum);
    up_tap(vec2<i32>(i1.x,  i1.y),  fx * fy, nv, d, inv_dz, &sum, &wsum);
    return sum / wsum;
}

fn sh_irradiance(n: vec3<f32>) -> vec3<f32> {
    return max(sg.sh[0].xyz
        + sg.sh[1].xyz * n.y + sg.sh[2].xyz * n.z + sg.sh[3].xyz * n.x
        + sg.sh[4].xyz * (n.x * n.y) + sg.sh[5].xyz * (n.y * n.z) + sg.sh[6].xyz * (3.0 * n.z * n.z - 1.0)
        + sg.sh[7].xyz * (n.x * n.z) + sg.sh[8].xyz * (n.x * n.x - n.y * n.y), vec3<f32>(0.0));
}

fn fast_acos(x: f32) -> f32 {
    let ax = abs(x);
    let r = (((-0.0187293 * ax + 0.0742610) * ax - 0.2121144) * ax + 1.5707288) * sqrt(max(1.0 - ax, 0.0));
    return select(r, PI - r, x < 0.0);
}

fn fast_atan2(y: f32, x: f32) -> f32 {
    let ax = abs(x);
    let ay = abs(y);
    let t = min(ax, ay) / max(max(ax, ay), 1e-12);
    let t2 = t * t;
    var r = t * (0.9992150 + t2 * (-0.3211819 + t2 * (0.1462766 - 0.0389929 * t2)));
    r = select(r, 1.57079633 - r, ay > ax);
    r = select(r, PI - r, x < 0.0);
    return select(r, -r, y < 0.0);
}

fn env_spec(r_cam: vec3<f32>, rough: f32) -> vec3<f32> {
    let max_l = sg.env_p.w - 1.0;
    let l = clamp(rough, 0.0, 1.0) * max_l;
    let l0 = floor(l);
    let fl = l - l0;
    let uv = vec2<f32>(0.5 + fast_atan2(r_cam.x, -r_cam.z) * (1.0 / (2.0 * PI)),
                       fast_acos(clamp(r_cam.y, -1.0, 1.0)) * (1.0 / PI));
    let a = textureSampleLevel(t_spec, samp_env, uv, i32(l0), 0.0).rgb;
    if (fl < 1e-4 || l0 >= max_l) { return a; }
    let b = textureSampleLevel(t_spec, samp_env, uv, i32(min(l0 + 1.0, max_l)), 0.0).rgb;
    return mix(a, b, fl);
}

fn env_brdf(r: f32, NoV: f32) -> vec2<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let rr = r * c0 + c1;
    let a004 = min(rr.x * rr.x, exp2(-9.28 * NoV)) * rr.x + rr.y;
    return vec2<f32>(-1.04, 1.04) * a004 + rr.zw;
}

fn multibounce(ao: f32, albedo: vec3<f32>) -> vec3<f32> {
    let a = 2.0404 * albedo - 0.3324;
    let b = -4.7951 * albedo + 0.6417;
    let c = 2.7552 * albedo + 0.6903;
    return max(vec3<f32>(ao), ((ao * a + b) * ao + c) * ao);
}

fn F_schlick(f0: vec3<f32>, VoH: f32) -> vec3<f32> {
    let f1 = 1.0 - VoH;
    let f2 = f1 * f1;
    return f0 + (1.0 - f0) * (f2 * f2 * f1);
}

fn light_contrib(L: vec3<f32>, E: vec3<f32>, size: f32, f0: vec3<f32>, N: vec3<f32>, V: vec3<f32>, NoV: f32,
                 albedo_inv_pi: vec3<f32>, tint: vec3<f32>, wrap: f32, inv_wrap: f32, a: f32, a2: f32) -> vec3<f32> {
    let NoL = dot(N, L);
    let wr = (NoL + wrap) * inv_wrap;
    if (wr <= 0.0) { return vec3<f32>(0.0); }
    let lam = max(NoL, 0.0);
    let diff = albedo_inv_pi * (lam + (wr - lam) * tint);
    var spec = vec3<f32>(0.0);
    if (lam > 0.0) {
        let H = normalize(L + V);
        let NoH = max(dot(N, H), 0.0);
        let VoH = max(dot(V, H), 0.0);
        let aw = min(a + size * 0.5, 1.0);
        let aw2 = aw * aw;
        let d = NoH * NoH * (aw2 - 1.0) + 1.0;
        let D_norm = a2 / (PI * d * d);
        let vis = 0.5 / max(mix(2.0 * lam * NoV, lam + NoV, a), 1e-5);
        spec = (D_norm * vis * lam) * F_schlick(f0, VoH);
    }
    return (diff + spec) * E;
}

struct ShadeOut {
    @location(0) hdr: vec4<f32>,
    @location(1) item_packed: u32,       // 0 = background; else (item + 1) | (selected << 16u)
};

// Shades the visible triangle `raw` (vis id >= 64) at the fragment centre `frag` (pixel units), like the classic
// resolve's shade_tri: a triangle that does not cover the centre is extrapolated there.
fn shade_prim(raw: u32, frag: vec2<f32>) -> ShadeOut {
    let px = vec2<i32>(frag);
    let uv = frag / sg.dims.xy;
    let prim = (raw & 0xffffffu) - 64u;
    let i0 = compact_idx[prim * 3u + 0u];
    let i1 = compact_idx[prim * 3u + 1u];
    let i2 = compact_idx[prim * 3u + 2u];
    let part = part_of_vertex(i0);
    let ps = parts[part];

    let r0 = verts[i0];
    let r1 = verts[i1];
    let r2 = verts[i2];
    let p0 = vec3<f32>(bitcast<f32>(r0.x), bitcast<f32>(r0.y), bitcast<f32>(r0.z));
    let p1 = vec3<f32>(bitcast<f32>(r1.x), bitcast<f32>(r1.y), bitcast<f32>(r1.z));
    let p2 = vec3<f32>(bitcast<f32>(r2.x), bitcast<f32>(r2.y), bitcast<f32>(r2.z));

    let w0 = (ps.model * vec4<f32>(p0, 1.0)).xyz;
    let w1 = (ps.model * vec4<f32>(p1, 1.0)).xyz;
    let w2 = (ps.model * vec4<f32>(p2, 1.0)).xyz;

    let cl0 = sg.vp_jit * vec4<f32>(w0, 1.0);
    let cl1 = sg.vp_jit * vec4<f32>(w1, 1.0);
    let cl2 = sg.vp_jit * vec4<f32>(w2, 1.0);

    let m0 = vec3<f32>(cl0.x, cl0.y, cl0.w);
    let m1 = vec3<f32>(cl1.x, cl1.y, cl1.w);
    let m2 = vec3<f32>(cl2.x, cl2.y, cl2.w);
    let a0 = cross(m1, m2);
    let a1 = cross(m2, m0);
    let a2 = cross(m0, m1);
    let det = dot(m0, a0);
    if (abs(det) < 1e-30) {
        return ShadeOut(vec4<f32>(backdrop_at(uv), 1.0), 0u);
    }

    let ndc = uv * 2.0 - 1.0;
    let rr = vec3<f32>(ndc.x, ndc.y, 1.0);
    let u_b = vec3<f32>(dot(rr, a0), dot(rr, a1), dot(rr, a2));
    let b = u_b / (u_b.x + u_b.y + u_b.z);

    let wpos = b.x * w0 + b.y * w1 + b.z * w2;
    let on0 = oct_decode(unpack2x16snorm(r0.w));
    let on1 = oct_decode(unpack2x16snorm(r1.w));
    let on2 = oct_decode(unpack2x16snorm(r2.w));
    let nmat = mat3x3<f32>(ps.nmat0.xyz, ps.nmat1.xyz, ps.nmat2.xyz);
    var N = normalize(nmat * (b.x * on0 + b.y * on1 + b.z * on2));

    let lk = looks[ps.mdata.y];
    let lflags = bitcast<u32>(lk.params.w);
    let flipped = (lflags & 8u) != 0u;
    let V = select(normalize(sg.campos_ao.xyz - wpos), sg.viewdir_od.xyz, sg.dims.z > 0.5);
    // A back face by winding flips N like the classic path, unless the vertex normals face the viewer: that is a
    // simplified LOD triangle folded over, and the vertex normals still describe the surface (no dark speck).
    if ((det > 0.0) == flipped && dot(N, V) < 0.0) { N = -N; }

    let item = i32(ps.mdata.x);
    let batched = (lflags & 1u) != 0u;
    var base = lk.base_rough.xyz;
    var flat_on = false;
    if (batched) {
        let f = textureLoad(t_items, vec2<i32>(item, 1), 0);
        if (f.w > 0.5) { base = f.rgb; flat_on = true; }
    }
    if (!flat_on && (lflags & 2u) != 0u) {
        let cbase = bitcast<u32>(ps.nmat1.w);
        if (cbase != NO_VCOL) {
            let vbase = bitcast<u32>(ps.nmat2.w);
            let vc0 = unpack4x8unorm(vcol[cbase + (i0 - vbase)]).rgb;
            let vc1 = unpack4x8unorm(vcol[cbase + (i1 - vbase)]).rgb;
            let vc2 = unpack4x8unorm(vcol[cbase + (i2 - vbase)]).rgb;
            base *= b.x * (vc0 * vc0) + b.y * (vc1 * vc1) + b.z * (vc2 * vc2);
        } else {
            let cc = unpack4x8unorm(ps.mdata.w).rgb;
            base *= cc * cc;
        }
    }
    if ((lflags & 4u) != 0u && sg.dims.w > 0.5) {
        let opos = b.x * p0 + b.y * p1 + b.z * p2;
        base = tissue_color(base, opos, lk.detail);
    }

    let metal = lk.emis_metal.w;
    let rough = lk.base_rough.w;
    let albedo = base * (1.0 - metal);
    let f0 = mix(vec3<f32>(lk.params.x), base, metal);

    let NoV = max(dot(N, V), 1e-4);
    let vm = mat3x3<f32>(sg.view[0].xyz, sg.view[1].xyz, sg.view[2].xyz);
    let Nc = vm * N;

    var ao = 1.0;
    var gi = vec3<f32>(0.0);
    if (sg.campos_ao.w > 0.5) {
        let lin_d = -(sg.view * vec4<f32>(wpos, 1.0)).z;
        let aog = sample_ao_gi(px, normalize(Nc), max(lin_d, 1e-4));
        ao = aog.a;
        gi = aog.rgb;
    }

    let occl = mix(1.0, ao, sg.viewdir_od.w);
    let albedo_inv_pi = albedo * (1.0 / PI);
    let wrap = lk.params.y;
    let inv_wrap = 1.0 / (1.0 + wrap);
    var tint = vec3<f32>(0.0);
    if (wrap > 0.0) {
        tint = sqrt(clamp(albedo / max(max(albedo.r, max(albedo.g, albedo.b)), 1e-3),
                          vec3<f32>(0.0), vec3<f32>(1.0)));
    }
    let a = rough * rough;
    let aa2 = a * a;
    var direct = light_contrib(sg.ldir0.xyz, sg.lrad0.xyz, sg.ldir0.w, f0, N, V, NoV, albedo_inv_pi, tint, wrap, inv_wrap, a, aa2);
    direct += light_contrib(sg.ldir1.xyz, sg.lrad1.xyz, sg.ldir1.w, f0, N, V, NoV, albedo_inv_pi, tint, wrap, inv_wrap, a, aa2);
    direct += light_contrib(sg.ldir2.xyz, sg.lrad2.xyz, sg.ldir2.w, f0, N, V, NoV, albedo_inv_pi, tint, wrap, inv_wrap, a, aa2);
    var col = direct * occl;
    col += albedo_inv_pi * sh_irradiance(Nc) * sg.env_p.x * multibounce(ao, albedo);
    if (sg.env_p.y > 0.0) {
        let Vc = vm * V;
        let Rc = reflect(-Vc, Nc);
        let ab = env_brdf(rough, NoV);
        col += env_spec(Rc, rough) * (f0 * ab.x + ab.y) * (sg.env_p.y * ao);
    }
    col += albedo * gi * sg.env_p.z + lk.emis_metal.xyz;

    // Selection / hover highlight
    var h_amt = lk.params.z;
    var h_col = lk.hcol.xyz;
    if (batched) {
        h_amt = textureLoad(t_items, vec2<i32>(item, 0), 0).z;
        if (h_amt > 0.0) { h_col = textureLoad(t_items, vec2<i32>(item, 2), 0).rgb; }
    }
    if (h_amt > 0.0) {
        let omt = 1.0 - NoV;
        col = mix(col, col * 0.7 + h_col * (0.10 + 0.55 * omt * omt), h_amt);
    }

    let sel_bit = select(0u, 1u << 15u, (ps.mdata.z & 4u) != 0u);
    return ShadeOut(vec4<f32>(max(col, vec3<f32>(0.0)), 1.0), (ps.mdata.x + 1u) | sel_bit);
}

@fragment
fn fs_shade(@builtin(position) frag: vec4<f32>) -> ShadeOut {
    let raw = textureLoad(vis_id, vec2<i32>(frag.xy), 0).x;
    if (raw < 64u) {
        return ShadeOut(vec4<f32>(backdrop_at(frag.xy / sg.dims.xy), 1.0), 0u);
    }
    return shade_prim(raw, frag.xy);
}

// ------------------------------------------------------------------ MSAA mode (the classic renderer's sampling)
// SAMPLES visibility samples per pixel, shaded at the pixel centre with the classic resolve's merge rule (resolve.wgsl
// fs_shade): samples of one part whose depths agree within 0.3% are one surface and shade once (with the triangle that
// covers most samples); every other surface and the backdrop are weighted by their sample count.
override SAMPLES: u32 = 4u;

// The classic depth_proxy: linear depth (ortho), else f - z (f - n), inversely proportional to linear depth.
fn depth_proxy(z: f32) -> f32 {
    let n = sg.nf.x;
    let f = sg.nf.y;
    if (sg.dims.z > 0.5) { return n + z * (f - n); }
    return max(f - z * (f - n), 1e-6);
}

fn same_surface_depth(pa: f32, pb: f32) -> bool {
    return abs(pa - pb) <= 0.003 * min(pa, pb) + 1e-5;
}

fn majority_raw4(v: vec4<u32>) -> u32 {
    if (v.x == v.y || v.x == v.z || v.x == v.w) { return v.x; }
    if (v.y == v.z || v.y == v.w) { return v.y; }
    if (v.z == v.w) { return v.z; }
    return v.x;
}

@fragment
fn fs_shade_ms(@builtin(position) frag: vec4<f32>) -> ShadeOut {
    let px = vec2<i32>(frag.xy);
    var ids: array<u32, 8>;
    let r0 = textureLoad(vis_id, px, 0).x;
    ids[0] = r0;
    var one = true;
    for (var s = 1u; s < SAMPLES; s++) {
        let r = textureLoad(vis_id, px, i32(s)).x;
        ids[s] = r;
        one = one && r == r0;
    }
    if (one) {
        if (r0 < 64u) { return ShadeOut(vec4<f32>(backdrop_at(frag.xy / sg.dims.xy), 1.0), 0u); }
        return shade_prim(r0, frag.xy);
    }
    // 4x fast path (the classic one): every sample on one part at continuous depth -> one shade, no grouping loop.
    if (SAMPLES == 4u) {
        let r4 = vec4<u32>(ids[0], ids[1], ids[2], ids[3]);
        if (all(r4 >= vec4<u32>(64u)) && all((r4 >> vec4<u32>(24u)) == vec4<u32>(r0 >> 24u))) {
            let d0 = depth_proxy(textureLoad(vis_depth, px, 0));
            let d1 = depth_proxy(textureLoad(vis_depth, px, 1));
            let d2 = depth_proxy(textureLoad(vis_depth, px, 2));
            let d3 = depth_proxy(textureLoad(vis_depth, px, 3));
            if (same_surface_depth(min(min(d0, d1), min(d2, d3)), max(max(d0, d1), max(d2, d3)))) {
                return shade_prim(majority_raw4(r4), frag.xy);
            }
        }
    }
    var g_id: array<u32, 8>;      // the group's triangle (the one covering most of its samples)
    var g_part: array<u32, 8>;    // part tag (id >> 24, moonshot_vis.wgsl)
    var g_dep: array<f32, 8>;     // depth proxy at sample g_smp (-1: not loaded yet)
    var g_smp: array<u32, 8>;     // a sample of g_id
    var g_cnt: array<u32, 8>;     // samples in the group
    var g_idc: array<u32, 8>;     // samples of g_id
    var n_grp = 0u;
    var bg_cnt = 0u;
    for (var s = 0u; s < SAMPLES; s++) {
        let id = ids[s];
        if (id < 64u) {
            bg_cnt++;
            continue;
        }
        var ic = 0u;
        for (var k = 0u; k < SAMPLES; k++) { ic += select(0u, 1u, ids[k] == id); }
        let pt = id >> 24u;
        var dep = -1.0;
        var merged = false;
        for (var j = 0u; j < n_grp; j++) {
            if (g_id[j] == id) {
                g_cnt[j]++;
                merged = true;
                break;
            }
            if (g_part[j] == pt) {
                // Lazy depth fetch (classic): only when two triangles of one part share the pixel.
                if (g_dep[j] < 0.0) { g_dep[j] = depth_proxy(textureLoad(vis_depth, px, i32(g_smp[j]))); }
                if (dep < 0.0) { dep = depth_proxy(textureLoad(vis_depth, px, i32(s))); }
                if (same_surface_depth(g_dep[j], dep)) {
                    g_cnt[j]++;
                    if (ic > g_idc[j]) {
                        g_id[j] = id;
                        g_idc[j] = ic;
                        g_dep[j] = dep;
                        g_smp[j] = s;
                    }
                    merged = true;
                    break;
                }
            }
        }
        if (!merged) {
            g_id[n_grp] = id;
            g_part[n_grp] = pt;
            g_dep[n_grp] = dep;
            g_smp[n_grp] = s;
            g_cnt[n_grp] = 1u;
            g_idc[n_grp] = ic;
            n_grp++;
        }
    }
    if (n_grp == 1u && bg_cnt == 0u) {
        return shade_prim(g_id[0], frag.xy);
    }
    var acc = vec3<f32>(0.0);
    var item = 0u;
    var best = bg_cnt;
    if (bg_cnt != 0u) {
        acc = backdrop_at(frag.xy / sg.dims.xy) * f32(bg_cnt);
    }
    for (var j = 0u; j < n_grp; j++) {
        let o = shade_prim(g_id[j], frag.xy);
        acc += o.hdr.rgb * f32(g_cnt[j]);
        if (g_cnt[j] > best) {
            best = g_cnt[j];
            item = o.item_packed;
        }
    }
    return ShadeOut(vec4<f32>(acc / f32(SAMPLES), 1.0), item);
}

// ------------------------------------------------------------------ 4x MSAA split coverage shading (matches resolve_coverage4.wgsl)
// Classifies 4x MSAA pixels in compute (cs_cover4), shades extra surface groups densely in compute (cs_x_shade, zero
// SIMD wave divergence), and runs at most one shade_prim per pixel in fs_cover4 (no stack arrays, maximal occupancy).
const MIXED4: u32 = 0x80000000u;
const X_NONE: u32 = 0xffffffffu;
const X_W: u32 = 4096u;
const X_R: u32 = 16u;
const X_WG: u32 = 32u;

@group(2) @binding(0) var<storage, read_write> xcnt: array<atomic<u32>>;
@group(2) @binding(1) var<storage, read_write> xargs: array<u32>;
@group(2) @binding(2) var ent_w: texture_storage_2d<rg32uint, write>;
@group(2) @binding(3) var xidx_w: texture_storage_2d<r32uint, write>;
@group(2) @binding(4) var ent_r: texture_2d<u32>;
@group(2) @binding(5) var res_w: texture_storage_2d<rgba16float, write>;
@group(2) @binding(6) var xidx_r: texture_2d<u32>;
@group(2) @binding(7) var res_r: texture_2d<f32>;
@group(2) @binding(8) var cnt_w: texture_storage_2d<r32uint, write>;
@group(2) @binding(9) var cnt_r: texture_2d<u32>;

fn x_texel(i: u32) -> vec2<i32> {
    return vec2<i32>(i32(i % X_W), i32(i / X_W));
}

var<workgroup> x_wg_n: atomic<u32>;
var<workgroup> x_wg_base: u32;
var<workgroup> x_wg_max: atomic<u32>;

@compute @workgroup_size(8, 8, 1)
fn cs_cover4(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) li: u32,
             @builtin(workgroup_id) wg: vec3<u32>) {
    if (li == 0u) { atomicStore(&x_wg_n, 0u); }
    workgroupBarrier();
    let px = vec2<i32>(g.xy);
    let inside = g.x < u32(sg.dims.x) && g.y < u32(sg.dims.y);
    var extras = vec3<u32>(0u);
    var extra_w = vec3<u32>(0u);
    var k = 0u;
    var offset = 0u;
    var code = 0u;
    if (inside) {
        let r0 = textureLoad(vis_id, px, 0).x;
        let r1 = textureLoad(vis_id, px, 1).x;
        let r2 = textureLoad(vis_id, px, 2).x;
        let r3 = textureLoad(vis_id, px, 3).x;
        let r4 = vec4<u32>(r0, r1, r2, r3);
        if (all(r4 == vec4<u32>(r0))) {
            code = select(0u, r0 & 0x00ffffffu, r0 >= 64u);
        } else {
            var merged_all = false;
            if (all(r4 >= vec4<u32>(64u)) && all((r4 >> vec4<u32>(24u)) == vec4<u32>(r0 >> 24u))) {
                let d0 = depth_proxy(textureLoad(vis_depth, px, 0));
                let d1 = depth_proxy(textureLoad(vis_depth, px, 1));
                let d2 = depth_proxy(textureLoad(vis_depth, px, 2));
                let d3 = depth_proxy(textureLoad(vis_depth, px, 3));
                if (same_surface_depth(min(min(d0, d1), min(d2, d3)), max(max(d0, d1), max(d2, d3)))) {
                    code = majority_raw4(r4) & 0x00ffffffu;
                    merged_all = true;
                }
            }
            if (!merged_all) {
                var bg_cnt = 0u;
                var n_grp = 0u;
                var g_id = vec4<u32>(0u);
                var g_part = vec4<u32>(0u);
                var g_smp = vec4<u32>(0u);
                var g_cnt = vec4<u32>(0u);
                var g_idc = vec4<u32>(0u);
                var g_dep = vec4<f32>(-1.0);
                for (var s = 0u; s < 4u; s++) {
                    let id = r4[s];
                    if (id < 64u) {
                        bg_cnt++;
                        continue;
                    }
                    let eq = r4 == vec4<u32>(id);
                    let ic = u32(eq.x) + u32(eq.y) + u32(eq.z) + u32(eq.w);
                    let pt = id >> 24u;
                    var dep = -1.0;
                    var merged = false;
                    for (var j = 0u; j < n_grp; j++) {
                        if (g_id[j] == id) {
                            g_cnt[j] += 1u;
                            merged = true;
                            break;
                        }
                        if (g_part[j] == pt) {
                            if (g_dep[j] < 0.0) { g_dep[j] = depth_proxy(textureLoad(vis_depth, px, i32(g_smp[j]))); }
                            if (dep < 0.0) { dep = depth_proxy(textureLoad(vis_depth, px, i32(s))); }
                            if (same_surface_depth(g_dep[j], dep)) {
                                g_cnt[j] += 1u;
                                if (ic > g_idc[j]) {
                                    g_id[j] = id;
                                    g_idc[j] = ic;
                                    g_dep[j] = dep;
                                    g_smp[j] = s;
                                }
                                merged = true;
                                break;
                            }
                        }
                    }
                    if (!merged) {
                        g_id[n_grp] = id;
                        g_part[n_grp] = pt;
                        g_dep[n_grp] = dep;
                        g_smp[n_grp] = s;
                        g_cnt[n_grp] = 1u;
                        g_idc[n_grp] = ic;
                        n_grp++;
                    }
                }
                if (n_grp == 0u) {
                    code = 0u;
                } else if (n_grp == 1u && bg_cnt == 0u) {
                    code = g_id[0] & 0x00ffffffu;
                } else {
                    var best_g = 0u;
                    for (var j = 1u; j < n_grp; j++) {
                        if (g_cnt[j] > g_cnt[best_g]) { best_g = j; }
                    }
                    let p_samp = g_smp[best_g];
                    let p_cnt = g_cnt[best_g];
                    for (var j = 0u; j < n_grp; j++) {
                        if (j != best_g) {
                            extras[k] = g_id[j];
                            extra_w[k] = g_cnt[j];
                            k++;
                        }
                    }
                    code = MIXED4 | (k << 29u) | (bg_cnt << 27u) | (p_samp << 25u) | ((p_cnt - 1u) << 23u);
                    if (k != 0u) { offset = atomicAdd(&x_wg_n, k); }
                }
            }
        }
    }
    workgroupBarrier();
    let region = (wg.x + wg.y * 7u) % X_R;
    if (li == 0u) {
        let total = atomicLoad(&x_wg_n);
        if (total != 0u) { x_wg_base = atomicAdd(&xcnt[region], total); }
    }
    workgroupBarrier();
    if (!inside) { return; }
    if (k != 0u) {
        let capacity = bitcast<u32>(sg.nf.z);
        let start = x_wg_base + offset;
        if (start + k > capacity) {
            code = X_NONE;
            for (var j = start; j < capacity; j++) {
                textureStore(ent_w, x_texel(region * capacity + j), vec4<u32>(0u));
            }
        } else {
            let base = region * capacity + start;
            for (var j = 0u; j < k; j++) {
                textureStore(ent_w, x_texel(base + j),
                             vec4<u32>(g.x | (g.y << 14u) | (extra_w[j] << 28u), extras[j], 0u, 0u));
            }
            code = code | base;
        }
    }
    textureStore(xidx_w, px, vec4<u32>(code, 0u, 0u, 0u));
}

@compute @workgroup_size(16, 1, 1)
fn cs_x_args(@builtin(local_invocation_index) li: u32) {
    if (li == 0u) { atomicStore(&x_wg_max, 0u); }
    workgroupBarrier();
    let capacity = bitcast<u32>(sg.nf.z);
    let n = min(atomicLoad(&xcnt[li]), capacity);
    textureStore(cnt_w, vec2<i32>(i32(li), 0), vec4<u32>(n, 0u, 0u, 0u));
    atomicMax(&x_wg_max, n);
    workgroupBarrier();
    if (li == 0u) {
        xargs[0] = (atomicLoad(&x_wg_max) + X_WG - 1u) / X_WG;
        xargs[1] = X_R;
        xargs[2] = 1u;
    }
}

@compute @workgroup_size(X_WG, 1, 1)
fn cs_x_shade(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let region = wg.y;
    let j = wg.x * X_WG + li;
    if (j >= textureLoad(cnt_r, vec2<i32>(i32(region), 0), 0).x) { return; }
    let capacity = bitcast<u32>(sg.nf.z);
    let i = region * capacity + j;
    let e = textureLoad(ent_r, x_texel(i), 0).xy;
    if (e.y == 0u) { return; }
    let w_bits = e.x >> 28u;
    let px = vec2<i32>(i32(e.x & 0x3fffu), i32((e.x >> 14u) & 0x3fffu));
    let o = shade_prim(e.y, vec2<f32>(px) + vec2<f32>(0.5));
    textureStore(res_w, x_texel(i), vec4<f32>(o.hdr.rgb * f32(w_bits), 1.0));
}

@fragment
fn fs_cover4(@builtin(position) frag: vec4<f32>) -> ShadeOut {
    let px = vec2<i32>(frag.xy);
    let code = textureLoad(xidx_r, px, 0).x;
    if (code == 0u) {
        return ShadeOut(vec4<f32>(backdrop_at(frag.xy / sg.dims.xy), 1.0), 0u);
    }
    if (code < MIXED4) {
        return shade_prim(code, frag.xy);
    }
    if (code != X_NONE) {
        let k = (code >> 29u) & 3u;
        let bg_cnt = (code >> 27u) & 3u;
        let p_samp = (code >> 25u) & 3u;
        let p_cnt = ((code >> 23u) & 3u) + 1u;
        let base = code & 0x7fffffu;
        let pid = textureLoad(vis_id, px, i32(p_samp)).x;
        let o = shade_prim(pid, frag.xy);
        var acc = o.hdr.rgb * f32(p_cnt);
        if (bg_cnt != 0u) {
            acc += backdrop_at(frag.xy / sg.dims.xy) * f32(bg_cnt);
        }
        for (var j = 0u; j < k; j++) {
            acc += textureLoad(res_r, x_texel(base + j), 0).rgb;
        }
        return ShadeOut(vec4<f32>(acc * 0.25, 1.0), select(0u, o.item_packed, p_cnt > bg_cnt));
    }
    // Rare region overflow fallback (exact 4-sample resolve, no stack arrays).
    let r4 = vec4<u32>(
        textureLoad(vis_id, px, 0).x, textureLoad(vis_id, px, 1).x,
        textureLoad(vis_id, px, 2).x, textureLoad(vis_id, px, 3).x,
    );
    var acc = vec3<f32>(0.0);
    var item = 0u;
    var best = 0u;
    for (var s = 0u; s < 4u; s++) {
        let id = r4[s];
        if (id < 64u) {
            acc += backdrop_at(frag.xy / sg.dims.xy);
        } else {
            let o = shade_prim(id, frag.xy);
            acc += o.hdr.rgb;
            let eq = r4 == vec4<u32>(id);
            let cnt = u32(eq.x) + u32(eq.y) + u32(eq.z) + u32(eq.w);
            if (cnt > best) { best = cnt; item = o.item_packed; }
        }
    }
    return ShadeOut(vec4<f32>(acc * 0.25, 1.0), item);
}
