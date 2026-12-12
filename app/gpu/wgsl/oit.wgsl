// Weighted blended order-independent transparency of the model viewer (translucent and x-rayed "ghost" parts):
// a WGSL port of OIT_FS (app/viewer/shaders.py:759-810) with GEOM_VS's vertex math, plus the multisample resolve that
// feeds the composite pass.  Concatenated by app/gpu/oit.py after vertex.wgsl + shading.wgsl (they own VtxAttr, PartXf,
// vs_math, SurfaceIn, Surface, su, t_*, samp_*, surface(), light_contrib(), item_highlight(), ...).
//
// BIND GROUPS
//   0  (vertex + fragment)  @binding(0) uniform ofr : OitFrame      GL view-projection (z is remapped here)
//                           @binding(1) storage read odraws : array<OitDraw>   one record per draw, indexed by instance_index
//   1  shading.wgsl's group 1 (binding 0 = `su`, bound with a dynamic offset: one ShadeU record per draw)
//   2  (vertex)             the geometry page, geometry.py's streams as read-only storage buffers
//   (resolve entry points use their own layout: group 0 = the two multisampled targets)
//
// DIFFERENCES FROM OIT_FS / GEOM_VS (all deliberate)
//  1. Vertex pulling.  Attributes are read from geometry.py's compact page: position f32x3, octahedral normal
//     (unpack2x16snorm, geometry.oct_decode), and the five variable streams (dpos, dnrm, fib, col, uv) through the
//     part's stream base, or the part's constant tail where the stream is constant.  in_item is the draw's item.
//     The procedural animation streams come from the page's 'anim' stream and the renderer's per-item table (oanim).
//  2. Derivatives.  GLSL takes the texture LOD and fwidth(v_fib) implicitly; here uv uses the COARSE quad difference and
//     the fibre coordinate the FINE one (what GL does on NVIDIA, measured in shade_parity.py), all computed at the top of
//     the entry point in uniform control flow.  OIT_FS discards clipped fragments before surface() (undefined
//     derivatives next to a cut, the same latent bug as MAIN_FS); here every lane has defined derivatives and the
//     discard is last.
//  3. Clip space.  The clip position is ofr.vp * vec4(world, 1) with the same pre-remapped matrix and expression as visbuf.wgsl (vs_math's own
//     clip is not used), so ghost and opaque depths agree bit for bit; gl_FragCoord.z equals @builtin(position).z (both 0..1 of the same
//     GL depth range), so the weight uses it unchanged.  The target is NOT flipped: rows are top-first like the
//     visibility pass's depth, which this pass depth-tests against.  `oit_resolve` flips into GL row order.
//  4. The OIT-only uniforms (u_facing, u_facing_on, u_ghost, u_ghost_alpha, u_alpha_mul) are fields of the draw record.
//  5. Light occlusion is the constant 1.0, no AO / multibounce / bounce / u_emis (as OIT_FS), the order of the
//     operations is OIT_FS's: facing mix, opacity (x item opacity when batched), lights, environment, glow, ghost
//     recolour, highlight, clamp, weight.
//  6. The luminance of the ghost recolour uses dot3f (shading.wgsl item 16: NVIDIA's rounding of a GLSL vec3 dot).

struct OitFrame {
    vp: mat4x4<f32>,        // GL_TO_WGPU_Z * GL view-projection (z remapped to 0..1), column-major, as the visibility pass's frame.vp
    size: vec4<f32>,        // target width, height
}

struct OitDraw {
    model: mat4x4<f32>,     // u_model
    nmat0: vec4<f32>,       // u_nmat columns
    nmat1: vec4<f32>,
    nmat2: vec4<f32>,
    tail0: vec4<f32>,       // geometry.const_tail[part] (13 floats): dpos xyz, dnrm xyz, fib, col rgba, uv
    tail1: vec4<f32>,
    tail2: vec4<f32>,
    tail3: vec4<f32>,
    sb0: vec4<i32>,         // page-local first vertex of the part in the dpos, dnrm, fib, col streams (-1 = constant)
    sb1: vec4<i32>,         // uv stream base, part vertex base (page local), item, 0
    misc: vec4<f32>,        // u_weight (morph), u_ghost (0/1), u_ghost_alpha, u_alpha_mul
    facing: vec4<f32>,      // u_facing (alpha min, alpha max, exponent), u_facing_on (0/1)
}

@group(0) @binding(0) var<uniform> ofr: OitFrame;
@group(0) @binding(1) var<storage, read> odraws: array<OitDraw>;
@group(0) @binding(2) var<storage, read> oanim: array<vec4<f32>>;     // per item: u_aw, u_ag, (anim_t, on, 0, 0) (renderer anim_tab)

// group 2: the page (geometry.py geom_prelude: geo_0 at binding 0, the page offsets at binding 1) read through geom.wgsl

fn sign_nz(v: vec2<f32>) -> vec2<f32> {
    return select(vec2<f32>(-1.0), vec2<f32>(1.0), v >= vec2<f32>(0.0));
}

// geometry.oct_unpack + oct_decode
fn oct_normal(u: u32) -> vec3<f32> {
    let p = unpack2x16snorm(u);
    var n = vec3<f32>(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) {
        let q = (vec2<f32>(1.0) - abs(vec2<f32>(n.y, n.x))) * sign_nz(n.xy);
        n = vec3<f32>(q.x, q.y, n.z);
    }
    return n / max(length(n), 1e-30);
}

fn tail_at(d: OitDraw, k: i32) -> f32 {
    switch (k >> 2) {
        case 0: { return d.tail0[k & 3]; }
        case 1: { return d.tail1[k & 3]; }
        case 2: { return d.tail2[k & 3]; }
        default: { return d.tail3[k & 3]; }
    }
}

fn pull(d: OitDraw, v: i32) -> VtxAttr {
    var a: VtxAttr;
    a.pos = g_pos(0u, u32(v));
    a.nrm = oct_normal(g_nrm(0u, u32(v)));
    let l = v - d.sb1.y;                                   // vertex index inside the part
    if (d.sb0.x >= 0) {
        let i = 3 * (d.sb0.x + l);
        a.dpos = vec3<f32>(g_dpos(0u, u32(i)), g_dpos(0u, u32(i + 1)), g_dpos(0u, u32(i + 2)));
    } else {
        a.dpos = vec3<f32>(tail_at(d, 0), tail_at(d, 1), tail_at(d, 2));
    }
    if (d.sb0.y >= 0) {
        let i = 3 * (d.sb0.y + l);
        a.dnrm = vec3<f32>(g_dnrm(0u, u32(i)), g_dnrm(0u, u32(i + 1)), g_dnrm(0u, u32(i + 2)));
    } else {
        a.dnrm = vec3<f32>(tail_at(d, 3), tail_at(d, 4), tail_at(d, 5));
    }
    if (d.sb0.z >= 0) {
        a.fib = g_fib(0u, u32(d.sb0.z + l));
    } else {
        a.fib = tail_at(d, 6);
    }
    if (d.sb0.w >= 0) {
        a.col = g_col(0u, u32(d.sb0.w + l));
    } else {
        a.col = vec4<f32>(tail_at(d, 7), tail_at(d, 8), tail_at(d, 9), tail_at(d, 10));
    }
    if (d.sb1.x >= 0) {
        a.uv = g_uv(0u, u32(d.sb1.x + l));
    } else {
        a.uv = vec2<f32>(tail_at(d, 11), tail_at(d, 12));
    }
    a.m0 = vec4<f32>(0.0);
    a.m1 = vec4<f32>(0.0);
    a.m2 = vec4<f32>(0.0);
    a.m3 = vec4<f32>(0.0);
    a.phase = 0.0;
    if (d.sb1.w >= 0) {
        let w = 9u * u32(d.sb1.w + l);
        a.m0 = vec4<f32>(unpack2x16float(g_anim(0u, w)), unpack2x16float(g_anim(0u, w + 1u)));
        a.m1 = vec4<f32>(unpack2x16float(g_anim(0u, w + 2u)), unpack2x16float(g_anim(0u, w + 3u)));
        a.m2 = vec4<f32>(unpack2x16float(g_anim(0u, w + 4u)), unpack2x16float(g_anim(0u, w + 5u)));
        a.m3 = vec4<f32>(unpack2x16float(g_anim(0u, w + 6u)), unpack2x16float(g_anim(0u, w + 7u)));
        a.phase = bitcast<f32>(g_anim(0u, w + 8u));
    }
    a.item = f32(d.sb1.z);
    return a;
}

fn draw_xf(d: OitDraw) -> PartXf {
    var x: PartXf;
    x.model = d.model;
    x.nmat = mat3x3<f32>(d.nmat0.xyz, d.nmat1.xyz, d.nmat2.xyz);
    x.viewproj = ofr.vp;
    x.weight = d.misc.x;
    let at = 3 * d.sb1.z;
    let ex = oanim[at + 2];
    x.anim = select(0, 1, ex.y > 0.5);
    x.anim_t = ex.x;
    x.aw = oanim[at];
    x.ag = oanim[at + 1];
    return x;
}

struct OVOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(perspective, centroid) wpos: vec3<f32>,      // GEOM_INPUTS: `centroid in vec3 v_wpos`
    @location(1) wnrm: vec3<f32>,
    @location(2) opos: vec3<f32>,
    @location(3) fib: f32,
    @location(4) col: vec4<f32>,
    @location(5) uv: vec2<f32>,
    @location(6) glow: f32,
    @location(7) @interpolate(flat) item: i32,
    @location(8) @interpolate(flat) slot: u32,
}

// Vertex index = the (page-local) index value (compressed pages: the logical index position, g_vertex decodes it); instance index = the
// draw record (first_instance).
@vertex
fn vs_oit(@builtin(vertex_index) vi: u32, @builtin(instance_index) slot: u32) -> OVOut {
    let d = odraws[slot];
    let r = vs_math(pull(d, i32(g_vertex(0u, vi))), draw_xf(d));
    var o: OVOut;
    o.pos = ofr.vp * vec4<f32>(r.wpos, 1.0);          // the visibility pass's expression: bit-equal depth for coplanar parts
    if (ofr.size.z > 0.5) { o.pos.y = -o.pos.y; }      // bottom-up rasterisation (OitPass(flip_y=True))
    o.wpos = r.wpos;
    o.wnrm = r.wnrm;
    o.opos = r.opos;
    o.fib = r.fib;
    o.col = r.col;
    o.uv = r.uv;
    o.glow = r.glow;
    o.item = r.item;
    o.slot = slot;
    return o;
}

// Depth only (the opaque stand-in of the parity tool and tests): same vertex stage, no fragment stage.

struct OitOut {
    @location(0) accum: vec4<f32>,      // rgba16float: rgb += premultiplied colour * w, a *= (1 - a)
    @location(1) weight: vec4<f32>,     // r16float:    r += a * w
}

// A pipeline with no discard lets the hardware reject hidden samples against
// the existing read-only opaque depth before shading. Raw shader users default
// to the complete clipping and texture cutout path.
override OIT_DISCARD: bool = true;

@fragment
fn fs_oit(i: OVOut, @builtin(front_facing) ff: bool) -> OitOut {
    let d = odraws[i.slot];
    var si: SurfaceIn;
    si.wpos = i.wpos;
    si.wnrm = i.wnrm;
    si.opos = i.opos;
    si.fib = i.fib;
    si.col = i.col;
    si.uv = i.uv;
    si.glow = i.glow;
    si.item = i.item;
    si.front_facing = ff;
    si.pixel = i.pos.xy;
    // Pipeline overrides are uniform across the quad. Keep required derivatives
    // before surface(), clipping and alpha-test discard; enabled feature math is unchanged.
    if (FEAT_TEX) {
        si.uv_dx = dpdxCoarse(i.uv);
        si.uv_dy = dpdyCoarse(i.uv);
    }
    if (FEAT_STRIPE) {
        si.fib_dx = dpdxFine(i.fib);
        si.fib_dy = dpdyFine(i.fib);
    }
    let s = surface(si);
    if (OIT_DISCARD) {
        var kill = clipped(i.wpos);
        if (su.u_has_tex == 1 && su.u_alpha_cut > 0.0 && s.alpha < su.u_alpha_cut) { kill = true; }
        if (kill) { discard; }
    }
    var N = normalize(i.wnrm);
    let V = view_vector(i.wpos);
    if (ff == (su.u_flip == 1)) { N = -N; }
    let NoV = max(dot(N, V), 1e-4);
    var a = s.alpha;
    if (d.facing.w > 0.5) {
        let facing = 1.0 - pow(NoV, d.facing.z);
        a = mix(d.facing.x, d.facing.y, facing);
    }
    let batched = su.u_batched == 1;
    a *= select(d.misc.w, item_row(i.item, 2).w, batched);
    var col = vec3<f32>(0.0);
    col += light_contrib(su.u_ldir0, su.u_lrad0, su.u_lsize0, s, N, V, NoV, 1.0);
    col += light_contrib(su.u_ldir1, su.u_lrad1, su.u_lsize1, s, N, V, NoV, 1.0);
    col += light_contrib(su.u_ldir2, su.u_lrad2, su.u_lsize2, s, N, V, NoV, 1.0);
    let vm = mat3x3<f32>(su.u_view[0].xyz, su.u_view[1].xyz, su.u_view[2].xyz);   // mat3(u_view)
    let Nc = vm * N;
    let Vc = vm * V;
    let ab = env_brdf(s.rough, NoV);
    col += s.albedo * sh_irradiance(Nc) / PI * su.u_env_diffuse;
    col += i.glow * (s.albedo * 1.6 + vec3<f32>(0.30, 0.30, 0.26));
    var spec = env_spec(reflect(-Vc, Nc), s.rough) * (s.f0 * ab.x + ab.y) * su.u_env_spec;
    var ghost = d.misc.y > 0.5;
    if (batched) { ghost = item_row(i.item, 0).w > 0.5; }
    if (ghost) {
        let l = dot3f(col, vec3<f32>(0.3, 0.59, 0.11));
        col = mix(col, vec3<f32>(l) * vec3<f32>(0.85, 0.92, 1.0), 0.55);
        spec *= 0.5;
        a = d.misc.z * (0.25 + 1.6 * pow(1.0 - NoV, 2.5));
        a = min(a, 0.85);
    }
    col = item_highlight(i.item, col, NoV);
    a = clamp(a, 0.0, 0.98);
    // Cycles mixes the whole BSDF with a transparent BSDF by alpha, so the sheen is scaled by coverage too
    let premul = (col + spec) * a;
    let lum = a;
    let z = i.pos.z;
    let w = clamp(pow(min(1.0, lum * 10.0) + 0.01, 3.0) * 1e8 * pow(1.0 - z * 0.9, 3.0), 1e-2, 300.0);
    var o: OitOut;
    o.accum = vec4<f32>(premul * w, lum);
    o.weight = vec4<f32>(lum * w, 0.0, 0.0, 0.0);
    return o;
}

// Fast specialized ghost vertex & fragment path for static, non-textured, non-animated ghosted parts.
// Skips unused variable vertex streams (dpos/dnrm/fib/uv/anim), centroid interpolation, procedural tissue
// noise (fbm3/worley), multi-light GGX/Smith/Schlick BRDFs, and 2D-array env_spec texture lookups while
// preserving visually matched X-ray Fresnel rim lighting, vertex/flat colour tinting, hover highlight,
// clipping planes (when OIT_DISCARD is true), and WBOIT weighting.
override OIT_INDEXED: bool = false;
override OIT_BACKFACE_COMP: bool = false;

struct OVGhostOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) wpos: vec3<f32>,
    @location(1) wnrm: vec3<f32>,
    @location(2) col: vec3<f32>,
    @location(3) @interpolate(flat) item: i32,
    @location(4) @interpolate(flat) slot: u32,
}

@vertex
fn vs_oit_ghost(@builtin(vertex_index) vi: u32, @builtin(instance_index) slot: u32) -> OVGhostOut {
    let d = odraws[slot];
    var v: i32;
    if (OIT_INDEXED) {
        v = i32(vi);
    } else {
        v = i32(g_vertex(0u, vi));
    }
    let pos = g_pos(0u, u32(v));
    let nrm = oct_normal(g_nrm(0u, u32(v)));
    let wpos = (d.model * vec4<f32>(pos, 1.0)).xyz;
    let nmat = mat3x3<f32>(d.nmat0.xyz, d.nmat1.xyz, d.nmat2.xyz);
    var o: OVGhostOut;
    o.pos = ofr.vp * vec4<f32>(wpos, 1.0);
    if (ofr.size.z > 0.5) { o.pos.y = -o.pos.y; }
    o.wpos = wpos;
    o.wnrm = nmat * nrm;
    if (d.sb0.w >= 0) {
        o.col = g_col(0u, u32(d.sb0.w + (v - d.sb1.y))).rgb;
    } else {
        o.col = vec3<f32>(d.tail1.w, d.tail2.x, d.tail2.y);
    }
    o.item = d.sb1.z;
    o.slot = slot;
    return o;
}

@fragment
fn fs_oit_ghost(i: OVGhostOut, @builtin(front_facing) ff: bool) -> OitOut {
    if (OIT_DISCARD) {
        if (clipped(i.wpos)) { discard; }
    }
    let d = odraws[i.slot];
    var base = su.u_base;
    var flat_on = false;
    if (su.u_batched == 1) {
        let f = item_row(i.item, 1);
        if (f.w > 0.5) { base = f.rgb; flat_on = true; }
    }
    if (!flat_on) {
        if (su.u_stripe == 2) {
            base = su.u_stripe_a;
        } else if (su.u_use_vcol == 1) {
            base *= i.col;
        }
    }
    let albedo = base * (1.0 - su.u_metal);
    var N = normalize(i.wnrm);
    let V = view_vector(i.wpos);
    if (ff == (su.u_flip == 1)) { N = -N; }
    let NoV = max(dot(N, V), 1e-4);

    let wrap = su.u_wrap;
    let inv_w = 1.0 / (1.0 + wrap);
    let l0 = max((dot(N, su.u_ldir0) + wrap) * inv_w, 0.0);
    let l1 = max((dot(N, su.u_ldir1) + wrap) * inv_w, 0.0);
    let l2 = max((dot(N, su.u_ldir2) + wrap) * inv_w, 0.0);
    let vm = mat3x3<f32>(su.u_view[0].xyz, su.u_view[1].xyz, su.u_view[2].xyz);
    let Nc = vm * N;
    let sh = max(su.u_sh[0].xyz + su.u_sh[1].xyz * Nc.y + su.u_sh[2].xyz * Nc.z + su.u_sh[3].xyz * Nc.x, vec3<f32>(0.0));
    var col = albedo * ((l0 * su.u_lrad0 + l1 * su.u_lrad1 + l2 * su.u_lrad2 + sh * su.u_env_diffuse) * (1.0 / PI));

    let lum_c = dot3f(col, vec3<f32>(0.3, 0.59, 0.11));
    col = mix(col, vec3<f32>(lum_c) * vec3<f32>(0.85, 0.92, 1.0), 0.55);

    let omv = 1.0 - NoV;
    let omv2 = omv * omv;
    let rough = clamp(su.u_rough, 0.04, 1.0);
    let f0 = mix(vec3<f32>(su.u_f0), base, su.u_metal);
    let fres = f0 + (1.0 - f0) * (omv2 * omv2 * omv);
    let spec = (su.u_sh[0].xyz * (0.38 / PI) + su.u_lrad0 * (l0 * 0.08)) * fres * (1.0 - 0.5 * rough) * su.u_env_spec;

    var a = min(d.misc.z * (0.25 + 1.6 * (omv2 * sqrt(omv))), 0.85);
    if (OIT_BACKFACE_COMP) {
        a = min(a * (2.0 - a), 0.85);
    }
    col = item_highlight(i.item, col, NoV);
    a = clamp(a, 0.0, 0.98);
    let premul = (col + spec) * a;
    let p1 = min(1.0, a * 10.0) + 0.01;
    let p2 = 1.0 - i.pos.z * 0.9;
    let w = clamp((p1 * p1 * p1) * 1e8 * (p2 * p2 * p2), 1e-2, 300.0);
    var o: OitOut;
    o.accum = vec4<f32>(premul * w, a);
    o.weight = vec4<f32>(a * w, 0.0, 0.0, 0.0);
    return o;
}

// ---- resolve: average the samples of the two multisampled targets (what GL's framebuffer copy does) and write them
// in GL's row order (row 0 = bottom of the picture), the layout every post pass reads.  `MS_TEX` is replaced by
// texture_multisampled_2d<f32> or texture_2d<f32> (one sample per pixel) by app/gpu/oit.py.
@group(0) @binding(0) var r_accum: MS_TEX;
@group(0) @binding(1) var r_weight: MS_TEX;

@vertex
fn vs_fsq(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

struct ResOut {
    @location(0) accum: vec4<f32>,
    @location(1) weight: vec4<f32>,
}

@fragment
fn oit_resolve(@builtin(position) pos: vec4<f32>) -> ResOut {
    let dims = textureDimensions(r_accum);
    let px = vec2<i32>(i32(pos.x), select(i32(dims.y) - 1 - i32(pos.y), i32(pos.y), FLIP_ROWS == 0));          // output row r (GL order) <- picture row h-1-r
    let n = SAMPLE_COUNT;
    var a = vec4<f32>(0.0);
    var w = 0.0;
    for (var k = 0; k < n; k++) {
        a += textureLoad(r_accum, px, SAMPLE_ARG);
        w += textureLoad(r_weight, px, SAMPLE_ARG).r;
    }
    var o: ResOut;
    o.accum = a / f32(n);
    o.weight = vec4<f32>(w / f32(n), 0.0, 0.0, 1.0);
    return o;
}

// ---- fast_depth: resolve / downsample the opaque MSAA depth into a 1x depth32float target (full or half resolution).
// `MS_DEPTH_TEX` is replaced by texture_depth_multisampled_2d or texture_depth_2d; `SAMPLE_COUNT`, `SAMPLE_ARG`, `DOWN_SCALE` by oit.py.
@group(0) @binding(0) var d_src: MS_DEPTH_TEX;

@vertex
fn vs_fsq_d(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn oit_depth_down(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
    let sd = vec2<i32>(textureDimensions(d_src));
    let hi = sd - vec2<i32>(1);
    let hp = vec2<i32>(pos.xy);
    if (DOWN_SCALE == 1) {
        let p = min(hp, hi);
        var m = 1.0;
        for (var s = 0; s < SAMPLE_COUNT; s++) {
            m = min(m, textureLoad(d_src, p, SAMPLE_ARG));
        }
        return m;
    }
    // 2x2 block reduction reading sample 0 of each pixel (4 coalesced loads instead of 16).
    let b = hp * 2;
    let p00 = min(b, hi);
    let p10 = min(b + vec2<i32>(1, 0), hi);
    let p01 = min(b + vec2<i32>(0, 1), hi);
    let p11 = min(b + vec2<i32>(1, 1), hi);
    let m0 = min(textureLoad(d_src, p00, 0), textureLoad(d_src, p10, 0));
    let m1 = min(textureLoad(d_src, p01, 0), textureLoad(d_src, p11, 0));
    return min(m0, m1);
}

// ---- fast_upsample: early-out + hardware-bilinear interior + depth-guided bilateral silhouette 2x upsample.
@group(0) @binding(0) var u_acc: texture_2d<f32>;
@group(0) @binding(1) var u_wgt: texture_2d<f32>;
@group(0) @binding(2) var u_dlo: texture_depth_2d;
@group(0) @binding(3) var u_dhi: MS_DEPTH_TEX;
@group(0) @binding(4) var u_lin: sampler;

@vertex
fn vs_fsq_u(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

struct UpOut {
    @location(0) accum: vec4<f32>,
    @location(1) weight: vec4<f32>,
}

@fragment
fn oit_upsample(@builtin(position) pos: vec4<f32>) -> UpOut {
    let hi_dims = vec2<i32>(textureDimensions(u_dhi));
    let q_in = vec2<i32>(i32(pos.x), select(hi_dims.y - 1 - i32(pos.y), i32(pos.y), FLIP_ROWS == 0));
    let q = clamp(q_in, vec2<i32>(0), hi_dims - vec2<i32>(1));
    let uv = (vec2<f32>(q) + vec2<f32>(0.5)) / vec2<f32>(hi_dims);
    // Weight is non-negative everywhere: a zero bilinear sample proves all 4 neighbors are empty.
    let w_lin = textureSampleLevel(u_wgt, u_lin, uv, 0.0).r;
    if (w_lin <= 1e-7) {
        return UpOut(vec4<f32>(0.0, 0.0, 0.0, 1.0), vec4<f32>(0.0, 0.0, 0.0, 1.0));
    }
    let lo_dims = vec2<i32>(textureDimensions(u_acc));
    let lo_max = lo_dims - vec2<i32>(1);
    var z_hi = 1.0;
    for (var s = 0; s < SAMPLE_COUNT; s++) {
        z_hi = min(z_hi, textureLoad(u_dhi, q, SAMPLE_ARG));
    }
    let hi_opaque = z_hi < 0.9999;
    let p_lo = (vec2<f32>(q) + vec2<f32>(0.5)) * (vec2<f32>(lo_dims) / vec2<f32>(hi_dims)) - vec2<f32>(0.5);
    let i0 = vec2<i32>(floor(p_lo));
    let c00 = clamp(i0, vec2<i32>(0), lo_max);
    let c10 = clamp(i0 + vec2<i32>(1, 0), vec2<i32>(0), lo_max);
    let c01 = clamp(i0 + vec2<i32>(0, 1), vec2<i32>(0), lo_max);
    let c11 = clamp(i0 + vec2<i32>(1, 1), vec2<i32>(0), lo_max);
    let z00 = textureLoad(u_dlo, c00, 0);
    let z10 = textureLoad(u_dlo, c10, 0);
    let z01 = textureLoad(u_dlo, c01, 0);
    let z11 = textureLoad(u_dlo, c11, 0);
    let all_bg = (!hi_opaque) && (z00 >= 0.9999) && (z10 >= 0.9999) && (z01 >= 0.9999) && (z11 >= 0.9999);
    let max_dz = max(max(abs(z00 - z_hi), abs(z10 - z_hi)), max(abs(z01 - z_hi), abs(z11 - z_hi)));
    if (all_bg || (hi_opaque && max_dz < 0.004)) {
        return UpOut(textureSampleLevel(u_acc, u_lin, uv, 0.0), vec4<f32>(w_lin, 0.0, 0.0, 1.0));
    }
    let f = p_lo - vec2<f32>(i0);
    let coords = array<vec2<i32>, 4>(c00, c10, c01, c11);
    let zs = array<f32, 4>(z00, z10, z01, z11);
    var acc_sum = vec4<f32>(0.0);
    var wgt_sum = 0.0;
    var norm = 0.0;
    for (var k = 0; k < 4; k++) {
        let bil = select(1.0 - f.x, f.x, (k & 1) == 1) * select(1.0 - f.y, f.y, (k >> 1) == 1);
        let z_lo = zs[k];
        let lo_opaque = z_lo < 0.9999;
        var dw = 1.0;
        if (hi_opaque != lo_opaque) {
            dw = 1e-4;
        } else if (hi_opaque) {
            dw = exp(-abs(z_lo - z_hi) * 200.0);
        }
        let wt = bil * (dw + 1e-6);
        acc_sum += textureLoad(u_acc, coords[k], 0) * wt;
        wgt_sum += textureLoad(u_wgt, coords[k], 0).r * wt;
        norm += wt;
    }
    let inv_n = 1.0 / max(norm, 1e-8);
    return UpOut(acc_sum * inv_n, vec4<f32>(wgt_sum * inv_n, 0.0, 0.0, 1.0));
}

// ---- ghost_lod: lazy GPU vertex-clustering coarse index builder for large ghosted parts.
// Prepended with geom_prelude(1, 0, 0, uniform_binding=1, compressed=stage) + geom.wgsl.
struct LodU {
    lo: vec3<f32>,
    inv_cell: f32,
    vbase: u32,
    vcount: u32,
    first: u32,
    ntri: u32,
    ht_mask: u32,
    tri_mask: u32,
    out_base: u32,
    out_cap: u32,
    part_slot: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

fn lod_hash(x_in: u32) -> u32 {
    var x = x_in;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    return (x >> 16u) ^ x;
}

@group(1) @binding(0) var<uniform> lu: LodU;
@group(1) @binding(1) var<storage, read_write> ht_key: array<atomic<u32>>;
@group(1) @binding(2) var<storage, read_write> ht_rep: array<atomic<u32>>;
@group(1) @binding(3) var<storage, read_write> vert_slot: array<u32>;

@compute @workgroup_size(256)
fn lod_verts(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lv = gid.x;
    if (lv >= lu.vcount) { return; }
    let v = lu.vbase + lv;
    let pos = g_pos(0u, v);
    let q = vec3<u32>(clamp(floor((pos - lu.lo) * lu.inv_cell), vec3<f32>(0.0), vec3<f32>(1020.0)));
    let key = ((q.x << 20u) | (q.y << 10u) | q.z) + 1u;
    var h = lod_hash(key) & lu.ht_mask;
    for (var probe = 0u; probe < 128u; probe++) {
        let prev = atomicCompareExchangeWeak(&ht_key[h], 0u, key);
        if (prev.exchanged || prev.old_value == key) {
            atomicMax(&ht_rep[h], v + 1u);
            vert_slot[lv] = h + 1u;
            return;
        }
        h = (h + 1u) & lu.ht_mask;
    }
    vert_slot[lv] = 0u;
}

// ---- ghost_lod_tris:
struct LodUT {
    lo: vec3<f32>,
    inv_cell: f32,
    vbase: u32,
    vcount: u32,
    first: u32,
    ntri: u32,
    ht_mask: u32,
    tri_mask: u32,
    out_base: u32,
    out_cap: u32,
    part_slot: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

fn lod_hash_t(x_in: u32) -> u32 {
    var x = x_in;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    return (x >> 16u) ^ x;
}

@group(1) @binding(0) var<uniform> lut: LodUT;
@group(1) @binding(1) var<storage, read> ht_rep_r: array<u32>;
@group(1) @binding(2) var<storage, read> vert_slot_r: array<u32>;
@group(1) @binding(3) var<storage, read_write> tri_ht: array<atomic<u32>>;
@group(1) @binding(4) var<storage, read_write> out_idx: array<u32>;
@group(1) @binding(5) var<storage, read_write> out_cnt: array<atomic<u32>>;

fn map_vert(v: u32) -> u32 {
    if (v < lut.vbase || v >= lut.vbase + lut.vcount) { return v; }
    let s = vert_slot_r[v - lut.vbase];
    if (s == 0u) { return v; }
    let rep = ht_rep_r[s - 1u];
    return select(v, rep - 1u, rep != 0u);
}

@compute @workgroup_size(256)
fn lod_tris(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if (t >= lut.ntri) { return; }
    let tri = g_tri(0u, lut.first + 3u * t);
    let r0 = map_vert(tri.x);
    let r1 = map_vert(tri.y);
    let r2 = map_vert(tri.z);
    if (r0 == r1 || r1 == r2 || r0 == r2) { return; }
    // Cyclic rotation to smallest vertex preserves winding while deduplicating collapsed duplicates.
    var a = r0;
    var b = r1;
    var c = r2;
    if (r1 < a && r1 <= r2) {
        a = r1; b = r2; c = r0;
    } else if (r2 < a) {
        a = r2; b = r0; c = r1;
    }
    let h0 = lod_hash_t(a ^ lod_hash_t(b * 0x9e3779b1u ^ lod_hash_t(c * 0x85ebca77u)));
    let tag = lod_hash_t(a * 73856093u ^ b * 19349663u ^ c * 83492791u) | 1u;
    var slot = h0 & lut.tri_mask;
    for (var p = 0u; p < 32u; p++) {
        let res = atomicCompareExchangeWeak(&tri_ht[slot], 0u, tag);
        if (res.exchanged) { break; }
        if (res.old_value == tag) { return; }
        slot = (slot + 1u) & lut.tri_mask;
    }
    let off = atomicAdd(&out_cnt[lut.part_slot], 3u);
    if (off + 2u < lut.out_cap) {
        let dst = lut.out_base + off;
        out_idx[dst] = r0;
        out_idx[dst + 1u] = r1;
        out_idx[dst + 2u] = r2;
    }
}
