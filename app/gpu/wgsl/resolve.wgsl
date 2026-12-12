// Resolve of the visibility buffer: the geometry resolve (ids, normals, depth: GL's single-sample pre-pass), the shaded
// resolve (GL's MSAA colour buffer, resolved), and the readback gathers.
//
// Concatenated by app/gpu/renderer.py, in this order:  the generated prelude (SAMPLES, vis_id, load_id_raw / decode_id, bg_tex, the pages of
// this pass: fetch_*), clip.wgsl (its `clipped` renamed `clipped_draw`: shading.wgsl has its own), shading.wgsl (its
// `su` uniform gone: every use of the su fields becomes lk_u_x() (a per-part field, read from the look record apply_look selected) or sg.u_x,
// and the copy statement of shade_tri is removed, see _su_reads), tables.wgsl (the table buffer), geom.wgsl (page fetches),
// morph.wgsl (morph / animation), then this file with the generated `apply_look(rec)` (sets the word offset of a look record) and
// the lk_<field>() readers. The FEAT_* switches of shading.wgsl are pipeline constants set from the looks of the drawn parts.
//
// ROW ORDER. Everything here is in GL's row order (row 0 = bottom of the picture): the visibility pass is rendered with the
// clip y negated (so that its 4x / 8x sample pattern, defined y-down in Vulkan and y-up in GL, lands on GL's), and every
// output texture is addressed with @builtin(position).xy == gl_FragCoord.xy. Only the gather inputs (pixels counted from
// the top) and the final blit convert.
//
// Texture passes: the shaded resolve runs once per texture slot (pass_info.x; 0 = none); a pass shades only the draws of its slot
// (draw.c.z), pass_info.y = 1 adds the backdrop of empty samples (the first pass only).
//
// Bindings (unique per module, the entry points use different subsets):
//   group 0: 0 frame  1 tab (draws, ptab, anim_tab, looks: tables.wgsl)  2 tinfo (its section offsets)  4 sg (frame-wide ShadeU)
//   group 1: shading.wgsl (1 t_items, 2 t_ao, 3 t_spec, 4 t_tex, 5..7 samplers; 0 is gone)
//   group 2: 0 vis_id (MSAA)  2 bg_tex (backdrop, rgba16float)         resolve passes
//            8 cro  9 lay: the culler's decode tables (cull_decode.wgsl, ids with bit 31 set; dummies when the model is not culled)
//            3 r_tri  4 r_id  5 r_nd                                    gathers
//   group 3: the pages (geometry.py geom_prelude: geo_i at binding i, the page offsets after them) / 60 params  61 points  62 out (gathers)

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(4) var<uniform> sg: ShadeU;

@group(2) @binding(3) var r_tri: texture_2d<u32>;
@group(2) @binding(4) var r_id: texture_2d<f32>;
@group(2) @binding(5) var r_nd: texture_2d<f32>;


@vertex
fn vs_fsq(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

// ------------------------------------------------------------------------------------------------ MSAA coverage
// A bit per sample. Pop the lowest live bit first, consuming a triangle's other samples at the same time.
// A 4x pixel fits in one vector; the second vector is used only for 8x. Padding never has a live bit.
const ALL_SAMPLES: u32 = (1u << SAMPLES) - 1u;
struct SampleIds {
    lo: vec4<u32>,
    hi: vec4<u32>,
};

fn raw_ids(p: vec2<i32>) -> SampleIds {
    var ids: SampleIds;
    ids.lo = vec4<u32>(load_id_raw(p, 0));
    if (SAMPLES >= 2u) { ids.lo.y = load_id_raw(p, 1); }
    if (SAMPLES >= 4u) {
        ids.lo.z = load_id_raw(p, 2);
        ids.lo.w = load_id_raw(p, 3);
    }
    if (SAMPLES == 8u) {
        ids.hi = vec4<u32>(load_id_raw(p, 4), load_id_raw(p, 5), load_id_raw(p, 6), load_id_raw(p, 7));
    }
    return ids;
}

fn one_id(ids: SampleIds) -> bool {
    let first = vec4<u32>(ids.lo.x);
    return all(ids.lo == first) && (SAMPLES <= 4u || all(ids.hi == first));
}

fn id_at(ids: SampleIds, s: u32) -> u32 {
    if (SAMPLES > 4u && s >= 4u) { return ids.hi[s & 3u]; }
    return ids.lo[s & 3u];
}

fn mask4(tests: vec4<bool>) -> u32 {
    let v = select(vec4<u32>(0u), vec4<u32>(1u, 2u, 4u, 8u), tests);
    return v.x | v.y | v.z | v.w;
}

fn id_mask(ids: SampleIds, id: u32) -> u32 {
    let v = vec4<u32>(id);
    var m = mask4(ids.lo == v);
    if (SAMPLES > 4u) { m |= mask4(ids.hi == v) << 4u; }
    return m & ALL_SAMPLES;
}

// Only tagged samples need the cull tables. Decode once per distinct raw id, including non-adjacent
// duplicates. All later comparisons (and the geometry tie break) are on the renderer's decoded ids.
fn decode_ids(raw: SampleIds) -> SampleIds {
    let tag = vec4<u32>(0x80000000u);
    var todo = mask4(raw.lo >= tag);
    if (SAMPLES > 4u) { todo |= mask4(raw.hi >= tag) << 4u; }
    todo &= ALL_SAMPLES;
    var ids = raw;
    while (todo != 0u) {
        let v = id_at(raw, firstTrailingBit(todo));
        let dec = vec4<u32>(decode_id(v));
        ids.lo = select(ids.lo, dec, raw.lo == vec4<u32>(v));
        if (SAMPLES > 4u) { ids.hi = select(ids.hi, dec, raw.hi == vec4<u32>(v)); }
        todo &= ~id_mask(raw, v);
    }
    return ids;
}

// Return (id, sample count). Background and cut-face additions stay at their original places in
// the sum, even when they interleave with repeated triangles of this or another texture pass.
fn take_id(ids: SampleIds, left: ptr<function, u32>) -> vec2<u32> {
    let bits = *left;
    let id = id_at(ids, firstTrailingBit(bits));
    if (id == 0u || id == CAP_SAMPLE) {
        *left = bits & (bits - 1u);
        return vec2<u32>(id, 1u);
    }
    let covered = id_mask(ids, id);
    *left = bits & ~covered;
    return vec2<u32>(id, countOneBits(covered));
}

// ------------------------------------------------------------------------------------------------ attributes
fn sign_nz(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(select(-1.0, 1.0, v.x >= 0.0), select(-1.0, 1.0, v.y >= 0.0));
}

// Octahedral normal (app/gpu/geometry.py oct_decode).
fn oct_decode(p: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) {
        let q = (vec2<f32>(1.0) - abs(vec2<f32>(n.y, n.x))) * sign_nz(vec2<f32>(n.x, n.y));
        n.x = q.x;
        n.y = q.y;
    }
    return n * inverseSqrt(max(dot(n, n), 1e-30));
}

struct Vtx {
    w: vec3<f32>,            // world position
    cl: vec4<f32>,           // clip position (frame.vp: GL x, y, w; z in [0, w])
    opos: vec3<f32>,         // object position
};

struct Tri {
    v0: Vtx,
    v1: Vtx,
    v2: Vtx,
    ix: vec3<u32>,
    a0: vec3<f32>,           // cross(m1, m2), cross(m2, m0), cross(m0, m1) with m_i = (x, y, w) of the clip positions
    a1: vec3<f32>,
    a2: vec3<f32>,
    det: f32,                // > 0: counter-clockwise on screen (GL front face)
    ok: bool,
};

fn vtx_geom(d: Draw, lp: u32, v: u32) -> Vtx {
    var o: Vtx;
    let p = g_pos(lp, v);
    o.opos = p;
    o.w = (d.model * vec4<f32>(morph_pos(d, lp, v, p), 1.0)).xyz;
    o.cl = frame.vp * vec4<f32>(o.w, 1.0);
    return o;
}

fn vtx_normal_obj(d: Draw, lp: u32, v: u32) -> vec3<f32> {
    return morph_nrm(d, lp, v, oct_decode(unpack2x16snorm(g_nrm(lp, v))));
}

fn tri_normal(d: Draw, lp: u32, ix: vec3<u32>, b: vec3<f32>) -> vec3<f32> {
    let nmat = mat3x3<f32>(d.nmat0.xyz, d.nmat1.xyz, d.nmat2.xyz);
    let on = b.x * vtx_normal_obj(d, lp, ix.x) + b.y * vtx_normal_obj(d, lp, ix.y) + b.z * vtx_normal_obj(d, lp, ix.z);
    return nmat * on;
}

fn tri_setup(d: Draw, prim: u32, lp: u32) -> Tri {
    var t: Tri;
    let at = d.a.x + 3u * prim;
    t.ix = g_tri(lp, at);
    t.v0 = vtx_geom(d, lp, t.ix.x);
    t.v1 = vtx_geom(d, lp, t.ix.y);
    t.v2 = vtx_geom(d, lp, t.ix.z);
    let m0 = vec3<f32>(t.v0.cl.x, t.v0.cl.y, t.v0.cl.w);
    let m1 = vec3<f32>(t.v1.cl.x, t.v1.cl.y, t.v1.cl.w);
    let m2 = vec3<f32>(t.v2.cl.x, t.v2.cl.y, t.v2.cl.w);
    t.a0 = cross(m1, m2);
    t.a1 = cross(m2, m0);
    t.a2 = cross(m0, m1);
    t.det = dot(m0, t.a0);
    t.ok = abs(t.det) >= 1e-30;
    return t;
}

// Homogeneous weights u of the point with NDC (x, y): sum_i u_i * (x_i, y_i, w_i) = (x, y, 1). The perspective-correct
// barycentrics are u / sum(u), also outside the triangle (GL extrapolates its varyings the same way).
fn tri_u(t: Tri, c: vec2<f32>) -> vec3<f32> {
    let r = vec3<f32>(c.x, c.y, 1.0);
    return vec3<f32>(dot(r, t.a0), dot(r, t.a1), dot(r, t.a2)) / t.det;
}

fn tri_b(t: Tri, c: vec2<f32>) -> vec3<f32> {
    let r = vec3<f32>(c.x, c.y, 1.0);
    let u = vec3<f32>(dot(r, t.a0), dot(r, t.a1), dot(r, t.a2));
    return u / (u.x + u.y + u.z);
}

fn ndc_of(p: vec2<i32>) -> vec2<f32> {
    return vec2<f32>((f32(p.x) + 0.5) / frame.screen.x * 2.0 - 1.0, (f32(p.y) + 0.5) / frame.screen.y * 2.0 - 1.0);
}

// ------------------------------------------------------------------------------------------------ geometry resolve
struct GeomOut {
    @location(0) tri: u32,                          // packed triangle id of the pixel centre, 0 background
    @location(1) id: vec2<f32>,                     // item + 1, flags (1 selected; 2, a cut face, is set by the cap pass)
    @location(2) nd: vec4<f32>,                     // view-space unit normal (facing the viewer's side), linear view depth
    @builtin(frag_depth) order: f32,                // combines the passes of several page groups (front-most wins)
};

fn lin_depth(world: vec3<f32>) -> f32 {
    return -(frame.view * vec4<f32>(world, 1.0)).z;
}

// For the pixel: the front-most triangle among those of its samples that contains the pixel CENTRE (GL's pre-pass is one
// sample at the centre). Equal depth: the smaller packed id (the earlier draw: GL's "<" keeps the first). None contains it:
// background, like GL when no triangle covers the centre, unless every sample is covered: then the centre lies on a
// triangle that no sample hit (a mesh finer than the samples) or on a shared edge, so sample 0's triangle, extrapolated to
// the centre, stands in (sample 0 holds the front-most surface there whatever the draw or triangle order). Leaving such a
// pixel empty punched background holes into the ids: specks inside a selected part's outline, and holes in nd for the
// SSAO. Partly covered pixels (silhouettes) are unchanged. The stand-in runs after the loop, on hole pixels only, so the
// common path keeps its cost.
struct GeomRes {
    tri: u32,
    id: vec2<f32>,
    nd: vec4<f32>,
    order: f32,
};

fn geom_body(frag: vec4<f32>) -> GeomRes {
    let px = vec2<i32>(frag.xy);
    let raw = raw_ids(px);
    let single = one_id(raw);
    if (single && raw.lo.x == 0u) { discard; }
    let c = ndc_of(px);
    let bits = frame.info.x;
    let mask = (1u << bits) - 1u;
    var best_id = 0u;
    var best_depth = 3.0e38;
    // Reuse the winning centre test and Draw record (avoid a second 160-byte load_draw).
    var best_ix: vec3<u32>;
    var best_b: vec3<f32>;
    var best_ccw = false;
    var best_d: Draw;
    var ids: SampleIds;
    var left = 0u;
    if (single) {
        ids.lo = vec4<u32>(decode_id(raw.lo.x));
        left = 1u;
    } else {
        ids = decode_ids(raw);
        left = ALL_SAMPLES & ~id_mask(ids, 0u);
    }
    while (left != 0u) {
        let id = select(take_id(ids, &left).x, ids.lo.x, single);
        if (single) { left = 0u; }
        let d = load_draw(id >> bits);
        if (d.a.w < GROUP_PAGE0 || d.a.w >= GROUP_PAGE0 + GROUP_PAGES) { continue; }
        let t = tri_setup(d, id & mask, d.a.w - GROUP_PAGE0);
        if (!t.ok) { continue; }
        let u = tri_u(t, c);
        let sum = u.x + u.y + u.z;
        let tol = -1e-5 * sum;
        if (!(sum > 0.0) || u.x < tol || u.y < tol || u.z < tol) { continue; }
        // dot(u, w) is 1 in exact arithmetic. Dividing by it keeps z a weighted mean of the vertices' z / w: the plain dot(u, z)
        // carries the float32 error of u (about 1e-3 with clip coordinates of ~2e4), which pushed whole triangles of large
        // models (z ~ 0.99984) past 1.0 and dropped them from the ids and nd: holes, outlined as specks when selected.
        let z = (u.x * t.v0.cl.z + u.y * t.v1.cl.z + u.z * t.v2.cl.z) / (u.x * t.v0.cl.w + u.y * t.v1.cl.w + u.z * t.v2.cl.w);
        if (z < 0.0 || z > 1.0) { continue; }                           // cut by the near or far plane
        let b = u / sum;
        let world = b.x * t.v0.w + b.y * t.v1.w + b.z * t.v2.w;
        if (clipped_draw(frame.clip, world, (d.b.z & DRAW_NOCLIP) != 0u)) { continue; }
        let depth = lin_depth(world);
        if (depth != depth) { continue; }
        if (depth < best_depth || (depth == best_depth && id < best_id)) {
            best_depth = depth;
            best_id = id;
            best_ix = t.ix;
            best_b = b;
            best_ccw = t.det > 0.0;
            best_d = d;
        }
    }
    var stand = false;
    if (best_id == 0u) {
        if (!single && id_mask(ids, 0u) != 0u) { discard; }            // a background sample: silhouette, leave it to GL's rule
        let id = ids.lo.x;
        let d = load_draw(id >> bits);
        if (d.a.w < GROUP_PAGE0 || d.a.w >= GROUP_PAGE0 + GROUP_PAGES) { discard; }
        let t = tri_setup(d, id & mask, d.a.w - GROUP_PAGE0);
        let u = tri_u(t, c);
        let sum = u.x + u.y + u.z;
        if (!t.ok || !(sum > 0.0)) { discard; }
        let z = (u.x * t.v0.cl.z + u.y * t.v1.cl.z + u.z * t.v2.cl.z) / (u.x * t.v0.cl.w + u.y * t.v1.cl.w + u.z * t.v2.cl.w);
        if (z < 0.0 || z > 1.0) { discard; }
        let b = u / sum;
        let world = b.x * t.v0.w + b.y * t.v1.w + b.z * t.v2.w;
        if (clipped_draw(frame.clip, world, (d.b.z & DRAW_NOCLIP) != 0u)) { discard; }
        best_depth = lin_depth(world);
        if (!(best_depth > 0.0)) { discard; }
        best_id = id;
        best_ix = t.ix;
        best_b = b;
        best_ccw = t.det > 0.0;
        best_d = d;
        stand = true;
    }
    let wn = tri_normal(best_d, best_d.a.w - GROUP_PAGE0, best_ix, best_b);
    let vm = mat3x3<f32>(frame.view[0].xyz, frame.view[1].xyz, frame.view[2].xyz);
    var n = normalize(vm * wn);
    let front = best_ccw != ((best_d.b.z & DRAW_MIRRORED) != 0u);
    if (!front) { n = -n; }
    var o: GeomRes;
    o.tri = best_id;
    o.id = vec2<f32>(f32(best_d.b.y + 1u), select(0.0, 1.0, (best_d.b.z & DRAW_SELECTED) != 0u));
    o.nd = vec4<f32>(n, best_depth);
    // A stand-in sorts behind every centre hit of another page group's pass ([0.5, 1] vs [0, 0.5]).
    o.order = 0.5 * clamp(best_depth / max(frame.halves.w, 1e-6), 0.0, 1.0) + select(0.0, 0.5, stand);
    return o;
}

@fragment
fn fs_geom(@builtin(position) frag: vec4<f32>) -> GeomOut {
    let r = geom_body(frag);
    var o: GeomOut;
    o.tri = r.tri;
    o.id = r.id;
    o.nd = r.nd;
    o.order = r.order;
    return o;
}

// Same, plus the linear view depth (nd.w) as a fourth r32float target: the SSAO taps read only that channel, so writing it
// here replaces the separate post_pack pass (used when nothing changes nd between this pass and the SSAO: no cut faces).
struct GeomOutD {
    @location(0) tri: u32,
    @location(1) id: vec2<f32>,
    @location(2) nd: vec4<f32>,
    @location(3) depth: f32,
    @builtin(frag_depth) order: f32,
};

@fragment
fn fs_geom_d(@builtin(position) frag: vec4<f32>) -> GeomOutD {
    let r = geom_body(frag);
    var o: GeomOutD;
    o.tri = r.tri;
    o.id = r.id;
    o.nd = r.nd;
    o.depth = r.nd.w;
    o.order = r.order;
    return o;
}

// ------------------------------------------------------------------------------------------------ shaded resolve
// Round to the 16-bit float GL's colour buffer holds.
fn q16(v: vec3<f32>) -> vec3<f32> {
    let c = clamp(v, vec3<f32>(-65504.0), vec3<f32>(65504.0));
    let a = unpack2x16float(pack2x16float(c.xy));
    let b = unpack2x16float(pack2x16float(vec2<f32>(c.z, 0.0)));
    return vec3<f32>(a.x, a.y, b.x);
}

// Fetch optional streams only where the selected look consumes them. The stream base is per part,
// so fetch it once for the triangle. Interpolate even a constant stream to keep the original rounding.
fn stream_ix(base: u32, ix: vec3<u32>, stream: i32) -> vec3<u32> {
    return vec3<u32>(u32(stream)) + (ix - vec3<u32>(ptab_w(base + 5u)));
}

fn tri_col(lp: u32, base: u32, ix: vec3<u32>, b: vec3<f32>) -> vec4<f32> {
    let stream = bitcast<i32>(ptab_w(base + 3u));
    if (stream < 0) {
        let col = vec4<f32>(ptab_f(base + 13u), ptab_f(base + 14u), ptab_f(base + 15u), ptab_f(base + 16u));
        return b.x * col + b.y * col + b.z * col;
    }
    let i = stream_ix(base, ix, stream);
    return b.x * g_col(lp, i.x) + b.y * g_col(lp, i.y) + b.z * g_col(lp, i.z);
}

fn tri_fib(lp: u32, base: u32, ix: vec3<u32>) -> vec3<f32> {
    let stream = bitcast<i32>(ptab_w(base + 2u));
    if (stream < 0) { return vec3<f32>(ptab_f(base + 12u)); }
    let i = stream_ix(base, ix, stream);
    return vec3<f32>(g_fib(lp, i.x), g_fib(lp, i.y), g_fib(lp, i.z));
}

fn fib_at(fib: vec3<f32>, b: vec3<f32>) -> f32 {
    return b.x * fib.x + b.y * fib.y + b.z * fib.z;
}

fn tri_uv(lp: u32, base: u32, ix: vec3<u32>) -> mat3x2<f32> {
    let stream = bitcast<i32>(ptab_w(base + 4u));
    if (stream < 0) {
        let uv = vec2<f32>(ptab_f(base + 17u), ptab_f(base + 18u));
        return mat3x2<f32>(uv, uv, uv);
    }
    let i = stream_ix(base, ix, stream);
    return mat3x2<f32>(g_uv(lp, i.x), g_uv(lp, i.y), g_uv(lp, i.z));
}

fn uv_at(uv: mat3x2<f32>, b: vec3<f32>) -> vec2<f32> {
    return b.x * uv[0] + b.y * uv[1] + b.z * uv[2];
}

// One triangle at the pixel centre: MAIN_FS with GL's varyings (perspective-correct, extrapolated on the triangle's plane).
// GL's implicit derivatives are quad differences: fwidth() of the stripe coordinate is the FINE pair (same row / column),
// the texture LOD uses the COARSE pair of the quad (here its lower-left pixel), see shading.wgsl note 6.
fn shade_tri(d: Draw, prim: u32, px: vec2<i32>, c: vec2<f32>, frag: vec2<f32>) -> vec3<f32> {
    let lp = d.a.w - GROUP_PAGE0;
    let t = tri_setup(d, prim, lp);
    if (!t.ok) { return textureLoad(bg_tex, px, 0).rgb; }
    su = sg;
    apply_look(bitcast<u32>(d.c.y));
    let b = tri_b(t, c);
    let base = d.b.x * PTAB_STRIDE;
    var si: SurfaceIn;
    si.wpos = b.x * t.v0.w + b.y * t.v1.w + b.z * t.v2.w;
    si.wnrm = tri_normal(d, lp, t.ix, b);
    if (FEAT_DETAIL || FEAT_MOTTLE) {
        si.opos = b.x * t.v0.opos + b.y * t.v1.opos + b.z * t.v2.opos;
    }
    if (su.u_use_vcol == 1) { si.col = tri_col(lp, base, t.ix, b); }
    if (FEAT_ANIM) {
        si.glow = b.x * anim_glow(d, lp, t.ix.x) + b.y * anim_glow(d, lp, t.ix.y) + b.z * anim_glow(d, lp, t.ix.z);
    }
    si.item = i32(d.b.y);
    si.front_facing = t.det > 0.0;
    si.pixel = frag;
    if (FEAT_STRIPE && su.u_stripe == 1) {
        // Evaluate both quad endpoints just as in the original shader. Reusing
        // the centre value here changes rounding of thin bands on Vulkan.
        let fib = tri_fib(lp, base, t.ix);
        si.fib = fib_at(fib, b);
        let q = vec2<i32>(px.x & ~1, px.y & ~1);
        si.fib_dx = fib_at(fib, tri_b(t, ndc_of(vec2<i32>(q.x + 1, px.y))))
                  - fib_at(fib, tri_b(t, ndc_of(vec2<i32>(q.x, px.y))));
        si.fib_dy = fib_at(fib, tri_b(t, ndc_of(vec2<i32>(px.x, q.y + 1))))
                  - fib_at(fib, tri_b(t, ndc_of(vec2<i32>(px.x, q.y))));
    }
    if (FEAT_TEX && su.u_has_tex == 1) {
        let q = vec2<i32>(px.x & ~1, px.y & ~1);
        let uv = tri_uv(lp, base, t.ix);
        si.uv = uv_at(uv, b);
        let u00 = uv_at(uv, tri_b(t, ndc_of(q)));
        si.uv_dx = uv_at(uv, tri_b(t, ndc_of(vec2<i32>(q.x + 1, q.y)))) - u00;
        si.uv_dy = uv_at(uv, tri_b(t, ndc_of(vec2<i32>(q.x, q.y + 1)))) - u00;
    }
    let o = shade_main_ex(si);
    if (o.kill) { return textureLoad(bg_tex, px, 0).rgb; }
    return o.color.rgb;
}

// Cut faces (caps.py): rgb = shaded face, a = window depth (0 = none). Avoid even touching the
// placeholder texture when no cuts are active. Both sides of the split must see the same samples.
fn cap_at(px: vec2<i32>) -> vec4<f32> {
    if (pass_info.z == 0u) { return vec4<f32>(0.0); }
    return textureLoad(cap_col, px, 0);
}

fn shade_ids(raw: SampleIds, px: vec2<i32>, cap_depth: f32) -> SampleIds {
    var ids = decode_ids(raw);
    if (cap_depth > 0.0) {
        for (var s = 0u; s < SAMPLES; s++) {
            if (cap_covers(cap_depth, load_depth(px, i32(s)))) {
                if (s < 4u) { ids.lo[s] = CAP_SAMPLE; }
                else { ids.hi[s - 4u] = CAP_SAMPLE; }
            }
        }
    }
    return ids;
}

fn in_shade_pass(d: Draw) -> bool {
    return d.a.w >= GROUP_PAGE0 && d.a.w < GROUP_PAGE0 + GROUP_PAGES && bitcast<u32>(d.c.z) == pass_info.x;
}

fn depth_proxy(z: f32) -> f32 {
    let n = frame.halves.z;
    let f = frame.halves.w;
    let fn_diff = f - n;
    if (frame.info.w == 1u) {
        return n + z * fn_diff;
    }
    // Zero-division perspective proxy: u = f - z*(f-n) is inversely proportional to linear depth d = (n*f)/u,
    // so |d_a - d_b| / min(d_a, d_b) == |u_a - u_b| / min(u_a, u_b) exactly!
    return max(f - z * fn_diff, 1e-6);
}

// 0.3% relative depth tolerance: merges smooth continuous interior mesh triangles (up to ~78 deg grazing)
// while preserving crisp 4x MSAA anti-aliasing on curved rims, silhouettes, part boundaries, and self-occlusions.
fn same_surface_depth(pa: f32, pb: f32) -> bool {
    return abs(pa - pb) <= 0.003 * min(pa, pb) + 1e-5;
}

fn majority_raw4(v: vec4<u32>) -> u32 {
    if (v.x == v.y || v.x == v.z || v.x == v.w) { return v.x; }
    if (v.y == v.z || v.y == v.w) { return v.y; }
    if (v.z == v.w) { return v.z; }
    return v.x;
}

// GL's MSAA colour buffer, resolved: single-pass smart surface-merging resolve for 4x MSAA without cut faces
// (eliminates 93-99.5% of redundant interior same-draw triangle evaluations while keeping exact 4x MSAA on
// silhouettes, inter-part/inter-material boundaries, curved rims, and self-occluding overlaps).
@fragment
fn fs_shade(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let px = vec2<i32>(frag.xy);
    let c = ndc_of(px);
    let bits = frame.info.x;
    let mask = (1u << bits) - 1u;
    let raw = raw_ids(px);
    if (pass_info.z == 0u) {
        // Fast path 1: all samples agree (uniform interior or pure backdrop)
        if (one_id(raw)) {
            if (raw.lo.x == 0u) {
                if (pass_info.y != 1u) { discard; }
                return vec4<f32>(textureLoad(bg_tex, px, 0).rgb, 1.0);
            }
            let id = decode_id(raw.lo.x);
            let d = load_draw(id >> bits);
            if (!in_shade_pass(d)) { discard; }
            return vec4<f32>(shade_tri(d, id & mask, px, c, frag.xy), 1.0);
        }
        // Fast path 2 (4x MSAA): merge same-draw continuous-depth smooth interior triangles into 1 shade
        if (SAMPLES == 4u) {
            let r0 = raw.lo.x;
            if (all(raw.lo != vec4<u32>(0u))) {
                let all_culled = all(raw.lo >= vec4<u32>(0x80000000u));
                let none_culled = all(raw.lo < vec4<u32>(0x80000000u));
                let same_bucket = (all_culled && all((raw.lo >> vec4<u32>(6u)) == vec4<u32>(r0 >> 6u)))
                               || (none_culled && all((raw.lo >> vec4<u32>(bits)) == vec4<u32>(r0 >> bits)));
                if (same_bucket) {
                    let d0 = depth_proxy(load_depth(px, 0));
                    let d1 = depth_proxy(load_depth(px, 1));
                    let d2 = depth_proxy(load_depth(px, 2));
                    let d3 = depth_proxy(load_depth(px, 3));
                    let dmin = min(min(d0, d1), min(d2, d3));
                    let dmax = max(max(d0, d1), max(d2, d3));
                    if (same_surface_depth(dmin, dmax)) {
                        let id = decode_id(majority_raw4(raw.lo));
                        let d = load_draw(id >> bits);
                        if (!in_shade_pass(d)) { discard; }
                        return vec4<f32>(shade_tri(d, id & mask, px, c, frag.xy), 1.0);
                    }
                }
            }
            let ids = decode_ids(raw);
            var bg_cnt = 0u;
            var n_grp = 0u;
            var grp_id = vec4<u32>(0u);
            var grp_slot = vec4<u32>(0u);
            var grp_samp = vec4<u32>(0u);
            var grp_cnt = vec4<u32>(0u);
            var grp_id_cnt = vec4<u32>(0u);
            var grp_dep = vec4<f32>(-1.0);
            for (var s = 0u; s < 4u; s++) {
                let id = ids.lo[s];
                if (id == 0u) {
                    bg_cnt++;
                    continue;
                }
                let sl = id >> bits;
                var dep = -1.0;
                var merged = false;
                for (var j = 0u; j < n_grp; j++) {
                    if (grp_id[j] == id) {
                        grp_cnt[j] += 1u;
                        grp_id_cnt[j] += 1u;
                        merged = true;
                        break;
                    }
                    if (grp_slot[j] == sl) {
                        // Lazy depth fetch: only load vis_depth when two different triangles share a draw slot!
                        if (grp_dep[j] < 0.0) { grp_dep[j] = depth_proxy(load_depth(px, i32(grp_samp[j]))); }
                        if (dep < 0.0) { dep = depth_proxy(load_depth(px, i32(s))); }
                        if (same_surface_depth(grp_dep[j], dep)) {
                            grp_cnt[j] += 1u;
                            let ic = countOneBits(id_mask(ids, id));
                            if (ic > grp_id_cnt[j]) {
                                grp_id[j] = id;
                                grp_samp[j] = s;
                                grp_id_cnt[j] = ic;
                                grp_dep[j] = dep;
                            }
                            merged = true;
                            break;
                        }
                    }
                }
                if (!merged) {
                    grp_id[n_grp] = id;
                    grp_slot[n_grp] = sl;
                    grp_samp[n_grp] = s;
                    grp_cnt[n_grp] = 1u;
                    grp_id_cnt[n_grp] = 1u;
                    grp_dep[n_grp] = dep;
                    n_grp++;
                }
            }
            if (n_grp == 1u && bg_cnt == 0u) {
                let id = grp_id[0];
                let d = load_draw(id >> bits);
                if (!in_shade_pass(d)) { discard; }
                return vec4<f32>(shade_tri(d, id & mask, px, c, frag.xy), 1.0);
            }
            var acc = vec3<f32>(0.0);
            var counted = 0u;
            if (bg_cnt != 0u && pass_info.y == 1u) {
                acc += textureLoad(bg_tex, px, 0).rgb * f32(bg_cnt);
                counted += bg_cnt;
            }
            for (var j = 0u; j < n_grp; j++) {
                let id = grp_id[j];
                let d = load_draw(id >> bits);
                if (!in_shade_pass(d)) { continue; }
                acc += shade_tri(d, id & mask, px, c, frag.xy) * f32(grp_cnt[j]);
                counted += grp_cnt[j];
            }
            if (counted == 0u) { discard; }
            return vec4<f32>(acc * 0.25, f32(counted) * 0.25);
        }
    }
    // General path (cut faces / 2x / 8x MSAA)
    let cc = cap_at(px);
    let ids = shade_ids(raw, px, cc.a);
    if (ids.lo.x == 0u && one_id(ids)) {
        if (pass_info.y != 1u) { discard; }
        return vec4<f32>(textureLoad(bg_tex, px, 0).rgb, 1.0);
    }
    var acc = vec3<f32>(0.0);
    var counted = 0u;
    var left = ALL_SAMPLES;
    while (left != 0u) {
        let hit = take_id(ids, &left);
        let id = hit.x;
        if (id == 0u || id == CAP_SAMPLE) {
            if (pass_info.y == 1u) {
                if (id == 0u) { acc += textureLoad(bg_tex, px, 0).rgb; }
                else { acc += q16(cc.rgb); }
                counted++;
            }
            continue;
        }
        let d = load_draw(id >> bits);
        if (!in_shade_pass(d)) { continue; }
        acc += q16(shade_tri(d, id & mask, px, c, frag.xy)) * f32(hit.y);
        counted += hit.y;
    }
    if (counted == 0u) { discard; }
    let inv = 1.0 / f32(SAMPLES);
    return vec4<f32>(acc * inv, f32(counted) * inv);
}

// ------------------------------------------------------------------------------------------------ split shaded resolve
// fs_shade runs as many shade_tri iterations per SIMD wave as its worst pixel has distinct triangles; pixels with 2..4 are the
// triangle edges of dense meshes, so most lanes idle. The split (app/gpu/shade_split.py, ANATOMY_SHADE_SPLIT) shades every
// (pixel, extra triangle) pair of the pass in a compute pass with one entry per thread and has fs_shade_x add the results:
//   cs_x_cls    per pixel: the first distinct triangle of the pass stays inline; each later one becomes an entry (pixel, id)
//               of the entry texture, one atomicAdd per nonempty workgroup on one of X_R counters (one global counter serialises);
//               xidx[pixel] = its first entry (X_NONE: its region is full, shade inline)
//   cs_x_args   per region: entry count -> cnt texture, dispatch size (x: workgroups of the fullest region, y: regions)
//   cs_x_shade  one entry per thread: q16(shade_tri(..)) into res (exactly what fs_shade computes before the weighting by count)
//   fs_shade_x  fs_shade with the same loop; the extras are res[xidx + j] * count, added in sample order: the same sum as fs_shade.
// The entry texture is split into X_R regions of equal size; tile (workgroup) t fills region t % X_R. Group 2 bindings 20.. exist per
// entry point (each pipeline's group-2 layout holds only its own).
const X_NONE: u32 = 0xffffffffu;
const X_W: u32 = 4096u;
const X_R: u32 = 16u;
const X_WG: u32 = 32u;                    // threads per workgroup of cs_x_shade
@group(2) @binding(20) var<storage, read_write> xcnt: array<atomic<u32>>;
@group(2) @binding(21) var<storage, read_write> xargs: array<u32>;
@group(2) @binding(22) var ent_w: texture_storage_2d<rg32uint, write>;
@group(2) @binding(23) var xidx_w: texture_storage_2d<r32uint, write>;
@group(2) @binding(24) var ent_r: texture_2d<u32>;
@group(2) @binding(25) var res_w: texture_storage_2d<rgba16float, write>;
@group(2) @binding(26) var xidx_r: texture_2d<u32>;
@group(2) @binding(27) var res_r: texture_2d<f32>;
@group(2) @binding(28) var cnt_w: texture_storage_2d<r32uint, write>;
@group(2) @binding(29) var cnt_r: texture_2d<u32>;

fn x_texel(i: u32) -> vec2<i32> {
    return vec2<i32>(i32(i % X_W), i32(i / X_W));
}

var<workgroup> x_wg_n: atomic<u32>;
var<workgroup> x_wg_base: u32;

@compute @workgroup_size(8, 8, 1)
fn cs_x_cls(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) li: u32,
            @builtin(workgroup_id) wg: vec3<u32>) {
    if (li == 0u) { atomicStore(&x_wg_n, 0u); }                // (do not rely on the zero-initialisation of workgroup memory)
    workgroupBarrier();
    let px = vec2<i32>(g.xy);
    let bits = frame.info.x;
    var ex_id: array<u32, SAMPLES>;
    var k = 0u;
    if (g.x < u32(frame.screen.x) && g.y < u32(frame.screen.y)) {
        let raw = raw_ids(px);
        // A cut or a pass filter can only remove triangles. If all samples agree there can be
        // no extra, so skip the cull table, cap depth tests and draw table for the whole pixel.
        if (!one_id(raw)) {
            let ids = shade_ids(raw, px, cap_at(px).a);
            var left = ALL_SAMPLES & ~id_mask(ids, 0u) & ~id_mask(ids, CAP_SAMPLE);
            var have_first = false;
            while (left != 0u) {
                let id = take_id(ids, &left).x;
                if (!in_shade_pass(load_draw(id >> bits))) { continue; }
                if (have_first) {
                    ex_id[k] = id;
                    k++;
                }
                have_first = true;
            }
        }
    }
    var off = 0u;
    if (k != 0u) { off = atomicAdd(&x_wg_n, k); }
    workgroupBarrier();
    let region = (wg.x + wg.y * 7u) % X_R;
    if (li == 0u) {
        let total = atomicLoad(&x_wg_n);
        if (total != 0u) { x_wg_base = atomicAdd(&xcnt[region], total); }
    }
    workgroupBarrier();
    if (k == 0u) { return; }
    let dims = textureDimensions(ent_w);
    let reg_n = (dims.x * dims.y) / X_R;
    let local = x_wg_base + off;
    if (local + k > reg_n) {                                  // no room for the whole pixel: fs_shade_x shades it inline
        textureStore(xidx_w, px, vec4<u32>(X_NONE, 0u, 0u, 0u));
        // The indirect dispatch clamps to reg_n. Invalidate the unused tail of a straddling
        // allocation so it cannot run an old entry against the next frame's draw table.
        for (var j = local; j < reg_n; j++) {
            textureStore(ent_w, x_texel(region * reg_n + j), vec4<u32>(0u));
        }
        return;
    }
    let first = region * reg_n + local;
    for (var j = 0u; j < k; j++) {
        textureStore(ent_w, x_texel(first + j), vec4<u32>(g.x | (g.y << 14u), ex_id[j], 0u, 0u));
    }
    textureStore(xidx_w, px, vec4<u32>(first, 0u, 0u, 0u));
}

var<workgroup> x_wg_max: atomic<u32>;

@compute @workgroup_size(16, 1, 1)
fn cs_x_args(@builtin(local_invocation_index) li: u32) {
    if (li == 0u) { atomicStore(&x_wg_max, 0u); }
    workgroupBarrier();
    let dims = textureDimensions(ent_w);
    let n = min(atomicLoad(&xcnt[li]), (dims.x * dims.y) / X_R);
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
    let dims = textureDimensions(ent_r);
    let i = region * ((dims.x * dims.y) / X_R) + j;
    let e = textureLoad(ent_r, x_texel(i), 0).xy;
    if (e.y == 0u) { return; }                                 // unused tail, shaded inline
    let bits = frame.info.x;
    let mask = (1u << bits) - 1u;
    let w_bits = e.x >> 28u;
    let px = vec2<i32>(i32(e.x & 0x3fffu), i32((e.x >> 14u) & 0x3fffu));
    let d = load_draw(e.y >> bits);
    var col = shade_tri(d, e.y & mask, px, ndc_of(px), vec2<f32>(px) + vec2<f32>(0.5));
    if (w_bits == 0u) {
        col = q16(col);
    } else {
        col *= f32(w_bits);
    }
    textureStore(res_w, x_texel(i), vec4<f32>(col, 1.0));
}

@fragment
fn fs_shade_x(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let px = vec2<i32>(frag.xy);
    let c = ndc_of(px);
    let bits = frame.info.x;
    let mask = (1u << bits) - 1u;
    let cc = cap_at(px);
    let ids = shade_ids(raw_ids(px), px, cc.a);
    if (ids.lo.x == 0u && one_id(ids)) {
        if (pass_info.y != 1u) { discard; }
        return vec4<f32>(textureLoad(bg_tex, px, 0).rgb, 1.0);
    }
    var acc = vec3<f32>(0.0);
    var counted = 0u;
    var nvalid = 0u;
    var xb = X_NONE;
    var left = ALL_SAMPLES;
    while (left != 0u) {
        let hit = take_id(ids, &left);
        let id = hit.x;
        if (id == 0u || id == CAP_SAMPLE) {
            if (pass_info.y == 1u) {
                if (id == 0u) { acc += textureLoad(bg_tex, px, 0).rgb; }
                else { acc += q16(cc.rgb); }
                counted++;
            }
            continue;
        }
        let d = load_draw(id >> bits);
        if (!in_shade_pass(d)) { continue; }
        // The classifier writes xidx only for pixels with extras. This is the first point where
        // this pass is known to have a second triangle, so every read has a current-frame writer.
        if (nvalid == 1u) { xb = textureLoad(xidx_r, px, 0).x; }
        if (xb == X_NONE) {
            acc += q16(shade_tri(d, id & mask, px, c, frag.xy)) * f32(hit.y);
        } else {
            acc += textureLoad(res_r, x_texel(xb + nvalid - 1u), 0).rgb * f32(hit.y);
        }
        nvalid++;
        counted += hit.y;
    }
    if (counted == 0u) { discard; }
    let inv = 1.0 / f32(SAMPLES);
    return vec4<f32>(acc * inv, f32(counted) * inv);
}

// ------------------------------------------------------------------------------------------------ gathers
fn flip_row(p: vec2<i32>) -> vec2<i32> {
    return vec2<i32>(p.x, i32(frame.screen.y) - 1 - p.y);
}

struct Params {
    full: vec2<u32>,
    grid: vec2<u32>,
    step: u32,
    count: u32,
    pad: vec2<u32>,
};
@group(3) @binding(60) var<uniform> prm: Params;
@group(3) @binding(61) var<storage, read> pts: array<vec2<i32>>;
@group(3) @binding(62) var<storage, read_write> outv: array<vec4<f32>>;

// One cell of the label grid (GL read_label_samples): ids and flags at the cell origin, depth and id at its centre.
// Cells are counted from the top; the origin is the cell's top-left pixel, the centre origin + step / 2 clamped.
@compute @workgroup_size(8, 8, 1)
fn cs_labels(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= prm.grid.x || g.y >= prm.grid.y) {
        return;
    }
    let origin = vec2<i32>(i32(g.x * prm.step), i32(g.y * prm.step));
    let centre = min(origin + vec2<i32>(i32(prm.step / 2u)), vec2<i32>(prm.full) - 1);
    let a = textureLoad(r_id, flip_row(origin), 0);
    let b = textureLoad(r_id, flip_row(centre), 0);
    outv[g.y * prm.grid.x + g.x] = vec4<f32>(a.x, a.y, textureLoad(r_nd, flip_row(centre), 0).w, b.x);
}

// Points (x, y from the top-left): item + 1, flags, depth, triangle id (bits of the u32).
@compute @workgroup_size(64, 1, 1)
fn cs_points(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= prm.count) {
        return;
    }
    let p = flip_row(pts[g.x]);
    let a = textureLoad(r_id, p, 0);
    outv[g.x] = vec4<f32>(a.x, a.y, textureLoad(r_nd, p, 0).w, bitcast<f32>(textureLoad(r_tri, p, 0).x));
}
