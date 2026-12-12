// Half-res geometry resolve (for AO/GI) + on-demand lazy full-res readback resolve (for pick / labels / read_*).
// Eliminates the full-res geometry pass and post_down pass during normal rendering (0.00 ms readback overhead on orbit!).

struct GeoFrame {
    vp_jit: mat4x4<f32>,         // GL_TO_WGPU_Z @ VP_jittered (un-negated Y, matches ndc_of)
    view: mat4x4<f32>,           // view matrix V
    dims: vec4<f32>,             // rw, rh, ow, oh
    proj: vec4<f32>,             // half_x, half_y, near, far
    info: vec4<u32>,             // x = ortho (0/1), y = 0, z = 0, w = 0
};

struct PartState {
    model: mat4x4<f32>,
    nmat0: vec4<f32>,
    nmat1: vec4<f32>,
    nmat2: vec4<f32>,
    mdata: vec4<u32>,             // x = item_idx, y = look_idx, z = flags (1=vis, 2=mirrored, 4=selected, 8=noclip)
};

@group(0) @binding(0) var<uniform> gf: GeoFrame;
@group(0) @binding(1) var<storage, read> compact_idx: array<u32>;
@group(0) @binding(2) var<storage, read> verts: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> block_part: array<u32>;
@group(0) @binding(4) var<storage, read> parts: array<PartState>;
@group(0) @binding(5) var vis_id: texture_2d<u32>;
@group(0) @binding(6) var vis_depth: texture_depth_2d;
@group(0) @binding(7) var<storage, read> vis_clusters: array<u32>;   // visible cluster slot -> global cluster index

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

fn oct_encode(n_in: vec3<f32>) -> u32 {
    let l1 = abs(n_in.x) + abs(n_in.y) + abs(n_in.z);
    if (l1 <= 1e-12) { return 0u; }
    var p = n_in.xy / l1;
    if (n_in.z < 0.0) {
        p = (vec2<f32>(1.0) - abs(p.yx)) * sign_nz(p);
    }
    return pack2x16snorm(p);
}

struct SurfGeo {
    ok: bool,
    n_view: vec3<f32>,
    depth: f32,
    item: u32,
    selected: u32,
};

fn eval_geo(raw_id: u32, ndc: vec2<f32>) -> SurfGeo {
    var out: SurfGeo;
    out.ok = false;
    out.n_view = vec3<f32>(0.0, 0.0, 1.0);
    out.depth = 0.0;
    out.item = 0u;
    out.selected = 0u;
    if (raw_id < 64u) { return out; }

    let prim = (raw_id & 0xffffffu) - 64u;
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

    let cl0 = gf.vp_jit * vec4<f32>(w0, 1.0);
    let cl1 = gf.vp_jit * vec4<f32>(w1, 1.0);
    let cl2 = gf.vp_jit * vec4<f32>(w2, 1.0);

    let m0 = vec3<f32>(cl0.x, cl0.y, cl0.w);
    let m1 = vec3<f32>(cl1.x, cl1.y, cl1.w);
    let m2 = vec3<f32>(cl2.x, cl2.y, cl2.w);
    let a0 = cross(m1, m2);
    let a1 = cross(m2, m0);
    let a2 = cross(m0, m1);
    let det = dot(m0, a0);
    if (abs(det) < 1e-30) { return out; }

    let rr = vec3<f32>(ndc.x, ndc.y, 1.0);
    let u = vec3<f32>(dot(rr, a0), dot(rr, a1), dot(rr, a2));
    let sum = u.x + u.y + u.z;
    if (abs(sum) < 1e-30) { return out; }
    let b = u / sum;

    let world = b.x * w0 + b.y * w1 + b.z * w2;
    let vpos = (gf.view * vec4<f32>(world, 1.0)).xyz;
    let depth = -vpos.z;
    if (!(depth > 0.0)) { return out; }

    let on0 = oct_decode(unpack2x16snorm(r0.w));
    let on1 = oct_decode(unpack2x16snorm(r1.w));
    let on2 = oct_decode(unpack2x16snorm(r2.w));
    let nmat = mat3x3<f32>(ps.nmat0.xyz, ps.nmat1.xyz, ps.nmat2.xyz);
    let wn = nmat * (b.x * on0 + b.y * on1 + b.z * on2);
    let vm = mat3x3<f32>(gf.view[0].xyz, gf.view[1].xyz, gf.view[2].xyz);
    var nv = normalize(vm * wn);
    let mirrored = (ps.mdata.z & 2u) != 0u;
    let front = (det > 0.0) != mirrored;
    // Back faces flip like the classic path, except folded LOD triangles whose vertex normals face the viewer
    // (same rule as moonshot_shade.wgsl).
    let to_eye = select(-vpos, vec3<f32>(0.0, 0.0, 1.0), gf.info.x == 1u);
    if (!front && dot(nv, to_eye) < 0.0) { nv = -nv; }

    out.ok = true;
    out.n_view = nv;
    out.depth = depth;
    out.item = ps.mdata.x;
    out.selected = select(0u, 1u, (ps.mdata.z & 4u) != 0u);
    return out;
}

// ------------------------------------------------------------------ Half-res Geometry + Depth Mip 0
@group(1) @binding(0) var out_nd_lo: texture_storage_2d<rg32uint, write>;
@group(1) @binding(1) var out_depth_lo: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_half_geo(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lo_dims = textureDimensions(out_nd_lo);
    if (gid.x >= lo_dims.x || gid.y >= lo_dims.y) { return; }
    let p = vec2<i32>(gid.xy);
    let hi_max = vec2<i32>(gf.dims.xy) - 1;
    let b = p * 2;

    // Pick representative pixel in the 2x2 block using closest-to-mean depth among foreground texels.
    var ids: array<u32, 4>;
    var zs: array<f32, 4>;
    var cnt = 0.0;
    var zsum = 0.0;
    for (var k = 0; k < 4; k++) {
        let q = min(b + vec2<i32>(k & 1, k >> 1), hi_max);
        let id = textureLoad(vis_id, q, 0).x;
        ids[k] = id;
        if (id >= 64u) {
            let z = textureLoad(vis_depth, q, 0);
            zs[k] = z;
            cnt += 1.0;
            zsum += z;
        } else {
            zs[k] = 1.0;
        }
    }
    if (cnt == 0.0) {
        textureStore(out_nd_lo, p, vec4<u32>(0u, 0u, 0u, 0u));
        textureStore(out_depth_lo, p, vec4<f32>(0.0));
        return;
    }
    let zmean = zsum / cnt;
    var best = 0;
    var bd = 1e30;
    for (var k = 0; k < 4; k++) {
        if (ids[k] >= 64u) {
            let e = abs(zs[k] - zmean);
            if (e < bd) { bd = e; best = k; }
        }
    }
    let rep_px = min(b + vec2<i32>(best & 1, best >> 1), hi_max);
    let ndc = (vec2<f32>(rep_px) + 0.5) / gf.dims.xy * 2.0 - 1.0;
    let sg = eval_geo(ids[best], ndc);
    if (!sg.ok) {
        textureStore(out_nd_lo, p, vec4<u32>(0u, 0u, 0u, 0u));
        textureStore(out_depth_lo, p, vec4<f32>(0.0));
        return;
    }
    let pk_d = (bitcast<u32>(sg.depth) & 0xfffffffcu) | u32(best);
    textureStore(out_nd_lo, p, vec4<u32>(oct_encode(sg.n_view), pk_d, 0u, 0u));
    textureStore(out_depth_lo, p, vec4<f32>(sg.depth, 0.0, 0.0, 0.0));
}

// ------------------------------------------------------------------ Lazy On-Demand Full-Res Readback Resolve
@vertex
fn vs_fsq(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

struct ReadbackOut {
    @location(0) tri: u32,
    @location(1) id: vec2<f32>,
    @location(2) nd: vec4<f32>,
};

@fragment
fn fs_readback(@builtin(position) frag: vec4<f32>) -> ReadbackOut {
    let opx = vec2<f32>(frag.xy);
    let uv = opx / gf.dims.zw;
    let ipx = clamp(vec2<i32>(floor(uv * gf.dims.xy)), vec2<i32>(0), vec2<i32>(gf.dims.xy) - 1);
    let raw = textureLoad(vis_id, ipx, 0).x;
    var o: ReadbackOut;
    o.tri = 0u;
    o.id = vec2<f32>(0.0, 0.0);
    o.nd = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (raw < 64u) { return o; }
    let ndc = uv * 2.0 - 1.0;
    let sg = eval_geo(raw, ndc);
    if (!sg.ok) { return o; }
    // Moonshot triangle id: global cluster index * 64 + triangle in the cluster, plus one (0 = background). The gather
    // writes each visible cluster's 64 triangles at slot * 64, so the slot is the primitive number / 64.
    let prim = (raw & 0xffffffu) - 64u;
    o.tri = vis_clusters[prim >> 6u] * 64u + (prim & 63u) + 1u;
    o.id = vec2<f32>(f32(sg.item + 1u), f32(sg.selected));
    o.nd = vec4<f32>(sg.n_view, sg.depth);
    return o;
}
