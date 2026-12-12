// GPU-driven LOD selection, frustum/clip/normal-cone/2-phase Hi-Z occlusion culling,
// Hi-Z pyramid builder, and compact index gather for the wgpu whole-body atlas.

struct CullUniforms {
    vp: mat4x4<f32>,
    prev_vp: mat4x4<f32>,
    frustum: array<vec4<f32>, 6>,
    clip0: vec4<f32>,
    clip1: vec4<f32>,
    clip2: vec4<f32>,
    clip_info: vec4<i32>,          // xyz = clip_on, w = clip_mode
    eye_focal: vec4<f32>,          // xyz = eye, w = inv_focal_px = 2 / (proj[1][1] * H)
    lod_params: vec4<f32>,         // x = err_px_opaque, y = err_px_ghost, z = near, w = prev_hiz_valid
    hiz_info: vec4<u32>,           // x = hiz_w, y = hiz_h, z = hiz_mips, w = n_structs
    caps: vec4<u32>,               // x = max_cidx_tris, y = max_vis_clusters, z = max_jobs, w = flags
    ghost_pad: vec4<f32>,          // x = ghost_alpha, y = err_px_trans_nonghost, z = 0, w = 0
};

struct StructState {
    st0: vec4<f32>,
    st1: vec4<f32>,
};

struct StructGpu {
    bmin_a0: vec4<f32>,            // xyz = bmin, w = alpha_min
    bmax_a1: vec4<f32>,            // xyz = bmax, w = alpha_max
    lod_cf0: vec4<u32>,            // lod_cfirst[0..3]
    lod_cf4_cc0: vec4<u32>,        // lod_cfirst[4..5], lod_ccount[0..1]
    lod_cc2: vec4<u32>,            // lod_ccount[2..5]
    lod_e0: vec4<f32>,             // lod_err[0..3]
    lod_e4_meta: vec4<u32>,        // x = f32 err4, y = f32 err5, z = meta_flags, w = lod0_tris
};

struct ClusterGpu {
    center_rad: vec4<f32>,         // xyz = center, w = radius
    half_cone: vec4<u32>,          // xyz = f32 half, w = snorm8x4 cone (ax, ay, az, cutoff)
    cmeta: vec4<u32>,              // x = first_tri, y = count|(sid<<8)|(closed<<24), z = v_base, w = flags (bit0=u32)
};

// Indirect args + atomic counters (352 bytes, cleared to 0 at start of every frame)
struct CullCtrl {
    // 0: op_job_dispatch (3 u32 + 1 pad)
    op_job_disp: vec4<u32>,
    // 16: tr_job_dispatch
    tr_job_disp: vec4<u32>,
    // 32: mk_job_dispatch
    mk_job_disp: vec4<u32>,
    // 48: p1_gather_dispatch
    p1_gather_disp: vec4<u32>,
    // 64: p1_draw_args (DrawIndexedIndirect = 5 u32, padded to 8 u32 = 32 B)
    p1_draw_count: u32, p1_draw_inst: u32, p1_draw_first: u32, p1_draw_basev: i32,
    p1_draw_first_inst: u32, _p1a: u32, _p1b: u32, _p1c: u32,
    // 96: p2_cull_dispatch
    p2_cull_disp: vec4<u32>,
    // 112: p2_gather_dispatch
    p2_gather_disp: vec4<u32>,
    // 128: p2_draw_args (32 B)
    p2_draw_count: u32, p2_draw_inst: u32, p2_draw_first: u32, p2_draw_basev: i32,
    p2_draw_first_inst: u32, _p2a: u32, _p2b: u32, _p2c: u32,
    // 160: tr_gather_dispatch
    tr_gather_disp: vec4<u32>,
    // 176: tr_draw_args (32 B)
    tr_draw_count: u32, tr_draw_inst: u32, tr_draw_first: u32, tr_draw_basev: i32,
    tr_draw_first_inst: u32, _tra: u32, _trb: u32, _trc: u32,
    // 208: mk_gather_dispatch
    mk_gather_disp: vec4<u32>,
    // 224: mk_draw_args (32 B)
    mk_draw_count: u32, mk_draw_inst: u32, mk_draw_first: u32, mk_draw_basev: i32,
    mk_draw_first_inst: u32, _mka: u32, _mkb: u32, _mkc: u32,
    // 256: atomic counters (16 u32 = 64 B)
    op_jobs: atomic<u32>,
    tr_jobs: atomic<u32>,
    mk_jobs: atomic<u32>,
    p1_vis: atomic<u32>,
    p1_tris: atomic<u32>,
    p2_cand: atomic<u32>,
    p2_vis: atomic<u32>,
    p2_tris: atomic<u32>,
    tr_vis: atomic<u32>,
    tr_tris: atomic<u32>,
    mk_vis: atomic<u32>,
    mk_tris: atomic<u32>,
    overflow: atomic<u32>,
    _c0: u32, _c1: u32, _c2: u32,
};

fn grid2d(n: u32) -> vec4<u32> {
    if (n == 0u) {
        return vec4<u32>(0u, 0u, 0u, 0u);
    }
    let x = min(n, 32768u);
    let y = (n + 32767u) / 32768u;
    return vec4<u32>(x, y, 1u, n);
}

fn aabb_outside_frustum(center: vec3<f32>, half: vec3<f32>, u: CullUniforms) -> bool {
    for (var i = 0u; i < 6u; i++) {
        let p = u.frustum[i];
        let d = dot(p.xyz, center) + p.w + dot(abs(p.xyz), half);
        if (d < -1e-5) {
            return true;
        }
    }
    return false;
}

// Returns 0 = wholly kept, 1 = straddles clip, 2 = wholly clipped away
fn aabb_clip_status(center: vec3<f32>, half: vec3<f32>, u: CullUniforms, noclip: bool) -> u32 {
    if (noclip) { return 0u; }
    let n_on = u.clip_info.x + u.clip_info.y + u.clip_info.z;
    if (n_on == 0) { return 0u; }

    var all_cut_corner = true;
    var any_cut_corner = false;
    var any_cut_union = false;
    var all_kept_union = true;

    for (var i = 0; i < 3; i++) {
        let on = select(select(u.clip_info.z, u.clip_info.y, i == 1), u.clip_info.x, i == 0);
        if (on == 0) { continue; }
        let pl = select(select(u.clip2, u.clip1, i == 1), u.clip0, i == 0);
        let c = dot(pl.xyz, center) + pl.w;
        let r = dot(abs(pl.xyz), half);
        let max_v = c + r;   // > 0 means some point kept by this plane
        let min_v = c - r;   // < 0 means some point cut by this plane
        if (max_v < -1e-5) {
            any_cut_union = true;
        } else {
            all_cut_corner = false;
        }
        if (min_v < 1e-5) {
            all_kept_union = false;
            any_cut_corner = true;
        }
    }
    if (u.clip_info.w == 1) {
        // Corner cut: removed only where ALL active planes are < 0
        if (all_cut_corner) { return 2u; }
        if (any_cut_corner) { return 1u; }
        return 0u;
    }
    // Union cut: removed where ANY active plane is < 0
    if (any_cut_union) { return 2u; }
    if (all_kept_union) { return 0u; }
    return 1u;
}

fn cluster_backfacing(cl: ClusterGpu, eye: vec3<f32>) -> bool {
    let cone = unpack4x8snorm(cl.half_cone.w);
    let cutoff = cone.w;
    if (cutoff >= 0.98) { return false; }
    let d = cl.center_rad.xyz - eye;
    let dist = length(d);
    let rad = cl.center_rad.w;
    if (dist <= rad) { return false; }
    let axis = normalize(cone.xyz);
    return dot(d, axis) > cutoff * dist + rad;
}

// Conservative Hi-Z occlusion test: returns true if cluster AABB is 100% behind depth pyramid.
fn aabb_hiz_occluded(center: vec3<f32>, half: vec3<f32>, vp: mat4x4<f32>, hiz: texture_2d<f32>,
                     hiz_info: vec4<u32>, require_inside: bool) -> bool {
    var min_x = 1e9;
    var max_x = -1e9;
    var min_y = 1e9;
    var max_y = -1e9;
    var min_z = 1.0;

    for (var k = 0u; k < 8u; k++) {
        let sx = select(-1.0, 1.0, (k & 1u) != 0u);
        let sy = select(-1.0, 1.0, (k & 2u) != 0u);
        let sz = select(-1.0, 1.0, (k & 4u) != 0u);
        let p = center + vec3<f32>(sx, sy, sz) * half;
        let c = vp * vec4<f32>(p, 1.0);
        if (c.w <= 1e-6 || c.z <= 0.0) {
            return false; // touches or behind near plane -> conservatively visible
        }
        let inv_w = 1.0 / c.w;
        let nx = c.x * inv_w;
        let ny = c.y * inv_w;
        let nz = c.z * inv_w;
        min_x = min(min_x, nx);
        max_x = max(max_x, nx);
        min_y = min(min_y, ny);
        max_y = max(max_y, ny);
        min_z = min(min_z, nz);
    }

    if (require_inside) {
        if (min_x <= -0.999 || max_x >= 0.999 || min_y <= -0.999 || max_y >= 0.999) {
            return false;
        }
    }

    let u0 = clamp(min_x * 0.5 + 0.5, 0.0, 1.0);
    let u1 = clamp(max_x * 0.5 + 0.5, 0.0, 1.0);
    let v0 = clamp(0.5 - max_y * 0.5, 0.0, 1.0);
    let v1 = clamp(0.5 - min_y * 0.5, 0.0, 1.0);

    let hw = f32(hiz_info.x);
    let hh = f32(hiz_info.y);
    let px0 = i32(floor(u0 * hw));
    let px1 = i32(floor(u1 * hw));
    let py0 = i32(floor(v0 * hh));
    let py1 = i32(floor(v1 * hh));
    let span = f32(max(max(px1 - px0, py1 - py0), 1));
    let mip = min(u32(ceil(log2(span))), hiz_info.z - 1u);

    let mdims = vec2<i32>(textureDimensions(hiz, i32(mip)));
    let tx0 = clamp(px0 >> mip, 0, mdims.x - 1);
    let tx1 = clamp(px1 >> mip, 0, mdims.x - 1);
    let ty0 = clamp(py0 >> mip, 0, mdims.y - 1);
    let ty1 = clamp(py1 >> mip, 0, mdims.y - 1);

    let d00 = textureLoad(hiz, vec2<i32>(tx0, ty0), i32(mip)).r;
    let d10 = textureLoad(hiz, vec2<i32>(tx1, ty0), i32(mip)).r;
    let d01 = textureLoad(hiz, vec2<i32>(tx0, ty1), i32(mip)).r;
    let d11 = textureLoad(hiz, vec2<i32>(tx1, ty1), i32(mip)).r;
    let max_d = max(max(d00, d10), max(d01, d11));
    return min_z > max_d + 2e-5;
}

// --- SECTION: SELECT_STRUCTS ---
@group(0) @binding(0) var<uniform> cull_u: CullUniforms;
@group(0) @binding(1) var<storage, read> states: array<StructState>;
@group(0) @binding(2) var<storage, read> structs: array<StructGpu>;
@group(0) @binding(3) var<storage, read_write> ctrl: CullCtrl;
@group(0) @binding(4) var<storage, read_write> op_jobs: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> tr_jobs: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> mk_jobs: array<vec4<u32>>;

fn get_lod_cf(s: StructGpu, k: u32) -> u32 {
    switch k {
        case 0u: { return s.lod_cf0.x; }
        case 1u: { return s.lod_cf0.y; }
        case 2u: { return s.lod_cf0.z; }
        case 3u: { return s.lod_cf0.w; }
        case 4u: { return s.lod_cf4_cc0.x; }
        default: { return s.lod_cf4_cc0.y; }
    }
}

fn get_lod_cc(s: StructGpu, k: u32) -> u32 {
    switch k {
        case 0u: { return s.lod_cf4_cc0.z; }
        case 1u: { return s.lod_cf4_cc0.w; }
        case 2u: { return s.lod_cc2.x; }
        case 3u: { return s.lod_cc2.y; }
        case 4u: { return s.lod_cc2.z; }
        default: { return s.lod_cc2.w; }
    }
}

fn get_lod_err(s: StructGpu, k: u32) -> f32 {
    switch k {
        case 0u: { return s.lod_e0.x; }
        case 1u: { return s.lod_e0.y; }
        case 2u: { return s.lod_e0.z; }
        case 3u: { return s.lod_e0.w; }
        case 4u: { return bitcast<f32>(s.lod_e4_meta.x); }
        default: { return bitcast<f32>(s.lod_e4_meta.y); }
    }
}

struct StructSel {
    op_cf: u32,
    op_cc: u32,                    // 0 -> no opaque work
    tr_cf: u32,
    tr_cc: u32,                    // 0 -> no transparent work
    mk_cf: u32,
    mk_cc: u32,                    // 0 -> not selected
    jflags_op: u32,
    jflags_tr: u32,
};

fn select_struct(sid: u32) -> StructSel {
    var s = StructSel(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    let sg = structs[sid];
    if ((sg.lod_e4_meta.z & 2u) == 0u) { return s; }

    let st = states[sid];
    let flags = i32(st.st0.a + 0.5);
    if ((flags & 1) == 0) { return s; } // hidden

    let bmin = sg.bmin_a0.xyz;
    let bmax = sg.bmax_a1.xyz;
    let center = (bmin + bmax) * 0.5;
    let half = (bmax - bmin) * 0.5;

    if (aabb_outside_frustum(center, half, cull_u)) { return s; }
    let noclip = (flags & 64) != 0;
    let clip_stat = aabb_clip_status(center, half, cull_u, noclip);
    if (clip_stat == 2u) { return s; }

    let opacity = st.st1.r;
    let a0 = sg.bmin_a0.w * opacity;
    let a1 = sg.bmax_a1.w * opacity;
    var lo_a = min(a0, a1);
    var hi_a = max(a0, a1);
    let is_ghost = (flags & 2) != 0;
    if (is_ghost) {
        let ga = cull_u.ghost_pad.x;
        lo_a = min(lo_a, ga);
        hi_a = min(hi_a, ga);
    }
    let may_opaque = !(hi_a < 0.9949);
    let may_trans = !(lo_a >= 0.9951);
    let is_sel = ((flags & 4) != 0) && ((cull_u.caps.w & 8u) != 0u);

    // Distance from camera to nearest point of structure AABB
    let eye = cull_u.eye_focal.xyz;
    let near = cull_u.lod_params.z;
    let closest = clamp(eye, bmin, bmax);
    let dist = max(length(eye - closest), near);
    let px_world = dist * cull_u.eye_focal.w;
    let lod_enabled = (cull_u.caps.w & 4u) != 0u;

    var lod_op = 0u;
    if (lod_enabled && may_opaque) {
        let lim = cull_u.lod_params.x * px_world;
        for (var k = 1u; k < 6u; k++) {
            if (get_lod_err(sg, k) <= lim) { lod_op = k; }
        }
    }
    // Ghosted structures (alpha ~0.1) tolerate a coarser LOD
    var lod_tr = 0u;
    if (lod_enabled && may_trans) {
        let px_tol = select(cull_u.ghost_pad.y, cull_u.lod_params.y, is_ghost);
        let lim = px_tol * px_world;
        for (var k = 1u; k < 6u; k++) {
            if (get_lod_err(sg, k) <= lim) { lod_tr = k; }
        }
    }

    // Back faces of a closed mesh show when the eye (or the near plane) is inside it: no cone culling then.
    let m = vec3<f32>(2.0 * near);
    let eye_inside = all(eye >= bmin - m) && all(eye <= bmax + m);
    let is_closed = (sg.lod_e4_meta.z & 1u) != 0u;
    // Job flags: bit0 = can_cone_cull (opaque), bit1 = straddles clip, bit2 = noclip
    let can_cone_op = select(0u, 1u, is_closed && clip_stat == 0u && !eye_inside);
    s.jflags_op = can_cone_op | select(0u, 2u, clip_stat == 1u) | select(0u, 4u, noclip);
    s.jflags_tr = 1u | select(0u, 2u, clip_stat == 1u) | select(0u, 4u, noclip);
    if (may_opaque) {
        s.op_cf = get_lod_cf(sg, lod_op);
        s.op_cc = get_lod_cc(sg, lod_op);
    }
    if (may_trans) {
        s.tr_cf = get_lod_cf(sg, lod_tr);
        s.tr_cc = get_lod_cc(sg, lod_tr);
    }
    if (is_sel) {
        s.mk_cf = get_lod_cf(sg, lod_op);
        s.mk_cc = get_lod_cc(sg, lod_op);
    }
    return s;
}

fn n_jobs(cc: u32) -> u32 {
    return (cc + 63u) / 64u;
}

var<workgroup> wg_jobs: array<vec4<u32>, 256>;

// One workgroup walks all structures in sid order and writes jobs at scanned offsets, so every job list
// (and the transparent draw order built from it) is deterministic and follows structure order like OpenGL.
@compute @workgroup_size(256)
fn cs_select_structs(@builtin(local_invocation_id) lid: vec3<u32>) {
    let n = cull_u.hiz_info.w;
    let per = (n + 255u) / 256u;
    let s0 = lid.x * per;
    var cnt = vec4<u32>(0u);
    for (var k = 0u; k < per; k++) {
        let sid = s0 + k;
        if (sid < n) {
            let s = select_struct(sid);
            cnt += vec4<u32>(n_jobs(s.op_cc), n_jobs(s.tr_cc), n_jobs(s.mk_cc), 0u);
        }
    }
    wg_jobs[lid.x] = cnt;
    workgroupBarrier();
    for (var off = 1u; off < 256u; off = off << 1u) {
        var v = wg_jobs[lid.x];
        if (lid.x >= off) { v += wg_jobs[lid.x - off]; }
        workgroupBarrier();
        wg_jobs[lid.x] = v;
        workgroupBarrier();
    }
    var base = wg_jobs[lid.x] - cnt;
    let cap = cull_u.caps.z;
    for (var k = 0u; k < per; k++) {
        let sid = s0 + k;
        if (sid < n) {
            let s = select_struct(sid);
            for (var off = 0u; off < s.op_cc; off += 64u) {
                if (base.x < cap) { op_jobs[base.x] = vec4<u32>(s.op_cf + off, min(64u, s.op_cc - off), sid, s.jflags_op); }
                base.x += 1u;
            }
            for (var off = 0u; off < s.tr_cc; off += 64u) {
                if (base.y < cap) { tr_jobs[base.y] = vec4<u32>(s.tr_cf + off, min(64u, s.tr_cc - off), sid, s.jflags_tr); }
                base.y += 1u;
            }
            for (var off = 0u; off < s.mk_cc; off += 64u) {
                if (base.z < cap) { mk_jobs[base.z] = vec4<u32>(s.mk_cf + off, min(64u, s.mk_cc - off), sid, s.jflags_op); }
                base.z += 1u;
            }
        }
    }
    if (lid.x == 255u) {
        let tot = wg_jobs[255u];
        if (tot.x > cap || tot.y > cap || tot.z > cap) { atomicAdd(&ctrl.overflow, 1u); }
        let oj = min(tot.x, cap);
        let tj = min(tot.y, cap);
        let mj = min(tot.z, cap);
        atomicStore(&ctrl.op_jobs, oj);
        atomicStore(&ctrl.tr_jobs, tj);
        atomicStore(&ctrl.mk_jobs, mj);
        ctrl.op_job_disp = grid2d(oj);
        ctrl.tr_job_disp = grid2d(tj);
        ctrl.mk_job_disp = grid2d(mj);
    }
}

// --- SECTION: LANE_SCAN ---
// Deterministic compaction, shared by the opaque phase 1, phase 2 and transparent culls: each 64-lane workgroup
// scans its own survivors (lane_scan), one workgroup then scans the per-group sums (SCAN), and a scatter writes
// every survivor at its exclusive offset. The draw order is the job order (structure order) every frame, as in
// OpenGL, so depth ties and blending resolve identically from frame to frame instead of following atomics.
var<workgroup> wg_lane: array<vec4<u32>, 64>;

// Inclusive prefix sum of `mine` over the 64 lanes; returns the exclusive sum, wg_lane[63] holds the total.
fn lane_scan(lane: u32, mine: vec4<u32>) -> vec4<u32> {
    wg_lane[lane] = mine;
    workgroupBarrier();
    for (var off = 1u; off < 64u; off = off << 1u) {
        var v = wg_lane[lane];
        if (lane >= off) { v += wg_lane[lane - off]; }
        workgroupBarrier();
        wg_lane[lane] = v;
        workgroupBarrier();
    }
    return wg_lane[lane] - mine;
}

// Lane record: ~0 = culled; bit31 = deferred to phase 2 (low bits = candidate offset); else vis | tri << 8.
fn lane_record(mine: vec4<u32>, excl: vec4<u32>) -> u32 {
    if (mine.x > 0u) { return excl.x | (excl.y << 8u); }
    if (mine.z > 0u) { return 0x80000000u | excl.z; }
    return 0xFFFFFFFFu;
}

// --- SECTION: CULL_P1 ---
@group(0) @binding(0) var<uniform> cull_u: CullUniforms;
@group(0) @binding(1) var<storage, read> clusters: array<ClusterGpu>;
@group(0) @binding(2) var<storage, read> op_jobs: array<vec4<u32>>;
@group(0) @binding(3) var prev_hiz: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> ctrl: CullCtrl;
@group(0) @binding(5) var<storage, read_write> vis_list: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> p2_cands: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> lane_local: array<u32>;
@group(0) @binding(8) var<storage, read_write> job_sums: array<vec4<u32>>;

@compute @workgroup_size(64)
fn cs_cull_p1(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let job_idx = wid.y * 32768u + wid.x;
    let total_jobs = min(atomicLoad(&ctrl.op_jobs), cull_u.caps.z);
    var mine = vec4<u32>(0u); // (visible, tris, deferred, 0)
    if (job_idx < total_jobs) {
        let job = op_jobs[job_idx];
        if (lid.x < job.y) {
            let jflags = job.w;
            let cl = clusters[job.x + lid.x];
            let center = cl.center_rad.xyz;
            let half = vec3<f32>(bitcast<f32>(cl.half_cone.x), bitcast<f32>(cl.half_cone.y), bitcast<f32>(cl.half_cone.z));
            var alive = !aabb_outside_frustum(center, half, cull_u);
            if (alive && (jflags & 2u) != 0u) {
                if (aabb_clip_status(center, half, cull_u, false) == 2u) { alive = false; }
            }
            let cone_on = (cull_u.caps.w & 2u) != 0u;
            if (alive && cone_on && (jflags & 1u) != 0u) {
                if (cluster_backfacing(cl, cull_u.eye_focal.xyz)) { alive = false; }
            }
            if (alive) {
                let hiz_on = ((cull_u.caps.w & 1u) != 0u) && (cull_u.lod_params.w > 0.5);
                if (hiz_on && aabb_hiz_occluded(center, half, cull_u.prev_vp, prev_hiz, cull_u.hiz_info, true)) {
                    mine = vec4<u32>(0u, 0u, 1u, 0u);
                } else {
                    mine = vec4<u32>(1u, cl.cmeta.y & 0xFFu, 0u, 0u);
                }
            }
        }
    }
    let excl = lane_scan(lid.x, mine);
    if (job_idx < total_jobs) {
        lane_local[job_idx * 64u + lid.x] = lane_record(mine, excl);
        if (lid.x == 63u) {
            job_sums[job_idx] = wg_lane[63u];
        }
    }
}

@compute @workgroup_size(64)
fn cs_scatter_p1(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let job_idx = wid.y * 32768u + wid.x;
    let total_jobs = min(atomicLoad(&ctrl.op_jobs), cull_u.caps.z);
    if (job_idx >= total_jobs) { return; }
    let loc = lane_local[job_idx * 64u + lid.x];
    if (loc == 0xFFFFFFFFu) { return; }
    let job = op_jobs[job_idx];
    let cid = job.x + lid.x;
    let base = job_sums[job_idx];
    if ((loc & 0x80000000u) != 0u) {
        let pslot = base.z + (loc & 0xFFu);
        if (pslot < cull_u.caps.y) {
            p2_cands[pslot] = vec2<u32>(cid, job.w);
        }
        return;
    }
    let vslot = base.x + (loc & 0xFFu);
    let tri_out = base.y + (loc >> 8u);
    let tri_count = clusters[cid].cmeta.y & 0xFFu;
    if (vslot < cull_u.caps.y && tri_out + tri_count <= cull_u.caps.x) {
        vis_list[vslot] = vec2<u32>(cid, tri_out);
    }
}

// --- SECTION: CULL_P2 ---
// Phase-2 candidates are processed in groups of 64 in their (deterministic) phase-1 order.
@group(0) @binding(0) var<uniform> cull_u: CullUniforms;
@group(0) @binding(1) var<storage, read> clusters: array<ClusterGpu>;
@group(0) @binding(2) var<storage, read> p2_cands: array<vec2<u32>>;
@group(0) @binding(3) var cur_hiz: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> ctrl: CullCtrl;
@group(0) @binding(5) var<storage, read_write> vis_list: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> lane_local: array<u32>;
@group(0) @binding(7) var<storage, read_write> job_sums: array<vec4<u32>>;

@compute @workgroup_size(64)
fn cs_cull_p2(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let grp = wid.y * 32768u + wid.x;
    let idx = grp * 64u + lid.x;
    let total = min(atomicLoad(&ctrl.p2_cand), cull_u.caps.y);
    var mine = vec4<u32>(0u);
    if (idx < total) {
        let cl = clusters[p2_cands[idx].x];
        let center = cl.center_rad.xyz;
        let half = vec3<f32>(bitcast<f32>(cl.half_cone.x), bitcast<f32>(cl.half_cone.y), bitcast<f32>(cl.half_cone.z));
        if (!aabb_hiz_occluded(center, half, cull_u.vp, cur_hiz, cull_u.hiz_info, false)) {
            mine = vec4<u32>(1u, cl.cmeta.y & 0xFFu, 0u, 0u);
        }
    }
    let excl = lane_scan(lid.x, mine);
    if (grp < (total + 63u) / 64u) {
        lane_local[idx] = lane_record(mine, excl);
        if (lid.x == 63u) {
            job_sums[grp] = wg_lane[63u];
        }
    }
}

@compute @workgroup_size(64)
fn cs_scatter_p2(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let grp = wid.y * 32768u + wid.x;
    let idx = grp * 64u + lid.x;
    let total = min(atomicLoad(&ctrl.p2_cand), cull_u.caps.y);
    if (idx >= total) { return; }
    let loc = lane_local[idx];
    if (loc == 0xFFFFFFFFu) { return; }
    let cid = p2_cands[idx].x;
    let base = job_sums[grp];
    let vslot = base.x + (loc & 0xFFu);
    let tri_out = base.y + (loc >> 8u);
    let tri_count = clusters[cid].cmeta.y & 0xFFu;
    if (vslot < cull_u.caps.y && tri_out + tri_count <= cull_u.caps.x) {
        vis_list[vslot] = vec2<u32>(cid, tri_out);
    }
}

// --- SECTION: CULL_TRANS ---
@group(0) @binding(0) var<uniform> cull_u: CullUniforms;
@group(0) @binding(1) var<storage, read> clusters: array<ClusterGpu>;
@group(0) @binding(2) var<storage, read> tr_jobs: array<vec4<u32>>;
@group(0) @binding(3) var cur_hiz: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> ctrl: CullCtrl;
@group(0) @binding(5) var<storage, read_write> vis_list: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> lane_local: array<u32>;
@group(0) @binding(7) var<storage, read_write> job_sums: array<vec4<u32>>;

@compute @workgroup_size(64)
fn cs_cull_trans(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let job_idx = wid.y * 32768u + wid.x;
    let total_jobs = min(atomicLoad(&ctrl.tr_jobs), cull_u.caps.z);
    var mine = vec4<u32>(0u);
    if (job_idx < total_jobs) {
        let job = tr_jobs[job_idx];
        if (lid.x < job.y) {
            let jflags = job.w;
            let cl = clusters[job.x + lid.x];
            let center = cl.center_rad.xyz;
            let half = vec3<f32>(bitcast<f32>(cl.half_cone.x), bitcast<f32>(cl.half_cone.y), bitcast<f32>(cl.half_cone.z));
            var alive = !aabb_outside_frustum(center, half, cull_u);
            if (alive && (jflags & 2u) != 0u) {
                if (aabb_clip_status(center, half, cull_u, false) == 2u) { alive = false; }
            }
            // The transparent pipeline culls back faces, so the normal cone test is exact-conservative here.
            let cone_on = (cull_u.caps.w & 2u) != 0u;
            if (alive && cone_on && cluster_backfacing(cl, cull_u.eye_focal.xyz)) {
                alive = false;
            }
            let hiz_on = (cull_u.caps.w & 1u) != 0u;
            if (alive && hiz_on && aabb_hiz_occluded(center, half, cull_u.vp, cur_hiz, cull_u.hiz_info, false)) {
                alive = false;
            }
            if (alive) {
                mine = vec4<u32>(1u, cl.cmeta.y & 0xFFu, 0u, 0u);
            }
        }
    }
    let excl = lane_scan(lid.x, mine);
    if (job_idx < total_jobs) {
        lane_local[job_idx * 64u + lid.x] = lane_record(mine, excl);
        if (lid.x == 63u) {
            job_sums[job_idx] = wg_lane[63u];
        }
    }
}

@compute @workgroup_size(64)
fn cs_scatter_trans(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let job_idx = wid.y * 32768u + wid.x;
    let total_jobs = min(atomicLoad(&ctrl.tr_jobs), cull_u.caps.z);
    if (job_idx >= total_jobs) { return; }
    let loc = lane_local[job_idx * 64u + lid.x];
    if (loc == 0xFFFFFFFFu) { return; }
    let cid = tr_jobs[job_idx].x + lid.x;
    let base = job_sums[job_idx];
    let vslot = base.x + (loc & 0xFFu);
    let tri_out = base.y + (loc >> 8u);
    let tri_count = clusters[cid].cmeta.y & 0xFFu;
    if (vslot < cull_u.caps.y && tri_out + tri_count <= cull_u.caps.x) {
        vis_list[vslot] = vec2<u32>(cid, tri_out);
    }
}

// --- SECTION: SCAN ---
// One workgroup turns per-group (vis, tris, deferred) sums into exclusive bases and writes the pass's counters,
// gather dispatch and indirect draw args. scan_mode.x: 0 = opaque phase 1, 1 = phase 2, 2 = transparent.
@group(0) @binding(0) var<uniform> cull_u: CullUniforms;
@group(0) @binding(1) var<uniform> scan_mode: vec4<u32>;
@group(0) @binding(2) var<storage, read_write> ctrl: CullCtrl;
@group(0) @binding(3) var<storage, read_write> job_sums: array<vec4<u32>>;

var<workgroup> wg_job: array<vec4<u32>, 256>;
var<workgroup> wg_n: u32;

@compute @workgroup_size(256)
fn cs_scan(@builtin(local_invocation_id) lid: vec3<u32>) {
    let mode = scan_mode.x;
    if (lid.x == 0u) {
        var n = 0u;
        if (mode == 0u) {
            n = min(atomicLoad(&ctrl.op_jobs), cull_u.caps.z);
        } else if (mode == 1u) {
            n = (min(atomicLoad(&ctrl.p2_cand), cull_u.caps.y) + 63u) / 64u;
        } else {
            n = min(atomicLoad(&ctrl.tr_jobs), cull_u.caps.z);
        }
        wg_n = n;
    }
    let n = workgroupUniformLoad(&wg_n);
    let per = (n + 255u) / 256u;
    let j0 = lid.x * per;
    var acc = vec4<u32>(0u);
    for (var k = 0u; k < per; k++) {
        let j = j0 + k;
        if (j < n) { acc += job_sums[j]; }
    }
    wg_job[lid.x] = acc;
    workgroupBarrier();
    for (var off = 1u; off < 256u; off = off << 1u) {
        var v = wg_job[lid.x];
        if (lid.x >= off) { v += wg_job[lid.x - off]; }
        workgroupBarrier();
        wg_job[lid.x] = v;
        workgroupBarrier();
    }
    var base = wg_job[lid.x] - acc;
    for (var k = 0u; k < per; k++) {
        let j = j0 + k;
        if (j < n) {
            let s = job_sums[j];
            job_sums[j] = base;
            base += s;
        }
    }
    if (lid.x == 255u) {
        let tot = wg_job[255u];
        if (tot.x > cull_u.caps.y || tot.y > cull_u.caps.x || tot.z > cull_u.caps.y) { atomicAdd(&ctrl.overflow, 1u); }
        let nv = min(tot.x, cull_u.caps.y);
        let nt = min(tot.y, cull_u.caps.x);
        let args = select(vec4<u32>(0u), vec4<u32>(nt * 3u, 1u, 0u, 0u), nt > 0u);
        if (mode == 0u) {
            let nc = min(tot.z, cull_u.caps.y);
            atomicStore(&ctrl.p1_vis, nv);
            atomicStore(&ctrl.p1_tris, nt);
            atomicStore(&ctrl.p2_cand, nc);
            ctrl.p1_gather_disp = grid2d(nv);
            ctrl.p1_draw_count = args.x;
            ctrl.p1_draw_inst = args.y;
            ctrl.p1_draw_first = 0u;
            ctrl.p1_draw_basev = 0;
            ctrl.p1_draw_first_inst = 0u;
            ctrl.p2_cull_disp = grid2d((nc + 63u) / 64u);
        } else if (mode == 1u) {
            atomicStore(&ctrl.p2_vis, nv);
            atomicStore(&ctrl.p2_tris, nt);
            ctrl.p2_gather_disp = grid2d(nv);
            ctrl.p2_draw_count = args.x;
            ctrl.p2_draw_inst = args.y;
            ctrl.p2_draw_first = 0u;
            ctrl.p2_draw_basev = 0;
            ctrl.p2_draw_first_inst = 0u;
        } else {
            atomicStore(&ctrl.tr_vis, nv);
            atomicStore(&ctrl.tr_tris, nt);
            ctrl.tr_gather_disp = grid2d(nv);
            ctrl.tr_draw_count = args.x;
            ctrl.tr_draw_inst = args.y;
            ctrl.tr_draw_first = 0u;
            ctrl.tr_draw_basev = 0;
            ctrl.tr_draw_first_inst = 0u;
        }
    }
}

// --- SECTION: CULL_MASK ---
@group(0) @binding(0) var<uniform> cull_u: CullUniforms;
@group(0) @binding(1) var<storage, read> clusters: array<ClusterGpu>;
@group(0) @binding(2) var<storage, read> mk_jobs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> ctrl: CullCtrl;
@group(0) @binding(4) var<storage, read_write> vis_list: array<vec2<u32>>;

@compute @workgroup_size(64)
fn cs_cull_mask(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let job_idx = wid.y * 32768u + wid.x;
    let total_jobs = min(atomicLoad(&ctrl.mk_jobs), cull_u.caps.z);
    if (job_idx >= total_jobs) { return; }
    let job = mk_jobs[job_idx];
    if (lid.x >= job.y) { return; }

    let cid = job.x + lid.x;
    let jflags = job.w;
    let cl = clusters[cid];
    let center = cl.center_rad.xyz;
    let half = vec3<f32>(bitcast<f32>(cl.half_cone.x), bitcast<f32>(cl.half_cone.y), bitcast<f32>(cl.half_cone.z));
    if (aabb_outside_frustum(center, half, cull_u)) { return; }
    if ((jflags & 2u) != 0u) {
        if (aabb_clip_status(center, half, cull_u, false) == 2u) { return; }
    }
    let tri_count = cl.cmeta.y & 0xFFu;
    let tri_out = atomicAdd(&ctrl.mk_tris, tri_count);
    if (tri_out + tri_count <= cull_u.caps.x) {
        let vslot = atomicAdd(&ctrl.mk_vis, 1u);
        if (vslot < cull_u.caps.y) {
            vis_list[vslot] = vec2<u32>(cid, tri_out);
        }
    }
}

@compute @workgroup_size(1)
fn cs_finalize_mask() {
    let nv = min(atomicLoad(&ctrl.mk_vis), cull_u.caps.y);
    let nt = min(atomicLoad(&ctrl.mk_tris), cull_u.caps.x);
    ctrl.mk_gather_disp = grid2d(nv);
    ctrl.mk_draw_count = nt * 3u;
    ctrl.mk_draw_inst = select(0u, 1u, nt > 0u);
    ctrl.mk_draw_first = 0u;
    ctrl.mk_draw_basev = 0;
    ctrl.mk_draw_first_inst = 0u;
}

// --- SECTION: GATHER ---
@group(0) @binding(0) var<uniform> g_mode: vec4<u32>; // x = 0:p1, 1:p2, 2:trans, 3:mask; y = max_vis
@group(0) @binding(1) var<storage, read> clusters: array<ClusterGpu>;
@group(0) @binding(2) var<storage, read> tri_u16: array<u32>;
@group(0) @binding(3) var<storage, read> tri_u32: array<u32>;
@group(0) @binding(4) var<storage, read> vis_list: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> ctrl_words: array<u32>;
@group(0) @binding(6) var<storage, read_write> cidx: array<u32>;

fn read_u16_idx(pos: u32) -> u32 {
    let w = tri_u16[pos >> 1u];
    return select(w & 0xFFFFu, w >> 16u, (pos & 1u) != 0u);
}

@compute @workgroup_size(64)
fn cs_gather(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let slot = wid.y * 32768u + wid.x;
    // Word offsets of .w (exact count) in p1/p2/tr/mk_gather_disp inside CullCtrl:
    // p1_gather_disp @ byte 48 -> .w at byte 60 -> word 15
    // p2_gather_disp @ byte 112 -> .w at byte 124 -> word 31
    // tr_gather_disp @ byte 160 -> .w at byte 172 -> word 43
    // mk_gather_disp @ byte 208 -> .w at byte 220 -> word 55
    var n_vis = 0u;
    switch g_mode.x {
        case 0u: { n_vis = ctrl_words[15u]; }
        case 1u: { n_vis = ctrl_words[31u]; }
        case 2u: { n_vis = ctrl_words[43u]; }
        default: { n_vis = ctrl_words[55u]; }
    }
    if (slot >= n_vis) { return; }
    let entry = vis_list[slot];
    let cl = clusters[entry.x];
    let tri_count = cl.cmeta.y & 0xFFu;
    if (lid.x >= tri_count) { return; }

    let out_base = (entry.y + lid.x) * 3u;
    let src_tri = cl.cmeta.x + lid.x;
    if ((cl.cmeta.w & 1u) == 0u) {
        let vb = cl.cmeta.z;
        let p = src_tri * 3u;
        cidx[out_base + 0u] = vb + read_u16_idx(p + 0u);
        cidx[out_base + 1u] = vb + read_u16_idx(p + 1u);
        cidx[out_base + 2u] = vb + read_u16_idx(p + 2u);
    } else {
        let p = src_tri * 3u;
        cidx[out_base + 0u] = tri_u32[p + 0u];
        cidx[out_base + 1u] = tri_u32[p + 1u];
        cidx[out_base + 2u] = tri_u32[p + 2u];
    }
}

// --- SECTION: HIZ_DEPTH ---
@group(0) @binding(0) var src_depth: texture_depth_2d;
@group(0) @binding(1) var dst_hiz0: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn cs_hiz_from_depth(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = vec2<i32>(textureDimensions(dst_hiz0));
    let px = vec2<i32>(gid.xy);
    if (px.x >= dst_dims.x || px.y >= dst_dims.y) { return; }
    let src_dims = vec2<i32>(textureDimensions(src_depth));
    let base = px * 2;
    let x0 = min(base.x, src_dims.x - 1);
    let y0 = min(base.y, src_dims.y - 1);
    let x1 = min(base.x + 1, src_dims.x - 1);
    let y1 = min(base.y + 1, src_dims.y - 1);
    var d = max(
        max(textureLoad(src_depth, vec2<i32>(x0, y0), 0), textureLoad(src_depth, vec2<i32>(x1, y0), 0)),
        max(textureLoad(src_depth, vec2<i32>(x0, y1), 0), textureLoad(src_depth, vec2<i32>(x1, y1), 0))
    );
    let odd_x = (src_dims.x & 1) != 0 && px.x == dst_dims.x - 1;
    let odd_y = (src_dims.y & 1) != 0 && px.y == dst_dims.y - 1;
    if (odd_x) {
        let x2 = src_dims.x - 1;
        d = max(d, max(textureLoad(src_depth, vec2<i32>(x2, y0), 0), textureLoad(src_depth, vec2<i32>(x2, y1), 0)));
    }
    if (odd_y) {
        let y2 = src_dims.y - 1;
        d = max(d, max(textureLoad(src_depth, vec2<i32>(x0, y2), 0), textureLoad(src_depth, vec2<i32>(x1, y2), 0)));
    }
    if (odd_x && odd_y) {
        d = max(d, textureLoad(src_depth, src_dims - vec2<i32>(1), 0));
    }
    textureStore(dst_hiz0, px, vec4<f32>(d, 0.0, 0.0, 0.0));
}

// --- SECTION: HIZ_MIP ---
@group(0) @binding(0) var src_hiz: texture_2d<f32>;
@group(0) @binding(1) var dst_hiz: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn cs_hiz_mip(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = vec2<i32>(textureDimensions(dst_hiz));
    let px = vec2<i32>(gid.xy);
    if (px.x >= dst_dims.x || px.y >= dst_dims.y) { return; }
    let src_dims = vec2<i32>(textureDimensions(src_hiz, 0));
    let base = px * 2;
    let x0 = min(base.x, src_dims.x - 1);
    let y0 = min(base.y, src_dims.y - 1);
    let x1 = min(base.x + 1, src_dims.x - 1);
    let y1 = min(base.y + 1, src_dims.y - 1);
    var d = max(
        max(textureLoad(src_hiz, vec2<i32>(x0, y0), 0).r, textureLoad(src_hiz, vec2<i32>(x1, y0), 0).r),
        max(textureLoad(src_hiz, vec2<i32>(x0, y1), 0).r, textureLoad(src_hiz, vec2<i32>(x1, y1), 0).r)
    );
    let odd_x = (src_dims.x & 1) != 0 && px.x == dst_dims.x - 1;
    let odd_y = (src_dims.y & 1) != 0 && px.y == dst_dims.y - 1;
    if (odd_x) {
        let x2 = src_dims.x - 1;
        d = max(d, max(textureLoad(src_hiz, vec2<i32>(x2, y0), 0).r, textureLoad(src_hiz, vec2<i32>(x2, y1), 0).r));
    }
    if (odd_y) {
        let y2 = src_dims.y - 1;
        d = max(d, max(textureLoad(src_hiz, vec2<i32>(x0, y2), 0).r, textureLoad(src_hiz, vec2<i32>(x1, y2), 0).r));
    }
    if (odd_x && odd_y) {
        d = max(d, textureLoad(src_hiz, src_dims - vec2<i32>(1), 0).r);
    }
    textureStore(dst_hiz, px, vec4<f32>(d, 0.0, 0.0, 0.0));
}
