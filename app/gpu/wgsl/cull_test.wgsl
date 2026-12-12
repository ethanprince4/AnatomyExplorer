// Cluster culling kernels. Concatenated by app/gpu/cull.py after clip.wgsl (Frame, ClipParams) and cull_tables.wgsl
// (the table layout: cl_geom, cl_range, rng, part_xf, range_active, ptab, pstate, stats, args, dinfo, vis flags; crl: the visible-cluster lists).
//
//   cull_p1   phase 1: clusters of the frame's parts that passed the frustum test AND were visible last frame
//   cull_p2   phase 2: clusters that passed the frustum test and were NOT drawn in phase 1, kept unless the depth
//             pyramid built from phase 1's real depth hides their bounding box
//   finalize_p1 / finalize_p2   one thread: draw and dispatch arguments of the phase for every page (budget split, see fin_all)
//
// A surviving cluster takes the next free slot of its page's list (scan, see the end of run_phase) and writes its id into
// crl[slot_base + slot] = (cluster, page-local index word of its first triangle, part, triangles | ordinal of the part in its page << 8): the
// page's list of visible clusters. List order: ORDER_SLABS slabs of view depth, nearest first (the pass is bound by its samples on
// integrated GPUs; front to back the early depth test rejects most hidden fragments), inside a slab the page order (cluster order,
// reversed by page_reversed). The order depends only on the camera and the inputs, never on the scheduling.
// The first slots (budget) are gathered into the compact index buffer (cull_gather.wgsl) and drawn
// indexed (cull_idx.wgsl); the rest is drawn by cull_vis.wgsl directly (non-indexed, 192 vertices per cluster, vertex shader pull;
// the triangles are stored in cluster order, see geometry.py cluster_order).
//
// Boxes. cl_geom holds the part-space box (centre, half extents) and dmax, the largest morph displacement |dpos| of the
// cluster. Half extents grow by |weight| * dmax (the part's current morph weight) and by 2e-6 of the coordinate size
// (float rounding); the box is transformed by the part matrix of this frame, which carries explode / node offsets.

struct Cfg {
    hz: vec4<u32>,          // x: hzb levels, y: 1 = count statistics, z: hzb width, w: hzb height (level 0)
    eps: vec4<f32>,         // x: depth margin, y: screen padding in pixels, z: 1 = accept every cluster of an active range (no tests)
    cl: vec4<u32>,          // x: 1 = classify the clusters against the cut planes (a plane is on): removed ones are dropped, the ones
                            // wholly on the kept side go to the list of class 0 (drawn without the clip discard), the rest to class 1
                            // y, z, w: bit g of the 96 bits (y bit 0 .. w bit 31) = the lists of page g are written in reverse cluster order
                            // (the camera sees the page's clusters run back to front: reversed they draw front to back; cull.py order_flags)
};

fn page_reversed(g: u32) -> bool {
    return g < 96u && ((cfg.cl[1u + g / 32u] >> (g % 32u)) & 1u) != 0u;
}

// Slabs. cull.py prepends `const ORDER_SLABS: u32` (1..32) and passes the view-depth range of the frame's parts in frame.halves.z / w
// (z >= w: one slab). The slab of a kept cluster (its box centre) is stored in the cluster state (bits CL_SLAB_SHIFT..+4); each workgroup
// counts its survivors per key = class * ORDER_SLABS + slab (wgcnt: ORDER_KEYS words per workgroup) and per list and phase (slab totals,
// cra at lay.c.z), cull_scan turns the counts into offsets.
const ORDER_KEYS: u32 = 2u * ORDER_SLABS;
const CL_SLAB_SHIFT: u32 = 13u;

fn depth_slab(m: mat4x4<f32>, b: Box) -> u32 {
    let span = frame.halves.w - frame.halves.z;
    if (ORDER_SLABS == 1u || !(span > 0.0)) {
        return 0u;
    }
    let d = -(frame.view * (m * vec4<f32>(b.c, 1.0))).z;
    return u32(clamp((d - frame.halves.z) / span * f32(ORDER_SLABS), 0.0, f32(ORDER_SLABS - 1u)));
}

fn slab_total_at(v: u32, ph: u32, s: u32) -> u32 {
    return lay.c.z + (v * 2u + ph) * ORDER_SLABS + s;
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<uniform> cfg: Cfg;
@group(0) @binding(2) var<storage, read> cro: array<vec4<u32>>;           // cull_tables.wgsl
@group(0) @binding(3) var<storage, read_write> cra: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> crw: array<u32>;
@group(0) @binding(5) var<uniform> lay: CullLay;
@group(0) @binding(6) var<storage, read_write> crl: array<vec4<u32>>;       // visible-cluster entries, see run_phase
@group(1) @binding(0) var<uniform> sel: vec4<u32>;                        // x: page
@group(2) @binding(0) var hzb: texture_2d<f32>;

const ST_ACTIVE: u32 = 0u;          // clusters of active ranges
const ST_FRUSTUM: u32 = 1u;         // ... that pass the frustum test
const ST_FRUSTUM_TRIS: u32 = 2u;
const ST_P1: u32 = 3u;
const ST_P1_TRIS: u32 = 4u;
const ST_P2: u32 = 5u;
const ST_P2_TRIS: u32 = 6u;
const ST_OVERFLOW: u32 = 7u;
const ST_P2_TESTED: u32 = 8u;
// 9, 10: visible / visible_tris (cull_mark.wgsl)
const ST_IDX: u32 = 11u;            // slots drawn by the indexed (compact buffer) draws
const ST_PULL: u32 = 12u;           // slots drawn by the pulled draws (over the budget)
const ST_KEPT: u32 = 13u;           // clusters kept by both phases (every frame: the renderer's choice between culling and the plain draw)
const ST_PULLED: u32 = 14u;         // ... of them over the compact index budget (pulled draw)

struct Box {
    c: vec3<f32>,
    h: vec3<f32>,
};

fn part_matrix(part: u32) -> mat4x4<f32> {
    let b = part * 5u;
    return mat4x4<f32>(part_xf_at(b), part_xf_at(b + 1u), part_xf_at(b + 2u), part_xf_at(b + 3u));
}

fn cluster_box(c: u32, part: u32) -> Box {
    let g0 = cl_geom_at(2u * c);
    let g1 = cl_geom_at(2u * c + 1u);
    let wabs = bitcast<f32>(part_meta_at(part).x);
    var b: Box;
    b.c = g0.xyz;
    b.h = g1.xyz + vec3<f32>(wabs * g0.w) + 2e-6 * (abs(g0.xyz) + g1.xyz);
    return b;
}

// Cut planes (clip.wgsl clipped(): a point is removed where dot(vec4(world, 1), plane) < 0). The box of a cluster (part space, grown
// by |weight| * dmax and the rounding allowance in cluster_box) goes through the part matrix; the signed distance of the world
// box to a plane lies within s -/+ r (r: the extent of the oriented box along the plane normal), widened by a relative margin far
// above the float32 error of the vertex shader's world position and by `mg` world units: the visibility pass interpolates the
// world position at the pixel CENTRE, so a partly covered pixel is clipped by a position extrapolated past the triangle. 128 pixels
// of world size at the far end of the box cover it except for screen-space slivers (cutclass.py pixel_margin, the twin, says more).
//   0: every fragment is on the kept side (the cluster needs no discard), 1: may straddle, 2: every fragment is removed.
fn pixel_margin(wc: vec3<f32>, m: mat4x4<f32>, b: Box) -> f32 {
    let ty = frame.halves.y;
    if (frame.info.w == 1u) {
        return 256.0 * ty / frame.screen.y;
    }
    let R = length(m[0].xyz) * b.h.x + length(m[1].xyz) * b.h.y + length(m[2].xyz) * b.h.z;
    let depth = -(frame.view * vec4<f32>(wc, 1.0)).z;
    if (depth - R <= 1e-4) {
        return 1e30;
    }
    return 256.0 * ty * (depth + R) / frame.screen.y;
}

fn plane_range(P: vec4<f32>, wc: vec3<f32>, m: mat4x4<f32>, b: Box, mg: f32) -> vec2<f32> {
    let s = dot(P.xyz, wc) + P.w;
    let r = abs(dot(P.xyz, m[0].xyz)) * b.h.x + abs(dot(P.xyz, m[1].xyz)) * b.h.y + abs(dot(P.xyz, m[2].xyz)) * b.h.z;
    let e = 3e-5 * (abs(P.x * wc.x) + abs(P.y * wc.y) + abs(P.z * wc.z) + abs(P.w) + r) + mg * length(P.xyz);
    return vec2<f32>(s - r - e, s + r + e);
}

fn cluster_clip_class(m: mat4x4<f32>, b: Box, part: u32) -> u32 {
    let pm = part_meta_at(part);
    if ((pm.y & 1u) != 0u) {
        return 0u;                                  // never cut
    }
    if (bitcast<f32>(pm.x) != 0.0) {
        return 1u;                                  // morphed: not proved
    }
    let k = frame.clip.on;
    let wc = (m * vec4<f32>(b.c, 1.0)).xyz;
    let mg = pixel_margin(wc, m, b);
    var n = 0u;
    var any_kept = false;          // some enabled plane has the whole box on its kept side
    var all_kept = true;           // every enabled plane has
    var any_gone = false;          // some enabled plane has the whole box on its removed side
    var all_gone = true;           // every enabled plane has
    for (var i = 0u; i < 3u; i = i + 1u) {
        if (k[i] != 1u) {
            continue;
        }
        var P = frame.clip.p0;
        if (i == 1u) { P = frame.clip.p1; }
        if (i == 2u) { P = frame.clip.p2; }
        let v = plane_range(P, wc, m, b, mg);
        n = n + 1u;
        let kept = v.x >= 0.0;
        let gone = v.y < 0.0;
        any_kept = any_kept || kept;
        all_kept = all_kept && kept;
        any_gone = any_gone || gone;
        all_gone = all_gone && gone;
    }
    if (n == 0u) {
        return 0u;
    }
    if (k.w == 1u) {                                // corner: removed where every enabled plane is negative
        if (any_kept) { return 0u; }
        if (all_gone) { return 2u; }
        return 1u;
    }
    if (any_gone) { return 2u; }                    // any plane removes its side
    if (all_kept) { return 0u; }
    return 1u;
}

fn corner(mvp: mat4x4<f32>, b: Box, k: u32) -> vec4<f32> {
    let s = vec3<f32>(select(-1.0, 1.0, (k & 1u) != 0u), select(-1.0, 1.0, (k & 2u) != 0u), select(-1.0, 1.0, (k & 4u) != 0u));
    return mvp * vec4<f32>(b.c + b.h * s, 1.0);
}

// bit mask of the frustum planes the clip-space point is outside of
fn outside_mask(p: vec4<f32>) -> u32 {
    let m = 1e-5 * abs(p.w);
    var r = 0u;
    if (p.x < -p.w - m) { r |= 1u; }
    if (p.x > p.w + m) { r |= 2u; }
    if (p.y < -p.w - m) { r |= 4u; }
    if (p.y > p.w + m) { r |= 8u; }
    if (p.z < -m) { r |= 16u; }
    if (p.z > p.w + m) { r |= 32u; }
    return r;
}

fn frustum_pass(mvp: mat4x4<f32>, b: Box) -> bool {
    var allm = 63u;
    for (var k = 0u; k < 8u; k = k + 1u) {
        allm = allm & outside_mask(corner(mvp, b, k));
        if (allm == 0u) { return true; }  // no later intersection can restore a cleared plane
    }
    return false;
}

// true when the nearest point of the box is behind the farthest depth stored over every pixel the box can touch
fn occluded(mvp: mat4x4<f32>, b: Box) -> bool {
    var zmin = 1e30;
    var lo = vec2<f32>(1e30);
    var hi = vec2<f32>(-1e30);
    for (var k = 0u; k < 8u; k = k + 1u) {
        let p = corner(mvp, b, k);
        if (p.w < 1e-6) {
            return false;
        }
        let q = p.xyz / p.w;
        zmin = min(zmin, q.z);
        lo = min(lo, q.xy);
        hi = max(hi, q.xy);
    }
    let W = frame.screen.x;
    let H = frame.screen.y;
    let pad = cfg.eps.y;
    let x0 = clamp((lo.x * 0.5 + 0.5) * W - pad, 0.0, W - 0.01);
    let x1 = clamp((hi.x * 0.5 + 0.5) * W + pad, 0.0, W - 0.01);
    let y0 = clamp((0.5 - hi.y * 0.5) * H - pad, 0.0, H - 0.01);
    let y1 = clamp((0.5 - lo.y * 0.5) * H + pad, 0.0, H - 0.01);
    // All endpoints are clamped nonnegative. Truncating after division by 2^(l+1)
    // is exactly the same as shifting the level-0 coordinates right by l.
    let first = vec2<u32>(vec2<f32>(x0, y0) * 0.5);
    let last = vec2<u32>(vec2<f32>(x1, y1) * 0.5);
    var lvl = 0u;
    var start = first;
    var finish = last;
    loop {
        if (all(finish - start <= vec2<u32>(1u)) || lvl + 1u >= cfg.hz.x) {
            break;
        }
        lvl += 1u;
        start = start >> vec2<u32>(1u);
        finish = finish >> vec2<u32>(1u);
    }
    // Two levels finer: at most 8 x 8 texels (64 loads), a tighter footprint. About a sixth fewer clusters survive than one level
    // finer, which matters more than the loads: the visibility pass is bound by the samples the kept clusters cover.
    if (lvl > 0u) {
        lvl = max(lvl, 2u) - 2u;
        start = first >> vec2<u32>(lvl);
        finish = last >> vec2<u32>(lvl);
    }
    finish = min(finish, textureDimensions(hzb, i32(lvl)) - vec2<u32>(1u));
    start = min(start, finish);
    var fmax = 0.0;
    for (var yy = start.y; yy <= finish.y; yy = yy + 1u) {
        for (var xx = start.x; xx <= finish.x; xx = xx + 1u) {
            fmax = max(fmax, textureLoad(hzb, vec2<u32>(xx, yy), i32(lvl)).r);
        }
    }
    return zmin > fmax + cfg.eps.x;
}

fn cluster_ntri(rr0: vec4<u32>, rr1: vec4<u32>, c: u32) -> u32 {
    let j = c - rr1.x;
    return min(64u, rr0.w - 64u * j);
}

// run_phase: per key, the lanes of the workgroup holding it (64 bits as 2 words; cleared by the workgroup first).
var<workgroup> wg_m: array<atomic<u32>, 128>;
// Alternate the source and destination halves so each scan step needs just one barrier.
var<workgroup> sc_s: array<u32, 512>;   // cull_scan
var<workgroup> sc_n: u32;              // cull_scan: the first slot of the slab (0xffffffff: the slab is empty)

// Returns the state bits for c. Bit 0 requests a draw and is replaced by the rank below.
fn first_phase(c: u32) -> u32 {
    let r = cl_range_at(c);
    if (range_active_at(r) == 0u) { return 0u; }
    let stat = cfg.hz.y != 0u;
    if (stat) { atomicAdd(&cra[lay.c.y + ST_ACTIVE], 1u); }
    let accept_all = cfg.eps.z > 0.5;
    var cls = 0u;
    var slab = 0u;
    if (!accept_all || cfg.cl.x != 0u || ORDER_SLABS > 1u) {
        let part = rng_at(2u * r).x;
        let bx = cluster_box(c, part);
        let m = part_matrix(part);
        if (!accept_all && !frustum_pass(frame.vp * m, bx)) { return 0u; }
        if (cfg.cl.x != 0u) {
            cls = cluster_clip_class(m, bx, part);
        }
        slab = depth_slab(m, bx);
    }
    // Accept-all is complete after this phase. For real culling pass the exact decision
    // and old visibility to phase 2, including for removed clusters (clip can change).
    var flags = CL_VISIBLE;
    if (!accept_all) {
        flags = CL_CANDIDATE | (crw[lay.d.y + c] & CL_VISIBLE);
    }
    let keep = (flags & CL_VISIBLE) != 0u && cls != 2u;
    if (stat) {
        let nt = cluster_ntri(rng_at(2u * r), rng_at(2u * r + 1u), c);
        if (!accept_all) {
            atomicAdd(&cra[lay.c.y + ST_FRUSTUM], 1u);
            atomicAdd(&cra[lay.c.y + ST_FRUSTUM_TRIS], nt);
        }
        if (keep) {
            atomicAdd(&cra[lay.c.y + ST_P1], 1u);
            atomicAdd(&cra[lay.c.y + ST_P1_TRIS], nt);
        }
    }
    return flags | (cls << 8u) | (slab << CL_SLAB_SHIFT) | select(0u, 1u, keep);
}

fn second_phase(c: u32) -> u32 {
    let prev = crw[lay.d.y + c];
    if ((prev & CL_CANDIDATE) == 0u) { return 0u; }
    let was = (prev & CL_VISIBLE) != 0u;
    let cls = (prev >> 8u) & 3u;
    let stat = cfg.hz.y != 0u;
    if (!was && stat) { atomicAdd(&cra[lay.c.y + ST_P2_TESTED], 1u); }
    let r = cl_range_at(c);
    let rr0 = rng_at(2u * r);
    let part = rr0.x;
    // Even clusters drawn in phase 1 must see this frame's real depth for the next frame.
    let m = part_matrix(part);
    let bx = cluster_box(c, part);
    if (occluded(frame.vp * m, bx)) { return 0u; }
    let keep = !was && cls != 2u;
    if (keep && stat) {
        atomicAdd(&cra[lay.c.y + ST_P2], 1u);
        atomicAdd(&cra[lay.c.y + ST_P2_TRIS], cluster_ntri(rr0, rng_at(2u * r + 1u), c));
    }
    var slab = 0u;
    if (keep) {
        slab = depth_slab(m, bx);
    }
    return CL_VISIBLE | (cls << 8u) | (slab << CL_SLAB_SHIFT) | select(0u, 1u, keep);
}

fn run_phase(wid: vec3<u32>, li: u32, phase2: bool) {
    let g = sel.x;
    let row = ptab_at(g);
    let c = row.x + (wid.y * 32768u + wid.x) * 64u + li;
    atomicStore(&wg_m[li], 0u);
    atomicStore(&wg_m[li + 64u], 0u);
    var flags = 0u;
    if (c < row.y) {
        if (phase2) {
            flags = second_phase(c);
        } else {
            flags = first_phase(c);
        }
    }
    workgroupBarrier();
    // The lists are per (page, class): list v = page + G * class, with G = lay.e.w pages. Class 1 only exists while cfg.cl.x is set.
    // Deterministic order: inside its slab a survivor keeps the page order, whatever the scheduling. Its rank among the survivors of
    // its workgroup with the same key (class, slab) comes from the lane masks of the keys (an OR does not depend on the order); the
    // workgroup's counts per key go to wgcnt and are added to the slab totals of the list, cull_scan turns them into offsets, and
    // cull_fill writes the entries (the flag word of the cluster carries class, slab and rank).
    let keep = (flags & 1u) != 0u;
    let kc = (flags >> 8u) & 1u;
    let key = kc * ORDER_SLABS + ((flags >> CL_SLAB_SHIFT) & 31u);
    if (keep) {
        atomicOr(&wg_m[2u * key + (li >> 5u)], 1u << (li & 31u));
    }
    workgroupBarrier();
    var before = 0u;               // lanes before this one with its key
    var same = 0u;                 // lanes with its key
    if (keep) {
        let m0 = atomicLoad(&wg_m[2u * key]);
        let m1 = atomicLoad(&wg_m[2u * key + 1u]);
        same = countOneBits(m0) + countOneBits(m1);
        before = select(countOneBits(m0) + countOneBits(m1 & ((1u << (li - 32u)) - 1u)), countOneBits(m0 & ((1u << li) - 1u)), li < 32u);
    }
    var mine = 0u;                 // lanes whose key is this lane's index (the count this lane writes)
    if (li < ORDER_KEYS) {
        mine = countOneBits(atomicLoad(&wg_m[2u * li])) + countOneBits(atomicLoad(&wg_m[2u * li + 1u]));
    }
    if (c < row.y) {
        // Class 1 fills down from the high end. Reverse its ranks, slabs and workgroup order too
        // so that the draw (which always reads upwards) retains exactly the page order.
        let reverse_rank = page_reversed(g) != (kc == 1u);
        let rank = select(before, same - 1u - before, reverse_rank);
        crw[lay.d.y + c] = flags + select(0u, rank, keep);
    }
    let w = wid.y * 32768u + wid.x;
    if (li < ORDER_KEYS && row.x + w * 64u < row.y) {    // a padded 2D dispatch must not overwrite the next page's counts
        // wgcnt of a page: ORDER_KEYS rows (key-major) of one word per workgroup, so cull_scan reads each row contiguously
        crw[lay.d.w + ORDER_KEYS * pinfo_at(g).w + li * ((row.y - row.x + 63u) / 64u) + w] = mine;
        if (mine != 0u) {
            let q = li / ORDER_SLABS;
            atomicAdd(&cra[slab_total_at(g + q * lay.e.w, select(0u, 1u, phase2), li - q * ORDER_SLABS)], mine);
        }
    }
}

@compute @workgroup_size(64)
fn cull_p1(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    run_phase(wid, li, false);
}

@compute @workgroup_size(64)
fn cull_p2(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    run_phase(wid, li, true);
}

// Offsets, one workgroup per (list, slab) with list v = page + pages * class: the exclusive scan of the workgroups' survivor counts of
// the key (class, slab) in workgroup order, started at the list's length before this phase (pstate word 0, written by the previous
// finalize: phase 2 continues after phase 1) plus the totals of the slabs laid out before this one. Class 0 lays its slabs out nearest
// first; class 1 (filled down from the high end, drawn upwards) farthest first, so both draw nearest first. Finalize sets the new length.
fn scan_list(wid: vec3<u32>, li: u32, ph: u32) {
    let pages = lay.e.w;
    let v = wid.x / ORDER_SLABS;
    let sl = wid.x - v * ORDER_SLABS;
    let g = v % pages;
    let q = v / pages;
    if (li == 0u) {
        var base = atomicLoad(&cra[lay.c.x + v * 8u]);
        for (var s = 0u; s < ORDER_SLABS; s = s + 1u) {
            if ((q == 0u && s < sl) || (q == 1u && s > sl)) {
                base += atomicLoad(&cra[slab_total_at(v, ph, s)]);
            }
        }
        sc_n = select(base, 0xffffffffu, atomicLoad(&cra[slab_total_at(v, ph, sl)]) == 0u);
    }
    let first = workgroupUniformLoad(&sc_n);
    if (first == 0xffffffffu) {
        return;
    }
    let row = ptab_at(g);
    let nwg = (row.y - row.x + 63u) / 64u;
    let at = lay.d.w + ORDER_KEYS * pinfo_at(g).w + (q * ORDER_SLABS + sl) * nwg;
    let rev = page_reversed(g) != (q == 1u);
    var carry = first;
    for (var t = 0u; t < nwg; t = t + 256u) {
        let i = t + li;
        let ri = select(i, nwg - 1u - i, rev);      // a reversed page lists its last workgroup first
        var x = 0u;
        if (i < nwg) {
            x = crw[at + ri];
        }
        sc_s[li] = x;
        workgroupBarrier();
        var s = x;
        var src = 0u;
        for (var d = 1u; d < 256u; d = d << 1u) {
            if (li >= d) {
                s += sc_s[src + li - d];
            }
            src ^= 256u;
            sc_s[src + li] = s;
            workgroupBarrier();
        }
        if (i < nwg) {
            crw[at + ri] = carry + (s - x);
        }
        carry = carry + sc_s[src + 255u];
        workgroupBarrier();
    }
}

@compute @workgroup_size(256)
fn cull_scan_p1(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    scan_list(wid, li, 0u);
}

@compute @workgroup_size(256)
fn cull_scan_p2(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    scan_list(wid, li, 1u);
}

// Writes the entries of the survivors of a phase at (offset of the workgroup + rank) of their list.
@compute @workgroup_size(64)
fn cull_fill(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let g = sel.x;
    let row = ptab_at(g);
    let c = row.x + (wid.y * 32768u + wid.x) * 64u + li;
    if (c >= row.y) {
        return;
    }
    let f = crw[lay.d.y + c];
    if ((f & CL_RANK_MASK) == 0u) {
        return;
    }
    let kc = (f >> 8u) & 1u;
    let key = kc * ORDER_SLABS + ((f >> CL_SLAB_SHIFT) & 31u);
    let rank = (f & CL_RANK_MASK) - 1u;
    let nwg = (row.y - row.x + 63u) / 64u;
    let base = crw[lay.d.w + ORDER_KEYS * pinfo_at(g).w + key * nwg + wid.y * 32768u + wid.x];
    let rowc = ptab_at(g + kc * lay.e.w);
    let b = base + rank;
    if (b < rowc.w) {
        let r = cl_range_at(c);
        let rr0 = rng_at(2u * r);
        let rr1 = rng_at(2u * r + 1u);
        let dest = select(rowc.z + b, rowc.z - 1u - b, kc == 1u);
        crl[dest] = vec4<u32>(c, rr0.z + 192u * (c - rr1.x), rr0.x, cluster_ntri(rr0, rr1, c) | (part_meta_at(rr0.x).w << 8u));
    }
}

// Finalize of a phase, ONE thread for all pages. The compact index buffer (lay.e.z slots of 64 triangles, shared by both phases: the
// gather of phase 2 only runs after pass 1 has finished reading it) is split between the pages in proportion to their visible slots
// when the phase does not fit (the lists of both classes of a page share its pinfo); a page that cannot use an indexed draw (pinfo.y == 0) takes none. The first `fit` slots of a page's
// list are gathered into the compact buffer and drawn indexed; the others are drawn by the pulled non-indexed draw.
fn fin_all(ph: u32) {
    let G = lay.e.w * select(1u, 2u, cfg.cl.x != 0u);       // lists: page + pages * class
    let budget = lay.e.z;
    for (var g = 0u; g < G; g = g + 1u) {                     // the new list lengths: the phase's survivors over all slabs
        var cnt = atomicLoad(&cra[lay.c.x + g * 8u]);
        for (var s = 0u; s < ORDER_SLABS; s = s + 1u) {
            cnt += atomicLoad(&cra[slab_total_at(g, ph, s)]);
        }
        atomicStore(&cra[lay.c.x + g * 8u], cnt);
    }
    var total = 0u;
    for (var g = 0u; g < G; g = g + 1u) {
        let row = ptab_at(g);
        let n = min(atomicLoad(&cra[lay.c.x + g * 8u]), row.w);
        if (pinfo_at(g % lay.e.w).y != 0u) {
            total += n - atomicLoad(&cra[lay.c.x + g * 8u + 1u]);
        }
    }
    var used = 0u;
    for (var g = 0u; g < G; g = g + 1u) {
        let row = ptab_at(g);
        let cnt = atomicLoad(&cra[lay.c.x + g * 8u]);
        if (cnt > row.w) {
            atomicAdd(&cra[lay.c.y + ST_OVERFLOW], cnt - row.w);
        }
        let n = min(cnt, row.w);
        let begin = atomicLoad(&cra[lay.c.x + g * 8u + 1u]);
        let m = n - begin;
        var fit = 0u;
        if (pinfo_at(g % lay.e.w).y != 0u) {
            fit = m;
            if (total > budget) {
                fit = min(m, u32(f32(m) * (f32(budget) / f32(total))));
            }
            fit = min(fit, budget - used);
        }
        let cs = used;
        used += fit;
        let ai = g * 2u + ph;
        let a = lay.d.x + ai * 16u;
        // drawIndexedIndirect: index count, instance count, first index, base vertex, first instance (the last two stay 0)
        crw[a] = fit * 192u;
        crw[a + 1u] = 1u;
        crw[a + 2u] = cs * 192u;
        crw[a + 3u] = 0u;
        crw[a + 4u] = 0u;
        // drawIndirect: vertex count, instance count, first vertex, first instance. first_vertex stays 0 (not every backend adds it to
        // vertex_index in an indirect draw); the shader adds dinfo (the list slot of the draw's first cluster).
        crw[a + 8u] = (m - fit) * 192u;
        crw[a + 9u] = 1u;
        crw[a + 10u] = 0u;
        crw[a + 11u] = 0u;
        // Balance the rows instead of dispatching up to 32767 empty 48-lane workgroups (cull_gather.wgsl: one per slot).
        // At most rows-1 groups are padding, width <= 32768. Zero slots still dispatch 0 x 0.
        let rows = (fit + 32767u) / 32768u;
        let divisor = max(rows, 1u);
        crw[a + 12u] = (fit + divisor - 1u) / divisor;
        crw[a + 13u] = rows;
        crw[a + 14u] = 1u;
        // Class 1 occupies [end - n, end - begin), still read in increasing slot order.
        let first_slot = select(row.z + begin, row.z - n, g >= lay.e.w);
        crw[lay.d.z + ai * 2u] = first_slot;
        crw[lay.d.z + ai * 2u + 1u] = first_slot + fit;
        atomicStore(&cra[lay.c.x + g * 8u + 1u], n);
        atomicAdd(&cra[lay.c.y + ST_KEPT], m);
        atomicAdd(&cra[lay.c.y + ST_PULLED], m - fit);
        if (cfg.hz.y != 0u) {
            atomicAdd(&cra[lay.c.y + ST_IDX], fit);
            atomicAdd(&cra[lay.c.y + ST_PULL], m - fit);
        }
    }
}

@compute @workgroup_size(1)
fn finalize_p1() {
    fin_all(0u);
}

@compute @workgroup_size(1)
fn finalize_p2() {
    fin_all(1u);
}
