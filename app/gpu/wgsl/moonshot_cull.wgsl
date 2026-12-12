// GPU-driven Nanite cluster LOD selection + 2-level BVH + frustum + 2-phase HZB occlusion culling + compact index gather.
// All structs use vec4 alignment for zero layout ambiguity across Vulkan / D3D12 / Metal.

struct CullFrame {
    vp_jit: mat4x4<f32>,         // Y-flipped GL_TO_WGPU_Z @ VP_jittered (matches rasterizer)
    vp_cur: mat4x4<f32>,         // Y-flipped GL_TO_WGPU_Z @ VP_unjittered (current HZB)
    vp_prev: mat4x4<f32>,        // Y-flipped GL_TO_WGPU_Z @ VP_prev_unjittered (prev-frame HZB)
    view: mat4x4<f32>,           // current view matrix V
    planes: array<vec4<f32>, 6>, // 6 normalized frustum planes (world space, dot(p, n) + d >= -r)
    screen: vec4<f32>,           // rw, rh, proj_scale_y (0.5*oh*P[1,1] or ortho), err_thresh_px
    hzb_info: vec4<f32>,         // hzb_w, hzb_h, hzb_mips, prev_hzb_valid (0 or 1)
    counts: vec4<u32>,           // n_nodes, n_clusters, max_vis_clusters, ortho (0/1)
};

// Per-part dynamic state (uploaded only when transforms / visibility / selection change): 128 B = 8 x vec4.
struct PartState {
    model: mat4x4<f32>,          // part -> world
    nmat0: vec4<f32>,            // xyz = normal matrix col 0, w = world_scale
    nmat1: vec4<f32>,            // xyz = normal matrix col 1, w = bitcast(vcol_base)
    nmat2: vec4<f32>,            // xyz = normal matrix col 2, w = bitcast(part_vbase)
    mdata: vec4<u32>,             // x = item_idx, y = look_idx, z = flags (1=vis, 2=mirrored, 4=selected, 8=noclip), w = 0
};

// Coarse BVH super-node (48 B = 3 x vec4)
struct DagNode {
    sphere: vec4<f32>,           // cx, cy, cz, r (encloses all child self & parent spheres)
    box_err: vec4<f32>,          // hx, hy, hz, min_self_err
    mdata: vec4<u32>,             // x = f32_bits(max_parent_err), y = part_idx, z = first_cluster, w = cluster_count
};

// Nanite cluster mdatadata (64 B = 4 x vec4)
struct DagCluster {
    self_sphere: vec4<f32>,      // cx, cy, cz, r
    parent_sphere: vec4<f32>,    // px, py, pz, pr
    mdata: vec4<u32>,             // x = f32_bits(self_err), y = f32_bits(parent_err), z = part|(tcnt<<16)|(lv<<24), w = vbase|WIDE
    box_half: vec4<f32>,         // hx, hy, hz, level
};

// Counters layout (16 x u32):
// [0] active_nodes   [1] vis_p1   [2] p2_cands   [3] vis_p2
// [4] overflow       [5] cl_wg_x  ...
// Indirect args layout (32 x u32):
// [0..2]  cull_p1 dispatch (x, y, z)
// [4..6]  gather_p1 dispatch (x, y, z)
// [8..12] draw_p1 DrawIndexedIndirect (indexCount, instanceCount, firstIndex, baseVertex, firstInstance)
// [16..18] cull_p2 dispatch (x, y, z)
// [20..22] gather_p2 dispatch (x, y, z)
// [24..28] draw_p2 DrawIndexedIndirect

const WIDE_FLAG: u32 = 0x80000000u;
const CL_WORDS: u32 = 96u;
const CL_IDX: u32 = 192u;
const GRID_W: u32 = 32768u;

fn project_err(sphere: vec4<f32>, err: f32, M: mat4x4<f32>, scale: f32, cf: CullFrame) -> f32 {
    if (err <= 0.0) { return 0.0; }
    if (err >= 1e29) { return 1e30; }
    if (cf.counts.w == 1u) {
        // Orthographic: proj_scale_y = oh / (2 * half_y)
        return err * scale * cf.screen.z;
    }
    let w = (M * vec4<f32>(sphere.xyz, 1.0)).xyz;
    let vz = -(cf.view[0].z * w.x + cf.view[1].z * w.y + cf.view[2].z * w.z + cf.view[3].z);
    let dist = max(vz - sphere.w * scale, 1e-4);
    return (err * scale * cf.screen.z) / dist;
}

// Conservative LOWER bound on projected error for any child sphere inside enclosing `nd.sphere` (uses farthest depth vz + r).
fn project_err_min(sphere: vec4<f32>, err: f32, M: mat4x4<f32>, scale: f32, cf: CullFrame) -> f32 {
    if (err <= 0.0) { return 0.0; }
    if (err >= 1e29) { return 1e30; }
    if (cf.counts.w == 1u) {
        return err * scale * cf.screen.z;
    }
    let w = (M * vec4<f32>(sphere.xyz, 1.0)).xyz;
    let vz = -(cf.view[0].z * w.x + cf.view[1].z * w.y + cf.view[2].z * w.z + cf.view[3].z);
    let dist_max = vz + sphere.w * scale;
    if (dist_max <= 1e-4) { return 0.0; }   // behind camera -> let frustum cull handle it
    return (err * scale * cf.screen.z) / dist_max;
}

fn frustum_obb(cen: vec3<f32>, half: vec3<f32>, M: mat4x4<f32>, cf: CullFrame) -> bool {
    let wc = (M * vec4<f32>(cen, 1.0)).xyz;
    let ax = M[0].xyz * half.x;
    let ay = M[1].xyz * half.y;
    let az = M[2].xyz * half.z;
    for (var i = 0u; i < 6u; i++) {
        let pl = cf.planes[i];
        let r = abs(dot(pl.xyz, ax)) + abs(dot(pl.xyz, ay)) + abs(dot(pl.xyz, az));
        if (dot(pl.xyz, wc) + pl.w < -r) {
            return false;
        }
    }
    return true;
}

// Conservative HZB occlusion test for an OBB against a max-depth pyramid (z in [0, 1], less = closer).
// Returns true if potentially visible, false if definitely occluded.
fn hzb_visible(cen: vec3<f32>, half: vec3<f32>, M: mat4x4<f32>, vp: mat4x4<f32>,
               hzb: texture_2d<f32>, hzb_info: vec4<f32>) -> bool {
    let mvp = vp * M;
    let c0 = mvp * vec4<f32>(cen, 1.0);
    let dx = mvp[0] * half.x;
    let dy = mvp[1] * half.y;
    let dz = mvp[2] * half.z;
    var min_xy = vec2<f32>(1e9);
    var max_xy = vec2<f32>(-1e9);
    var min_z = 1.0;
    for (var k = 0u; k < 8u; k++) {
        let sx = select(-1.0, 1.0, (k & 1u) != 0u);
        let sy = select(-1.0, 1.0, (k & 2u) != 0u);
        let sz = select(-1.0, 1.0, (k & 4u) != 0u);
        let p = c0 + dx * sx + dy * sy + dz * sz;
        if (p.w <= 1e-5) { return true; }   // crosses near plane -> conservatively visible
        let inv_w = 1.0 / p.w;
        let ndc = p.xyz * inv_w;
        if (ndc.z <= 0.0) { return true; }
        min_xy = min(min_xy, ndc.xy);
        max_xy = max(max_xy, ndc.xy);
        min_z = min(min_z, ndc.z);
    }
    // Convert clip [-1, 1] -> UV [0, 1] (note: vp already has Y-flip matching framebuffer!).
    // In wgpu NDC, x in [-1, 1] -> u = x*0.5+0.5, y in [-1, 1] -> v = 0.5 - y*0.5.
    let u0 = clamp(min_xy.x * 0.5 + 0.5, 0.0, 1.0);
    let u1 = clamp(max_xy.x * 0.5 + 0.5, 0.0, 1.0);
    let v0 = clamp(0.5 - max_xy.y * 0.5, 0.0, 1.0);
    let v1 = clamp(0.5 - min_xy.y * 0.5, 0.0, 1.0);
    if (u1 <= 0.0 || u0 >= 1.0 || v1 <= 0.0 || v0 >= 1.0) { return true; }

    let hw = hzb_info.x;
    let hh = hzb_info.y;
    let max_mip = i32(hzb_info.z) - 1;
    let px0 = vec2<f32>(u0 * hw, v0 * hh);
    let px1 = vec2<f32>(u1 * hw, v1 * hh);
    let ext = max(px1 - px0, vec2<f32>(1.0));
    let mip = clamp(i32(ceil(log2(max(ext.x, ext.y)))), 0, max_mip);
    let mip_dims = vec2<i32>(textureDimensions(hzb, mip));
    let scale_m = vec2<f32>(exp2(-f32(mip)));   // texel floor(b / 2^mip) covers base texel b (moonshot_hzb.wgsl)
    let i0 = clamp(vec2<i32>(floor(px0 * scale_m)), vec2<i32>(0), mip_dims - 1);
    let i1 = clamp(vec2<i32>(floor(px1 * scale_m)), vec2<i32>(0), mip_dims - 1);
    let d00 = textureLoad(hzb, i0, mip).x;
    let d10 = textureLoad(hzb, vec2<i32>(i1.x, i0.y), mip).x;
    let d01 = textureLoad(hzb, vec2<i32>(i0.x, i1.y), mip).x;
    let d11 = textureLoad(hzb, i1, mip).x;
    let hzb_max = max(max(d00, d10), max(d01, d11));
    // Visible if our closest corner is closer than (or within eps of) the farthest occluder in the HZB footprint.
    return min_z <= hzb_max + 2e-5;
}

// ------------------------------------------------------------------ Pass 1a: Coarse Node Cull
@group(0) @binding(0) var<uniform> cf: CullFrame;
@group(0) @binding(1) var<storage, read> parts: array<PartState>;
@group(0) @binding(2) var<storage, read> nodes: array<DagNode>;
@group(0) @binding(3) var<storage, read_write> active_nodes: array<u32>;
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>>;

@compute @workgroup_size(64, 1, 1)
fn cs_cull_nodes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ni = gid.y * (GRID_W * 64u) + gid.x;
    if (ni >= cf.counts.x) { return; }
    let nd = nodes[ni];
    let ps = parts[nd.mdata.y];
    if ((ps.mdata.z & 1u) == 0u) { return; }                     // part hidden or translucent/OIT

    let scale = ps.nmat0.w;
    let thresh = cf.screen.w;
    let min_se = nd.box_err.w;
    let max_pe = bitcast<f32>(nd.mdata.x);
    // Reject only if LOWER BOUND of every cluster's self_px > thresh (guaranteed too coarse)
    if (min_se > 0.0) {
        if (project_err_min(nd.sphere, min_se, ps.model, scale, cf) > thresh) { return; }
    }
    // Reject only if UPPER BOUND of every cluster's parent_px <= thresh (guaranteed too fine - parent handles it)
    if (max_pe < 1e29) {
        if (project_err(nd.sphere, max_pe, ps.model, scale, cf) <= thresh) { return; }
    }
    if (!frustum_obb(nd.sphere.xyz, nd.box_err.xyz, ps.model, cf)) { return; }

    let slot = atomicAdd(&counters[0], 1u);
    active_nodes[slot] = ni;
}

// ------------------------------------------------------------------ Pass 1b: Prepare Cull-P1 Dispatch
@group(2) @binding(0) var<storage, read_write> indirect: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn cs_args_nodes() {
    let n_act = atomicLoad(&counters[0]);
    // 1 workgroup of 32 threads per active node (each node has <= 32 clusters) -> 2D grid if > 32768!
    let gx = min(n_act, GRID_W);
    let gy = select(1u, (n_act + GRID_W - 1u) / GRID_W, n_act > 0u);
    indirect[0] = gx;
    indirect[1] = gy;
    indirect[2] = 1u;
}

// ------------------------------------------------------------------ Pass 1c: Cluster LOD + Frustum + Prev-HZB Cull
@group(1) @binding(0) var<storage, read> clusters: array<DagCluster>;
@group(1) @binding(1) var<storage, read_write> vis_clusters: array<u32>;
@group(1) @binding(2) var<storage, read_write> p2_cands: array<u32>;
@group(1) @binding(3) var hzb_tex: texture_2d<f32>;

@compute @workgroup_size(32, 1, 1)
fn cs_cull_p1(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let ai = wg.y * GRID_W + wg.x;
    if (ai >= atomicLoad(&counters[0])) { return; }
    let nd = nodes[active_nodes[ai]];
    if (li >= nd.mdata.w) { return; }
    let ci = nd.mdata.z + li;
    let cl = clusters[ci];
    let p_idx = cl.mdata.z & 0xffffu;
    let ps = parts[p_idx];
    let scale = ps.nmat0.w;
    let thresh = cf.screen.w;

    // Exact Nanite watertight LOD cut test: self_err <= thresh < parent_err.
    let se = bitcast<f32>(cl.mdata.x);
    let pe = bitcast<f32>(cl.mdata.y);
    if (project_err(cl.self_sphere, se, ps.model, scale, cf) > thresh) { return; }
    if (project_err(cl.parent_sphere, pe, ps.model, scale, cf) <= thresh) { return; }

    // Tight cluster OBB frustum cull.
    if (!frustum_obb(cl.self_sphere.xyz, cl.box_half.xyz, ps.model, cf)) { return; }

    // Previous-frame HZB occlusion test (occluded clusters go to p2_cands for Phase 2 re-check).
    if (cf.hzb_info.w > 0.5) {
        if (!hzb_visible(cl.self_sphere.xyz, cl.box_half.xyz, ps.model, cf.vp_prev, hzb_tex, cf.hzb_info)) {
            let ps2 = atomicAdd(&counters[2], 1u);
            if (ps2 < cf.counts.z) {
                p2_cands[ps2] = ci;
            }
            return;
        }
    }

    let slot = atomicAdd(&counters[1], 1u);
    if (slot < cf.counts.z) {
        vis_clusters[slot] = ci;
    } else {
        atomicAdd(&counters[4], 1u);
    }
}

// ------------------------------------------------------------------ Pass 1d: Finalize P1 Gather + Draw Indirect Args
@compute @workgroup_size(1, 1, 1)
fn cs_finalize_p1() {
    let n_vis = min(atomicLoad(&counters[1]), cf.counts.z);
    // Gather dispatch: 1 workgroup of 64 threads per visible cluster (each thread copies 3 u32 indices)
    indirect[4] = min(n_vis, GRID_W);
    indirect[5] = select(1u, (n_vis + GRID_W - 1u) / GRID_W, n_vis > 0u);
    indirect[6] = 1u;
    // DrawIndexedIndirect for phase 1: indexCount, instanceCount, firstIndex, baseVertex, firstInstance
    indirect[8] = n_vis * CL_IDX;
    indirect[9] = select(0u, 1u, n_vis > 0u);
    indirect[10] = 0u;
    indirect[11] = 0u;
    indirect[12] = 0u;
    // Also prepare cull_p2 dispatch args (64 threads per workgroup over p2_cands)
    let n_p2 = min(atomicLoad(&counters[2]), cf.counts.z);
    let wg_p2 = (n_p2 + 63u) / 64u;
    indirect[16] = min(wg_p2, GRID_W);
    indirect[17] = select(1u, (wg_p2 + GRID_W - 1u) / GRID_W, wg_p2 > 0u);
    indirect[18] = 1u;
}

// ------------------------------------------------------------------ Pass 2a: Phase 2 Disoccluded Cluster Cull
@compute @workgroup_size(64, 1, 1)
fn cs_cull_p2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.y * (GRID_W * 64u) + gid.x;
    let n_p2 = min(atomicLoad(&counters[2]), cf.counts.z);
    if (idx >= n_p2) { return; }
    let ci = p2_cands[idx];
    let cl = clusters[ci];
    let ps = parts[cl.mdata.z & 0xffffu];
    if (!hzb_visible(cl.self_sphere.xyz, cl.box_half.xyz, ps.model, cf.vp_cur, hzb_tex, cf.hzb_info)) {
        return;
    }
    let p1_n = min(atomicLoad(&counters[1]), cf.counts.z);
    let slot2 = atomicAdd(&counters[3], 1u);
    if (p1_n + slot2 < cf.counts.z) {
        vis_clusters[p1_n + slot2] = ci;
    } else {
        atomicAdd(&counters[4], 1u);
    }
}

// ------------------------------------------------------------------ Pass 2b: Finalize P2 Gather + Draw Indirect Args
@compute @workgroup_size(1, 1, 1)
fn cs_finalize_p2() {
    let p1_n = min(atomicLoad(&counters[1]), cf.counts.z);
    let rem = select(0u, cf.counts.z - p1_n, cf.counts.z > p1_n);
    let n_vis2 = min(atomicLoad(&counters[3]), rem);
    // Gather dispatch for P2
    indirect[20] = min(n_vis2, GRID_W);
    indirect[21] = select(1u, (n_vis2 + GRID_W - 1u) / GRID_W, n_vis2 > 0u);
    indirect[22] = 1u;
    // DrawIndexedIndirect for P2: firstIndex starts right after P1's indices!
    // Base prim offset is passed as firstInstance = p1_n (or uniform/instance_index).
    indirect[24] = n_vis2 * CL_IDX;
    indirect[25] = select(0u, 1u, n_vis2 > 0u);
    indirect[26] = p1_n * CL_IDX;
    indirect[27] = 0u;
    indirect[28] = 0u;
}

