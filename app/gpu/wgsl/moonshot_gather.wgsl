// Compact index gather: decodes cluster-local u16 (or wide u32) indices into a flat u32 hardware index buffer.
// One workgroup of 48 threads per visible cluster, each thread four consecutive index words: two idx16 (and idxhi) word
// loads and one vec4 store (four times fewer memory messages than a word per thread, as cull_gather.wgsl on Intel).

struct DagCluster {
    self_sphere: vec4<f32>,
    parent_sphere: vec4<f32>,
    mdata: vec4<u32>,             // w = vbase | WIDE_FLAG
    box_half: vec4<f32>,
};

const WIDE_FLAG: u32 = 0x80000000u;
const CL_WORDS: u32 = 96u;
const CL_IDX: u32 = 192u;
const GRID_W: u32 = 32768u;

@group(0) @binding(0) var<storage, read> g_clusters: array<DagCluster>;
@group(0) @binding(1) var<storage, read> g_idx16: array<u32>;
@group(0) @binding(2) var<storage, read> g_idxhi: array<u32>;
@group(0) @binding(3) var<storage, read> g_vis: array<u32>;
@group(0) @binding(4) var<storage, read> g_cnt: array<u32>;
@group(0) @binding(5) var<storage, read_write> g_compact: array<vec4<u32>>;
@group(0) @binding(6) var<uniform> g_cfg: vec4<u32>;   // x = phase (0 or 1), y = max_vis_clusters

fn split16(lo: u32, hi: u32) -> vec4<u32> {
    return vec4<u32>(lo & 0xffffu, lo >> 16u, hi & 0xffffu, hi >> 16u);
}

@compute @workgroup_size(48, 1, 1)
fn cs_gather(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) ti: u32) {
    let local_slot = wg.y * GRID_W + wg.x;
    let p1_n = min(g_cnt[1], g_cfg.y);
    let slot = select(local_slot, p1_n + local_slot, g_cfg.x == 1u);
    let limit = select(p1_n, min(p1_n + g_cnt[3], g_cfg.y), g_cfg.x == 1u);
    if (slot >= limit) { return; }

    let ci = g_vis[slot];
    let vb = g_clusters[ci].mdata.w;
    let w = ci * CL_WORDS + ti * 2u;      // corners 4 ti .. 4 ti + 3
    let lo = split16(g_idx16[w], g_idx16[w + 1u]);
    var out: vec4<u32>;
    if ((vb & WIDE_FLAG) == 0u) {
        out = lo + vec4<u32>(vb);
    } else {
        let h = (vb & 0x7fffffffu) * CL_WORDS + ti * 2u;
        out = lo | (split16(g_idxhi[h], g_idxhi[h + 1u]) << vec4<u32>(16u));
    }
    g_compact[slot * (CL_IDX / 4u) + ti] = out;
}
