// Gather of the compact index buffer: for each of the first `fit` slots of a page's visible-cluster list (finalize_p* decides how
// many fit the budget) copy the cluster's 64 triangle slots, 192 index words, to compact slot cs + k. One workgroup of 48 threads
// per slot, each thread four consecutive words: one vec4 store and the two u16 pairs of a compressed page (four times fewer
// memory messages than one word per thread: the gather is bound by them on Intel UHD 770). Words are
//     page-local vertex | (part ordinal << dsel.y)      (cull_idx.wgsl decodes them)
// and the slots of triangles past the cluster's count repeat corner 0 of triangle 0 (a zero-area triangle).
//
// Concatenated by app/gpu/cull.py after the page prelude (geom_prelude(1, 1, 0, uniform_binding=1)) and geom.wgsl. Dispatched indirectly from crw (words 12..14 of the (page, phase) record). Storage buffers: crl, crw, cidx, the page = 4.

// the part of cull_tables.wgsl's CullLay this shader reads (the struct must match; the tables themselves are not needed here)
struct CullLay {
    a: vec4<u32>,
    b: vec4<u32>,
    c: vec4<u32>,
    d: vec4<u32>,
    e: vec4<u32>,
};

@group(0) @binding(0) var<uniform> lay: CullLay;
@group(0) @binding(1) var<storage, read> crl: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> crw: array<u32>;                 // read only: this dispatch's indirect source too
@group(0) @binding(3) var<storage, read_write> cidx: array<vec4<u32>>;    // 48 per slot
// group 1: the geometry page + offsets
@group(2) @binding(0) var<uniform> dsel: vec4<u32>;                      // x: page * 2 + phase, y: vertex bits

// g_index(0, i) .. g_index(0, i + 3) for i a multiple of 4 (a cluster's range starts at a multiple of 192 on a compressed page, so
// the four positions lie in one cluster chunk and in two whole idx16 / idxhi words).
fn index4(i: u32) -> vec4<u32> {
    if (GEO_CMP) {
        let c = i / 192u;
        let k = (i - c * 192u) >> 1u;
        let e = geo_word(0u, geo_off(0u, G_CDIR) + c);
        let o = geo_off(0u, G_IDX16) + c * 96u + k;
        let w0 = geo_word(0u, o);
        let w1 = geo_word(0u, o + 1u);
        let lo = vec4<u32>(w0 & 0xffffu, w0 >> 16u, w1 & 0xffffu, w1 >> 16u);
        if ((e & 0x80000000u) == 0u) {
            return lo + vec4<u32>(e);
        }
        let oh = geo_off(0u, G_IDXHI) + (e & 0x7fffffffu) * 96u + k;
        let h0 = geo_word(0u, oh);
        let h1 = geo_word(0u, oh + 1u);
        return lo | (vec4<u32>(h0 & 0xffffu, h0 >> 16u, h1 & 0xffffu, h1 >> 16u) << vec4<u32>(16u));
    }
    let o = geo_off(0u, G_INDEX) + i;
    return vec4<u32>(geo_word(0u, o), geo_word(0u, o + 1u), geo_word(0u, o + 2u), geo_word(0u, o + 3u));
}

@compute @workgroup_size(48)
fn gather(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let a = lay.d.x + dsel.x * 16u;
    let k = wid.y * crw[a + 12u] + wid.x;       // actual width of the balanced indirect grid
    let fit = crw[a] / 192u;
    if (k >= fit) {
        return;
    }
    let e = crl[crw[lay.d.z + dsel.x * 2u] + k];
    let n = 3u * (e.w & 255u);                  // index words of the cluster's real triangles
    let j = 4u * li;
    let p = j + vec4<u32>(0u, 1u, 2u, 3u);
    var v: vec4<u32>;
    if (GEO_CMP || j + 4u <= n) {
        v = index4(e.y + j);                    // a compressed chunk holds all 192 positions (the padding ones too)
    } else {                                    // an uncompressed page: no read past the cluster's own positions
        let q = e.y + min(p, vec4<u32>(n - 1u));
        v = vec4<u32>(g_index(0u, q.x), g_index(0u, q.y), g_index(0u, q.z), g_index(0u, q.w));
    }
    if (j + 4u > n) {                           // past the cluster's triangles: corner 0 of triangle 0 (zero-area padding)
        v = select(vec4<u32>(g_index(0u, e.y)), v, p < vec4<u32>(n));
    }
    cidx[(crw[a + 2u] / 192u + k) * 48u + li] = v | vec4<u32>((e.w >> 8u) << dsel.y);
}
