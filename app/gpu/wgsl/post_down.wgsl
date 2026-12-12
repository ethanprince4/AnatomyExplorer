// DOWN. Picks the representative pixel of every 2x2 block of nd for the half-resolution AO/GI passes.
// Bindings: 0 nd (full-res, unfilterable). Targets: 0 rgba32float = nd of the chosen pixel (xyz normal, w view depth),
// 1 r8uint = its offset in the block, dx + 2 * dy. On even sizes fs_down_mip can
// also read binding 1 (depth level zero) and write target 2 (depth level one).
// Fast packed variants (fs_down_fast*): pack normal (octahedral 2x16snorm) + depth (f32 with 2-bit rep offset in LSBs)
// into a single rg32uint (8 B/texel instead of 16 B + 1 B), derive depth mip 1 directly from the already-loaded 2x2 nd
// block (no extra t_depth fetch), and optionally downsample prev colour via one hardware bilinear fetch for GI.
@group(0) @binding(0) var t_nd: texture_2d<f32>;
@group(0) @binding(1) var t_depth: texture_2d<f32>;
@group(0) @binding(2) var t_prev: texture_2d<f32>;
@group(0) @binding(3) var s_lin: sampler;

struct Out {
    @location(0) nd: vec4<f32>,
    @location(1) off: vec4<u32>,
};

fn representative(p: vec2<i32>) -> Out {
    let b = p * 2;
    let hi = vec2<i32>(textureDimensions(t_nd)) - 1;
    var v: array<vec4<f32>, 4>;
    var cnt = 0.0;
    var sum = 0.0;
    for (var k: i32 = 0; k < 4; k++) {
        v[k] = textureLoad(t_nd, min(b + vec2<i32>(k & 1, k >> 1), hi), 0);
        if (v[k].w > 0.0) { cnt += 1.0; sum += v[k].w; }
    }
    var best = 0;
    if (cnt > 0.0) {
        let mean = sum / cnt;
        var bd = 1e30;
        for (var k: i32 = 0; k < 4; k++) {
            if (v[k].w > 0.0) {
                let e = abs(v[k].w - mean);
                if (e < bd) { bd = e; best = k; }
            }
        }
    }
    var o: Out;
    o.nd = v[best];
    o.off = vec4<u32>(u32(best), 0u, 0u, 0u);
    return o;
}

@fragment
fn fs_down(@builtin(position) frag: vec4<f32>) -> Out {
    return representative(vec2<i32>(frag.xy));
}

struct OutMip {
    @location(0) nd: vec4<f32>,
    @location(1) off: vec4<u32>,
    @location(2) depth: f32,
};

@fragment
fn fs_down_mip(@builtin(position) frag: vec4<f32>) -> OutMip {
    let p = vec2<i32>(frag.xy);
    let r = representative(p);
    // Identical to post_dmip. This variant runs only for complete 2x2
    // blocks, so the parity-selected texel is always in range.
    let d = textureLoad(t_depth, p * 2 + vec2<i32>(p.y & 1, p.x & 1), 0).x;
    return OutMip(r.nd, r.off, d);
}

// ------------------------------------------------------------------ packed fast half-res downsamplers
fn oct_encode_nd(n_in: vec3<f32>) -> u32 {
    let l1 = abs(n_in.x) + abs(n_in.y) + abs(n_in.z);
    if (l1 <= 1e-12) { return 0u; }
    var p = n_in.xy / l1;
    if (n_in.z < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sy = select(-1.0, 1.0, p.y >= 0.0);
        p = (vec2<f32>(1.0) - abs(p.yx)) * vec2<f32>(sx, sy);
    }
    return pack2x16snorm(p);
}

struct RepPacked {
    nd_p: vec2<u32>,
    mip1_d: f32,
};

fn representative_packed(p: vec2<i32>) -> RepPacked {
    let b = p * 2;
    let hi = vec2<i32>(textureDimensions(t_nd)) - 1;
    let v0 = textureLoad(t_nd, min(b, hi), 0);
    let v1 = textureLoad(t_nd, min(b + vec2<i32>(1, 0), hi), 0);
    let v2 = textureLoad(t_nd, min(b + vec2<i32>(0, 1), hi), 0);
    let v3 = textureLoad(t_nd, min(b + vec2<i32>(1, 1), hi), 0);
    var v = array<vec4<f32>, 4>(v0, v1, v2, v3);
    var cnt = 0.0;
    var sum = 0.0;
    for (var k: i32 = 0; k < 4; k++) {
        if (v[k].w > 0.0) { cnt += 1.0; sum += v[k].w; }
    }
    var best = 0;
    if (cnt > 0.0) {
        let mean = sum / cnt;
        var bd = 1e30;
        for (var k: i32 = 0; k < 4; k++) {
            if (v[k].w > 0.0) {
                let e = abs(v[k].w - mean);
                if (e < bd) { bd = e; best = k; }
            }
        }
    }
    let chosen = v[best];
    var nd_p = vec2<u32>(0u, 0u);
    if (chosen.w > 0.0) {
        // Store 2-bit representative block offset (dx + 2*dy) in the 2 LSBs of the f32 depth mantissa (<3.5e-7 rel).
        nd_p = vec2<u32>(oct_encode_nd(chosen.xyz), (bitcast<u32>(chosen.w) & 0xfffffffcu) | u32(best));
    }
    let mip1_k = (p.y & 1) | ((p.x & 1) << 1);
    return RepPacked(nd_p, v[mip1_k].w);
}

fn downsample_prev(p: vec2<i32>) -> vec4<f32> {
    let dims = vec2<f32>(textureDimensions(t_nd));
    let uv = min((vec2<f32>(p * 2) + vec2<f32>(1.0)) / dims, vec2<f32>(1.0) - 0.5 / dims);
    let c = min(textureSampleLevel(t_prev, s_lin, uv, 0.0).rgb, vec3<f32>(4.0));
    return vec4<f32>(c, 1.0);
}

@fragment
fn fs_down_fast(@builtin(position) frag: vec4<f32>) -> @location(0) vec2<u32> {
    return representative_packed(vec2<i32>(frag.xy)).nd_p;
}

struct OutFastMip {
    @location(0) nd_p: vec2<u32>,
    @location(1) depth: f32,
};

@fragment
fn fs_down_fast_mip(@builtin(position) frag: vec4<f32>) -> OutFastMip {
    let r = representative_packed(vec2<i32>(frag.xy));
    return OutFastMip(r.nd_p, r.mip1_d);
}

struct OutFastGi {
    @location(0) nd_p: vec2<u32>,
    @location(1) prev: vec4<f32>,
};

@fragment
fn fs_down_fast_gi(@builtin(position) frag: vec4<f32>) -> OutFastGi {
    let p = vec2<i32>(frag.xy);
    return OutFastGi(representative_packed(p).nd_p, downsample_prev(p));
}

struct OutFastMipGi {
    @location(0) nd_p: vec2<u32>,
    @location(1) depth: f32,
    @location(2) prev: vec4<f32>,
};

@fragment
fn fs_down_fast_mip_gi(@builtin(position) frag: vec4<f32>) -> OutFastMipGi {
    let p = vec2<i32>(frag.xy);
    let r = representative_packed(p);
    return OutFastMipGi(r.nd_p, r.mip1_d, downsample_prev(p));
}
