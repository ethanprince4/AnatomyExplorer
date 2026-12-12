// Four samples, no caps, one group and slot. Sparse, current-frame records:
// zero is backdrop, a decoded ID repeated four times is represented directly.
// Mixed pixels carry the original regional split index, flagged in bit 31.
const MIXED4: u32 = 0x80000000u;

@compute @workgroup_size(8, 8)
fn cs_cover4(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) li: u32,
             @builtin(workgroup_id) wg: vec3<u32>) {
    if (li == 0u) { atomicStore(&x_wg_n, 0u); }
    workgroupBarrier();
    let px = vec2<i32>(g.xy);
    let inside = all(g.xy < vec2<u32>(frame.screen.xy));
    var extras = vec3<u32>(0u);
    var k = 0u;
    var offset = 0u;
    var code = 0u;
    if (inside) {
        let raw = raw_ids(px);
        if (one_id(raw)) {
            code = decode_id(raw.lo.x);
        } else {
            let ids = decode_ids(raw);
            var todo = ALL_SAMPLES & ~id_mask(ids, 0u);
            let primary = take_id(ids, &todo);
            code = select(MIXED4, primary.x, primary.y == SAMPLES);
            while (todo != 0u) {
                extras[k] = take_id(ids, &todo).x;
                k++;
            }
            if (k != 0u) { offset = atomicAdd(&x_wg_n, k); }
        }
    }
    workgroupBarrier();
    // Preserve cs_x_cls's regional capacity and the entry format used by
    // cs_x_args and cs_x_shade. Every valid pixel writes xidx, including zero.
    let region = (wg.x + wg.y * 7u) % X_R;
    if (li == 0u) {
        let total = atomicLoad(&x_wg_n);
        if (total != 0u) { x_wg_base = atomicAdd(&xcnt[region], total); }
    }
    workgroupBarrier();
    if (!inside) { return; }
    if (k != 0u) {
        let dims = textureDimensions(ent_w);
        let capacity = (dims.x * dims.y) / X_R;
        let start = x_wg_base + offset;
        if (start + k > capacity) {
            // Shade the whole pixel inline. Clear a straddling tail so the
            // clamped indirect dispatch cannot process last frame's entries.
            code = X_NONE;
            for (var j = start; j < capacity; j++) {
                textureStore(ent_w, x_texel(region * capacity + j), vec4<u32>(0u));
            }
        } else {
            let base = region * capacity + start;
            for (var j = 0u; j < k; j++) {
                textureStore(ent_w, x_texel(base + j), vec4<u32>(g.x | (g.y << 14u), extras[j], 0u, 0u));
            }
            code = MIXED4 | base;
        }
    }
    textureStore(xidx_w, px, vec4<u32>(code, 0u, 0u, 0u));
}

@fragment
fn fs_cover4(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let px = vec2<i32>(frag.xy);
    let code = textureLoad(xidx_r, px, 0).x;
    if (code == 0u) { return vec4<f32>(textureLoad(bg_tex, px, 0).rgb, 1.0); }
    let c = ndc_of(px);
    let bits = frame.info.x;
    let mask = (1u << bits) - 1u;
    var ids: SampleIds;
    ids.lo = vec4<u32>(code);
    if (code >= MIXED4) { ids = decode_ids(raw_ids(px)); }
    // Keep the primary and overflow contributions in the same loop as
    // fs_shade_x. Hoisting the primary changes rounding on Intel Vulkan.
    var acc = vec3<f32>(0.0);
    var counted = 0u;
    var nvalid = 0u;
    var xb = X_NONE;
    var left = ALL_SAMPLES;
    while (left != 0u) {
        let hit = take_id(ids, &left);
        let id = hit.x;
        if (id == 0u) {
            acc += textureLoad(bg_tex, px, 0).rgb;
            counted++;
            continue;
        }
        let d = load_draw(id >> bits);
        if (nvalid == 1u && code != X_NONE) { xb = code & ~MIXED4; }
        if (xb == X_NONE) {
            acc += q16(shade_tri(d, id & mask, px, c, frag.xy)) * f32(hit.y);
        } else {
            acc += textureLoad(res_r, x_texel(xb + nvalid - 1u), 0).rgb * f32(hit.y);
        }
        nvalid++;
        counted += hit.y;
    }
    let inv = 1.0 / f32(SAMPLES);
    return vec4<f32>(acc * inv, f32(counted) * inv);
}
