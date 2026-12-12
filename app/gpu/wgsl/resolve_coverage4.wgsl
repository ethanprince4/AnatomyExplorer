// Four samples, no caps, one group and slot. Smart surface-merging MSAA coverage fast path:
// Shares depth_proxy / same_surface_depth / majority_raw4 from resolve.wgsl so split mode ("auto"/"on")
// and single-pass fs_shade ("off") produce identical images, while keeping classification registers
// completely out of fs_cover4 for maximal GPU occupancy.
const MIXED4: u32 = 0x80000000u;

// Cluster-deduplicated 4-sample decode: when multiple samples share a culled cluster (raw & ~63u),
// perform the 4-load cro/rng/part_meta lookup only ONCE per distinct cluster instead of per sample.
fn decode_ids4(raw: SampleIds) -> SampleIds {
    let tag = vec4<u32>(0x80000000u);
    var todo = mask4(raw.lo >= tag);
    var ids = raw;
    if (todo == 0u) { return ids; }
    let bits = frame.info.x;
    let mask = (1u << bits) - 1u;
    let cl = raw.lo & vec4<u32>(0xffffffc0u);
    while (todo != 0u) {
        let s0 = firstTrailingBit(todo);
        let key = cl[s0];
        let d = cull_decode_tri(key);
        let slot0 = part_meta_at(d.part).z;
        let same = cl == vec4<u32>(key);
        let tris = vec4<u32>(d.tri) + (raw.lo & vec4<u32>(63u));
        let dec = ((vec4<u32>(slot0) + (tris >> vec4<u32>(bits))) << vec4<u32>(bits)) | (tris & vec4<u32>(mask));
        ids.lo = select(ids.lo, dec, same);
        todo &= ~mask4(same);
    }
    return ids;
}

@compute @workgroup_size(8, 8)
fn cs_cover4(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) li: u32,
             @builtin(workgroup_id) wg: vec3<u32>) {
    if (li == 0u) { atomicStore(&x_wg_n, 0u); }
    workgroupBarrier();
    let px = vec2<i32>(g.xy);
    let inside = all(g.xy < vec2<u32>(frame.screen.xy));
    var extras = vec3<u32>(0u);
    var extra_w = vec3<u32>(0u);
    var k = 0u;
    var offset = 0u;
    var code = 0u;
    if (inside) {
        let raw = raw_ids(px);
        if (one_id(raw)) {
            code = select(0u, decode_id(raw.lo.x), raw.lo.x != 0u);
        } else {
            let bits = frame.info.x;
            let r0 = raw.lo.x;
            let all_nz = all(raw.lo != vec4<u32>(0u));
            var merged_all = false;
            if (all_nz) {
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
                        code = decode_id(majority_raw4(raw.lo));
                        merged_all = true;
                    }
                }
            }
            if (!merged_all) {
                let ids = decode_ids4(raw);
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
                            // Lazy depth load: skip vis_depth completely on silhouettes and inter-part edges!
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
                if (n_grp == 0u) {
                    code = 0u;
                } else if (n_grp == 1u && bg_cnt == 0u) {
                    code = grp_id[0];
                } else {
                    var best_g = 0u;
                    for (var j = 1u; j < n_grp; j++) {
                        if (grp_cnt[j] > grp_cnt[best_g]) { best_g = j; }
                    }
                    let p_samp = grp_samp[best_g];
                    let p_cnt = grp_cnt[best_g];
                    for (var j = 0u; j < n_grp; j++) {
                        if (j != best_g) {
                            extras[k] = grp_id[j];
                            extra_w[k] = grp_cnt[j];
                            k++;
                        }
                    }
                    code = MIXED4 | (k << 29u) | (bg_cnt << 27u) | (p_samp << 25u) | ((p_cnt - 1u) << 23u);
                    if (k != 0u) { offset = atomicAdd(&x_wg_n, k); }
                }
            }
        }
    }
    workgroupBarrier();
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
            code = X_NONE;
            for (var j = start; j < capacity; j++) {
                textureStore(ent_w, x_texel(region * capacity + j), vec4<u32>(0u));
            }
        } else {
            let base = region * capacity + start;
            for (var j = 0u; j < k; j++) {
                textureStore(ent_w, x_texel(base + j),
                             vec4<u32>(g.x | (g.y << 14u) | (extra_w[j] << 28u), extras[j], 0u, 0u));
            }
            code = code | base;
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
    if (code < MIXED4) {
        let d = load_draw(code >> bits);
        return vec4<f32>(shade_tri(d, code & mask, px, c, frag.xy), 1.0);
    }
    if (code != X_NONE) {
        let k = (code >> 29u) & 3u;
        let bg_cnt = (code >> 27u) & 3u;
        let p_samp = (code >> 25u) & 3u;
        let p_cnt = ((code >> 23u) & 3u) + 1u;
        let base = code & 0x3fffffu;
        let pid = decode_id(load_id_raw(px, i32(p_samp)));
        let d = load_draw(pid >> bits);
        var acc = shade_tri(d, pid & mask, px, c, frag.xy) * f32(p_cnt);
        if (bg_cnt != 0u) {
            acc += textureLoad(bg_tex, px, 0).rgb * f32(bg_cnt);
        }
        for (var j = 0u; j < k; j++) {
            acc += textureLoad(res_r, x_texel(base + j), 0).rgb;
        }
        return vec4<f32>(acc * 0.25, 1.0);
    }
    let ids = decode_ids(raw_ids(px));
    var acc = vec3<f32>(0.0);
    var left = ALL_SAMPLES;
    while (left != 0u) {
        let hit = take_id(ids, &left);
        let id = hit.x;
        if (id == 0u) {
            acc += textureLoad(bg_tex, px, 0).rgb;
        } else {
            let d = load_draw(id >> bits);
            acc += shade_tri(d, id & mask, px, c, frag.xy) * f32(hit.y);
        }
    }
    return vec4<f32>(acc * 0.25, 1.0);
}
