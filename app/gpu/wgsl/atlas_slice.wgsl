// Radiology slice-only view for the wgpu whole-body atlas: the cut faces of every visible part the section plane passes
// through, and nothing else (app/renderer.py Renderer._draw_caps with slice_only, shaders.OPAQUE_FS CAP_PASS and
// PARITY_FS). OpenGL works part by part: it clears a parity texture, draws the part's front faces into it, then draws the
// part's caps. Here every part (or joint domain, the stomach wall) owns a rectangle of the parity buffer instead, so all
// parts are drawn in one parity pass and one cap pass.

@group(0) @binding(0) var<uniform> frame: AtlasFrame;
@group(0) @binding(1) var<storage, read> states: array<StructState>;
@group(0) @binding(2) var<storage, read> mats: array<MatRec>;
// Per structure: x = first parity word of its domain, y = rect x0 | y0 << 16, z = rect w | h << 16 (top-left pixels),
// w = (owner + 1) | (material + 1) << 16 for geometry drawn on behalf of another part, 0 for its own
@group(1) @binding(0) var<storage, read> slice_tab: array<vec4<u32>>;
// Per domain pixel: the nearest kept front face, stored as ~bitcast<u32>(depth) so that 0 (cleared) means none
@group(1) @binding(1) var<storage, read_write> parity: array<atomic<u32>>;

const NO_PARITY: u32 = 0xFFFFFFFFu;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm_oct: u32,
    @location(2) obj_mat: u32,
};

struct SliceOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) wpos: vec3<f32>,
    @location(1) color: vec3<f32>,
    @location(2) @interpolate(flat) obj: u32,
    @location(3) @interpolate(flat) flags: i32,
    @location(4) @interpolate(flat) dom: u32,
};

@vertex
fn vs_slice(v: VertIn) -> SliceOut {
    var out: SliceOut;
    let raw_obj = v.obj_mat & 0xFFFFu;
    let ov = slice_tab[raw_obj].w;
    let obj = select(raw_obj, (ov & 0xFFFFu) - 1u, (ov & 0xFFFFu) != 0u);
    let mat = select(v.obj_mat >> 16u, (ov >> 16u) - 1u, (ov >> 16u) != 0u);
    let st = states[obj];
    let flags = i32(st.st0.a + 0.5);
    if ((flags & 1) == 0) {                       // a section shows all visible tissue, transparent tissue included
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.wpos = vec3<f32>(0.0);
        out.color = vec3<f32>(0.0);
        out.obj = 0u;
        out.flags = 0;
        out.dom = 0u;
        return out;
    }
    let mr = mats[mat];
    let mc = select(mr.color_alpha, mr.distinct_alpha, frame.light_key_crow.w > 0.5);
    out.color = select(mc.rgb, st.st0.rgb, (flags & 32) != 0);
    out.wpos = v.pos;
    out.obj = obj;
    out.flags = flags;
    out.dom = raw_obj;
    out.clip_pos = frame.viewproj * vec4<f32>(v.pos, 1.0);
    return out;
}

fn parity_index(dom: u32, xy: vec2<f32>) -> u32 {
    let e = slice_tab[dom];
    let p = vec2<u32>(xy);
    let x = p.x - (e.y & 0xFFFFu);                 // wraps (and fails the test below) left of or above the rectangle
    let y = p.y - (e.y >> 16u);
    let w = e.z & 0xFFFFu;
    if (x >= w || y >= (e.z >> 16u)) {
        return NO_PARITY;
    }
    return e.x + y * w + x;
}

// The depth of each part's nearest kept front face per pixel (PARITY_FS with MIN blending).
@fragment
fn fs_parity(in: SliceOut, @builtin(front_facing) front: bool) {
    if (!front || is_clipped(in.wpos, frame)) {
        discard;
    }
    let i = parity_index(in.dom, in.clip_pos.xy);
    if (i != NO_PARITY) {
        atomicMax(&parity[i], ~bitcast<u32>(in.clip_pos.z));
    }
}

struct CapOut {
    @location(0) color: vec4<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) id: u32,
    @location(3) zp: f32,
    @builtin(frag_depth) key: f32,
};

// Cut faces on the plane (OPAQUE_FS with CAP_DEPTH, CAP_PASS and u_slice_only): a back face that nothing of the same
// part hides means the plane passes through the part there. The depth test runs on how far the part's far wall lies
// behind the plane, so the innermost part wins; zp is the depth on the plane itself (written to the depth buffer later).
@fragment
fn fs_cap(in: SliceOut, @builtin(front_facing) front: bool) -> CapOut {
    let cutobj = (in.flags & 64) == 0;
    if (cutobj && is_clipped(in.wpos, frame)) {
        discard;
    }
    let any_clip = cutobj && (frame.clip_info.x + frame.clip_info.y + frame.clip_info.z) > 0;
    if (front || !any_clip) {
        discard;
    }
    // Outside its rectangle the cut would lie on the plane outside the part's bounding box: not the part.
    let i = parity_index(in.dom, in.clip_pos.xy);
    if (i == NO_PARITY) {
        discard;
    }
    let pv = atomicLoad(&parity[i]);
    if (pv != 0u && bitcast<f32>(~pv) < in.clip_pos.z) {   // the part was entered after the cut
        discard;
    }
    let eye = frame.eye_ghost.xyz;
    let V = normalize(eye - in.wpos);
    let ndc = vec2<f32>(in.clip_pos.x * frame.screen.z * 2.0 - 1.0, 1.0 - in.clip_pos.y * frame.screen.w * 2.0);
    let far = frame.inv_viewproj * vec4<f32>(ndc, 1.0, 1.0);
    let d = normalize(far.xyz / far.w - eye);
    let tf = length(in.wpos - eye);
    // Where the ray leaves the cut-away before reaching this back face (cut_exit, clip mode 0: a section has one plane).
    var best = -1e9;
    var bn = vec3<f32>(0.0, 1.0, 0.0);
    var found = false;
    for (var k = 0; k < 3; k++) {
        var P = frame.clip0;
        var on = frame.clip_info.x;
        if (k == 1) {
            P = frame.clip1;
            on = frame.clip_info.y;
        } else if (k == 2) {
            P = frame.clip2;
            on = frame.clip_info.z;
        }
        if (on == 0) {
            continue;
        }
        let den = dot(P.xyz, d);
        if (den <= 1e-5) {
            continue;
        }
        let t = -(dot(P.xyz, eye) + P.w) / den;
        if (t <= 0.0 || t >= tf) {
            continue;
        }
        if (t > best) {
            best = t;
            bn = P.xyz;
            found = true;
        }
    }
    if (!found) {
        discard;
    }
    var out: CapOut;
    // The plane solved directly in clip space: reprojecting the world ray intersection loses float32 precision.
    let sp = frame.slice_ndc_plane;
    out.zp = clamp((-(dot(sp.xy, ndc) + sp.w) / sp.z) * 0.5 + 0.5, 1e-7, 1.0);
    let behind = max(tf - best, 0.0);
    out.key = behind / (behind + 0.05);
    let N = -normalize(bn);
    var lit = shade_atlas(in.color * 0.62, N, V, vec3<f32>(0.05, 8.0, 0.0), frame);
    lit = decorate_atlas(lit, in.flags, N, V, frame);
    out.color = vec4<f32>(encode_hdr10(lit), 1.0);
    out.normal = vec4<f32>(world_to_view_nrm(N, frame) * 0.5 + 0.5, 0.0);
    out.id = in.obj + 1u;
    return out;
}
