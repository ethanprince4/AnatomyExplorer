// Geometry passes for the wgpu whole-body atlas:
// - Opaque (G-buffer: linear HDR color, view normal + isCap, obj_id+1 u32)
// - Transparent / ghosted (alpha blended onto display-space HDR buffer)
// - Selection mask (depth-tested among selected structures)
// - Radiology slice parity & cap passes

@group(0) @binding(0) var<uniform> frame: AtlasFrame;
@group(0) @binding(1) var<storage, read> states: array<StructState>;
@group(0) @binding(2) var<storage, read> mats: array<MatRec>;

struct VertIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm_oct: u32,
    @location(2) obj_mat: u32,
};

struct GeoOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) wpos: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) surface: vec3<f32>,
    @location(4) alpha: f32,
    @location(5) @interpolate(flat) obj: u32,
    @location(6) @interpolate(flat) flags: i32,
};

@vertex
fn vs_geom(v: VertIn) -> GeoOut {
    var out: GeoOut;
    let raw_obj = v.obj_mat & 0xFFFFu;
    let raw_mat = v.obj_mat >> 16u;
    let obj = select(raw_obj, u32(frame.cap_info.x - 1), frame.cap_info.x > 0);
    let mat = select(raw_mat, u32(frame.cap_info.y - 1), frame.cap_info.y > 0);
    let st = states[obj];
    let flags = i32(st.st0.a + 0.5);
    let visible = (flags & 1) != 0;
    let ghost = (flags & 2) != 0;
    let selected = (flags & 4) != 0;
    let mr = mats[mat];
    let mc = select(mr.color_alpha, mr.distinct_alpha, frame.light_key_crow.w > 0.5);
    var alpha = mc.a * st.st1.r;
    if (ghost) {
        alpha = min(alpha, frame.eye_ghost.w);
    }
    let transparent = alpha < 0.995;
    let pass_id = i32(frame.light_fill_pass.w + 0.5);
    var keep = visible;
    if (pass_id == 0) {
        keep = keep && !transparent;
    } else if (pass_id == 1) {
        keep = keep && transparent;
    } else if (pass_id == 2) {
        keep = keep && selected;
    }
    if (!keep) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.wpos = vec3<f32>(0.0);
        out.nrm = vec3<f32>(0.0, 1.0, 0.0);
        out.color = vec3<f32>(0.0);
        out.surface = vec3<f32>(0.0);
        out.alpha = 0.0;
        out.obj = 0u;
        out.flags = 0;
        return out;
    }
    out.color = select(mc.rgb, st.st0.rgb, (flags & 32) != 0);
    out.alpha = alpha;
    out.surface = mr.surface.xyz;
    out.wpos = v.pos;
    out.nrm = decode_oct_nrm(v.nrm_oct);
    out.obj = obj;
    out.flags = flags;
    out.clip_pos = frame.viewproj * vec4<f32>(v.pos, 1.0);
    return out;
}

struct OpaqueOut {
    @location(0) color: vec4<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) id: u32,
};

@fragment
fn fs_opaque(in: GeoOut, @builtin(front_facing) front: bool) -> OpaqueOut {
    let cutobj = (in.flags & 64) == 0;
    let any_clip = cutobj && (frame.clip_info.x + frame.clip_info.y + frame.clip_info.z) > 0;
    if (any_clip && is_clipped(in.wpos, frame)) {
        discard;
    }
    let V = normalize(frame.eye_ghost.xyz - in.wpos);
    var N = normalize(in.nrm);
    var lit: vec3<f32>;
    var is_cap = 1.0;
    if (!front && any_clip) {
        N = cap_normal(V, frame);
        lit = shade_atlas(in.color * 0.62, N, V, vec3<f32>(0.05, 8.0, 0.0), frame);
        is_cap = 0.0;
    } else {
        if (!front) { N = -N; }
        lit = shade_atlas(in.color, N, V, in.surface, frame);
    }
    lit = decorate_atlas(lit, in.flags, N, V, frame);
    var out: OpaqueOut;
    out.color = vec4<f32>(encode_hdr10(lit), 1.0);
    out.normal = vec4<f32>(world_to_view_nrm(N, frame) * 0.5 + 0.5, is_cap);
    out.id = in.obj + 1u;
    return out;
}

// Fast opaque shader when NO clip plane is active (no discard -> hardware Early-Z enabled!).
@fragment
fn fs_opaque_noclip(in: GeoOut, @builtin(front_facing) front: bool) -> OpaqueOut {
    let V = normalize(frame.eye_ghost.xyz - in.wpos);
    var N = normalize(in.nrm);
    if (!front) { N = -N; }
    var lit = shade_atlas(in.color, N, V, in.surface, frame);
    lit = decorate_atlas(lit, in.flags, N, V, frame);
    var out: OpaqueOut;
    out.color = vec4<f32>(encode_hdr10(lit), 1.0);
    out.normal = vec4<f32>(world_to_view_nrm(N, frame) * 0.5 + 0.5, 1.0);
    out.id = in.obj + 1u;
    return out;
}

@fragment
fn fs_transparent(in: GeoOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let cutobj = (in.flags & 64) == 0;
    let any_clip = cutobj && (frame.clip_info.x + frame.clip_info.y + frame.clip_info.z) > 0;
    if (any_clip && is_clipped(in.wpos, frame)) {
        discard;
    }
    let V = normalize(frame.eye_ghost.xyz - in.wpos);
    var N = normalize(in.nrm);
    if (!front) { N = -N; }
    var lit = shade_atlas(in.color, N, V, in.surface, frame);
    let ndv = abs(dot(N, V));
    var a = in.alpha;
    if ((in.flags & 2) != 0) {
        let l = dot(lit, vec3<f32>(0.3, 0.59, 0.11));
        lit = mix(lit, vec3<f32>(l) * vec3<f32>(0.85, 0.92, 1.0), 0.55);
        a = clamp(in.alpha * (0.25 + 1.6 * pow(1.0 - ndv, 2.5)), 0.0, 0.85);
    }
    lit = decorate_atlas(lit, in.flags, N, V, frame);
    return vec4<f32>(to_display(lit), a);
}

@fragment
fn fs_transparent_noclip(in: GeoOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let V = normalize(frame.eye_ghost.xyz - in.wpos);
    var N = normalize(in.nrm);
    if (!front) { N = -N; }
    var lit = shade_atlas(in.color, N, V, in.surface, frame);
    let ndv = abs(dot(N, V));
    var a = in.alpha;
    if ((in.flags & 2) != 0) {
        let l = dot(lit, vec3<f32>(0.3, 0.59, 0.11));
        lit = mix(lit, vec3<f32>(l) * vec3<f32>(0.85, 0.92, 1.0), 0.55);
        a = clamp(in.alpha * (0.25 + 1.6 * pow(1.0 - ndv, 2.5)), 0.0, 0.85);
    }
    lit = decorate_atlas(lit, in.flags, N, V, frame);
    return vec4<f32>(to_display(lit), a);
}

@fragment
fn fs_mask(in: GeoOut) -> @location(0) f32 {
    if ((in.flags & 64) == 0 && is_clipped(in.wpos, frame)) {
        discard;
    }
    return 1.0;
}

// Depth-only pass for Hi-Z Phase 1 (optional)
@fragment
fn fs_depth_only(in: GeoOut) {
    if ((in.flags & 64) == 0 && is_clipped(in.wpos, frame)) {
        discard;
    }
}
