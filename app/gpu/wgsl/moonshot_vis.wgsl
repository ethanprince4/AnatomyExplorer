// Ultra-lean 1x-sample visibility pass for Nanite compact indexed indirect draw.
// Vertex stage: 3 storage buffers (verts, block_part, part_state).
// Fragment stage: ZERO storage reads, 100% early-Z, single instruction outputting compact triangle id!

enable primitive_index;

struct VisFrame {
    vp_jit: mat4x4<f32>,         // Y-flipped GL_TO_WGPU_Z @ VP_jittered (bottom-up GL order)
    info: vec4<u32>,             // x = phase (0 or 1), y = max_vis_clusters, z = 0, w = 0
};

struct PartState {
    model: mat4x4<f32>,
    nmat0: vec4<f32>,
    nmat1: vec4<f32>,
    nmat2: vec4<f32>,
    mdata: vec4<u32>,
};

@group(0) @binding(0) var<uniform> vf: VisFrame;
@group(0) @binding(1) var<storage, read> verts: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> block_part: array<u32>;
@group(0) @binding(3) var<storage, read> parts: array<PartState>;
@group(0) @binding(4) var<storage, read> counters: array<u32>;

fn part_of_vertex(v: u32) -> u32 {
    let b = v >> 6u;
    let w = block_part[b >> 1u];
    return (w >> ((b & 1u) << 4u)) & 0xffffu;
}

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) tag: u32,   // part tag (low 8 bits of the part) << 24
};

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VsOut {
    let part = part_of_vertex(vi);
    let raw = verts[vi];
    let p = vec3<f32>(bitcast<f32>(raw.x), bitcast<f32>(raw.y), bitcast<f32>(raw.z));
    let w = (parts[part].model * vec4<f32>(p, 1.0)).xyz;
    return VsOut(vf.vp_jit * vec4<f32>(w, 1.0), (part & 0xffu) << 24u);
}

// An id is (part tag << 24) | (prim + 64): the low 24 bits index compact_idx (+ 64), the tag lets the MSAA resolve
// (moonshot_shade.wgsl fs_shade_ms) tell parts apart without memory reads. 0 = background.
// Phase 1 writes prim + 64u (compact_idx starts at 0).
@fragment
fn fs_p1(@builtin(primitive_index) prim: u32, @location(0) @interpolate(flat) tag: u32) -> @location(0) u32 {
    return tag | (prim + 64u);
}

// Phase 2 writes (p1_clusters * 64u) + prim + 64u so the low 24 bits - 64u directly index compact_idx!
@fragment
fn fs_p2(@builtin(primitive_index) prim: u32, @location(0) @interpolate(flat) tag: u32) -> @location(0) u32 {
    let base = min(counters[1], vf.info.y) * 64u;
    return tag | (base + prim + 64u);
}
